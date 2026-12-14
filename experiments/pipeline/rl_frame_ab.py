"""Paired, deterministic frame-reward pilot on the five existing v25 training splits."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import re
import time
from collections import Counter
from datetime import UTC, datetime

import deterministic_reward as d
import pyarrow.parquet as pq
import rl_v25_hf_run as hf
from build_grpo_dataset import FEATURES, sha256
from datasets import Dataset
from rl_signs import advantage_totals
from rl_v25_balance import balance, result_rows
from rl_v25_dev_diagnostics import metrics
from rl_v25_group_selection import choose
from rl_v25_hf_worker import write_json
from rl_v25_split_smoke import dataset_row
from score_rl_eval import dev_report, paired

NAME = "frame-ab-v1"
ROOT = hf.RUN.parent / NAME
ORIGINAL = hf.EXPERIMENT
ROLLOUT = """
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import rl_v25_hf_worker as w
base = w.BUCKET / 'inputs' / w.EXPERIMENT
tables = [pq.read_table(base / f'round{n}/questions.parquet') for n in range(1,6)]
questions = pa.concat_tables(tables)
assert len(questions) == len(set(questions['id'].to_pylist())) == 240
path = Path('/tmp/questions.parquet')
pq.write_table(questions,path)
out = w.BUCKET / 'runs/frame-ab-v1/round1'
out.mkdir(parents=True,exist_ok=True)
w.generate('rollout',1,'',out,path)
"""
INFER = [
    "bash",
    "-ec",
    'python3 -c "import pyarrow, yaml" || (python3 -m pip install pyarrow pyyaml || uv pip install --system pyarrow pyyaml); exec python3 -c "$1"',
    "frame",
]


def api():
    hf.set_client_factory(hf.timed_hf_client)
    client = hf.HfApi(token=hf.credentials(hf.ROOT / "param.env")["HF_TOKEN"])
    if (
        hf.retry_read(client.whoami)["name"] != "sheriarty"
        or not hf.retry_read(client.bucket_info, hf.BUCKET).private
    ):
        raise ValueError("Expected private HF bucket")
    return client


def rollout(client):
    check_time()
    hf.EXPERIMENT = NAME
    hf.wait_job(
        client,
        ROOT,
        "rollout",
        1,
        INFER + [ROLLOUT],
        hf.VLLM_MIRROR,
        "h200",
        "30m",
        5.0,
    )
    hf.download(client, ROOT, 1, "rollout.json")


def guarded(call):
    try:
        call(api())
    except hf.HfHubHTTPError as exc:
        if exc.response.status_code not in {429, 500, 502, 503, 504}:
            raise
        print("Transient HF status", exc.response.status_code)
        sys.exit(75)
    except (
        hf.TransportError,
        hf.subprocess.CalledProcessError,
        hf.subprocess.TimeoutExpired,
    ):
        sys.exit(75)


ARMS = ("control", "frame")


def frame_score(where, gold, count):
    refs = re.findall(r"\bimage\s+(\d+)\b", where or "", re.IGNORECASE)
    if len(refs) != 1 or not 1 <= int(refs[0]) <= count:
        return 0.0
    if re.search(
        r"\bimage\s+\d+\s*(?:[-–/,]|to\b|or\b|and\b)\s*\d+", where, re.IGNORECASE
    ):
        return 0.0
    return {0: 1.0, 1: 0.5}.get(abs(int(refs[0]) - gold), 0.0)


def candidates(questions, path, checkpoint="", curriculum=False):
    hf.validate_generation(path, questions.values(), 8, checkpoint)
    for row in result_rows(path):
        q = questions[row["id"]]
        ds = d.dataset(q["answer"])
        gold = d.parse(q["answer"], ds)
        valid, said, correct = [], [], []
        for sample in row["samples"]:
            pred = d.parse(sample["output"], ds)
            said.append(pred["outcome"])
            ok = pred["outcome"] == gold["outcome"] and not d.gate(
                dict(
                    sample,
                    gold=q["answer"],
                    prompt=row["prompt"],
                    n_frames=len(q["images"]),
                ),
                require_reasoning=False,
            )
            correct.append(float(ok))
            if ok:
                valid.append((sample, pred))
        base = {
            "id": q["id"],
            "episode": q["episode_id"],
            "gold": gold["outcome"],
            "question": q,
            "anchor": False,
        }
        if min(correct) < max(correct):
            yield dict(
                base,
                kind="outcome",
                choices=row["samples"],
                said=said,
                control=correct,
                frame=correct,
                frame_signal=False,
            )
        if (
            ds != "vif"
            or gold["outcome"] != "Failed"
            or not gold["image"]
            or len(valid) < 2
        ):
            continue
        if not 1 <= gold["image"] <= len(q["images"]):
            raise ValueError("Invalid training frame label")
        control, frame, scores = [], [], []
        for sample, p in valid:
            k, t = p["category"] == gold["category"], p["step"] == gold["step"]
            f = frame_score(
                p["one"]["Where it failed"], gold["image"], len(q["images"])
            )
            scores.append(f)
            control.append(0.5 * k + 0.5 * t)
            frame.append(0.4 * k + 0.4 * t + 0.2 * f)
        if (curriculum and gold["step"] is not None) or (len(set(control)) > 1 and len(set(frame)) > 1 and len(set(scores)) > 1):
            yield dict(
                base,
                kind="detail",
                choices=[s for s, _ in valid],
                said=["Failed"] * len(valid),
                control=control,
                frame=frame,
                frame_signal=True,
            )


def pick(groups):
    def totals(g, arm):
        t = advantage_totals([dict(g, advantages=d.advantages_v25(g[arm]))])
        return [*t["Successful"], *t["Failed"]]

    constraints = [
        {
            "kind": g["kind"],
            "episode": g["episode"],
            "gold": g["gold"],
            "size": len(g["choices"]),
            "frame_signal": g["frame_signal"],
            "totals": totals(g, "control"),
            "paired_totals": totals(g, "frame"),
        }
        for g in groups
    ]
    chosen = [groups[i] for i in choose(constraints, require_anchor=False)]
    if sum(g["frame_signal"] for g in chosen) < 4:
        raise ValueError("Insufficient matched frame supervision for paid training")
    return chosen


def build(groups, arm, folder, source, *, samples=8):
    folder.mkdir(exist_ok=True, parents=True)
    rows = [
        dict(g, rewards=g[arm], advantages=d.advantages_v25(g[arm])) for g in groups
    ]
    reports = {}
    for key, adjusted in [("raw", False), ("adjusted", True)]:
        checked = (
            [
                dict(g, advantages=[a * samples / len(g["choices"]) for a in g["advantages"]])
                for g in rows
            ]
            if adjusted
            else rows
        )
        reports[key], blocked = balance(checked)
        if blocked:
            raise ValueError(f"{arm} failed {key} balance")
    dataset = folder / "grpo_train.parquet"
    Dataset.from_list([dataset_row(g) for g in rows], features=FEATURES).to_parquet(
        str(dataset)
    )
    write_json(
        folder / "manifest.json",
        {
            "recipe": NAME + "-" + arm,
            "reward_mode": "v25",
            "rollout_sha256": sha256(source),
            "files": {dataset.name: {"groups": len(rows), "sha256": sha256(dataset)}},
        },
    )
    write_json(
        folder / "balance.json",
        {
            "reports": reports,
            "counts": dict(Counter(g["kind"] for g in rows)),
            "groups": [
                {k: g[k] for k in ("id", "kind", "gold", "rewards", "advantages")}
                for g in rows
            ],
        },
    )
    print(
        arm,
        len(rows),
        "groups",
        sum(g["frame_signal"] for g in rows),
        "frame groups",
        reports,
        flush=True,
    )


def prepare(client):
    source = ROOT / "round1/rollout.json"
    end = time.monotonic() + 5400
    while not source.exists():
        if time.monotonic() > end:
            raise TimeoutError("Rollout not available")
        time.sleep(30)
    cache = ROOT / "inputs"
    cache.mkdir(exist_ok=True)
    paths = [
        (f"inputs/{ORIGINAL}/round{n}/questions.parquet", cache / f"q{n}.parquet")
        for n in range(1, 6)
    ]
    missing = [pair for pair in paths if not pair[1].is_file()]
    if missing:
        hf.bucket_transfer(
            client,
            "download_bucket_files",
            hf.BUCKET,
            missing,
            raise_on_missing_files=True,
        )
    questions = {
        q["id"]: q for _, path in paths for q in pq.read_table(path).to_pylist()
    }
    planned = {
        qid
        for r in json.loads((hf.RUN / "plan.json").read_text())["rounds"]
        for qid in r["ids"]
    }
    if questions.keys() != planned or len(questions) != 240:
        raise ValueError("Training IDs differ from v25 plan")
    groups = pick(list(candidates(questions, source)))
    additions = []
    for name in ["rl_v25_hf_train.py", "rl_v25_halo.py"]:
        additions.append((Path(__file__).with_name(name), f"code/{NAME}/{name}"))
    for arm in ARMS:
        folder = ROOT / arm / "round1"
        build(groups, arm, folder, source)
        dest = f"inputs/{NAME}-{arm}/round1"
        additions.extend(
            (folder / f, f"{dest}/{f}") for f in ("manifest.json", "grpo_train.parquet")
        )
        additions.append((hf.RUN / "inputs/round1/rl.yaml", dest + "/rl.yaml"))
    for arm in ARMS:
        table = pq.read_table(ROOT / arm / "round1/grpo_train.parquet")
        if arm == "control":
            control = table
        elif not control.drop(["rewards"]).equals(
            table.drop(["rewards"])
        ) or control.equals(table):
            raise ValueError("Paired datasets must differ only in rewards")
    hf.retry_read(client.batch_bucket_files, hf.BUCKET, add=additions)
    write_json(
        ROOT / "staged.json",
        {"files": {dest: sha256(path) for path, dest in additions}},
    )


def check_time():
    if datetime.now(UTC) >= datetime.fromisoformat("2026-12-13T02:35:00+00:00"):
        raise TimeoutError("Too late to start another job in the overnight window")


def run_arm(client, arm):
    folder = ROOT / arm
    out = folder / "round1"
    hf.EXPERIMENT = NAME + "-" + arm
    check_time()
    command = [
        "python3",
        f"/v25/code/{hf.EXPERIMENT if arm.startswith('v26') else NAME}/rl_v25_hf_train.py",
        "1",
        "4",
        "0",
        hf.EXPERIMENT,
    ]
    job = hf.wait_job(
        client, folder, "train", 1, command, hf.HALO_IMAGE, "h200x4", "30m", 20.0
    )
    hf.download(client, folder, 1, "result.json", "render.json")
    result = json.loads((out / "result.json").read_text())
    (saved,) = result["checkpoints"]
    if result["job_id"] != job["id"] or not re.fullmatch(r"checkpoint-[1-6]", saved):
        raise ValueError("Unexpected training result")
    checkpoint = "round1/" + saved
    code = f"""import rl_v25_hf_worker as w
questions=w.BUCKET/'inputs'/w.EXPERIMENT/'dev.parquet'
w.EXPERIMENT={hf.EXPERIMENT!r}
out=w.BUCKET/'runs'/w.EXPERIMENT/'round1'
w.generate('dev',0,{checkpoint!r},out,questions)
"""
    check_time()
    hf.wait_job(
        client, folder, "dev", 1, INFER + [code], hf.VLLM_MIRROR, "h200", "22m", 5.0
    )
    hf.download(client, folder, 1, "dev.json")
    hf.validate_generation(
        out / "dev.json",
        pq.read_table(hf.RUN / "dev.parquet").to_pylist(),
        3,
        checkpoint,
    )
    write_json(
        out / "dev_scores.json",
        dev_report(hf.RUN / "round0/dev.json", out / "dev.json", "point"),
    )


def compare(a, b):
    ma, mb = metrics(a), metrics(b)
    if ma.keys() != mb.keys():
        raise ValueError("Mismatched dev episodes")
    scores = dev_report(a, b, "point")["scores"]
    for k in sorted(set().union(*ma.values())):
        scores[k] = paired(ma, mb, k)
    for v in scores.values():
        v["reference"] = v.pop("epoch 2")
        v["candidate"] = v.pop("RL")
    return scores


def report():
    baseline = hf.RUN / "round0/dev.json"
    files = {f"v25 round {i}": hf.RUN / f"round{i}/dev.json" for i in range(1, 6)}
    files.update({arm: ROOT / arm / "round1/dev.json" for arm in ARMS})
    files["v26"] = ROOT / "v26/round1/dev.json"
    files["v26-judged"] = ROOT / "v26-judged/round1/dev.json"
    pairs = [
        ("SFT epoch 2", name, baseline, f)
        for name, f in files.items()
        if f.with_name("dev_scores.json").exists()
    ]
    if all(files[a].with_name("dev_scores.json").exists() for a in ARMS):
        pairs.append(("control", "frame", files["control"], files["frame"]))
    if files["v26"].with_name("dev_scores.json").exists():
        for arm in ARMS:
            if files[arm].with_name("dev_scores.json").exists():
                pairs.append((arm, "v26", files[arm], files["v26"]))
    if all(files[a].with_name("dev_scores.json").exists() for a in ("v26","v26-judged")):
        pairs.append(("v26","v26-judged",files["v26"],files["v26-judged"]))
    results = {f"{b} vs {a}": compare(x, y) for a, b, x, y in pairs}
    write_json(ROOT / "comparisons.json", results)
    lines = [
        "# Frame reward and v26 pilots",
        "",
        "Changes in percentage points on 551 dev questions with three answers each. Frame metrics use the 399 labeled failures. Intervals use a paired bootstrap by recording. The frame vs control comparison isolates frame weighting. V26 also changes how bonuses are gated.",
        "",
        "| Comparison | Success recall | Failure recall | Fully right | Step | Exact frame | Within one frame (95% interval) | Fully right and within one frame (95% interval) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, scores in results.items():
        fields = []
        for key in [
            "success recall",
            "failure recall",
            "fully right",
            "ViFailback step accuracy",
            "exact frame",
            "within one frame",
            "fully right and within one frame",
        ]:
            x = scores[key]
            fields.append(
                f"{x['change']:+.2f}"
                + (f" [{x['low']:+.2f}, {x['high']:+.2f}]" if "within" in key else "")
            )
        lines.append("| " + " | ".join([name] + fields) + " |")
    (ROOT / "report.md").write_text("\n".join(lines) + "\n")


def train(client):
    if not (ROOT / "staged.json").exists():
        prepare(client)
    for arm in ARMS:
        if not (ROOT / arm / "round1/dev_scores.json").exists():
            run_arm(client, arm)
            report()
    report()


if __name__ == "__main__":
    if sys.argv[1:] == ["rollout"]:
        guarded(rollout)
    elif sys.argv[1:] == ["train"]:
        guarded(train)
    elif sys.argv[1:] == ["report"]:
        report()

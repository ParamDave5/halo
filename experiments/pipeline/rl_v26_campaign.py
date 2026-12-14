"""Run v26 continuation and curriculum with separate journals."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_frame_ab as ab
from rl_frame_ab import hf, pq, write_json, ROOT, INFER
import pyarrow as pa


def read(path):
    return json.loads(path.read_text())


def generate(client, root, n, checkpoint, stage, questions):
    out = root / f"round{n}"
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{stage}.json"
    if not path.exists():
        code = f"""import rl_v25_hf_worker as w
w.EXPERIMENT={hf.EXPERIMENT!r}
out=w.BUCKET/'runs'/w.EXPERIMENT/'round{n}'
out.mkdir(parents=True,exist_ok=True)
w.generate({stage!r},0,{checkpoint!r},out,w.BUCKET/{questions!r})
"""
        hf.wait_job(
            client, root, stage, n, INFER + [code], hf.VLLM_MIRROR, "h200", "20m", 5.0
        )
        hf.download(client, root, n, path.name)


def setup(client, arm, n, checkpoint):
    hf.EXPERIMENT = "frame-ab-v1-v26-judged" if arm == "a" else "frame-ab-v1-v26-b"
    root = ROOT / ("v26-judged" if arm == "a" else "v26-b")
    out = root / f"round{n}"
    out.mkdir(exist_ok=True, parents=True)
    path = out / "questions.parquet"
    dest = f"inputs/{hf.EXPERIMENT}/round{n}/questions.parquet"
    if not path.exists():
        table = pa.concat_tables(
            [pq.read_table(p) for p in sorted(ROOT.glob("inputs/q*.parquet"))]
        )
        assert len(set(table["id"].to_pylist())) == len(table) == 240
        pq.write_table(table, path)
    if not (out / "questions.json").exists():
        hf.retry_read(client.batch_bucket_files, hf.BUCKET, add=[(path, dest)])
        write_json(out / "questions.json", {"sha256": ab.sha256(path)})
    assert ab.sha256(path) == read(out / "questions.json")["sha256"]
    generate(client, root, n, checkpoint, "rollout", dest)
    return root


if __name__ == "__main__" and sys.argv[1:] == ["start"]:
    ab.guarded(lambda client: setup(client, "a", 2, "round1/checkpoint-6"))

import re
import yaml
import shutil
from statistics import pvariance
import rl_rescore as judge
from rl_v26_optional import detail_reward, valid_scores
from rl_frame_ab import d

DATA = ROOT.parent / "campaign"


def frame(where, gold, count, arm):
    if arm == "a":
        return ab.frame_score(where, gold, count)
    refs = re.findall(r"\bimage\s+(\d+)\b", where or "", re.I)
    if len(refs) != 1 or not ab.frame_score(where, int(refs[0]), count):
        return 0.0
    return {0: 1.0, 1: 0.65, 2: 0.2}.get(abs(int(refs[0]) - gold), 0.0)


def reward(arm, k, t, f, scores):
    if arm == "a":
        return detail_reward(k, t, f, scores)
    s = valid_scores(scores)
    bonus = (
        0.15 * s.get("corrective_action", 0)
        + 0.05 * s.get("grounding", 0)
        + 0.05 * s.get("consistency", 0)
    )
    return round(0.25 * k + 0.30 * t + 0.10 * f + k * t * (0.1 * f + bonus), 8)


def signals(g, arm):
    q = g["question"]
    gold = d.parse(q["answer"], "vif")
    for sample in g["choices"]:
        p = d.parse(sample["output"], "vif")
        yield (
            p["category"] == gold["category"],
            p["step"] == gold["step"],
            frame(p["one"]["Where it failed"], gold["image"], len(q["images"]), arm),
        )


def score(root, arm, n, checkpoint, *, learning_rate=3e-5):
    out = root / f"round{n}"
    source = out / "rollout.json"
    qs = {r["id"]: r for r in pq.read_table(out / "questions.parquet").to_pylist()}
    assert len(qs) == len(set(r["episode_id"] for r in qs.values()))
    groups = list(ab.candidates(qs, source, checkpoint, curriculum=arm == "b"))
    seen = ab.Counter(
        x["id"]
        for f in root.glob("round*/balance.json")
        if f.parent != out
        for x in read(f)["groups"]
    )
    if arm == "a":
        seen.update(x["id"] for x in read(ROOT / "frame/round1/balance.json")["groups"])
    judge.OUT = DATA / "judge"
    label = f"{arm}{n}"
    cache = judge.OUT / label
    cache.mkdir(exist_ok=True, parents=True)
    work = []
    for g in groups:
        if g["kind"] == "detail":
            for i, (k, t, f) in enumerate(signals(g, arm)):
                if k and t:
                    work.append((g["id"], i, g["question"], g["choices"][i]))
    if arm == "b" and n == 1:
        for p in (ROOT / "rescore/v26").glob("*.json"):
            if not (cache / p.name).exists():
                shutil.copyfile(p, cache / p.name)
    if not (judge.OUT / f"{label}.json").exists():
        assert len(work) <= 1200
        judge.run(label, work, hf.credentials(hf.ROOT / "param.env"))
    result = read(judge.OUT / f"{label}.json")
    scores = {(x["id"], x["index"]): x["scores"] for x in result["rows"]}
    assert scores.keys() == {(qid, i) for qid, i, _, _ in work}
    usable = []
    constraints = []
    for g in groups:
        rs = (
            g["control"]
            if g["kind"] == "outcome"
            else [
                reward(arm, k, t, f, scores.get((g["id"], i), {}))
                for i, (k, t, f) in enumerate(signals(g, arm))
            ]
        )
        if min(rs) == max(rs):
            continue
        assert min(rs) >= 0 and max(rs) <= 1
        g["v26-" + ("judged" if arm == "a" else "b")] = rs
        total = ab.advantage_totals([dict(g, advantages=d.advantages_v25(rs))])
        priority = (4 if arm == "b" and n in (6, 7) else 1) * pvariance(rs) - min(
            4, seen[g["id"]]
        )
        constraints.append(
            dict(
                kind=g["kind"],
                episode=g["episode"],
                gold=g["gold"],
                size=len(rs),
                priority=priority,
                totals=[*total["Successful"], *total["Failed"]],
            )
        )
        usable.append(g)
    target = 48 if arm == "a" else (26 if n <= 2 else 29 if n == 8 else 34)
    selected = [usable[i] for i in ab.choose(constraints, False, detail_target=target)]
    if len(selected) < 16 or sum(g["kind"] == "detail" for g in selected) < 4:
        raise ValueError("Insufficient informative groups")
    ab.build(selected, "v26-" + ("judged" if arm == "a" else "b"), out, source)
    print(
        "selected",
        read(out / "balance.json")["counts"],
        "previously trained",
        sum(seen[g["id"]] > 0 for g in selected),
    )
    config = yaml.safe_load((hf.RUN / "inputs/round1/rl.yaml").read_text())
    if arm == "b":
        config.update(learning_rate=learning_rate, kl_beta=0.03)
    (out / "rl.yaml").write_text(yaml.safe_dump(config))
    write_json(
        out / "prepared.json",
        dict(adapter=checkpoint, judge=result["summary"], groups=len(selected)),
    )


def start_b():
    out = ROOT / "v26-b/round1"
    out.mkdir(exist_ok=True, parents=True)
    for name, path in [
        ("questions.parquet", ROOT / "v26-judged/round2/questions.parquet"),
        ("rollout.json", ROOT / "round1/rollout.json"),
    ]:
        if not (out / name).exists():
            shutil.copyfile(path, out / name)
    score(out.parent, "b", 1, "")


if __name__ == "__main__" and sys.argv[1:] == ["prepare-b"]:
    start_b()

WEIGHTS = {
    "fully right": 0.25,
    "fully right and within one frame": 0.20,
    "category accuracy": 0.10,
    "ViFailback step accuracy": 0.10,
    "exact frame": 0.10,
    "within one frame": 0.10,
    "success recall": 0.10,
    "failure recall": 0.05,
}
FLOORS = {"success recall": 82, "failure recall": 96.5, "four-line format": 99.5}


def budget(client, root, arm):
    submit = client.run_job

    def guarded(**kw):
        cost = sum(
            read(p).get("estimated_usd", 0)
            for p in root.glob("round*/*_job.json")
            if not (arm == "a" and p.parent.name == "round1")
        )
        reserve = int(kw["timeout"][:-1]) * (20 if kw["flavor"] == "h200x4" else 5) / 60
        if cost + reserve > (15 if arm == "a" else 48):
            raise ValueError(f"Compute budget guard at {cost} plus {reserve}")
        return submit(**kw)

    client.run_job = guarded


def stage_training(client, out, dest):
    journal = out / "uploaded.json"
    prior = read(journal) if journal.exists() else {}
    files = [
        (out / f, f"{dest}/{f}")
        for f in ("grpo_train.parquet", "manifest.json", "rl.yaml")
    ]
    for name in ("rl_v25_hf_train.py", "rl_v25_halo.py"):
        files.append((Path(__file__).with_name(name), f"code/{hf.EXPERIMENT}/{name}"))
    expected = {d: ab.sha256(p) for p, d in files}
    if any(expected.get(k) != v for k, v in prior.items()):
        raise ValueError("Staged training inputs have changed")
    missing = [(p, d) for p, d in files if d not in prior]
    if missing:
        hf.retry_read(client.batch_bucket_files, hf.BUCKET, add=missing)
    code = files[-2:]
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        paths = [(d, Path(tmp) / p.name) for p, d in code]
        hf.retry_read(
            client.download_bucket_files, hf.BUCKET, paths, raise_on_missing_files=True
        )
        for d, p in paths:
            if ab.sha256(p) != expected[d]:
                raise ValueError(f"Code verification failed for {d}")
    write_json(journal, expected)


def training_attempt(client, out, n):
    journal = out / "train_job.json"
    if not journal.exists() or read(journal).get("status") != "ERROR":
        return 1
    errors = out / "train_errors.log"
    if (
        not errors.exists()
        or "ModuleNotFoundError: No module named 'rl_v25_halo'"
        not in errors.read_text()
    ):
        return 1
    prefix = f"runs/{hf.EXPERIMENT}/round{n}"
    if not (out / "train_retry_job.json").exists():
        entries = hf.retry_read(
            lambda: list(
                client.list_bucket_tree(hf.BUCKET, prefix=prefix, recursive=True)
            )
        )
        if any(
            "/checkpoint-" in f.path or f.path.endswith("/result.json") for f in entries
        ):
            raise ValueError("Check existing training output before recovery")
    print(
        "Verified adapter loader. Resuming with the retry journal after",
        read(journal)["id"],
    )
    return 2


def train(client, root, n, prev):
    large = hf.EXPERIMENT in {"frame-ab-v1-v27", "frame-ab-v1-v28", "frame-ab-v1-v29"}
    out = root / f"round{n}"
    dest = f"inputs/{hf.EXPERIMENT}/round{n}"
    assert read(out / "prepared.json")["adapter"] == prev
    assert read(out / "manifest.json")["recipe"] == hf.EXPERIMENT
    stage_training(client, out, dest)
    if not (out / "result.json").exists():
        cmd = [
            "python3",
            f"/v25/code/{hf.EXPERIMENT}/rl_v25_hf_train.py",
            str(n),
            "4",
            prev.split("-")[-1] if prev else "0",
            hf.EXPERIMENT,
        ]
        job = hf.wait_job(
            client,
            root,
            "train",
            n,
            cmd,
            hf.HALO_IMAGE,
            "h200x4",
            "24m" if large else "20m",
            20.0,
            first_attempt=training_attempt(client, out, n),
        )
        hf.download(client, root, n, "render.json", "result.json")
        assert read(out / "result.json")["job_id"] == job["id"]
    (saved,) = read(out / "result.json")["checkpoints"]
    assert re.fullmatch(r"checkpoint-([1-9]|1[0-2])" if large else r"checkpoint-[1-6]", saved)
    return f"round{n}/{saved}"


def evaluate(client, root, n, checkpoint):
    out = root / f"round{n}"
    if not (out / "comparison.json").exists():
        generate(
            client, root, n, checkpoint, "dev", f"inputs/{ab.ORIGINAL}/dev.parquet"
        )
        hf.validate_generation(
            out / "dev.json",
            pq.read_table(hf.RUN / "dev.parquet").to_pylist(),
            3,
            checkpoint,
        )
        scores = ab.compare(hf.RUN / "round0/dev.json", out / "dev.json")
        write_json(out / "comparison.json", scores)
    return read(out / "comparison.json")


def decision(scores):
    change = round(sum(scores[k]["change"] * w for k, w in WEIGHTS.items()), 4)
    return {
        "weighted_change": change,
        "floors_pass": all(scores[k]["candidate"] >= v for k, v in FLOORS.items()),
    }


def round_run(client, arm, n, prev):
    hf.EXPERIMENT = "frame-ab-v1-v26-judged" if arm == "a" else "frame-ab-v1-v26-b"
    root = ROOT / ("v26-judged" if arm == "a" else "v26-b")
    out = root / f"round{n}"
    if not (out / "prepared.json").exists():
        if arm == "b" and n == 1:
            start_b()
        else:
            setup(client, arm, n, prev)
            score(root, arm, n, prev)
    checkpoint = train(client, root, n, prev)
    scores = evaluate(client, root, n, checkpoint)
    record = dict(round=n, checkpoint=checkpoint, **decision(scores))
    print("Evaluation", record)
    write_json(out / "decision.json", record)
    return record


def adaptive_judge():
    # Fall back during sustained overload, then probe the primary again.
    import threading
    import time

    request = judge.request
    lock = threading.Lock()
    errors = 0
    until = 0.0

    def safe_request(body, provider, keys):
        nonlocal errors, until
        if provider != "nebius":
            return request(body, provider, keys)
        if time.monotonic() < until:
            return {"provider": "skipped", "error": "primary cooldown"}
        result = request(body, provider, keys)
        with lock:
            errors = errors + 1 if "error" in result else 0
            if errors >= 4:
                until = time.monotonic() + 120
                errors = 0
        return result

    judge.request = safe_request


def as_question(r):
    parts = [dict(type="image", text=None) for _ in r["images"]]
    assert r["prompt"].startswith("<image>" * len(parts))
    parts.append(dict(type="text", text=r["prompt"][7 * len(parts) :]))
    return dict(
        id=r["row"],
        episode_id=r["episode"],
        task_type=r["tag"],
        answer=r["answer"],
        failure_category=r["failure_category"],
        split=r["split"],
        messages=[dict(role="user", content=parts, reasoning_content=None)],
        images=[dict(bytes=(DATA / p).read_bytes(), path=None) for p in r["images"]],
    )


def prepare_fresh(root, n):
    import time
    import hashlib
    import random

    out = root / f"round{n}"
    path = out / "questions.parquet"
    if path.exists():
        return
    out.mkdir(exist_ok=True, parents=True)
    source = read(DATA / "fresh.json")
    split = read(DATA / "split.json")
    old = pq.read_table(ROOT / "v26-judged/round2/questions.parquet")
    used = set()
    for p in root.glob("round*/questions.parquet"):
        used.update(pq.read_table(p, columns=["episode_id"])["episode_id"].to_pylist())
    # Only new recordings from the training partition enter the failure detail pool.
    for _ in range(90):
        ready = [
            x
            for x in source
            if x["episode"] not in used
            and all((DATA / p).exists() for p in x["images"])
        ]
        fail = [x for x in ready if x["outcome"] == "Failed"]
        success = [x for x in ready if x["outcome"] == "Successful"]
        if len(fail) >= 100 and len(success) >= 18:
            break
        time.sleep(20)
    if len(fail) < 70:
        raise ValueError("Fresh image pool incomplete")
    fresh = fail[:110] + success[:27]
    assert all(x["family"] in split["train"] and x["split"] == "train" for x in fresh)
    digest = lambda b: hashlib.sha256(b).digest()
    dev = {
        digest(im["bytes"])
        for q in pq.read_table(hf.RUN / "dev.parquet", columns=["images"]).to_pylist()
        for im in q["images"]
    }
    rows = [as_question(r) for r in fresh]
    assert not any(digest(im["bytes"]) in dev for q in rows for im in q["images"])
    # Re-sample outcomes for balance, preferring anchors not trained previously.
    history = ab.Counter(
        x["id"] for f in root.glob("round*/balance.json") for x in read(f)["groups"]
    )
    anchors = [q for q in old.to_pylist() if q["id"].startswith("guardian:")]
    random.Random(2600 + n).shuffle(anchors)
    anchors.sort(key=lambda q: history[q["id"]])
    for outcome, size in [("Successful", 80), ("Failed", 58)]:
        rows.extend(
            [q for q in anchors if q["answer"].startswith("Outcome: " + outcome)][:size]
        )
    assert len(rows) == len({q["episode_id"] for q in rows})
    print(
        "Fresh training questions", len(fresh), "total with Guardian anchors", len(rows)
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=old.schema), out / "tmp.parquet")
    (out / "tmp.parquet").replace(path)


def campaign(client, arm):
    root = ROOT / ("v26-judged" if arm == "a" else "v26-b")
    root.mkdir(exist_ok=True)
    budget(client, root, arm)
    adaptive_judge()
    prev = "round1/checkpoint-6" if arm == "a" else ""
    best = 0
    history = []
    if arm == "a":
        history.append(
            dict(
                round=1,
                checkpoint=prev,
                **decision(
                    read(ROOT / "comparisons.json")["v26-judged vs SFT epoch 2"]
                ),
            )
        )
        best = history[0]["weighted_change"]
    stale = 0
    for n in range(2, 4) if arm == "a" else range(1, 9):
        folder = root / f"round{n}"
        if arm == "b" and n > 1:
            prepare_fresh(root, n)
        current = (
            read(folder / "decision.json")
            if (folder / "decision.json").exists()
            else round_run(client, arm, n, prev)
        )
        history.append(current)
        prev = current["checkpoint"]
        if current["floors_pass"] and current["weighted_change"] > best + 0.1:
            best = current["weighted_change"]
            stale = 0
        elif n > 2:
            stale += 1
        top = max(
            (r for r in history if r["floors_pass"] and r["weighted_change"] > 0),
            key=lambda r: r["weighted_change"],
            default=None,
        )
        stop = not current["floors_pass"] or stale >= 2
        write_json(
            DATA / f"{arm}.json",
            dict(
                history=history,
                leader=top,
                stopped=stop,
                finished=stop or n == (3 if arm == "a" else 8),
            ),
        )
        if stop:
            break


if __name__ == "__main__" and sys.argv[1:] in (["a"], ["b"]):
    ab.guarded(lambda client: campaign(client, sys.argv[1]))

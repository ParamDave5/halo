"""V27 offline GRPO. Keep the A3 adapter immutable and train under a separate prefix."""

import sys
import random
import hashlib
import re
from pathlib import Path
from collections import Counter
from statistics import pvariance

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_v26_campaign as c
from rl_v26_campaign import ab, hf, d, pa, pq, read, write_json, judge

NAME = "frame-ab-v1-v27"
ROOT = hf.ROOT / "logs/rl_v27"
A3 = "frame-ab-v1-v26-judged"
INITIAL = "round0/checkpoint-6"


def prepare(n, *, failure_offset=0):
    folder = ROOT / f"round{n}"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "questions.parquet"
    if path.exists():
        return path
    items = read(c.DATA / "fresh.json")
    train = set(read(c.DATA / "split.json")["train"])
    assert all(r["family"] in train and r["split"] == "train" for r in items)
    random.Random(271213).shuffle(items)
    pos = [x for x in items if x["outcome"] == "Successful"]
    neg = [x for x in items if x["outcome"] == "Failed"]
    selected = pos[(n - 1) * 67 : n * 67] + neg[failure_offset + (n - 1) * 168 : failure_offset + n * 168]
    old = pq.read_table(c.ROOT / "v26-judged/round2/questions.parquet")
    guardian = [x for x in old.to_pylist() if x["id"].startswith("guardian:")]
    assert len(guardian) == 165 and len(selected) == 235
    rows = [c.as_question(r) for r in selected] + guardian
    assert len({x["episode_id"] for x in rows}) == 400
    hashes = lambda rows: {
        hashlib.sha256(i["bytes"]).digest() for q in rows for i in q["images"]
    }
    seen = hashes(rows)
    for p in (hf.RUN / "dev.parquet", c.DATA / "benchmark/round1/bench_ep.parquet"):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=32, columns=["images"]):
            if seen & hashes(batch.to_pylist()):
                raise ValueError("Evaluation frame overlap")
    random.Random(27 + n).shuffle(rows)
    tmp = folder / "questions.tmp"
    pq.write_table(pa.Table.from_pylist(rows, schema=old.schema), tmp)
    tmp.replace(path)
    print(
        "Verified training split", n, len(rows), "prompts", path.stat().st_size, "bytes"
    )
    return path


def stage(client, n):
    folder = ROOT / f"round{n}"
    path = prepare(n)
    if (folder / "stage.json").exists():
        assert read(folder / "stage.json")["questions"] == ab.sha256(path)
        return
    adds = [(path, f"inputs/{NAME}/round{n}/questions.parquet")]
    if n == 1:
        adapter = ROOT / INITIAL
        adapter.mkdir(parents=True, exist_ok=True)
        paths = [
            (f"runs/{A3}/round3/checkpoint-6/{f}", adapter / f)
            for f in ["adapter_config.json", "adapter_model.safetensors"]
        ]
        hf.bucket_transfer(
            client,
            "download_bucket_files",
            hf.BUCKET,
            paths,
            raise_on_missing_files=True,
        )
        assert paths[-1][1].stat().st_size == 30905864
        adds.extend((p, f"runs/{NAME}/{INITIAL}/{p.name}") for _, p in paths)
        adds.append(
            (
                Path(__file__).with_name("rl_v25_hf_worker.py"),
                f"code/{NAME}/rl_v25_hf_worker.py",
            )
        )
    hf.retry_read(client.batch_bucket_files, hf.BUCKET, add=adds)
    if n == 1:
        verify = folder / "verify"
        verify.mkdir(exist_ok=True)
        hf.bucket_transfer(
            client,
            "download_bucket_files",
            hf.BUCKET,
            [(remote, verify / p.name) for p, remote in adds[1:]],
            raise_on_missing_files=True,
        )
        assert all(ab.sha256(verify / p.name) == ab.sha256(p) for p, _ in adds[1:])
    write_json(
        folder / "stage.json",
        dict(questions=ab.sha256(path), files={r: ab.sha256(p) for p, r in adds}),
    )


def rollout(client, n, prev):
    stage(client, n)
    out = ROOT / f"round{n}"
    if not (out / "rollout.json").exists():
        code = f"""import sys
sys.path.insert(0,'/v25/code/{NAME}')
import rl_v25_hf_worker as w
w.EXPERIMENT={NAME!r}
out=w.BUCKET/'runs'/w.EXPERIMENT/'round{n}'
out.mkdir(exist_ok=True,parents=True)
w.generate('rollout',{n},{prev!r},out,w.BUCKET/'inputs'/w.EXPERIMENT/'round{n}/questions.parquet',rollout_samples=10)
"""
        hf.wait_job(
            client,
            ROOT,
            "rollout",
            n,
            c.INFER + [code],
            hf.VLLM_MIRROR,
            "h200",
            "22m",
            5.0,
        )
        hf.download(client, ROOT, n, "rollout.json")
    hf.validate_generation(
        out / "rollout.json",
        pq.read_table(out / "questions.parquet").to_pylist(),
        10,
        prev,
    )


if __name__ == "__main__" and sys.argv[1:] == ["prepare"]:
    prepare(1)

if __name__ == "__main__" and sys.argv[1:] == ["stage"]:
    ab.guarded(lambda client: stage(client, 1))

TARGETS = {"outcome": 24, "diagnosis": 24, "frame": 20, "correction": 16, "format": 12}


def inspect(q, s):
    text = s["output"] or ""
    ds = d.dataset(q["answer"])
    prompt = "".join(x["text"] or "<image>" for x in q["messages"][0]["content"])
    answer = dict(s, prompt=prompt, gold=q["answer"], n_frames=len(q["images"]))
    pred = d.parse(text, ds)
    gold = d.parse(q["answer"], ds)
    why = d.gate(answer, require_reasoning=False)
    valid_outcome = pred["outcome"] == gold["outcome"]
    valid_category = pred["category"] in d.categories(prompt, ds)
    lines = [x for x in text.splitlines() if x.strip()]
    complete = all(len(v) == 1 and v[0].strip() for v in pred["vals"].values())
    refs = True
    if ds == "vif" and gold["outcome"] == "Failed":
        refs = bool(
            pred["step"]
            and 1 <= pred["step"] <= d.n_steps(prompt)
            and pred["image"]
            and ab.frame_score(
                pred["one"]["Where it failed"], pred["image"], len(q["images"])
            )
        )
    fmt = round(
        0.25 * (complete and len(lines) == 4)
        + 0.15 * valid_outcome
        + 0.25 * valid_category
        + 0.20 * refs
        + 0.15
        * (
            len(lines) == 4
            and all(
                line.lower().strip().startswith(key.lower() + ":")
                for line, key in zip(lines, d.KEYS[ds])
            )
        ),
        6,
    )
    valid = not why and valid_outcome
    return dict(
        pred=pred, valid=valid, why=why, fmt=fmt, right=d.correct(answer) == "right"
    )


def mix(task, a):
    if not a["valid"]:
        return 0.0
    return round(0.9 * task + 0.1 * a["fmt"], 8)


def corrupt(q, s, index):
    # A single local change to a verified positive. Never use this in evaluation.
    text = s["output"]
    if index % 2:
        text += "\nLow-level fix: Hold still."
    else:
        text = re.sub(
            r"(?im)^(failure category\s*:[^\n]*)", r"\1 and alignment", text, count=1
        )
    negative = dict(s, output=text)
    if not inspect(q, negative)["why"]:
        raise ValueError("Invalid format contrast")
    return negative


def collect(qs, rows):
    pool = []
    for r in rows:
        q = qs[r["id"]]
        ds = d.dataset(q["answer"])
        gold = d.parse(q["answer"], ds)
        choices = r["samples"]
        info = [inspect(q, s) for s in choices]
        base = dict(
            id=q["id"],
            question=q,
            episode=q["episode_id"],
            gold=gold["outcome"],
            frame_signal=False,
            synthetic=False,
        )

        def group(kind, idx):
            return dict(
                base,
                kind=kind,
                choices=[choices[i] for i in idx],
                info=[info[i] for i in idx],
                said=[info[i]["pred"]["outcome"] for i in idx],
            )

        ok = [i for i, a in enumerate(info) if a["valid"]]
        if ok and len(ok) < len(choices):
            g = group("outcome", range(len(choices)))
            g["v27"] = [mix(1, a) for a in info]
            pool.append(g)
        good = [i for i in ok if info[i]["right"] and info[i]["fmt"] == 1]
        bad = [
            i
            for i, a in enumerate(info)
            if a["why"]
            and a["pred"]["outcome"] == gold["outcome"]
            and choices[i]["finish_reason"] == "stop"
            and choices[i]["output"].strip()
        ]
        if good and bad:
            g = group("format", (good + bad)[:10])
            g["v27"] = [float(a["valid"]) for a in g["info"]]
            pool.append(g)
        elif len(good) >= 5 and ds == "vif":
            g = group("format", good[:9])
            g["synthetic"] = True
            index = int(hashlib.sha256(q["id"].encode()).hexdigest(), 16)
            g["choices"].append(corrupt(q, g["choices"][0], index))
            g["said"].append(gold["outcome"])
            g["v27"] = [1.0] * len(g["info"]) + [0.0]
            pool.append(g)
        if (
            ds == "vif"
            and gold["outcome"] == "Failed"
            and gold["step"]
            and gold["image"]
            and len(ok) >= 2
        ):
            g = group("detail", ok)
            g["signals"] = list(c.signals(g, "a"))
            pool.append(g)
    return pool


def classify(pool, scores):
    result = []
    for g in pool:
        if g["kind"] == "detail":
            rs = []
            for i, (k, t, f) in enumerate(g["signals"]):
                rs.append(
                    mix(
                        c.reward("a", k, t, f, scores.get((g["id"], i), {})),
                        g["info"][i],
                    )
                )
            if min(rs) == max(rs):
                continue
            g["v27"] = rs
            signals = g["signals"]
            correct = [i for i, (k, t, f) in enumerate(signals) if k and t]
            types = []
            if len({(k, t) for k, t, _ in signals}) > 1:
                types.append("diagnosis")
            if len({signals[i][2] for i in correct}) > 1:
                types.append("frame")
            if (
                len(
                    {
                        scores.get((g["id"], i), {}).get("corrective_action")
                        for i in correct
                    }
                    - {None}
                )
                > 1
            ):
                types.append("correction")
            for kind in types:
                result.append(dict(g, kind=kind, frame_signal=kind == "frame"))
        else:
            result.append(g)
    return result


def pick(groups, seen):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Slack variables let outcome coverage increase when 24 groups cannot balance the failures.
    size = len(groups)
    kinds = list(TARGETS)
    rows = []
    low = []
    high = []

    def add(row, lo, hi, slack=None):
        rows.append([*row, *[int(k == slack) for k in kinds]])
        low.append(lo)
        high.append(hi)

    totals = []
    for g in groups:
        t = ab.advantage_totals([dict(g, advantages=d.advantages_v25(g["v27"]))])
        totals.append([*t["Successful"], *t["Failed"]])
    raw = np.array(totals).T
    for matrix in [raw, raw * np.array([10 / len(g["v27"]) for g in groups])]:
        for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)):
            for a, b in [(i, j), (j, i)]:
                add(matrix[a] - 2 * matrix[b], -np.inf, 0)
    for ep in sorted({g["episode"] for g in groups}):
        add([int(g["episode"] == ep) for g in groups], 0, 1)
    for k in kinds:
        indicator = [int(g["kind"] == k) for g in groups]
        add(indicator, TARGETS[k], np.inf, k)
        add(indicator, 1 if k != "format" else 6, 12 if k == "format" else 96)
    for y in ["Successful", "Failed"]:
        add([int(g["kind"] == "outcome" and g["gold"] == y) for g in groups], 1, 96)
    add([1] * size, 96, 96)
    objective = [
        int(g["synthetic"]) * 2
        + int(g["id"] in seen) * 3
        - 0.06 * len(g["choices"])
        - 0.1 * pvariance(g["v27"])
        for g in groups
    ] + [100, 100, 100, 100, 300]
    result = milp(
        objective,
        integrality=np.ones(len(objective)),
        bounds=Bounds(0, [1] * size + [96] * len(kinds)),
        constraints=LinearConstraint(np.array(rows), low, high),
        options={"time_limit": 45, "mip_rel_gap": 0.001},
    )
    if result.x is None:
        raise ValueError(f"Could not find balanced batch: {result.message}")
    selected = [g for g, v in zip(groups, result.x[:size]) if v > 0.5]
    assert len({g["episode"] for g in selected}) == len(selected) == 96
    return selected


def dry_run():
    from rl_v25_hf_train import validate_dataset

    src = c.ROOT / "v26-b/round4"
    qs = {q["id"]: q for q in pq.read_table(src / "questions.parquet").to_pylist()}
    rows = ab.result_rows(src / "rollout.json")
    for row in rows:
        row["samples"] += row["samples"][
            :2
        ]  # padding solely for a shape test on cached rollouts
    pool = collect(qs, rows)
    scores = {
        (r["id"], r["index"]): r["scores"]
        for r in read(c.DATA / "judge/b4.json")["rows"]
    }
    selected = pick(classify(pool, scores), set())
    out = ROOT / "dry"
    ab.build(selected, "v27", out, src / "rollout.json", samples=10)
    validate_dataset(
        out / "grpo_train.parquet", read(out / "manifest.json"), experiment=NAME
    )
    print(
        "dry only",
        Counter(g["kind"] for g in selected),
        sum(len(g["choices"]) for g in selected),
    )
    for g in selected:
        assert len(g["choices"]) == len(g["v27"]) <= 10 and min(g["v27"]) < max(
            g["v27"]
        )
        if g["kind"] == "format":
            assert all(
                (r == 1)
                == (
                    inspect(g["question"], s)["valid"]
                    and inspect(g["question"], s)["right"]
                )
                for r, s in zip(g["v27"], g["choices"])
            )
    for k in (0, 1):
        for t in (0, 1):
            if not k * t:
                assert c.reward(
                    "a", k, t, 1, dict(corrective_action=1, grounding=1, consistency=1)
                ) < c.reward("a", 1, 1, 0, {})
    write_json(out / "passed.json", dict(groups=96, padded=True))


if __name__ == "__main__" and sys.argv[1:] == ["dry"]:
    dry_run()


def guard(client):
    hf.EXPERIMENT = NAME
    assert read(ROOT / "dry/passed.json") == dict(groups=96, padded=True)
    submit = client.run_job

    def limited(**kw):
        cost = sum(
            read(f).get("estimated_usd", 0) for f in ROOT.glob("round*/*job.json")
        )
        reserve = (20 if kw["flavor"] == "h200x4" else 5) * int(kw["timeout"][:-1]) / 60
        if cost + reserve > 31:
            raise ValueError(
                f"v27 HF compute limit: {cost} used, need {reserve} in reserve"
            )
        return submit(**kw)

    client.run_job = limited


if __name__ == "__main__" and sys.argv[1:] == ["start"]:

    def start(client):
        guard(client)
        rollout(client, 1, INITIAL)

    ab.guarded(start)


def score_round(n, prev, *, arm="v27", lr=2e-5):
    out = ROOT / f"round{n}"
    source = out / "rollout.json"
    questions = {
        q["id"]: q for q in pq.read_table(out / "questions.parquet").to_pylist()
    }
    assert len(questions) == 400
    hf.validate_generation(source, questions.values(), 10, prev)
    pool = collect(questions, ab.result_rows(source))
    judge.OUT = ROOT / "judge"
    label = f"r{n}"
    work = []
    positions = {}
    for g in pool:
        if g["kind"] != "detail":
            continue
        unique = {}
        for i, (k, t, _) in enumerate(g["signals"]):
            if k and t:
                s = g["choices"][i]
                code = hashlib.sha256(judge.payload(g["question"], s)).digest()
                if code not in unique:
                    unique[code] = i
                    work.append((g["id"], i, g["question"], s))
                positions[g["id"], i] = (g["id"], unique[code])
    assert 1 <= len(work) <= 1680
    file = judge.OUT / f"{label}.json"
    if not file.exists():
        judge.run(label, work, hf.credentials(hf.ROOT / "param.env"))
    result = read(file)
    ratings = {(r["id"], r["index"]): r["scores"] for r in result["rows"]}
    assert ratings.keys() == set(positions.values())
    scores = {k: ratings[v] for k, v in positions.items()}
    seen = {
        x["id"]
        for i in range(1, n)
        for x in read(ROOT / f"round{i}/balance.json")["groups"]
    }
    groups = pick(classify(pool, scores), seen)
    synthetic = []
    for g in groups:
        if g["synthetic"]:
            assert g["kind"] == "format" and g["v27"][-1] == 0 and g["v27"][0] == 1
            assert inspect(g["question"], g["choices"][-1])["why"]
            synthetic.append(g["id"])
        assert 2 <= len(g["choices"]) == len(g["v27"]) <= 10
        assert 0 <= min(g["v27"]) < max(g["v27"]) <= 1
    total = sum(len(g["choices"]) for g in groups)
    if total < 800:
        raise ValueError("Fewer than ten full optimizer batches")
    if arm != "v27":
        for g in groups:
            g[arm] = g["v27"]
    ab.build(groups, arm, out, source, samples=10)
    config = c.yaml.safe_load((hf.RUN / "inputs/round1/rl.yaml").read_text())
    config.update(gradient_accumulation_steps=20, learning_rate=lr, kl_beta=0.03)
    (out / "rl.yaml").write_text(c.yaml.safe_dump(config))
    audit = dict(
        adapter=prev,
        judge=result["summary"],
        groups=len(groups),
        answers=total,
        synthetic_negative_ids=synthetic,
        counts=dict(Counter(g["kind"] for g in groups)),
        eligible=len(positions),
    )
    write_json(out / "prepared.json", audit)
    print(
        "selected",
        audit["counts"],
        total,
        "answers",
        len(synthetic),
        "synthetic negatives",
    )


def review(scores, baseline, prior):
    stats = c.decision(scores)
    changes = {
        key: round(scores[key]["candidate"] - baseline[key]["candidate"], 3)
        for key in c.WEIGHTS
    }
    reasons = []
    if not stats["floors_pass"]:
        reasons.append("Recall or format floor missed")
    if changes["fully right"] < -1:
        reasons.append("More than one point below A3 on diagnosis")
    if changes["fully right and within one frame"] < -1:
        reasons.append("More than one point below A3 on joint accuracy")
    if prior and stats["weighted_change"] <= max(r["weighted_change"] for r in prior):
        reasons.append("Weighted development score no longer improving")
    return dict(**stats, vs_a3=changes, stop_reasons=reasons)


def benchmark(client, n, prev):
    out = ROOT / f"round{n}"
    if not (out / "benchmark.json").exists():
        code = f"""import rl_v25_hf_worker as w, tempfile,shutil
from pathlib import Path
w.EXPERIMENT={NAME!r}
target=w.BUCKET/'runs'/w.EXPERIMENT/'round{n}'
with tempfile.TemporaryDirectory() as tmp:
    w.generate('dev',0,{prev!r},Path(tmp),w.BUCKET/'inputs/v26-final-b-r1/bench_ep.parquet')
    shutil.copyfile(Path(tmp)/'dev.json',target/'benchmark.json')
"""
        hf.wait_job(
            client,
            ROOT,
            "benchmark",
            n,
            c.INFER + [code],
            hf.VLLM_MIRROR,
            "h200",
            "20m",
            5.0,
        )
        hf.download(client, ROOT, n, "benchmark.json")
    base = c.DATA / "benchmark/round1"
    hf.validate_generation(
        out / "benchmark.json",
        pq.read_table(base / "bench_ep.parquet").to_pylist(),
        3,
        prev,
    )
    for tag, f in [
        ("sft", base / "sft.json"),
        ("a3", c.DATA / "explore-a3/round1/dev.json"),
    ]:
        write_json(
            out / f"benchmark_vs_{tag}.json", ab.compare(f, out / "benchmark.json")
        )


def campaign(client):
    guard(client)
    c.adaptive_judge()
    prev = INITIAL
    baseline = read(c.ROOT / "v26-judged/round3/comparison.json")
    history = []
    for n in range(1, 4):
        out = ROOT / f"round{n}"
        if not (out / "decision.json").exists():
            if not (out / "prepared.json").exists():
                rollout(client, n, prev)
                score_round(n, prev)
            saved = c.train(client, ROOT, n, prev)
            scores = c.evaluate(client, ROOT, n, saved)
            record = dict(
                round=n, checkpoint=saved, **review(scores, baseline, history)
            )
            write_json(out / "decision.json", record)
        record = read(out / "decision.json")
        history.append(record)
        prev = record["checkpoint"]
        print("Dev", record)
        if record["stop_reasons"]:
            break
    eligible = [r for r in history if not r["stop_reasons"]]
    leader = max(eligible or history, key=lambda r: r["weighted_change"])
    write_json(
        ROOT / "selection.json",
        dict(history=history, benchmark_candidate=leader, eligible=bool(eligible)),
    )
    benchmark(client, leader["round"], leader["checkpoint"])
    write_json(
        ROOT / "finished.json",
        dict(rounds=len(history), candidate=leader, eligible=bool(eligible)),
    )


if __name__ == "__main__" and sys.argv[1:] == ["run"]:
    ab.guarded(campaign)

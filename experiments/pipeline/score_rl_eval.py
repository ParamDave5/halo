"""Paired evaluation of the RL checkpoint against epoch 2 (Dec 12; plan in docs/RL_Judge_Review_2026-12-11.md). Local, free.

Both models answered every question 3 times (pm_eval.py --samples 3, temperature 0.7, seed 0). Per question and model,
each metric is the mean over the 3 answers; the change is RL minus epoch 2 on the same questions, with a 95% paired
bootstrap interval resampled by episode (ViFailback: the recording; Guardian: the row, which has no episode id).
Four-line sets only: the converted benchmark (headline), ViFailback dev, the Guardian test splits and the held-out RL
questions. The benchmark in its original wording needs its own scorer (free-text judge) and is not scored here.

Decision rule (fixed before results): primary metrics improved if the whole interval is above 0; regression checks
pass if the whole interval is above -2 points, regress if it is below -2, else inconclusive.

    python -I pipeline/score_rl_eval.py logs/pm_eval_ep2_rl3s.json logs/pm_eval_rl_rl3s.json OUT.json
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_v25_balance import result_rows
import deterministic_reward as D                                                  # noqa: E402

SETS = ("bench_ep.parquet", "dev.parquet", "guardian_test.parquet", "heldout_v24.parquet")
PRIMARY = ("success recall", "Guardian success recall", "UR5 planning success recall")
CHECKS = ("failure recall", "category accuracy", "ViFailback step accuracy", "four-line format")

V25_DEV_METRICS = ("success recall", "fully right", "successful answer share") + CHECKS


def dev_report(baseline, candidate, dev_rule, previous=None):
    metrics = {}
    for path in (baseline, candidate):
        metrics[path] = {f"dev.parquet|{r['id']}": question_metrics(r, r["id"], v25=True) for r in result_rows(path)}
    scores = {key: paired(metrics[baseline], metrics[candidate], key) for key in V25_DEV_METRICS}
    if any(value is None for value in scores.values()):
        raise ValueError("Dev answers must cover both outcomes and ViFailback failure steps")
    comparison = previous["scores"] if previous else None
    # Watch for collapse against the policy that generated the round.
    drift = {}
    for key, direction in (("successful answer share", 1), ("failure recall", -1), ("four-line format", -1)):
        current = scores[key]["RL"]
        before = comparison[key]["RL"] if comparison else scores[key]["epoch 2"]
        if round(direction * (current - before), 2) > 2:
            drift[key] = round(current - before, 2)
    field = {"point": "change", "interval": "low"}[dev_rule]
    return {"scores": scores, "drift": drift, "rule": dev_rule,
            "eligible": not drift and all(scores[key][field] >= -2 for key in CHECKS)}



def episode(key):
    """Bootstrap unit for a "<set>|<question id>" key: the ViFailback recording, else the question itself."""
    st, qid = key.split("|", 1)
    m = re.match(r"(vifep:[^:]+)", qid)
    return f"{st}|{m.group(1)}" if m else key


def per_answer(row, s, *, v25=False):
    a = {"prompt": row["prompt"], "gold": row["answer"], "output": s["output"], "reasoning": s["reasoning"],
         "finish_reason": s["finish_reason"], "n_frames": row["prompt"].count("<image>")}
    ds = D.dataset(a["gold"])
    p, g = D.parse(a["output"], ds), D.parse(a["gold"], ds)
    lines = [x for x in (a["reasoning"] or "").splitlines() if D.OBS_LINE.match(x.strip())]
    out = {"format": float(not D.gate(a)), "right": float(D.correct(a) == "right"),
           "outcome": float(p["outcome"] == g["outcome"]), "category": float(p["category"] == g["category"]),
           "reasoning chars": len(a["reasoning"] or ""), "observation lines": len(lines),
           "images cited": len(set(D.image_refs(a["reasoning"])))}
    if v25:
        out["format"] = float(not D.gate(a, require_reasoning=False))
        out["right"] *= out["format"]
    out["said successful"] = float(p["outcome"] == "Successful")
    out["gold"] = g["outcome"]
    if ds == "vif" and g["outcome"] == "Failed":
        out["step"] = float(p["step"] == g["step"])
    return out


def question_metrics(row, qid, *, v25=False):
    ans = [per_answer(row, s, v25=v25) for s in row["samples"]]
    mean = lambda k: sum(x[k] for x in ans) / len(ans)
    m = {"four-line format": mean("format"), "fully right": mean("right"), "category accuracy": mean("category"),
         "reasoning chars": mean("reasoning chars"), "observation lines": mean("observation lines"),
         "images cited": mean("images cited")}
    if v25:
        m["successful answer share"] = mean("said successful")
    gold = ans[0]["gold"]
    key = "success recall" if gold == "Successful" else "failure recall"
    m[key] = mean("outcome")
    if gold == "Successful" and qid.startswith("guardian"):
        m["Guardian success recall"] = mean("outcome")
        if ":ur5fail" in qid and ":planning" in qid:
            m["UR5 planning success recall"] = mean("outcome")
    if "step" in ans[0]:
        m["ViFailback step accuracy"] = mean("step")
    return m


def paired(ep2, rl, metric, n_boot=2000, seed=0):
    """(epoch 2, RL, change, low, high) in points; bootstrap by episode."""
    by_ep = defaultdict(list)
    for qid in ep2:
        if metric in ep2[qid] and metric in rl.get(qid, {}):
            by_ep[episode(qid)].append((ep2[qid][metric], rl[qid][metric]))
    if not by_ep:
        return None
    eps = list(by_ep)
    flat = [x for e in eps for x in by_ep[e]]
    a, b = sum(x for x, _ in flat) / len(flat), sum(y for _, y in flat) / len(flat)
    rng, diffs = random.Random(seed), []
    for _ in range(n_boot):
        pick = [x for e in rng.choices(eps, k=len(eps)) for x in by_ep[e]]
        diffs.append(sum(y - x for x, y in pick) / len(pick))
    diffs.sort()
    scale = 100 if metric not in ("reasoning chars", "observation lines", "images cited") else 1
    return {"n": len(flat), "epoch 2": round(a * scale, 2), "RL": round(b * scale, 2), "change": round((b - a) * scale, 2),
            "low": round(diffs[int(0.025 * n_boot)] * scale, 2), "high": round(diffs[int(0.975 * n_boot)] * scale, 2)}


def verdict(metric, r):
    if r is None:
        return "n/a"
    if metric in PRIMARY or metric == "fully right":
        return "improved" if r["low"] > 0 else "worse" if r["high"] < 0 else "no clear change"
    if metric in CHECKS:
        return "pass" if r["low"] > -2 else "REGRESSION" if r["high"] < -2 else "inconclusive"
    return ""


def main(ep2_path, rl_path, out_path):
    e, r = json.load(open(ep2_path)), json.load(open(rl_path))
    load = lambda d, sets: {f"{s}|{x['id']}": question_metrics(x, x["id"]) for s in sets for x in d[s] if x.get("samples")}
    metrics = ("fully right",) + PRIMARY + CHECKS + ("reasoning chars", "observation lines", "images cited")
    out = {}
    for st in SETS + ("all four-line sets",):
        sets = SETS if st == "all four-line sets" else (st,)
        ep2, rl = load(e, sets), load(r, sets)
        out[st] = {}
        for m in metrics:
            res = paired(ep2, rl, m)
            if res:
                res["verdict"] = verdict(m, res)
                out[st][m] = res
    Path(out_path).write_text(json.dumps(out, indent=1))
    for st, ms in out.items():
        print(f"\n== {st}")
        for m, x in ms.items():
            print(f"  {m:30s} n={x['n']:4d}  ep2 {x['epoch 2']:7.2f}  RL {x['RL']:7.2f}  change {x['change']:+6.2f} "
                  f"[{x['low']:+.2f}, {x['high']:+.2f}]  {x['verdict']}")


if __name__ == "__main__":
    main(*sys.argv[1:4])

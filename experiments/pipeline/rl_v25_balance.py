"""Score v25 rollouts and check advantage balance before training."""
import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deterministic_reward as D
from rl_signs import advantage_totals

LIMIT = 2.0
OUTCOMES = ("Successful", "Failed")


def result_rows(path):
    result = json.loads(Path(path).read_text())
    splits = [rows for rows in result.values() if isinstance(rows, list)]
    if len(splits) != 1 or any(key.startswith("error") for key in result):
        raise ValueError(f"Expected one successful generation split in {path}")
    return splits[0]


def score_group(row, results_name, flags=None):
    rewards, outcomes = [], []
    ds = D.dataset(row["answer"])
    for k, sample in enumerate(row["samples"]):
        answer = {"prompt": row["prompt"], "gold": row["answer"], "output": sample["output"],
                  "reasoning": sample["reasoning"], "finish_reason": sample["finish_reason"],
                  "n_frames": row["prompt"].count("<image>")}
        if flags is not None:
            key = f"{results_name}|{row['id']}|{k}"
            scores = flags.get(key)
            if (not isinstance(scores, dict) or set(scores) != {"grounding", "consistency"}
                    or any(type(value) is not int or value not in (0, 1) for value in scores.values())):
                raise ValueError(f"Missing or invalid judge scores for {key}")
            answer.update(judge_grounding=scores["grounding"], judge_consistency=scores["consistency"])
        rewards.append(D.reward_v25(answer)[0])
        outcomes.append(D.parse(answer["output"], ds)["outcome"])
    return {"id": row["id"], "gold": D.parse(row["answer"], ds)["outcome"], "said": outcomes,
            "rewards": rewards, "advantages": D.advantages_v25(rewards)}


def score_round(results_path, judge_flags=None):
    flags = json.loads(Path(judge_flags).read_text()) if judge_flags else None
    rows = result_rows(results_path)
    if not rows or any("error" in row or len(row.get("samples", [])) != 8 for row in rows):
        raise ValueError("Every question must have eight generated answers")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question IDs in generation results")
    if flags is not None and (not isinstance(flags, dict) or len(flags) != 8 * len(rows)):
        raise ValueError("Expected judge scores for exactly the generated answers")
    groups = [score_group(row, Path(results_path).name, flags) for row in rows]
    return groups


def lean(a, b):
    if math.isclose(max(a, b), 0, abs_tol=1e-12):
        return 1.0
    return max(a, b) / min(a, b) if min(a, b) > 1e-12 else math.inf


def balance(groups, limit=LIMIT):
    totals = advantage_totals(groups)
    success, failure = (totals[outcome] for outcome in OUTCOMES)
    ratios = {outcome: lean(*totals[outcome]) for outcome in OUTCOMES}
    ratios.update(positive=lean(success[0], failure[0]), negative=lean(success[1], failure[1]))
    blocked = any(r > limit and not math.isclose(r, limit) for r in ratios.values())
    report = {"totals": {outcome: dict(zip(("positive", "negative"), totals[outcome])) for outcome in OUTCOMES},
              "ratios": {key: v if math.isfinite(v) else "inf" for key, v in ratios.items()}}
    return report, blocked


def prove_blocked(results_path):
    """Bound each balance violation over every binary judge assignment, using integer rewards."""
    import numpy as np

    bounds = np.zeros(2, dtype=np.int64)
    rows = result_rows(results_path)
    for row in rows:
        if "error" in row or len(row.get("samples", [])) != 8:
            raise ValueError("The balance proof requires eight generated answers per question")
        ds = D.dataset(row["answer"])
        answers = [{"prompt": row["prompt"], "gold": row["answer"], "n_frames": row["prompt"].count("<image>"),
                    **{k: s[k] for k in ("output", "reasoning", "finish_reason")}} for s in row["samples"]]
        options = {0.0: (0,), 0.5: (40, 45, 50), 1.0: (80, 90, 100)}
        rewards = np.asarray(list(product(*(options[D.answer_score(a)] for a in answers))))
        # Advantages are in hundredths of a reward divided by the group size of eight.
        advantages = 8 * rewards - rewards.sum(axis=1, keepdims=True)
        outcomes = np.asarray([D.parse(a["output"], ds)["outcome"] for a in answers])
        success = advantages[:, outcomes == "Successful"]
        failure = advantages[:, outcomes == "Failed"]
        success_pos = np.maximum(success, 0).sum(axis=1)
        success_neg = np.maximum(-success, 0).sum(axis=1)
        failure_neg = np.maximum(-failure, 0).sum(axis=1)
        bounds += ((success_pos - 2 * success_neg).min(), (failure_neg - 2 * success_neg).min())
    return {"questions": len(rows), "limit": LIMIT, "blocked": bool((bounds > 0).any()),
            "minimum excess": {"Successful positive over twice Successful negative": int(bounds[0]) / 800,
                               "Failed negative over twice Successful negative": int(bounds[1]) / 800}}


def reweight(group, weight):
    if not math.isfinite(weight) or not 0.5 <= weight <= 2.0:
        raise ValueError(f"Invalid weight for {group['id']}: {weight}")
    raw = group["rewards"]
    rewards = [weight * r for r in raw]
    return {**group, "rubric_rewards": raw, "weight": weight, "rewards": rewards,
            "advantages": D.advantages_v25(rewards)}


def fit_group_weights(groups):
    retained = [group for group in groups if group["advantages"] is not None]
    metrics = []
    for group in retained:
        by_outcome = advantage_totals([group])
        metrics.append([*by_outcome["Successful"], *by_outcome["Failed"]])
    solver_python = os.environ.get("RL_V25_SOLVER_PYTHON", "/usr/bin/python3")
    run = subprocess.run([solver_python, "-I", str(Path(__file__).with_name("rl_v25_weights.py"))],
                         input=json.dumps(metrics), capture_output=True, check=False, text=True)
    if run.returncode:
        raise ValueError(f"Weight solver failed: {run.stderr.strip()}")
    solution = json.loads(run.stdout)
    if solution is None:
        return None
    weights = dict(zip((group["id"] for group in retained), solution["weights"], strict=True))
    if not math.isclose(sum(weights.values()), len(weights), abs_tol=1e-8):
        raise ValueError("Solved weights must average 1")
    return {"target": solution["target"], "weights": weights,
            "effective_groups": len(weights) ** 2 / sum(w ** 2 for w in weights.values())}


def score(results_path, out_path, judge_flags=None, weights_path=None):
    groups = score_round(results_path, judge_flags)
    kept = sum(g["advantages"] is not None for g in groups)
    weighting = None
    if weights_path:
        unweighted, _ = balance(groups)
        weighting = fit_group_weights(groups)
        Path(weights_path).write_text(json.dumps(weighting, indent=2) + "\n")
        if weighting:
            groups = [reweight(g, weighting["weights"][g["id"]]) if g["advantages"] is not None else g
                      for g in groups]
    by_outcome, flagged = balance(groups)
    report = {"questions": len(groups), "kept": kept, "dropped": len(groups) - kept, "balance": by_outcome,
              "limit": LIMIT, "blocked": flagged or kept == 0 or (bool(weights_path) and weighting is None),
              "reward histogram": dict(sorted(Counter(round(x, 2) for g in groups for x in g["rewards"]).items()))}
    if weights_path:
        report.update(unweighted_balance=unweighted, weighting=weighting)
    Path(out_path).write_text(json.dumps({"report": report, "groups": groups}, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("out")
    parser.add_argument("--judge-flags")
    args = parser.parse_args()
    report = score(args.results, args.out, args.judge_flags)
    print(json.dumps(report, indent=2))
    sys.exit(int(report["blocked"]))

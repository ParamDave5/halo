"""Build one image-based Offline GRPO smoke from the saved, disjoint v25 rollouts."""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deterministic_reward as D
import guardian
from build_grpo_dataset import FEATURES, sha256
from episode_rows import guardian_row
from rl_signs import advantage_totals
from rl_v25_balance import balance, result_rows, score_group
from rl_v25_round import EPOCH2, ROOT, read_json, validate_generation, write_json

SAVED = ROOT / "logs/rl_v25/run"


def verify_reference(row, question):
    """Cross-check the known annotation against the exact original question and image bytes."""
    _, source, kind, _ = row["id"].split(":", 3)
    ref = next(r for r in guardian.load(source, kind) if r["row"] == row["id"])
    if guardian_row(ref)["answer"] != row["answer"] or ref["episode"] != question["episode_id"]:
        raise ValueError(f"Reference does not match the original annotation: {row['id']}")
    original = [Path(image).read_bytes() for image in ref["images"]]
    if original != [image["bytes"] for image in question["images"]]:
        raise ValueError(f"Reference frames differ: {row['id']}")


def make_groups(path, questions, flags_path, model=EPOCH2, reference_check=verify_reference):
    flags = read_json(flags_path) if flags_path else None
    validate_generation(path, questions.values(), 8, model)
    groups = []
    for row in result_rows(path):
        q = questions[row["id"]]
        ds = D.dataset(row["answer"])
        gold = D.parse(row["answer"], ds)["outcome"]
        said, correct = [], []
        samples = row["samples"]
        for s in samples:
            said.append(D.parse(s["output"], ds)["outcome"])
            correct.append(float(said[-1] == gold and not D.gate(
                {"gold": row["answer"], "prompt": row["prompt"], **s}, require_reasoning=False)))
        anchor = not any(correct) and reference_check(row, q) is not False
        if anchor:
            samples = [*samples, {"output": row["answer"], "reasoning": ""}]
            correct.append(1.0)
            said.append(gold)
        choices = [("outcome", samples, correct, said, anchor)]
        if flags:
            detail = score_group(row, path.name, flags)
            valid_indices = [i for i, is_correct in enumerate(correct[:8]) if is_correct]
            choices.append(("detail", [samples[i] for i in valid_indices],
                            [detail["rewards"][i] for i in valid_indices], [gold] * len(valid_indices), False))
        for kind, completions, rewards, labels, anchor in choices:
            advantages = D.advantages_v25(rewards) if len(rewards) > 1 else None
            if advantages is None:
                continue
            groups.append({"id": row["id"], "episode": q["episode_id"], "kind": kind, "anchor": anchor,
                           "gold": gold, "choices": completions, "rewards": rewards, "said": labels,
                           "advantages": advantages, "question": q})
    return groups


def select(groups, require_anchor=True, solver_python=None):
    metrics = []
    for g in groups:
        totals = advantage_totals([g])
        metrics.append({**{k: g[k] for k in ("kind", "anchor", "gold", "episode")},
                        "size": len(g["choices"]), "totals": [*totals["Successful"], *totals["Failed"]]})
    python = solver_python or os.environ.get("RL_V25_SELECTION_PYTHON", str(ROOT / ".venv_facing/bin/python"))
    options = ["--optional-anchor"] if not require_anchor else []
    result = subprocess.run([python, "-I", str(Path(__file__).with_name("rl_v25_group_selection.py")), *options],
                            text=True, input=json.dumps(metrics), capture_output=True, check=True)
    return [groups[i] for i in json.loads(result.stdout)]


def dataset_row(group):
    q = group["question"]
    return {"id": q["id"], "prompt": [{"role": "user", "content": [
                {"type": p["type"], "text": p["text"]} for p in q["messages"][0]["content"]]}],
            "images": [im["bytes"] for im in q["images"]], "rewards": group["rewards"],
            "completions": [[{"role": "assistant", "content": [{"type": "text", "text": s["output"]}],
                              "reasoning_content": s["reasoning"]}] for s in group["choices"]],
            "chat_template_kwargs": {"reasoning_effort": "medium"}}


def main(work):
    if work.exists():
        raise ValueError(f"Use a new smoke work directory: {work}")
    first = SAVED / "smoke_attempts/attempt1"
    second = SAVED / "round1"
    sources = [
        (first / "pm_eval_rollouts_v25_r1.json", first / "questions.parquet", first / "judge_flags.json"),
        (second / "pm_eval_rollouts_v25_r1_attempt2.json", second / "questions.parquet", None),
    ]
    candidates = []
    for results, questions, flags in sources:
        candidates.extend(make_groups(results, {r["id"]: r for r in pq.read_table(questions).to_pylist()}, flags))
    build_selected(work / "round1", candidates, sources)
    groups = read_json(work / "round1/balance.json")["groups"]
    write_json(work / "rounds.json", {"rounds": [{"round": 1, "questions": [g["id"] for g in groups]}],
                                    "experiment": "outcome-detail"})
    write_json(work / "halo_check.json", read_json(SAVED / "halo_check.json"))


def build_selected(out, candidates, sources, require_anchor=True, solver_python=None):
    groups = select(candidates, require_anchor, solver_python)
    raw, blocked = balance(groups)
    normalized, blocked_normalized = balance([
        {**g, "advantages": [8 * a / len(g["choices"]) for a in g["advantages"]]} for g in groups
    ])
    if blocked or blocked_normalized:
        raise ValueError("Selected batch failed the raw or group-size-adjusted balance check")

    build = out / "build"
    build.mkdir(parents=True)
    parquet = build / "grpo_train.parquet"
    Dataset.from_list([dataset_row(g) for g in groups], features=FEATURES).to_parquet(str(parquet))
    files = {"grpo_train.parquet": {"sha256": sha256(parquet), "groups": len(groups)}}
    write_json(build / "manifest.json", {"reward_mode": "v25", "recipe": "outcome-detail", "files": files,
                                       "inputs": {str(path): sha256(path) for paths in sources for path in paths if path}})
    counts = Counter(f"{g['kind']} {g['gold']}" for g in groups)
    report = {"questions": len(groups), "answers": sum(len(g["choices"]) for g in groups),
              "candidates": len(candidates), "kept": len(groups), "groups_by_kind": counts,
              "anchors": [g["id"] for g in groups if g["anchor"]],
              "balance": raw, "group_size_adjusted_balance": normalized, "limit": 2.0, "blocked": False}
    write_json(out / "balance.json", {"report": report, "groups": [
        {k: g[k] for k in ("id", "episode", "kind", "anchor", "gold", "said", "rewards", "advantages")}
        for g in groups]})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    main(parser.parse_args().work)

"""Sample disjoint, outcome-balanced v25 rounds from the frozen training pool."""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deterministic_reward import dataset, parse

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/media/eslegion/Expansion_2/Halo_Challenge_Datasets/postmortem")
POOL = DATA / "rl_v24/groups.json"
QUESTIONS = [DATA / "pilot/rl_audit.parquet", DATA / "pilot/rl_practice_new.parquet"]
SEED = 0
ROUNDS, PER_ROUND, PER_OUTCOME = 5, 48, 24


def source(qid):
    if qid.startswith("vifep:"):
        return "ViFailback"
    return "UR5" if ":ur5fail" in qid else "BridgeData V2"


def load_pool():
    rows = {}
    for path in QUESTIONS:
        for row in pq.read_table(path, columns=["id", "episode_id", "answer"]).to_pylist():
            rows.setdefault(row["id"], row)
    groups = json.loads(POOL.read_text())
    heldout = {g["episode_id"] for g in groups if g["heldout"]}
    pool = []
    for g in groups:
        if g["heldout"]:
            continue
        row = rows[g["id"]]
        episode = row["episode_id"] or g["episode_id"]
        outcome = parse(row["answer"], dataset(row["answer"]))["outcome"]
        if not episode or episode in heldout or outcome not in ("Successful", "Failed"):
            raise ValueError(f"Invalid training pool row: {g['id']}")
        pool.append({"id": g["id"], "episode": episode, "outcome": outcome, "source": source(g["id"])})
    if Counter(p["outcome"] for p in pool) != {"Successful": 381, "Failed": 359}:
        raise ValueError("Expected the frozen 740-prompt training pool")
    return pool


def draw(pool, seed, count=ROUNDS):
    # Assign each recording once. Sample one of its variants to get 48 distinct recordings per round.
    recordings = defaultdict(list)
    for prompt in sorted(pool, key=lambda p: p["id"]):
        recordings[prompt["episode"]].append(prompt)
    rng = random.Random(seed)
    by_outcome = defaultdict(list)
    for variants in recordings.values():
        prompt = rng.choice(variants)
        by_outcome[prompt["outcome"]].append(prompt)
    for prompts in by_outcome.values():
        rng.shuffle(prompts)
    rounds = []
    for start in range(0, count * PER_OUTCOME, PER_OUTCOME):
        picked = [p for outcome in ("Successful", "Failed") for p in by_outcome[outcome][start:start + PER_OUTCOME]]
        if len(picked) != PER_ROUND or len({p["source"] for p in picked}) < 2:
            raise ValueError(f"Seed {seed} failed to produce balanced rounds with mixed sources")
        rounds.append(picked)
    return rounds


def round_entry(n, prompts):
    return {"round": n, "questions": sorted(p["id"] for p in prompts),
            "successes": PER_OUTCOME, "failures": PER_OUTCOME, "episodes": PER_ROUND,
            "sources": dict(Counter(p["source"] for p in prompts))}


def replace_smoke(plan, pool):
    previous = plan["rounds"][0]
    retired = [*plan.get("retired_questions", []), *previous["questions"]]
    excluded = {qid for r in plan["rounds"] for qid in r["questions"]} | set(retired)
    used_recordings = {p["episode"] for p in pool if p["id"] in excluded}
    available = [p for p in pool if p["episode"] not in used_recordings]
    prompts, = draw(available, plan["seed"], count=1)
    entry = round_entry(1, prompts)
    entry["attempt"] = previous.get("attempt", 1) + 1
    return {**plan, "rounds": [entry, *plan["rounds"][1:]], "retired_questions": retired}


def main(out_path):
    rounds = [round_entry(i, prompts) for i, prompts in enumerate(draw(load_pool(), SEED), 1)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"seed": SEED, "rounds": rounds}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "logs/rl_v25/rounds.json")
    main(parser.parse_args().out)

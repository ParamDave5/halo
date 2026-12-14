"""Halo offline GRPO dataset from the scored practice answers (Dec 11). Local, free.

One row per kept group (rubric v2.1 filter: at least one R = 1 and one lower), in Halo 1.3.1's offline GRPO layout
(agent-docs/training-methods/grpo/offline.md): `prompt` (the user message with its image parts), `images` (filling
those parts in order), `completions` (8 assistant messages with `reasoning_content`, as in the SFT rows), `rewards`
(R from pipeline/deterministic_reward.py). Effort: image runs refuse `reasoning_effort_field`, so each row carries
`chat_template_kwargs` {"reasoning_effort": "medium"}, the fix that worked for image DPO on Dec 9; whether offline
GRPO honours it is checked by a render test before any training.

Also writes our own minmax advantages per row (advantages.json) for the smoke test's group-by-group comparison, and
report.json (groups kept by part).

Dec 11 review (Astra) additions:
  - OUT_DIR must be new or empty: each build gets its own path, so a rebuild can never change what a config reads.
  - A question id that appears in more than one input file is used once (first file wins; list the audit file
    first). advantages.json and groups.json key by "<results file>|<id>", with episode and rollout ids.
  - HOLDOUT (default 0.1) of source episodes, chosen by a stable hash of the episode id, are kept out of training:
    their groups go to grpo_eval.parquet and all their question ids to heldout_questions.json, for fresh-generation
    comparisons of epoch 2 and RL checkpoints. Halo's built-in eval (first 100 training groups) stays a training probe.
  - manifest.json: sha256 and group count of each parquet, reward histogram, judge-flag file hash and its prompt
    hashes, reward-code hash. pm_rl.py --manifest checks the file on the volume against it before any GPU starts.

    [JUDGE_FLAGS=flags.json] [HOLDOUT=0.1] [REWARD=v22|v25] python -I pipeline/build_grpo_dataset.py OUT_DIR RESULTS.json:QUESTIONS.parquet [...]

REWARD=v25 (Dec 12) scores with reward_v25 and mean advantages (pipeline/deterministic_reward.py): groups are kept
unless all rewards are equal. JUDGE_FLAGS entries may then be dicts {"grounding": 0/1, "consistency": 0/1} from a
paid judge instead of v2.2's integer flag.
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, Features, Image, Sequence, Value

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deterministic_reward as D                                                  # noqa: E402
from rl_v25_balance import reweight, score_group
from score_rl_audit import part_of                                                # noqa: E402

PART = {"type": Value("string"), "text": Value("string")}
FEATURES = Features({
    "id": Value("string"),
    "prompt": [{"role": Value("string"), "content": [PART]}],
    "completions": [[{"role": Value("string"), "content": [PART], "reasoning_content": Value("string")}]],
    "rewards": Sequence(Value("float64")),
    "images": Sequence(Image()),
    "chat_template_kwargs": {"reasoning_effort": Value("string")},
})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def held_out(episode, frac):
    """Stable episode-level split: the same episode is always on the same side, whatever the input order."""
    return int(hashlib.sha1(str(episode).encode()).hexdigest()[:8], 16) % 10000 < frac * 10000


def main(out_dir, *pairs):
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty: each build needs a new directory (configs must never see a file change)")
    out.mkdir(parents=True, exist_ok=True)
    groups, report, seen, heldout_q = [], Counter(), set(), []
    reward_mode = os.environ.get("REWARD", "v22")
    if reward_mode not in {"v22", "v25"}:
        raise ValueError(f"Unknown reward mode: {reward_mode}")
    frac = float(os.environ.get("HOLDOUT", "0" if reward_mode == "v25" else "0.1"))
    # v2.2 judge flags (rl_flags_v22.py): aid -> 1 if the judge failed the answer twice.
    flags_path = os.environ.get("JUDGE_FLAGS")
    judge = json.load(open(flags_path)) if flags_path else {}
    report["judge flags loaded"] = len(judge)
    weights_path = os.environ.get("RL_V25_GROUP_WEIGHTS")
    weights = json.loads(Path(weights_path).read_text())["weights"] if weights_path else None
    if weights is not None and (reward_mode != "v25" or frac != 0 or len(pairs) != 1):
        raise ValueError("Round weights require one v25 input without a holdout")
    for pair in pairs:
        results, questions = pair.split(":")
        q = {r["id"]: r for r in pq.read_table(questions).to_pylist()}
        split = next(k for k, v in json.load(open(results)).items() if isinstance(v, list))
        for r in json.load(open(results))[split]:
            if "error" in r:
                report["request errors"] += 1
                continue
            if r["id"] in seen:
                report["duplicate question ids skipped"] += 1
                continue
            seen.add(r["id"])
            episode = q[r["id"]].get("episode_id") or r["id"]
            hold = held_out(episode, frac)
            if hold:
                heldout_q.append({"id": r["id"], "episode_id": episode, "results": str(results), "questions": questions})
            name = Path(results).name
            if reward_mode == "v25":
                scored = score_group(r, name, judge if flags_path else None)
                if weights is not None and scored["advantages"] is not None:
                    scored = reweight(scored, weights[r["id"]])
                rs, adv = scored["rewards"], scored["advantages"]
            else:
                answers = [{"prompt": r["prompt"], "gold": r["answer"], "output": sample["output"],
                            "reasoning": sample["reasoning"], "finish_reason": sample["finish_reason"],
                            "n_frames": r["prompt"].count("<image>"),
                            "judge_flag": judge.get(f"{name}|{r['id']}|{k}", 0)}
                           for k, sample in enumerate(r["samples"])]
                rs = [D.reward(a)[0] for a in answers]
                adv = D.advantages(rs)
            part = part_of(r)
            report[f"{part}: questions"] += 1
            if adv is None:
                why = "all rewards equal" if reward_mode == "v25" else ("all right" if min(rs) == 1 else "none right")
                report[f"{part}: dropped ({why})"] += 1
                continue
            report[f"{part}: kept" + (" (held out)" if hold else "")] += 1
            row = q[r["id"]]
            groups.append({"key": f"{Path(results).name}|{r['id']}", "episode_id": episode, "heldout": hold,
                           "id": r["id"], "prompt": [{"role": "user", "content": [
                               {"type": p["type"], "text": p["text"]} for p in row["messages"][0]["content"]]}],
                           "completions": [[{"role": "assistant", "content": [{"type": "text", "text": s["output"]}],
                                             "reasoning_content": s["reasoning"]}] for s in r["samples"]],
                           "rewards": rs, "images": [im["bytes"] for im in row["images"]],
                           "chat_template_kwargs": {"reasoning_effort": "medium"}, "_adv": adv})
    if weights is not None and weights.keys() != {g["id"] for g in groups}:
        raise ValueError("Weight IDs do not match the kept training groups")
    files = {}
    for name, part in (("grpo_train.parquet", [g for g in groups if not g["heldout"]]),
                       ("grpo_eval.parquet", [g for g in groups if g["heldout"]])):
        rows = [{k: g[k] for k in FEATURES} for g in part]
        # v25 rounds build with HOLDOUT=0, so the eval file can be empty: from_list([]) loses the schema
        ds = Dataset.from_list(rows, features=FEATURES) if rows else Dataset.from_dict(
            {k: [] for k in FEATURES}, features=FEATURES)
        ds.to_parquet(str(out / name))
        files[name] = {"sha256": sha256(out / name), "groups": len(part),
                       "rewards": dict(sorted(Counter(round(x, 2) for g in part for x in g["rewards"]).items())),
                       "only_1.0_and_0.3": sum(set(g["rewards"]) == {1.0, D.FLAGGED} for g in part)}
    (out / "advantages.json").write_text(json.dumps({g["key"]: g["_adv"] for g in groups}))
    (out / "groups.json").write_text(json.dumps([
        {"key": g["key"], "id": g["id"], "episode_id": g["episode_id"], "heldout": g["heldout"],
         "rollouts": [f"{g['key']}|{k}" for k in range(len(g["rewards"]))], "rewards": g["rewards"],
         "advantages": g["_adv"]} for g in groups], indent=0))
    (out / "heldout_questions.json").write_text(json.dumps(heldout_q, indent=0))
    meta = Path(flags_path.removesuffix(".json") + ".meta.json") if flags_path else None
    manifest = {"built": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "inputs": list(pairs), "files": files,
                "reward_mode": reward_mode, "holdout_fraction": frac, "heldout_questions": len(heldout_q),
                "judge_flags": {"path": flags_path, "sha256": sha256(flags_path), "n": len(judge),
                                "prompt_hashes": json.load(open(meta))["prompt_hashes"] if meta and meta.exists()
                                else "no meta file"} if flags_path else None,
                "reward_code_sha256": sha256(Path(D.__file__))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    report = dict(sorted(report.items()))
    report["kept groups (train)"] = files["grpo_train.parquet"]["groups"]
    report["kept groups (held out)"] = files["grpo_eval.parquet"]["groups"]
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Postmortem pilot: family split (dev / sealed / train) and pilot candidate selection from ViFailback.

  build     -> pilot/{split.json, candidates.json, files.txt, report.json}   (free, local)
  download  -> frames of every chosen episode at the pinned revision         (free, HF)

Rules (docs/Postmortem_Data_Conversion_Plan.md, steps 2-8): benchmark families and the 5 near-copy sibling families
are out; split by family before any choice; at most 3 questions per episode; subtask about half; detection under
10% and balanced; no free text, no _code_qa; inserted keyframes removed; multiple-choice options shuffled.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vifailback import CLOSED, COT, RAW, REPO, REVISION, drop_inserted, estimate_tokens, load, benchmark_families  # noqa: E402

TRAIN_JSON = RAW / "VQA/ViFailback_VQA_train.json"
OUT = Path("/media/eslegion/Expansion_2/Halo_Challenge_Datasets/postmortem/pilot")
SEED = 20261210
# instruction similarity >= 0.85 to a benchmark task (computed Dec 10): kept out of every split
NEAR_COPY = {"pick_marker_transfer_place_plate", "pull_open_bottom_drawer", "pick_eraser_place_right_box",
             "place_doll_stapler_swap", "pick_marker_transfer_place_cup"}
N_DEV, N_SEALED = 20, 3     # 9 families gave only 113 subtask questions; ~13 each, so 20 for ~250 (plan step 4)
PER_EPISODE = 4          # 3 left complete-analysis types at 0 once the set grew to ~4,000 (option C)
MIX = [("failure_subtask", 10_000), ("failure_localization", 800), ("failure_type", 600),   # subtask: all in train
       ("low_level_correction", 600), ("low_level_avoidance", 450), ("cot_correction_qa", 350),
       ("cot_avoidance_qa", 250), ("task_success_detection", 300)]    # option C: ~4,000 rows
MC = {"failure_subtask", "failure_localization", "low_level_avoidance", "low_level_correction"}  # A-D letter answers
REASONING_BUDGET = "x" * 1200          # 2-4 sentence reasoning is far shorter; leaves margin


def split_families(recs, rng):
    sizes = Counter(r["family"] for r in recs)
    small = sorted((f for f in sizes if sizes[f] <= 170), key=str)    # typical family: 160 questions, 15 episodes
    rng.shuffle(small)
    dev, sealed = small[:N_DEV], small[N_DEV:N_DEV + N_SEALED]
    train = sorted(set(sizes) - set(dev) - set(sealed))
    return {"dev": sorted(dev), "sealed": sorted(sealed), "train": train}


def shuffle_options(rec, rng):
    opts = re.findall(r"^([A-D])\. (.+?)\s*$", rec["prompt"], re.M)
    letters = [k for k, _ in opts]
    assert letters == ["A", "B", "C", "D"] and rec["answer"] in letters, rec["row"]
    values = [v for _, v in opts]
    order = list(range(4))
    rng.shuffle(order)
    new_values = [values[i] for i in order]
    answer = letters[order.index(letters.index(rec["answer"]))]
    it = iter(new_values)
    prompt = re.sub(r"^([A-D])\. (.+?)(\s*)$", lambda m: f"{m.group(1)}. {next(it)}{m.group(3)}", rec["prompt"], flags=re.M)
    assert dict(re.findall(r"^([A-D])\. (.+?)\s*$", prompt, re.M))[answer] == values[letters.index(rec["answer"])]
    return dict(rec, prompt=prompt, answer=answer, options_shuffled=True)


def build():
    bench = benchmark_families()
    allrecs = load(TRAIN_JSON)
    recs = [r for r in allrecs if r["family"] not in bench | NEAR_COPY]
    rng = random.Random(SEED)
    split = split_families(recs, rng)
    fam_split = {f: s for s, fams in split.items() for f in fams}
    for key in ("family", "task", "episode"):                 # split check: nothing in two splits
        seen = {}
        for r in recs:
            s = seen.setdefault(r[key], fam_split[r["family"]])
            assert s == fam_split[r["family"]], f"{key} {r[key]} in two splits"
    pool = [r for r in recs if fam_split[r["family"]] == "train"]
    rng.shuffle(pool)
    per_ep, chosen, drops = Counter(), [], Counter()
    # fill rarer types first within each episode budget; subtask last-but-strong via its own quota
    for tag, want in MIX:
        got, succ = 0, 0
        cands = sorted((r for r in pool if r["tag"] == tag), key=lambda r: per_ep[r["episode"]])
        for r in cands:
            if got >= want:
                break
            if per_ep[r["episode"]] >= PER_EPISODE:
                continue
            if tag in COT and not r["failure_category"]:     # success is covered by detection rows
                continue
            if tag == "task_success_detection" and (r["answer"] == "Successful") != (succ < want // 2):
                continue
            new, why = drop_inserted(r)
            if new is None:
                drops[why.split(" ")[0] if why.startswith("frame") else why] += 1
                continue
            if estimate_tokens(new, REASONING_BUDGET) > 6144:
                drops["too long"] += 1
                continue
            if tag in MC:
                new = shuffle_options(new, rng)
            per_ep[r["episode"]] += 1
            succ += r["answer"] == "Successful"
            chosen.append(dict(new, split="train"))
            got += 1
        if got < want:
            print(f"warning: {tag} {got}/{want}")
    OUT.mkdir(parents=True, exist_ok=True)
    split_out = {s: {"families": fams, "questions": sum(fam_split[r["family"]] == s for r in recs)}
                 for s, fams in split.items()}
    for s in ("dev", "sealed"):
        split_out[s]["subtask"] = sum(fam_split[r["family"]] == s and r["tag"] == "failure_subtask" for r in recs)
    split_out["excluded"] = {"benchmark": sorted(bench), "near_copy": sorted(NEAR_COPY)}
    (OUT / "split.json").write_text(json.dumps(split_out, indent=1))
    (OUT / "candidates.json").write_text(json.dumps(chosen, indent=1))
    episodes = sorted({r["episode"] for r in chosen} | {r["episode"] for r in recs if fam_split[r["family"]] != "train"})
    (OUT / "episodes.txt").write_text("\n".join(episodes) + "\n")
    held_out = [r for r in recs if fam_split[r["family"]] != "train" and r["tag"] in CLOSED | COT]
    files = sorted({p for r in chosen + held_out for p in r["images"]})
    (OUT / "files.txt").write_text("\n".join(files) + "\n")
    report = {"candidates": len(chosen), "by_type": Counter(r["tag"] for r in chosen),
              "by_failure": Counter(r["failure_category"] or "success" for r in chosen),
              "episodes": len({r["episode"] for r in chosen}), "families": len({r["family"] for r in chosen}),
              "drops": drops, "images_per_row": Counter(len(r["images"]) for r in chosen),
              "split": {s: (len(v["families"]), v["questions"]) for s, v in split_out.items() if s != "excluded"},
              "episodes_to_download": len(episodes)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def download(shard=0, nshard=1, workers=32):
    """Exact frames listed in files.txt (pilot candidates + dev + sealed rows), pinned revision, one request each
    (an allow_patterns list this long is too slow to match against the repo listing)."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    files = (OUT / "files.txt").read_text().split()
    todo = [f for f in files if not (RAW / f).exists()][shard::nshard]
    print(f"{len(files)} frames, {len(todo)} to fetch in shard {shard}/{nshard}", flush=True)

    def get(f):
        err = None
        for _ in range(4):
            try:
                return hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=str(RAW))
            except Exception as e:      # noqa: BLE001 - retried, then reported as missing
                err = e
        print("failed", f, err, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(get, todo), 1):
            if i % 1000 == 0:
                print(i, flush=True)
    missing = [f for f in files if not (RAW / f).exists()]
    print(f"{len(files)} frames, {len(missing)} missing", missing[:5])


def guardian_build():
    import guardian
    chosen = guardian.pick(SEED)
    (OUT / "candidates_guardian.json").write_text(json.dumps(chosen, indent=1))
    print(len(chosen), "Guardian candidates")


if __name__ == "__main__":
    {"build": build, "download": download, "guardian": guardian_build}[sys.argv[1]](*map(int, sys.argv[2:]))

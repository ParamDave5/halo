"""Guardian failure data (BridgeDataV2-Fail and UR5-Fail train; RLBench-Fail is non-commercial and excluded), in the
same record shape as vifailback.load so the teacher, review and to_row steps treat both alike (the team, Dec 10: one
unified format, one reasoning style). Questions, images and labels come from Guardian (Apache-2.0); its InternVL3
reasoning traces are paraphrased by DeepSeek, with the images, into our 2-4 sentence style, so both
sources read alike; a row whose paraphrase misses the label gets one explain call like ViFailback rows.

Prompts are Guardian's "vanilla" ones (no <think> request): reasoning goes in the reasoning channel, and the answer is
stored exactly as Guardian gives it, `<answer> False </answer> <category> ... </category>`.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/media/eslegion/Expansion_2/Halo_Challenge_Datasets/postmortem/raw/guardian")
SETS = {"bdv2fail_train": ("paulpacaud/bdv2fail_train_dataset", "9bc556e6916f56f137f419315885b50f150bc95a"),
        "ur5fail_train": ("paulpacaud/ur5fail_train_dataset", "1681389a407e3e035c7d6972586d895134a2b016"),
        # test splits, eval only (Dec 11)
        "bdv2fail_test": ("paulpacaud/bdv2fail_test_dataset", "3d84d34df6ca5a59a598651ef453fd68de09de06"),
        "ur5fail_test": ("paulpacaud/ur5fail_test_dataset", "fedfcb3346b92f6a2bfeb14dc254635c9a5013f1")}
LICENSE = "Apache-2.0 (Guardian); BridgeDataV2 images CC BY 4.0"
# rows wanted per (set, kind); about a third successes, failures spread over categories
WANT = {("bdv2fail_train", "execution"): 880, ("bdv2fail_train", "planning"): 400,
        ("ur5fail_train", "execution"): 200, ("ur5fail_train", "planning"): 100}   # ~1,500
SUCCESS_SHARE = 1 / 3
PER_EPISODE = 2


def parse(text):
    """-> (bool or None, category name before the colon, or None)."""
    a = re.search(r"<answer>\s*(True|False)\s*</answer>", text, re.I)
    c = re.search(r"<category>\s*([^:<]+?)\s*(?::|</category>)", text, re.I)
    return (a.group(1).lower() == "true") if a else None, c.group(1).strip().lower() if c else None


def load(name, kind):
    rows = [json.loads(l) for l in open(ROOT / name / f"internVL_dataset_{kind}_vanilla.jsonl")]
    meta = [json.loads(l) for l in open(ROOT / name / f"metadata_{kind}.jsonl")]
    think = [json.loads(l) for l in open(ROOT / name / f"internVL_dataset_{kind}_thinking.jsonl")]
    out = []
    for r, m, t in zip(rows, meta, think):
        assert r["id"] == t["id"] and r["image"] == t["image"]
        trace = re.search(r"<think>(.*?)</think>", t["conversations"][-1]["value"], re.S)
        answer = r["conversations"][-1]["value"].strip()
        ok, cat = parse(answer)
        assert ok is not None and cat, answer
        out.append({"row": f"guardian:{name}:{kind}:{r['id']}", "tag": f"guardian_{kind}", "source": "guardian",
                    "set": name, "task": m["taskvar"], "family": m["taskvar"],
                    "episode": f"{name}/{m['taskvar']}/{m['episode_id']}",
                    "prompt": r["conversations"][0]["value"].strip(),
                    "images": [str(ROOT / name / p) for p in r["image"]], "answer": answer,
                    "failure_category": "" if ok else cat, "trace": trace.group(1).strip() if trace else "",
                    "meta": {k: m.get(k) for k in ("failure_reason", "correct_plan", "gt_item", "plan")}})
    return out


def pick(seed=20261210):
    rng = random.Random(seed)
    chosen = []
    for (name, kind), want in WANT.items():
        recs = load(name, kind)
        rng.shuffle(recs)
        per_ep, got = Counter(), Counter()
        n_succ = round(want * SUCCESS_SHARE)
        cats = sorted({r["failure_category"] for r in recs if r["failure_category"]})
        per_cat = -(-(want - n_succ) // len(cats))
        for r in recs:
            key = r["failure_category"] or "success"
            cap = n_succ if key == "success" else per_cat
            if got[key] >= cap or per_ep[r["episode"]] >= PER_EPISODE or not all(Path(p).exists() for p in r["images"]):
                continue
            got[key] += 1
            per_ep[r["episode"]] += 1
            chosen.append(r)
            if sum(got.values()) >= want:
                break
        print(name, kind, sum(got.values()), dict(got))
    return chosen


def to_row(rec, reasoning, split="train"):
    parts = []
    for piece in re.split(r"(<image>)", rec["prompt"]):
        if piece == "<image>":
            parts.append({"type": "image", "text": None})
        elif piece.strip():
            parts.append({"type": "text", "text": piece})
    repo, rev = SETS[rec["set"]]
    return {
        "id": rec["row"],
        "messages": [{"role": "user", "content": parts, "reasoning_content": None},
                     {"role": "assistant", "content": [{"type": "text", "text": rec["answer"]}],
                      "reasoning_content": reasoning}],
        "images": [{"bytes": Path(p).read_bytes(), "path": None} for p in rec["images"]],
        "options": [], "answer": rec["answer"], "task_type": rec["tag"], "source": repo, "source_revision": rev,
        "source_row_id": rec["row"].rsplit(":", 1)[1], "license": LICENSE, "task_family_id": rec["family"],
        "task_id": rec["task"], "episode_id": rec["episode"], "failure_category": rec["failure_category"],
        "split": split, "reasoning_effort": "medium",
    }

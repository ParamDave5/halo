"""ViFailback -> training rows (Postmortem proposal, section 3, steps 2-3; the team's task plan, data prep).

Library used by the smoke builder (smoke_postmortem_data.py) and, once approved, the full conversion:
  load()            raw VQA records -> dicts with tag, task, family, episode, prompt text, image paths, answer
  drop_inserted()   removes the two annotated frames ViFailback inserts into each episode's frame sequence
                    (`*_avoid_keyframe.jpg`, `*_correct_keyframe.jpg`), found by filename, and renumbers every
                    frame reference (R18, the team's review line 115)
  to_row()          one Halo SFT row (images as JPEG bytes, one image part per <image>, effort "medium" = 0.7)
  check_row()       the row checks; returns a list of problems, [] if the row is usable

Inserted-frame rule (fixed before any result): the inserted frames are removed from the chronological run only.
A reference to an inserted frame moves to the regular frame nearest in video time (tie: the earlier one). A
frame-finding question whose options collide after the move is dropped. The low-level questions' extra trailing
image ("This is the keyframe just before a failure happened") is part of the question and is kept.
"""
import re
from pathlib import Path

REPO, REVISION, LICENSE = "sii-rhos-ai/ViFailback-Dataset", "21df46c2585c52e5a62df5f4b946bae6cbc6fed7", "MIT"
RAW = Path("/media/eslegion/Expansion_2/Halo_Challenge_Datasets/postmortem/raw/vifailback")
TRAIN_JSON, BENCH_JSON = RAW / "VQA/ViFailback_VQA_train.json", RAW / "VQA/ViFailback_VQA_benchmark.json"

CLOSED = {"task_success_detection", "failure_localization", "failure_subtask", "failure_type",
          "low_level_avoidance", "low_level_correction"}
COT = {"cot_avoidance_qa", "cot_correction_qa"}          # the *_code_qa types (drawn visual prompts) are left out
FREE_TEXT = {"high_level_reason", "high_level_avoidance", "high_level_correction"}
EFFORT = "medium"           # Halo's template takes level names; "medium" renders as 0.7 (D9; build_sft.py)
TOKENS_PER_FRAME = 196      # measured by the probe (640x480)
MAX_TOKENS = 6144           # Halo row limit (E1 config)
CHARS_PER_TOKEN = 3.5       # rough text estimate; Halo's own count is the final word (rows over max_length)

# ViFailback's own definitions (from its failure_type prompt); "none" for successful episodes
VIF_CATEGORIES = {
    "none": "the task was completed successfully; nothing failed",
    "gripper state": "the gripper does not close or open properly or its level of closure or opening is insufficient",
    "gripper 6d-pose": "the end-effector fails to reach its correct position or orientation",
    "task planning": "a subtask is skipped or the wrong target object is selected",
    "human intervention": "human interference makes the task impossible to complete",
}

_IMAGE = "<image>"


def family_of(task):
    """`pick_place_chem_ep2` -> `pick_place_chem`: variant folders of one task share a family."""
    return re.sub(r"_ep\d+$", "", task)


def episode_failure_types(recs):
    """{episode: failure type} for every failed episode, read from three places that always agree (checked on
    all 4,100 failed training episodes and 445 benchmark ones, Dec 10): the failure_type answer, the
    complete-analysis <Think> line, and the low-level prompts' "categorized as a '...' error"."""
    labels = {}
    for r in recs:
        found = [r["answer"]] if r["tag"] == "failure_type" else []
        found += re.findall(r"failure type is identified as '([^']+)'", r["answer"])
        found += re.findall(r"categorized as a '([^']+)' error", r["prompt"])
        for label in found:
            if labels.setdefault(r["episode"], label) != label:
                raise ValueError(f"conflicting failure types in {r['episode']}")
    return labels


def load(path):
    """Records, each with `failure_category`: the episode's failure type for every question about a failed
    episode (for example "gripper 6d-pose"), "" for successful episodes."""
    import json
    out = []
    for i, r in enumerate(json.load(open(path))):
        first = r["images"][0].split("/")           # annotated_data/<task>/frames/<episode>_cam_high/<n>.jpg
        task, episode = first[1], first[3].replace("_cam_high", "")
        out.append({"row": i, "tag": r["tag"], "task": task, "family": family_of(task),
                    "episode": f"{task}/{episode}", "prompt": r["messages"][0]["content"],
                    "images": list(r["images"]), "answer": r["messages"][-1]["content"].strip()})
    labels = episode_failure_types(out)
    for r in out:
        r["failure_category"] = labels.get(r["episode"], "")
    return out


def benchmark_families():
    return {family_of(r["task"]) for r in load(BENCH_JSON)}


def video_index(path):
    return int(re.match(r"\d+", path.rsplit("/", 1)[-1]).group(0))


def drop_inserted(rec):
    """-> (new record, None) or (None, reason). See the module docstring for the rule."""
    run = re.search(f"(?:{re.escape(_IMAGE)})+", rec["prompt"])
    start, n = rec["prompt"][:run.start()].count(_IMAGE), run.group(0).count(_IMAGE)
    imgs = rec["images"]
    keep = [i for i in range(start, start + n) if "_keyframe" not in imgs[i]]
    if len(keep) == n:
        return dict(rec), None
    kept_t = [video_index(imgs[i]) for i in keep]

    def new_pos(old):                     # 1-based position in the original run -> 1-based in the new run
        i = start + old - 1
        if not 1 <= old <= n:
            raise ValueError(f"frame {old} outside 1-{n}")
        if i in keep:
            return keep.index(i) + 1
        t = video_index(imgs[i])
        return min(range(len(keep)), key=lambda k: (abs(kept_t[k] - t), kept_t[k])) + 1

    prompt = rec["prompt"][:run.start()] + _IMAGE * len(keep) + rec["prompt"][run.end():]
    answer = rec["answer"]
    try:
        if rec["tag"] == "failure_localization":
            opts = re.findall(r"^([A-D])\. (\d+)\s*$", prompt, re.M)
            moved = {letter: new_pos(int(num)) for letter, num in opts}
            if len(set(moved.values())) < len(moved):
                return None, "options collide after removing inserted frames"
            prompt = re.sub(r"^([A-D])\. (\d+)(\s*)$", lambda m: f"{m.group(1)}. {moved[m.group(1)]}{m.group(3)}",
                            prompt, flags=re.M)
        elif rec["tag"] in COT:
            answer = re.sub(r'("keyframe":\s*")(\d+)(")', lambda m: f"{m.group(1)}{new_pos(int(m.group(2)))}{m.group(3)}", answer)
            answer = re.sub(r"\b((?:image|frame) number )(\d+)", lambda m: f"{m.group(1)}{new_pos(int(m.group(2)))}", answer)
    except ValueError as e:
        return None, str(e)
    images = imgs[:start] + [imgs[i] for i in keep] + imgs[start + n:]
    return dict(rec, prompt=prompt, answer=answer, images=images, frames_removed=n - len(keep)), None


def options_of(prompt):
    return dict(re.findall(r"^([A-D])\.\s*(.+?)\s*$", prompt, re.M))


def estimate_tokens(rec, reasoning=""):
    text = rec["prompt"].replace(_IMAGE, "") + rec["answer"] + (reasoning or "")
    return len(rec["images"]) * TOKENS_PER_FRAME + int(len(text) / CHARS_PER_TOKEN)


def to_row(rec, reasoning, image_root=RAW, split="train"):
    """Halo SFT-VLM row. The answer is stored as the dataset gives it (R1); reasoning in its own channel. For the
    complete-analysis types only the <Answer> block is kept: the dataset's <Think> restates the labels, so it stays in
    provenance (source_row_id) and is not trained (meeting decision 5, Dec 10)."""
    answer = rec["answer"]
    if rec["tag"] in COT:
        answer = re.search(r"<Answer>.*?</Answer>", answer, re.S).group(0)
    parts = []
    for piece in re.split(f"({re.escape(_IMAGE)})", rec["prompt"]):
        if piece == _IMAGE:
            parts.append({"type": "image", "text": None})
        elif piece.strip():
            parts.append({"type": "text", "text": piece})
    return {
        "id": f"vifailback:{rec['row']}:{rec['tag']}",
        "messages": [{"role": "user", "content": parts, "reasoning_content": None},
                     {"role": "assistant", "content": [{"type": "text", "text": answer}],
                      "reasoning_content": reasoning}],
        "images": [{"bytes": (Path(image_root) / p).read_bytes(), "path": None} for p in rec["images"]],
        "options": [f"{k}. {v}" for k, v in options_of(rec["prompt"]).items()] if rec["tag"] in CLOSED else [],
        "answer": answer, "task_type": rec["tag"], "source": "vifailback", "source_revision": REVISION,
        "source_row_id": str(rec["row"]), "license": LICENSE, "task_family_id": rec["family"],
        "task_id": rec["task"], "episode_id": rec["episode"], "failure_category": rec.get("failure_category", ""),
        "split": split, "reasoning_effort": EFFORT,
    }


def check_row(row, rec):
    """Problems with a built row; [] means usable."""
    problems = []
    user, assistant = row["messages"]
    if (user["role"], assistant["role"]) != ("user", "assistant"):
        problems.append("roles out of order")
    n_parts = sum(p["type"] == "image" for p in user["content"])
    if n_parts != len(row["images"]) or n_parts == 0:
        problems.append(f"{n_parts} image parts for {len(row['images'])} images")
    if not row["answer"]:
        problems.append("empty answer")
    if not (assistant["reasoning_content"] or "").strip():
        problems.append("no reasoning")              # R3: every row has reasoning
    if rec["tag"] in CLOSED - {"task_success_detection", "failure_type"} and row["answer"] not in options_of(rec["prompt"]):
        problems.append(f"answer {row['answer']!r} not an option")
    run = re.search(f"(?:{re.escape(_IMAGE)})+", rec["prompt"]).group(0).count(_IMAGE)
    refs = [int(v) for v in options_of(rec["prompt"]).values() if v.isdigit()] if rec["tag"] == "failure_localization" else []
    refs += [int(x) for x in re.findall(r'"keyframe":\s*"(\d+)"', row["answer"])]
    if any(not 1 <= r <= run for r in refs):
        problems.append(f"frame reference outside 1-{run}")
    if estimate_tokens(rec, assistant["reasoning_content"]) > MAX_TOKENS:
        problems.append(f"about {estimate_tokens(rec, assistant['reasoning_content'])} tokens, over {MAX_TOKENS}")
    return problems

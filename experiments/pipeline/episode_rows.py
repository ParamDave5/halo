"""Postmortem SFT rows, redesigned Dec 10 (~20:30, the team): the model sees the images and a prompt, reasons about
what happened, and answers in text with the outcome, the failure category and what it should have done differently.

ViFailback: one row per episode, built from all of that episode's labels (detection, failure type, failed step,
failure frame, the dataset's high-level avoidance text, low-level avoidance command), plus a second, frame-subsampled
view that always keeps the failure frame and its neighbours. Guardian (BridgeDataV2-Fail, UR5-Fail): ~1,500 rows,
answers from its labels and metadata. Each source keeps its own exact categories. Every fact in an answer comes from
a label; DeepSeek only explains (pilot_teacher.py), it never labels.

  python -I pipeline/episode_rows.py      -> <OUT>/candidates_v2.json (train), heldout_v2.json (dev, sealed), files.txt
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guardian                                                     # noqa: E402
from build_pilot import OUT, SEED                                   # noqa: E402
from vifailback import RAW, drop_inserted, load, options_of        # noqa: E402

TRAIN_JSON = RAW / "VQA/ViFailback_VQA_train.json"
VIF_CATS = "'gripper state', 'gripper 6d-pose', 'task planning', 'human intervention'"
HEAD = "These images are captured by the head camera of the dual-arm robot in chronological order.\n"
# reworded requests, one per row by seed (fresh-wording defence)
VIF_ASK = [
    "Analyse the robot's execution. Report: the outcome (Successful or Failed); the failure category, one of {cats}, "
    "or 'none' if it succeeded; where it failed (the step and the image where the failure begins); and what the robot "
    "should have done differently.",
    "Did the robot complete this task? Answer with the outcome (Successful or Failed), the failure category (one of "
    "{cats}, or 'none'), the step and image where the failure starts, and what the robot should have done instead.",
    "Review this execution as a failure analyst. Give the outcome (Successful or Failed), classify any failure as one "
    "of {cats} (or 'none'), say at which step and from which image it went wrong, and state what the robot should "
    "have done differently.",
    "Check whether the robot succeeded. Then list: outcome (Successful or Failed); failure category ({cats}, or "
    "'none'); where the failure occurred (step and starting image); what it should have done differently.",
]
GUARD_ASK = ("Report: the outcome (Successful or Failed); the failure category, one of {cats}, or 'none' if it "
             "succeeded; what went wrong; and what the robot should have done differently.")


def sentences(text, n=2):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n]).strip()


def instruction_of(prompt):
    m = re.search(r"'([A-Z][^']{10,}?)'", prompt) or re.search(r"is doing is: ([^\n]+?) You should", prompt)
    return m.group(1).strip() if m else None


def steps_of(prompt):
    block = prompt.split("subtasks of this task:", 1)[1].split("You only need", 1)[0]
    return {int(n): t.strip() for n, t in re.findall(r"^(\d+)\.\s+(.+)$", block, re.M)}


def subsample(n, keep_idx):
    """0-based indices of a second view: every second frame, plus first, last and keep_idx +- 1."""
    idx = set(range(0, n, 2)) | {0, n - 1}
    for k in keep_idx:
        idx |= {i for i in (k - 1, k, k + 1) if 0 <= i < n}
    return sorted(idx)


def vif_rows(recs, split, rng):
    by_ep = defaultdict(dict)
    for r in recs:
        by_ep[r["episode"]].setdefault(r["tag"], r)
    steps_by_task = {}
    for d in by_ep.values():
        if "failure_subtask" in d:
            steps_by_task.setdefault(instruction_of(d["failure_subtask"]["prompt"]), steps_of(d["failure_subtask"]["prompt"]))
    out, skipped = [], defaultdict(int)
    for ep, d in sorted(by_ep.items()):
        det = d.get("task_success_detection")
        if det is None:
            skipped["no detection"] += 1
            continue
        failed = det["answer"] == "Failed"
        task = instruction_of(det["prompt"])
        steps = steps_by_task.get(task)
        k = n_step = None
        if failed:
            loc = drop_inserted(d["failure_localization"])[0] if "failure_localization" in d else None
            base = loc or drop_inserted(d.get("failure_subtask") or det)[0]
            if loc:
                k = int(options_of(loc["prompt"])[loc["answer"]])
            if "failure_subtask" in d:
                n_step = int(options_of(d["failure_subtask"]["prompt"])[d["failure_subtask"]["answer"]])
                steps = steps_of(d["failure_subtask"]["prompt"])
        else:
            base = drop_inserted(det)[0]
        if base is None or not task:
            skipped["unusable frames or instruction"] += 1
            continue
        run = re.search(r"(?:<image>)+", base["prompt"]).group(0).count("<image>")
        images = base["images"][:run]
        cat = det["failure_category"] if failed else "none"
        if failed and not cat:
            skipped["failed without type"] += 1
            continue
        if failed:
            where = (f"step {n_step}, \"{steps[n_step]}\"" if n_step and steps and n_step in steps else "the step is not labelled")
            where += f", starting in image {k}." if k else "."
            hla = sentences(d["high_level_avoidance"]["answer"]) if "high_level_avoidance" in d else ""
            lla = options_of(d["low_level_avoidance"]["prompt"]).get(d["low_level_avoidance"]["answer"]) if "low_level_avoidance" in d else None
            diff = hla or (f"It should have completed step {n_step} correctly." if n_step else "")
            if lla:
                diff = (diff + " " if diff else "") + f"Low-level fix: {lla.rstrip('.')}."
            if not diff:
                skipped["no avoidance label"] += 1
                continue
        for view in (0, 1):
            imgs, kk = images, k
            if view == 1:
                if len(images) < 8:
                    continue
                keep = subsample(len(images), [k - 1] if k else [])
                imgs = [images[i] for i in keep]
                kk = keep.index(k - 1) + 1 if k else None
            if failed:
                w = where.replace(f"starting in image {k}.", f"starting in image {kk}.") if k else where
                answer = (f"Outcome: Failed\nFailure category: {cat}\nWhere it failed: {w}\n"
                          f"What it should have done differently: {diff}")
            else:
                answer = ("Outcome: Successful\nFailure category: none\nWhere it failed: nowhere; every step was "
                          "completed.\nWhat it should have done differently: nothing; the task was completed as "
                          "instructed.")
            step_block = ("The task steps are:\n" + "\n".join(f"{i}. {t}" for i, t in sorted(steps.items())) + "\n") if steps else ""
            ask = rng.choice(VIF_ASK).format(cats=VIF_CATS)
            prompt = "<image>" * len(imgs) + HEAD + f"The task is: '{task}'\n" + step_block + ask
            out.append({"row": f"vifep:{ep}:{view}", "tag": "vif_episode", "source": "vifailback", "split": split,
                        "family": det["family"], "task": det["task"], "episode": ep, "prompt": prompt,
                        "images": imgs, "answer": answer, "outcome": "Failed" if failed else "Successful",
                        "failure_category": cat, "failure_image": kk, "failed_step": n_step,
                        "source_rows": {t: r["row"] for t, r in d.items()}})
    return out, dict(skipped)


GUARD_WRONG = {
    "no progress": "the scene does not change between the start and end images, so the subtask made no progress.",
    # Guardian's gt_item for this category is the object actually (wrongly) moved, not the target (fixed Dec 10, 23:00)
    "wrong object manipulated": "the robot moved the {item} instead of the object the subtask names.",
    "wrong object state or placement": "the {item} ends in the wrong place or state.",
    "no gripper close": "the gripper reaches the {item} but does not close on it.",
    "imprecise grasping/pushing": "the gripper does not grasp or push the {item} precisely.",
}


def guardian_rows(rng):
    return [guardian_row(c) for c in guardian.pick(SEED)]


def guardian_row(c, split="train"):
    """One Guardian record -> an episode-format row (also used for the test splits, guardian_eval_set.py)."""
    if True:
        ok = not c["failure_category"]
        cats = [k for k in guardian_categories(c) if k != "success"]
        cats_text = ", ".join(f"'{k}'" for k in cats)
        prompt = re.sub(r"\s*Answer with a boolean.*$", "", c["prompt"], flags=re.S) + "\n" + GUARD_ASK.format(cats=cats_text)
        m, item = c["meta"], (c["meta"].get("gt_item") or "object")
        if c["tag"] == "guardian_execution":
            sub = re.search(r"success or failure of the subtask: (.+?)\. Analyze", c["prompt"], re.S)
            sub = sub.group(1).strip() if sub else "the subtask"
            wrong = "nothing; the subtask was completed." if ok else GUARD_WRONG.get(c["failure_category"], "the subtask was not completed.").format(item=item)
            diff = "nothing; the subtask was completed as instructed." if ok else f"It should have done the subtask as instructed: {sub.rstrip('.')}."
        else:
            plan = m.get("correct_plan") or m.get("plan") or []
            wrong = "nothing; the plan is complete and correctly ordered." if ok else sentences(m.get("failure_reason") or "", 2).rstrip(".") + "."
            diff = "nothing; the plan is correct." if ok else "The plan should be: " + "; ".join(plan) + "."
        wrong = wrong[0].upper() + wrong[1:]
        answer = (f"Outcome: {'Successful' if ok else 'Failed'}\nFailure category: {c['failure_category'] or 'none'}\n"
                  f"What went wrong: {wrong}\nWhat it should have done differently: {diff}")
        defs = dict((a or b).partition(":")[0:3:2] for a, b in
                    re.findall(r"'([^']*)'|\"([^\"]*)\"", re.search(r"among:\s*\[(.*?)\]\s*\.", c["prompt"], re.S).group(1)))
        defs = {k.strip().lower(): v.strip() for k, v in defs.items() if k.strip().lower() != "success"}
        defs["none"] = "nothing failed; the subtask or plan is correct"
        return dict(c, prompt=prompt, answer=answer, outcome="Successful" if ok else "Failed", category_defs=defs,
                    failure_category=c["failure_category"] or "none", split=split)


def guardian_categories(c):
    listed = re.search(r"among:\s*\[(.*?)\]\s*\.", c["prompt"], re.S).group(1)
    return [(a or b).partition(":")[0].strip().lower() for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", listed)]


def main():
    rng = random.Random(SEED)
    split = json.loads((OUT / "split.json").read_text())
    fam_split = {f: s for s in ("train", "dev", "sealed") for f in split[s]["families"]}
    recs = [r for r in load(TRAIN_JSON) if r["family"] in fam_split]
    rows, report = {}, {}
    for s in ("train", "dev", "sealed"):
        rows[s], report[f"{s}_skipped"] = vif_rows([r for r in recs if fam_split[r["family"]] == s], s, rng)
    g = guardian_rows(rng)
    train = rows["train"] + g
    (OUT / "candidates_v2.json").write_text(json.dumps(train, indent=1))
    (OUT / "heldout_v2.json").write_text(json.dumps(rows["dev"] + rows["sealed"], indent=1))
    files = sorted({p for r in rows["train"] + rows["dev"] + rows["sealed"] for p in r["images"]})
    (OUT / "files.txt").write_text("\n".join(files) + "\n")
    for s in ("train", "dev", "sealed"):
        rs = rows[s]
        report[s] = {"rows": len(rs), "episodes": len({r["episode"] for r in rs}),
                     "failed": sum(r["outcome"] == "Failed" for r in rs), "view1": sum(r["row"].endswith(":1") for r in rs)}
    report["guardian"] = {"rows": len(g), "failed": sum(r["outcome"] == "Failed" for r in g)}
    report["frames"] = len(files)
    (OUT / "report_v2.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

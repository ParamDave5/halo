"""Deterministic RL reward for the four-line robot-failure answer, rubric v2.2 (Dec 11). No model calls:
the image judge's verdict comes in as a["judge_flag"].

    R = S x (E x (1 - 0.7 x F) + (1 - E) x P)

S (format gate, 0 or 1) is 1 only if every check in `gate` passes. F (0 or 1) is the hallucination flag (`flags`):
an image number that does not exist, reasoning naming another category than the answer, or the judge's flag. E (0 or 1) is 1 when the answer is right:
outcome, failure category and, for ViFailback failures, the failed step. P is partial credit for a wrong answer:
0 for a wrong outcome, P_CATEGORY when only the outcome is right, P_STEP when outcome and category are right but the
ViFailback step is wrong. P depends on the advantage formula (docs/Postmortem_RL_Rubric_v2.md): with minmax no
wrong answer can get a positive advantage for P <= 0.5; with mean-centering over G answers P must stay below
1 / (G - 1), about 0.14 for G = 8.

A group of answers to one prompt is trained on only if it has at least one R = 1 answer and at least one lower.

    python -I pipeline/deterministic_reward.py            (full check on our data, writes logs/reward_v22_check.json)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vifailback import VIF_CATEGORIES                                              # noqa: E402

KEYS = {"vif": ("Outcome", "Failure category", "Where it failed", "What it should have done differently"),
        "guardian": ("Outcome", "Failure category", "What went wrong", "What it should have done differently")}
P = {"minmax": {"category": 0.1, "step": 0.2}, "mean": {"category": 0.05, "step": 0.1}}
FLAGGED = 0.3          # v2.2: R of a correct answer with a hallucination flag (minmax only; see the rubric doc)
NUMS = r"\d+(?:\s*(?:-|–|to|and|,|&)\s*\d+)*"
IMAGE_REF = re.compile(rf"\bimages?\s+({NUMS})", re.I)
OBS_LINE = re.compile(rf"^images?\s+{NUMS}\s*:\s*(.*)$", re.I)
# "step 2", "steps 2-3", "step 2 or 3", "step 2/3": every number chained after the word step (Dec 11 review: the
# old pattern needed "step" before each number, so "step 2 or 3" passed as one step)
STEP_REF = re.compile(r"\bsteps?\s+(\d+(?:\s*(?:-|–|to|or|and|/|,|&)\s*\d+)*)", re.I)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def dataset(gold):
    return "guardian" if re.search(r"^\s*What went wrong\s*:", gold or "", re.I | re.M) else "vif"


def categories(prompt, ds):
    """Allowed labels: ViFailback's four plus none; Guardian's are listed in each prompt."""
    if ds == "vif":
        return set(VIF_CATEGORIES)
    m = re.search(r"failure category, one of (.+?),? or 'none'", prompt or "", re.S)
    return set(re.findall(r"'([^']+)'", m.group(1))) | {"none"} if m else set()


def n_steps(prompt):
    m = re.search(r"The task steps are:(.*)", prompt or "", re.S)
    return len(re.findall(r"^\s*\d+\.\s", m.group(1), re.M)) if m else 0


def label(value):
    return re.sub(r"^['\"]+|['\".]+$", "", (value or "").strip()).strip().lower()


def parse(text, ds):
    """The answer's fields: every value of each key, the single value (None unless exactly one), outcome,
    category label, step and image numbers from "Where it failed"."""
    vals = {k: re.findall(rf"^\s*{k}\s*:[ \t]*(.*)$", text or "", re.I | re.M) for k in KEYS[ds]}
    one = {k: (v[0].strip() if len(v) == 1 else None) for k, v in vals.items()}
    where = one.get("Where it failed") or ""
    step, img = re.search(r"\bstep\s+(\d+)", where, re.I), re.search(r"\bimage\s+(\d+)", where, re.I)
    return {"vals": vals, "one": one, "outcome": label(one["Outcome"]).capitalize(),
            "category": label(one["Failure category"]), "step": step and int(step.group(1)),
            "image": img and int(img.group(1))}


def hedged_steps(where):
    """True if "Where it failed" names more than one step: the first step reference is a range or alternative ("step
    2 or 3", "steps 3-4", "Step 1/2"), or two different "step N" appear. Later references in the explanation ("so
    steps 6-7 are not completed") do not count by themselves."""
    first = STEP_REF.search(where or "")
    return bool(first and len(set(re.findall(r"\d+", first.group(1)))) > 1) or \
        len(set(re.findall(r"\bstep\s+(\d+)", where or "", re.I))) > 1


def image_refs(text):
    return [int(n) for m in IMAGE_REF.finditer(text or "") for n in re.findall(r"\d+", m.group(1))]


def gate(a, *, require_reasoning=True):
    """Shape checks; returns the failed ones (empty list: S = 1).
    a: dict with prompt, gold, reasoning, output, finish_reason, n_frames."""
    ds = dataset(a["gold"])
    p, why = parse(a["output"], ds), []
    # 1. complete answer: not cut off, the four lines once each and nothing else, every field non-empty
    if a.get("finish_reason") != "stop":
        why.append("cut off")
    if any(len(v) != 1 for v in p["vals"].values()) or len([x for x in (a["output"] or "").splitlines()
                                                            if x.strip()]) != 4:
        why.append("not exactly the four answer lines")
    elif any(len(norm(v)) < 3 for v in p["one"].values()):
        why.append("empty field")
    # 2. allowed labels that agree with each other, numbers in range
    if p["outcome"] not in ("Successful", "Failed"):
        why.append("outcome not Successful or Failed")
    if p["category"] not in categories(a["prompt"], ds):
        why.append("category not an allowed label")
    elif p["outcome"] in ("Successful", "Failed") and (p["outcome"] == "Successful") != (p["category"] == "none"):
        why.append("outcome and category disagree")
    if p["outcome"] == "Failed":
        prose = [p["one"]["What it should have done differently"], p["one"].get("What went wrong")]
        if any(norm(x).startswith("nothing") for x in prose if x):
            why.append("failed but says nothing to fix")
        if ds == "vif" and not (p["step"] and 1 <= p["step"] <= n_steps(a["prompt"])):
            why.append("failed step missing or out of range")
    where = p["one"].get("Where it failed") or ""
    if hedged_steps(where):                                          # v2.2: the image half dropped (diagnostic only)
        why.append("more than one step named (hedging)")
    if not require_reasoning:
        return why
    # 3. reasoning: an observation tied to an image and a non-empty Expected line
    lines = [x.strip() for x in (a["reasoning"] or "").splitlines() if x.strip()]
    if not any(len(norm(m.group(1)).split()) >= 3 for x in lines if (m := OBS_LINE.match(x))):
        why.append("no observation line")
    if not any(len(norm(m.group(1)).split()) >= 3 for x in lines if (m := re.match(r"expected\s*:\s*(.*)", x, re.I))):
        why.append("no expected line")
    return why


def flags(a):
    """v2.2 hallucination flag F: the reasons it is 1 (empty list: F = 0). Two rules (moved out of the shape gate in
    v2.2) plus the image judge: a["judge_flag"] is 1 only if Inkling-2-Small failed the answer on two gradings;
    missing, abstained or errored counts as 0."""
    ds = dataset(a["gold"])
    p, why = parse(a["output"], ds), []
    if any(not 1 <= k <= a["n_frames"] for k in image_refs(a["reasoning"]) + image_refs(a["output"])):
        why.append("image number out of range")
    lines = [x.strip() for x in (a["reasoning"] or "").splitlines() if x.strip()]
    if any(label(m.group(1)) != p["category"] for x in lines if (m := re.match(r"failure category\s*:\s*(.*)", x, re.I))):
        why.append("reasoning category disagrees")
    if a.get("judge_flag"):
        why.append("judge")
    return why


def correct(a):
    """How right the answer is: 'right' (E = 1), 'step' (only the ViFailback step wrong), 'category' (only the
    outcome right) or 'outcome' (outcome wrong)."""
    ds = dataset(a["gold"])
    p, g = parse(a["output"], ds), parse(a["gold"], ds)
    if p["outcome"] != g["outcome"]:
        return "outcome"
    if p["category"] != g["category"]:
        return "category"
    if ds == "vif" and g["outcome"] == "Failed" and p["step"] != g["step"]:
        return "step"
    return "right"


def reward(a, mode="minmax"):
    """v2.2: R = S x (E x (1 - 0.7 x F) + (1 - E) x P). Returns (R, E, level, reasons): reasons lists the failed shape
    checks, then any hallucination flags prefixed "flag: " (flags only change R when E = 1)."""
    why, level, f = gate(a), correct(a), flags(a)
    e = int(level == "right")
    part = {"right": 0.0, "outcome": 0.0, "category": P[mode]["category"], "step": P[mode]["step"]}[level]
    r = 0.0 if why else (FLAGGED if f else 1.0) if e else part
    return r, e, level, why + [f"flag: {x}" for x in f]


def advantages(rs, mode="minmax"):
    """None if the group is dropped (no R = 1 answer, or all R = 1); else one advantage per answer."""
    if max(rs) < 1.0 or min(rs) == 1.0:
        return None
    if mode == "minmax":
        lo, hi = min(rs), max(rs)
        return [2 * (r - lo) / (hi - lo) - 1 for r in rs]
    mu = sum(rs) / len(rs)
    return [r - mu for r in rs]


# ------------------------------------------------------------------ v25 (Dec 12, docs/RL_v25_Plan_2026-12-12.md)
# reward = answer_score x (0.8 + 0.1 x grounding + 0.1 x consistency); advantage = reward minus the group mean.
# v2.2 above is kept untouched: v24's build and reviews reference it.
V25_GRADE = {"right": 1.0, "step": 0.5, "category": 0.5, "outcome": 0.0}


def answer_score(a):
    """v25: 0 for a wrong outcome or an invalid four-line answer; 0.5 for the right outcome with a wrong category
    or step; 1 for fully correct."""
    return 0.0 if gate(a, require_reasoning=False) else V25_GRADE[correct(a)]


def observation_lines(reasoning):
    return [m for line in (reasoning or "").splitlines() if (m := OBS_LINE.fullmatch(line.strip()))]


def grounding(a):
    """Scripted proxy for evidence: a substantive observation tied to an available frame."""
    if "judge_grounding" in a:
        return a["judge_grounding"]
    lines = observation_lines(a["reasoning"])
    return int(
        any(len(norm(line.group(1)).split()) >= 3 for line in lines)
        and all(1 <= n <= a["n_frames"] for line in lines for n in image_refs(line.group(0)))
    )


COMPLETED = re.compile(r"\bevery step (?:was|is) completed\b|\bthe task (?:was|is) completed\b|\bno failure\b", re.I)
FAILED = re.compile(r"\b(?:the task (?:failed|was unsuccessful)|the task was not completed|failure occurred)\b", re.I)


def consistency(a):
    """Scripted proxy using explicit contradictions in the reasoning."""
    if "judge_consistency" in a:
        return a["judge_consistency"]
    p = parse(a["output"], dataset(a["gold"]))
    for line in (a["reasoning"] or "").splitlines():
        category = re.match(r"failure category\s*:\s*(.*)", line.strip(), re.I)
        if category and label(category.group(1)) != p["category"]:
            return 0
    observations = observation_lines(a["reasoning"])
    contradiction = {"Successful": FAILED, "Failed": COMPLETED}.get(p["outcome"])
    return int(bool(observations and contradiction) and
               not any(contradiction.search(line.group(1)) for line in observations))


def reward_v25(a):
    """v25 reward: answer_score x (0.8 + 0.1 x grounding + 0.1 x consistency), fixed for all 5 rounds.
    Returns (R, answer_score, grounding, consistency, level, gate reasons)."""
    why, level = gate(a, require_reasoning=False), correct(a)
    s = 0.0 if why else V25_GRADE[level]
    g, c = grounding(a), consistency(a)
    return s * ((8 + g + c) / 10), s, g, c, level, why


def advantages_v25(rs):
    """v25: reward minus the group mean, no rescaling. None only when every reward is equal (drop the group);
    groups with no full-credit answer are kept."""
    if min(rs) == max(rs):
        return None
    mu = sum(rs) / len(rs)
    return [r - mu for r in rs]


def diagnostics(a):
    """Tracked during RL, never part of R."""
    ds = dataset(a["gold"])
    p, g = parse(a["output"], ds), parse(a["gold"], ds)
    fix = lambda t: (re.search(r"low-level fix:\s*(.+?)\.?\s*$", t or "", re.I | re.M) or [None, None])[1]
    task = re.search(r"The task is:\s*'([^']+)'|objective is to ([^.]+)", a["prompt"] or "")
    words = {w for w in norm(task and (task.group(1) or task.group(2))).split() if len(w) > 3}
    corr = set(norm(p["one"].get("What it should have done differently")).split())
    return {"image_within1": abs(p["image"] - g["image"]) <= 1 if p["image"] and g["image"] else None,
            # Dec 11 review: a correction that names nothing from the task ("Press the elevator button.") still
            # scores 1 today; tracked here until a correction check's precision is measured on real corrections
            "correction_mentions_task": bool(words & corr) if p["outcome"] == "Failed" and words else None,
            "fix_exact": norm(fix(a["output"])) == norm(fix(a["gold"])) if fix(a["gold"]) else None,
            "mentions_task_word": bool(words & set(norm(a["reasoning"]).split())),
            "reasoning_chars": len(a["reasoning"] or "")}


# ------------------------------------------------------------------ full check on our data
ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/media/eslegion/Expansion_2/Halo_Challenge_Datasets/postmortem")


def training_targets():
    """Every SFT training row as an answer: its own reasoning and answer against itself. Each should score 1."""
    import pandas as pd
    out = []
    for _, r in pd.read_parquet(DATA / "pilot/train.parquet").iterrows():
        user, asst = r["messages"][0], r["messages"][1]
        prompt = "".join(c["text"] if c["type"] == "text" else "<image>" for c in user["content"])
        out.append({"id": r["id"], "prompt": prompt, "gold": r["answer"], "output": asst["content"][0]["text"],
                    "reasoning": asst["reasoning_content"], "finish_reason": "stop", "n_frames": prompt.count("<image>")})
    return out


def eval_answers(path, split):
    return [{"id": r["id"], "prompt": r["prompt"], "gold": r["answer"], "output": r["output"], "reasoning": r["reasoning"],
             "finish_reason": r["finish_reason"], "n_frames": r["prompt"].count("<image>")}
            for r in json.load(open(path))[split] if "error" not in r]


def summarise(answers, mode="minmax"):
    scored = [(a, *reward(a, mode)) for a in answers]
    right = [s for s in scored if s[2] == 1]
    return {"n": len(scored), "E=1": len(right), "E=1 zeroed by gate": sum(s[1] == 0 for s in right),
            "E=1 flagged (R = 0.3)": sum(s[1] == FLAGGED for s in right),
            "reasons (E=1)": dict(Counter(w for s in right for w in s[4])),
            "gate fails (all)": sum(any(not w.startswith("flag") for w in s[4]) for s in scored),
            "reasons (all)": dict(Counter(w for s in scored for w in s[4])),
            "levels": dict(Counter(s[3] for s in scored)),
            "R values": dict(sorted(Counter(round(s[1], 2) for s in scored).items()))}, scored


def main():
    report = {}
    report["training targets (all should be R = 1)"], scored = summarise(training_targets())
    report["training targets not R = 1"] = [(s[0]["id"], s[3], s[4]) for s in scored if s[1] != 1.0][:40]
    for split, suffix in (("dev.parquet", ""), ("guardian_test.parquet", "_guardian")):
        runs = {}
        for m in ("base", "ep2", "ep3"):
            report[f"{split} {m}"], runs[m] = summarise(eval_answers(ROOT / f"logs/pm_eval_{m}{suffix}.json", split))
        report[f"{split}: E=1 answers zeroed (examples)"] = [(m, s[0]["id"], s[4]) for m in runs for s in runs[m]
                                                              if s[2] == 1 and s[4]][:30]
        by = {m: {s[0]["id"]: s[1] for s in v} for m, v in runs.items()}
        ids = sorted(set.intersection(*(set(v) for v in by.values())))
        kept = sum(advantages([by[m][i] for m in by]) is not None for i in ids)
        report[f"{split}: 3-model groups kept"] = f"{kept}/{len(ids)}"
    calib = [json.loads(x) for x in open(DATA / "judge_calib3/answers.jsonl")]
    for k in ("label_only", "padded", "fabricated", "trivial_obs", "swapped_frames"):
        rs = [reward(a) for a in calib if a["source"] == k]
        report[f"adversarial {k}"] = {"rewarded": sum(r[0] > 0 for r in rs), "n": len(rs),
                                      "reasons": dict(Counter(w for r in rs for w in r[3]))}
    (ROOT / "logs/reward_v22_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

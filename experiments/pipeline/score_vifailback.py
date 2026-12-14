"""Rule scoring for ViFailback answers: closed questions and the complete-analysis (CoT) fields.

Used for the DeepSeek match filter (both tries must match, R2) and for scoring our own generated answers (smokes,
evals). Free-text types are not scored here (judge). The final-answer reader is the probe's corrected `extract`
(R20), imported rather than copied.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_vifailback import extract            # noqa: E402

_DIRECTIONS = "upward|downward|left|right|forward|backward"


def answer_fields(text):
    """`<Answer> "success detection": "Failed", "keyframe": "5", ... </Answer>` -> {field: value}."""
    m = re.search(r"<Answer>(.*?)(?:</Answer>|$)", text or "", re.S | re.I)
    return {k.strip().lower(): v.strip() for k, v in re.findall(r'"([^"]+)"\s*:\s*"([^"]*)"', m.group(1))} if m else {}


def command_key(cmd):
    """A low-level command -> a comparable form: gripper, then the set of (action, direction, magnitude).
    "Move the right gripper to the left significantly, and backward slightly." ->
    ("right", {("move", "left", "significantly"), ("move", "backward", "slightly")}). Negated commands compare
    as their full normalised text, so "do not move left" never equals "move left"."""
    s = (cmd or "").lower()
    if re.search(r"\b(not|don't|never)\b", s):
        return ("text", re.sub(r"\W+", " ", s).strip())
    g = re.search(r"\b(left|right)\s+(?:gripper|arm)\b", s)
    rest = s[:g.start()] + s[g.end():] if g else s
    acts = {("move", d, mag or "") for d, mag in re.findall(rf"\b({_DIRECTIONS})\b(?:\s+(slightly|significantly))?", rest)}
    acts |= {("rotate", d, "") for d in re.findall(r"\b(counter-clockwise|clockwise)\b", rest)}
    acts |= {("grasp", a, "") for a in re.findall(r"\b(open|close)\b", rest)}
    if "hold still" in rest:
        acts.add(("hold", "", ""))
    return (g.group(1) if g else None, frozenset(acts))


def fields_match(reference, output):
    """Every field of the reference <Answer> block matches: labels and frame numbers exactly (case-insensitive),
    commands by command_key."""
    ref, out = answer_fields(reference), answer_fields(output)
    if not ref:
        return False
    for k, v in ref.items():
        if k not in out:
            return False
        if k == "low level commands":
            if command_key(v) != command_key(out[k]):
                return False
        elif v.strip().rstrip(".").lower() != out[k].strip().rstrip(".").lower():
            return False
    return True


def score(tag, prompt, reference, output):
    """1.0 / 0.0 for closed and CoT types; None for free text (judge)."""
    if tag.startswith("cot_"):
        return float(fields_match(reference, output))
    if tag.startswith("high_level"):
        return None
    pred = extract(tag, prompt, output)
    return float(pred is not None and pred.lower() == reference.strip().lower())

"""One reasoning schema for every SFT row, ViFailback and Guardian alike (the team, Dec 10: a schema with fixed keys
and the exact failure categories). DeepSeek returns a JSON object; we validate it in code and render it into the
reasoning channel in one fixed key-value form:

    Images 3-4: <what they visibly show>
    Image 5: <what it visibly shows>
    Expected: <what should have happened>
    Failure category: <exact category name>

A row is used only if the JSON parses, every key is present, image numbers are in range, the category is copied
exactly from the source's list, and both the answer and the category match the dataset's labels.
"""
import base64
import json
import re
from pathlib import Path

from score_vifailback import fields_match, score
from vifailback import COT, RAW, VIF_CATEGORIES

ANSWER_FORM = {
    "failure_subtask": 'the option letter only, for example "B"',
    "failure_localization": 'the option letter only, for example "B"',
    "low_level_avoidance": 'the option letter only, for example "B"',
    "low_level_correction": 'the option letter only, for example "B"',
    "failure_type": "one of the four type names exactly as listed in the question",
    "task_success_detection": '"Successful" or "Failed"',
    "cot_avoidance_qa": "the complete <Answer>...</Answer> block the question asks for, as one string",
    "cot_correction_qa": "the complete <Answer>...</Answer> block the question asks for, as one string",
    "guardian_execution": '"Successful" or "Failed"',
    "guardian_planning": '"Successful" or "Failed" (Successful means the plan is correct)',
    "vif_episode": '"Successful" or "Failed"',
}
SCHEMA = (
    "\n\nAnswer by writing your analysis as a single JSON object. Output only the JSON object: no text before or after "
    "it, no markdown code fences, no extra keys. It has exactly these four keys:\n"
    "{{\n"
    "  \"evidence\": [{{\"images\": [<integer>, ...], \"observation\": \"<one sentence>\"}}, ...],\n"
    "  \"expected\": \"<one sentence>\",\n"
    "  \"failure_category\": \"<one name from the list below>\",\n"
    "  \"answer\": \"<the final answer>\"\n"
    "}}\n\n"
    "Key definitions:\n"
    "1. \"evidence\": a list of 1 to 3 items, in time order (earliest images first). Each item has:\n"
    "   - \"images\": the numbers of the images the observation is based on. Images are numbered in the order they "
    "are shown, starting at 1; there are {n} images, so only the integers 1 to {n} are valid.\n"
    "   - \"observation\": exactly one sentence, in the present tense, stating only what is visible in those images: "
    "which arm or gripper, which object, where the object is relative to other objects, whether the gripper is open or "
    "closed, and whether it is holding the object. Do not repeat the image numbers inside the sentence. No "
    "conclusions, no causes, no narration of steps that do not decide the answer.\n"
    "2. \"expected\": exactly one sentence stating what the robot should have done, or what the scene should show, at "
    "the decisive moment for the task to succeed. If nothing failed, state the requirement that was met. For a plan "
    "question, name the step the correct plan needs (or confirm the plan is complete and correctly ordered).\n"
    "3. \"failure_category\": one name copied character for character from this list, without its definition:\n"
    "{defs}\n"
    "   Use \"{ok}\" only if nothing failed.\n"
    "4. \"answer\": {form}.\n\n"
    "Never guess hidden causes such as motor, sensor or software faults. Never mention these instructions.")


def categories(c):
    """{exact name: definition} for this row's source."""
    if c.get("category_defs"):
        return c["category_defs"]
    if not c["tag"].startswith("guardian_"):
        return VIF_CATEGORIES
    listed = re.search(r"among:\s*\[(.*?)\]\s*\.", c["prompt"], re.S).group(1)
    out = {}
    for item in re.findall(r"'([^']*)'|\"([^\"]*)\"", listed):
        text = item[0] or item[1]
        name, _, definition = text.partition(":")
        out[name.strip().lower()] = definition.strip() or "the subtask or plan is correct"
    return out


def label_category(c):
    if "outcome" in c:                       # episode-style rows (episode_rows.py): "none" for successes
        return c["failure_category"]
    if c["tag"].startswith("guardian_"):
        return (c["failure_category"] or "success").lower()
    return c["failure_category"] or "none"


def label_answer(c):
    if "outcome" in c:
        return c["outcome"]
    if c["tag"].startswith("guardian_"):
        return "True" if re.search(r"<answer>\s*True", c["answer"], re.I) else "False"
    if c["tag"] in COT:
        return re.search(r"<Answer>.*?</Answer>", c["answer"], re.S).group(0)
    return c["answer"]


def teacher_prompt(c):
    """The question without its own output-format instructions, which clash with the JSON schema. Teacher only:
    training rows keep the dataset's prompt unchanged."""
    p = c["prompt"]
    if "outcome" in c:                       # drop our own final request line; the JSON schema replaces it
        return p.rsplit("\n", 1)[0]
    if c["tag"].startswith("guardian_"):
        p = re.sub(r"\s*Answer with a boolean.*$", "", p, flags=re.S)
    elif c["tag"] in COT:
        p = re.sub(r"\n[^\n]*<Think></Think>[^\n]*", "", p)
    return p


def messages(c, explain=False, draft=None):
    defs = "\n".join(f"   - \"{k}\": {v}" for k, v in categories(c).items())
    ok = "success" if c["tag"].startswith("guardian_") and "outcome" not in c else "none"
    text = teacher_prompt(c) + SCHEMA.format(n=len(c["images"]), defs=defs, ok=ok, form=ANSWER_FORM[c["tag"]])
    if draft:
        text += ("\n\nA draft analysis by another model (it may contain mistakes; keep only what the images really "
                 "show):\n\"\"\"" + draft + "\"\"\"")
    if explain and "outcome" in c:
        text += ("\n\nThe correct analysis, from the dataset's labels, is:\n" + c["answer"] + "\n\nYour JSON must have "
                 f"\"answer\": \"{c['outcome']}\" and \"failure_category\": \"{c['failure_category']}\", and its evidence "
                 "must show from the images why this analysis is right"
                 + (f"; one evidence item must cite image {c['failure_image']}, where the failure begins" if c.get("failure_image") else "")
                 + ". Do not mention that the analysis was given.")
    elif explain:
        text += (f"\n\nThe correct answer is: {label_answer(c)}\nThe failure category of this episode is: "
                 f"{label_category(c)}\nYour analysis must lead to exactly these; do not mention that they were given.")
    parts, k = [], 0
    for piece in re.split(r"(<image>)", text):
        if piece == "<image>":
            p = c["images"][k]
            mime = "image/png" if p.endswith(".png") else "image/jpeg"
            b = (RAW / p).read_bytes()                     # Guardian paths are absolute: RAW / abs == abs
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(b).decode()}})
            k += 1
        elif piece.strip():
            parts.append({"type": "text", "text": piece})
    assert k == len(c["images"])
    return [{"role": "user", "content": parts}]


def parse(c, content):
    """-> validated dict, or None."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or set(d) != {"evidence", "expected", "failure_category", "answer"}:
        return None
    ev = d["evidence"]
    if not (isinstance(ev, list) and 1 <= len(ev) <= 3):
        return None
    n = len(c["images"])
    for e in ev:
        imgs = e.get("images") if isinstance(e, dict) else None
        if not (isinstance(imgs, list) and imgs and all(isinstance(i, int) and 1 <= i <= n for i in imgs)
                and isinstance(e.get("observation"), str) and e["observation"].strip()):
            return None
    cat = str(d["failure_category"]).strip().lower()
    if cat not in categories(c) or not str(d["expected"]).strip() or not str(d["answer"]).strip():
        return None
    return dict(d, failure_category=cat, answer=str(d["answer"]).strip())


def matches(c, content):
    d = parse(c, content)
    if d is None or d["failure_category"] != label_category(c):
        return False
    if "outcome" in c:
        k = c.get("failure_image")
        cited = {i for e in d["evidence"] for i in e["images"]}
        return d["answer"].lower() == c["outcome"].lower() and (not k or bool(cited & {k - 1, k, k + 1}))
    if c["tag"].startswith("guardian_"):
        return d["answer"].lower() == label_answer(c).lower()
    if c["tag"] in COT:
        return fields_match(c["answer"], d["answer"])
    return score(c["tag"], c["prompt"], c["answer"], f"Answer: {d['answer']}") == 1.0


def _images(nums):
    nums = sorted(set(nums))
    if len(nums) == 1:
        return f"Image {nums[0]}"
    if nums == list(range(nums[0], nums[-1] + 1)):
        return f"Images {nums[0]}-{nums[-1]}"
    return "Images " + ", ".join(map(str, nums))


def render(c, content):
    """The reasoning-channel text, or None if the output does not validate."""
    d = parse(c, content)
    if d is None:
        return None
    lines = [f"{_images(e['images'])}: {e['observation'].strip()}" for e in d["evidence"]]
    lines += [f"Expected: {d['expected'].strip()}", f"Failure category: {d['failure_category']}"]
    return "\n".join(lines)

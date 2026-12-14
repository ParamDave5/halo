"""Answer scoring (plan 4.4). The same code scores sampling, DPO pairs and evaluation.

Every answer is scored from its single `Answer: <value>` line; none or several such lines score 0.
"""
import math
import re

_ANSWER_LINE = re.compile(r"^\s*Answer:\s*(.*?)\s*$", re.MULTILINE)
# A letter answer may be written "B", "(B)", "B.", "B)" or "B. left"; "Because" must not count as B.
_LETTER = re.compile(r"^\(?([A-Za-z])\)?(?:[.):]|\s|$)")
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?")


def parse_answer(text):
    """Return the value of the only `Answer:` line, or None if there is not exactly one."""
    values = _ANSWER_LINE.findall(text or "")
    return values[0] if len(values) == 1 else None


def split_inkling_output(raw):
    """Inkling 2's generated text, decoded with its special tokens, -> (reasoning, answer text, finished).
    The model writes <|content_thinking|>reasoning<|end_message|>, then <|content_text|>answer<|end_message|>, and
    stops at <|content_model_end_sampling|> (its eos token; chat_template.jinja). No stop token = cut off. Only the
    answer text is scored, so an `Answer:` line inside the reasoning does not count."""
    finished = "<|content_model_end_sampling|>" in raw
    raw = raw.split("<|content_model_end_sampling|>")[0]
    reasoning = raw.split("<|content_thinking|>", 1)[1].split("<|end_message|>")[0] if "<|content_thinking|>" in raw else ""
    content = raw.rsplit("<|content_text|>", 1)[1].split("<|end_message|>")[0] if "<|content_text|>" in raw else ""
    return reasoning.strip(), content.strip(), finished


def _norm(s):
    return re.sub(r"[\s.*`]+$", "", s.strip().strip("*`")).strip().casefold()


def _number(s):
    m = _NUMBER.match(s.strip().replace(",", ""))
    return float(m.group()) if m else None


def score(text, gold, reward_fn, truncated=False):
    """Score one answer text against the gold answer. Returns a float in [0, 1], or None for replay rows."""
    if reward_fn == "none":
        return None
    if reward_fn not in ("exact_match", "count", "relative_error"):
        raise ValueError(f"unknown reward_fn {reward_fn!r}")
    value = parse_answer(text)
    if truncated or value is None:              # validity rule (G)
        return 0.0

    if reward_fn == "exact_match":
        if re.fullmatch(r"[A-Z]", gold):        # letter answers
            m = _LETTER.match(value.strip())
            return float(bool(m) and m.group(1).upper() == gold)
        return float(_norm(value) == _norm(gold))

    pred, ref = _number(value), _number(gold)
    if pred is None or ref is None:
        return 0.0
    if reward_fn == "count":
        return math.exp(-abs(pred - ref))
    if ref == 0:                                # relative error undefined: exact only
        return float(pred == 0)
    return math.exp(-5 * abs(pred - ref) / abs(ref))

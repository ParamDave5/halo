"""Postmortem probe (D12): base Inkling 2 Mini on a stratified sample of ViFailback-Bench, through OpenRouter.

Spends OpenRouter credit and, for the free-text questions, Nebius credit (GPT-oss-120B judge,
the team's key). Go-ahead: the team, Dec 10. A hard cost guard stops new calls once the running total passes --max-usd.

Prompts are the benchmark's own, with images placed where its <image> tags are and no added `Answer:` line.
Multiple-choice and label questions are scored by exact match (the letter, the exact option text or the label);
free-text questions by a GPT-oss-120B judge on the paper's three criteria (similarity, completeness, functional
equivalence), 0-10 each, averaged to 0-100.

    python -I pipeline/probe_vifailback.py --sample <data>/postmortem/probe_sample.json \
        --frames <data>/postmortem/raw/vifailback --out <data>/postmortem/probe --first 10
"""
import argparse
import base64
import concurrent.futures as cf
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ask_model import MODEL, PROVIDER, read_env   # same model and pinned deployment as E0

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1"
JUDGE = "openai/gpt-oss-120b"
JUDGE_PRICE = (0.15, 0.60)          # $ per million tokens, as in pb_judge.py
LABELS = {"task_success_detection": ["Successful", "Failed"],
          "failure_type": ["gripper 6d-pose", "gripper state", "task planning", "human intervention"]}
LETTER_TYPES = {"failure_localization", "failure_subtask", "low_level_avoidance", "low_level_correction"}
FREE_TEXT = {"high_level_reason", "high_level_avoidance", "high_level_correction"}
JUDGE_PROMPT = """You grade a robot failure analysis against a reference answer.
Task question:
{question}

Reference answer:
{reference}

Model answer:
{answer}

Score the model answer from 0 to 10 on each criterion: semantic similarity to the reference, completeness of
the key content, and functional equivalence (would it lead to the same action or conclusion). Reply with JSON
only: {{"similarity": n, "completeness": n, "functional": n}}"""


def post(url, key, body, timeout=300, retries=6):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                time.sleep(10 * (attempt + 1))
                continue
            return {"error": {"code": e.code, "message": e.read().decode()[:500]}}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(10 * (attempt + 1))
                continue
            return {"error": {"code": None, "message": repr(e)[:500]}}


def messages_for(item, frames):
    """The benchmark prompt with each <image> tag replaced by the next frame, in order."""
    text, paths = item["messages"][0]["content"], list(item["images"])
    parts, k = [], 0
    for piece in re.split(r"(<image>)", text):
        if piece == "<image>":
            b = (frames / paths[k]).read_bytes()
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}})
            k += 1
        elif piece.strip():
            parts.append({"type": "text", "text": piece})
    assert k == len(paths), (item["bench_index"], k, len(paths))
    return [{"role": "user", "content": parts}]


def extract(tag, question, content):
    """Final answer -> the gold format (letter or label), or None.

    Letters: a leading letter ("B", "(B)", "B. ..."), then "answer is B" / "Answer: B", then the exact option text.
    No fallback to the last capital letter: it misread "6D-pose" as option D (review, Dec 10).
    Labels: whole words only, and "unsuccessful" / "not successful" never count as "Successful"."""
    c = re.sub(r"</?answer>", " ", content or "", flags=re.I).strip()
    if tag in LABELS:
        low = re.sub(r"\b(unsuccessful(ly)?|not\s+successful(ly)?)\b", "failed", c.lower())
        hits = [(m.start(), l) for l in LABELS[tag] for m in re.finditer(r"(?<![\w-])" + re.escape(l.lower()) + r"(?![\w-])", low)]
        return max(hits)[1] if hits else None
    m = re.match(r"\(?([A-D])(?:[\).:]|\s|$)", c)
    if m:
        return m.group(1)
    m = re.findall(r"answer\s*(?:is|:)\s*\**\(?([A-D])\b", c, re.I)
    if m:
        return m[-1].upper()
    for letter, opt in re.findall(r"^([A-D])\.\s*(.+?)\s*$", question, re.M):   # the exact option text counts
        if c.rstrip(".").strip().lower() == opt.rstrip(".").strip().lower():
            return letter
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", required=True)
    ap.add_argument("--frames", required=True, help="local folder holding annotated_data/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=0, help="only the first N questions (cost check)")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-usd", type=float, default=1.50, help="stop new calls past this running total")
    ap.add_argument("--env", default=str(Path(".env")))
    args = ap.parse_args()

    env = read_env(args.env)
    or_key, nb_key = env["OPENROUTER_API_KEY_2"], env["NEBIUS_API_KEY_2"]
    or_url = (env.get("OPENROUTER_BASE_URL_2") or "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
    frames, out = Path(args.frames), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "calls.jsonl"
    done = {json.loads(l)["bench_index"] for l in log.open()} if log.exists() else set()
    spent = sum(json.loads(l).get("cost", 0) or 0 for l in log.open()) if log.exists() else 0.0
    sample = json.load(open(args.sample))
    if args.first:   # one of each type first, so the cost check sees every kind of question
        by_tag = defaultdict(list)
        for x in sample:
            by_tag[x["tag"]].append(x)
        order = [x for group in zip(*by_tag.values()) for x in group] + sample
        sample = list({x["bench_index"]: x for x in order}.values())[:args.first]
    todo = [x for x in sample if x["bench_index"] not in done]
    lock, state = threading.Lock(), {"spent": spent, "stopped": False}

    def one(x):
        with lock:
            if state["spent"] >= args.max_usd:
                state["stopped"] = True
                return
        body = {"model": MODEL, "messages": messages_for(x, frames), "temperature": args.temperature,
                "max_tokens": args.max_tokens, "seed": 0, "reasoning": {"effort": args.effort},
                "usage": {"include": True}, "provider": {"order": [PROVIDER], "allow_fallbacks": False}}
        r = post(or_url, or_key, body)
        rec = {"bench_index": x["bench_index"], "tag": x["tag"], "n_images": len(x["images"]),
               "gold": x["messages"][1]["content"].strip()}
        if "error" in r:
            rec["error"] = r["error"]
        else:
            ch, u = r["choices"][0], r.get("usage") or {}
            content = ch["message"].get("content") or ""
            rec.update(content=content, reasoning_chars=len(ch["message"].get("reasoning") or ""),
                       finish=ch.get("finish_reason"), prompt_tokens=u.get("prompt_tokens"),
                       completion_tokens=u.get("completion_tokens"), cost=u.get("cost") or 0)
            if x["tag"] in FREE_TEXT:
                q = re.sub(r"(<image>)+", "[frames]", x["messages"][0]["content"])
                j = post(NEBIUS_URL + "/chat/completions", nb_key,
                         {"model": JUDGE, "temperature": 0, "max_tokens": 2048, "messages": [{"role": "user",
                          "content": JUDGE_PROMPT.format(question=q, reference=rec["gold"], answer=content)}]})
                if "error" in j:
                    rec["judge_error"] = j["error"]
                else:
                    ju = j.get("usage") or {}
                    rec["judge_cost"] = ((ju.get("prompt_tokens") or 0) * JUDGE_PRICE[0]
                                         + (ju.get("completion_tokens") or 0) * JUDGE_PRICE[1]) / 1e6
                    m = re.search(r"\{.*\}", j["choices"][0]["message"].get("content") or "", re.S)
                    try:
                        sc = json.loads(m.group(0))
                        rec["score"] = round(10 * sum(float(sc[k]) for k in ("similarity", "completeness", "functional")) / 3, 1)
                    except Exception:
                        rec["judge_error"] = "unparsed"
            else:
                pred = extract(x["tag"], x["messages"][0]["content"], content)
                rec.update(pred=pred, score=100.0 if pred is not None and pred.lower() == rec["gold"].lower() else 0.0)
        with lock:
            state["spent"] += (rec.get("cost") or 0) + (rec.get("judge_cost") or 0)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))

    recs = [json.loads(l) for l in log.open()]
    ok = [r for r in recs if "score" in r]
    per = defaultdict(list)
    for r in ok:
        per[r["tag"]].append(r["score"])
    summary = {"answered": len(ok), "errors": len(recs) - len(ok), "stopped_by_guard": state["stopped"],
               "openrouter_usd": round(sum(r.get("cost") or 0 for r in recs), 4),
               "judge_usd": round(sum(r.get("judge_cost") or 0 for r in recs), 4),
               "cut_off": sum(r.get("finish") == "length" for r in recs),
               "no_answer_found": sum(1 for r in ok if r.get("pred", "x") is None),
               "per_type": {t: {"n": len(v), "score": round(sum(v) / len(v), 1)} for t, v in sorted(per.items())}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

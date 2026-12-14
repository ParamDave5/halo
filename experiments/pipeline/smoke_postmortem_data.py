"""Postmortem smoke data: about 48 rows with DeepSeek reasoning, for the pipeline smoke (16 rows) and the
memorisation smoke (32 rows). Approved Dec 10: smoke rows only, DeepSeek on the team's Nebius key.
No full conversion. Three steps, each resumable:

  pick   choose candidates from non-benchmark task families (one question per episode, seeded), apply the
         inserted-frame removal, write <out>/candidates.json and <out>/files.txt (frames to download)
  teach  DeepSeek V4.1 Flash on Nebius: closed and complete-analysis questions twice (kept only if both tries match
         the key, R2); free-text rows once, explaining the given answer. Calls go to <out>/teacher.jsonl. $ guard.
  topup  for slots still short after teach: one DeepSeek call per missing row (plus one spare) on unused candidates,
         explaining the dataset's own answer (try 9). Smoke rows only: DeepSeek matched the key
         too rarely on subtask and complete analysis. Same log and $ guard.
  build  keep passing rows, run the row checks, write <out>/pipeline.parquet and <out>/memo.parquet; slots still
         short are filled from the top-up calls

Memorisation mix is about half failed-subtask rows (Dec 10); free text only in the pipeline smoke (no rule scorer).
  python -I pipeline/smoke_postmortem_data.py pick --out <drive>/postmortem/smoke
  python -I pipeline/smoke_postmortem_data.py teach --out <drive>/postmortem/smoke --max-usd 1.50
  python -I pipeline/smoke_postmortem_data.py build --out <drive>/postmortem/smoke
"""
import argparse
import base64
import concurrent.futures as cf
import json
import random
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ask_model import NEBIUS_MODELS, NEBIUS_URL, read_env      # noqa: E402
from probe_vifailback import post                               # noqa: E402
from score_vifailback import answer_fields, fields_match, score  # noqa: E402
from vifailback import (CLOSED, COT, FREE_TEXT, RAW, TRAIN_JSON, benchmark_families, check_row,  # noqa: E402
                        drop_inserted, estimate_tokens, load, to_row)

TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
# (set, tag, rows wanted); candidates = 2x wanted, so the both-tries filter can drop some.
MIX = [("memo", "failure_subtask", 16), ("memo", "failure_localization", 4), ("memo", "failure_type", 4),
       ("memo", "low_level_correction", 4), ("memo", "cot_avoidance_qa", 4),
       ("pipeline", "failure_subtask", 3), ("pipeline", "failure_localization", 2), ("pipeline", "failure_type", 1),
       ("pipeline", "low_level_avoidance", 2), ("pipeline", "task_success_detection", 2),
       ("pipeline", "cot_correction_qa", 2), ("pipeline", "high_level_reason", 2), ("pipeline", "longest", 2)]
MAX_REASONING_CHARS = 4200          # about 1,200 tokens (proposal, section 3, step 6)
# Reasoning style from the team's SFT data contract (section 2, Dec 10): 2-4 sentences, observation -> expected vs actual
# -> conclusion; only what is visible; no padding, scene narration, repeated labels or guessed hidden causes.
STYLE = ("In 2-4 sentences, state what the images show that decides it (cite image numbers), what should have "
         "happened instead, and so the answer. Say only what is visible: no narration of unrelated steps and no "
         "guessed hidden causes such as motor or sensor faults.")
CLOSED_SUFFIX = "\n\nFirst explain your reasoning. " + STYLE + " Then end with a final line of the form `Answer: <your answer>`."
COT_SUFFIX = "\n\nKeep the <Think> block short and based only on what the images show. " + STYLE
EXPLAIN = 9                          # try number of the top-up calls
EXPLAIN_CLOSED = ("\n\nThe correct answer is: {answer}\nExplain, as your own reasoning, what in the images leads to "
                  "this answer; do not mention that the answer was given. " + STYLE.replace("{", "{{").replace("}", "}}")
                  + " Then end with a final line of the form `Answer: {answer}`.")
EXPLAIN_COT = ("\n\nThe correct final block is:\n{answer}\nWrite a <Think> block, as your own reasoning, that leads to "
               "exactly this block; do not mention that it was given. " + STYLE + " Then repeat the block unchanged.")
GUARDIAN_SUFFIX = ("\n\nFirst explain your reasoning. " + STYLE + " Then give the answer and category in exactly the tag "
                   "format asked above.")
GUARDIAN_PARAPHRASE = ("\n\nA draft reasoning for this question:\n\"\"\"{trace}\"\"\"\nRewrite it as your own reasoning, "
                       "keeping only what the images really show. " + STYLE.replace("{", "{{").replace("}", "}}")
                       + " Then give the answer and category in exactly the tag format asked above.")
GUARDIAN_EXPLAIN = ("\n\nThe correct answer is: {answer}\nExplain, as your own reasoning, what in the images leads to "
                    "this answer; do not mention that the answer was given. " + STYLE.replace("{", "{{").replace("}", "}}")
                    + " Then repeat the answer and category in exactly that tag format.")
FREE_SUFFIX = ("\n\nA reference answer is: \"{answer}\"\nExplain, as your own reasoning, what the images show that "
               "supports this answer; do not mention a reference or a given answer. " + STYLE)


def pick(out, seed):
    bench = benchmark_families()
    pool = [r for r in load(TRAIN_JSON) if r["family"] not in bench]
    rng = random.Random(seed)
    rng.shuffle(pool)
    used, chosen = set(), []
    for set_name, tag, want in MIX:
        got, successes = 0, 0
        cands = pool
        if tag == "longest":   # longest rows that still fit, any closed type: tests memory and the token limit
            cands = sorted((r for r in pool if r["tag"] in CLOSED), key=lambda r: -len(r["images"]))
        for r in cands:
            if got >= 2 * want:
                break
            if r["episode"] in used or (tag != "longest" and r["tag"] != tag):
                continue
            if tag == "task_success_detection" and (r["answer"] == "Successful") != (successes < want):
                continue       # half Successful, half Failed
            new, why = drop_inserted(r)
            if new is None or estimate_tokens(new, "x" * 3500) > 6144:
                continue
            used.add(r["episode"])
            successes += r["answer"] == "Successful"
            chosen.append(dict(new, set=set_name, slot=tag, want=want))
            got += 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.json").write_text(json.dumps(chosen, indent=1))
    files = sorted({p for r in chosen for p in r["images"]})
    (out / "files.txt").write_text("\n".join(files) + "\n")
    print(f"{len(chosen)} candidates from {len({r['family'] for r in chosen})} families, {len(files)} frames")


def teacher_messages(rec, explain=False):
    if rec["tag"].startswith("guardian_"):     # Guardian rows (pipeline/guardian.py): the prompt asks for tags
        text = rec["prompt"] + (GUARDIAN_EXPLAIN.format(answer=rec["answer"]) if explain else
                                GUARDIAN_PARAPHRASE.format(trace=rec["trace"]) if rec.get("trace") else GUARDIAN_SUFFIX)
    elif explain:
        text = rec["prompt"] + (EXPLAIN_COT if rec["tag"] in COT else EXPLAIN_CLOSED).format(answer=rec["answer"])
    elif rec["tag"] in FREE_TEXT:
        text = rec["prompt"] + FREE_SUFFIX.format(answer=rec["answer"])
    else:
        text = rec["prompt"] + (COT_SUFFIX if rec["tag"] in COT else CLOSED_SUFFIX)
    parts, k = [], 0
    for piece in re.split(r"(<image>)", text):
        if piece == "<image>":
            b = (RAW / rec["images"][k]).read_bytes()          # Guardian paths are absolute: RAW / abs == abs
            mime = "image/png" if rec["images"][k].endswith(".png") else "image/jpeg"
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(b).decode()}})
            k += 1
        elif piece.strip():
            parts.append({"type": "text", "text": piece})
    assert k == len(rec["images"])
    return [{"role": "user", "content": parts}]


def teach(out, max_usd, workers, env_path, topup=False):
    key = read_env(env_path)["NEBIUS_API_KEY_2"]          # the team's Nebius key (ledger)
    price_in, price_out = NEBIUS_MODELS[TEACHER]["price"]
    cands = json.loads((out / "candidates.json").read_text())
    log = out / "teacher.jsonl"
    done = {(c["row"], c["try"]) for c in map(json.loads, log.open())          # errors and cut-offs are retried
            if "error" not in c and c.get("finish") != "length"} if log.exists() else set()
    spent = sum(json.loads(l).get("cost", 0) for l in log.open()) if log.exists() else 0.0
    if topup:
        _, unused_by_slot, short = select(cands, load_calls(out))
        jobs = [(c, EXPLAIN) for key, n in short.items() for c in unused_by_slot.get(key, [])[:n + 1]
                if (c["row"], EXPLAIN) not in done]
    else:
        jobs = [(c, t) for c in cands for t in range(1 if c["tag"] in FREE_TEXT else 2) if (c["row"], t) not in done]
    lock, state = threading.Lock(), {"spent": spent}

    def one(job):
        c, t = job
        with lock:
            if state["spent"] >= max_usd:
                return
        r = post(NEBIUS_URL + "/chat/completions", key,
                 {"model": TEACHER, "messages": teacher_messages(c, t == EXPLAIN), "temperature": 0.6, "max_tokens": 8192,   # 4,096 cut off 22 of 188 (Dec 10)
                 
                  "seed": t}, timeout=600)
        rec = {"row": c["row"], "try": t, "tag": c["tag"]}
        if "error" in r:
            rec["error"] = r["error"]
        else:
            u, msg = r.get("usage") or {}, r["choices"][0]["message"]
            rec.update(content=msg.get("content") or "", finish=r["choices"][0].get("finish_reason"),
                       prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                       cost=((u.get("prompt_tokens") or 0) * price_in + (u.get("completion_tokens") or 0) * price_out) / 1e6)
        with lock:
            state["spent"] += rec.get("cost", 0)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    print(f"{len(jobs)} calls this run; total spent about ${state['spent']:.3f}")


def reasoning_of(rec, content):
    """The text that goes in the reasoning channel, or None if the try is unusable."""
    if rec["tag"].startswith("guardian_"):
        text = re.split(r"<answer>", content, 1, flags=re.I)[0]
        text = re.sub(r"(?im)^\s*\**answer\**\s*:.*$", "", re.sub(r"</?think>", "", text, flags=re.I))
    elif rec["tag"] in COT:
        m = re.search(r"<Think>(.*?)</Think>", content, re.S | re.I)
        text = m.group(1) if m else ""
    elif rec["tag"] in FREE_TEXT:
        text = content
        if re.search(r"\b(reference|given answer|provided answer)\b", text, re.I):
            return None
    else:
        text = re.sub(r"(?im)^\s*\**answer\**\s*:.*$", "", content)
    text = text.strip()
    return text if text and len(text) <= MAX_REASONING_CHARS else None


def load_calls(out):
    calls = {}
    for c in map(json.loads, (out / "teacher.jsonl").open()):
        if "error" not in c and c.get("finish") != "length":
            calls.setdefault(c["row"], {})[c["try"]] = c["content"]
    return calls


def make_row(c, content, report):
    reasoning = reasoning_of(c, content)
    if reasoning is None:
        report["unusable_reasoning"] += 1
        return None
    row = to_row(c, reasoning)
    problems = check_row(row, c)
    if problems:
        report["check_failed"].append((c["row"], problems))
        return None
    return row


def select(cands, calls, use_explain=False):
    """Rows per set from matched tries; with use_explain, slots still short take top-up rows.
    Returns (rows, unused candidates per slot, rows still short per slot)."""
    rows = {"pipeline": [], "memo": []}
    filled, used = {}, set()
    report = {"no_match": 0, "unusable_reasoning": 0, "check_failed": [], "missing_calls": 0, "explained": 0}
    for c in cands:
        key = (c["set"], c["slot"])
        if filled.get(key, 0) >= c["want"]:
            continue
        tries = {t: v for t, v in calls.get(c["row"], {}).items() if t != EXPLAIN}
        need = 1 if c["tag"] in FREE_TEXT else 2
        if len(tries) < need:
            report["missing_calls"] += 1
            continue
        if c["tag"] not in FREE_TEXT:
            ok = all((fields_match(c["answer"], t) if c["tag"] in COT else score(c["tag"], c["prompt"], c["answer"], t) == 1.0)
                     for t in tries.values())
            if not ok:
                report["no_match"] += 1
                continue
        row = make_row(c, tries[0], report)
        if row:
            rows[c["set"]].append(row)
            used.add(c["row"])
            filled[key] = filled.get(key, 0) + 1
    if use_explain:      # the explained answer must still score right against the key
        for c in cands:
            key, text = (c["set"], c["slot"]), calls.get(c["row"], {}).get(EXPLAIN)
            if filled.get(key, 0) >= c["want"] or c["row"] in used or text is None:
                continue
            ok = fields_match(c["answer"], text) if c["tag"] in COT else score(c["tag"], c["prompt"], c["answer"], text) == 1.0
            row = make_row(c, text, report) if ok else None
            if row:
                rows[c["set"]].append(row)
                used.add(c["row"])
                filled[key] = filled.get(key, 0) + 1
                report["explained"] += 1
    unused = {}
    for c in cands:
        if c["row"] not in used:
            unused.setdefault((c["set"], c["slot"]), []).append(c)
    short = {(s_, t): w - filled.get((s_, t), 0) for s_, t, w in MIX if filled.get((s_, t), 0) < w}
    report["filled"] = {f"{s_}/{t}": n for (s_, t), n in sorted(filled.items())}
    report["short"] = {f"{s_}/{t}": n for (s_, t), n in short.items()}
    select.report = report
    return rows, unused, short


def build(out):
    import datasets
    cands = json.loads((out / "candidates.json").read_text())
    rows, _, _ = select(cands, load_calls(out), use_explain=True)
    report = select.report
    for name, rs in rows.items():
        if rs:
            ds = datasets.Dataset.from_list(rs).cast_column("images", datasets.Sequence(datasets.Image()))
            ds.to_parquet(str(out / f"{name}.parquet"))
        report[f"{name}_rows"] = len(rs)
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["pick", "teach", "topup", "build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-usd", type=float, default=1.50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--env", default=str(Path(".env")))
    a = ap.parse_args()
    out = Path(a.out)
    if a.step == "pick":
        pick(out, a.seed)
    elif a.step in ("teach", "topup"):
        teach(out, a.max_usd, a.workers, a.env, topup=a.step == "topup")
    else:
        build(out)


if __name__ == "__main__":
    main()

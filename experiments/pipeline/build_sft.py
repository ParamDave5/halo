"""Build the RS-SFT set from the base model's logged answers (plan 4.6 steps 4-6, 4.7, Section 5 SFT mix).

Per question (pass rate from all its answered calls; "correct" means a score of exactly 1.0):
  sometimes right  keep; two-option questions need at least 75% right (3 of 4, 6 of 8) against guessing, questions with
                   3+ options at least 50% (2 of 4, 4 of 8; Dec 8)
  always right     keep ALWAYS_KEEP of them (all since Dec 8), seeded
  never right      letter or count answer: a STaR explanation if one passed (--star-logs; facing questions only since
                   Dec 8, at most STAR_SHARE of the spatial rows), else a bare `Answer: X`
                   (empty reasoning, at most 5% of spatial rows); other answers are dropped
The stored answer is a seeded random pick among the clean correct answers: finished, reasoning present, not looping,
at most 4,096 tokens with the prompt. The question is stored without the sampling instruction (ask_model.py adds it
only at call time). Replay rows (text and image) take their first clean answer.

Mix: fixed row counts per bucket (QUOTAS). Each bucket fills by tier (sometimes > always > STaR), non-two-option rows
first; two-option rows are then trimmed to 40% of the spatial rows (bare, STaR, always-right first), and bare answers
fill what is still short, within the 5% cap. Short buckets stay short and are reported, never refilled from other
buckets. The rows are shuffled with --seed and written to <out>/sft.parquet; <out>/selection.jsonl records why each
row was kept, <out>/report.json the counts.

Usage: python -I build_sft.py --rows pool/sft_pool.parquet candidates/replay_text.parquet pool/replay_image.parquet \
           --call-logs samples/pool/calls.jsonl samples/part_a/calls.jsonl samples/part_b/calls.jsonl [--star-logs samples/star/calls.jsonl] --out-dir sft
"""
import argparse
import collections
import json
import math
import random
import re
import sys
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))   # our own modules; `python -I` leaves the script dir out
from common import row_seed
from schema import FEATURES

# Section 5 SFT mix at 20K rows (21K since Dec 8: facing 2,500, of which 1,500 from SAT). SAT scene counting (976 pool questions) has no row of its own in the mix table; it
# shares SAT's relative-position and depth bucket.
QUOTAS = {
    "joyai/depth": 3000, "joyai/multiview": 3000, "joyai/relations": 2000,
    "sat/perspective": 2000, "sat/motion": 2000, "sat/relative_depth": 1500,   # 3,000 and 2,000 until Dec 8; facing
                                                                              # takes 1,500 of SAT's share (plan: 2-3K)
    "spatial_iq/blocks": 2000, "replay/text": 2000, "replay/image": 1000,
    "facing": 2500,
}
_BUCKETS = {
    ("joyai", "depth"): "joyai/depth", ("joyai", "multiview"): "joyai/multiview",
    ("joyai", "relative_position"): "joyai/relations", ("joyai", "counting"): "joyai/relations",
    ("sat", "perspective"): "sat/perspective", ("sat", "motion"): "sat/motion",
    ("sat", "relative_position"): "sat/relative_depth", ("sat", "depth"): "sat/relative_depth",
    ("sat", "counting"): "sat/relative_depth",
    ("spatial_iq", "block_counting"): "spatial_iq/blocks",
}
ALWAYS_KEEP = 1.0             # share of always-right questions kept (plan 4.6 step 4; 0.10 until Dec 7, 0.30 until Dec 8;
                              # all since Dec 8: the most trustworthy rows, to fill the groups the stricter rules left short)
TWO_OPTION_AGREEMENT = 0.75   # 3 of 4; 6 of 8 (expert, Dec 6: same agreement, 14% guess odds)
MULTI_OPTION_AGREEMENT = 0.5  # 3+ options: 2 of 4, 4 of 8 (Dec 8: one match in 4 is 68% likely by guessing on 4
                              # options, 2 of 4 is 26%)
TWO_OPTION_CAP = 0.40         # of spatial rows
# STaR only where the answers are computed by our own code and fully checked (Dec 8): the SAT checks found bad labels
# concentrated in never-solved questions, which is all STaR sees. At most STAR_SHARE of the spatial rows.
STAR_SOURCES = {"facing"}
STAR_SHARE = 0.10             # since Dec 8 shared by STaR and teacher rows (OFF_POLICY_TIERS)
# Teacher answers (Nemotron 3.5 Super VL, Dec 8) for questions Mini never solved. Mini's 0 right is itself a sign of a
# bad label, so outside the facing questions (labels computed by our code) the teacher must agree more often than Mini
# had to: 2 of 4 for counts, 4 of 4 for two-option questions (guessing: 6%), 3 of 4 for 3+ options (guessing: 5%).
# Teacher rows rank after Mini's own rows, so they only fill short buckets, and their reasoning must be at least as long
# as the shortest quarter of Mini's correct reasoning in the same bucket (the STaR guard, TILDA).
TRUSTED_LABEL_SOURCES = {"facing"}
TEACHER_STRICT = {"integer": 0.5, "two_option": 1.0, "multi_option": 0.75}
OFF_POLICY_TIERS = {"star", "teacher"}
# Teacher reasoning that reaches the answer by guessing (from the dataset's habits, eliminating options, or "I'll
# estimate"), not from the image: 31% of Nemotron's rows against 4% of Mini's in the Dec 8 hand check; dropped.
GUESSING = re.compile(r"in these (?:kinds?|types?) of questions|typical(?:ly)? in these|from a spatial reasoning dataset|"
                      r"intended answer|i'?m not (?:fully |entirely |completely )?(?:sure|certain)|best (?:guess|estimate)|"
                      r"i'?ll (?:estimate|guess)|given (?:the )?uncertainty|i'?ll (?:just )?go with|let me be decisive|"
                      r"hard to (?:tell|determine)|can'?t (?:clearly )?(?:see|tell)", re.I)
# Teacher reasoning that writes point coordinates as JSON ({"point": [x, y]}): a DeepSeek habit Mini never shows (Dec 8).
# Mentions of the answer format ("final line") are kept: Mini's own rows have them too, and they are a small part of
# each answer.
TEACHER_STYLE = re.compile(r"\{\s*\"point\"", re.I)
# SAT height questions ("above or below", "at a higher height"), both wordings: image height and 3D height get mixed
# up, the centre-point rule is hard to apply, and many pairs are nearly level (two hand checks and the team's blind
# review, Dec 7-8). Left/right and front/behind questions are kept.
SAT_HEIGHT = re.compile(r"\b(?:above|below|higher|lower)\b", re.I)
BARE_SHARE = 0.0              # was 0.05 (plan 4.6 step 5); 0 since Dec 7: Halo trains only the thinking-message
                              # onward, so an answer with empty reasoning trains nothing (smoke test)
MAX_TOKENS = 6144             # prompt + answer tokens; longer rows are dropped (plan 4.7; 4,096 until Dec 7, Halo SFT
                              # ran at max_length 6,144 in the smoke test)
EFFORT_LEVEL = {"medium": "medium", "high": "high"}   # level names: Halo's template rejects "0.7" (smoke test, Dec 7); "medium" renders as 0.7
TIER_ORDER = ["replay", "sometimes", "always", "teacher", "star"]   # fill order; "bare" only fills what is still short
# Looping (expert, Dec 6; calibrate on the first real answers): a line of 20+ characters repeated 3+ times, or a
# long text that compresses to under 20% of its size.
LOOP_LINE_CHARS, LOOP_LINE_REPEATS, LOOP_MIN_CHARS, LOOP_ZLIB_RATIO = 20, 3, 1000, 0.2


def bucket_of(source, task_type):
    family = source.split("/")[0]
    return source if family in ("replay", "facing") else _BUCKETS.get((family, task_type))


def star_allowed(source):
    return source.split("/")[0] in STAR_SOURCES


def excluded(meta):
    """A reason to leave the question out whatever its answers, or None."""
    if meta["source"].startswith("sat/") and meta["task_type"] == "relative_position":
        if SAT_HEIGHT.search(_question(meta)):
            return "drop:sat_height"
    return None


def is_two_option(meta):
    """Two options shown, Yes/No, or a short-text answer that pick_pool.py opened from a two-option question."""
    return len(meta["options"]) == 2 or meta["answer_type"] == "bool" or \
        (meta["answer_type"] == "word" and not meta["options"])


def is_looping(text):
    lines = collections.Counter(l.strip() for l in text.splitlines() if len(l.strip()) >= LOOP_LINE_CHARS)
    if lines and max(lines.values()) >= LOOP_LINE_REPEATS:
        return True
    raw = text.encode()
    return len(raw) >= LOOP_MIN_CHARS and len(zlib.compress(raw)) / len(raw) < LOOP_ZLIB_RATIO


def is_clean(call, scored=True):
    """A usable answer: finished, correct (if scored), with reasoning and content, not looping, within the length."""
    content, reasoning = (call.get("content") or "").strip(), (call.get("reasoning") or "").strip()
    tokens = (call.get("prompt_tokens") or 0) + (call.get("completion_tokens") or 0)
    return (call.get("finish_reason") == "stop" and (not scored or call.get("score") == 1.0) and bool(content)
            and bool(reasoning) and not is_looping(reasoning + "\n" + content) and tokens <= MAX_TOKENS)


# STaR answers are generated with the correct answer given as a hint; one that refers to the hint would teach the model
# to cite help it never gets, so it is not used. ("the correct answer is C" on its own is a normal conclusion.)
HINT_LEAK = re.compile(r"\bhint\b|\b(?:i was|i am|i'm|we were|we are|we're) (?:told|given)\b|\b(?:given|provided) answer\b", re.I)


def mentions_hint(call):
    return bool(HINT_LEAK.search((call.get("reasoning") or "") + "\n" + (call.get("content") or "")))


def _pick(qid, calls, tag):
    clean = sorted(calls, key=lambda c: (c["effort"], c["sample"]))
    return random.Random(row_seed(f"{qid}:{tag}")).choice(clean) if clean else None


def classify(meta, calls):
    """Returns (tier, chosen call). Tiers: sometimes, always, never; or "drop:<reason>"."""
    n, k = len(calls), sum(c.get("score") == 1.0 for c in calls)
    if k == 0:
        return ("never" if meta["answer_type"] in ("letter", "integer") else "drop:never_other"), None
    if k == n:
        if random.Random(row_seed(f"{meta['id']}:always")).random() >= ALWAYS_KEEP:
            return "drop:always_not_sampled", None
        tier = "always"
    elif is_two_option(meta) and k / n < TWO_OPTION_AGREEMENT:
        return "drop:two_option_low_agreement", None
    elif len(meta["options"]) >= 3 and k / n < MULTI_OPTION_AGREEMENT:
        return "drop:multi_option_low_agreement", None
    else:
        tier = "sometimes"
    chosen = _pick(meta["id"], [c for c in calls if is_clean(c)], "pick")
    return (tier, chosen) if chosen else ("drop:no_clean_answer", None)


def teacher_passes(meta, calls):
    """Agreement rule for a teacher's answers to a question Mini never solved (see TEACHER_STRICT)."""
    n, k = len(calls), sum(c.get("score") == 1.0 for c in calls)
    if n == 0 or k == 0:
        return False
    if meta["source"].split("/")[0] in TRUSTED_LABEL_SOURCES:      # Mini's own rules
        if is_two_option(meta):
            return k / n >= TWO_OPTION_AGREEMENT
        return meta["answer_type"] == "integer" or len(meta["options"] or []) < 3 or k / n >= MULTI_OPTION_AGREEMENT
    if meta["answer_type"] == "integer":
        return k / n >= TEACHER_STRICT["integer"]
    return k / n >= TEACHER_STRICT["two_option" if is_two_option(meta) else "multi_option"]


def passing_teacher_calls(meta, calls):
    """The answers of each teacher model that passes teacher_passes on its own answers (Dec 8, second teacher). Pooling
    the models would let one model's wrong answers sink another's agreement, or mix two models into one pass."""
    by_model = collections.defaultdict(list)
    for c in calls:
        by_model[c.get("provider")].append(c)
    return [c for group in by_model.values() if teacher_passes(meta, group) for c in group]


def reasoning_words(call):
    return len((call.get("reasoning") or "").split())


def select(cands, quotas, two_option_cap=TWO_OPTION_CAP, bare_share=BARE_SHARE, star_share=STAR_SHARE, seed=0):
    """cands: dicts with id, bucket, tier, two_option. Returns (chosen candidates, report). Seeded."""
    def shuffled(items, tag):
        items = sorted(items, key=lambda c: c["id"])
        random.Random(f"{seed}:{tag}").shuffle(items)
        return items

    by_bucket = collections.defaultdict(list)
    for c in cands:
        by_bucket[c["bucket"]].append(c)
    chosen = {}
    for bucket, quota in quotas.items():
        ordered = []
        for tier in TIER_ORDER:
            in_tier = [c for c in by_bucket[bucket] if c["tier"] == tier]
            ordered += shuffled([c for c in in_tier if not c["two_option"]], f"{bucket}:{tier}:multi")
            ordered += shuffled([c for c in in_tier if c["two_option"]], f"{bucket}:{tier}:two")
        chosen[bucket] = ordered[:quota]

    def spatial():
        return [c for b, cs in chosen.items() if not b.startswith("replay/") for c in cs]

    # Trim STaR and teacher rows to their share: removing d of them needs s - d <= share * (S - d).
    rows = spatial()
    stars = sorted([c for c in rows if c["tier"] in OFF_POLICY_TIERS], key=lambda c: c["id"])
    star_trim = max(0, math.ceil((len(stars) - star_share * len(rows)) / (1 - star_share) - 1e-9))
    random.Random(f"{seed}:star_trim").shuffle(stars)
    drop_star = {c["id"] for c in stars[:star_trim]}
    for b in chosen:
        chosen[b] = [c for c in chosen[b] if c["id"] not in drop_star]

    # Trim two-option rows to the cap: removing d of them needs T - d <= cap * (S - d).
    rows = spatial()
    n_two = sum(c["two_option"] for c in rows)
    trim = 0 if two_option_cap >= 1 else \
        max(0, math.ceil((n_two - two_option_cap * len(rows)) / (1 - two_option_cap) - 1e-9))
    rank = {t: i for i, t in enumerate(TIER_ORDER)}
    two = sorted([c for c in rows if c["two_option"]], key=lambda c: c["id"])
    random.Random(f"{seed}:trim").shuffle(two)
    drop = {c["id"] for c in sorted(two, key=lambda c: -rank[c["tier"]])[:trim]}   # stable: tier, then shuffle
    for b in chosen:
        chosen[b] = [c for c in chosen[b] if c["id"] not in drop]

    # Bare answers fill short buckets: b <= share/(1-share) * S keeps them within the share of the final spatial rows.
    rows = spatial()
    n_spatial, n_two = len(rows), sum(c["two_option"] for c in rows)
    allowed = math.floor(bare_share / (1 - bare_share) * n_spatial + 1e-9)
    added = 0
    for c in shuffled([c for c in cands if c["tier"] == "bare"], "bare"):
        if added >= allowed:
            break
        if c["bucket"] not in quotas or len(chosen[c["bucket"]]) >= quotas[c["bucket"]]:
            continue
        if c["two_option"] and n_two + 1 > two_option_cap * (n_spatial + added + 1):
            continue
        chosen[c["bucket"]].append(c)
        added += 1
        n_two += c["two_option"]
    out = [c for b in quotas for c in chosen[b]]
    return out, {"star_trimmed": star_trim, "two_option_trimmed": len(drop), "bare_added": added,
                 "bare_allowed": allowed}


def _question(r):
    return r["messages"][0]["content"][-1]["text"]


def template_key(question):
    """Rough question template: the first 5 words, lower-cased, digits removed."""
    return " ".join(re.sub(r"\d+", "#", question.lower()).split()[:5])


def read_logs(paths):
    per_id = collections.defaultdict(list)
    for p in paths:
        for line in open(p):
            rec = json.loads(line)
            if "error" not in rec:
                per_id[rec["id"]].append(rec)
    return per_id


def to_sft_row(r, cand):
    out = dict(r, split="train")
    call = cand.get("call")
    if call is None:                           # bare answer: the converted `Answer: X`, empty reasoning
        effort = EFFORT_LEVEL["medium"]
        content, reasoning = f"Answer: {r['answer']}", None
    else:
        effort = EFFORT_LEVEL[call["effort"]]
        content, reasoning = call["content"].strip(), call["reasoning"].strip()
    out["messages"] = [r["messages"][0], {"role": "assistant", "content": [{"type": "text", "text": content}],
                                         "reasoning_content": reasoning}]
    out["reasoning_effort"] = effort
    return out


def run(rows, call_logs, star_logs, out_dir, quotas=QUOTAS, seed=0, teacher_logs=()):
    calls, star, teacher = read_logs(call_logs), read_logs(star_logs), read_logs(teacher_logs)
    mini_words = collections.defaultdict(list)     # bucket -> reasoning words of Mini's clean correct answers
    teacher_cands = []
    report = {"classified": collections.defaultdict(collections.Counter), "unanswered": collections.Counter()}
    cands, metas = [], {}
    cols = ["id", "source", "task_type", "options", "answer", "answer_type", "reward_fn", "messages"]
    for path in rows:
        for b in pq.ParquetFile(path, pre_buffer=False).iter_batches(batch_size=4096, columns=cols):
            for meta in b.to_pylist():
                bucket = bucket_of(meta["source"], meta["task_type"])
                if bucket not in quotas:
                    continue
                qcalls = calls.get(meta["id"], [])
                if not qcalls:
                    report["unanswered"][bucket] += 1
                    continue
                metas[meta["id"]] = meta
                if meta["reward_fn"] == "none":
                    tier, chosen = "replay", next((c for c in sorted(qcalls, key=lambda c: c["sample"])
                                                    if is_clean(c, scored=False)), None)
                    tier = tier if chosen else "drop:no_clean_answer"
                else:
                    reason = excluded(meta)
                    tier, chosen = (reason, None) if reason else classify(meta, qcalls)
                    mini_words[bucket] += [reasoning_words(c) for c in qcalls if is_clean(c)]
                    passing = passing_teacher_calls(meta, teacher.get(meta["id"], [])) if tier == "never" else []
                    if passing:
                        teacher_cands.append((meta, bucket, passing))
                        continue                   # decided after the loop, once Mini's lengths are known
                    if tier == "never":
                        star_calls = star.get(meta["id"], []) if star_allowed(meta["source"]) else []
                        chosen = _pick(meta["id"], [c for c in star_calls if is_clean(c) and not mentions_hint(c)], "star")
                        tier = "star" if chosen else "bare"
                report["classified"][bucket][tier] += 1
                if not tier.startswith("drop:"):
                    cands.append({"id": meta["id"], "bucket": bucket, "tier": tier, "call": chosen,
                                  "two_option": meta["reward_fn"] != "none" and is_two_option(meta),
                                  "k": sum(c.get("score") == 1.0 for c in qcalls), "n": len(qcalls)})

    # Teacher rows: a clean correct answer at least as long as the bucket's shortest quarter of Mini's correct reasoning.
    floor = {b: sorted(w)[len(w) // 4] for b, w in mini_words.items() if w}
    for meta, bucket, passing in teacher_cands:
        clean = [c for c in passing if is_clean(c)]
        long_enough = [c for c in clean if reasoning_words(c) >= floor.get(bucket, 0)]
        ok = [c for c in long_enough if not GUESSING.search((c.get("reasoning") or "") + "\n" + (c.get("content") or ""))
              and not TEACHER_STYLE.search(c.get("reasoning") or "")]
        chosen = _pick(meta["id"], ok, "teacher")
        tier = "teacher" if chosen else ("drop:teacher_guessing" if long_enough else
                                         "drop:teacher_short" if clean else "drop:teacher_no_clean_answer")
        report["classified"][bucket][tier] += 1
        if chosen:
            cands.append({"id": meta["id"], "bucket": bucket, "tier": tier, "call": chosen,
                          "two_option": is_two_option(meta), "k": sum(c.get("score") == 1.0 for c in passing),
                          "n": len(passing)})
    report["teacher_reasoning_floor_words"] = floor

    chosen, sel_report = select(cands, quotas, seed=seed)
    by_id = {c["id"]: c for c in chosen}
    out_rows = []
    for path in rows:
        for b in pq.ParquetFile(path, pre_buffer=False).iter_batches(batch_size=64):
            out_rows += [to_sft_row(r, by_id[r["id"]]) for r in b.to_pylist() if r["id"] in by_id]
    out_rows.sort(key=lambda r: r["id"])
    random.Random(f"{seed}:shuffle").shuffle(out_rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(str(out_dir / "sft.parquet"), FEATURES.arrow_schema) as w:
        for i in range(0, len(out_rows), 100):
            w.write_table(pa.Table.from_pylist(out_rows[i:i + 100], schema=FEATURES.arrow_schema))
    with open(out_dir / "selection.jsonl", "w") as f:
        for r in out_rows:
            c = by_id[r["id"]]
            f.write(json.dumps({"id": r["id"], "bucket": c["bucket"], "tier": c["tier"], "two_option": c["two_option"],
                                "correct": c["k"], "answers": c["n"],
                                "sample": c["call"]["sample"] if c["call"] else None,
                                "model": (c["call"].get("provider") or "") if c["tier"] == "teacher" else None}) + "\n")

    buckets = {}
    for bucket, quota in quotas.items():
        sel = [c for c in chosen if c["bucket"] == bucket]
        buckets[bucket] = {"quota": quota, "selected": len(sel), "short": quota - len(sel),
                           "by_tier": dict(collections.Counter(c["tier"] for c in sel)),
                           "two_option": sum(c["two_option"] for c in sel),
                           "answers": dict(collections.Counter(metas[c["id"]]["answer"] for c in sel
                                                               if metas[c["id"]]["answer_type"] == "letter"))}
    spatial = [c for c in chosen if not c["bucket"].startswith("replay/")]
    templates = collections.Counter(template_key(_question(metas[c["id"]])) for c in spatial)
    report.update({
        "rows": len(out_rows), "spatial_rows": len(spatial), "seed": seed,
        "two_option_share": round(sum(c["two_option"] for c in spatial) / max(1, len(spatial)), 4),
        "bare_share": round(sum(c["tier"] == "bare" for c in spatial) / max(1, len(spatial)), 4),
        **sel_report, "buckets": buckets,
        "top_templates": [(t, n, round(n / max(1, len(spatial)), 4)) for t, n in templates.most_common(15)],
    })
    report["classified"] = {k: dict(v) for k, v in report["classified"].items()}
    report["unanswered"] = dict(report["unanswered"])
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", nargs="+", required=True, help="pool and replay Parquet files that were sampled")
    ap.add_argument("--call-logs", nargs="+", required=True, help="calls.jsonl files written by ask_model.py")
    ap.add_argument("--star-logs", nargs="*", default=[], help="STaR explanations, same log format")
    ap.add_argument("--teacher-logs", nargs="*", default=[], help="a teacher model's answers to never-solved questions")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    report = run(args.rows, args.call_logs, args.star_logs, args.out_dir, QUOTAS, args.seed, args.teacher_logs)
    print(json.dumps({k: v for k, v in report.items() if k != "top_templates"}, indent=1))


if __name__ == "__main__":
    main()

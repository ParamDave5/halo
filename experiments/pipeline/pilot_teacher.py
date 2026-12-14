"""Postmortem pilot reasoning: DeepSeek writes all reasoning; OpenAI (Luna) only checks it (decided Dec 10).

  teach    per candidate: 2 DeepSeek tries; if not both match the key, one call explaining the dataset's answer
           (try 9). Calls go to <out>/teacher.jsonl; resumable; $ guard.
  pick     one reasoning per row -> <out>/reasoning.jsonl {row, reasoning, source: own|explained}
  parquet  <out>/review_in.parquet: candidate rows with that reasoning, for review_openai.py
  rewrite  rows Luna rejected: DeepSeek rewrites its reasoning once from Luna's list of wrong claims (try 20)
           -> <out>/rewrite.jsonl, then pick --rewritten builds the recheck parquet

  python -I pipeline/pilot_teacher.py teach --max-usd 25
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ask_model import NEBIUS_MODELS, NEBIUS_URL, read_env      # noqa: E402
from build_pilot import OUT                                       # noqa: E402
from probe_vifailback import post                                 # noqa: E402
from smoke_postmortem_data import EXPLAIN, TEACHER                 # noqa: E402
import guardian                                                   # noqa: E402
import sft_schema as schema                                       # noqa: E402
from vifailback import RAW, check_row as vif_check, to_row as vif_row  # noqa: E402


def to_row(c, reasoning):
    """Halo SFT-VLM row for any candidate; episode-style rows (episode_rows.py) carry a text answer."""
    if "outcome" not in c:
        return guardian.to_row(c, reasoning) if c.get("source") == "guardian" else vif_row(c, reasoning)
    parts = [{"type": "image", "text": None} if piece == "<image>" else {"type": "text", "text": piece}
             for piece in re.split(r"(<image>)", c["prompt"]) if piece == "<image>" or piece.strip()]
    if c.get("source") == "guardian":
        repo, rev = guardian.SETS[c["set"]]
        lic = guardian.LICENSE
    else:
        repo, rev, lic = "sii-rhos-ai/ViFailback-Dataset", "21df46c2585c52e5a62df5f4b946bae6cbc6fed7", "MIT"
    return {
        "id": c["row"],
        "messages": [{"role": "user", "content": parts, "reasoning_content": None},
                     {"role": "assistant", "content": [{"type": "text", "text": c["answer"]}], "reasoning_content": reasoning}],
        "images": [{"bytes": (RAW / p).read_bytes(), "path": None} for p in c["images"]],
        "options": [], "answer": c["answer"], "task_type": c["tag"], "source": repo, "source_revision": rev,
        "source_row_id": json.dumps(c.get("source_rows") or c["row"]), "license": lic, "task_family_id": c["family"],
        "task_id": c["task"], "episode_id": c["episode"], "failure_category": c["failure_category"],
        "split": c.get("split", "train"), "reasoning_effort": "medium",
    }


def check_row(row, c):
    if "outcome" not in c:
        return vif_check(row, c)
    problems = []
    n_parts = sum(p["type"] == "image" for p in row["messages"][0]["content"])
    if n_parts != len(row["images"]) or n_parts == 0:
        problems.append(f"{n_parts} image parts for {len(row['images'])} images")
    if not (row["messages"][1]["reasoning_content"] or "").strip():
        problems.append("no reasoning")
    est = len(c["images"]) * 196 + (len(c["prompt"]) + len(c["answer"]) + len(row["messages"][1]["reasoning_content"] or "")) / 3.5
    if est > 6144:
        problems.append(f"about {int(est)} tokens")
    return problems


def load_cands():
    """ViFailback candidates (build_pilot.py build) plus Guardian ones (build_pilot.py guardian)."""
    return json.loads((OUT / "candidates_v2.json").read_text())     # episode_rows.py (redesign, Dec 10 ~20:30)

REWRITE = 20
EPISODE = 30          # try number of the redesign's explain call; earlier tests (try 0/1/9) used other formats
ENV = Path(".env")


def matches(c, text):
    return schema.matches(c, text)


def reasoning_of(c, text):
    return schema.render(c, text)


def teacher_messages(c, explain=False):
    return schema.messages(c, explain, draft=c.get("trace") or None)


def rewrite_messages(c, reasoning, claims):
    msgs = teacher_messages(c, explain=True)
    fix = "\n".join(f"- \"{w.get('quote', '')}\" (images {w.get('images', '')}): actually {w.get('actual', '')}"
                    for w in claims)
    msgs[0]["content"].append({"type": "text", "text": (
        "\n\nA previous analysis of this question was:\n\"\"\"" + reasoning + "\"\"\"\nA checker found these claims "
        "wrong:\n" + fix + "\nLook at the images again and write a corrected analysis as the JSON object defined above: "
        "fix those claims and keep everything else that is right.")})
    return msgs


class Caller:
    def __init__(self, max_usd):
        self.key = read_env(ENV)["NEBIUS_API_KEY_2"]               # the team's Nebius key (ledger)
        self.price = NEBIUS_MODELS[TEACHER]["price"]
        self.log = OUT / "teacher_schema.jsonl"                    # schema prompts (sft_schema.py); teacher.jsonl = old free-text tests
        self.lock, self.max_usd = threading.Lock(), max_usd
        self.calls, self.spent = {}, 0.0
        if self.log.exists():
            for c in map(json.loads, self.log.open()):
                self.spent += c.get("cost", 0)
                if "error" not in c and c.get("finish") != "length":
                    self.calls.setdefault(c["row"], {})[c["try"]] = c["content"]

    def __call__(self, c, t, messages):
        if t in self.calls.get(c["row"], {}):
            return self.calls[c["row"]][t]
        with self.lock:
            if self.spent >= self.max_usd:
                return None
        r = post(NEBIUS_URL + "/chat/completions", self.key, {"model": TEACHER, "messages": messages,
                 "temperature": 0.6, "max_tokens": 8192, "seed": t}, timeout=600)
        rec = {"row": c["row"], "try": t, "tag": c["tag"]}
        if "error" in r:
            rec["error"] = r["error"]
        else:
            u, msg = r.get("usage") or {}, r["choices"][0]["message"]
            rec.update(content=msg.get("content") or "", finish=r["choices"][0].get("finish_reason"),
                       prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                       cost=((u.get("prompt_tokens") or 0) * self.price[0] + (u.get("completion_tokens") or 0) * self.price[1]) / 1e6)
        with self.lock:
            self.spent += rec.get("cost", 0)
            with self.log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if "content" in rec and rec["finish"] != "length":
                self.calls.setdefault(c["row"], {})[t] = rec["content"]
        return self.calls.get(c["row"], {}).get(t)


def teach(max_usd, workers):
    cands = load_cands()
    call = Caller(max_usd)

    def one(c):
        if not all((RAW / p).exists() for p in c["images"]):      # frames still downloading: next resume run
            return
        call(c, EPISODE, teacher_messages(c, explain=True))       # labels given; DeepSeek only explains (redesign)

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, cands), 1):
            if i % 100 == 0:
                print(f"{i}/{len(cands)} rows, ${call.spent:.2f}", flush=True)
    print(f"done, total about ${call.spent:.2f}")


def pick(rewritten=False):
    cands = {c["row"]: c for c in load_cands()}
    calls = Caller(0).calls
    out, stats = [], {"own": 0, "explained": 0, "no_usable": 0}
    for row, c in cands.items():
        got = calls.get(row, {})
        text, source = None, None
        if rewritten:
            if got.get(REWRITE) and matches(c, got[REWRITE]):
                text, source = got[REWRITE], "rewritten"
        elif got.get(EPISODE) and matches(c, got[EPISODE]):
            text, source = got[EPISODE], "explained"
        reasoning = reasoning_of(c, text) if text else None
        if reasoning is None:
            stats["no_usable"] += 0 if rewritten and REWRITE not in got else 1
            continue
        stats[source] = stats.get(source, 0) + 1
        out.append({"row": row, "reasoning": reasoning, "source": source})
    name = "reasoning_rewritten.jsonl" if rewritten else "reasoning.jsonl"
    (OUT / name).write_text("".join(json.dumps(o) + "\n" for o in out))
    print(name, stats)


def parquet(name="reasoning.jsonl", dest="review_in.parquet"):
    import datasets
    cands = {c["row"]: c for c in load_cands()}
    rows, bad = [], []
    for o in map(json.loads, (OUT / name).open()):
        c = cands[o["row"]]
        r = to_row(c, o["reasoning"])
        problems = check_row(r, c)
        if problems:
            bad.append((o["row"], problems))
            continue
        r["reasoning_source"] = o["source"]
        rows.append(r)
    ds = datasets.Dataset.from_list(rows).cast_column("images", datasets.Sequence(datasets.Image()))
    ds.to_parquet(str(OUT / dest))
    print(f"{dest}: {len(rows)} rows, {len(bad)} failed checks", bad[:3])


def accepted(verdict):
    """Luna's verdict passes: labels not contradicted, every checked claim true, reasoning explains the answer."""
    v = verdict or {}
    return (str(v.get("label_supported", "")).lower() in ("yes", "unsure")
            and str(v.get("grounding", "")).lower() in ("pass", "unknown")
            and str(v.get("explanation", "")).lower() == "pass" and not v.get("wrong_claims"))


def rewrite(review_json, max_usd, workers):
    cands = {c["row"]: c for c in load_cands()}
    reasoning = {o["row"]: o["reasoning"] for o in map(json.loads, (OUT / "reasoning.jsonl").open())}
    jobs = []
    for v in json.load(open(review_json)):
        verdict = v.get("verdict") or {}
        row = v["id"]                     # candidate ids are strings ("vifep:...", "guardian:..."), as in the parquet
        if verdict and not accepted(verdict):
            jobs.append((cands[row], reasoning[row], verdict.get("wrong_claims") or
                         [{"quote": "", "images": "", "actual": verdict.get("note", "")}]))
    call = Caller(max_usd)
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: call(j[0], REWRITE, rewrite_messages(*j)), jobs))
    print(f"{len(jobs)} rewrites, total about ${call.spent:.2f}")


def final(review_json, recheck_json):
    """train.parquet: rows Luna accepted first time, plus rewritten rows it accepted on the recheck; the rest dropped."""
    import datasets
    ok1 = {v["id"] for v in json.load(open(review_json)) if accepted(v.get("verdict"))}
    ok2 = {v["id"] for v in json.load(open(recheck_json)) if accepted(v.get("verdict"))} if recheck_json else set()
    keep = []
    for name, ids in (("review_in.parquet", ok1), ("recheck_in.parquet", ok2 - ok1)):
        if ids and (OUT / name).exists():
            ds = datasets.Dataset.from_parquet(str(OUT / name))
            keep.append(ds.filter(lambda r: r["id"] in ids))
    train = datasets.concatenate_datasets(keep).shuffle(seed=20261210)
    train.to_parquet(str(OUT / "train.parquet"))
    print(f"train.parquet: {len(train)} rows ({len(ok1)} accepted first time, {len(ok2 - ok1)} after rewrite)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["teach", "pick", "parquet", "rewrite", "final"])
    ap.add_argument("--recheck")
    ap.add_argument("--max-usd", type=float, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--rewritten", action="store_true")
    ap.add_argument("--review")
    a = ap.parse_args()
    if a.step == "teach":
        teach(a.max_usd, a.workers)
    elif a.step == "pick":
        pick(a.rewritten)
    elif a.step == "parquet":
        parquet(*(("reasoning_rewritten.jsonl", "recheck_in.parquet") if a.rewritten else ()))
    elif a.step == "final":
        final(a.review, a.recheck)
    else:
        rewrite(a.review, a.max_usd, a.workers)

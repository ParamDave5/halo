"""Ask base Inkling 2 Mini questions through OpenRouter and score the answers: E0 baseline and RS-SFT sampling.

Spends OpenRouter credit: run only with permission for that step (plan, Section 6). --dry-run counts calls and
estimates cost without calling anything.

Inputs (any mix): our Parquet rows (--rows: splits/, pool/), PerceptionBench-style JSONL (--pb-jsonl) and
VLMEvalKit TSV (--tsv, 3DSRBench). Scored questions get a temporary instruction to end with an `Answer:` line
(plan 4.6 step 2); replay prompts (reward_fn "none") are sent as they are, once.
Every call is appended to <out>/calls.jsonl as it finishes, so a stopped run resumes where it stopped (calls that
returned an error are retried). <out>/summary.json holds accuracy, pass rates, truncation and cost per source,
category and reasoning effort.

E0:       python -I ask_model.py --rows splits/dev.parquet --n 1 --efforts medium --out samples/e0_dev --max-calls 2100
Sampling: python -I ask_model.py --rows pool/sft_pool.parquet --n 4 --task-n perspective=8 block_counting=8 \
              --efforts medium --out samples/pool --max-calls 200000
"""
import argparse
import base64
import collections
import concurrent.futures as cf
import csv
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))   # our own modules; `python -I` leaves the script dir out
from common import row_seed
from scoring import score, split_inkling_output

MODEL = "thinkingmachines/inkling-2-mini"
PROVIDER = "darkbloom/nvfp4"       # pinned so every answer comes from one deployment (plan 4.6 step 2)
RETRIES = 6                        # upstream rate limits (429) were common in the Dec 5 check
ANSWER_INSTRUCTION = "\n\nEnd your response with a final line of the form `Answer: <your answer>`."
COST_PER_CALL = {"medium": 0.00012, "high": 0.0003}   # measured in the Dec 5 check (plan 4.6 step 1)
_IMAGE_TAG = re.compile(r"<\|?image_?\d*\|?>")
# Teacher models on Nebius Token Factory (Dec 8): $ per million tokens (input, output) from Nebius's model list, and the
# chat-template switches that turn on full reasoning. Nemotron has a medium level; Qwen 3.8 has only on/off.
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1"
NEBIUS_MODELS = {
    "nvidia/Nemotron-3.5-Super-VL": {"price": (0.30, 0.90),
                                     "thinking": {"medium": {"enable_thinking": True, "medium_effort": True},
                                                  "high": {"enable_thinking": True}}},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"price": (0.30, 1.20),      # reasons by default (probe, Dec 8)
                                             "thinking": {"medium": {}, "high": {}}},
    "moonshotai/Kimi-K3.1-Pro": {"price": (2.00, 10.00),                 # reasoning switch checked by probe, Dec 8
                                 "thinking": {"medium": {}, "high": {}}},
    "Qwen/Qwen3.8-27B": {"price": (0.45, 3.00),
                         "thinking": {"medium": {"enable_thinking": True}, "high": {"enable_thinking": True}}},
}


# ---------- loaders: each yields {id, source, category, images, question, answer, reward_fn} ----------

def load_rows(path):
    # pre_buffer=False keeps memory to one batch (see clean_split.py).
    for batch in pq.ParquetFile(path, pre_buffer=False).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            yield {"id": r["id"], "source": r["source"], "category": r["task_type"],
                   "images": [i["bytes"] for i in r["images"]], "question": r["messages"][0]["content"][-1]["text"],
                   "answer": r["answer"], "reward_fn": r["reward_fn"]}


def load_pb_jsonl(path, source="perceptionbench"):
    """PerceptionBench: letter answers score by exact match, numbers by count, anything else by normalized exact
    match (category "text"; the official run uses a judge model for these, so they are reported separately)."""
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            answer = str(r["answer"]).strip()
            if re.fullmatch(r"[A-Z]", answer):
                category, reward_fn = "letter", "exact_match"
            elif re.fullmatch(r"-?\d+(\.\d+)?", answer):
                category, reward_fn = "number", "count"
            else:
                category, reward_fn = "text", "exact_match"
            yield {"id": f"{source}:{r['index']}", "source": source, "category": category,
                   "images": [base64.b64decode(u.split(",", 1)[1]) for u in r.get("image") or []],
                   "question": _IMAGE_TAG.sub("", r["problem"]).strip(), "answer": answer, "reward_fn": reward_fn}


def load_tsv(path, source="3dsrbench"):
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            options = [(k, r[k]) for k in "ABCD" if (r.get(k) or "").strip()]
            question = r["question"].strip() + "\nOptions:\n" + "\n".join(f"{k}. {v.strip()}" for k, v in options)
            yield {"id": f"{source}:{r['index']}", "source": source, "category": r["category"],
                   "images": [base64.b64decode(r["image"])], "question": question,
                   "answer": r["answer"].strip(), "reward_fn": "exact_match"}


# ---------- calls ----------

def _mime(b):
    return "image/png" if b[:4] == b"\x89PNG" else "image/webp" if b[:4] == b"RIFF" else "image/jpeg"


def to_messages(item):
    parts = [{"type": "image_url", "image_url": {"url": f"data:{_mime(b)};base64,{base64.b64encode(b).decode()}"}}
             for b in item["images"]]
    text = item["question"] + ("" if item["reward_fn"] == "none" else ANSWER_INSTRUCTION)
    return [{"role": "user", "content": parts + [{"type": "text", "text": text}]}]


def openrouter_caller(api_key, base_url, provider=PROVIDER):
    def call(item, effort, temperature, max_tokens, seed):
        body = {"model": MODEL, "messages": to_messages(item), "temperature": temperature, "max_tokens": max_tokens,
                "seed": seed, "reasoning": {"effort": effort}, "usage": {"include": True},
                "provider": {"order": [provider], "allow_fallbacks": False}}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503) and attempt < RETRIES - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"error": {"code": e.code, "message": e.read().decode()[:500]}}
            except Exception as e:   # network errors: retry, then record (the call is retried on the next run)
                if attempt < RETRIES - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"error": {"code": None, "message": repr(e)[:500]}}
    return call


def nebius_body(model, item, effort, temperature, max_tokens, seed):
    return {"model": model, "messages": to_messages(item), "temperature": temperature, "max_tokens": max_tokens,
            "seed": seed, "chat_template_kwargs": NEBIUS_MODELS[model]["thinking"][effort]}


def nebius_caller(api_key, model, base_url=NEBIUS_URL):
    """Same contract as openrouter_caller. Nebius returns no cost, so it is computed from the token counts."""
    price_in, price_out = NEBIUS_MODELS[model]["price"]

    def call(item, effort, temperature, max_tokens, seed):
        body = nebius_body(model, item, effort, temperature, max_tokens, seed)
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    out = json.load(resp)
                usage = out.get("usage") or {}
                usage["cost"] = ((usage.get("prompt_tokens") or 0) * price_in
                                 + (usage.get("completion_tokens") or 0) * price_out) / 1e6
                out["usage"], out["provider"] = usage, f"nebius:{model}"
                return out
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and attempt < RETRIES - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"error": {"code": e.code, "message": e.read().decode()[:500]}}
            except Exception as e:
                if attempt < RETRIES - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"error": {"code": None, "message": repr(e)[:500]}}
    return call


def vllm_body(model, item, effort, temperature, max_tokens, seed):
    """A vLLM server's chat request (Dec 8): the effort goes to Inkling's chat template, and the special tokens stay
    in the text, so reasoning and answer can be told apart (vLLM would otherwise return them run together)."""
    return {"model": model, "messages": to_messages(item), "temperature": temperature, "max_tokens": max_tokens,
            "seed": seed, "chat_template_kwargs": {"reasoning_effort": effort}, "skip_special_tokens": False}


def vllm_split(out):
    """Raw Inkling text in a vLLM response -> reasoning and answer, as OpenRouter returns them."""
    msg = out["choices"][0]["message"]
    msg["reasoning"], msg["content"], _ = split_inkling_output(msg.get("content") or "")
    return out


def vllm_caller(base_url, model):
    """Same contract as openrouter_caller, for a vLLM server (the organisers' eval rerun uses VLLM_SERVER_URL)."""
    def call(item, effort, temperature, max_tokens, seed):
        body = vllm_body(model, item, effort, temperature, max_tokens, seed)
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    out = vllm_split(json.load(resp))
                out["provider"] = f"vllm:{model}"
                return out
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < RETRIES - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"error": {"code": e.code, "message": e.read().decode()[:500]}}
            except Exception as e:
                if attempt < RETRIES - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"error": {"code": None, "message": repr(e)[:500]}}
    return call


def make_jobs(items, n, task_n, efforts):
    """(item, effort, sample index) per call. Replay prompts get one call at the first effort only."""
    jobs = []
    for item in items:
        if item["reward_fn"] == "none":
            jobs.append((item, efforts[0], 0))
            continue
        for effort in efforts:
            jobs += [(item, effort, k) for k in range(task_n.get(item["category"], n))]
    return jobs


def run_jobs(jobs, call, log_path, temperature, max_tokens, workers):
    """Runs the jobs not already answered in log_path, appending one JSON line per call. Returns calls made."""
    log_path = Path(log_path)
    done = set()
    if log_path.exists():
        for line in open(log_path):
            rec = json.loads(line)
            if "error" not in rec:
                done.add((rec["id"], rec["effort"], rec["sample"]))
    todo = [j for j in jobs if (j[0]["id"], j[1], j[2]) not in done]
    lock = threading.Lock()

    def one(job):
        item, effort, k = job
        seed = row_seed(f"{item['id']}:{effort}:{k}") % 2**31
        resp = call(item, effort, temperature, max_tokens, seed)
        rec = {"id": item["id"], "source": item["source"], "category": item["category"], "effort": effort,
               "sample": k, "temperature": temperature, "gold": item["answer"], "reward_fn": item["reward_fn"]}
        if "error" in resp:
            rec["error"] = resp["error"]
        else:
            choice, usage = resp["choices"][0], resp.get("usage") or {}
            truncated = choice.get("finish_reason") == "length"
            rec.update({"provider": resp.get("provider"), "finish_reason": choice.get("finish_reason"),
                        "content": choice["message"].get("content"),
                        # OpenRouter calls it reasoning; Nebius (vLLM-style) reasoning_content
                        "reasoning": choice["message"].get("reasoning") or choice["message"].get("reasoning_content"),
                        "prompt_tokens": usage.get("prompt_tokens"),   # build_sft.py's 4,096-token row limit
                        "completion_tokens": usage.get("completion_tokens"), "cost": usage.get("cost"),
                        "score": score(choice["message"].get("content") or "", item["answer"], item["reward_fn"],
                                       truncated=truncated)})
        with lock, open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    return len(todo)


# ---------- reporting ----------

def summarize(log_path):
    """Per source|category|effort: questions, calls, accuracy (share of answers scoring 1), errors, truncation,
    cost, and how many questions were solved 0..N times (the pass-rate spread rejection sampling needs)."""
    groups = collections.defaultdict(list)
    for line in open(log_path):
        rec = json.loads(line)
        groups[f"{rec['source']}|{rec['category']}|{rec['effort']}"].append(rec)
    out = {}
    for key, recs in sorted(groups.items()):
        ok = [r for r in recs if "error" not in r]
        scored = [r for r in ok if r["score"] is not None]
        per_q = collections.defaultdict(list)
        for r in scored:
            per_q[r["id"]].append(r["score"] == 1.0)
        out[key] = {"questions": len({r["id"] for r in recs}), "calls": len(recs), "errors": len(recs) - len(ok),
                    "accuracy": round(sum(r["score"] == 1.0 for r in scored) / len(scored), 4) if scored else None,
                    "truncated": sum(r.get("finish_reason") == "length" for r in ok),
                    "cost": round(sum(r.get("cost") or 0 for r in ok), 6),
                    "solved_k_times": dict(sorted(collections.Counter(sum(v) for v in per_q.values()).items()))}
    return out


def estimate_cost(calls, effort):
    return round(calls * COST_PER_CALL[effort], 2)


def read_env(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", nargs="*", default=[], help="our Parquet files")
    ap.add_argument("--pb-jsonl", nargs="*", default=[], help="PerceptionBench-style JSONL")
    ap.add_argument("--tsv", nargs="*", default=[], help="VLMEvalKit TSV (3DSRBench)")
    ap.add_argument("--n", type=int, default=1, help="answers per question")
    ap.add_argument("--task-n", nargs="*", default=[], help="per-task overrides, e.g. perspective=8")
    ap.add_argument("--efforts", nargs="+", default=["medium"], choices=sorted(COST_PER_CALL))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, help="only the first N questions (for a pilot)")
    ap.add_argument("--max-calls", type=int, required=True, help="refuse to run if more calls are planned")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--env", default=str(Path(".env")))
    ap.add_argument("--key-var", default="OPENROUTER_API_KEY_2")
    ap.add_argument("--nebius-model", choices=sorted(NEBIUS_MODELS),
                    help="ask this teacher model on Nebius instead of Inkling 2 Mini on OpenRouter (key: NEBIUS_API_KEY_2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="count calls and estimate cost; call nothing")
    args = ap.parse_args()

    task_n = {k: int(v) for k, v in (t.split("=") for t in args.task_n)}

    def chunks():
        """Questions in chunks of 1,000, so the pool's images (2 GB) are never all in memory."""
        sources = [load_rows(p) for p in args.rows] + [load_pb_jsonl(p) for p in args.pb_jsonl] + \
                  [load_tsv(p) for p in args.tsv]
        items = itertools.islice(itertools.chain(*sources), args.limit)
        while chunk := list(itertools.islice(items, 1000)):
            yield chunk

    n_items, by_effort = 0, collections.Counter()
    for chunk in chunks():          # counting pass: reads the files once without calling anything
        n_items += len(chunk)
        by_effort.update(j[1] for j in make_jobs(chunk, args.n, task_n, args.efforts))
    cost = sum(estimate_cost(c, e) for e, c in by_effort.items())
    print(json.dumps({"questions": n_items, "calls": dict(by_effort), "estimated_cost_usd": round(cost, 2)}))
    if args.dry_run:
        return
    if sum(by_effort.values()) > args.max_calls:
        sys.exit(f"{sum(by_effort.values())} calls planned, over --max-calls {args.max_calls}")

    # Locally the key comes from the .env file; on Modal (no such file) from the attached secret's environment.
    env = read_env(args.env) if Path(args.env).exists() else dict(os.environ)
    if args.nebius_model:
        call = nebius_caller(env["NEBIUS_API_KEY_2"], args.nebius_model)
    else:
        call = openrouter_caller(env[args.key_var], env.get(args.key_var.replace("API_KEY", "BASE_URL"))
                                 or "https://openrouter.ai/api/v1")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made = 0
    for i, chunk in enumerate(chunks()):
        if i == 0:   # one probe call first: stop before spending more if the provider rejects the request
            probe = call(chunk[0], args.efforts[0], args.temperature, args.max_tokens, 0)
            if "error" in probe:
                sys.exit(f"probe failed: {probe['error']}")
        made += run_jobs(make_jobs(chunk, args.n, task_n, args.efforts), call, out / "calls.jsonl",
                         args.temperature, args.max_tokens, args.workers)
        print(f"{time.strftime('%H:%M:%S')} {made} calls made", flush=True)
    summary = summarize(out / "calls.jsonl")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"calls_made": made, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()

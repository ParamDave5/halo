"""Rescore matched training answers with Inkling-2-Small. Preserve the original run."""

import hashlib
import http.client
import json
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_frame_ab import ROOT, candidates, d, hf, pq, result_rows, write_json
from rl_v26_optional import MODEL, NEBIUS_URL, payload, valid_scores

OUT = ROOT / "rescore"
HF_URL = "https://router.huggingface.co/v1/chat/completions"
PROVIDERS = ("nebius", "together", "digitalocean", "primeintellect")


def request(body, provider, keys):
    neb = provider == "nebius"
    token = keys["NEBIUS_API_KEY" if neb else "HF_TOKEN"]
    if not neb:
        data = json.loads(body)
        data["model"] = MODEL + ":" + provider
        body = json.dumps(data).encode()
    req = urllib.request.Request(
        NEBIUS_URL if neb else HF_URL,
        data=body,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
    )
    record = {"provider": provider}
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=35 if neb else 60) as response:
            result = json.load(response)
            record["provider"] = (
                response.headers.get("x-inference-provider") or provider
            )
        u = result.get("usage") or {}
        record["input"] = int(u.get("prompt_tokens", 0))
        record["output"] = int(u.get("completion_tokens", 0))
        verdict = json.loads(result["choices"][0]["message"]["content"])
        record["scores"] = valid_scores(verdict)
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        record["error"] = str(getattr(exc, "code", type(exc).__name__))
    record["seconds"] = round(time.monotonic() - start, 2)
    return record


def work26():
    qs = {
        q["id"]: q
        for path in ROOT.glob("inputs/q*.parquet")
        for q in pq.read_table(path).to_pylist()
    }
    chosen = {
        g["id"]
        for g in json.loads((ROOT / "frame/round1/balance.json").read_text())["groups"]
        if g["kind"] == "detail"
    }
    for g in candidates(qs, ROOT / "round1/rollout.json"):
        if g["kind"] != "detail" or g["id"] not in chosen:
            continue
        q = g["question"]
        gold = d.parse(q["answer"], "vif")
        for i, s in enumerate(g["choices"]):
            pred = d.parse(s["output"], "vif")
            if all(pred[k] == gold[k] for k in ("category", "step")):
                yield (g["id"], i, q, s)


def work25(n, keys):
    folder = hf.RUN / f"round{n}"
    groups = json.loads((folder / "balance.json").read_text())["groups"]
    ids = {g["id"] for g in groups if g["kind"] == "detail"}
    path = OUT / f"round{n}_rollout.json"
    if not path.exists():
        a = hf.HfApi(token=keys["HF_TOKEN"])
        hf.retry_read(
            a.download_bucket_files,
            hf.BUCKET,
            [(f"runs/{hf.EXPERIMENT}/round{n}/rollout.json", path)],
            raise_on_missing_files=True,
        )
    qs = {q["id"]: q for q in pq.read_table(ROOT / f"inputs/q{n}.parquet").to_pylist()}
    hf.validate_generation(
        path, qs.values(), 8, json.loads(path.read_text())["adapter"]
    )
    for row in result_rows(path):
        if row["id"] not in ids:
            continue
        q = qs[row["id"]]
        for i, s in enumerate(row["samples"]):
            a = dict(
                s, gold=q["answer"], prompt=row["prompt"], n_frames=len(q["images"])
            )
            if d.correct(a) == "right" and not d.gate(a, require_reasoning=False):
                yield (row["id"], i, q, s)


def run(label, work, keys):
    folder = OUT / label
    folder.mkdir(exist_ok=True, parents=True)
    tasks = list(work)
    if label == "v26" and len(tasks) != 92:
        raise ValueError("Wrong pilot")
    print(label, len(tasks), "eligible", flush=True)

    def one(item):
        qid, i, q, s = item
        body = payload(q, s)
        fields = {"grounding", "consistency", "corrective_action"}
        if d.parse(q["answer"], d.dataset(q["answer"]))["outcome"] == "Successful":
            fields.remove("corrective_action")
            data = json.loads(body)
            data["messages"][0]["content"] += (
                " For a successful recording omit corrective_action and assess the successful end state."
            )
            body = json.dumps(data).encode()
        digest = hashlib.sha256(body).hexdigest()
        path = folder / (digest + ".json")
        rec = (
            json.loads(path.read_text())
            if path.exists()
            else {"scores": {}, "attempts": []}
        )
        for provider in PROVIDERS:
            if fields <= rec["scores"].keys():
                break
            if any(r["provider"] == provider for r in rec["attempts"]):
                continue
            result = request(body, provider, keys)
            rec["attempts"].append(result)
            for k, v in result.get("scores", {}).items():
                if k in fields:
                    rec["scores"].setdefault(k, v)
            write_json(path, rec)
        if label == "v26" and rec["scores"]:
            cache = ROOT / "v26_judge_cache"
            cache.mkdir(exist_ok=True)
            write_json(cache / path.name, rec["scores"])
        return dict(
            id=qid,
            index=i,
            digest=digest,
            complete=fields <= rec["scores"].keys(),
            **rec,
        )

    rows = []
    with ThreadPoolExecutor(6) as pool:
        for row in pool.map(one, tasks):
            rows.append(row)
            if len(rows) == 1 or len(rows) % 10 == 0:
                print(
                    label,
                    len(rows),
                    sum(r["complete"] for r in rows),
                    [(r["provider"], r.get("error", "ok")) for r in row["attempts"]],
                    flush=True,
                )
    stats = Counter()
    for row in rows:
        for r in row["attempts"]:
            p = r["provider"]
            stats[p + "_attempts"] += 1
            stats[p + "_usable"] += int(bool(r.get("scores")))
            stats[p + "_usd"] += (0.30 * r.get("input", 0) + r.get("output", 0)) / 1e6
    summary = {
        "eligible": len(rows),
        "complete": sum(r["complete"] for r in rows),
        "usage": stats,
    }
    write_json(OUT / f"{label}.json", {"summary": summary, "rows": rows})
    print(label, summary, flush=True)
    return summary


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    keys = hf.credentials(hf.ROOT / "param.env")
    for arg in sys.argv[1:]:
        run(arg, work26() if arg == "v26" else work25(int(arg[-1]), keys), keys)

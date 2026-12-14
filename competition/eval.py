"""Robot failure diagnosis eval (converted ViFailback-Bench, 500 episodes) against a vLLM server.

    VLLM_SERVER_URL=http://localhost:8000 python competition/eval.py --seed 0

Start the server with: --max-model-len 20480 --limit-mm-per-prompt '{"image": 40}'
Fully correct = outcome, failure category and, on failed episodes, the failed step all match.
The scorer accepts any layout it can read the fields from, so a model is not penalised for format.
"""
import argparse, base64, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

CATEGORIES = ("none", "task planning", "gripper 6d-pose", "gripper state", "human intervention")


def line(text, key):
    m = re.search(rf"{key}\s*:\s*(.+)", text or "", re.I)
    return m.group(1).strip() if m else None


def outcome_of(text):
    low = re.sub(r"\b(unsuccessful(ly)?|not\s+successful(ly)?)\b", "failed", text.strip().lower())
    hits = [(m.start(), l) for l in ("Successful", "Failed")
            for m in re.finditer(rf"(?<![\w-]){l.lower()}(?![\w-])", low)]
    return max(hits)[1] if hits else None


def fields(text):
    t = text or ""
    cat_text = (line(t, "Failure category") or t).lower()
    hits = [(cat_text.find(c), c) for c in CATEGORIES if c != "none" and c in cat_text]
    cat = min(hits)[1] if hits else ("none" if re.search(r"\bnone\b", cat_text) else None)
    where = line(t, "Where it failed") or t
    step = re.search(r"\bstep\s+(\d+)", where, re.I)
    image = re.search(r"\bimage\s+(\d+)", where, re.I)
    return {"outcome": outcome_of(line(t, "Outcome") or t), "category": cat,
            "step": step and int(step.group(1)), "image": image and int(image.group(1))}


def answer_text(raw):
    """Keep only the answer channel of Inkling 2's output, never the reasoning."""
    raw = raw.split("<|content_model_end_sampling|>")[0]
    if "<|content_text|>" not in raw:
        return ""
    return raw.rsplit("<|content_text|>", 1)[1].split("<|end_message|>")[0].strip()


def score(output, gold_text):
    p, g = fields(output), fields(gold_text)
    failed = g["outcome"] == "Failed"
    right = p["outcome"] == g["outcome"] and p["category"] == g["category"] and (not failed or p["step"] == g["step"])
    out = {"fully_correct": float(right)}
    if failed:
        out["failed_step"] = float(p["step"] == g["step"])
        if g["image"] is not None:
            near = p["image"] is not None and abs(p["image"] - g["image"]) <= 1
            out["frame_within_1"] = float(near)
            out["joint"] = float(right and near)
    else:
        out["success_recall"] = float(p["outcome"] == "Successful")
    return out


def post(url, body=None):
    req = urllib.request.Request(url, data=body and json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                return json.load(r)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="local parquet; default: download the public eval set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_result.json")
    args = ap.parse_args()
    url = os.environ["VLLM_SERVER_URL"].rstrip("/").removesuffix("/v1")
    model = post(f"{url}/v1/models")["data"][0]["id"]
    if not args.data:
        from huggingface_hub import hf_hub_download
        args.data = hf_hub_download("sheriarty/robot-failure-diagnosis-eval", "bench_ep.parquet", repo_type="dataset")
    rows = pq.read_table(args.data).to_pylist()

    def one(row):
        content, images = [], iter(row["images"])
        for part in row["messages"][0]["content"]:
            if part["type"] == "image":
                data = next(images)["bytes"]
                mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
                uri = f"data:{mime};base64," + base64.b64encode(data).decode()
                content.append({"type": "image_url", "image_url": {"url": uri}})
            else:
                content.append({"type": "text", "text": part["text"]})
        reply = post(f"{url}/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.7,
            "seed": args.seed, "max_tokens": 8192, "chat_template_kwargs": {"reasoning_effort": "medium"},
            "skip_special_tokens": False})
        output = answer_text(reply["choices"][0]["message"].get("content") or "")
        return {"id": row["id"], "output": output, **score(output, row["answer"])}

    with ThreadPoolExecutor(24) as pool:
        results = list(pool.map(one, rows))
    keys = ("fully_correct", "failed_step", "frame_within_1", "joint", "success_recall")
    summary = {"model": model, "seed": args.seed, "episodes": len(results)}
    for k in keys:
        values = [r[k] for r in results if k in r]
        if values:
            summary[k] = round(100 * sum(values) / len(values), 2)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "answers": results}, f)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

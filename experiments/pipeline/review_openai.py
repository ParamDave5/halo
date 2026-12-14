"""OpenAI vision checker for Postmortem training rows (Dec 10). Checks only; it never writes training text.

For each row it sends the question's own frames in order (images numbered as the question numbers them), the
question, the target answer and the stored reasoning, and asks for a verdict: label supported, grounding (G),
explanation (X) and each wrong claim quoted with its frame. DeepSeek, not OpenAI, writes any rewrite, so no OpenAI
text enters the dataset (OpenAI terms; competition terms 4.2). Key: Modal secret "openai-secret".

Run:  env -u PYTHONPATH -u VIRTUAL_ENV .venv/bin/modal run review_openai.py --stage models
      env -u PYTHONPATH -u VIRTUAL_ENV .venv/bin/modal run review_openai.py --stage review --model <id> [--effort medium]
"""
import json

import modal

app = modal.App("postmortem-review-openai")
image = modal.Image.debian_slim().pip_install("pyarrow", "pandas")
VOLUMES = {"/mnt/data": modal.Volume.from_name("inkling3d-data")}
SECRETS = [modal.Secret.from_name("openai-secret")]

SYSTEM = """You check training examples for a robot-failure model. Each example has camera frames from a robot in
chronological order (numbered Image 1, Image 2, ... in the order given), a question, the target answer and a
written reasoning that is meant to justify the target answer from the frames. The target answer comes from the
dataset's human labels (outcome, failure category, where it failed, what to do instead).

Judge three things, strictly and only from what is visible:
1. label_supported: do the frames support the target answer? "yes", "no", or "unsure" if the frames cannot decide.
2. grounding: is every factual claim in the reasoning about the frames true, including the image numbers it cites?
   "fail" if any claim that the conclusion relies on is false or cites the wrong image; "unknown" if a decisive claim
   cannot be checked at this resolution; otherwise "pass". Ignore claims about hidden causes only if the reasoning
   does not rely on them.
3. explanation: does the reasoning correctly connect what is visible to the target answer (the same subtask, frame,
   failure type or command the answer names)? "fail" if it argues for a different answer, relies on a cause that does
   not fit the answer, or only restates the answer without visual evidence; otherwise "pass".

List each wrong or unsupported claim with a short quote from the reasoning, the image numbers that show the problem,
and what the frames actually show. Do NOT write a corrected or replacement reasoning. Reply with JSON only:
{"label_supported": "...", "grounding": "...", "explanation": "...",
 "wrong_claims": [{"quote": "...", "images": [..], "actual": "..."}], "note": "..."}"""


@app.function(image=image, secrets=SECRETS, timeout=600)
def models() -> list:
    import os
    import urllib.request
    req = urllib.request.Request("https://api.openai.com/v1/models",
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    return sorted(m["id"] for m in json.load(urllib.request.urlopen(req, timeout=60))["data"])


@app.function(image=image, secrets=SECRETS, volumes=VOLUMES, timeout=3 * 3600)
def review(model: str, effort: str, parquet: str, detail: str, part: int = 0, parts: int = 1) -> list:
    import base64
    import os
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    rows = pd.read_parquet(parquet)
    rows = rows.iloc[part::parts]                        # one slice per container (--parts)

    def content(r):
        parts, imgs, k = [], iter(r.images), 0
        for p in r.messages[0]["content"]:
            if p["type"] == "image":
                k += 1
                parts.append({"type": "text", "text": f"[Image {k}]"})
                b = next(imgs)["bytes"]
                mime = "image/png" if b[:4] == b"\x89PNG" else "image/jpeg"     # Guardian frames are PNG
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64," + base64.b64encode(b).decode(),
                    "detail": detail}})
            else:
                parts.append({"type": "text", "text": p["text"]})
        parts.append({"type": "text", "text": f"\n\nTARGET ANSWER:\n{r.answer}\n\nREASONING TO CHECK:\n"
                                              f"{r.messages[1]['reasoning_content']}"})
        return parts

    def call(r):
        body = {"model": model, "response_format": {"type": "json_object"}, "max_completion_tokens": 6000,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content(r)}]}
        if effort:
            body["reasoning_effort"] = effort
        else:
            body["temperature"] = 0
        for attempt in range(8):
            try:
                req = urllib.request.Request("https://api.openai.com/v1/chat/completions",
                                             data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                                      "Content-Type": "application/json"})
                out = json.load(urllib.request.urlopen(req, timeout=300))
                return {"id": r.id, "verdict": json.loads(out["choices"][0]["message"]["content"]),
                        "usage": out.get("usage", {})}
            except Exception as e:                      # retry rate limits and transient errors, then record
                err = getattr(e, "read", lambda: b"")()[:500].decode(errors="replace") or repr(e)[:300]
                time.sleep(10 * (attempt + 1))
        return {"id": r.id, "error": err}

    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(call, rows.itertuples()))


@app.local_entrypoint()
def main(stage: str = "models", model: str = "", effort: str = "medium", detail: str = "low",
         parquet: str = "/mnt/data/postmortem_smoke/memo.parquet", parts: int = 1, name: str = ""):
    """detail "low": 85 tokens per frame (OpenAI's 512 px view), sharper than the 320 px contact sheets used for the
    AI review it is calibrated against, and about a tenth of "high"."""
    if stage == "models":
        print("\n".join(models.remote()))
        return
    res = [r for chunk in review.starmap([(model, effort, parquet, detail, i, parts) for i in range(parts)])
           for r in chunk]
    name = f"logs/review_openai_{name or model}_{effort or 'none'}_{detail}.json"
    open(name, "w").write(json.dumps(res, indent=1))
    tin = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in res)
    tout = sum(r.get("usage", {}).get("completion_tokens", 0) for r in res)
    print(f"saved {name}: {sum('verdict' in r for r in res)} verdicts, {sum('error' in r for r in res)} errors, "
          f"{tin} input and {tout} output tokens")

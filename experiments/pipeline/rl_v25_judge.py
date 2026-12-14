"""Score grounding and consistency for one v25 rollout batch."""
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "thinkingmachines/Inkling-2-Small"
MAX_TOKENS = 2048

INSTRUCTION = """Judge the robot clip and the given answer using the numbered frames.
Score grounding 1 if the Image N: observation lines cite and accurately describe the decisive event
or end state. Score grounding 0 otherwise. For grounding use only those observation lines and the frames.
Score consistency 1 if the stated observations support the answer's outcome, failure category and step
where applicable. Score consistency 0 otherwise. The successful answer line 'nowhere; every step was
completed' is valid. Reply with one JSON object with the keys grounding and consistency, each an integer 0 or 1."""


def fetch_verdict(request):
    for delay in (5, 15, 30, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if delay is None or exc.code not in {429, 502, 503, 504}:
                raise
            retry_after = exc.headers.get("Retry-After", "")
            wait = min(60, max(delay, int(retry_after))) if retry_after.isdigit() else delay
            print(f"Inkling judge returned HTTP {exc.code}. Retrying after {wait}s.", flush=True)
            time.sleep(wait)
        except (TimeoutError, ConnectionError, urllib.error.URLError) as exc:
            if delay is None:
                raise
            print(f"Inkling judge connection failed ({type(exc).__name__}). Retrying after {delay}s.", flush=True)
            time.sleep(delay)


def judge(results: str, questions: str, progress=False, cache_dir=None, fetch_record=None) -> dict:
    import base64
    import os
    import re
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    key = os.environ.get("NEBIUS_API_KEY")
    if not key and fetch_record is None:
        raise ValueError("NEBIUS_API_KEY is missing")
    splits = [value for value in json.loads(Path(results).read_text()).values() if isinstance(value, list)]
    if len(splits) != 1 or len(splits[0]) != 48:
        raise ValueError("Expected one split with 48 questions")
    rows = splits[0]
    clips = {r["id"]: r["images"] for r in pq.read_table(questions, columns=["id", "images"]).to_pylist()}
    if len(clips) != 48 or clips.keys() != {r["id"] for r in rows}:
        raise ValueError("Generation results and question clip IDs differ")
    if any("error" in row or len(row.get("samples", [])) != 8 for row in rows):
        raise ValueError("Each of the 48 questions must have eight answers")
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def score_row(row):
        frames = []
        for index, image in enumerate(clips[row["id"]], 1):
            pixels = image["bytes"]
            mime = "image/png" if pixels.startswith(b"\x89PNG") else "image/jpeg"
            url = f"data:{mime};base64,{base64.b64encode(pixels).decode()}"
            frames.extend([{"type": "text", "text": f"Image {index}"},
                           {"type": "image_url", "image_url": {"url": url}}])
        if not frames or len(frames) // 2 != row["prompt"].count("<image>"):
            raise ValueError(f"Frame count mismatch for {row['id']}")
        output, input_tokens, output_tokens = {}, 0, 0
        for k, sample in enumerate(row["samples"]):
            reasoning = sample["reasoning"] or ""
            observations = "\n".join(
                line for line in reasoning.splitlines() if re.match(r"^\s*images?\s+\d[^:]*:", line, re.I)
            )
            text = (f"Task prompt\n{row['prompt']}\n\nObservation lines\n{observations}\n\n"
                    f"Final answer\n{sample['output']}")
            payload = {"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
                       "reasoning_effort": "low", "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": INSTRUCTION},
                                    {"role": "user", "content": [{"type": "text", "text": text}, *frames]}]}
            body = json.dumps(payload).encode()
            cache_key = hashlib.sha256(f"{row['id']}|{k}|".encode() + body).hexdigest()
            cached = cache_dir / f"{cache_key}.json" if cache_dir is not None else None
            record = None
            if cached is not None and cached.is_file():
                try:
                    record = json.loads(cached.read_text())
                except json.JSONDecodeError:
                    pass
            fresh = record is None
            if fresh and fetch_record is not None:
                record = fetch_record(body, cache_key)
                if record is None:
                    continue  # Recovery inventory, already present in bucket.
            elif fresh:
                req = urllib.request.Request(
                    NEBIUS_URL, data=body,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                )
                result = fetch_verdict(req)
                record = {
                    "verdict": json.loads(result["choices"][0]["message"]["content"]),
                    "input_tokens": result["usage"]["prompt_tokens"],
                    "output_tokens": result["usage"]["completion_tokens"],
                }
            verdict = record["verdict"]
            if (not isinstance(verdict, dict) or set(verdict) != {"grounding", "consistency"}
                    or any(type(value) is not int or value not in (0, 1) for value in verdict.values())):
                raise ValueError(f"Malformed judge verdict for {row['id']} sample {k}")
            if fresh and cached is not None:
                cached.write_text(json.dumps(record) + "\n")
            input_tokens += record["input_tokens"]
            output_tokens += record["output_tokens"]
            output[f"{Path(results).name}|{row['id']}|{k}"] = verdict
        return output, input_tokens, output_tokens

    # Validate one question before fanning out the rest of the approved round.
    if progress:
        print("Checking the first prompt with Inkling-2-Small", flush=True)
    flags, input_tokens, output_tokens = score_row(rows[0])
    with ThreadPoolExecutor(8) as executor:
        for output, prompt_tokens, completion_tokens in executor.map(score_row, rows[1:]):
            flags.update(output)
            input_tokens += prompt_tokens
            output_tokens += completion_tokens
            if progress and len(flags) % 64 == 0:
                print(f"Judge scored {len(flags)}/{8 * len(rows)} answers", flush=True)
    return {"flags": flags, "usage": {"model": MODEL, "calls": len(flags), "input_tokens": input_tokens,
                                      "output_tokens": output_tokens,
                                      "estimated_cost_usd": round((0.30 * input_tokens + output_tokens) / 1e6, 4)}}



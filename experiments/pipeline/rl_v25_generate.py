"""Generate image-conditioned answers with the pinned vLLM server."""
import json

PORT = 8000


def generate_rows(label, adapter, source, sets, samples, temperature, log_path, part=0, parts=1,
                  progress=False):
    import base64
    import os
    import subprocess
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from scoring import split_inkling_output

    res = {"label": label, "adapter": adapter, "part": part, "parts": parts}
    log = log_path.open("w")
    proc = subprocess.Popen(["vllm", "serve", *source, "--served-model-name", label, "--port", str(PORT),
                             "--max-model-len", "20480", "--gpu-memory-utilization", "0.90", "--moe-backend",
                             "triton", "--limit-mm-per-prompt", json.dumps({"image": 40})],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 30 * 60 and proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5)
                break
            except Exception:
                time.sleep(10)
        else:
            res["error"] = "server did not start: " + log_path.read_text()[-3000:]
            return res
        res["ready_minutes"] = round((time.time() - t0) / 60, 1)
        if progress:
            print(f"vLLM ready after {res['ready_minutes']} min", flush=True)

        def post(body):
            req = urllib.request.Request(f"http://localhost:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                return json.load(r)

        def messages(row):
            parts, imgs = [], iter(row["images"])
            for p in row["messages"][0]["content"]:
                if p["type"] == "image":
                    b = next(imgs)["bytes"]
                    mime = "image/png" if b[:4] == b"\x89PNG" else "image/jpeg"
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(b).decode()}})
                else:
                    parts.append({"type": "text", "text": p["text"]})
            return [{"role": "user", "content": parts}]

        def one(row):
            rec = {"id": row["id"], "tag": row["task_type"], "answer": row["answer"],
                   "prompt": "".join(p["text"] or "<image>" for p in row["messages"][0]["content"])}
            try:
                r = post({"model": label, "messages": messages(row), "temperature": temperature, "seed": 0,
                          "max_tokens": 8192, "n": samples, "chat_template_kwargs": {"reasoning_effort": "medium"},
                          "skip_special_tokens": False})
                outs = []
                for ch in r["choices"]:
                    reasoning, content, _ = split_inkling_output(ch["message"].get("content") or "")
                    outs.append({"output": content, "reasoning": reasoning, "finish_reason": ch.get("finish_reason")})
                rec.update(outs[0], prompt_tokens=r["usage"]["prompt_tokens"], completion_tokens=r["usage"]["completion_tokens"])
                if samples > 1:                       # rollout audit (Dec 11): every sample kept
                    rec["samples"] = outs
            except Exception as e:
                rec["error"] = repr(e)[:300]
            return rec

        for path in sets.split(","):
            rows = pq.read_table(path).to_pylist()[part::parts]          # one slice per GPU (--parts)
            t1 = time.time()
            answers = []
            with ThreadPoolExecutor(24) as ex:
                for answer in ex.map(one, rows):
                    answers.append(answer)
                    if progress and (len(answers) % 24 == 0 or len(answers) == len(rows)):
                        print(f"{os.path.basename(path)}: {len(answers)}/{len(rows)} prompts generated", flush=True)
            res[os.path.basename(path)] = answers
            res[f"{os.path.basename(path)}_minutes"] = round((time.time() - t1) / 60, 1)
        return res
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
        proc.wait()
        log.close()

def validate_generation(path, questions, samples, model):
    if json.loads(path.read_text()).get("adapter") != model:
        raise ValueError(f"Wrong model checkpoint in {path}")
    from rl_v25_balance import result_rows

    rows = result_rows(path)
    expected = {}
    for row in questions:
        prompt = "".join(p["text"] or "<image>" for p in row["messages"][0]["content"])
        expected[row["id"]] = (row["answer"], prompt)
    if len(rows) != len(expected) or {r["id"] for r in rows} != expected.keys():
        raise ValueError(f"Question IDs in {path} do not match the prepared split")
    for row in rows:
        if ("error" in row or len(row.get("samples", [])) != samples
                or (row["answer"], row["prompt"]) != expected[row["id"]]):
            raise ValueError(f"Wrong prompt, label, or sample count for {row['id']} in {path}")



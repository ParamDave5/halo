"""Fill only missing v25 round-five verdicts with the same HF-hosted judge after a failed Nebius job."""

import json
from collections import Counter
from pathlib import Path

from rl_rescore import PROVIDERS, request
from rl_v25_judge import judge


def recover(api, hf, keys, run):
    directory = run / "round5"
    prefix = f"runs/{hf.EXPERIMENT}/round5/judge_cache"
    local = directory / "recovery_cache"
    local.mkdir(exist_ok=True)
    if not (directory / "rollout.json").is_file():
        hf.download(api, run, 5, "rollout.json")
    questions = run.parent / "frame-ab-v1/inputs/q5.parquet"
    (checkpoint,) = json.loads((run / "round4/result.json").read_text())["checkpoints"]
    hf.validate_generation(
        directory / "rollout.json",
        hf.pq.read_table(questions).to_pylist(),
        8,
        "round4/" + checkpoint,
    )
    try:
        saved = hf.retry_read(
            lambda: {
                Path(x.path).stem
                for x in api.list_bucket_tree(hf.BUCKET, prefix=prefix)
                if x.path.endswith(".json")
            }
        )
    except hf.HfHubHTTPError as exc:
        if exc.response.status_code != 404:
            raise
        saved = set()
    if len(saved) == 384:
        return

    def fetch(body, digest):
        if digest in saved:
            return None  # Existing remote verdict. Skip without writing any score.
        path = local / (digest + ".json")
        if path.is_file():
            return json.loads(path.read_text())
        for provider in PROVIDERS[1:]:
            r = request(body, provider, keys)
            scores = r.get("scores", {})
            if all(scores.get(k) in (0, 1) for k in ("grounding", "consistency")):
                record = {
                    "verdict": {
                        k: int(scores[k]) for k in ("grounding", "consistency")
                    },
                    "input_tokens": r["input"],
                    "output_tokens": r["output"],
                    "provider": r["provider"],
                }
                hf.write_json(path, record)
                return record
        raise RuntimeError("HF fallback unavailable")

    try:
        judge(directory / "rollout.json", questions, fetch_record=fetch)
    finally:
        files = sorted(local.glob("*.json"))
        added = [(f, prefix + "/" + f.name) for f in files if f.stem not in saved]
        for i in range(0, len(added), 50):
            hf.retry_read(api.batch_bucket_files, hf.BUCKET, add=added[i : i + 50])
        usage = Counter()
        for f in files:
            r = json.loads(f.read_text())
            usage[r["provider"]] += 1
            usage["estimated_usd"] += (
                r["input_tokens"] * 0.30 + r["output_tokens"]
            ) / 1e6
        hf.write_json(directory / "hf_judge_usage.json", dict(usage))

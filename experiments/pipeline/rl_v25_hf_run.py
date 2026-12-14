"""Prepare and orchestrate a five-round outcome/detail run on Hugging Face Jobs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq
from httpx2 import Timeout, TransportError
import yaml
from huggingface_hub import HfApi, Volume, set_client_factory
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils._http import default_client_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_grpo_dataset import sha256
from rl_v25_balance import result_rows
from rl_v25_generate import validate_generation
from rl_v25_hf_worker import EXPERIMENT, write_json
from rl_v25_round import DEV, EPOCH2, question_rows, select_checkpoint, train_config
from rl_v25_rounds import ROOT, draw, load_pool
from rl_v25_split_smoke import verify_reference

BACKUP = Path("/media/eslegion/Expansion_2/Modal_Backup_2026-12-12")
BUCKET = "sheriarty/postmortem-rl-v25"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
VLLM_MIRROR = (
    "cr.hf.co/sheriarty/halo-v25-inkling-runtime"
    "@sha256:e7e4b3399dda2351045e8a253833d5fd26738169c31fca7148e9138f3c0c63d2"
)
RUN = ROOT / "logs/rl_v25/outcome_detail_hf"
FROZEN = ROOT / "logs/rl_v25/run"
EXPANSION = ROOT / "logs/rl_v25/guardian_expansion/candidates_192.parquet"
SOLVER_DEPS = ["pyarrow==26.0.1", "datasets==5.2.0", "pyyaml==6.0.4", "scipy==1.18.1", "pillow"]
WORKER = f"/v25/code/{EXPERIMENT}"
TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "DELETED"}
QUEUE_LIMIT_SECONDS = 25 * 60
TIMEOUT_GRACE_SECONDS = 5 * 60


def credentials(path):
    keys = ("HF_TOKEN", "NEBIUS_API_KEY")
    values = {}
    for line in path.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip().removeprefix("export ") in keys:
            parsed = shlex.split(value, comments=True)
            if len(parsed) != 1:
                raise ValueError(f"Expected one value for {name}")
            values[name.strip().removeprefix("export ")] = parsed[0]
    if values.keys() != set(keys) or not all(values.values()):
        raise ValueError("The credential file must contain HF_TOKEN and primary NEBIUS_API_KEY")
    return values


def check_backup():
    from rl_v25_hf_backup import required_files

    verified = json.loads((BACKUP / "v25-required.verified.json").read_text())
    if verified != required_files():
        raise ValueError("Targeted backup does not match the required v25 file inventory")
    for volume, files in verified.items():
        for name, size in files.items():
            if (BACKUP / volume / name).stat().st_size != size:
                raise ValueError(f"Backup size mismatch for {volume}/{name}")


def prepare(run):
    plan = run / "plan.json"
    if plan.is_file():
        return
    pool = load_pool()
    used_ids = {
        row["id"]
        for path in (FROZEN / "smoke_attempts/attempt1/pm_eval_rollouts_v25_r1.json",
                     FROZEN / "round1/pm_eval_rollouts_v25_r1_attempt2.json")
        for row in result_rows(path)
    }
    used_episodes = {row["episode"] for row in pool if row["id"] in used_ids}
    pool = [row for row in pool if row["episode"] not in used_episodes]
    new = pq.read_table(EXPANSION).to_pylist()
    lookup = {row["id"]: row for row in new}
    if len(lookup) != 192 or len({row["episode_id"] for row in new}) != 192:
        raise ValueError("Expected 192 distinct Guardian expansion recordings")
    if {row["episode_id"] for row in new} & (used_episodes | {r["episode"] for r in pool}):
        raise ValueError("Expansion overlaps the frozen pool or smoke recordings")
    from deterministic_reward import dataset, parse
    label = lambda row: parse(row["answer"], dataset(row["answer"]))["outcome"]
    by_label = {y: [r for r in new if label(r) == y] for y in ("Failed", "Successful")}
    rng = random.Random(20261212)
    for rows in by_label.values():
        rng.shuffle(rows)
    draws = draw(pool, seed=20261212)
    # Use half the existing balanced draw and half the new Guardian reserve.
    old_ids = [[p["id"] for y in by_label for p in [r for r in sampled if r["outcome"] == y][:12]]
               for sampled in draws]
    existing = {r["id"]: r for r in question_rows([qid for ids in old_ids for qid in ids])}
    records = []
    for n, ids in enumerate(old_ids, 1):
        chosen = [existing[qid] for qid in ids]
        chosen += [r for rows in by_label.values() for r in rows[12 * (n-1):12*n]]
        rng.shuffle(chosen)
        if len({r["episode_id"] for r in chosen}) != 48 or Counter(map(label, chosen)) != {"Failed": 24, "Successful": 24}:
            raise ValueError(f"Round {n} did not contain 48 distinct balanced recordings")
        out = run / "inputs" / f"round{n}"
        out.mkdir(parents=True, exist_ok=True)
        questions = out / "questions.parquet"
        pq.write_table(pa.Table.from_pylist(chosen), questions)
        verified = []
        for row in chosen:
            if row["id"].startswith("guardian:"):
                verify_reference(row, row)
                verified.append(row["id"])
        write_json(out / "verified_references.json", {"questions_sha256": sha256(questions), "ids": verified})
        (out / "rl.yaml").write_text(yaml.safe_dump(train_config(n, 4)))
        records.append({"round": n, "ids": [r["id"] for r in chosen],
                        "episodes": [r["episode_id"] for r in chosen], "verified_references": len(verified)})
    if len({episode for record in records for episode in record["episodes"]}) != 240:
        raise ValueError("Recordings repeat across rounds")
    write_json(plan, {"experiment": EXPERIMENT, "rounds": records})


def retry_read(call, *args, **kwargs):
    for delay in (2, 5, 15, 30, None):
        try:
            return call(*args, **kwargs)
        except HfHubHTTPError as exc:
            if delay is None or exc.response.status_code not in {429, 500, 502, 503, 504}:
                raise
            time.sleep(delay)
        except TransportError:
            if delay is None:
                raise
            time.sleep(delay)


def timed_hf_client():
    client = default_client_factory()
    client.timeout = Timeout(25, connect=10)
    return client


def bucket_transfer(api, method, *args, **kwargs):
    """Bound local bucket transfers independently of the provider's Job timeouts."""
    command = [
        sys.executable, "-I", "-c",
        "import json, sys; from huggingface_hub import HfApi; "
        "method, args, kwargs = json.load(sys.stdin); getattr(HfApi(), method)(*args, **kwargs)",
    ]
    env = {**os.environ, "HF_TOKEN": api.token}
    payload = json.dumps((method, args, kwargs), default=os.fspath)
    limit = 15 * 60 if method == "sync_bucket" else 5 * 60
    for attempt in (1, 2):
        try:
            subprocess.run(command, env=env, input=payload, text=True, check=True, timeout=limit)
            return
        except subprocess.TimeoutExpired:
            if attempt == 2:
                raise TimeoutError(f"Hugging Face {method} timed out twice ({limit // 60} min per attempt)") from None
            print(f"Hugging Face {method} timed out. Retrying the same transfer.", flush=True)
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            print(f"Hugging Face {method} failed. Retrying the same transfer in 20 seconds.", flush=True)
            time.sleep(20)


def stage(api, run):
    if not api.bucket_info(BUCKET).private:
        raise ValueError("Expected the team's private v25 bucket")
    dest = f"hf://buckets/{BUCKET}"
    epoch2 = {entry.path: entry.size for entry in api.list_bucket_tree(BUCKET, prefix="epoch2")
              if hasattr(entry, "size")}
    native = BACKUP / "inkling3d-checkpoints" / EPOCH2.removeprefix("/mnt/ckpt/")
    required = ("merge_done.json", "config.json", "model-00001-of-00001.safetensors")
    if any(epoch2.get(f"epoch2/{name}") != (native / name).stat().st_size for name in required):
        raise ValueError("the team's existing bucket lacks the staged native epoch-2 checkpoint")
    if not (run / "staged.json").is_file():
        print("Staging v25 code, prompts and dev set in the team's private bucket", flush=True)
        bucket_transfer(api, "sync_bucket", str(ROOT / "pipeline"), f"{dest}/code/{EXPERIMENT}",
                        include=["*.py"], quiet=True)
        bucket_transfer(api, "sync_bucket", str(run / "inputs"), f"{dest}/inputs/{EXPERIMENT}", quiet=True)
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(DEV, Path(tmp) / "dev.parquet")
            bucket_transfer(api, "sync_bucket", tmp, f"{dest}/inputs/{EXPERIMENT}", quiet=True)
        write_json(run / "staged.json", {"bucket": BUCKET})


def wait_job(api, run, stage, n, command, image, flavor, timeout, quote, secret=None, *, first_attempt=1):
    max_attempts = 4 if stage in {"score", "rollout", "train", "dev"} else 2
    mirror_file = run / "verified_vllm_mirror.txt"
    if image == VLLM_IMAGE and mirror_file.is_file():
        if mirror_file.read_text().strip() != VLLM_MIRROR:
            raise ValueError("The verified rollout image reference differs from the pinned mirror")
        image = VLLM_MIRROR
        max_attempts += 1
    for attempt in range(first_attempt, max_attempts + 1):
        prior = job_journal(run, n, stage, attempt)
        if (prior.exists() and job_journal(run,n,stage,attempt+1).exists()
                and json.loads(prior.read_text()).get("status") in {"ERROR","CANCELED"}):
            continue
        if (stage == "score" and n == 5 and attempt > 1 and run == RUN
                and not job_journal(run,n,stage,attempt).exists()):
            from rl_v25_recover import recover
            print("Checking for missing Round 5 scores before reattaching",flush=True)
            recover(api,sys.modules[__name__],{"HF_TOKEN":api.token},run)
        result = monitor_job(api, run, stage, n, command, image, flavor, timeout, quote, secret,
                             attempt, max_attempts)
        if result is not None:
            return result
        if not job_journal(run, n, stage, attempt + 1).exists():
            print(f"Round {n} {stage} had a recoverable failure. Retrying after a 60-second cooldown.", flush=True)
            time.sleep(60)
    raise AssertionError("Expected a result from the retry")


def attempt_suffix(attempt):
    if attempt == 1:
        return ""
    return "_retry" if attempt == 2 else f"_retry{attempt - 1}"


def job_journal(run, n, stage, attempt):
    return run / f"round{n}" / f"{stage}{attempt_suffix(attempt)}_job.json"


def saved_judge_responses(api, n):
    prefix = f"runs/{EXPERIMENT}/round{n}/judge_cache"
    try:
        entries = retry_read(lambda: list(api.list_bucket_tree(BUCKET, prefix=prefix)))
    except HfHubHTTPError as exc:
        if exc.response.status_code == 404:
            return 0
        raise
    return sum(item.path.endswith(".json") and hasattr(item, "size") for item in entries)


def monitor_job(api, run, stage, n, command, image, flavor, timeout, quote, secret, attempt, max_attempts):
    path = run / f"round{n}"
    path.mkdir(exist_ok=True)
    suffix = attempt_suffix(attempt)
    journal = job_journal(run, n, stage, attempt)
    name = f"v25-{EXPERIMENT}-r{n}-{stage}{suffix.replace('_', '-')}"
    if not journal.exists():
        labels = {"v25_run_stage": name}
        existing = retry_read(lambda: list(api.list_jobs(namespace="sheriarty", labels=labels)))
        if len(existing) > 1:
            raise ValueError(f"Ambiguous existing jobs for {name}")
        if not existing and not flavor.startswith("cpu-"):
            gpus = 4 if flavor == "h200x4" else 1
            quota_wait = time.monotonic() + QUEUE_LIMIT_SECONDS
            while True:
                jobs = retry_read(lambda: list(api.list_jobs(namespace="sheriarty")))
                reserved = 0
                for job in jobs:
                    if job.status.stage in TERMINAL or not job.flavor or job.flavor.startswith("cpu-"):
                        continue
                    count = re.search(r"x(\d+)$", job.flavor)
                    reserved += int(count[1]) if count else 1
                if reserved + gpus <= 8:
                    break
                if time.monotonic() >= quota_wait:
                    raise TimeoutError(f"Round {n} {stage} could not obtain GPUs within the eight-GPU limit")
                print(f"Round {n} {stage} is waiting for the eight-GPU limit", flush=True)
                time.sleep(30)
        initial_scores = saved_judge_responses(api, n) if stage == "score" else None
        if existing:
            job = existing[0]
        else:
            try:
                job = api.run_job(
                    namespace="sheriarty", name=name, image=image, command=command, flavor=flavor,
                    timeout=timeout, attempts=1, secrets=secret, labels=labels,
                    env={"PYTHONPATH": f"{WORKER}:/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                         "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
                    volumes=[Volume(type="bucket", source=BUCKET, mount_path="/v25", read_only=False)],
                )
            except (HfHubHTTPError, TransportError) as exc:
                if isinstance(exc, HfHubHTTPError) and exc.response.status_code < 500:
                    raise
                # A submission can reach HF even when its response was lost.
                for delay in (2, 5, 15, 30):
                    time.sleep(delay)
                    existing = retry_read(lambda: list(api.list_jobs(namespace="sheriarty", labels=labels)))
                    if len(existing) == 1:
                        job = existing[0]
                        print(f"Recovered HF Job {job.id} after the submission response failed", flush=True)
                        break
                    if len(existing) > 1:
                        raise ValueError(f"Ambiguous existing jobs for {name}") from exc
                else:
                    raise RuntimeError(f"Unable to reconcile Hugging Face job submission for {name}") from exc
        info = {"id": job.id, "url": job.url, "flavor": flavor}
        if initial_scores is not None:
            info["initial_scores"] = initial_scores
        write_json(journal, info)
    info = json.loads(journal.read_text())
    last_stage = None
    last_heartbeat = 0.0
    last_cancel = 0.0
    runtime_limit = int(timeout.removesuffix("m")) * 60 + TIMEOUT_GRACE_SECONDS
    while True:
        job = retry_read(api.inspect_job, job_id=info["id"], namespace="sheriarty")
        state = job.status.stage
        now = datetime.now(timezone.utc)
        age = (now - job.created_at).total_seconds()
        runtime = (now - job.started_at).total_seconds() if job.started_at else None
        if state != last_stage:
            print(f"Round {n} {stage} {state} {info['url']}", flush=True)
            last_stage = state
        if state in TERMINAL:
            break
        if age - last_heartbeat >= 120:
            print(f"Round {n} {stage} still {state}, {age / 60:.1f} min since submission", flush=True)
            last_heartbeat = age
            if runtime is not None:
                try:
                    tail = list(api.fetch_job_logs(job_id=info["id"], namespace="sheriarty", tail=3))
                    for line in tail:
                        print(f"  {line.rstrip()}", flush=True)
                except (HfHubHTTPError, TransportError):
                    pass
        if runtime is None and age >= QUEUE_LIMIT_SECONDS:
            info.setdefault("cancel_reason", "queue timeout")
        elif runtime is not None and runtime >= runtime_limit:
            info.setdefault("cancel_reason", "job exceeded its configured runtime")
        if "cancel_reason" in info and not last_cancel:
            write_json(journal, info)
            print(f"Round {n} {stage} requesting cancellation ({info['cancel_reason']})", flush=True)
            try:
                api.cancel_job(job_id=info["id"], namespace="sheriarty")
            except (HfHubHTTPError, TransportError):
                state = retry_read(api.inspect_job, job_id=info["id"], namespace="sheriarty").status.stage
                if state not in TERMINAL:
                    raise
            last_cancel = time.monotonic()
        if last_cancel and time.monotonic() - last_cancel > 180:
            raise TimeoutError(f"HF has not confirmed cancellation of {info['url']}")
        time.sleep(20)
    info["status"] = state
    if job.status.message and state != "COMPLETED":
        info["message"] = job.status.message
    if job.started_at and job.finished_at:
        elapsed = (job.finished_at - job.started_at).total_seconds()
        info.update(seconds=elapsed, estimated_usd=round(quote * elapsed / 3600, 4))
    write_json(journal, info)
    if attempt == 1 and state == "CANCELED" and not job.started_at and info.get("cancel_reason") == "queue timeout":
        return None
    if attempt < max_attempts and state == "ERROR" and not job.started_at:
        message = info.get("message", "")
        if "ErrImagePull" in message and ("429" in message or "toomanyrequests" in message.lower()):
            return None
    if state != "COMPLETED":
        try:
            tail = retry_read(lambda: list(api.fetch_job_logs(job_id=info["id"], namespace="sheriarty", tail=80)))
        except (HfHubHTTPError, TransportError) as exc:
            tail = [f"Job log unavailable ({type(exc).__name__})"]
        error = "\n".join(tail)
        (path / f"{stage}{suffix}_errors.log").write_text(error)
        if attempt < max_attempts and stage == "score" and state in {"ERROR", "CANCELED"}:
            transient = ("TimeoutError:", "ConnectionResetError:", "HTTP Error 429:", "HTTP Error 502:",
                         "HTTP Error 503:", "HTTP Error 504:", "HTTP Error 529:")
            timed_out = (info.get("cancel_reason") == "job exceeded its configured runtime"
                         or "timeout" in info.get("message", "").lower()
                         or info.get("seconds", 0) >= int(timeout.removesuffix("m")) * 60 - 30)
            transport_failure = any(marker in error for marker in transient)
            if transport_failure and attempt == 1:
                return None
            if n == 5 and (timed_out or transport_failure or "HTTP Error 4" in error or "HTTP Error 5" in error):
                return None
            if timed_out or transport_failure:
                final_scores = saved_judge_responses(api, n)
                if final_scores > info.get("initial_scores", 0):
                    print(f"Round {n} judge recovery will reuse {final_scores} saved answers.", flush=True)
                    return None
        if attempt == 1 and state == "ERROR" and stage in {"train","dev","rollout"}:
            transient_markers = ("NodeLost", "Evicted", "Preempted", "Connection reset by peer",
                                 "Service Unavailable", "Temporary failure in name resolution",
                                 "ReadTimeout", "Gateway Timeout", "Input/output error")
            if any(x in error or x in info.get("message","") for x in transient_markers):
                expected = {"train":"result","dev":"dev","rollout":"rollout"}[stage]
                key = f"runs/{EXPERIMENT}/round{n}/{expected}.json"
                if not retry_read(api.get_bucket_paths_info, BUCKET, [key]):
                    return None
        if attempt == 1 and stage == "dev-report" and "No module named 'PIL'" in error:
            return None
        raise RuntimeError(f"Round {n} {stage} ended in {state}. See {info['url']}")
    return info


def generate(api, run, action, n, checkpoint):
    script = f"{WORKER}/rl_v25_hf_worker.py"
    # Match the Modal image's vLLM runtime and install only missing inference dependencies.
    command = ["bash", "-ec", 'python3 -c "import pyarrow, yaml" || '
               '(python3 -m pip install pyarrow pyyaml || uv pip install --system pyarrow pyyaml); '
               'if [ "$#" -eq 3 ]; then set -- "$@" ""; fi; exec python3 "$@"',
               "v25", script, action, str(n)]
    if checkpoint:
        command.append(checkpoint)
    return wait_job(api, run, action, n, command, VLLM_IMAGE, "h200", "22m", 5.0)


def download(api, run, n, *names):
    directory = run / f"round{n}"
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp)
        paths = [(f"runs/{EXPERIMENT}/round{n}/{name}", staged / name) for name in names]
        bucket_transfer(api, "download_bucket_files", BUCKET, paths, raise_on_missing_files=True)
        for name in names:
            json.loads((staged / name).read_text())
        for name in names:
            (staged / name).replace(directory / name)


def evaluate_dev(api, run, n, checkpoint):
    try:
        generate(api, run, "dev", n, checkpoint)
    except RuntimeError:
        error = run / f"round{n}/dev_errors.log"
        if not error.is_file() or "No module named 'datasets'" not in error.read_text():
            raise
        raw = f"runs/{EXPERIMENT}/round{n}/dev.json"
        if not retry_read(api.get_bucket_paths_info, BUCKET, [raw]):
            raise
        print(f"Round {n} has saved dev answers. Scoring them on CPU.", flush=True)
        command = ["python", f"{WORKER}/rl_v25_hf_worker.py", "dev-report", str(n), checkpoint]
        wait_job(api, run, "dev-report", n, command, "python:3.12-slim", "cpu-upgrade", "8m", 0.03)


def record_selection(run, reports):
    selected = select_checkpoint(reports)
    if selected == EPOCH2:
        selected = f"hf://buckets/{BUCKET}/epoch2"
    costs = {
        "hugging_face_compute_estimate_usd": round(sum(
            json.loads(p.read_text()).get("estimated_usd", 0) for p in run.glob("round*/*_job.json")
        ), 4),
        "nebius_estimate_usd": round(sum(
            json.loads(p.read_text())["estimated_cost_usd"] for p in run.glob("round*/judge_usage.json")
        ), 4),
    }
    write_json(run / "selection.json", {"checkpoint": selected, "completed_rounds": len(reports), **costs})
    return selected


def resume_round3(api, run):
    """Recover the staged Dec 12 run on a host without the original backup disk."""
    if json.loads((run / "staged.json").read_text())["bucket"] != BUCKET or not api.bucket_info(BUCKET).private:
        raise ValueError("Expected the original private bucket")
    prefix = f"runs/{EXPERIMENT}"
    inputs = f"inputs/{EXPERIMENT}"
    sizes = {
        "epoch2/model-00001-of-00001.safetensors": 19526019168,
        "epoch2/config.json": 2722, "epoch2/merge_done.json": 107,
        f"{inputs}/dev.parquet": 235601384,
        f"{prefix}/round2/checkpoint-4/adapter_model.safetensors": 30905864,
        f"{prefix}/round3/rollout.json": None,
    }
    for n in range(3, 6):
        for name in ("questions.parquet", "rl.yaml", "verified_references.json"):
            sizes[f"{inputs}/round{n}/{name}"] = None
    remote = {i.path: i.size for i in retry_read(api.get_bucket_paths_info, BUCKET, list(sizes))}
    for name, size in sizes.items():
        if not remote.get(name) or (size and remote[name] != size):
            raise ValueError(f"Missing or mismatched staged file {name}")
    dev = run / "dev.parquet"
    if not dev.exists() or dev.stat().st_size != sizes[f"{inputs}/dev.parquet"]:
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            dest = Path(tmp) / dev.name
            bucket_transfer(api, "download_bucket_files", BUCKET, [(f"{inputs}/dev.parquet", dest)],
                            raise_on_missing_files=True)
            dest.replace(dev)
    return dev


def execute(run, keys, resume=False):
    if not resume:
        check_backup()
    api = HfApi(token=keys["HF_TOKEN"])
    if retry_read(api.whoami)["name"] != "sheriarty":
        raise ValueError("The configured Hugging Face token does not belong to the team")
    if resume:
        dev = resume_round3(api, run)
    else:
        stage(api, run)
        generate(api, run, "dev", 0, "")
        dev = DEV
    baseline = run / "round0/dev.json"
    dev_questions = pq.read_table(dev).to_pylist()
    try:
        validate_generation(baseline, dev_questions, 3, "")
    except (ValueError, OSError):
        download(api, run, 0, "dev.json")
        validate_generation(baseline, dev_questions, 3, "")
    previous_step = 0
    checkpoint = ""
    reports = []
    if not (run / "selection.json").is_file():
        record_selection(run, reports)
    for n in range(1, 6):
        if resume and n < 3:
            out = run / f"round{n}"
            report = json.loads((out / "dev_scores.json").read_text())
            result = json.loads((out / "result.json").read_text())
            if result["job_id"] != json.loads((out / "train_job.json").read_text())["id"]:
                raise ValueError("Training job ID mismatch")
            saved, = result["checkpoints"]
            checkpoint = f"round{n}/{saved}"
            previous_step = int(saved.rsplit("-", 1)[1])
            validate_generation(out / "dev.json", dev_questions, 3, checkpoint)
            if report["drift"] or report["checkpoint"] != f"hf://buckets/{BUCKET}/runs/{EXPERIMENT}/{checkpoint}":
                raise ValueError("Unexpected prior round report")
            reports.append(report)
            continue
        if resume and n == 3 and not (run / "round3/rollout_job.json").exists():
            raise ValueError("Round 3 rollout journal missing")
        generate(api, run, "rollout", n, checkpoint)
        score = ["bash", "-ec", 'python -m pip install "$@" && exec python '
                 f'{WORKER}/rl_v25_hf_worker.py score {n} {shlex.quote(checkpoint)}', "v25", *SOLVER_DEPS]
        wait_job(api, run, "score", n, score, "python:3.12-slim", "cpu-upgrade", "35m", 0.03,
                 {"NEBIUS_API_KEY": keys["NEBIUS_API_KEY"]})
        download(api, run, n, "judge_usage.json", "balance.json")
        train = ["python3", f"{WORKER}/rl_v25_hf_train.py", str(n), "4", str(previous_step), EXPERIMENT]
        job = wait_job(api, run, "train", n, train, HALO_IMAGE, "h200x4", "30m", 20.0)
        download(api, run, n, "result.json", "render.json")
        out = run / f"round{n}"
        result = json.loads((out / "result.json").read_text())
        saved, = result["checkpoints"]
        if result["job_id"] != job["id"] or not re.fullmatch(r"checkpoint-[1-6]", saved):
            raise ValueError("Training job did not produce the expected checkpoint")
        previous_step = int(saved.rsplit("-", 1)[1])
        checkpoint = f"round{n}/{saved}"
        evaluate_dev(api, run, n, checkpoint)
        download(api, run, n, "dev.json", "dev_scores.json")
        validate_generation(out / "dev.json", dev_questions, 3, checkpoint)
        report = json.loads((out / "dev_scores.json").read_text())
        report.update(round=n, checkpoint=f"hf://buckets/{BUCKET}/runs/{EXPERIMENT}/{checkpoint}")
        reports.append(report)
        write_json(out / "dev_scores.json", report)
        record_selection(run, reports)
        print(f"Round {n} dev eligibility={report['eligible']} drift={report['drift']}", flush=True)
        if report["drift"]:
            break
    print(f"Selected {record_selection(run, reports)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "resume-round3"))
    parser.add_argument("--work", type=Path, default=RUN)
    parser.add_argument("--credentials", type=Path, default=ROOT / "param.env")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action != "resume-round3":
        prepare(args.work)
    if args.action != "prepare":
        set_client_factory(timed_hf_client)
        try:
            execute(args.work, credentials(args.credentials), args.action == "resume-round3")
        except TransportError as exc:
            print(f"Connection to Hugging Face failed ({type(exc).__name__}). Resume via the job journals.", flush=True)
            raise SystemExit(75) from None
        except HfHubHTTPError as exc:
            if exc.response.status_code not in {429, 500, 502, 503, 504}:
                raise
            print(f"Hugging Face API returned HTTP {exc.response.status_code}. Resume via the job journals.", flush=True)
            raise SystemExit(75) from None

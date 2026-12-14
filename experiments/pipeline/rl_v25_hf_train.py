"""Run one v25 training round inside the pinned Halo Hugging Face Job."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from rl_v25_halo import prepare

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def validate_dataset(dataset, manifest, *, experiment=""):
    limit = 96 if experiment in {"frame-ab-v1-v27", "frame-ab-v1-v28", "frame-ab-v1-v29"} else 48
    if limit == 96 and manifest.get("recipe") != experiment:
        raise ValueError("Wrong dataset for this experiment")
    expected = manifest["files"]["grpo_train.parquet"]
    with dataset.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if (manifest["reward_mode"] != "v25" or digest != expected["sha256"]
            or pq.ParquetFile(dataset).metadata.num_rows != expected["groups"] or not 1 <= expected["groups"] <= limit):
        raise ValueError("Training data does not match the v25 manifest")


def main(round_no, gpus, previous_step, experiment=""):
    import torch

    if gpus not in (4, 8) or torch.cuda.device_count() != gpus:
        raise ValueError(f"Expected exactly {gpus} allocated GPUs")
    bucket = Path("/v25")
    if experiment not in {"", "outcome-detail", "outcome-detail-hf", "frame-ab-v1-control", "frame-ab-v1-frame", "frame-ab-v1-v26", "frame-ab-v1-v26-judged", "frame-ab-v1-v26-b", "frame-ab-v1-v27", "frame-ab-v1-v28", "frame-ab-v1-v29"}:
        raise ValueError("Unknown HF experiment")
    location = Path(experiment) / f"round{round_no}"
    inputs = bucket / "inputs" / location
    remote_out = bucket / "runs" / location
    if (remote_out / "result.json").exists():
        raise ValueError(f"Training output already exists at {remote_out}")
    scratch = Path("/tmp/rl_v25")
    scratch.mkdir()
    dataset = scratch / "grpo_train.parquet"
    shutil.copyfile(inputs / "grpo_train.parquet", dataset)
    manifest = json.loads((inputs / "manifest.json").read_text())
    validate_dataset(dataset, manifest, experiment=experiment)
    large = experiment in {"frame-ab-v1-v27", "frame-ab-v1-v28", "frame-ab-v1-v29"}

    config = yaml.safe_load((inputs / "rl.yaml").read_text())
    if (config["advantage_method"], config["report_to"], config["gradient_accumulation_steps"]) != ("mean", "none", (80 if large else 64) // gpus):
        raise ValueError("Unexpected v25 trainer configuration")
    epoch2 = bucket / "epoch2"
    if not (epoch2 / "merge_done.json").is_file():
        raise ValueError("Epoch-2 checkpoint transfer is incomplete")
    # Cache the checkpoint on the job disk before the ranks mmap it.
    print("Copying the frozen epoch-2 checkpoint to job disk", flush=True)
    if experiment == "frame-ab-v1-v28":
        from rl_v25_merge import merge_native
        assert round_no == 1 and previous_step > 0
        refined = bucket / "runs" / experiment / "round0" / f"checkpoint-{previous_step}"
        assert json.loads((refined.parent / "sft.json").read_text())["checkpoint"] == refined.name
        merge_native(str(refined), str(scratch / "epoch2"), str(epoch2))
        previous_step = 0  # Fresh policy LoRA with the refined SFT frozen for KL.
    else:
        shutil.copytree(epoch2, scratch / "epoch2")
    output = scratch / "out"
    config.update(model_name_or_path=str(scratch / "epoch2"), dataset=[str(dataset)],
                  chat_template=str(bucket / "inkling2_effort07.jinja"), output_dir=str(output),
                  save_only_model=True)
    config_path = scratch / "rl.yaml"
    config_path.write_text(yaml.safe_dump(config))
    if experiment == "outcome-detail-hf" or experiment.startswith("frame-ab-v1-"):
        from rl_v25_render import check_render

        print("Validating Halo image rendering and advantages", flush=True)
        rows = pq.read_table(dataset, columns=["rewards"]).column("rewards").to_pylist()
        advantages = [[r - sum(rewards) / len(rewards) for r in rewards] for rewards in rows]
        rendered = check_render(advantages, str(dataset), "mean",
                                manifest["files"][dataset.name]["sha256"],
                                config["model_name_or_path"], config["chat_template"])
        remote_out.mkdir(parents=True, exist_ok=True)
        (remote_out / "render.json").write_text(json.dumps(rendered, indent=2) + "\n")
        stats = rendered.get("stats", {})
        if (not stats or stats["kept_groups"] != len(rows) or stats["adv_mismatch"]
                or stats["text_mismatch"] or not rendered["processor_template_is_ours"]):
            raise ValueError(f"Halo render check failed: {rendered.get('error', stats)}")
    adapter = ""
    if previous_step:
        adapter = str(bucket / "runs" / experiment / f"round{round_no - 1}" / f"checkpoint-{previous_step}")
    trainer = prepare(Path("/workspace"), adapter)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parent}:/workspace"
    if adapter:
        env["RL_V25_POLICY_ADAPTER"] = adapter
    print(f"Starting Halo training on {gpus} GPUs", flush=True)
    run = subprocess.run(["torchrun", f"--nproc_per_node={gpus}", str(trainer), str(config_path)],
                         cwd="/workspace", env=env)
    if run.returncode:
        raise SystemExit(run.returncode)
    checkpoints = [(int(m[1]), path) for path in output.iterdir()
                   if (m := re.fullmatch(r"checkpoint-(\d+)", path.name))]
    step, final = max(checkpoints, default=(0, None))
    if not 1 <= step <= (12 if large else 6) or any(not (final / f).is_file() for f in ADAPTER_FILES):
        raise ValueError("Expected a final LoRA checkpoint within the configured step limit")
    remote_final = remote_out / final.name
    remote_final.mkdir(parents=True, exist_ok=True)
    for filename in ADAPTER_FILES:
        shutil.copyfile(final / filename, remote_final / filename)
    (remote_out / "result.json").write_text(json.dumps(
        {"exit": 0, "hung": False, "job_id": os.environ["HF_JOB_ID"], "checkpoints": [final.name]}, indent=2
    ) + "\n")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])

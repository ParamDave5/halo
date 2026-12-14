"""Postmortem SFT of Inkling 2 Mini on Modal, 8x H200 (approved by the team, Dec 10: "Yes, build it and go ahead with
the paid runs"). Adapted from e1_train.py (same launch, hang guard and spawn), Halo 1.3.1 as the memorisation smokes.

Settings in configs/pm_sft.yaml: LoRA r32/alpha 64 on attention; 16 rows per update; 3 epochs, a checkpoint per
epoch; cosine from 1e-4; warmup_steps set here to about 5% of all updates from the row count (--rows).
Inputs: volume inkling3d-data at /postmortem_sft/train.parquet. Outputs: volume inkling3d-checkpoints at
/pm_sft/run2/ (config, log, checkpoints, result.json).

Run from the laptop (PYTHONPATH unset, venv active), detached:
    modal run --detach pm_sft.py --rows <train rows>
"""
import modal

HALO_VERSION = "1.3.1"
MODEL = "thinkingmachines/Inkling-2-Mini"
GPUS = 8                 # the team, Dec 10: parallelise within the 8-GPU limit; nothing else runs during SFT
app = modal.App("postmortem-sft")
# Same image and volumes as smoke_2gpu.py.
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_VERSION}'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/hf",
          "HF_DATASETS_CACHE": "/mnt/hf/datasets", "TMPDIR": "/tmp"})
)
vol_hf = modal.Volume.from_name("inkling3d-hf-cache")
vol_data = modal.Volume.from_name("inkling3d-data")
vol_ckpt = modal.Volume.from_name("inkling3d-checkpoints")

@app.function(image=image, gpu=f"H200:{GPUS}", timeout=6 * 60 * 60,
              volumes={"/mnt/hf": vol_hf, "/mnt/data": vol_data, "/mnt/ckpt": vol_ckpt},
              secrets=[modal.Secret.from_name("huggingface-secret-2")])
def train(cfg_text: str, tag: str = "") -> dict:
    import glob
    import os
    import re
    import subprocess
    import time

    os.makedirs("/mnt/ckpt/pm_sft/run2", exist_ok=True)
    cfg = f"/mnt/ckpt/pm_sft/run2/sft{tag}.yaml"
    open(cfg, "w").write(cfg_text)
    t0 = time.time()
    # The log goes to the volume and is committed every minute, so progress can be read while it runs
    # (modal volume get). Hang guard: if the log (progress bar included) has not grown for 30 minutes, stop.
    log_path, hung = f"/mnt/ckpt/pm_sft/run2/sft{tag}.log", False
    with open(log_path, "w") as log:
        p = subprocess.Popen(["torchrun", f"--nproc_per_node={GPUS}", "scripts/training/sft.py", cfg],
                             cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, text=True)
        size, last_growth = 0, time.time()
        while p.poll() is None:
            time.sleep(60)
            vol_ckpt.commit()
            if os.path.getsize(log_path) > size:
                size, last_growth = os.path.getsize(log_path), time.time()
            elif time.time() - last_growth > 30 * 60:
                hung = True
                p.kill()
                p.wait()
    text = open(log_path).read()
    losses = [float(x) for x in re.findall(r"'loss': '?([0-9.]+)", text)]
    res = {"exit": p.returncode, "hung": hung, "hours": round((time.time() - t0) / 3600, 2), "n_logged": len(losses),
           "losses_first_last": losses[:3] + losses[-3:],
           "dp_size": re.findall(r"'parallelism/dp_size': '?([0-9]+)", text)[-1:],
           "runtime": re.findall(r"'train_runtime': '?([0-9.]+)", text)[-1:],
           "checkpoints": sorted(os.path.basename(d) for d in glob.glob("/mnt/ckpt/pm_sft/run2/sft/checkpoint-*")),
           "tail": text[-2500:]}
    import json
    open(f"/mnt/ckpt/pm_sft/run2/result{tag}.json", "w").write(json.dumps(res, indent=1))
    vol_ckpt.commit()
    return res


@app.local_entrypoint()
def main(config: str = "configs/pm_sft.yaml", resume: str = "", rows: int = 0):
    """Starts training with spawn, so the run does not depend on this laptop: on Dec 8 a dropped laptop connection
    cancelled a .remote() call at update 485 even with --detach. The result goes to /pm_sft/run2/result<tag>.json.
    --resume /mnt/ckpt/pm_sft/run2/sft/checkpoint-420 continues from a checkpoint (model, optimizer, scheduler, data order)."""
    import math
    import re
    text = open(config).read()
    if rows:                                  # 5% warm-up: updates per epoch = rows / (GPUS x accumulation)
        per_update = GPUS * int(re.search(r"gradient_accumulation_steps: (\d+)", text).group(1))
        epochs = int(re.search(r"num_train_epochs: (\d+)", text).group(1))
        warmup = max(1, round(0.05 * epochs * math.ceil(rows / per_update)))
        text += f"warmup_steps: {warmup}\n"
        print(f"{rows} rows: about {epochs * math.ceil(rows / per_update)} updates, warmup_steps {warmup}")
    tag = ""
    if resume:
        text += f"\nresume_from_checkpoint: {resume}\n"
        tag = "_resume_" + resume.rstrip("/").split("-")[-1]
    call = train.spawn(text, tag)
    print(f"spawned {call.object_id}; log /pm_sft/run2/sft{tag}.log, result /pm_sft/run2/result{tag}.json")

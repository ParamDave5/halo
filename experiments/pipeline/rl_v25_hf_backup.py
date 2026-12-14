"""Copy and verify the files needed for v25 without a full-volume transfer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_v25_hf_run import BACKUP, BUCKET, EPOCH2, ROOT, credentials, write_json

DATA_VOLUME = "inkling3d-data"
CHECKPOINT_VOLUME = "inkling3d-checkpoints"
NATIVE = EPOCH2.removeprefix("/mnt/ckpt/")
DATA_FILES = (
    "train.parquet",
    "dev.parquet",
    "bench.parquet",
    "bench_ep.parquet",
    "rl_audit.parquet",
    "rl_practice_new.parquet",
    "rl/inkling2_effort07.jinja",
    "rl_v25/guardian_expansion/candidates_192.parquet",
    "rl_v25/round1/outcome-detail/grpo_train.parquet",
)
TRANSFER_LOG = ROOT / "logs/rl_v25/outcome_detail_hf/targeted_transfer_and_run.log"
WEIGHTS_LOG = TRANSFER_LOG.with_name("epoch2_model_transfer.log")


def required_files():
    checkpoint = json.loads((BACKUP / f"{CHECKPOINT_VOLUME}.inventory.json").read_text())
    data = json.loads((BACKUP / f"{DATA_VOLUME}.inventory.json").read_text())
    return {
        CHECKPOINT_VOLUME: {path: size for path, size in checkpoint.items() if path.startswith(f"{NATIVE}/")},
        DATA_VOLUME: {f"postmortem_sft/{p}": data[f"postmortem_sft/{p}"] for p in DATA_FILES},
    }


def copy_modal_file(volume, file, size):
    destination = BACKUP / volume / file
    receipt = f"Verified {file}: {size:,} bytes"
    if (destination.is_file() and destination.stat().st_size == size
            and TRANSFER_LOG.is_file() and receipt in TRANSFER_LOG.read_text().splitlines()):
        print(f"Reused previously verified {file}: {size:,} bytes", flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.v25-copy")
    modal = ROOT / ".venv/bin/modal"
    subprocess.run([str(modal), "volume", "get", volume, "/" + file, str(temp), "--force",
                    "--profile", "paramdave5"], check=True, env={k: v for k, v in os.environ.items()
                                                             if k not in {"PYTHONPATH", "VIRTUAL_ENV"}})
    if temp.stat().st_size != size:
        raise ValueError(f"Size mismatch for {file}")
    temp.replace(destination)
    print(receipt, flush=True)


def copy_checkpoint(api, files, weights_unit=None):
    if not api.bucket_info(BUCKET).private:
        raise ValueError("Expected the team's private Hugging Face bucket")
    remote = {entry.path: entry.size for entry in api.list_bucket_tree(BUCKET, prefix="epoch2")
              if hasattr(entry, "size")}
    paths = []
    modal_files = []
    direct = None
    for path, size in files.items():
        filename = path.removeprefix(f"{NATIVE}/")
        source = f"epoch2/{filename}"
        if remote.get(source) != size:
            raise ValueError(f"Epoch-2 file differs from the Modal inventory: {filename}")
        destination = BACKUP / CHECKPOINT_VOLUME / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if filename == "model-00001-of-00001.safetensors" and weights_unit:
            direct = (destination.with_name(f".{filename}.modal-copy"), destination, size)
            continue
        if weights_unit:
            modal_files.append((path, size))
            continue
        paths.append((source, destination.with_name(f".{destination.name}.hf-copy"), destination, size))
    if paths:
        print("Downloading epoch-2 checkpoint files from Hugging Face", flush=True)
        api.download_bucket_files(BUCKET, [(source, temp) for source, temp, _, _ in paths],
                                  raise_on_missing_files=True)
    if modal_files:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(copy_modal_file, CHECKPOINT_VOLUME, name, size) for name, size in modal_files]
            for future in futures:
                future.result()
    for _, temp, destination, size in paths:
        if temp.stat().st_size != size:
            raise ValueError(f"Size mismatch for {destination.name}")
        temp.replace(destination)
    if direct:
        weights, destination, size = direct
        while subprocess.run(["systemctl", "--user", "is-active", "--quiet", weights_unit]).returncode == 0:
            time.sleep(15)
        if not weights.exists() and destination.is_file():
            weights = destination
        if "Finished downloading files to local!" not in WEIGHTS_LOG.read_text() or weights.stat().st_size != size:
            raise ValueError("The direct Modal download of the epoch-2 model did not finish successfully")
        from rl_v25_merge import header

        tensors, data_start = header(weights)
        data_end = max(tensor["data_offsets"][1] for name, tensor in tensors.items() if name != "__metadata__")
        if data_start + data_end != size:
            raise ValueError("The downloaded checkpoint does not match its safetensors header")
        if weights != destination:
            weights.replace(destination)
        print(f"Verified native epoch-2 weights from Modal: {size:,} bytes", flush=True)
    print(f"Verified epoch 2: {sum(files.values()):,} bytes", flush=True)


def main(credential_path, weights_unit=None):
    files = required_files()
    if not files[CHECKPOINT_VOLUME]:
        raise ValueError("No native epoch-2 files match the Modal inventory")
    api = HfApi(token=credentials(credential_path)["HF_TOKEN"])
    if api.whoami()["name"] != "sheriarty":
        raise ValueError("Expected the team's Hugging Face account")
    with ThreadPoolExecutor(max_workers=5) as pool:
        checkpoint = pool.submit(copy_checkpoint, api, files[CHECKPOINT_VOLUME], weights_unit)
        data = [pool.submit(copy_modal_file, DATA_VOLUME, path, size) for path, size in files[DATA_VOLUME].items()]
        for work in [*data, checkpoint]:
            work.result()
    write_json(BACKUP / "v25-required.verified.json", files)
    print("Verified targeted v25 backup; the Hugging Face run can start", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credentials", type=Path, default=ROOT / "param.env")
    parser.add_argument("--weights-unit")
    args = parser.parse_args()
    main(args.credentials, args.weights_unit)

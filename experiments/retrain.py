"""Retrain the submitted model from public data: SFT, then RL rounds 1 to 5, then merge.

Run from the repository root on the Halo 1.3.1 image:

    python experiments/retrain.py --out runs            # everything (SFT on 8 GPUs, RL on 4)
    python experiments/retrain.py --out runs --dry-run  # only write the configs and print the commands

Seed 0 in every stage. Each RL round trains on the published answer groups of that round.
"""
import argparse, os, subprocess, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/pipeline"))
BASE, BASE_REVISION = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SFT_DATA = "varadarajaditya/robot-failure-diagnosis-sft"
RL_DATA = "sheriarty/robot-failure-diagnosis-rl"
SFT_EPOCH = 2  # three epochs are trained; the second checkpoint is kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs")
    ap.add_argument("--sft-gpus", type=int, default=8)
    ap.add_argument("--rl-gpus", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT / 'experiments/pipeline'}")

    def fetch(repo, name):
        if args.dry_run:
            return f"<{repo}/{name}>"
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo, name, repo_type="dataset")

    def train(name, config, gpus, script, changes, adapter=None):
        cfg = yaml.safe_load((ROOT / "experiments/configs" / config).read_text())
        cfg.update(changes, output_dir=str(out / name))
        path = out / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        cmd = ["torchrun", f"--nproc_per_node={gpus}", script, str(path)]
        print(f"== {name}: {' '.join(cmd)}" + (f"  (starts from {adapter})" if adapter else ""), flush=True)
        if args.dry_run:
            return [out / name / f"checkpoint-{i}" for i in (1, 2, 3)]
        extra = {"RL_V25_POLICY_ADAPTER": str(adapter)} if adapter else {}
        subprocess.run(cmd, cwd=ROOT, env={**env, **extra}, check=True)
        return sorted((out / name).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))

    def merge(adapter, dest, source):
        print(f"== merge {adapter} -> {dest}", flush=True)
        if not args.dry_run:
            from rl_v25_merge import merge_native
            merge_native(str(adapter), str(dest), str(source))

    if args.dry_run:
        base = f"<{BASE}@{BASE_REVISION[:8]}>"
    else:
        from huggingface_hub import snapshot_download
        base = snapshot_download(BASE, revision=BASE_REVISION)

    sft = train("sft", "sft.yaml", args.sft_gpus, "scripts/training/sft.py",
                {"model_name_or_path": base, "dataset": [fetch(SFT_DATA, "train.parquet")]})
    merged_sft = out / "sft_merged"
    merge(sft[SFT_EPOCH - 1], merged_sft, base)

    adapter = None
    for n in range(1, 6):
        script = "scripts/training/grpo/offline_v25.py" if adapter else "scripts/training/grpo/offline.py"
        checkpoints = train(f"rl_round{n}", f"rl_round{n}.yaml", args.rl_gpus, script, {
            "model_name_or_path": str(merged_sft),
            "dataset": [fetch(RL_DATA, f"rl_round{n}.parquet")],
            "chat_template": str(ROOT / "experiments/configs/inkling2_effort07.jinja"),
        }, adapter)
        adapter = checkpoints[-1]

    merge(adapter, out / "final_model", merged_sft)
    print(f"final model: {out / 'final_model'}")


if __name__ == "__main__":
    main()

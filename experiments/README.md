# Experiments behind the submitted model

Only the chain that produced the submitted weights is here: data preparation, then SFT, then RL rounds 1 to 5.

| Stage | Code | Config | Data |
|---|---|---|---|
| Data conversion | `pipeline/build_pilot.py`, `episode_rows.py`, `vifailback.py`, `guardian.py`, then `pilot_teacher.py` (explanations) and `review_openai.py` (checks) | | ViFailback, Guardian |
| SFT (2 epochs kept of 3, 8x H200) | `pipeline/pm_sft.py` | `configs/sft.yaml` | [SFT training set](https://huggingface.co/datasets/varadarajaditya/robot-failure-diagnosis-sft) |
| RL rounds 1-3 (offline GRPO) | `pipeline/rl_v26_campaign.py`, `rl_frame_ab.py` | `configs/rl_round1.yaml` to `rl_round3.yaml` | `rl_round1.parquet` to `rl_round3.parquet` |
| RL rounds 4-5 (offline GRPO) | `pipeline/rl_v27.py` | `configs/rl_round4.yaml`, `rl_round5.yaml` | `rl_round4.parquet`, `rl_round5.parquet` |

Training used ViFailback's training split and Guardian data. The 500 evaluation episodes come from ViFailback's separate benchmark split (ViFailback-Bench).

Script file names keep our working version numbers. Each RL round starts from the previous round's adapter, with the merged SFT epoch 2 weights as the frozen KL reference.

Halo changes, both from `pipeline/rl_v25_halo.py`: a `mean` advantage method, and `scripts/training/grpo/offline_v25.py`, a copy of `offline.py` that loads the previous adapter before training.

Extra packages are in `requirements.txt`. The chat template is `configs/inkling2_effort07.jinja`.

The SFT dataset repo also holds the development and test splits (`dev`, `bench`, `guardian_test`, `heldout_v24`, `sealed`).

## Retrain end to end

`python experiments/retrain.py --out runs` runs SFT, the five RL rounds and the merge from public data. `--dry-run` prints the steps. Intermediate results: [SFT stage model](https://huggingface.co/sheriarty/inkling2-mini-robot-failure-diagnosis-sft), [adapters](https://huggingface.co/sheriarty/robot-failure-diagnosis-adapters).

The stage scripts below are the ones we used. `retrain.py`, `retrain_job.sh` and `eval_job.sh` were written for release and have not been run end to end on GPUs.

Paths in the configs point to our container mounts; `retrain.py` overrides them. Round 1 started from SFT epoch 2 with no earlier adapter. The job launchers expect our private Hugging Face bucket. The early Modal orchestrator (`rl_v25_round.py`) refers to scripts that are not included; rounds 4 and 5 do not use it.

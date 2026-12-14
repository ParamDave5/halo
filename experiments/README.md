# Experiments behind the submitted model

Only the chain that produced the submitted weights is here: SFT, then v26 A1, A2, A3, then v27 R1, R2.

| Stage | Code | Config | Data |
|---|---|---|---|
| Data conversion | `pipeline/build_pilot.py`, `episode_rows.py`, `vifailback.py`, `guardian.py`, then `pilot_teacher.py` (explanations) and `review_openai.py` (checks) | | ViFailback, Guardian |
| SFT (2 epochs kept of 3, 8x H200) | `pipeline/pm_sft.py` | `configs/sft.yaml` | [SFT training set](https://huggingface.co/datasets/varadarajaditya/robot-failure-diagnosis-sft) |
| Offline GRPO v26 A1-A3 | `pipeline/rl_v26_campaign.py`, `rl_frame_ab.py` | `configs/v26_A1.yaml`, `v26_A2.yaml`, `v26_A3.yaml` | `v26_A1-A3.parquet` |
| Offline GRPO v27 R1-R2 | `pipeline/rl_v27.py` | `configs/v27_R1.yaml`, `v27_R2.yaml` | `v27_R1-R2.parquet` |

Each RL round starts from the previous round's adapter, with the merged SFT epoch 2 weights as the frozen KL reference.

Halo changes, both from `pipeline/rl_v25_halo.py`: a `mean` advantage method, and `scripts/training/grpo/offline_v25.py`, a copy of `offline.py` that loads the previous adapter before training.

Extra packages are in `requirements.txt`. The chat template is `configs/inkling2_effort07.jinja`.

The SFT dataset repo also holds the development and test splits (`dev`, `bench`, `guardian_test`, `heldout_v24`, `sealed`).

These are the scripts as used, not a packaged end-to-end run. Paths in the configs point to our container mounts and must be changed. Stage v26 A1 started from SFT epoch 2 with no earlier adapter. The job launchers expect our private Hugging Face bucket. The early Modal orchestrator (`rl_v25_round.py`) refers to scripts that are not included; the v27 rounds do not use it.

# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius, openrouter, firecrawl
- Team lead: @ParamDave5
- Branch of the public fork that holds the final code: competition
- Writeup: https://huggingface.co/spaces/sheriarty/robot-failure-diagnosis-writeup

## What changed and why

We post-trained Inkling 2 Mini with Halo to diagnose robot manipulation episodes from video frames: did it succeed, what kind of failure was it, at which step, and what should have been done differently. Attention-only LoRA supervised fine-tuning teaches the task and report format. Offline GRPO then rewards correct category, step and frame, with an image judge for the corrective action and grounding. In Halo we add a mean-advantage method and an offline GRPO entry point that warm-starts the policy adapter. Training code and configs are in `experiments/`.

## Result

Fully correct diagnosis on 500 converted ViFailback-Bench episodes, three answers each, flexible scorer: **27.60% (base) to 61.73% (ours)**.

| Metric (percent) | Base | Ours |
|---|---:|---:|
| Fully correct | 27.60 | 61.73 |
| Failed step | 36.48 | 69.89 |
| Frame within one | 52.25 | 71.07 |
| Success recall | 81.82 | 71.52 |

## Public artifacts

- Model: https://huggingface.co/sheriarty/inkling2-mini-robot-failure-diagnosis
- SFT data: https://huggingface.co/datasets/varadarajaditya/robot-failure-diagnosis-sft
- RL data: https://huggingface.co/datasets/sheriarty/robot-failure-diagnosis-rl
- Eval data: https://huggingface.co/datasets/sheriarty/robot-failure-diagnosis-eval

## Platforms used

- **Modal:** all SFT training and RL experiments.
- **Hugging Face:** RL training on HF Jobs; model and dataset hosting.
- **Nebius Token Factory:** data modification for SFT and RL (DeepSeek explanations and rewrites), data curation, and LLM-as-judge.
- **OpenRouter:** data validation, curation and formatting.
- **Firecrawl:** finding two datasets.
- **OpenAI and Mistral:** brainstorming, editing code and running some experiments. OpenAI also checked the SFT explanations.

## How to reproduce

```bash
python competition/eval.py --seed 0
```

Needs a vLLM server at VLLM_SERVER_URL on the `halo:vllm-0.34.0rc1.dev1133` image, 1 GPU (H200):

```bash
FLAGS='--max-model-len 20480 --gpu-memory-utilization 0.90 --moe-backend triton'
vllm serve sheriarty/inkling2-mini-robot-failure-diagnosis $FLAGS --limit-mm-per-prompt '{"image": 40}'
# base
vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 $FLAGS --limit-mm-per-prompt '{"image": 40}'
```

## What it builds on

ViFailback (MIT) and Guardian (Apache-2.0) robot failure data, BridgeData V2 images (CC BY 4.0), and Thinking Machines' Inkling 2 Mini (Apache-2.0).

## Limits

Success recall is below the base model. Exact-frame accuracy fell during RL. The headline score does not rate the corrective action. The benchmark was reused to choose between candidates.

## Acknowledgment

- Rules read and accepted by: @ParamDave5, 2026-12-14
- Rules read and accepted by: @AdityaVaradaraj, 2026-12-14

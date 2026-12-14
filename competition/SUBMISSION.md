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

Training used ViFailback's training split and Guardian data. The 500 evaluation episodes come from ViFailback's separate benchmark split (ViFailback-Bench).

### Server rerun

A separate rerun on a vLLM server, one answer per episode, seed 0, for all three models (percent):

| Test | Base | SFT | Ours |
|---|---:|---:|---:|
| Benchmark, fully correct | 25.80 | 55.40 | 62.20 |
| Benchmark, joint accuracy | 15.03 | 36.53 | 43.26 |
| Development set, fully correct | 52.27 | 66.97 | 69.33 |
| Sealed set, fully correct | 43.59 | 61.54 | 64.10 |
| Guardian, outcome and category | 67.61 | 59.86 | 60.74 |
| Original-wording benchmark, Lite | 57.62 | 44.76 | 49.52 |
| Original-wording benchmark, Hard | 66.34 | 27.17 | 34.78 |

On Guardian test rows and on the original-wording ViFailback-Bench questions, both trained models score below the base model.

## Public artifacts

- Model: https://huggingface.co/sheriarty/inkling2-mini-robot-failure-diagnosis
- SFT stage model: https://huggingface.co/sheriarty/inkling2-mini-robot-failure-diagnosis-sft
- RL adapters, rounds 1 to 5: https://huggingface.co/sheriarty/robot-failure-diagnosis-adapters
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

Recorded usage:

- **Modal:** about $203 of GPU time as of December 9, on early experiments, vLLM runs and sampling, before later SFT and RL runs.
- **Nebius Token Factory:** about $165 as of December 9 across two accounts, for data generation and LLM judging, including early experiments. DeepSeek explanations cost $15.71.
- **OpenRouter:** 164,001 calls, $16.62, December 5-8, for sampling and evaluation in our early spatial-reasoning experiments.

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

On Hugging Face Jobs, eval of base and ours (1x H200) and full retraining (8x H200):

```bash
hf jobs run --flavor h200 --timeout 3h public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133 bash -c "python3 -c \"import urllib.request;print(urllib.request.urlopen('https://raw.githubusercontent.com/ParamDave5/halo/competition/experiments/eval_job.sh').read().decode())\" | bash"
```

Retraining is `python experiments/retrain.py --out runs` (SFT, five RL rounds, merge); `experiments/retrain_job.sh` runs it as a job.

## What it builds on

ViFailback (MIT) and Guardian (Apache-2.0) robot failure data, BridgeData V2 images (CC BY 4.0), and Thinking Machines' Inkling 2 Mini (Apache-2.0).

## Limits

Success recall is below the base model. On Guardian test rows and on the original-wording ViFailback-Bench questions, both trained models score below the base model. Exact-frame accuracy fell during RL. The headline score does not rate the corrective action. The benchmark was reused to choose between candidates.

## Agent traces

Redacted session records: https://huggingface.co/spaces/varadarajaditya/robot-failure-diagnosis-agent-traces

Sessions 4 to 6 were added in https://huggingface.co/spaces/varadarajaditya/robot-failure-diagnosis-agent-traces/discussions/1.

## Acknowledgment

- Rules read and accepted by: @ParamDave5, 2026-12-14
- Rules read and accepted by: @AdityaVaradaraj, 2026-12-14

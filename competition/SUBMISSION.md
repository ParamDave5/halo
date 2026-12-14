# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: TODO
- Team lead: @ParamDave5
- Branch of the public fork that holds the final code: competition
- Writeup: TODO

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

## How to reproduce

```bash
python competition/eval.py --seed 0
```

Needs a vLLM server at VLLM_SERVER_URL, started with `--max-model-len 20480 --limit-mm-per-prompt '{"image": 40}'`. 1 GPU (H200), TODO minutes.

## What it builds on

ViFailback and Guardian data. TODO: links and licences.

## Limits

Success recall is below the base model. Exact-frame accuracy fell during RL. The headline score does not rate the corrective action. The benchmark was reused to choose between candidates.

## Acknowledgment

- Rules read and accepted by: TODO

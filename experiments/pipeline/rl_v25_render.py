"""Validate Halo image rendering and group advantages before training."""


def check_render(ours, data_path, method, expected_sha, model, template):
    import difflib
    import os
    import sys
    import traceback
    from functools import partial

    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")
    out = {}
    try:
        from pathlib import Path
        from hashlib import file_digest

        if expected_sha:
            with open(data_path, "rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != expected_sha:
                    raise ValueError("Training parquet differs from its manifest")
        if method == "mean":
            from rl_v25_halo import patch_mean

            patch_mean(Path("/workspace"))
        from datasets import load_dataset
        from transformers import AutoProcessor

        from halo.data.pipeline.prompt_completion import render_prompt_completions
        from halo.data.pipeline.vlm_rows import build_vlm_history
        from halo.data.vlm_render import render_vlm_text
        from halo.entrypoints.model_setup import install_resolved_tokenizer
        from halo.model_loading.tokenizer_setup import load_chat_template, set_run_chat_template
        from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_vlm_rows

        shipped = AutoProcessor.from_pretrained(model)             # template as served and as SFT rendered
        proc = AutoProcessor.from_pretrained(model)
        ours_template = load_chat_template(template)
        out["template_diff"] = [line for line in difflib.unified_diff(
            shipped.chat_template.splitlines(), ours_template.splitlines(), lineterm="", n=0)
            if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        tok = proc.tokenizer
        set_run_chat_template(tok, ours_template)                  # as Halo does for chat_template + force
        proc = install_resolved_tokenizer(proc, tok)
        out["processor_template_is_ours"] = proc.chat_template == ours_template
        eos = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
        out["eos"] = [tok.eos_token, tok.eos_token_id, eos]

        ds = load_dataset("parquet", data_files=data_path, split="train")
        out["rows"] = len(ds)
        stats = {"effort07": 0, "effort09": 0, "text_mismatch": 0, "adv_mismatch": 0, "kept_groups": 0,
                 "no_stop_at_end": 0, "prompt_len": [], "completion_len": []}
        examples = []
        B = 16
        for start in range(0, len(ds), B):
            batch = ds[start:start + B]
            idx = list(range(start, min(start + B, len(ds))))
            cols = tokenize_offline_grpo_vlm_rows(
                batch, idx, processing_class=proc, max_prompt_length=None, max_completion_length=None,
                advantage_method=method, best_completion_emphasis=0.0, eos_token_ids=frozenset({eos}),
                drop_degenerate_groups=True)
            by_group = {}
            for g, adv, p, c, text in zip(cols["group_id"], cols["advantage"], cols["prompt_input_ids"],
                                          cols["completion_input_ids"], cols["prompt_text"]):
                by_group.setdefault(g, []).append(adv)
                stats["completion_len"].append(len(c))
                if c[-1] != eos:
                    stats["no_stop_at_end"] += 1
                if len(by_group[g]) == 1:
                    stats["prompt_len"].append(len(p))
                    stats["effort07"] += text.count("Thinking effort level: 0.7") == 1
                    stats["effort09"] += "Thinking effort level: 0.9" in text
            for g, advs in by_group.items():
                stats["kept_groups"] += 1
                if any(abs(a - b) > 1e-9 for a, b in zip(advs, ours[g], strict=True)):
                    stats["adv_mismatch"] += 1
            # Text equality with the shipped template at effort "medium", every completion of every group.
            for pos, i in enumerate(idx):
                history, _ = build_vlm_history(batch["prompt"][pos], batch["images"][pos])
                comps = [("completions", c) for c in batch["completions"][pos]]
                p_ours, c_ours = render_prompt_completions(partial(render_vlm_text, proc), history, comps)
                p_ship, c_ship = render_prompt_completions(
                    partial(render_vlm_text, shipped, reasoning_effort="medium"), history, comps)
                if p_ours != p_ship or c_ours != c_ship:
                    stats["text_mismatch"] += 1
                if i == 0:
                    examples.append({"prompt_tail": p_ours[-600:], "prompt_head": p_ours[:300],
                                     "completion": c_ours[0][:1500], "completion_tail": c_ours[0][-200:]})
        pl, cl = sorted(stats.pop("prompt_len")), sorted(stats.pop("completion_len"))
        q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
        stats["prompt_tokens"] = {"min": pl[0], "median": q(pl, .5), "p99": q(pl, .99), "max": pl[-1]}
        stats["completion_tokens"] = {"min": cl[0], "median": q(cl, .5), "p99": q(cl, .99), "max": cl[-1]}
        out["stats"], out["examples"] = stats, examples
    except Exception:
        out["error"] = traceback.format_exc()[-4000:]
    return out


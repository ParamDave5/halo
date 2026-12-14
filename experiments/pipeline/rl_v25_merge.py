"""Merge the attention LoRA adapter into the native model weights."""
NAMES = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "relative_position_bias": "wr_du", "o_proj": "wo_ud"}


def header(path):
    import json
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def native_name(adapter_key):
    # base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight
    parts = adapter_key.split(".")
    layer, proj = parts[parts.index("layers") + 1], parts[parts.index("self_attn") + 1]
    return f"model.llm.layers.{layer}.attn.{NAMES[proj]}.weight"


def merge_native(adapter, out, src, check=""):
    import json
    import os
    import shutil
    import time

    import torch
    from safetensors import safe_open

    t0 = time.time()
    # src (Dec 11): merge onto another native checkpoint instead of the base snapshot, e.g. the RL adapter, which
    # was trained on top of the merged epoch-2 weights (pm_sft/run2/sft/checkpoint-432_merged_native)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):   # snapshot files are links into the cache: copy the real files
        if os.path.isfile(os.path.join(src, f)) and f != "merge_done.json":   # never inherit the source's done marker
            shutil.copyfile(os.path.realpath(os.path.join(src, f)), os.path.join(out, f))
    cfg = json.load(open(f"{adapter}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    weights = f"{out}/model-00001-of-00001.safetensors"
    meta, data_start = header(weights)
    deltas = {}
    with safe_open(f"{adapter}/adapter_model.safetensors", "pt") as a:
        for k in a.keys():
            if ".lora_A." in k:
                lora_a, lora_b = a.get_tensor(k).float(), a.get_tensor(k.replace(".lora_A.", ".lora_B.")).float()
                deltas[native_name(k)] = scale * (lora_b @ lora_a)
    with open(weights, "r+b") as f:
        for name, delta in deltas.items():
            m = meta[name]
            if m["dtype"] != "BF16" or list(delta.shape) != m["shape"]:
                raise RuntimeError(f"{name}: base {m['dtype']} {m['shape']}, delta {list(delta.shape)}")
            begin, end = m["data_offsets"]
            f.seek(data_start + begin)
            w = torch.frombuffer(bytearray(f.read(end - begin)), dtype=torch.bfloat16).reshape(m["shape"])
            new = (w.float() + delta).to(torch.bfloat16)
            f.seek(data_start + begin)
            f.write(new.contiguous().view(torch.uint8).numpy().tobytes())
    res = {"adapter": adapter, "modules": len(deltas), "scale": scale, "minutes": round((time.time() - t0) / 60, 1)}
    if check:   # compare with the transformers merge: same weights expected, up to bfloat16 rounding
        idx = json.load(open(f"{check}/model.safetensors.index.json"))["weight_map"]
        diffs = {}
        with safe_open(weights, "pt") as nat:
            for layer, proj in [(0, "q_proj"), (5, "o_proj"), (11, "relative_position_bias"), (23, "v_proj")]:
                hf_key = f"model.llm.layers.{layer}.attn.{NAMES[proj]}.weight"   # transformers saves native names
                with safe_open(f"{check}/{idx[hf_key]}", "pt") as hf:
                    ref = hf.get_tensor(hf_key).float()
                ours = nat.get_tensor(f"model.llm.layers.{layer}.attn.{NAMES[proj]}.weight").float()
                diffs[f"{layer}.{proj}"] = {"max_abs_diff": float((ours - ref).abs().max()),
                                            "delta_max": float(deltas[f"model.llm.layers.{layer}.attn.{NAMES[proj]}.weight"].abs().max())}
        res["check"] = diffs
    open(f"{out}/merge_done.json", "w").write(json.dumps(res, indent=1))   # written last: the merge is complete
    return res

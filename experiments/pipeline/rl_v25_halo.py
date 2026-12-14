"""Compatibility changes for the Halo 1.3.1 v25 training entry point."""
import ast
import os
from pathlib import Path

ADVANTAGES = "halo/trainers/grpo/objective/advantages.py"
CONFIG = "halo/configs/grpo_offline.py"
OFFLINE = "scripts/training/grpo/offline.py"


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Halo source has changed: expected one occurrence of {before!r}")
    return text.replace(before, after, 1)


def patch_mean(root):
    adv_path, config_path = root / ADVANTAGES, root / CONFIG
    adv, config = adv_path.read_text(), config_path.read_text()
    if '"mean": _mean,' not in adv:
        declaration = "GROUP_ADVANTAGE_METHODS: dict[str, Callable[[np.ndarray], np.ndarray]] = {"
        adv = replace_once(adv, declaration,
                           "def _mean(rewards: np.ndarray) -> np.ndarray:\n"
                           "    return rewards - np.mean(rewards)\n\n\n"
                           + declaration + '\n    "mean": _mean,')
    if '"robust", "mean"]' not in config:
        config = replace_once(config, 'Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"]',
                              'Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust", "mean"]')
    compile(adv, str(adv_path), "exec")
    compile(config, str(config_path), "exec")
    adv_path.write_text(adv)
    config_path.write_text(config)


def warm_start_script(source):
    """Load policy adapter weights after trainer initialization and before training."""
    assignments = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == "OfflineGRPOTrainer"
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    ]
    if len(assignments) != 1:
        raise ValueError("Could not identify the Halo OfflineGRPOTrainer constructor")
    node = assignments[0]
    lines = source.splitlines(keepends=True)
    indent = " " * node.col_offset
    lines[node.end_lineno:node.end_lineno] = [
        f"{indent}from rl_v25_halo import load_policy_adapter\n",
        f"{indent}load_policy_adapter({node.targets[0].id})\n",
    ]
    patched = "".join(lines)
    compile(patched, OFFLINE, "exec")
    return patched


def load_policy_adapter(trainer):
    """Warm start the fresh LoRA slot while the epoch-2 base remains the KL reference."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    model = trainer.accelerator.unwrap_model(trainer.model)
    if not isinstance(model, PeftModel) or model.active_adapters != ["default"]:
        raise ValueError("Expected a fresh PEFT policy with its default adapter active")
    weights = load_peft_weights(os.environ["RL_V25_POLICY_ADAPTER"], device="cpu")
    set_peft_model_state_dict(model, weights, adapter_name="default")
    restored = get_peft_model_state_dict(model, adapter_name="default")
    if restored.keys() != weights.keys() or any(
        not torch.equal(tensor.detach().cpu(), weights[key].to(tensor.dtype))
        for key, tensor in restored.items()
    ):
        raise ValueError("Prior LoRA weights did not load into the policy exactly")


def prepare(root, adapter=""):
    patch_mean(root)
    script = root / OFFLINE
    if adapter:
        if not (Path(adapter) / "adapter_config.json").is_file():
            raise ValueError(f"Prior adapter is missing at {adapter}")
        patched = script.with_name("offline_v25.py")
        patched.write_text(warm_start_script(script.read_text()))
        return patched
    return script

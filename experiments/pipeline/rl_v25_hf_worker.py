"""Run rollout, scoring or dev evaluation inside a Hugging Face Job."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

BUCKET = Path("/v25")
EXPERIMENT = "outcome-detail-hf"


def write_json(path, data):
    if path.is_relative_to(BUCKET):
        # Readers use completed Jobs as the publication boundary for bucket objects.
        path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        temp = path.with_name(f".{path.name}.tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n")
        temp.replace(path)


def generate(action, round_no, checkpoint, out, questions, *, rollout_samples=8):
    from rl_v25_generate import generate_rows, validate_generation
    from rl_v25_merge import merge_native
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory(prefix="rl_v25_") as temp:
        scratch = Path(temp)
        model = scratch / "model"
        print(f"Preparing native model for {action} in round {round_no}", flush=True)
        if checkpoint:
            adapter = BUCKET / "runs" / EXPERIMENT / checkpoint
            base = BUCKET / "epoch2"
            if EXPERIMENT == "frame-ab-v1-v28" and checkpoint.startswith("round1/"):
                parent = BUCKET / "runs" / EXPERIMENT / "round0"
                sft = json.loads((parent / "sft.json").read_text())["checkpoint"]
                merge_native(str(parent / sft), str(scratch / "refined"), str(base))
                base = scratch / "refined"
            merge_native(str(adapter), str(model), str(base))
        else:
            shutil.copytree(BUCKET / "epoch2", model)
        print("Native model ready on job disk. Starting vLLM.", flush=True)
        samples = rollout_samples if action == "rollout" else 3
        local_questions = scratch / questions.name
        shutil.copyfile(questions, local_questions)
        log = scratch / "server.log"
        try:
            result = generate_rows(action, checkpoint, [str(model)], str(local_questions),
                                   samples, 0.7, log, progress=True)
        finally:
            if log.is_file():
                shutil.copyfile(log, out / f"{action}_server.log")
        if "error" in result:
            raise RuntimeError(result["error"])
        local_result = scratch / f"{action}.json"
        write_json(local_result, result)
        validate_generation(local_result, pq.read_table(local_questions).to_pylist(), samples, checkpoint)
        write_json(out / f"{action}.json", result)
        if action == "dev" and round_no:
            report_dev(out, round_no)


def report_dev(out, round_no):
    from score_rl_eval import dev_report

    history = out.parent / f"round{round_no - 1}" / "dev_scores.json"
    previous = json.loads(history.read_text()) if round_no > 1 else None
    report = dev_report(out.parent / "round0/dev.json", out / "dev.json", "point", previous)
    write_json(out / "dev_scores.json", report)


def score(out, inputs, checkpoint):
    import pyarrow.parquet as pq

    from rl_v25_judge import judge
    from rl_v25_split_smoke import build_selected, make_groups
    from build_grpo_dataset import sha256

    questions = inputs / "questions.parquet"
    rollout = out / "rollout.json"
    flags = out / "judge_flags.json"
    if not flags.is_file():
        result = judge(str(rollout), str(questions), progress=True, cache_dir=out / "judge_cache")
        write_json(out / "judge_usage.json", result["usage"])
        write_json(flags, result["flags"])

    verified = json.loads((inputs / "verified_references.json").read_text())
    if verified["questions_sha256"] != sha256(questions):
        raise ValueError("Verified references belong to a different prompt file")
    checked = set(verified["ids"])
    candidates = make_groups(rollout, {r["id"]: r for r in pq.read_table(questions).to_pylist()}, flags,
                             model=checkpoint, reference_check=lambda row, _: row["id"] in checked)
    with tempfile.TemporaryDirectory(prefix="rl_v25_score_") as temp:
        build = Path(temp)
        build_selected(build, candidates, [(rollout, questions, flags)],
                       require_anchor=False, solver_python=sys.executable)
        for name in ("grpo_train.parquet", "manifest.json"):
            shutil.copyfile(build / "build" / name, inputs / name)
        write_json(out / "balance.json", json.loads((build / "balance.json").read_text()))


def main(action, round_no, checkpoint):
    location = Path(EXPERIMENT) / f"round{round_no}"
    out = BUCKET / "runs" / location
    inputs = BUCKET / "inputs" / location
    out.mkdir(parents=True, exist_ok=True)
    if action == "score":
        score(out, inputs, checkpoint)
    elif action == "dev-report":
        report_dev(out, round_no)
    else:
        questions = inputs / "questions.parquet" if action == "rollout" else BUCKET / "inputs" / EXPERIMENT / "dev.parquet"
        generate(action, round_no, checkpoint, out, questions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rollout", "score", "dev", "dev-report"))
    parser.add_argument("round", type=int)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    main(args.action, args.round, args.checkpoint)

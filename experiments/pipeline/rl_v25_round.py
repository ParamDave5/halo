"""Run one explicitly selected v25 stage. Run with --help for the stage options."""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_grpo_dataset import sha256
from rl_v25_balance import result_rows, score
from rl_v25_generate import validate_generation
from rl_v25_rounds import DATA, PER_ROUND, QUESTIONS, ROOT, load_pool, main as sample_rounds, replace_smoke, round_entry as describe_round
from score_rl_eval import V25_DEV_METRICS as METRICS, dev_report

EPOCH2 = "/mnt/ckpt/pm_sft/run2/sft/checkpoint-432_merged_native"
REMOTE_DATA = "/mnt/data/postmortem_sft/rl_v25"
DEV = DATA / "pilot/dev.parquet"
DEV_REMOTE = "/mnt/data/postmortem_sft/dev.parquet"
PAID = ("check-halo", "stage-hf-base", "generate", "judge", "stage-hf-inputs", "render", "train", "collect-hf", "merge", "eval")
STAGES = ("prepare", "replace-smoke", "prepare-weighted-smoke") + PAID + ("score", "build", "report", "select")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def question_rows(ids):
    wanted, rows = set(ids), {}
    for path in QUESTIONS:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    rows.setdefault(row["id"], row)
    return [rows[qid] for qid in ids]


def select_checkpoint(reports):
    eligible = [r for r in reports if r["eligible"]]
    if not eligible:
        return EPOCH2
    best = max(eligible, key=lambda r: (r["scores"]["success recall"]["RL"], -r["round"]))
    return best["checkpoint"]


def train_config(n, gpus, remote_questions_dir=None):
    config = yaml.safe_load((ROOT / "logs/rl_v24/rl.yaml").read_text())
    data_dir = remote_questions_dir or f"{REMOTE_DATA}/round{n}"
    config.update(dataset=[f"{data_dir}/grpo_train.parquet"],
                  advantage_method="mean", best_completion_emphasis=0.0,
                  learning_rate=5e-5, lr_scheduler_type="constant_with_warmup", warmup_steps=1,
                  gradient_accumulation_steps=64 // gpus, num_train_epochs=1,
                  eval_strategy="no", save_strategy="epoch", report_to="none",
                  output_dir=f"/mnt/ckpt/pm_rl/v25_round{n}/out")
    config.pop("save_steps", None)
    return config


def checkpoint_for(n, result_path, experiment=""):
    result = read_json(result_path)
    if result["exit"] or result["hung"]:
        raise ValueError(f"Round {n} did not finish training successfully")
    steps = [int(m[1]) for path in result["checkpoints"] if (m := re.fullmatch(r"checkpoint-(\d+)", path))]
    if not steps or not 1 <= max(steps) <= 6:
        raise ValueError(f"Round {n} has no valid final checkpoint for its one-epoch run")
    job_dir = f"v25_outcome_detail_round{n}" if experiment else f"v25_round{n}"
    return f"/mnt/ckpt/pm_rl/{job_dir}/out/checkpoint-{max(steps)}", max(steps)


def update_results(path, n, balance, updates, dev, cost, weighted=False, experiment=""):
    if dev:
        verdict = "stop" if dev["drift"] else ("eligible" if dev["eligible"] else "ineligible")
        deltas = ", ".join(f"{key} {dev['scores'][key]['change']:+.2f}" for key in METRICS)
    else:
        verdict, deltas = "stop", "pending"
    label = ("1 (weighted smoke)" if weighted else "1 (smoke)") if n == 1 else str(n)
    if experiment == "outcome-detail":
        label = "1 (outcome/detail smoke)"
    status = "blocked" if balance["blocked"] else "pass"
    prompts = str(balance["questions"]) if experiment else "48 (24/24)"
    answers = balance.get("answers", PER_ROUND * 8)
    row = (f"| {label} | {prompts} | {answers} | {status} | {balance['kept']} | "
           f"{updates} | {deltas} | {verdict} | {cost} |")
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {label} |"):
            lines[i] = row
            break
    else:
        raise ValueError(f"Missing results row for round {n}")
    path.write_text("\n".join(lines) + "\n")


def results_path(round_no):
    name = "RL_v25_Smoke_Results.md" if round_no == 1 else "RL_v25_Results.md"
    return ROOT / "docs" / name


def approved_run(args, stage, *command, env=None):
    print(shlex.join([str(x) for x in command]), flush=True)
    if not args.approved:
        raise ValueError(f"{stage} requires explicit approval for this stage before using --approved")
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def main(args):
    n, stage = args.round, args.go
    work = args.work_dir.resolve()
    out = work / f"round{n}"
    sample_file = work / "rounds.json"
    modal = str(ROOT / ".venv/bin/modal")
    modal_run = ("env", "-u", "PYTHONPATH", "-u", "VIRTUAL_ENV", modal, "run")
    if stage == "select":
        if not args.dev_rule:
            raise ValueError("Provide the approved --dev-rule")
        reports = [read_json(work / f"round{i}/dev_scores.json") for i in range(1, n + 1)
                   if (work / f"round{i}/dev_scores.json").exists()]
        if any(r["rule"] != args.dev_rule for r in reports):
            raise ValueError("Every round must be evaluated with the same dev rule")
        print(select_checkpoint(reports))
        return
    if stage == "stage-hf-base":
        if n != 1:
            raise ValueError("Stage the shared HF checkpoint as part of round 1")
        work.mkdir(parents=True, exist_ok=True)
        approved_run(args, stage, *modal_run, "pm_rl_v25_hf.py", "--action", "base",
                     "--account", args.hf_account, "--out", str(work / "hf_base.json"))
        return
    if stage == "check-halo":
        if n != 1:
            raise ValueError("Run the Halo preflight as part of round 1")
        work.mkdir(parents=True, exist_ok=True)
        approved_run(args, stage, *modal_run, "pm_halo_check4.py", "--out", str(work / "halo_check.json"))
        return
    previous = None
    if n > 1 and stage != "prepare":
        smoke = read_json(work / "round1/dev_scores.json")
        previous = read_json(work / f"round{n - 1}/dev_scores.json")
        if not args.smoke_reviewed or smoke["drift"] or previous["drift"]:
            raise ValueError("Proceed only after smoke review and passing the drift checks")
    if stage == "prepare-weighted-smoke":
        if n != 1 or work.exists():
            raise ValueError("Prepare the weighted smoke as round 1 in a new --work-dir")
        source = ROOT / "logs/rl_v25/run"
        archived = source / "smoke_attempts/attempt1"
        generation_tag = "_v25_r1"
        generation_name = f"pm_eval_rollouts{generation_tag}.json"
        if (read_json(archived / "judge_usage.json")["calls"] != PER_ROUND * 8
                or not read_json(archived / "balance.json")["report"]["blocked"]):
            raise ValueError("Expected the original fully judged smoke that stopped before training")
        plan = read_json(source / "rounds.json")
        ids = {g["id"] for g in read_json(archived / "balance.json")["groups"]}
        prompts = [p for p in load_pool() if p["id"] in ids]
        if len(prompts) != PER_ROUND:
            raise ValueError("The original smoke must contain 48 frozen training prompts")
        retired = set(plan.get("retired_questions", [])) | set(plan["rounds"][0]["questions"])
        plan["retired_questions"] = sorted(retired - ids)
        smoke = describe_round(1, prompts)
        smoke.update(upload_dir="weighted", generation_tag=generation_tag)
        plan["rounds"][0] = smoke
        plan["group_weighting"] = True
        out.mkdir(parents=True)
        for name in ("questions.parquet", generation_name, "judge_flags.json", "judge_usage.json"):
            shutil.copyfile(archived / name, out / name)
        shutil.copyfile(source / "halo_check.json", work / "halo_check.json")
        write_json(sample_file, plan)
        return
    if stage == "replace-smoke":
        if n != 1 or not read_json(out / "balance.json")["report"]["blocked"] or (out / "train_result.json").exists():
            raise ValueError("A replacement requires a smoke that stopped at balance before training")
        old_plan = read_json(sample_file)
        attempt = old_plan["rounds"][0].get("attempt", 1)
        archive = work / "smoke_attempts" / f"attempt{attempt}"
        if archive.exists():
            raise ValueError(f"Smoke archive already exists at {archive}")
        plan = replace_smoke(old_plan, load_pool())
        archive.parent.mkdir(parents=True, exist_ok=True)
        out.rename(archive)
        write_json(sample_file, plan)
        stage = "prepare"
    if stage == "prepare" and not sample_file.exists():
        sample_rounds(sample_file)
    plan = read_json(sample_file)
    experiment = plan.get("experiment", "")
    if experiment and (experiment != "outcome-detail" or n != 1 or
                       stage not in {"render", "stage-hf-inputs", "train", "collect-hf", "merge", "eval", "report"}):
        raise ValueError("Only smoke stages are enabled for the outcome/detail batch")
    hf_experiment = ("--experiment", experiment) if experiment else ()
    round_entry = plan["rounds"][n - 1]
    attempt = round_entry.get("attempt", 1)
    remote_dir = f"{REMOTE_DATA}/round{n}"
    if experiment:
        remote_dir += f"/{experiment}"
    elif round_entry.get("upload_dir") == "weighted":
        remote_dir += "/weighted"
    elif attempt > 1:
        remote_dir += f"/attempt{attempt}"
    if stage == "prepare":
        ids = round_entry["questions"]
        if len(set(ids)) != PER_ROUND:
            raise ValueError("Expected 48 distinct questions")
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(question_rows(ids)), out / "questions.parquet")
        print(f"Questions: {out / 'questions.parquet'}")
        print(f"With upload approval, put on inkling3d-data at {remote_dir.removeprefix('/mnt/data')}/questions.parquet")
        return
    questions = out / "questions.parquet"
    adapter = previous["checkpoint"] if previous else ""
    current = adapter + "_merged_native" if adapter else EPOCH2
    tag = f"_v25_r{n}"
    if attempt > 1:
        tag += f"_attempt{attempt}"
    generation_tag = round_entry.get("generation_tag", tag)
    generated = out / f"pm_eval_rollouts{generation_tag}.json"
    if round_entry.get("upload_dir") == "weighted":
        tag += "_weighted"
    if experiment:
        tag += "_outcome_detail"
    flags = out / "judge_flags.json"
    if stage == "generate":
        if not questions.is_file():
            raise ValueError("Prepare the round first")
        if generated.exists():
            raise ValueError(f"Generation results already exist at {generated}")
        approved_run(args, stage, *modal_run, "pm_eval.py", "--native", "--models", f"rollouts={current}",
                     "--sets", f"{remote_dir}/questions.parquet", "--samples", "8",
                     "--temperature", "0.7", "--tag", tag, "--out-dir", str(out), "--timeout-minutes", "15")
        return
    if stage == "render":
        build = out / "build"
        approved_run(args, stage, *modal_run, "rl_render_check.py", "--method", "mean",
                     "--parquet", str(build / "grpo_train.parquet"), "--remote-path",
                     f"{remote_dir}/grpo_train.parquet", "--out", str(out / "render_check.json"))
        return
    if not experiment and stage in ("judge", "score", "build", "stage-hf-inputs", "train"):
        validate_generation(generated, pq.read_table(questions).to_pylist(), 8, current)
        if not args.judge:
            raise ValueError("Provide the approved --judge scripted or --judge external")
    if stage == "judge":
        if args.judge == "scripted":
            print("Scripted grounding and consistency are computed during scoring.")
        else:
            approved_run(args, stage, *modal_run, "pm_judge_v25.py",
                         "--results", f"{remote_dir}/{generated.name}",
                         "--questions", f"{remote_dir}/questions.parquet",
                         "--out", str(flags))
        return
    if not experiment and stage in ("score", "build", "stage-hf-inputs", "train"):
        flag_file = flags if args.judge == "external" else None
        inputs = {"answers": sha256(generated), "questions": sha256(questions),
                  "judge": sha256(flags) if flag_file else "scripted",
                  "reward": sha256(ROOT / "pipeline/deterministic_reward.py"),
                  "balance": sha256(ROOT / "pipeline/rl_v25_balance.py")}
        weights_file = out / "weights.json" if plan.get("group_weighting") else None
        score_path = out / "balance.json"
        manifest_path = out / "build/manifest.json"
        if stage == "score":
            report = score(generated, score_path, flag_file, weights_file)
            if weights_file:
                inputs["weights"] = sha256(weights_file)
            write_json(out / "scored_inputs.json", inputs)
            summary = {k: v for k, v in report.items() if k != "weighting"}
            if report.get("weighting"):
                summary["weighting"] = {k: v for k, v in report["weighting"].items() if k != "weights"}
            print(json.dumps(summary, indent=2))
            return int(report["blocked"])
        if weights_file:
            inputs["weights"] = sha256(weights_file)
        if read_json(out / "scored_inputs.json") != inputs:
            raise ValueError("Scoring inputs have changed. Score the round again")
        scored = read_json(score_path)
        report = scored["report"]
        if report["blocked"]:
            raise ValueError("The balance check blocked this round")
        env = os.environ.copy()
        env.pop("JUDGE_FLAGS", None)
        env.pop("RL_V25_GROUP_WEIGHTS", None)
        if weights_file:
            env["RL_V25_GROUP_WEIGHTS"] = str(weights_file)
        env.update(REWARD="v25", HOLDOUT="0")
        if flag_file:
            env["JUDGE_FLAGS"] = str(flag_file)
        if stage == "build":
            if manifest_path.parent.exists():
                raise ValueError(f"Build already exists at {manifest_path.parent}")
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                build = Path(tmp) / "build"
                subprocess.run([sys.executable, "-I", "pipeline/build_grpo_dataset.py", str(build),
                                f"{generated}:{questions}"], check=True, cwd=ROOT, env=env)
                manifest = read_json(build / "manifest.json")
                included = {g["id"]: (g["rewards"], g["advantages"]) for g in read_json(build / "groups.json")}
                expected = {g["id"]: (g["rewards"], g["advantages"]) for g in scored["groups"]
                            if g["advantages"] is not None}
                if included != expected:
                    raise ValueError("Dataset groups or rewards differ from the balance report")
                manifest["round_inputs"] = inputs
                write_json(build / "manifest.json", manifest)
                build.rename(manifest_path.parent)
            print(f"With upload approval, put {manifest_path.parent / 'grpo_train.parquet'} on inkling3d-data "
                  f"at {remote_dir.removeprefix('/mnt/data')}/grpo_train.parquet")
            return
    if stage in ("stage-hf-inputs", "train"):
        manifest_path = out / "build/manifest.json"
        manifest = read_json(manifest_path)
        report = read_json(out / "balance.json")["report"]
        parquet = out / "build/grpo_train.parquet"
        if report["blocked"] or sha256(parquet) != manifest["files"][parquet.name]["sha256"]:
            raise ValueError("A verified, balanced training parquet is required")
        if experiment and manifest.get("recipe") != experiment:
            raise ValueError("The dataset was built for another smoke")
        if not read_json(work / "halo_check.json")["warm_start_hook"]:
            raise ValueError("Run the approved Halo preflight before training")
        if not args.gpus or n > (5 if args.gpus == 4 else 3):
            raise ValueError("Provide the approved budget: --gpus 4 for five rounds or --gpus 8 for three")
        if ((not experiment and manifest["round_inputs"] != inputs)
                or manifest["files"]["grpo_train.parquet"]["groups"] != report["kept"]):
            raise ValueError("The dataset build does not match the scored round")
        if (experiment or plan.get("group_weighting")) and stage == "train":
            render = read_json(out / "render_check.json")
            stats = render.get("stats", {})
            if (render["method"] != "mean"
                    or render["parquet_sha256"] != manifest["files"]["grpo_train.parquet"]["sha256"]
                    or not stats or stats["kept_groups"] != report["kept"]
                    or stats["adv_mismatch"] or stats["text_mismatch"] or not render["processor_template_is_ours"]):
                raise ValueError("The dataset needs a passing Halo render check before training")
        base = read_json(work / "hf_base.json")
        if base["account"] != args.hf_account:
            raise ValueError("Use the same HF account that staged the shared checkpoint")
        config = out / "rl.yaml"
        config.write_text(yaml.safe_dump(train_config(n, args.gpus, remote_dir), sort_keys=False))
        receipt = out / "hf_inputs.json"
        signature = {"config": sha256(config), "manifest": sha256(manifest_path)}
        if stage == "stage-hf-inputs":
            approved_run(args, stage, *modal_run, "pm_rl_v25_hf.py", "--action", "inputs",
                         "--account", args.hf_account, "--round-no", str(n), "--config", str(config),
                         "--manifest", str(manifest_path), "--out", str(receipt), *hf_experiment)
            write_json(receipt, {**read_json(receipt), **signature})
            return
        staged = read_json(receipt)
        if staged["bucket"] != base["bucket"] or any(staged[key] != value for key, value in signature.items()):
            raise ValueError("Restage the HF inputs for this configuration and manifest")
        job = out / "hf_job.json"
        if job.exists():
            raise ValueError(f"This round already has an HF Job recorded at {job}")
        prior_step = adapter.rsplit("-", 1)[-1] if adapter else "0"
        approved_run(args, stage, *modal_run, "pm_rl_v25_hf.py", "--action", "train",
                     "--account", args.hf_account, "--round-no", str(n), "--gpus", str(args.gpus),
                     "--prior", prior_step, "--out", str(job), *hf_experiment)
        return
    if stage == "collect-hf":
        job = read_json(out / "hf_job.json")
        approved_run(args, stage, *modal_run, "pm_rl_v25_hf.py", "--action", "collect",
                     "--account", job["account"], "--round-no", str(n), "--job-id", job["job_id"],
                     "--out", str(out / "train_result.json"), *hf_experiment)
        return
    if stage == "report":
        cost = args.cost or "pending"
        if any(c in cost for c in "|\r\n"):
            raise ValueError("Cost must fit in one Markdown table cell")
        balance = read_json(out / "balance.json")["report"]
        if balance["blocked"]:
            update_results(results_path(n), n, balance, 0, None, cost, plan.get("group_weighting", False), experiment)
            return 1
    checkpoint, updates = checkpoint_for(n, out / "train_result.json", experiment)
    merged = checkpoint + "_merged_native"
    if stage == "merge":
        approved_run(args, stage, *modal_run, "native_merge.py", "--adapter", checkpoint, "--out", merged,
                     "--src", EPOCH2, "--wait")
        return
    tag += "dev"
    baseline, candidate = (out / f"pm_eval_{label}{tag}.json" for label in ("ep2", "rl"))
    if stage == "eval":
        if baseline.exists() or candidate.exists():
            raise ValueError("Dev results already exist for this round")
        approved_run(args, stage, *modal_run, "pm_eval.py", "--native", "--models", f"ep2={EPOCH2},rl={merged}",
                     "--sets", DEV_REMOTE, "--samples", "3", "--temperature", "0.7", "--tag", tag, "--out-dir", str(out),
                     "--timeout-minutes", "20")
        return
    if not args.dev_rule:
        raise ValueError("Provide the approved --dev-rule")
    if previous and previous["rule"] != args.dev_rule:
        raise ValueError("Use the same dev rule across all rounds")
    dev_questions = pq.read_table(DEV, columns=["id", "answer", "messages"]).to_pylist()
    validate_generation(baseline, dev_questions, 3, EPOCH2)
    validate_generation(candidate, dev_questions, 3, merged)
    dev = dev_report(baseline, candidate, args.dev_rule, previous)
    dev.update(round=n, checkpoint=checkpoint)
    update_results(results_path(n), n, balance, updates, dev, cost, plan.get("group_weighting", False), experiment)
    write_json(out / "dev_scores.json", dev)
    print(json.dumps(dev, indent=2))
    return int(bool(dev["drift"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=range(1, 6))
    parser.add_argument("--go", choices=STAGES, default="prepare")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "logs/rl_v25/run")
    parser.add_argument("--approved", action="store_true", help="The team approved this specific paid stage")
    parser.add_argument("--smoke-reviewed", action="store_true", help="The team cleared the round 1 smoke")
    parser.add_argument("--judge", choices=("scripted", "external"), default="external")
    parser.add_argument("--gpus", type=int, choices=(4, 8), default=4)
    parser.add_argument("--hf-account", choices=("param", "aditya"), default="param")
    parser.add_argument("--dev-rule", choices=("point", "interval"), default="point")
    parser.add_argument("--cost", help="Recorded actual cost for the round")
    try:
        sys.exit(main(parser.parse_args()))
    except (ValueError, FileNotFoundError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))

"""Compare saved HF dev answers to epoch 2. Read-only, no judge calls."""
from pathlib import Path

from deterministic_reward import parse
from score_rl_eval import paired, per_answer, result_rows


def metrics(path):
    rows = {}
    for row in result_rows(path):
        gold = parse(row["answer"], "vif")
        if gold["outcome"] != "Failed":
            continue
        answers = row["samples"]
        if len(answers) != 3:
            raise ValueError(f"Expected three samples for {row['id']}")
        scores = {"fully right on failures": 0}
        for answer in answers:
            right = per_answer(row, answer, v25=True)["right"]
            scores["fully right on failures"] += right / len(answers)
            if gold["image"] is None:
                continue
            image = parse(answer["output"], "vif")["image"]
            near = image is not None and abs(image - gold["image"]) <= 1
            for key, value in (("exact frame", image == gold["image"]), ("within one frame", near),
                               ("fully right and within one frame", right * near)):
                scores[key] = scores.get(key, 0) + value / len(answers)
        rows["dev|" + row["id"]] = scores
    return rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "logs/rl_v25/outcome_detail_hf"
    baseline = metrics(root / "round0/dev.json")
    for folder in sorted(root.glob("round[1-5]")):
        if not (folder / "dev_scores.json").exists():
            continue
        candidate = metrics(folder / "dev.json")
        if baseline.keys() != candidate.keys():
            raise ValueError(f"Unmatched dev IDs in {folder}")
        for metric in sorted(set().union(*baseline.values())):
            print(folder.name, metric, paired(baseline, candidate, metric))

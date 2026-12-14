"""Find the largest unweighted outcome/detail smoke batch that clears both balance checks."""
import json
import sys


def choose(groups, require_anchor=True, detail_target=None):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = len(groups)
    if not n:
        raise ValueError("No informative outcome or detail groups")
    raw = np.asarray([g["totals"] for g in groups]).T
    normalized = raw * np.asarray([8 / g["size"] for g in groups])
    rows, lower, upper = [], [], []
    matrices = [raw, normalized]
    if any("paired_totals" in g for g in groups):
        paired = np.asarray([g["paired_totals"] for g in groups]).T
        matrices.extend([paired, paired * np.asarray([8 / g["size"] for g in groups])])
    for totals in matrices:
        for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)):
            for a, b in ((i, j), (j, i)):
                rows.append(totals[a] - 2 * totals[b])
                lower.append(-np.inf)
                upper.append(0)
    predicates = [
        lambda g: g["kind"] == "outcome" and g["gold"] == "Successful",
        lambda g: g["kind"] == "outcome" and g["gold"] == "Failed",
        lambda g: g["kind"] == "detail",
    ]
    if require_anchor:
        predicates.append(lambda g: g["anchor"])
    for predicate in predicates:
        rows.append([int(predicate(g)) for g in groups])
        lower.append(1)
        upper.append(np.inf)
    for episode in sorted({g["episode"] for g in groups}):
        rows.append([int(episode == g["episode"]) for g in groups])
        lower.append(0)
        upper.append(1)
    rows.append([1] * n)
    lower.append(1)
    upper.append(48)
    # First maximize the number of prompts, then the number of retained completions.
    objective = [-1 - g["size"] / (n * 10) for g in groups]
    # In a paired frame pilot, prioritize informative labeled examples in both arms.
    if len(matrices) > 2:
        objective = [c - 50 * int(g["frame_signal"]) for c, g in zip(objective, groups)]
    if detail_target is not None:
        rows.append([int(g["kind"]=="detail") for g in groups])
        lower.append(1)
        upper.append(detail_target)
        objective = [-100 - int(g["kind"]=="detail") - g["priority"]/100 for g in groups]
    result = milp(objective, integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(np.asarray(rows), lower, upper))
    if not result.success:
        raise ValueError(f"No balanced outcome/detail batch: {result.message}")
    return [i for i, value in enumerate(result.x) if value > 0.5]


if __name__ == "__main__":
    print(json.dumps(choose(json.load(sys.stdin), require_anchor="--optional-anchor" not in sys.argv)))

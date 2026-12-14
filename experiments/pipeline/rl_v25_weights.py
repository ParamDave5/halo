"""Solve the v25 prompt-weight problem from four advantage totals per group."""
import json
import sys


def solve(metrics):
    import numpy as np
    from scipy.optimize import linprog

    n = len(metrics)
    if not n:
        return None
    stats = np.asarray(metrics).T
    eye, zeros, ones = np.eye(n), np.zeros(n), np.ones(n)
    pairs = ((0, 1), (2, 3), (0, 2), (1, 3))
    for limit in (1.8, 2.0):
        constraints = np.asarray([stats[a] - limit * stats[b]
                                  for x, y in pairs for a, b in ((x, y), (y, x))])
        result = linprog(
            np.r_[zeros, ones],
            A_ub=np.vstack((np.c_[constraints, np.zeros_like(constraints)], np.c_[eye, -eye], np.c_[-eye, -eye])),
            b_ub=np.r_[np.zeros(len(constraints)), ones, -ones],
            A_eq=[np.r_[ones, zeros]], b_eq=[n],
            bounds=[(0.5, 2)] * n + [(0, None)] * n, method="highs",
        )
        if result.success:
            return {"target": limit, "weights": [float(x) for x in result.x[:n]]}
        if result.status != 2:
            raise RuntimeError(result.message)
    return None


if __name__ == "__main__":
    print(json.dumps(solve(json.load(sys.stdin))))

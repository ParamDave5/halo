"""Reward and minmax-advantage sign check of a GRPO training file (Dec 11). Local, free. Exit 1 if any non-1 reward
gets a non-negative advantage or any R = 1 gets anything but +1.

    python -I pipeline/rl_signs.py TRAIN.parquet OUT.json
"""
import collections
import json
import sys

def advantage_totals(groups):
    """Sum positive and negative advantage magnitudes by stated outcome."""
    totals = collections.defaultdict(lambda: [0.0, 0.0])
    for group in groups:
        if group["advantages"] is None:
            continue
        for outcome, advantage in zip(group["said"], group["advantages"], strict=True):
            totals[outcome][0] += max(advantage, 0.0)
            totals[outcome][1] += max(-advantage, 0.0)
    return totals


def main():
    import pyarrow.parquet as pq

    rows = pq.read_table(sys.argv[1], columns=["rewards"]).column("rewards").to_pylist()
    count, rng, bad = collections.Counter(), {}, 0
    for rs in rows:
        m = min(rs)
        for r in rs:
            a = 2 * (r - m) / (1 - m) - 1
            k = f"{round(r, 3):.1f}"
            count[k] += 1
            lo, hi = rng.get(k, (9, -9))
            rng[k] = (min(lo, a), max(hi, a))
            bad += (r == 1.0 and abs(a - 1) > 1e-9) or (r < 1.0 and a >= 0)
    out = {"groups": len(rows), "R counts": dict(sorted(count.items())), "advantage range by R": rng, "violations": bad}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(out))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

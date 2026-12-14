"""Score the rollout audit (Dec 11): epoch 2's 8 answers per practice question, at temperature 1.0, under rubric
v2.1 with minmax advantages. Local, free.

Reports, overall and by part (ViFailback seen in SFT; Guardian unseen, by robot and question type; true outcome):
the share of fully right answers (E), the reward spread, groups kept by the filter (at least one R = 1 and one
lower), all-right and no-right groups, advantage totals per group and the share of answers pushed down, correct
answers zeroed by the shape rules (with reasons), outcome errors in each direction, answer diversity, cut-offs and
reasoning length. Writes logs/rl_audit_report.json.

    python -I pipeline/score_rl_audit.py [logs/pm_eval_ep2_rl_audit.json]
"""
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deterministic_reward as D                                                  # noqa: E402


def part_of(row):
    if row["tag"] == "vif_episode":
        return "ViFailback (seen in SFT)"
    robot = "UR5" if ":ur5fail" in row["id"] else "BridgeData V2"
    return f"Guardian {robot} {row['tag'].replace('guardian_', '')} (unseen)"


def main(path="logs/pm_eval_ep2_rl_audit.json"):
    res = json.load(open(path))
    split = next(k for k, v in res.items() if isinstance(v, list))
    rows = [r for r in res[split] if "error" not in r]
    groups = []
    for r in rows:
        answers = [{"prompt": r["prompt"], "gold": r["answer"], "output": s["output"], "reasoning": s["reasoning"],
                    "finish_reason": s["finish_reason"], "n_frames": r["prompt"].count("<image>")} for s in r["samples"]]
        scored = [D.reward(a) for a in answers]
        rs = [s[0] for s in scored]
        adv = D.advantages(rs)
        ds = D.dataset(r["answer"])
        groups.append({"id": r["id"], "part": part_of(r), "true": D.parse(r["answer"], ds)["outcome"],
                       "rs": rs, "E": [s[1] for s in scored], "levels": [s[2] for s in scored],
                       "why": [s[3] for s in scored], "adv": adv, "answers": answers,
                       "said": [D.parse(a["output"], ds)["outcome"] for a in answers],
                       "distinct": len({(a["reasoning"], a["output"]) for a in answers})})

    def summary(gs):
        n_ans = sum(len(g["rs"]) for g in gs)
        kept = [g for g in gs if g["adv"]]
        right = [(g, i) for g in gs for i, e in enumerate(g["E"]) if e]
        zeroed = [(g, i) for g, i in right if g["why"][i]]
        wrong_pos = sum(a > 0 and r < 1 for g in kept for r, a in zip(g["rs"], g["adv"]))
        return {
            "questions": len(gs), "answers": n_ans,
            "E=1 share": round(sum(sum(g["E"]) for g in gs) / max(1, n_ans), 3),
            "R values": dict(sorted(Counter(round(r, 2) for g in gs for r in g["rs"]).items())),
            "groups kept": len(kept), "kept share": round(len(kept) / max(1, len(gs)), 3),
            "all 8 right (dropped)": sum(min(g["rs"]) == 1.0 for g in gs),
            "no fully right answer (dropped)": sum(max(g["rs"]) < 1.0 for g in gs),
            "E=1 answers zeroed by the shape rules": f"{len(zeroed)}/{len(right)}",
            "zeroed reasons": dict(Counter(w for g, i in zeroed for w in g["why"][i])),
            "all shape failures": dict(Counter(w for g in gs for ws in g["why"] for w in ws)),
            "wrong answers with positive advantage (must be 0)": wrong_pos,
            "advantage sum per kept group (median, min, max)": [
                round(st.median([sum(g["adv"]) for g in kept]), 2) if kept else None,
                round(min([sum(g["adv"]) for g in kept]), 2) if kept else None,
                round(max([sum(g["adv"]) for g in kept]), 2) if kept else None],
            "share of kept answers pushed down": round(sum(a < 0 for g in kept for a in g["adv"]) /
                                                       max(1, sum(len(g["adv"]) for g in kept)), 3),
            "said Failed on a success": sum(s == "Failed" for g in gs if g["true"] == "Successful" for s in g["said"]),
            "said Successful on a failure": sum(s == "Successful" for g in gs if g["true"] == "Failed" for s in g["said"]),
            "distinct answers per question (median)": st.median([g["distinct"] for g in gs]) if gs else None,
            "cut off": sum(a["finish_reason"] != "stop" for g in gs for a in g["answers"]),
            "reasoning chars (median)": st.median([len(a["reasoning"] or "") for g in gs for a in g["answers"]]) if gs else None,
        }

    report = {"all": summary(groups)}
    by = defaultdict(list)
    for g in groups:
        by[g["part"]].append(g)
        by[f"true outcome: {g['true']}"].append(g)
    report.update({k: summary(v) for k, v in sorted(by.items())})
    report["E=1 answers zeroed (all)"] = [{"id": g["id"], "why": g["why"][i], "reasoning": g["answers"][i]["reasoning"],
                                           "output": g["answers"][i]["output"]}
                                          for g in groups for i, e in enumerate(g["E"]) if e and g["why"][i]]
    Path(path.replace("pm_eval_ep2_", "").replace(".json", "_report.json")).write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        if k.startswith("E=1 answers zeroed (all)"):
            print(k, len(v))
        else:
            print(f"== {k}\n" + "\n".join(f"   {a}: {b}" for a, b in v.items()))


if __name__ == "__main__":
    main(*sys.argv[1:])

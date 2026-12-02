"""
Length-bias diagnostics for one or more judges.

For each judge directory (one judgments file per model) and model, reports:
  Score        the normal score
  LenAdj       score at equal length from the per-model linear fit (as in calculate_scores.py)
  Matched      score over only the queries where the two responses are within 25% of each other
               in length (0.8 <= candidate/baseline chars <= 1.25), with the number of queries
  Shorter      score over only the queries where the candidate is clearly shorter (< 0.8)
  Longer       score over only the queries where the candidate is clearly longer (> 1.25)

With --criteria_breakdown, it also splits criteria into those whose text asks for depth,
detail or completeness (by keyword, English and Chinese) and the rest, and reports each
group's share, every model's score on it and the length slope of each group, to show whether
the length effect lives in criteria that reward more content or appears everywhere.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

DEPTH = re.compile(
    r"depth|in-depth|detail|thorough|comprehensive|complete|completeness|rich|richness|elaborat|"
    r"extensive|exhaustive|substantive|substance|coverage|cover|breadth|full|"
    r"深入|深度|详细|详尽|详实|翔实|全面|丰富|充分|完整|完备|细致|具体",
    re.I,
)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def query_rows(path):
    """
    [(index, S_q, log2 length ratio or None, {criterion name: s_qc})], skipping invalid verdicts.
    """
    out = []
    for r in load(path):
        per = {}
        for name, js in r["judgments"].items():
            s = [j.get("candidate_score") for j in js]
            if any(x is None for x in s):
                continue
            per[name] = sum(s) / len(s)
        if not per:
            continue
        ratio = (np.log2(r["candidate_chars"] / r["baseline_chars"])
                 if r["candidate_chars"] > 0 and r["baseline_chars"] > 0 else None)
        out.append((r["index"], sum(per.values()) / len(per), ratio, per))
    return out


def fit(scores, ratios):
    scores, ratios = np.asarray(scores), np.asarray(ratios)
    if len(scores) < 3 or np.ptp(ratios) == 0:
        return float(np.mean(scores)), float("nan")
    b, a = np.polyfit(ratios, scores, 1)
    return float(a), float(b)


def fmt(values):
    return f"{100 * np.mean(values):5.1f} ({len(values):3d})" if len(values) else f"{'-':>5s} (  0)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("judge_dirs", nargs="+", help="name=directory pairs, e.g. claude=./judgments")
    p.add_argument("--criteria_breakdown", action="store_true")
    p.add_argument("--query_file", default="./benchmark_query/benchmark_all.jsonl")
    args = p.parse_args()

    lo, hi = np.log2(0.8), np.log2(1.25)
    for spec in args.judge_dirs:
        name, d = spec.split("=", 1)
        files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
        rows = {os.path.basename(f)[:-6]: query_rows(f) for f in files}
        models = sorted(rows, key=lambda m: -np.mean([r[1] for r in rows[m]]))
        print(f"=== judge: {name}  ({d})")
        print(f"{'model':24s} {'Score':>6s} {'LenAdj':>6s} {'Slope':>6s}   {'Matched (n)':>11s}  {'Shorter (n)':>11s}  {'Longer (n)':>11s}")
        for m in models:
            rs = rows[m]
            with_ratio = [(s, x) for _, s, x, _ in rs if x is not None]
            a, b = fit([s for s, _ in with_ratio], [x for _, x in with_ratio])
            matched = [s for s, x in with_ratio if lo <= x <= hi]
            shorter = [s for s, x in with_ratio if x < lo]
            longer = [s for s, x in with_ratio if x > hi]
            print(f"{m:24s} {100 * np.mean([r[1] for r in rs]):6.1f} {100 * a:6.1f} {100 * b:+6.1f}   "
                  f"{fmt(matched):>11s}  {fmt(shorter):>11s}  {fmt(longer):>11s}")
        print()

        if args.criteria_breakdown:
            texts = {}
            for q in load(args.query_file):
                for c in q["checklist"]:
                    texts[(q["index"], c["name"])] = c["name"] + " " + c.get("criteria_description", "")
            n_depth = sum(bool(DEPTH.search(t)) for t in texts.values())
            print(f"Criteria whose text asks for depth/detail/completeness: {n_depth}/{len(texts)} "
                  f"({100 * n_depth / len(texts):.1f}%)")
            print(f"{'model':24s} {'depth crit':>10s} {'slope':>6s}   {'other crit':>10s} {'slope':>6s}")
            for m in models:
                groups = {True: ([], []), False: ([], [])}
                for idx, _, x, per in rows[m]:
                    for cname, s in per.items():
                        is_depth = bool(DEPTH.search(texts.get((idx, cname), "")))
                        groups[is_depth][0].append(s)
                        groups[is_depth][1].append(x)
                out = f"{m:24s}"
                for key in (True, False):
                    s, x = groups[key]
                    pairs = [(si, xi) for si, xi in zip(s, x) if xi is not None]
                    _, slope = fit([si for si, _ in pairs], [xi for _, xi in pairs])
                    out += f" {100 * np.mean(s):10.1f} {100 * slope:+6.1f}  "
                print(out)
            print()


if __name__ == "__main__":
    main()

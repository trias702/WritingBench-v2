"""
Cross-check: scores recomputed without the criteria that reward more content by design.

Uses the criterion labels from classify_criteria.py. For every judge directory and model it
recomputes the score (100 x mean over queries of the mean over that query's remaining criteria)
on these criterion sets:
  all         every criterion (the normal Score)
  no_depth    without "open_depth" criteria (LLM label)
  other_only  without "open_depth" and "required_coverage" criteria (LLM label)
  no_depth_kw without criteria whose *name* matches the depth keywords (label-free check)
  depth_only  only the "open_depth" criteria, for contrast
Queries left with no criterion in a set drop out of that set. Each score has a 95% percentile
bootstrap interval over queries; no_depth also gets the length-adjusted score and length slope.
"""
import argparse
import glob
import json
import os

import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


SETS = {
    "all": lambda lab, kw: True,
    "no_depth": lambda lab, kw: lab != "open_depth",
    "other_only": lambda lab, kw: lab == "other",
    "no_depth_kw": lambda lab, kw: not kw,
    "depth_only": lambda lab, kw: lab == "open_depth",
}


def boot(values, rng, n=2000):
    values = np.asarray(values)
    m = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return 100 * np.quantile(m, 0.025), 100 * np.quantile(m, 0.975)


def length_fit(scores, ratios):
    b, a = np.polyfit(ratios, scores, 1)
    return 100 * a, 100 * b


def kendall(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("judge_dirs", nargs="+", help="name=directory pairs, e.g. claude=./judgments")
    p.add_argument("--labels", default="./analysis/criteria_labels.jsonl")
    args = p.parse_args()

    labels = {(r["index"], r["name"]): (r["label"], r["keyword"]) for r in load(args.labels)}
    counts = {}
    for lab, kw in labels.values():
        counts[lab] = counts.get(lab, 0) + 1
    total = len(labels)
    print("Criterion labels: " + ", ".join(f"{k} {v} ({100 * v / total:.1f}%)" for k, v in sorted(counts.items()))
          + f"; name keyword match {sum(kw for _, kw in labels.values())} ({100 * sum(kw for _, kw in labels.values()) / total:.1f}%)")
    agree = sum((lab == "open_depth") == kw for lab, kw in labels.values())
    print(f"LLM open_depth vs name keyword agree on {100 * agree / total:.1f}% of criteria\n")

    rng = np.random.default_rng(0)
    for spec in args.judge_dirs:
        name, d = spec.split("=", 1)
        print(f"=== judge: {name}")
        results = {}
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            model = os.path.basename(f)[:-6]
            per_set = {k: ([], []) for k in SETS}   # (query scores, log length ratios)
            for r in load(f):
                ratio = (np.log2(r["candidate_chars"] / r["baseline_chars"])
                         if r["candidate_chars"] > 0 and r["baseline_chars"] > 0 else None)
                crit = []
                for cname, js in r["judgments"].items():
                    s = [j.get("candidate_score") for j in js]
                    if any(x is None for x in s):
                        continue
                    lab, kw = labels.get((r["index"], cname), ("other", False))
                    crit.append((sum(s) / len(s), lab, kw))
                for k, keep in SETS.items():
                    kept = [s for s, lab, kw in crit if keep(lab, kw)]
                    if kept:
                        per_set[k][0].append(np.mean(kept))
                        per_set[k][1].append(ratio)
            results[model] = per_set

        models = sorted(results, key=lambda m: -np.mean(results[m]["all"][0]))
        print(f"{'model':24s} {'all':>6s} {'no_depth [95% CI]':>22s} {'n':>5s} {'other_only':>10s} {'no_depth_kw':>11s} {'depth_only':>10s}"
              f" {'LenAdj all':>10s} {'LenAdj no_depth':>15s} {'slope all':>9s} {'slope no_depth':>14s}")
        for m in models:
            rs = results[m]
            row = f"{m:24s} {100 * np.mean(rs['all'][0]):6.1f}"
            lo, hi = boot(rs["no_depth"][0], rng)
            row += f" {100 * np.mean(rs['no_depth'][0]):9.1f} [{lo:4.1f}–{hi:4.1f}] {len(rs['no_depth'][0]):5d}"
            row += f" {100 * np.mean(rs['other_only'][0]):10.1f} {100 * np.mean(rs['no_depth_kw'][0]):11.1f} {100 * np.mean(rs['depth_only'][0]):10.1f}"
            fits = []
            for k in ("all", "no_depth"):
                pairs = [(s, x) for s, x in zip(*rs[k]) if x is not None]
                fits.append(length_fit([s for s, _ in pairs], [x for _, x in pairs]))
            row += f" {fits[0][0]:10.1f} {fits[1][0]:15.1f} {fits[0][1]:+9.1f} {fits[1][1]:+14.1f}"
            print(row)
        base = [np.mean(results[m]["all"][0]) for m in models]
        for k in ("no_depth", "other_only", "no_depth_kw"):
            alt = [np.mean(results[m][k][0]) for m in models]
            order = [m for m, _ in sorted(zip(models, alt), key=lambda t: -t[1])]
            print(f"   ranking on {k:11s}: Kendall {kendall(base, alt):+.3f} vs all criteria"
                  + ("" if order == models else f"   order: {' > '.join(order)}"))
        print()


if __name__ == "__main__":
    main()

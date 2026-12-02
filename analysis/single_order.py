"""
What if each criterion were judged in only one order instead of both?

Every judgment file already holds both orders, so halving the judge calls can be simulated
exactly: for each (query, criterion) one of the two verdicts is kept at random, and the score is
recomputed. Repeating this over many random draws shows how far a single-order run could land
from the full two-order score.

Reports per model:
  Full            the normal two-order Score
  Single mean/sd  mean and standard deviation of the single-order Score over --draws draws
  Max dev         largest |single - full| seen over the draws
  CI width        95% bootstrap interval width (over queries) for the full score and for one
                  single-order draw, to show the extra noise
  A-only / B-only the score if the candidate were always shown first / always second, i.e. the
                  fixed-order alternative, where position bias does not cancel
and, over all models, how often a single-order draw reproduces the full ranking.
Judgments with no valid verdict are skipped, as in calculate_scores.py.
"""
import argparse
import glob
import json
import os

import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pairs_of(path):
    """
    Array of shape (queries, criteria_max, 2): [candidate_first, baseline_first] scores, NaN-padded.
    """
    rows = []
    for r in load(path):
        crit = []
        for js in r["judgments"].values():
            by = {j["order"]: j.get("candidate_score") for j in js}
            a, b = by.get("candidate_first"), by.get("baseline_first")
            if a is None or b is None:
                continue
            crit.append((a, b))
        if crit:
            rows.append(crit)
    width = max(len(c) for c in rows)
    out = np.full((len(rows), width, 2), np.nan)
    for i, c in enumerate(rows):
        out[i, :len(c)] = c
    return out


def score(per_query):
    return 100 * float(np.mean(per_query))


def ci_width(per_query, rng, n=2000):
    means = rng.choice(per_query, size=(n, len(per_query)), replace=True).mean(axis=1)
    return 100 * float(np.quantile(means, 0.975) - np.quantile(means, 0.025))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judgment_dir", default="./judgments")
    p.add_argument("--draws", type=int, default=500, help="Random single-order draws per model")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    files = sorted(glob.glob(os.path.join(args.judgment_dir, "*.jsonl")))
    data = {os.path.basename(f)[:-6]: pairs_of(f) for f in files}
    models = sorted(data, key=lambda m: -np.nanmean(np.nanmean(data[m], axis=2)))

    full = {m: np.nanmean(np.nanmean(data[m], axis=2), axis=1) for m in models}   # per-query, both orders
    draws = {m: [] for m in models}
    one_draw = {}
    for d in range(args.draws):
        for m in models:
            x = data[m]
            pick = rng.integers(0, 2, size=x.shape[:2])                           # 0 = A-first, 1 = B-first
            chosen = np.take_along_axis(x, pick[..., None], axis=2)[..., 0]
            per_query = np.nanmean(chosen, axis=1)
            draws[m].append(score(per_query))
            if d == 0:
                one_draw[m] = per_query

    print(f"{'model':24s} {'Full':>6s} {'Single mean':>11s} {'sd':>5s} {'Max dev':>7s} {'CI width full':>13s} {'CI width single':>15s} {'A-only':>7s} {'B-only':>7s}")
    for m in models:
        s = np.array(draws[m])
        f = score(full[m])
        a_only = score(np.nanmean(data[m][..., 0], axis=1))
        b_only = score(np.nanmean(data[m][..., 1], axis=1))
        print(f"{m:24s} {f:6.1f} {s.mean():11.1f} {s.std():5.2f} {np.max(np.abs(s - f)):7.2f} "
              f"{ci_width(full[m], rng):13.2f} {ci_width(one_draw[m], rng):15.2f} {a_only:7.1f} {b_only:7.1f}")

    full_order = sorted(models, key=lambda m: -score(full[m]))
    same = sum(sorted(models, key=lambda m: -draws[m][d]) == full_order for d in range(args.draws))
    print(f"\nRanking identical to the full two-order ranking in {same}/{args.draws} draws "
          f"({100 * same / args.draws:.1f}%)")
    flips = {}
    for d in range(args.draws):
        order = sorted(models, key=lambda m: -draws[m][d])
        for i in range(len(order) - 1):
            if full_order.index(order[i]) > full_order.index(order[i + 1]):
                key = f"{order[i + 1]} / {order[i]}"
                flips[key] = flips.get(key, 0) + 1
    for k, v in sorted(flips.items(), key=lambda t: -t[1]):
        print(f"   swapped {k}: {v} draws")


if __name__ == "__main__":
    main()

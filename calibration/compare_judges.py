"""
Compares candidate judges against the reference judge on the calibration sample.

For every model, the reference judgments (the full runs in --reference_dir) are restricted to the
queries in the sample, so both judges are scored on exactly the same (model, query) pairs.

Reports, per candidate judge:
  - each model's Score (100 x mean query score) under the reference and the candidate judge
  - rank agreement over models: Spearman rho and Kendall tau
  - score shift: mean absolute and maximum difference from the reference, in points
  - query-level agreement: Pearson r of the query scores S_q over all (model, query) pairs
  - criterion-level agreement: share of (model, query, criterion) items where both judges
    land on the same side (candidate win, tie, candidate loss)
  - the judge's own diagnostics: consistency across orders and position bias
"""
import argparse
import glob
import json
import os

import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def reduce(records, indices):
    """
    Per query: S_q and the per-criterion two-order scores, plus judge diagnostics.
    """
    query, crit, consistent, cand_first, base_first = {}, {}, [], [], []
    for r in records:
        if r["index"] not in indices:
            continue
        per = {}
        for name, js in r["judgments"].items():
            scores = [j["candidate_score"] for j in js]
            per[name] = sum(scores) / len(scores)
            consistent.append(len({np.sign(s - 0.5) for s in scores}) == 1)
            for j in js:
                (cand_first if j["order"] == "candidate_first" else base_first).append(j["candidate_score"])
        crit[r["index"]] = per
        query[r["index"]] = sum(per.values()) / len(per)
    return {
        "query": query,
        "crit": crit,
        "consistency": 100 * float(np.mean(consistent)),
        "position_bias": 100 * (np.mean(cand_first) - np.mean(base_first)) / 2,
    }


def ranks(x):
    x = np.asarray(x)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    # average ranks for ties
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def kendall(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s / (n * (n - 1) / 2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample_file", default="./calibration/sample_200.jsonl")
    p.add_argument("--reference_dir", default="./judgments", help="Reference judge's full runs, one file per model")
    p.add_argument("--candidate_root", default="./judgments/calibration", help="One subdirectory per candidate judge")
    args = p.parse_args()

    indices = {r["index"] for r in load(args.sample_file)}
    models = sorted(os.path.basename(f)[:-6] for f in glob.glob(os.path.join(args.reference_dir, "*.jsonl")))
    ref = {m: reduce(load(os.path.join(args.reference_dir, f"{m}.jsonl")), indices) for m in models}
    ref_full = {m: 100 * np.mean([s for s in reduce(load(os.path.join(args.reference_dir, f"{m}.jsonl")), {r["index"] for r in load(os.path.join(args.reference_dir, f"{m}.jsonl"))})["query"].values()]) for m in models}
    ref_score = {m: 100 * np.mean(list(ref[m]["query"].values())) for m in models}

    judges = sorted(d for d in os.listdir(args.candidate_root) if os.path.isdir(os.path.join(args.candidate_root, d)))
    cand = {}
    for jn in judges:
        cand[jn] = {}
        for m in models:
            path = os.path.join(args.candidate_root, jn, f"{m}.jsonl")
            if os.path.exists(path):
                cand[jn][m] = reduce(load(path), indices)

    # Per-model score table
    header = f"{'model':24s} {'ref(1000)':>9s} {'ref(200)':>9s}" + "".join(f" {jn[:18]:>18s}" for jn in judges)
    print(header)
    for m in sorted(models, key=lambda m: -ref_score[m]):
        row = f"{m:24s} {ref_full[m]:9.1f} {ref_score[m]:9.1f}"
        for jn in judges:
            c = cand[jn].get(m)
            row += f" {100 * np.mean(list(c['query'].values())):12.1f} ({len(c['query']):3d})" if c else f" {'-':>18s}"
        print(row)
    print(f"{'ref consistency%':24s} {'':9s} {np.mean([ref[m]['consistency'] for m in models]):9.1f}" + "".join(
        f" {np.mean([c['consistency'] for c in cand[jn].values()]):18.1f}" if cand[jn] else f" {'-':>18s}" for jn in judges))
    print(f"{'ref position bias':24s} {'':9s} {np.mean([ref[m]['position_bias'] for m in models]):9.1f}" + "".join(
        f" {np.mean([c['position_bias'] for c in cand[jn].values()]):18.1f}" if cand[jn] else f" {'-':>18s}" for jn in judges))
    print()

    for jn in judges:
        ms = [m for m in models if m in cand[jn]]
        if len(ms) < 3:
            print(f"{jn}: only {len(ms)} models judged so far")
            continue
        # Both judges scored on the same queries (matters while a candidate run is still partial)
        common = {m: [i for i in cand[jn][m]["query"] if i in ref[m]["query"]] for m in ms}
        a = np.array([100 * np.mean([ref[m]["query"][i] for i in common[m]]) for m in ms])
        b = np.array([100 * np.mean([cand[jn][m]["query"][i] for i in common[m]]) for m in ms])
        # Pair up identical (model, query) items only
        qa, qb, agree, n_items = [], [], 0, 0
        for m in ms:
            for i, s in cand[jn][m]["query"].items():
                if i not in ref[m]["query"]:
                    continue
                qa.append(ref[m]["query"][i]); qb.append(s)
                for name, v in cand[jn][m]["crit"][i].items():
                    if name in ref[m]["crit"][i]:
                        n_items += 1
                        agree += np.sign(v - 0.5) == np.sign(ref[m]["crit"][i][name] - 0.5)
        diff = b - a
        print(f"== {jn} ({len(ms)} models)")
        print(f"   ranking:   Spearman {spearman(a, b):+.3f}   Kendall {kendall(a, b):+.3f}")
        print(f"   ref order: {' > '.join(m for m, _ in sorted(zip(ms, a), key=lambda t: -t[1]))}")
        print(f"   its order: {' > '.join(m for m, _ in sorted(zip(ms, b), key=lambda t: -t[1]))}")
        print(f"   score shift vs ref: mean abs {np.mean(np.abs(diff)):.1f}, max {np.max(np.abs(diff)):.1f}, mean signed {np.mean(diff):+.1f}")
        print(f"   per model shift: " + ", ".join(f"{m} {d:+.1f}" for m, d in zip(ms, diff)))
        print(f"   query-level Pearson r {np.corrcoef(qa, qb)[0, 1]:.3f} over {len(qa)} (model, query) pairs")
        print(f"   criterion-level same-side agreement {100 * agree / n_items:.1f}% over {n_items} items")
        print()


if __name__ == "__main__":
    main()

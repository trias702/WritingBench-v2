"""
Aggregates pairwise judgments into WritingBench v2 scores, one row per candidate model.

Each judgment's candidate_score is 1.0 (strong win), 0.75 (win), 0.5 (tie), 0.25 (loss) or
0.0 (strong loss). A criterion's score is the mean of its two orders, a query's score is the
mean of its criteria, and the headline Score is the mean over queries x 100, so 50 means
"on par with the baseline". The 95% interval is a percentile bootstrap over queries.

LengthAdjusted is a sensitivity check for length bias: a least-squares line is fitted through
the query scores against log2(candidate chars / baseline chars), and its value at equal length
(log ratio 0) is reported x 100, with its own bootstrap interval. LengthSlope is the fitted change
in score points per doubling of the candidate's length relative to the baseline's.

A judgment with no valid verdict (verdict null: the judge never produced a parseable answer)
removes its (query, criterion) pair from every calculation, since keeping only the other order
would let position bias back in. InvalidVerdict% is the share of judge calls affected and
ExcludedCriteria% the share of (query, criterion) pairs dropped; a query with no usable
criterion left is dropped too and does not count in Queries.

Truncated% / Empty% / OtherEnd% describe the candidate's responses: the share that hit
max_tokens (finish_reason "length"), that have no visible text, and that ended for another
non-normal reason (e.g. "content_filter", "context_window_exceeded"). finish_reason is read from
the judgment records, or, for judgments made before records carried it, from the candidate's
responses file in --response_dir.

Win/tie/loss rates are reported at two levels. Crit* counts the (query, criterion) pairs whose
two-order score is above, at or below 0.5; Resp* counts whole responses, i.e. queries whose
score (mean over that query's criteria) is above, at or below 0.5.
"""
import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from common import load_jsonl

DOMAIN1_ORDER = [
    'Academic & Engineering',
    'Finance & Business',
    'Politics & Law',
    'Literature & Arts',
    'Education',
    'Advertising & Marketing'
]

REQUIREMENT_DIMENSION = ["style", "format", "length"]

CANDIDATE_FIRST = "candidate_first"

# Scores are exact multiples of 1/40, but compare with a tolerance anyway
TIE_TOLERANCE = 1e-9


def win_tie_loss(scores):
    """
    Shares of scores above, at and below 0.5 (the candidate wins, ties, loses).
    """
    scores = np.asarray(scores)
    tie = np.abs(scores - 0.5) <= TIE_TOLERANCE
    return float(np.mean(scores > 0.5 + TIE_TOLERANCE)), float(np.mean(tie)), float(np.mean(scores < 0.5 - TIE_TOLERANCE))


def read_requirement_files(requirement_dir):
    """
    Returns, per requirement dimension, the query indices that carry that requirement (_R) and,
    for each of those queries, the names of the criteria that target it (_C).
    """
    requirement_R, requirement_C = {}, {}
    for requirement in REQUIREMENT_DIMENSION:
        records_R = load_jsonl(os.path.join(requirement_dir, requirement, f"{requirement}_subset.jsonl"))
        records_C = load_jsonl(os.path.join(requirement_dir, requirement, f"{requirement}_subset_C.jsonl"))
        requirement_R[requirement] = [r["index"] for r in records_R]
        requirement_C[requirement] = {r["index"]: [c["name"] for c in r["checklist"]] for r in records_C}
    return requirement_R, requirement_C


def load_finish_reasons(response_dir, candidate):
    """
    {index: finish_reason} from <response_dir>/<candidate>.jsonl, or {} if there is no such file.
    """
    path = os.path.join(response_dir, f"{candidate}.jsonl")
    if not os.path.isfile(path):
        return {}
    return {r["index"]: r.get("finish_reason") for r in load_jsonl(path)}


def read_judgment_file(path, response_dir):
    """
    Reduces one judgments file to per-query and per-criterion scores plus judge diagnostics.
    """
    records = load_jsonl(path)
    query_scores, criterion_scores, log_length_ratios = {}, {}, {}
    combined, cand_first, base_first, consistent = [], [], [], []
    n_calls = n_invalid_calls = n_pairs = n_excluded_pairs = 0
    fallback_finish = None
    finish_reasons = []
    for record in records:
        if "candidate_finish_reason" in record:
            finish_reasons.append(record["candidate_finish_reason"])
        else:
            if fallback_finish is None:
                fallback_finish = load_finish_reasons(response_dir, record.get("candidate"))
            finish_reasons.append(fallback_finish.get(record["index"]))
        per_criterion = {}
        for name, judgments in record["judgments"].items():
            scores = [j.get("candidate_score") for j in judgments]
            n_calls += len(scores)
            n_pairs += 1
            if any(s is None for s in scores):
                # No valid verdict in at least one order: drop the pair (see module docstring)
                n_invalid_calls += sum(s is None for s in scores)
                n_excluded_pairs += 1
                continue
            per_criterion[name] = sum(scores) / len(scores)
            combined.append(per_criterion[name])
            for j in judgments:
                (cand_first if j["order"] == CANDIDATE_FIRST else base_first).append(j["candidate_score"])
            # Consistent = both orders point the same way (both wins, both ties or both losses)
            consistent.append(len({np.sign(s - 0.5) for s in scores}) == 1)
        if not per_criterion:
            continue  # no usable criterion left: the query is dropped
        criterion_scores[record["index"]] = per_criterion
        query_scores[record["index"]] = sum(per_criterion.values()) / len(per_criterion)
        # The length ratio is undefined when either response is empty; such queries are left
        # out of the length fit (they still count fully in Score)
        if record["candidate_chars"] > 0 and record["baseline_chars"] > 0:
            log_length_ratios[record["index"]] = np.log2(record["candidate_chars"] / record["baseline_chars"])

    crit_win, crit_tie, crit_loss = win_tie_loss(combined)
    resp_win, resp_tie, resp_loss = win_tie_loss(list(query_scores.values()))
    return {
        "records": records,
        "query_scores": query_scores,
        "criterion_scores": criterion_scores,
        "log_length_ratios": log_length_ratios,
        "crit_win": crit_win,
        "crit_tie": crit_tie,
        "crit_loss": crit_loss,
        "resp_win": resp_win,
        "resp_tie": resp_tie,
        "resp_loss": resp_loss,
        "consistency": float(np.mean(consistent)),
        # A judge that favours whatever is shown first inflates candidate_first scores and deflates
        # baseline_first ones by the same amount; half the gap is that shift, in score points
        "position_bias": (np.mean(cand_first) - np.mean(base_first)) / 2,
        "invalid_verdict": n_invalid_calls / n_calls if n_calls else 0.0,
        "excluded_criteria": n_excluded_pairs / n_pairs if n_pairs else 0.0,
        # None when no finish_reason is known for any response
        "truncated": (float(np.mean([f == "length" for f in finish_reasons]))
                      if any(f is not None for f in finish_reasons) else None),
        "other_end": (float(np.mean([f not in (None, "stop", "length") for f in finish_reasons]))
                      if any(f is not None for f in finish_reasons) else None),
        "empty": float(np.mean([r["candidate_chars"] == 0 for r in records])),
        "candidate_chars": float(np.median([r["candidate_chars"] for r in records])),
        "baseline_chars": float(np.median([r["baseline_chars"] for r in records])),
    }


def bootstrap_ci(values, n_bootstrap, seed, alpha=0.05):
    """
    Percentile bootstrap interval for the mean of values, resampling queries with replacement.
    """
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def length_fit(scores, log_ratios):
    """
    Least-squares line score = a + b * log2(length ratio). Returns (a, b): a is the predicted
    score at equal length, b the change per doubling of relative length. If every ratio is the
    same (e.g. a model compared with itself) the slope is undefined and a is the plain mean.
    """
    scores, log_ratios = np.asarray(scores), np.asarray(log_ratios)
    if len(scores) < 3 or np.ptp(log_ratios) == 0:
        return float(np.mean(scores)), float("nan")
    b, a = np.polyfit(log_ratios, scores, 1)
    return float(a), float(b)


def length_adjusted(query_scores, log_length_ratios, n_bootstrap, seed, alpha=0.05):
    """
    Length-adjusted score, its percentile bootstrap interval (resampling queries) and the slope.
    """
    indices = [i for i in query_scores if i in log_length_ratios]
    scores = np.array([query_scores[i] for i in indices])
    log_ratios = np.array([log_length_ratios[i] for i in indices])
    a, b = length_fit(scores, log_ratios)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        sample = rng.integers(0, len(scores), len(scores))
        boot.append(length_fit(scores[sample], log_ratios[sample])[0])
    return a, float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2)), b


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def single_value(records, key, path):
    """
    Returns the one value of `key` shared by all records, warning if the file mixes several.
    """
    values = sorted({str(r.get(key)) for r in records})
    if len(values) > 1:
        print(f"WARNING: {path} mixes several {key}s: {values}")
    return ", ".join(values)


def aggregate_scores(judgment_dir, benchmark_file, output_excel, requirement_dir, n_bootstrap, seed, response_dir):
    requirement_R, requirement_C = read_requirement_files(requirement_dir)
    domains = {r["index"]: (r.get("domain1"), r.get("domain2")) for r in load_jsonl(benchmark_file)}
    n_benchmark = len(domains)

    files = sorted(glob.glob(os.path.join(judgment_dir, "*.jsonl")))
    if not files:
        raise SystemExit(f"No .jsonl files found in {judgment_dir}")

    rows = []
    domain2_names = defaultdict(set)
    for path in files:
        data = read_judgment_file(path, response_dir)
        records = data["records"]
        if not records:
            print(f"Skipping empty file {path}")
            continue
        query_scores = data["query_scores"]
        values = list(query_scores.values())
        ci_low, ci_high = bootstrap_ci(values, n_bootstrap, seed)
        la, la_low, la_high, la_slope = length_adjusted(query_scores, data["log_length_ratios"], n_bootstrap, seed)

        row = {
            "Model": single_value(records, "candidate", path),
            "Baseline": single_value(records, "baseline", path),
            "Judge": single_value(records, "judge", path),
            "Score": 100 * np.mean(values),
            "CI_low": 100 * ci_low,
            "CI_high": 100 * ci_high,
            "LengthAdjusted": 100 * la,
            "LA_CI_low": 100 * la_low,
            "LA_CI_high": 100 * la_high,
            "LengthSlope": 100 * la_slope,
            "Queries": len(values),
            "RespWin%": 100 * data["resp_win"],
            "RespTie%": 100 * data["resp_tie"],
            "RespLoss%": 100 * data["resp_loss"],
            "CritWin%": 100 * data["crit_win"],
            "CritTie%": 100 * data["crit_tie"],
            "CritLoss%": 100 * data["crit_loss"],
            "Truncated%": None if data["truncated"] is None else 100 * data["truncated"],
            "Empty%": 100 * data["empty"],
            "OtherEnd%": None if data["other_end"] is None else 100 * data["other_end"],
            "InvalidVerdict%": 100 * data["invalid_verdict"],
            "ExcludedCriteria%": 100 * data["excluded_criteria"],
            "Consistency%": 100 * data["consistency"],
            "PositionBias": 100 * data["position_bias"],
            "CandidateMedianChars": data["candidate_chars"],
            "BaselineMedianChars": data["baseline_chars"],
        }
        if len(values) < n_benchmark:
            print(f"NOTE: {row['Model']} has {len(values)}/{n_benchmark} queries judged; its scores cover only those.")

        for requirement in REQUIREMENT_DIMENSION:
            score_R, score_C = [], []
            for index in requirement_R[requirement]:
                if index not in query_scores:
                    continue
                score_R.append(query_scores[index])
                for name in requirement_C[requirement].get(index, []):
                    if name in data["criterion_scores"][index]:
                        score_C.append(data["criterion_scores"][index][name])
            r, c = mean_or_none(score_R), mean_or_none(score_C)
            row[f"{requirement}_R"] = None if r is None else 100 * r
            row[f"{requirement}_C"] = None if c is None else 100 * c

        by_domain1, by_domain2 = defaultdict(list), defaultdict(list)
        for index, score in query_scores.items():
            domain1, domain2 = domains.get(index, (None, None))
            if domain1:
                by_domain1[domain1].append(score)
            if domain2:
                by_domain2[domain2].append(score)
                domain2_names[domain1].add(domain2)
        for domain1 in DOMAIN1_ORDER:
            value = mean_or_none(by_domain1.get(domain1, []))
            row[f"Domain1_{domain1}"] = None if value is None else 100 * value
        row["_domain2"] = {d: 100 * np.mean(s) for d, s in by_domain2.items()}
        rows.append(row)

    baselines = {row["Baseline"] for row in rows}
    judges = {row["Judge"] for row in rows}
    if len(baselines) > 1 or len(judges) > 1:
        print(f"WARNING: rows use different baselines {sorted(baselines)} or judges {sorted(judges)}; their scores are not comparable.")

    # Subdomain columns go last, grouped under their primary domain
    for row in rows:
        domain2_scores = row.pop("_domain2")
        for domain1 in DOMAIN1_ORDER:
            for domain2 in sorted(domain2_names.get(domain1, [])):
                row[f"Domain2_{domain2}"] = domain2_scores.get(domain2)

    df = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    df.to_excel(output_excel, index=False)

    summary_cols = ["Model", "Score", "CI_low", "CI_high", "LengthAdjusted", "LA_CI_low", "LA_CI_high", "LengthSlope", "Queries",
                    "RespWin%", "RespTie%", "RespLoss%", "CritWin%", "CritTie%", "CritLoss%",
                    "Truncated%", "Empty%", "OtherEnd%", "InvalidVerdict%", "ExcludedCriteria%", "Consistency%", "PositionBias"]
    print(f"Baseline: {', '.join(sorted(baselines))}  |  Judge: {', '.join(sorted(judges))}")
    print(df[summary_cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"Wrote {output_excel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate pairwise judgment files into WritingBench v2 scores and export them to Excel.")
    parser.add_argument("--judgment_dir", type=str, default="./judgments", help="Directory of judgment JSONL files from evaluate_pairwise.py.")
    parser.add_argument("--benchmark_file", type=str, default="./benchmark_query/benchmark_all.jsonl", help="Full benchmark file (for domain labels).")
    parser.add_argument("--requirement_dir", type=str, default="./benchmark_query/requirement", help="Directory with the style/format/length subsets.")
    parser.add_argument("--output_excel", type=str, default="./scores.xlsx", help="Path of the Excel file to write.")
    parser.add_argument("--response_dir", type=str, default="./responses", help="Responses files, read for finish_reason when the judgment records do not carry it.")
    parser.add_argument("--n_bootstrap", type=int, default=2000, help="Bootstrap resamples for the 95%% interval.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the bootstrap.")
    args = parser.parse_args()

    aggregate_scores(args.judgment_dir, args.benchmark_file, args.output_excel, args.requirement_dir, args.n_bootstrap, args.seed, args.response_dir)

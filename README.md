# WritingBench v2: Pairwise

A comparative version of [WritingBench](https://github.com/X-PLUG/WritingBench). In v1, the judge scores each model's response on its own, from 1 to 10. Strong models now all land around 8–8.5, so the benchmark no longer separates them well. In v2, the judge compares each candidate response **against a fixed baseline model's response** to the same query and says which is better, and by how much.

The queries and per-query criteria are unchanged from v1: 1,000 real-world writing tasks in English and Chinese, across 6 domains and 100 subdomains. Each query has its own 5 criteria, each with 1–10 score bands.

## How scoring works

For every query, each of its 5 criteria is judged **twice**: once with the candidate shown as Response A and the baseline as Response B, and once swapped. That's 10 judge calls per query, about 10,000 per model. Judging both orders cancels out the judge's position bias, meaning any tendency to favour whichever response it reads first or second.

The judge reasons first and then gives one of five verdicts. Each maps to a score for the candidate:

| Verdict (candidate's view) | Score |
|---|---|
| Candidate much better (`>>`) | 1.0 |
| Candidate better (`>`) | 0.75 |
| Equal (`=`) | 0.5 |
| Baseline better | 0.25 |
| Baseline much better | 0.0 |

A criterion's score is the mean of its two orders, and a query's score is the mean of its 5 criteria. The **Score** is the mean over queries × 100.

- **50** means on par with the baseline. Above 50 is better and below is worse. The baseline compared with itself scores exactly 50.
- **CI_low / CI_high** give a 95% bootstrap interval, computed by resampling queries.

### Columns in `scores.xlsx`

| Column | Meaning |
|---|---|
| `Score`, `CI_low`, `CI_high` | Headline score and its 95% interval |
| `Win%` / `Tie%` / `Loss%` | Share of (query, criterion) judgments the candidate won, tied or lost, after combining both orders |
| `Consistency%` | Share of judgments where both orders agree on the winner. Low values mean noisy or position-biased judging |
| `PositionBias` | How many points the judge shifts toward whichever response is shown first (Response A). Near 0 is good. Judging both orders cancels it out of `Score` |
| `CandidateMedianChars` / `BaselineMedianChars` | Response lengths, to watch for length bias |
| `style_R` / `format_R` / `length_R` | Score over the queries that carry an explicit style, format or length requirement |
| `style_C` / `format_C` / `length_C` | Score over only the criteria that target that requirement within those queries |
| `Domain1_*` / `Domain2_*` | Score per domain and subdomain |

Only compare rows with the same `Baseline` and `Judge`. The calculator warns if they differ.

## Setup

Install [uv](https://docs.astral.sh/uv/). Then put your API key in a git-ignored `env.yaml` next to the scripts:

```yaml
judge_key: <your key>
```

`uv run` creates the environment and installs the dependencies on first use. Every script looks for the key in this order: the `--judge_api_key` / `--api_key` flag, then `$JUDGE_KEY`, then `judge_key` in `env.yaml`.

## Running it

### 1. Generate responses

Response files are JSONL, one `{"index": i, "response": "..."}` per line. Generate them for the candidate, and for the baseline if you don't have its responses yet:

```bash
uv run generate_response.py \
  --model <model id on the endpoint> \
  --output_file ./responses/<model_name>.jsonl
```

- **Endpoint:** the default is the NVIDIA inference API. Use `--base_url` for any other OpenAI-compatible server.
- **Defaults:** temperature 1.0, top_p 0.95, `--max_tokens 16384`, `--num_workers 32`, with thinking enabled through `chat_template_kwargs`.
- **Resuming:** re-running the same command resumes and retries any failed queries.

### 2. Judge the candidate against the baseline

```bash
uv run evaluate_pairwise.py \
  --candidate_file ./responses/<model_name>.jsonl \
  --output_file ./judgments/<model_name>.jsonl
```

Defaults:

| Flag | Default |
|---|---|
| `--baseline_file` | `./responses/glm_5.3.jsonl` |
| `--judge_model` | `aws/anthropic/bedrock-claude-sonnet-4-6` |
| `--judge_url` | `https://inference-api.nvidia.com/v1` |
| `--query_criteria_file` | `./benchmark_query/benchmark_all.jsonl` |

`--judge_url` takes `host:port`, a base URL such as `http://host:8000/v1`, or a full `/chat/completions` URL. For example, to judge with a self-hosted model:

```bash
uv run evaluate_pairwise.py --candidate_file ./responses/foo.jsonl --output_file ./judgments/foo.jsonl \
  --judge_model my-judge --judge_url 10.0.0.5:8000 --judge_api_key "$MY_KEY"
```

Other useful flags:
- `--limit N` judges only the first N queries, for smoke tests.
- `--num_workers` sets how many queries are judged at once (default 32).
- `--judge_temperature` (default 1.0), `--judge_top_p` (unset) and `--judge_max_tokens` (default 16384) control the judge's sampling. The token limit includes the hidden reasoning of thinking models such as Nemotron 3.5, which can use several thousand tokens per judgment.

Safety behaviour:
- A one-line preflight request checks the URL, key and model name before the run starts, so a mistake fails in seconds.
- A bad key or unknown model stops the run immediately rather than retrying.
- Rate limits and server errors are retried with backoff.
- Each query is saved as soon as it's judged. Re-running the same command resumes.
- The script refuses to append to a file made with a different candidate, baseline or judge.

### 3. Calculate scores

```bash
uv run calculate_scores.py --judgment_dir ./judgments --output_excel ./scores.xlsx
```

This reads every `.jsonl` in `--judgment_dir`, prints a summary table and writes one row per candidate to the Excel file.

## Files

```
generate_response.py    # step 1: generate responses from an OpenAI-compatible endpoint
evaluate_pairwise.py    # step 2: pairwise judging, both orders, 5-point verdicts
calculate_scores.py     # step 3: aggregate into scores, CIs, diagnostics, breakdowns
judge.py                # judge client (any OpenAI-compatible endpoint), retries, preflight
prompt.py               # pairwise judging prompt
common.py               # JSONL I/O with crash-safe resume, key lookup, thinking-trace stripping
benchmark_query/        # queries and criteria from WritingBench v1 (unchanged)
responses/              # model responses (git-ignored)
judgments/              # judge outputs (git-ignored)
```

## Notes and caveats

- **Baseline choice:** against a weak baseline, every model wins and the benchmark saturates again. Pick a baseline strong enough that good models score roughly 40–60. Also avoid a baseline from the same model family as the judge, since LLM judges tend to favour their own family's writing.
- **Length bias:** pairwise judges are known to prefer longer answers. The prompt tells the judge not to, and the median response lengths are reported so you can check.
- **Judge noise:** the judge samples at temperature 1.0 and judges each (criterion, order) once. Use the confidence intervals, not the third digit of `Score`.

## Credit

The benchmark queries, criteria and the original evaluation design come from WritingBench (Wu et al., 2025, [arXiv:2503.05244](https://arxiv.org/abs/2503.05244)), released under the Apache 2.0 license included here.

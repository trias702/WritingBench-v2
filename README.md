# WritingBench v2: a comparative writing benchmark

WritingBench v2 measures how well an LLM handles realistic writing tasks by comparing its responses **against a fixed baseline model's responses** to the same tasks. An LLM judge decides, criterion by criterion, which of the two responses is better and by how much. The headline score is the candidate's average preference against the baseline, on a 0–100 scale where **50 means on par with the baseline**.

It is built on [WritingBench](https://github.com/X-PLUG/WritingBench) (v1), whose queries and per-query criteria it reuses unchanged.

- [Why v2](#why-v2)
- [The dataset](#the-dataset)
- [How the benchmark works](#how-the-benchmark-works)
- [How it is scored](#how-it-is-scored)
- [Results](#results)
- [Running the benchmark](#running-the-benchmark)
- [Running against your own models (host:port + API key)](#running-against-your-own-models-hostport--api-key)
- [File formats](#file-formats)
- [Design notes and caveats](#design-notes-and-caveats)

## Why v2

WritingBench v1 is an **absolute** benchmark. A judge reads one model's response on its own and gives it a 1–10 score on each criterion, and the model's score is the average. Strong models now cluster in a narrow band near the top (roughly 8.0–8.6 out of 10), so v1 can no longer tell them apart well. LLM judges are also much less reliable at assigning absolute scores than at comparing two answers side by side.

v2 is **comparative**. It asks the judge a question it answers well, "which of these two responses is better on this criterion?", and measures every model against the same reference.

| | v1 (absolute) | v2 (comparative) |
|---|---|---|
| What the judge sees | One response | The candidate's and the baseline's responses together |
| What the judge outputs | A score from 1 to 10 | A 5-point preference verdict |
| Judge calls per query | 5 (one per criterion) | 10 (one per criterion, in each of two orders) |
| Score scale | 1–10 | 0–100, where 50 = on par with the baseline |
| Uncertainty reported | None | 95% bootstrap confidence interval |

## The dataset

The dataset is identical to WritingBench v1 (`benchmark_query/`).

- **1,000 queries**: 555 in English and 445 in Chinese, according to the dataset's `lang` field. A few labels are inaccurate; for example, query 28 is labelled Chinese but is written in English. Each query is a single self-contained request, often with source material pasted in such as reports, papers or templates. Lengths run from 18 to about 31,000 characters, with a median of about 3,900.
- **6 domains, 100 subdomains**:

  | Domain | Queries |
  |---|---|
  | Finance & Business | 210 |
  | Politics & Law | 201 |
  | Literature & Arts | 183 |
  | Academic & Engineering | 167 |
  | Advertising & Marketing | 128 |
  | Education | 111 |

- **5 criteria per query**, written for that specific query. No criterion is shared across queries. Each criterion has a `name`, a `criteria_description`, and five score bands (`1-2`, `3-4`, `5-6`, `7-8`, `9-10`) describing what poor through excellent performance looks like.
- **Requirement subsets** (`benchmark_query/requirement/{style,format,length}/`), defined by WritingBench v1 and reported as the `*_R` and `*_C` columns:
  - `*_subset.jsonl` lists the queries that contain an explicit style, format or length requirement: 442, 498 and 222 queries respectively. A query can be in several subsets.
  - `*_subset_C.jsonl` lists, for those same queries, only the criteria that target that requirement, usually 1 per query (sometimes 2–3).
  - **Style:** tone, voice, register or audience, e.g. "maintains a rigorous and professional writing style suitable for legal practitioners", or a slogan's suitability for WeChat, TikTok and Weibo.
  - **Format:** a prescribed structure or layout, e.g. a plan that must follow eight named sections in order, or a white paper's heading hierarchy, figure and table citations and references.
  - **Length:** an explicit size constraint. These include targets ("a 3,000-word article"), upper limits ("each poem within 20 lines") and lower limits ("no fewer than 20,000 characters"), so the length criteria reward hitting the requested size, not writing more.

## How the benchmark works

The benchmark has three steps, one script each:

```
generate_response.py   -> responses/<model>.jsonl        (one response per query)
evaluate_pairwise.py   -> judgments/<model>.jsonl        (10 judge verdicts per query)
calculate_scores.py    -> scores.xlsx + printed summary  (one row per candidate model)
```

### Step 1: Generating responses

Each query is sent to the model as **a single user message with no system prompt**. There is one turn and no follow-ups. The model's reply is the response that gets judged. The model never sees the grading criteria.

Generation settings, which are the same for the baseline and every candidate:

| Setting | Value |
|---|---|
| `temperature` | 1.0 |
| `top_p` | 0.95 |
| `max_tokens` | 32768. This includes hidden reasoning tokens for thinking models |
| `chat_template_kwargs` | `{"enable_thinking": true}`. Ignored by templates that don't use it; can be turned off with `--no_chat_template_kwargs` |
| Transport | Streaming, 120-second network timeout |

Each saved response records the API's `finish_reason`. A response that hits `max_tokens` (`finish_reason: "length"`) is **kept as-is**, even if it's cut short or empty. Running out of budget counts as the model's own behaviour under the benchmark's rules, and an empty response simply loses its comparisons. The script prints a line for every such response, and `scores.xlsx` reports, per model, the share of responses that hit the limit (`Truncated%`), that are empty (`Empty%`) and that ended for another non-normal reason such as a content filter (`OtherEnd%`).

**Why 32k and not WritingBench's 16k.** v1 capped output at 16,384 tokens. With thinking models that cap counts hidden reasoning too, and some models routinely ran out: Kimi 3.1 Pro hit it on 166 of 1,000 queries, 27 of them with nothing written at all. That measured the reasoning budget more than the writing. v2 therefore uses 32,768. The runs listed under Results were first generated at 16k. Only the responses that hit the 16k cap (`finish_reason: "length"`) were then regenerated at 32k and re-judged, and every other response was kept. Keeping them is sound because `max_tokens` has no effect on sampling until it cuts a reply off, so a reply that finished under 16k is a legitimate 32k reply. One caveat: a regenerated query gets a fresh sample rather than a continuation of the truncated one, so it can come out shorter.

The GLM-5.3 baseline file predates `finish_reason` recording, so its truncations were found by inspection: one empty response (query 384) and four that stop mid-sentence (queries 40, 268, 485, 742), all among its longest. Those five were regenerated with GLM-5.3 at 32k, all finished normally, and every model was re-judged on those queries. A cut-off baseline response hands every candidate a free win, so it counts as a defect of the reference, not as GLM-5.3's behaviour. The original file is kept locally as `responses/v2_16k/glm_5.3.jsonl`.

**Models with small context windows.** The query and the reply must fit in the model's context window together. If a request is rejected because prompt + 32,768 output tokens is too long, the script follows WritingBench's rule, adapted to the larger budget ("32k output tokens, or the maximum allowed if less"):
1. It reads the context length from the server's error message. Use `--context_window N` if the server doesn't state it.
2. It measures the exact prompt size with a 1-token request.
3. It retries with `max_tokens = context length − prompt tokens − 64`. The record stores the reduced budget as `"max_tokens"`.

If the query alone doesn't fit, or would leave fewer than 256 output tokens, the response is saved as **empty** with `finish_reason: "context_window_exceeded"` and loses its comparisons. Queries are never dropped, so every model is always scored on all 1,000. For example, Gemma 4 31B on the NVIDIA API has a 32,768-token window, so at the 32k cap every Gemma query runs with a reduced budget. Its listed run was generated at the old 16k cap, where four queries ran with budgets of 12,430–16,055 tokens and none of its replies hit the cap. Query 782, a roughly 35,000-token Chinese document, doesn't fit at all.

### Step 2: Pairwise judging

Before judging, any reasoning trace is removed from both responses: everything up to and including the first `</think>` is dropped, and surrounding whitespace is trimmed. Only the final answer is judged.

Then, for **every query** and **every one of its 5 criteria**, the judge is called **twice**:

| Order | Response A | Response B |
|---|---|---|
| `candidate_first` | candidate | baseline |
| `baseline_first` | baseline | candidate |

That's 5 × 2 = **10 independent judge calls per query** and **10,000 per model**. Each call is fresh: the judge never sees its verdicts for other criteria or the other order, and it is never told which model wrote which response.

#### What the judge is sent

Each call has a short system message ("You are an expert evaluator…") and a user message built from the template in [`prompt.py`](prompt.py). In order, the user message contains:

1. **Judging rules.** Judge only the given criterion, using its score bands as a reference for quality rather than to assign absolute scores. Cite exact passages from both responses. Be strict, and don't be swayed by length or formatting. Watch for fabricated content and for responses that only give an introduction without completing the task. The order of the responses is random and must not influence the verdict.
2. **The verdict scale**, defined below.
3. **The criterion**, as JSON with its name, description and all five score bands.
4. **The query**, verbatim.
5. **Response A** and **Response B**.
6. **The criterion again**, restated after the responses.
7. **The output format**: a JSON object with the reasoning first and the verdict last:
   ```json
   {"reason": "comparison citing both responses", "verdict": "A>B"}
   ```

<details>
<summary>The verdict scale, verbatim</summary>

```
"A>>B": Response A is clearly and substantially better on this Criterion.
"A>B": Response A is somewhat better on this Criterion.
"A=B": The responses are of essentially equal quality on this Criterion, or their strengths and weaknesses balance out.
"B>A": Response B is somewhat better on this Criterion.
"B>>A": Response B is clearly and substantially better on this Criterion.
```
</details>

The judging prompt is **frozen**. Any change to it makes new judgments incomparable with existing ones, so every model would have to be re-judged.

#### Reading the judge's reply

The reply is parsed as JSON. If that fails, the script tries the last fenced ```` ```json ```` block, then the last `{...}` object in the reply. If the JSON is broken, for example an unquoted or badly quoted `reason`, the `"verdict"` field is read directly from the text. Verdicts are normalised, so `"A > B"` becomes `A>B`, `"a>>b"` becomes `A>>B`, and `"A==B"` becomes `A=B`. Anything that isn't one of the five verdicts is rejected.

#### Judge settings and error handling

| Setting | Default |
|---|---|
| Judge model | `aws/anthropic/bedrock-claude-sonnet-4-6` (Claude Sonnet 4.6, via the NVIDIA inference API) |
| `temperature` | 1.0 |
| `top_p` | Not sent. Newer Claude models reject requests that set both `temperature` and `top_p` |
| `max_tokens` | 16384, which leaves room for thinking judges |
| Request timeout | 300 seconds |

- **Before the run:** a preflight request checks the URL, key and model name, so a mistake fails in seconds.
- **Unusable replies:** a reply with no valid verdict is re-requested, up to 5 times per judgment. If all 5 fail, the judgment is saved with `verdict: null` and the query carries on. When scores are calculated, a (query, criterion) pair with a null verdict in either order is left out entirely, because keeping only the other order would let position bias back in, and the share affected is reported (`InvalidVerdict%`, `ExcludedCriteria%`). In practice it doesn't happen: in the run logs still available (about 130,000 judge calls, from four different judge models), not a single reply needed a re-request, because the parser also recovers verdicts from slightly malformed JSON.
- **Transient errors:** rate limits (429), server errors (5xx), network errors and replies cut off at `max_tokens` are retried up to 8 times. The wait starts at 2 seconds and doubles each time, up to a 60-second cap, plus random jitter.
- **Fatal errors:** HTTP 400, 401, 403, 404 or 422 (bad request, bad key, no access, unknown model) stop the whole run immediately.
- **Saving and resuming:** each query is saved as soon as its 10 judgments are complete. A query that fails is left unsaved, and re-running the same command judges only the missing queries.
- **Mixing runs:** the script refuses to add to an output file that was made with a different candidate, baseline or judge model.

## How it is scored

### From verdicts to a score

Each verdict is converted into a score for the **candidate**, taking the order into account:

| Verdict | `candidate_first` (candidate = A) | `baseline_first` (candidate = B) |
|---|---|---|
| `A>>B` | 1.00 | 0.00 |
| `A>B`  | 0.75 | 0.25 |
| `A=B`  | 0.50 | 0.50 |
| `B>A`  | 0.25 | 0.75 |
| `B>>A` | 0.00 | 1.00 |

So 1.0 means "candidate much better", 0.75 "candidate better", 0.5 "equal", 0.25 "baseline better" and 0.0 "baseline much better".

Let $s_{q,c,o}$ be the candidate's score for query $q$, criterion $c$ and order $o$. Then:

```math
s_{q,c} = \tfrac{1}{2}\left(s_{q,c,\text{candidate\_first}} + s_{q,c,\text{baseline\_first}}\right)
\qquad
S_q = \tfrac{1}{5}\sum_{c=1}^{5} s_{q,c}
\qquad
\text{Score} = 100 \cdot \tfrac{1}{N}\sum_{q=1}^{N} S_q
```

Every query has exactly 5 criteria and each is judged in exactly 2 orders. **Score** is therefore also simply 100 × the mean of all 10,000 individual verdict scores. All queries, criteria and orders count equally. Domains are not re-weighted, so Finance & Business (210 queries) affects the overall score almost twice as much as Education (111).

### What the score means

- **50** means on par with the baseline, **above 50** means better and **below 50** means worse. The range is 0–100. 100 would mean the candidate was judged "much better" on every criterion in both orders.
- **The score is symmetric.** If the candidate and baseline swap roles, the judge is shown exactly the same prompts, so the swapped score is 100 − Score, apart from the judge's sampling noise. For example, GLM-5.3-Flash scores 43.9 against GLM-5.3, so GLM-5.3 would score about 56.1 against GLM-5.3-Flash.
- **Position bias cancels out.** If the judge leans toward whichever response it sees first (or second), that lean adds to one order's score and subtracts equally from the other's, so it drops out of $s_{q,c}$. One consequence: when the two orders disagree, e.g. `A>B` both times, which is 0.75 and then 0.25, the result is 0.5, a tie.

### Confidence interval

`CI_low` and `CI_high` are a 95% **percentile bootstrap** interval for Score. The 1,000 query scores $S_q$ are resampled with replacement 2,000 times, Score is recomputed each time, and the 2.5th and 97.5th percentiles are reported. Queries are resampled, not individual verdicts, because a query's 10 verdicts are not independent of each other. Defaults: `--n_bootstrap 2000 --seed 0`.

### Every column in `scores.xlsx`

`calculate_scores.py` writes one row per judgments file, sorted by Score:

| Column | Exact definition |
|---|---|
| `Model`, `Baseline`, `Judge` | The candidate, baseline and judge names recorded in the judgments |
| `Score` | 100 × mean of $S_q$ over all judged queries |
| `CI_low`, `CI_high` | 95% bootstrap interval for Score, as above |
| `Queries` | Number of queries scored: judged, with at least one usable criterion. Below 1,000 means a partial run |
| `RespWin%` / `RespTie%` / `RespLoss%` | Response level: share of queries where the response's score $S_q$ is above, equal to or below 0.5, i.e. the share of the candidate's responses that beat, tied or lost to the baseline's, averaged over all 5 criteria |
| `CritWin%` / `CritTie%` / `CritLoss%` | Criterion level: share of the 5,000 (query, criterion) pairs where $s_{q,c}$ is above, equal to or below 0.5. A criterion is a tie when both orders say `A=B`, or when the two orders disagree by the same amount, e.g. `A>B` both times |
| `Truncated%` | Share of the candidate's responses that hit `max_tokens` (`finish_reason: "length"`), kept as-is and judged as they are. Read from the judgments or, for older judgments, from `responses/<model>.jsonl` (`--response_dir`); empty if no `finish_reason` was recorded |
| `Empty%` | Share of the candidate's responses with no visible text (after removing reasoning traces). These lose every comparison |
| `OtherEnd%` | Share of the candidate's responses that ended for another non-normal reason, e.g. `content_filter` or `context_window_exceeded` |
| `InvalidVerdict%` | Share of judge calls that never produced a valid verdict after 5 attempts |
| `ExcludedCriteria%` | Share of (query, criterion) pairs left out of every calculation because at least one of their two judgments has no valid verdict |
| `Consistency%` | Share of (query, criterion) pairs where both orders point the same way: both candidate wins, both ties, or both baseline wins |
| `PositionBias` | 100 × ½ × (mean score in `candidate_first` − mean score in `baseline_first`). This is how many points the judge shifts toward **Response A**, the one shown first. It is negative when the judge favours Response B. It is a diagnostic only, since the bias already cancels out of Score |
| `LengthAdjusted` | A sensitivity check for length bias. A least-squares line is fitted through the query scores $S_q$ against $\log_2(\text{candidate chars} / \text{baseline chars})$, and this column is the line's value at equal length (log ratio 0), × 100. Queries where either response is empty are left out of the fit, but they still count fully in Score |
| `LA_CI_low`, `LA_CI_high` | 95% percentile bootstrap interval for LengthAdjusted, resampling queries and refitting the line each time |
| `LengthSlope` | The fitted line's slope: how many score points a query gains each time the candidate's response is twice as long as the baseline's |
| `CandidateMedianChars`, `BaselineMedianChars` | Median response length in characters, after removing reasoning traces. Useful for spotting length bias |
| `style_R`, `format_R`, `length_R` | 100 × mean of $S_q$ over the queries in that requirement's `*_subset.jsonl` |
| `style_C`, `format_C`, `length_C` | 100 × mean of $s_{q,c}$ over only the criteria listed in that requirement's `*_subset_C.jsonl`, i.e. the criteria that specifically target the requirement |
| `Domain1_<domain>` | 100 × mean of $S_q$ over the queries in that domain |
| `Domain2_<subdomain>` | 100 × mean of $S_q$ over the queries in that subdomain. Subdomains have about 10 queries each, so these are noisy |

**Only compare rows that share the same `Baseline` and `Judge`.** Scores against different baselines, or from different judges, are on different scales. The calculator prints a warning if a directory mixes them.

## Results

Baseline: **GLM-5.3**. Judge: **Claude Sonnet 4.6**. Every model was scored on all 1,000 queries, with responses generated on the NVIDIA inference API using the step 1 settings (32k output cap; see [Why 32k](#step-1-generating-responses)).

| Model | Score | 95% CI | Length-adjusted | 95% CI | Slope | Consistency% | PositionBias | Median chars |
|---|---|---|---|---|---|---|---|---|
| Nemotron 3 Ultra | **68.7** | 67.1–70.1 | 63.2 | 61.3–65.0 | +11.2 | 83.9 | −3.3 | 9,758 |
| Kimi 3.1 Pro | **50.3** | 48.8–51.8 | 48.8 | 47.3–50.2 | +9.2 | 72.3 | −6.5 | 8,076 |
| *GLM-5.3 (baseline)* | *50* | | *50* | | | | | *6,638* |
| Gemini 4 Argon | **49.3** | 47.6–50.8 | 43.5 | 42.1–44.9 | +21.2 | 75.4 | −5.5 | 7,660 |
| GLM-5.3-Flash | **43.8** | 42.7–44.9 | 45.2 | 44.1–46.4 | +11.5 | 60.4 | −8.1 | 6,138 |
| Nemotron 3.5 Super VL | **30.8** | 29.5–32.1 | 31.4 | 30.2–32.7 | +11.1 | 76.6 | −5.9 | 6,458 |
| GPT 6.2 Sol | **25.5** | 24.3–26.8 | 27.4 | 25.9–28.8 | +5.9 | 83.3 | −4.5 | 5,431 |
| Gemma 4 31B | **9.9** | 9.0–10.8 | 13.5 | 12.5–14.6 | +8.0 | 94.5 | −1.7 | 5,010 |

"Length-adjusted" is the predicted score if the candidate's responses were the same length as the baseline's. "Slope" is the points gained per doubling of relative length. Both are explained below.

Win / tie / loss rates against the baseline, per response (does the response beat GLM-5.3's overall?) and per criterion:

| Model | Responses won | tied | lost | Criteria won | tied | lost |
|---|---|---|---|---|---|---|
| Nemotron 3 Ultra | 79.2% | 2.2% | 18.6% | 66.0% | 10.1% | 23.9% |
| Kimi 3.1 Pro | 48.1% | 4.3% | 47.6% | 41.2% | 18.8% | 40.0% |
| Gemini 4 Argon | 47.8% | 3.8% | 48.4% | 39.9% | 17.2% | 42.9% |
| GLM-5.3-Flash | 33.5% | 6.1% | 60.4% | 24.8% | 29.0% | 46.1% |
| Nemotron 3.5 Super VL | 18.1% | 2.4% | 79.5% | 16.0% | 16.3% | 67.7% |
| GPT 6.2 Sol | 12.3% | 1.9% | 85.8% | 16.1% | 10.3% | 73.5% |
| Gemma 4 31B | 1.3% | 0.3% | 98.4% | 3.1% | 3.8% | 93.1% |

Response-level ties are rarer because a tie needs the 5 criteria to average out to exactly 0.5. Win rates count a narrow win the same as a decisive one; Score also reflects the margins.

Responses that did not end normally, and judge calls without a usable verdict (% of the model's 1,000 responses, and of its 10,000 judge calls):

| Model | Truncated% | Empty% | OtherEnd% | InvalidVerdict% |
|---|---|---|---|---|
| Nemotron 3 Ultra | 0.1 | 0.0 | 0.0 | 0.0 |
| Kimi 3.1 Pro | 0.7 | 0.2 | 0.0 | 0.0 |
| Gemini 4 Argon | 0.2 | 0.0 | 0.1 | 0.0 |
| GLM-5.3-Flash | 0.1 | 0.1 | 0.0 | 0.0 |
| Nemotron 3.5 Super VL | 0.0 | 0.1 | 0.0 | 0.0 |
| GPT 6.2 Sol | 0.0 | 0.0 | 0.0 | 0.0 |
| Gemma 4 31B | 0.0 | 0.1 | 0.1 | 0.0 |

Scores by domain:

| Model | Academic & Eng. | Finance & Business | Politics & Law | Literature & Arts | Education | Advertising & Marketing |
|---|---|---|---|---|---|---|
| Nemotron 3 Ultra | 72.8 | 80.2 | 69.5 | 46.8 | 71.6 | 71.7 |
| Kimi 3.1 Pro | 50.4 | 51.7 | 50.3 | 52.4 | 53.9 | 41.8 |
| Gemini 4 Argon | 51.3 | 51.8 | 51.2 | 40.5 | 51.2 | 50.3 |
| GLM-5.3-Flash | 42.1 | 45.4 | 45.6 | 39.1 | 43.8 | 47.4 |
| Nemotron 3.5 Super VL | 34.3 | 32.3 | 30.5 | 18.8 | 33.9 | 38.5 |
| GPT 6.2 Sol | 23.1 | 26.2 | 25.3 | 29.7 | 28.0 | 20.0 |
| Gemma 4 31B | 8.4 | 9.0 | 10.7 | 4.3 | 12.2 | 18.1 |

Scores by requirement (see [the dataset](#the-dataset) for what the style, format and length requirements are):

| Model | style_R | style_C | format_R | format_C | length_R | length_C |
|---|---|---|---|---|---|---|
| Nemotron 3 Ultra | 65.4 | 55.1 | 67.4 | 53.2 | 62.1 | 36.5 |
| Kimi 3.1 Pro | 51.0 | 47.3 | 51.0 | 47.3 | 47.6 | 48.0 |
| Gemini 4 Argon | 49.0 | 44.4 | 49.1 | 41.9 | 55.0 | 45.1 |
| GLM-5.3-Flash | 44.8 | 45.2 | 43.9 | 45.5 | 45.4 | 47.3 |
| Nemotron 3.5 Super VL | 31.0 | 28.6 | 30.1 | 36.3 | 32.8 | 40.5 |
| GPT 6.2 Sol | 26.7 | 26.2 | 25.4 | 20.3 | 28.0 | 33.0 |
| Gemma 4 31B | 11.8 | 10.7 | 10.1 | 10.2 | 14.5 | 16.6 |

What the results show:

- **v2 separates models that v1 could not.** In v1, the same judge family placed Nemotron 3 Ultra and GLM-5.3 within 0.1 points of each other (8.58 vs 8.50 out of 10). In v2 they are about 19 points apart, with a 95% interval of about ±1.5.
- **Nemotron 3 Ultra leads clearly.** It wins 79.2% of responses against GLM-5.3 and beats it by about 20–30 points in five of six domains. The exception is Literature & Arts (46.8), the hardest domain against GLM-5.3 for most models.
- **Kimi 3.1 Pro, GLM-5.3 and Gemini 4 Argon are statistically tied.** Kimi's interval (48.8–51.8) and Gemini's (47.6–50.8) both contain 50. They differ in shape, though: Kimi is the only model that is strong in Literature & Arts (52.4), but it is weak in Advertising & Marketing (41.8). Gemini is level everywhere except Literature & Arts (40.5).
- **Gemini 4 Argon's parity leans on length.** Its `LengthSlope` is +21.2, about twice any other model's, and at equal length it would score 43.5, below Kimi and on a par with GLM-5.3-Flash. Kimi's score barely changes when adjusted for length (48.8).
- **GPT 6.2 Sol scores low without a truncation problem.** It finished all 1,000 responses normally, writes the second-shortest answers, and is weakest on format criteria (`format_C` 20.3). Claude is fairly sure of its verdicts (83.3% consistency), but other judges rate GPT 6.2 Sol much higher; see [Robustness checks](#robustness-checks).
- **Ultra loses on length requirements.** Its `length_C` is 36.5: on the criteria that check length constraints, such as word limits, it does worse than GLM-5.3 because it writes too much. Its median response is 47% longer than the baseline's.
- **Gemma 4 31B's 9.9 is not an artifact.** Its responses are complete and clean, with no leaked reasoning. Query 782 doesn't fit in its 32k context window and counts as a loss. It loses 93% of comparisons, and the judge is consistent about it (94.5%).

**Effect of the 32k cap.** These runs were first generated at the 16k cap, and the 266 responses that hit it were regenerated at 32k and re-judged. Kimi 3.1 Pro had 166 of them, and its score rose from 45.8 to 50.4. Every other model moved by less than one point (Ultra 68.0 → 68.8). At 32k, 11 responses across all seven models still hit the cap (Kimi 7, Gemini 2, Ultra 1, Flash 1). Other non-normal endings, which are scored as they are: one Gemini response (query 802) was stopped by Google's content filter while quoting *Ulysses*. Fixing the five broken baseline responses (see step 1) then moved every score by at most 0.1 point.

**Length bias.** For most models, a query scores about **+9 to +11 points every time the candidate's response is twice as long as the baseline's** (`LengthSlope`). The exceptions are Gemini (+21.2), GPT 6.2 Sol (+5.9) and Gemma (+8.0). The length-adjusted score removes this trend. It lowers the longer writers, such as Ultra (68.7 → 63.2) and Gemini (49.3 → 43.5), and slightly raises the models that write shorter answers than the baseline. Ultra still clearly beats GLM-5.3 at equal length: its interval is 61.3–65.0. The fit can't separate a judge's preference for length from longer answers genuinely being more thorough, so `LengthAdjusted` is a sensitivity check alongside Score, not a replacement for it.

**Position bias.** Claude Sonnet 4.6 favours whichever response it reads **second** (PositionBias is negative for every model). The order-consistency rate depends on how close the two models are: 60.4% for GLM-5.3-Flash, among the closest to the baseline, and 94.5% for Gemma, the furthest. Judging both orders removes the bias from the score. See [Design notes](#design-notes-and-caveats).

### Robustness checks

The scripts in `analysis/` and `calibration/` reproduce everything below from the judgments files.

**Is the length effect bias or quality?** No observational analysis can fully separate the two, but three checks narrow it down (`analysis/length_bias.py`, Claude judge):

| Model | Score | Matched length (n) | Candidate clearly shorter (n) | Candidate clearly longer (n) |
|---|---|---|---|---|
| Nemotron 3 Ultra | 68.7 | 58.2 (228) | 53.5 (139) | 75.7 (633) |
| Kimi 3.1 Pro | 50.3 | 44.5 (480) | 41.4 (125) | 60.6 (393) |
| Gemini 4 Argon | 49.3 | 42.8 (411) | 20.4 (157) | 65.9 (432) |
| GLM-5.3-Flash | 43.8 | 45.9 (676) | 30.2 (223) | 60.5 (100) |
| Nemotron 3.5 Super VL | 30.8 | 28.8 (491) | 19.9 (263) | 46.6 (245) |
| GPT 6.2 Sol | 25.5 | 29.4 (471) | 18.4 (429) | 38.3 (100) |
| Gemma 4 31B | 9.9 | 15.5 (264) | 4.2 (583) | 22.1 (152) |

"Matched" keeps only the queries where the two responses are within 25% of each other in length; "shorter" and "longer" are the queries outside that band. Length clearly matters: every model scores higher on its longer answers. But it doesn't explain the ranking. Ultra still beats GLM-5.3 on the queries where it wrote *less* (53.5), and GPT 6.2 Sol still loses on the queries where it wrote *more* (38.3). These subsets aren't random samples of queries, so read them as evidence, not as length-free scores.

**Do criteria that reward depth put Ultra on top?** Some criteria reward more content by design ("depth of analysis", "comprehensive coverage"). To test whether they drive the ranking, every one of the 5,000 criteria was labelled by an LLM (GLM-5.3-Flash, `analysis/classify_criteria.py`; labels in `analysis/criteria_labels.jsonl`) as:

- **open-ended depth** (26.7%): a response can always score higher by saying more;
- **required coverage** (16.0%): the elements the query explicitly asks for are all present, which is fully met once they are;
- **other** (57.3%): accuracy, relevance, style, structure, length limits, clarity and the like.

A strict keyword match on criterion names (19.6% flagged) serves as a label-free second check; it agrees with the LLM's depth label on 74.9% of criteria. Scores were then recomputed on reduced criterion sets (`analysis/score_without_depth.py`); a query left with no criterion in a set drops out of it. Claude judge, all 1,000 queries per model:

| Model | All criteria | Without depth [95% CI] | "Other" only | Without depth (keyword) | Depth only |
|---|---|---|---|---|---|
| Nemotron 3 Ultra | 68.7 | 64.9 [63.3–66.4] | 64.0 | 67.4 | 78.4 |
| Kimi 3.1 Pro | 50.3 | 49.6 [48.0–51.1] | 49.4 | 49.5 | 52.5 |
| Gemini 4 Argon | 49.3 | 48.4 [46.9–50.0] | 48.3 | 49.4 | 52.1 |
| GLM-5.3-Flash | 43.8 | 44.7 [43.6–45.8] | 44.6 | 43.9 | 41.1 |
| Nemotron 3.5 Super VL | 30.8 | 31.9 [30.6–33.3] | 31.3 | 30.7 | 27.2 |
| GPT 6.2 Sol | 25.5 | 26.0 [24.6–27.3] | 27.3 | 26.2 | 24.7 |
| Gemma 4 31B | 9.9 | 10.2 [9.4–11.1] | 10.3 | 10.1 | 7.4 |
| *Queries scored* | *1,000* | *992* | *986* | *1,000* | *727* |

- **The ranking does not change.** It is identical in every variant under Claude, under Nemotron 3 Ultra (all 1,000 queries) and under GLM-5.3-Flash (200-query sample). Under DeepSeek v4.1 Flash, GPT 6.2 Sol and Gemini 4 Argon swap places; they were 1.4 points apart.
- **Only Ultra gains noticeably from depth criteria.** They are its strongest category (78.4); removing them costs it about 4–5 points, while every other model moves by 2 points or less, mostly upwards. That is about 4 of Ultra's 19-point lead over GLM-5.3, and its lead over GPT 6.2 Sol shrinks from 43 to 37–39 points.
- **The length effect is not a product of these criteria.** The length slope barely changes without them (Ultra +11.2 → +10.5, GLM-5.3-Flash +11.5 → +9.7): judges favour the longer answer on accuracy, style and structure criteria too. Whether that is bias or genuine quality cannot be settled by choosing criteria; it would take a controlled experiment, such as re-judging responses rewritten to be longer or shorter with the same content.
- **Both corrections together still leave Ultra ahead under strong judges:** without depth criteria and adjusted for length it scores 59.8 under Claude and 71.3 under Nemotron 3 Ultra, but 47.0 under GLM-5.3-Flash and 51.2 under DeepSeek v4.1 Flash.

Many queries explicitly ask for comprehensive documents, so depth criteria are legitimate and stay in Score; the reduced scores are a cross-check, not a replacement.

**Does the ranking hold under other judges?** Four judges scored the same 200 queries (a stratified 20% sample, `calibration/sample_200.jsonl`):

| Judge | Ultra | GPT 6.2 Sol | Ultra, length-adjusted | GPT 6.2 Sol, length-adjusted | Rank agreement with Claude (Kendall) |
|---|---|---|---|---|---|
| Claude Sonnet 4.6 | 70.4 | 23.9 | 63.9 | 25.1 | — |
| Nemotron 3 Ultra | 80.7 | 34.6 | 74.6 | 36.4 | 0.905 |
| GLM-5.3-Flash | 54.1 | 41.6 | 48.8 | 43.0 | 0.714 |
| DeepSeek v4.1 Flash | 58.5 | 51.2 | 53.4 | 53.2 | 0.619 |

The length-adjusted columns are each model's predicted score on a query where it writes exactly as much as the baseline, from the per-model line fit described under `LengthAdjusted`; since both models are measured against the same baseline, the difference between the two is their gap at equal length. Ultra usually writes more than the baseline and GPT 6.2 Sol less, so the adjustment lowers one and raises the other. On all 1,000 queries, the Nemotron 3 Ultra judge gives 78.6 vs 35.9 (length-adjusted 73.2 vs 38.9), matching its 200-query numbers.

Every judge ranks Ultra above GPT 6.2 Sol on Score, but the size of the gap depends heavily on the judge. Claude and Nemotron 3 Ultra see a gap of about 40 points even at equal length. GLM-5.3-Flash and DeepSeek v4.1 Flash see a gap of only 7–13 points on Score, which shrinks to 0–6 points at equal length. The two Flash judges agree less with Claude on everything (they also rank Kimi 3.1 Pro first), and Nemotron 3 Ultra favours itself by about 5 points, so no judge here is neutral ground. Treat Ultra's lead over GPT 6.2 Sol as clear under strong judges but not settled, and the gaps between other close models as judge-dependent.

**Could each criterion be judged in one order only?** Every judgments file holds both orders, so keeping one of the two verdicts at random can be simulated exactly (`analysis/single_order.py`, 500 random draws). With Claude, single-order scores stay within 0.7 points of the two-order scores (standard deviation about 0.2), the 95% interval widens by only about 1–11%, and the full ranking is reproduced in 499 of 500 draws. With Nemotron 3 Ultra as judge (all 1,000 queries) the result is the same: within 1.0 point, and the ranking reproduced in 500 of 500 draws. The order has to be random for each (query, criterion): a fixed order would shift every score by 2–8 points with Claude and by up to 10 with Nemotron 3 Ultra, because position bias no longer cancels. Halving the judge calls this way loses the `Consistency%` diagnostic, but `PositionBias` can still be estimated by comparing the two halves.

## Running the benchmark

### Setup

1. Install [uv](https://docs.astral.sh/uv/). There is nothing else to install: `uv run` creates a project-local `.venv/` from `pyproject.toml` and `uv.lock` the first time you run a script.
2. Put your API key in `env.yaml` in the repository root. The file is git-ignored; make it readable only by you with `chmod 600 env.yaml`.
   ```yaml
   judge_key: <your key>
   ```
   Both scripts look for a key in this order: the `--judge_api_key` or `--api_key` flag, then the `$JUDGE_KEY` environment variable, then `judge_key` in `env.yaml`.
3. The baseline responses are included in the repository at `responses/glm_5.3.jsonl`. Every published score is relative to **this exact file**. Regenerating the baseline at temperature 1.0 would give different responses and so a different reference, so never regenerate or edit it. All other files in `responses/` are git-ignored.

### The standard run: a model on the NVIDIA inference API, judged by Claude

```bash
# 1. Generate 1,000 responses (~15 minutes per model at the default 32 workers)
uv run generate_response.py --model <api model id> --output_file responses/<name>.jsonl

# 2. Judge against the GLM-5.3 baseline with Claude Sonnet 4.6 (~50 minutes, 10,000 judge calls)
uv run evaluate_pairwise.py --candidate_file responses/<name>.jsonl --output_file judgments/<name>.jsonl

# 3. Recompute the scoreboard from every file in judgments/
uv run calculate_scores.py
```

The `<name>` you choose becomes the model's label in the results. Steps 1 and 2 can be safely interrupted: re-run the same command and it continues where it stopped, retrying anything that failed. Before a full run, it's worth doing a quick check with `--limit 20` on both steps; the full run will reuse those results.

## Running against your own models (host:port + API key)

Both the model being evaluated and the judge can be **any OpenAI-compatible chat completions server**, such as vLLM, SGLang, TGI, a hosted API or a proxy. Both scripts accept the server address in any of these forms:

| You pass | The request goes to |
|---|---|
| `10.0.0.5:8000` | `http://10.0.0.5:8000/v1/chat/completions` |
| `http://10.0.0.5:8000` | `http://10.0.0.5:8000/v1/chat/completions` |
| `https://api.example.com/v1` | `https://api.example.com/v1/chat/completions` |
| `https://api.example.com/v1/chat/completions` | unchanged |

A bare `host:port` means plain **http**. For an HTTPS server, include `https://`.

### Example: evaluating a model served by vLLM

Say the model is served with vLLM on `10.0.0.5:8000` under the name `my-org/my-model`, for example via `vllm serve my-org/my-model --port 8000`:

```bash
# 1. Generate responses from your server
uv run generate_response.py \
  --model my-org/my-model \
  --base_url 10.0.0.5:8000 \
  --api_key "$MY_SERVER_KEY" \
  --output_file responses/my_model.jsonl

# 2. Judge against the standard baseline with the standard judge (key from env.yaml)
uv run evaluate_pairwise.py \
  --candidate_file responses/my_model.jsonl \
  --output_file judgments/my_model.jsonl

# 3. Scoreboard
uv run calculate_scores.py
```

Notes for your own server:
- **No authentication?** Leave out `--api_key`. If no key is found anywhere, generation sends a placeholder key, which servers without auth accept. **Caution:** if `env.yaml` or `$JUDGE_KEY` exists, that key is sent to your server instead, because it's found first. Pass `--api_key` explicitly when that matters.
- **Model name:** `--model` must be the name your server expects, i.e. what its `/v1/models` lists.
- **Thinking:** `chat_template_kwargs={"enable_thinking": true}` is sent by default, to match how the baseline was generated. If your server rejects unknown parameters, add `--no_chat_template_kwargs`.
- **Throughput:** if your server can handle more parallel requests, raise `--num_workers` (default 32).
- **Sampling settings are part of the benchmark**, so keep them fixed for comparable scores: temperature 1.0, top_p 0.95, `max_tokens` 32768. Only `--max_tokens` is a command-line option. A model whose context window can't fit 32,768 output tokens needs nothing special: the script reduces the budget per query, as described above.

### Example: using your own judge

The judge model, server and key are all options. For instance, with a judge served on `10.0.0.7:8001`:

```bash
uv run evaluate_pairwise.py \
  --candidate_file responses/my_model.jsonl \
  --output_file judgments_myjudge/my_model.jsonl \
  --judge_model my-judge-model \
  --judge_url 10.0.0.7:8001 \
  --judge_api_key "$MY_JUDGE_KEY"
```

- **Keep judges separate.** Scores from different judges are **not comparable**, so write their judgments to a separate directory and score it separately:
  ```bash
  uv run calculate_scores.py --judgment_dir judgments_myjudge --output_excel scores_myjudge.xlsx
  ```
- **No authentication?** Omit `--judge_api_key`. If no key is found, the judge client sends no `Authorization` header. The same caution as above applies: a key in `env.yaml` or `$JUDGE_KEY` would be sent if present.
- **Thinking judges:** for reasoning models such as Nemotron 3.5, keep `--judge_max_tokens` large. The default of 16384 is enough, because their hidden reasoning counts toward the limit. Replies cut off at the limit are retried, and the log tells you to raise it if that happens often.
- **Other judge options:** `--judge_temperature` (default 1.0) and `--judge_top_p` (not sent by default).

### Example: using a different baseline

```bash
uv run evaluate_pairwise.py \
  --candidate_file responses/my_model.jsonl \
  --baseline_file responses/other_baseline.jsonl \
  --output_file judgments_vs_other/my_model.jsonl
```

The baseline's responses must have been generated with the step 1 settings. Scores against different baselines are on different scales: keep them in separate directories and only compare models judged against the same baseline file.

### All options

`generate_response.py`

| Flag | Default | Meaning |
|---|---|---|
| `--model` | (required) | Model name as the server expects it |
| `--output_file` | (required) | Responses file to write or resume |
| `--base_url` | `https://inference-api.nvidia.com/v1` | Server address, in any form from the table above |
| `--api_key` | `$JUDGE_KEY`, then `env.yaml`, then a placeholder | API key for the server |
| `--query_file` | `./benchmark_query/benchmark_all.jsonl` | Queries to answer |
| `--max_tokens` | 32768 | Maximum output tokens, including hidden reasoning |
| `--num_workers` | 32 | Concurrent requests |
| `--limit` | all | Only the first N queries by index |
| `--no_chat_template_kwargs` | off | Don't send `enable_thinking` |
| `--context_window` | read from the server's error | Model context length; only needed if the server's overflow error doesn't state it |

`evaluate_pairwise.py`

| Flag | Default | Meaning |
|---|---|---|
| `--candidate_file` | (required) | Responses of the model being evaluated |
| `--output_file` | (required) | Judgments file to write or resume |
| `--baseline_file` | `./responses/glm_5.3.jsonl` | Baseline responses |
| `--candidate_name` / `--baseline_name` | File name without `.jsonl` | Labels shown in the results |
| `--judge_model` | `aws/anthropic/bedrock-claude-sonnet-4-6` | Judge model name |
| `--judge_url` | `https://inference-api.nvidia.com/v1` | Judge server, in any form from the table above |
| `--judge_api_key` | `$JUDGE_KEY`, then `env.yaml` | Judge API key |
| `--judge_temperature` | 1.0 | Judge sampling temperature |
| `--judge_top_p` | not sent | Judge top_p |
| `--judge_max_tokens` | 16384 | Judge output limit, including hidden reasoning |
| `--query_criteria_file` | `./benchmark_query/benchmark_all.jsonl` | Queries and their criteria |
| `--num_workers` | 32 | Queries judged at once. Each runs its 10 calls in sequence, so this is also the maximum number of judge requests in flight |
| `--limit` | all | Only the first N queries by index |

`calculate_scores.py`

| Flag | Default | Meaning |
|---|---|---|
| `--judgment_dir` | `./judgments` | Directory of judgments files; each `.jsonl` becomes one row |
| `--output_excel` | `./scores.xlsx` | Where to write the table |
| `--benchmark_file` | `./benchmark_query/benchmark_all.jsonl` | Source of the domain labels |
| `--requirement_dir` | `./benchmark_query/requirement` | Source of the style, format and length subsets |
| `--n_bootstrap` / `--seed` | 2000 / 0 | Bootstrap settings for the confidence interval |

## File formats

**Responses** (`responses/<model>.jsonl`), one line per query:

```json
{"index": 1, "response": "…", "finish_reason": "stop"}
```

`finish_reason` is `stop`, `length` (hit `max_tokens`), `content_filter` (stopped by the provider's filter) or `context_window_exceeded` (the query doesn't fit in the model's context window). A `"max_tokens"` field appears only when the output budget was reduced to fit the context window. Only `index` and `response` are required. Responses produced by other tools work as long as they follow this format.

**Judgments** (`judgments/<model>.jsonl`), one line per query:

```json
{
  "candidate": "glm_5.3_flash", "baseline": "glm_5.3", "judge": "aws/anthropic/bedrock-claude-sonnet-4-6",
  "index": 1, "candidate_chars": 3343, "baseline_chars": 2964,
  "candidate_finish_reason": "stop", "baseline_finish_reason": "stop",
  "judgments": {
    "论文结构完整性与学术规范": [
      {"order": "candidate_first", "verdict": "A>B", "candidate_score": 0.75, "reason": "…"},
      {"order": "baseline_first",  "verdict": "B>A", "candidate_score": 0.75, "reason": "…"}
    ],
    "…": "4 more criteria"
  }
}
```

The judge's full reasoning for every verdict is kept, so you can always check why a model won or lost a given comparison. A judgment with no valid verdict after 5 attempts is stored as `{"order": "…", "verdict": null, "candidate_score": null, "reason": null, "error": "no_valid_verdict"}`. `candidate_finish_reason` and `baseline_finish_reason` copy each response's `finish_reason` (null if its file doesn't record one); judgments made before these fields existed lack them.

## Design notes and caveats

- **Choosing the baseline.** A weak baseline makes every model score near 100, and the benchmark saturates again. The baseline should be strong enough that good models land roughly between 40 and 60. GLM-5.3 is the current baseline. It is stronger than the alternative considered, GLM-5.3-Flash (which scores 43.9 against it), so models better than Flash still have room above 50. Avoid a baseline from the same family as the judge, because LLM judges tend to favour their own family's writing.
- **Position bias and sensitivity.** Judging both orders removes position bias from the score but not the noise it causes. With Claude Sonnet 4.6, about 40% of (query, criterion) pairs flip when the order is swapped, and those pairs average out to about 50. They carry almost no information and pull every score toward 50. For GLM-5.3-Flash, the gap from 50 is 6.1 points over all pairs but 9.7 points over the pairs where both orders agreed. Rankings are unaffected; with 1,000 queries the 95% interval is about ±1 point, so gaps of 2–3 points are still clearly resolved. The prompt was frozen rather than tuned for this, because any change would mean re-judging every model.
- **Length bias.** Pairwise judges are known to prefer longer answers. The prompt explicitly tells the judge not to reward length for its own sake, and the median lengths are reported for every run so you can check. `LengthAdjusted` and `LengthSlope` measure how much length is driving each score. They are similar in spirit to AlpacaEval's length-controlled win rate, but use a simpler per-model fit. [Robustness checks](#robustness-checks) goes further: matched-length subsets, depth-seeking criteria, and the same comparison under four judges.
- **Judge noise.** The judge samples at temperature 1.0 and judges each (criterion, order) once. Rely on the confidence interval, not the decimal places of Score. Subdomain scores rest on about 10 queries each and should be read as hints.
- **Comparability.** A score is defined by four things: the queries and criteria, the baseline responses file, the judge model, and the judging prompt. Change any of them and scores are no longer comparable with earlier results.

## Repository layout

```
generate_response.py   step 1: generate responses from any OpenAI-compatible server
evaluate_pairwise.py   step 2: pairwise judging, 5 criteria x 2 orders, 5-point verdicts
calculate_scores.py    step 3: scores, bootstrap CIs, diagnostics, domain and requirement breakdowns
judge.py               judge client: endpoint handling, retries, preflight check
prompt.py              the (frozen) pairwise judging prompt
common.py              JSONL I/O with crash-safe resume, API key lookup, URL handling, reasoning-trace removal
benchmark_query/       queries, criteria and requirement subsets from WritingBench v1 (unchanged)
responses/             model responses (git-ignored, except the baseline glm_5.3.jsonl)
judgments/             judge outputs (git-ignored)
analysis/              robustness checks: single-order judging, length bias across judges, scores without depth criteria (with the criterion labels)
calibration/           judge calibration: the 200-query sample and compare_judges.py
env.yaml               your API key (git-ignored; create it yourself)
```

## Credit and license

The queries, criteria and requirement subsets, and the original absolute evaluation design, come from **WritingBench** (Wu et al., 2025, [arXiv:2503.05244](https://arxiv.org/abs/2503.05244), [GitHub](https://github.com/X-PLUG/WritingBench)), released under the Apache License 2.0 included in this repository. v2 adds the comparative judging and scoring.

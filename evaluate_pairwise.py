"""
WritingBench v2 pairwise judging.

For every query, each of its 5 criteria is judged twice by the judge model: once with the
candidate's response shown as Response A and the baseline's as Response B, and once swapped.
Each judgment is a 5-point verdict (A>>B, A>B, A=B, B>A, B>>A), stored together with the
candidate's preference score for it (1.0 = strong win ... 0.0 = strong loss). A judgment whose
judge replies never contained a valid verdict is stored with verdict and candidate_score null;
calculate_scores.py leaves those criteria out and reports how often it happened.
calculate_scores.py turns these into the final scores.
"""
import argparse
import concurrent.futures
import json
import os
import re

from tqdm import tqdm

from common import (load_existing_output, load_jsonl, model_name_from_path, rewrite_output,
                    save_output, strip_thinking)
from judge import (DEFAULT_JUDGE_MODEL, DEFAULT_JUDGE_URL, DEFAULT_KEY_ENV, FatalJudgeError,
                   JudgeClient)
from prompt import pairwise_prompt, pairwise_system

# How strongly each verdict favours Response A
VERDICT_PREFERENCE_A = {"A>>B": 1.0, "A>B": 0.75, "A=B": 0.5, "B>A": 0.25, "B>>A": 0.0}
CANDIDATE_FIRST = "candidate_first"  # candidate is Response A
BASELINE_FIRST = "baseline_first"    # candidate is Response B
ORDERS = (CANDIDATE_FIRST, BASELINE_FIRST)


def candidate_score(verdict, order):
    """
    Converts a verdict into the candidate's preference score: 1.0 strong win, 0.75 win,
    0.5 tie, 0.25 loss, 0.0 strong loss.
    """
    preference_a = VERDICT_PREFERENCE_A[verdict]
    return preference_a if order == CANDIDATE_FIRST else 1.0 - preference_a


def normalize_verdict(verdict):
    """
    Accepts minor formatting variations ("A > B", "a>>b", "A==B") of the five verdicts.
    Returns the canonical verdict, or None if it is not one of them.
    """
    if not isinstance(verdict, str):
        return None
    v = re.sub(r"\s+", "", verdict).upper().replace("==", "=")
    return v if v in VERDICT_PREFERENCE_A else None


def parse_judgment(reply):
    """
    Extracts {"reason": ..., "verdict": ...} from a judge reply. The reply is usually just the
    JSON (optionally in a ```json fence), but the judge sometimes reasons in prose first and puts
    the JSON at the end, so the last fenced block, or failing that the last parseable {...}
    object, is used. Returns the parsed dict with a canonical verdict, or None if not found.
    """
    # strict=False tolerates raw newlines/tabs inside the "reason" string
    decoder = json.JSONDecoder(strict=False)
    candidates = []
    try:
        candidates.append(decoder.decode(reply.strip().strip('`').removeprefix('json').strip()))
    except json.JSONDecodeError:
        pass
    # The final answer comes after any reasoning, so search from the end of the reply
    for block in reversed(re.findall(r"```(?:json)?\s*(.*?)```", reply, re.DOTALL)):
        try:
            candidates.append(decoder.decode(block.strip()))
        except json.JSONDecodeError:
            continue
    pos = reply.rfind("{")
    while pos != -1:
        try:
            candidates.append(decoder.raw_decode(reply, pos)[0])
        except json.JSONDecodeError:
            pass
        pos = reply.rfind("{", 0, pos)

    for result in candidates:
        if not isinstance(result, dict) or not isinstance(result.get("reason"), str):
            continue
        verdict = normalize_verdict(result.get("verdict"))
        if verdict is not None:
            return {"verdict": verdict, "reason": result["reason"]}

    # Fallback for JSON the judge broke, e.g. an unquoted reason or unescaped quotes inside it:
    # the verdict field is short and unambiguous, so read it directly rather than paying for a
    # re-judge. The last occurrence wins, matching the answer-comes-last convention above.
    verdict_matches = re.findall(r'"verdict"\s*:\s*"([^"\n]{1,12})"', reply)
    if verdict_matches:
        verdict = normalize_verdict(verdict_matches[-1])
        if verdict is not None:
            reason = re.search(r'"reason"\s*:\s*(.*?),?\s*"verdict"\s*:', reply, re.DOTALL)
            reason_text = reason.group(1).strip().strip('"') if reason else reply.strip()
            return {"verdict": verdict, "reason": reason_text}
    return None


class PairwiseJudge(object):
    def __init__(self, client: JudgeClient, max_parse_attempts: int = 5):
        self.client = client
        self.max_parse_attempts = max_parse_attempts

    def judge(self, query, criterion, response_a, response_b):
        """
        Asks the judge to compare two responses on one criterion. Malformed replies are
        re-requested up to max_parse_attempts times; if none of them holds a valid verdict,
        returns None so the judgment is recorded as unusable instead of failing the query.
        """
        prompt = pairwise_prompt.format(
            query=query,
            criterion=json.dumps(criterion, ensure_ascii=False, indent=2),
            response_a=response_a,
            response_b=response_b,
        )
        messages = [
            {"role": "system", "content": pairwise_system},
            {"role": "user", "content": prompt},
        ]
        for _ in range(self.max_parse_attempts):
            reply = self.client.chat(messages)
            result = parse_judgment(reply)
            if result is not None:
                return result
            print("No valid verdict found in judge reply:", repr(reply[:200]))
        print(f"No valid verdict after {self.max_parse_attempts} replies; recording this judgment as unusable")
        return None


def judge_query(judge, index, query, criteria, candidate, baseline, meta):
    """
    Judges one query: every criterion in both orders. Runs inside a worker thread.
    candidate and baseline are {"text", "finish_reason"} for this query.
    """
    candidate_text, baseline_text = candidate["text"], baseline["text"]
    record = dict(meta)
    record.update({
        "index": index,
        "candidate_chars": len(candidate_text),
        "baseline_chars": len(baseline_text),
        # How each response ended at generation ("stop", "length" = hit max_tokens, ...);
        # None if the responses file does not record it
        "candidate_finish_reason": candidate["finish_reason"],
        "baseline_finish_reason": baseline["finish_reason"],
        "judgments": {},
    })
    for criterion in criteria:
        results = []
        for order in ORDERS:
            if order == CANDIDATE_FIRST:
                response_a, response_b = candidate_text, baseline_text
            else:
                response_a, response_b = baseline_text, candidate_text
            result = judge.judge(query, criterion, response_a, response_b)
            if result is None:
                results.append({"order": order, "verdict": None, "candidate_score": None,
                                "reason": None, "error": "no_valid_verdict"})
                continue
            results.append({
                "order": order,
                "verdict": result["verdict"],
                "candidate_score": candidate_score(result["verdict"], order),
                "reason": result["reason"],
            })
        record["judgments"][criterion["name"]] = results
    return record


def load_responses(path):
    """
    Loads a responses file into {index: {"text": response with any thinking trace removed,
    "finish_reason": as recorded at generation, or None}}.
    """
    return {r["index"]: {"text": strip_thinking(r["response"]), "finish_reason": r.get("finish_reason")}
            for r in load_jsonl(path)}


def check_resume_compatible(records, meta, out_file):
    """
    Refuses to append to an output file that was produced with a different candidate,
    baseline or judge, which would silently mix incomparable judgments.
    """
    for record in records:
        for key, value in meta.items():
            if record.get(key) != value:
                raise SystemExit(
                    f"{out_file} already contains judgments with {key}={record.get(key)!r}, "
                    f"but this run uses {key}={value!r}. Use a different --output_file."
                )


def process(judge, args):
    queries = {r["index"]: r for r in load_jsonl(args.query_criteria_file)}
    candidate = load_responses(args.candidate_file)
    baseline = load_responses(args.baseline_file)
    meta = {
        "candidate": args.candidate_name or model_name_from_path(args.candidate_file),
        "baseline": args.baseline_name or model_name_from_path(args.baseline_file),
        "judge": args.judge_model,
    }

    indices = sorted(queries)
    if args.limit:
        indices = indices[:args.limit]
    missing_candidate = [i for i in indices if i not in candidate]
    missing_baseline = [i for i in indices if i not in baseline]
    if missing_candidate:
        print(f"Skipping {len(missing_candidate)} queries with no candidate response: {missing_candidate[:20]}")
    if missing_baseline:
        print(f"Skipping {len(missing_baseline)} queries with no baseline response: {missing_baseline[:20]}")
    indices = [i for i in indices if i in candidate and i in baseline]

    records = load_existing_output(args.output_file)
    check_resume_compatible(records, meta, args.output_file)
    done_indices = {record["index"] for record in records}
    pending = [i for i in indices if i not in done_indices]
    if done_indices:
        print(f"Resuming: {len(indices) - len(pending)}/{len(indices)} already judged in {args.output_file}")

    print(f"Candidate: {meta['candidate']}  |  Baseline: {meta['baseline']}  |  Judge: {judge.client.describe()}")
    failed = []
    cnt = len(records)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers)
    try:
        future_to_index = {
            executor.submit(
                judge_query, judge, i, queries[i]["query"], queries[i]["checklist"],
                candidate[i], baseline[i], meta,
            ): i
            for i in pending
        }
        with tqdm(total=len(indices), initial=len(indices) - len(pending), desc=f"Judging {meta['candidate']} vs {meta['baseline']}") as pbar:
            for future in concurrent.futures.as_completed(future_to_index):
                try:
                    record = future.result()
                except FatalJudgeError as e:
                    print(f"Fatal judge error, stopping: {e}")
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit(1)
                except Exception as e:
                    # Leave it unsaved so a re-run retries it
                    print(f"Index {future_to_index[future]} failed: {e}")
                    failed.append(future_to_index[future])
                else:
                    save_output([record], args.output_file)
                    cnt += 1
                pbar.update()
    except KeyboardInterrupt:
        print("Interrupted; completed judgments are saved. Re-run the same command to resume.")
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown()

    # Records are appended in completion order; restore index order for the final file
    records = load_existing_output(args.output_file)
    rewrite_output(sorted(records, key=lambda r: r["index"]), args.output_file)

    if failed:
        print(f"{len(failed)} queries failed to judge (indices: {sorted(failed)}). Re-run the same command to retry them.")
    print(f"CNT: {cnt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Judge a candidate model's responses against a baseline's, per criterion and in both orders.")
    parser.add_argument("--query_criteria_file", type=str, default="./benchmark_query/benchmark_all.jsonl", help="Queries with their per-query criteria (checklist).")
    parser.add_argument("--candidate_file", type=str, required=True, help="Responses of the model being evaluated (JSONL of {index, response}).")
    parser.add_argument("--baseline_file", type=str, default="./responses/glm_5.3.jsonl", help="Responses of the baseline model.")
    parser.add_argument("--output_file", type=str, required=True, help="Where to write the judgments (JSONL). Re-running resumes it.")
    parser.add_argument("--candidate_name", type=str, default=None, help="Label for the candidate (default: candidate file name).")
    parser.add_argument("--baseline_name", type=str, default=None, help="Label for the baseline (default: baseline file name).")
    parser.add_argument("--judge_model", type=str, default=DEFAULT_JUDGE_MODEL, help="Judge model name as the endpoint expects it.")
    parser.add_argument("--judge_url", type=str, default=DEFAULT_JUDGE_URL, help="OpenAI-compatible endpoint: host:port, a base URL such as https://host/v1, or a full /chat/completions URL.")
    parser.add_argument("--judge_api_key", type=str, default=None, help=f"API key for the judge (default: ${DEFAULT_KEY_ENV}, then judge_key in env.yaml). Prefer those to keep keys out of shell history.")
    parser.add_argument("--judge_temperature", type=float, default=1.0, help="Judge sampling temperature.")
    parser.add_argument("--judge_top_p", type=float, default=None, help="Judge top_p (unset by default; newer Claude models reject temperature and top_p together).")
    parser.add_argument("--judge_max_tokens", type=int, default=16384, help="Maximum tokens per judge reply, including any hidden reasoning tokens of thinking models.")
    parser.add_argument("--num_workers", type=int, default=32, help="Number of queries judged concurrently.")
    parser.add_argument("--limit", type=int, default=None, help="Only judge the first N queries (by index), e.g. for a smoke test.")
    args = parser.parse_args()

    client = JudgeClient(
        model=args.judge_model,
        url=args.judge_url,
        api_key=args.judge_api_key,
        temperature=args.judge_temperature,
        top_p=args.judge_top_p,
        max_tokens=args.judge_max_tokens,
    )
    try:
        client.preflight()
    except Exception as e:
        raise SystemExit(f"Judge preflight check failed for {client.describe()}: {e}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    process(PairwiseJudge(client), args)

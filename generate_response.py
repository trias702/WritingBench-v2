import json
import os
import re
import argparse
from tqdm import tqdm
import openai
from openai import OpenAI
import concurrent.futures

from common import load_existing_output, normalize_base_url, resolve_api_key, rewrite_output, save_output


def load_file(file_name):
    """
    Loads JSONL lines from a file into a list of dictionaries.
    """
    if os.path.isfile(file_name):
        with open(file_name, 'r', encoding='utf-8') as f:
            records = [json.loads(line) for line in f]
            return records, len(records)
    return [], 0


# === Your code here ===

# A request whose prompt plus max_tokens exceeds the model's context window is retried with
# max_tokens reduced to what fits (the default output budget, or the maximum allowed if less). The margin absorbs small differences in how servers count tokens.
# A query that does not fit at all (or leaves under MIN_OUTPUT_BUDGET tokens) is recorded as
# an empty response with finish_reason "context_window_exceeded".
CONTEXT_ERROR_MARKERS = ("context length", "context window", "contextwindowexceeded")
CONTEXT_SAFETY_MARGIN = 64
MIN_OUTPUT_BUDGET = 256


def is_context_window_error(e):
    return isinstance(e, openai.BadRequestError) and any(m in str(e).lower() for m in CONTEXT_ERROR_MARKERS)


def context_window_from_error(e, args):
    """
    The model's context length: --context_window if given, else parsed from the server's
    error message: vLLM / OpenAI style "maximum context length is N tokens", or LiteLLM's
    pre-call check "Max Input Tokens=N".
    """
    if args.context_window:
        return args.context_window
    m = re.search(r"maximum context length is (\d+)|Max Input Tokens=(\d+)", str(e))
    return int(m.group(1) or m.group(2)) if m else None


def request_kwargs(args, messages, max_tokens):
    return dict(
        model=args.model,
        messages=messages,
        temperature=1.0,
        top_p=0.95,
        max_tokens=max_tokens,
        # Turns on thinking for chat templates that support it (vLLM, SGLang, NVIDIA API);
        # --no_chat_template_kwargs omits it for servers that reject unknown parameters
        extra_body=None if args.no_chat_template_kwargs else {"chat_template_kwargs": {"enable_thinking": True}},
        timeout=120,
    )


def count_prompt_tokens(client, args, messages):
    """
    Exact prompt size as the server counts it (chat template included), from a 1-token request.
    """
    completion = client.chat.completions.create(**request_kwargs(args, messages, 1))
    return completion.usage.prompt_tokens


def stream_completion(client, args, messages, max_tokens):
    completion = client.chat.completions.create(stream=True, **request_kwargs(args, messages, max_tokens))
    responses = []
    finish_reason = None
    for chunk in completion:
        # Some endpoints send a final chunk with no choices (e.g. carrying usage stats)
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content is not None:
            responses.append(choice.delta.content)
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason
    # "length" means the reply hit max_tokens; with thinking enabled the hidden reasoning
    # counts toward that budget, so the visible answer may be cut short or even empty
    return "".join(responses), finish_reason


def writer(content, args):
    """
    Generates one response. Returns (response, finish_reason, content, max_tokens used).
    """
    try:
        client = OpenAI(
            base_url=normalize_base_url(args.base_url),
            # The OpenAI client refuses to start without a key; servers without auth accept any value
            api_key=resolve_api_key(args.api_key) or "EMPTY",
        )
        messages = [{"role": "user", "content": content["query"]}]
        try:
            response, finish_reason = stream_completion(client, args, messages, args.max_tokens)
            return response, finish_reason, content, args.max_tokens
        except openai.BadRequestError as e:
            if not is_context_window_error(e):
                raise
            context_window = context_window_from_error(e, args)
            if context_window is None:
                raise
            try:
                budget = min(args.max_tokens, context_window - count_prompt_tokens(client, args, messages) - CONTEXT_SAFETY_MARGIN)
            except openai.BadRequestError as probe_error:
                if not is_context_window_error(probe_error):
                    raise
                budget = 0  # even a 1-token reply does not fit: the query alone exceeds the window
            if budget < MIN_OUTPUT_BUDGET:
                # The model cannot take this query at all. Record it as a failed (empty) response,
                # so it loses its comparisons, rather than silently dropping the query
                print(f"Index {content['index']}: query does not fit in the {context_window}-token context window; "
                      f"recording an empty response (finish_reason=context_window_exceeded)")
                return "", "context_window_exceeded", content, 0
            print(f"Index {content['index']}: prompt + max_tokens={args.max_tokens} exceeds the {context_window}-token "
                  f"context window; retrying with max_tokens={budget}")
            response, finish_reason = stream_completion(client, args, messages, budget)
            return response, finish_reason, content, budget

    except Exception as e:
        print(f"error: {e}")
        raise

def process(id_query_map, out_file, args):
    records = load_existing_output(out_file)
    done_indices = {record["index"] for record in records}
    cnt = len(records)
    contents, _ = load_file(id_query_map)
    if args.limit:
        contents = sorted(contents, key=lambda c: c["index"])[:args.limit]
    input_cnt = len(contents)
    pending = [content for content in contents if content["index"] not in done_indices]
    if done_indices:
        print(f"Resuming: {input_cnt - len(pending)}/{input_cnt} already completed in {out_file}")

    failed = []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers)
    try:
        # Submit only the queries that don't have a saved response yet
        future_to_index = {executor.submit(writer, content, args): content["index"] for content in pending}

        with tqdm(total=input_cnt, initial=input_cnt - len(pending), desc=f"Processing {os.path.basename(id_query_map)}") as pbar:
            for future in concurrent.futures.as_completed(future_to_index):
                try:
                    response, finish_reason, content, max_tokens_used = future.result()
                except Exception:
                    # writer() already printed the error; leave it unsaved so a re-run retries it
                    failed.append(future_to_index[future])
                    pbar.update()
                    continue

                if response is not None:
                    # Persist each response immediately so an interrupted run can resume from here
                    if finish_reason != "stop" or not response.strip():
                        print(f"Index {content['index']}: finish_reason={finish_reason}, {len(response)} chars saved")
                    record = {"index": content["index"], "response": response, "finish_reason": finish_reason}
                    if max_tokens_used != args.max_tokens:
                        # Output budget was reduced to fit the model's context window
                        record["max_tokens"] = max_tokens_used
                    save_output([record], out_file)
                    cnt += 1
                else:
                    failed.append(content["index"])
                pbar.update()
    except KeyboardInterrupt:
        print("Interrupted; completed responses are saved. Re-run the same command to resume.")
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown()

    # Responses are appended in completion order; restore index order for the final file
    records = load_existing_output(out_file)
    rewrite_output(sorted(records, key=lambda kk: kk['index']), out_file)

    if failed:
        print(f"{len(failed)} queries failed (indices: {sorted(failed)}). Re-run the same command to retry them.")
    print(f"CNT: {cnt}")
    return

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Process lines from an input file.")
    parser.add_argument("--query_file", type=str, default="./benchmark_query/benchmark_all.jsonl", help="Path to the query file.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output file.")
    parser.add_argument("--model", type=str, required=True, help="Model name as the endpoint expects it")
    parser.add_argument("--base_url", type=str, default="https://inference-api.nvidia.com/v1", help="OpenAI-compatible endpoint: host:port, a base URL such as http://host:8000/v1, or a full /chat/completions URL")
    parser.add_argument("--api_key", type=str, default=None, help="API key (default: $JUDGE_KEY, then judge_key in env.yaml, else a placeholder for servers without auth)")
    parser.add_argument("--max_tokens", type=int, default=32768, help="Maximum number of tokens to generate, including hidden reasoning (benchmark standard: 32768)")
    parser.add_argument("--num_workers", type=int, default=32, help="Number of concurrent generation requests")
    parser.add_argument("--limit", type=int, default=None, help="Only generate for the first N queries (by index), e.g. for a smoke test")
    parser.add_argument("--context_window", type=int, default=None, help="Model context length in tokens. Only needed if the server's context-overflow error does not state it; used to shrink max_tokens for prompts that would not otherwise fit")
    parser.add_argument("--no_chat_template_kwargs", action="store_true", help="Do not send chat_template_kwargs={enable_thinking: true} (for servers that reject it)")

    args = parser.parse_args()

    process(args.query_file, args.output_file, args)


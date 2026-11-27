import json
import os
import argparse
from tqdm import tqdm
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

def writer(content, args):
    try:
        client = OpenAI(
            base_url=normalize_base_url(args.base_url),
            # The OpenAI client refuses to start without a key; servers without auth accept any value
            api_key=resolve_api_key(args.api_key) or "EMPTY",
        )

        completion = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": content["query"]}],
            temperature=1.0,
            top_p=0.95,
            max_tokens=args.max_tokens,
            # Turns on thinking for chat templates that support it (vLLM, SGLang, NVIDIA API);
            # --no_chat_template_kwargs omits it for servers that reject unknown parameters
            extra_body=None if args.no_chat_template_kwargs else {"chat_template_kwargs": {"enable_thinking": True}},
            stream=True,
            timeout=120,
        )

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
        response = "".join(responses)

        # "length" means the reply hit max_tokens; with thinking enabled the hidden reasoning
        # counts toward that budget, so the visible answer may be cut short or even empty
        return response, finish_reason, content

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
                    response, finish_reason, content = future.result()
                except Exception:
                    # writer() already printed the error; leave it unsaved so a re-run retries it
                    failed.append(future_to_index[future])
                    pbar.update()
                    continue

                if response is not None:
                    # Persist each response immediately so an interrupted run can resume from here
                    if finish_reason != "stop" or not response.strip():
                        print(f"Index {content['index']}: finish_reason={finish_reason}, {len(response)} chars saved")
                    save_output([{"index": content["index"], "response": response, "finish_reason": finish_reason}], out_file)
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
    parser.add_argument("--max_tokens", type=int, default=16384, help="Maximum number of tokens to generate")
    parser.add_argument("--num_workers", type=int, default=32, help="Number of concurrent generation requests")
    parser.add_argument("--limit", type=int, default=None, help="Only generate for the first N queries (by index), e.g. for a smoke test")
    parser.add_argument("--no_chat_template_kwargs", action="store_true", help="Do not send chat_template_kwargs={enable_thinking: true} (for servers that reject it)")

    args = parser.parse_args()

    process(args.query_file, args.output_file, args)


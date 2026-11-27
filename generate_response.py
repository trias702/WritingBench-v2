import json
import os
import argparse
from tqdm import tqdm
from openai import OpenAI
import concurrent.futures

from common import load_existing_output, resolve_api_key, rewrite_output, save_output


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
            base_url=args.base_url,
            api_key=resolve_api_key(args.api_key),
        )

        completion = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": content["query"]}],
            temperature=1.0,
            top_p=0.95,
            max_tokens=args.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            stream=True,
            timeout=120,
        )

        responses = []
        for chunk in completion:
          if chunk.choices[0].delta.content is not None:
            responses.append(chunk.choices[0].delta.content)
        response = "".join(responses)

        return response, content

    except Exception as e:
        print(f"error: {e}")
        raise

def process(id_query_map, out_file, args):
    records = load_existing_output(out_file)
    done_indices = {record["index"] for record in records}
    cnt = len(records)
    contents, input_cnt = load_file(id_query_map)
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
                    response, content = future.result()
                except Exception:
                    # writer() already printed the error; leave it unsaved so a re-run retries it
                    failed.append(future_to_index[future])
                    pbar.update()
                    continue

                if response is not None:
                    # Persist each response immediately so an interrupted run can resume from here
                    save_output([{"index": content["index"], "response": response}], out_file)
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
    parser.add_argument("--base_url", type=str, default="https://inference-api.nvidia.com", help="OpenAI-compatible endpoint to generate from")
    parser.add_argument("--api_key", type=str, default=None, help="API key (default: $JUDGE_KEY, then judge_key in env.yaml)")
    parser.add_argument("--max_tokens", type=int, default=16384, help="Maximum number of tokens to generate")
    parser.add_argument("--num_workers", type=int, default=32, help="Number of concurrent generation requests")

    args = parser.parse_args()

    process(args.query_file, args.output_file, args)


"""
Labels every benchmark criterion by whether it rewards *more content* by design.

Each criterion (name + description, together with its query for context) is classified by an LLM
into one of:
  open_depth         rewards open-ended depth, detail, richness, breadth or comprehensiveness:
                     a response can always score higher by saying more
  required_coverage  rewards covering elements the query explicitly asks for (named sections,
                     listed points, requested items); fully satisfied once they are all present
  other              anything else: accuracy, relevance, style and tone, structure and format,
                     length limits, clarity, creativity, practicality, ...

Output: one JSON line per criterion, {"index", "name", "label", "keyword"}, where keyword is a
strict name-only keyword match for comparison. Re-running resumes where it stopped.
Used by score_without_depth.py.
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load_jsonl  # noqa: E402
from judge import DEFAULT_JUDGE_URL, JudgeClient  # noqa: E402

LABELS = ("open_depth", "required_coverage", "other")

# Strict keyword match on the criterion *name* only
NAME_DEPTH = re.compile(
    r"depth|in-depth|detail|thorough|comprehensive|completeness|richness|elaborat|extensive|"
    r"exhaustive|substantive|coverage|breadth|"
    r"深入|深度|详细|详尽|详实|翔实|全面|丰富|充分|完整|完备|细致",
    re.I,
)

SYSTEM = "You classify evaluation criteria for a writing benchmark. Reply with JSON only."

PROMPT = """A writing task and one of its grading criteria are shown below. Classify the criterion:

- "open_depth": the criterion mainly rewards open-ended depth, detail, richness, breadth or
  comprehensiveness of content, so that a response can keep scoring higher by saying more
  (e.g. "depth of analysis", "richness of detail", "comprehensive coverage of the topic").
- "required_coverage": the criterion mainly checks that elements the task explicitly asks for are
  all present (named sections, listed points, requested items). It is fully satisfied once they
  are all there, and saying more beyond them does not help.
- "other": the criterion mainly rewards something else, such as accuracy, relevance, logic,
  style or tone, structure or format, a length limit, clarity, creativity or practicality.

Choose the single best label.

** Task (may be truncated) **
{query}

** Criterion **
Name: {name}
Description: {description}

Reply with exactly: {{"label": "open_depth" | "required_coverage" | "other"}}"""


def parse(reply):
    for m in reversed(re.findall(r'"label"\s*:\s*"([a-z_]+)"', reply)):
        if m in LABELS:
            return m
    return None


def classify(client, index, query, crit):
    prompt = PROMPT.format(query=query[:3000], name=crit["name"], description=crit.get("criteria_description", ""))
    for _ in range(5):
        label = parse(client.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]))
        if label:
            break
    return {"index": index, "name": crit["name"], "label": label,
            "keyword": bool(NAME_DEPTH.search(crit["name"]))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--query_file", default="./benchmark_query/benchmark_all.jsonl")
    p.add_argument("--output_file", default="./analysis/criteria_labels.jsonl")
    p.add_argument("--model", default="nvidia/zai-org/glm-5.3-flash")
    p.add_argument("--url", default=DEFAULT_JUDGE_URL)
    p.add_argument("--num_workers", type=int, default=32)
    args = p.parse_args()

    done = set()
    if os.path.exists(args.output_file):
        done = {(r["index"], r["name"]) for r in load_jsonl(args.output_file) if r.get("label")}
    todo = [(q["index"], q["query"], c) for q in load_jsonl(args.query_file) for c in q["checklist"]
            if (q["index"], c["name"]) not in done]
    print(f"{len(done)} already labelled, {len(todo)} to go")
    client = JudgeClient(model=args.model, url=args.url, api_key=None, temperature=0.0, max_tokens=4096)
    with open(args.output_file, "a", encoding="utf-8") as out, \
            concurrent.futures.ThreadPoolExecutor(args.num_workers) as ex:
        futures = [ex.submit(classify, client, i, q, c) for i, q, c in todo]
        for n, f in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                r = f.result()
            except Exception as e:
                print("failed:", e)
                continue
            if r["label"]:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
            if n % 500 == 0:
                print(f"{n}/{len(todo)}")


if __name__ == "__main__":
    main()

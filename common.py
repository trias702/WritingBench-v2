"""
Shared helpers: JSONL I/O with crash-safe resume, and response cleanup.
"""
import json
import os


def load_jsonl(file_name):
    """
    Loads every record of a JSONL file into a list of dicts.
    """
    with open(file_name, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def save_output(output, file_name):
    """
    Appends records to a JSONL file and forces them to disk, so a killed process loses at most
    the record being written.
    """
    with open(file_name, 'a', encoding='utf-8', newline="\n") as f:
        for record in output:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def rewrite_output(records, file_name):
    """
    Atomically replaces the output file with the given records.
    """
    tmp_file = file_name + ".tmp"
    with open(tmp_file, 'w', encoding='utf-8', newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    os.replace(tmp_file, file_name)


def load_existing_output(file_name):
    """
    Loads already-completed records from a (possibly partially written) output file.
    Lines that fail to parse, e.g. a truncated final line left behind by a killed
    process, are dropped and the file is rewritten so new records append cleanly.
    """
    if not os.path.isfile(file_name):
        return []
    records, corrupted = [], 0
    with open(file_name, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                corrupted += 1
    if corrupted:
        print(f"Dropping {corrupted} corrupted line(s) from {file_name}")
        rewrite_output(records, file_name)
    return records


def strip_thinking(text):
    """
    Removes a reasoning trace that some models emit before their answer, keeping only the text
    after the first "</think>". Only the final answer is judged.
    """
    marker = "</think>"
    pos = text.find(marker)
    if pos != -1:
        text = text[pos + len(marker):]
    return text.strip()


def model_name_from_path(path):
    """
    Default model label for a responses file: its file name without the .jsonl extension.
    """
    name = os.path.basename(path)
    return name[:-len('.jsonl')] if name.endswith('.jsonl') else name


ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env.yaml")


def load_env_file(path=ENV_FILE):
    """
    Reads simple `key: value` lines from the local, git-ignored env.yaml (e.g. `judge_key: ...`).
    Returns {} if the file does not exist. Only flat string values are supported, so no YAML
    library is needed.
    """
    if not os.path.isfile(path):
        return {}
    values = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or ':' not in line:
                continue
            key, value = line.split(':', 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def resolve_api_key(explicit=None, env_var="JUDGE_KEY", file_key="judge_key"):
    """
    API key lookup order: an explicitly passed key, then the environment variable, then env.yaml.
    """
    if explicit:
        return explicit
    if os.getenv(env_var):
        return os.getenv(env_var)
    return load_env_file().get(file_key)


def normalize_base_url(url):
    """
    Turns whatever the user passed into an OpenAI-style base URL (the part before
    /chat/completions). Accepts:
      host:port                         -> http://host:port/v1
      http://host:port                  -> http://host:port/v1
      https://api.example.com/v1        -> unchanged
      .../v1/chat/completions           -> .../v1
    """
    from urllib.parse import urlsplit
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    if url.endswith("/chat/completions"):
        url = url[:-len("/chat/completions")]
    if urlsplit(url).path in ("", "/"):
        url += "/v1"
    return url

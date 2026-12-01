"""
Client for the judge model. Any OpenAI-compatible /chat/completions endpoint works: the NVIDIA
inference API (the default), a vLLM or SGLang server on host:port, a proxy, and so on.
"""
import random
import time
from urllib.parse import urlsplit

import requests

from common import resolve_api_key

DEFAULT_JUDGE_MODEL = "aws/anthropic/bedrock-claude-sonnet-4-6"
DEFAULT_JUDGE_URL = "https://inference-api.nvidia.com/v1"
DEFAULT_KEY_ENV = "JUDGE_KEY"

# Errors that will not go away on retry: bad request, bad key, no access, unknown model/route
FATAL_STATUS_CODES = {400, 401, 403, 404, 410, 422}


class FatalJudgeError(Exception):
    """A judge error that retrying cannot fix, e.g. a wrong API key or model name."""


def chat_completions_url(url):
    """
    Turns whatever the user passed into a full /chat/completions URL. Accepts:
      host:port                         -> http://host:port/v1/chat/completions
      http://host:port                  -> http://host:port/v1/chat/completions
      https://api.example.com/v1        -> https://api.example.com/v1/chat/completions
      .../v1/chat/completions           -> unchanged
    """
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    if url.endswith("/chat/completions"):
        return url
    if urlsplit(url).path in ("", "/"):
        url += "/v1"
    return url + "/chat/completions"


class JudgeClient(object):
    def __init__(self,
                 model: str = DEFAULT_JUDGE_MODEL,
                 url: str = DEFAULT_JUDGE_URL,
                 api_key: str = None,
                 temperature: float = 1.0,
                 top_p: float = None,
                 max_tokens: int = 16384,
                 timeout: int = 300,
                 max_attempts: int = 8):
        self.model = model
        self.url = chat_completions_url(url)
        # Fall back to $JUDGE_KEY, then env.yaml, so the key does not have to appear on the command line
        self.api_key = resolve_api_key(api_key, DEFAULT_KEY_ENV)
        self.temperature = temperature
        # Newer Claude models reject requests that set both temperature and top_p
        self.top_p = top_p
        self.max_tokens = max_tokens
        # Per-request timeout in seconds, so a hung connection can't block a worker thread forever
        self.timeout = timeout
        self.max_attempts = max_attempts

    def chat(self, messages, max_tokens: int = None, require_complete: bool = True):
        """
        Sends one chat request and returns the reply text. Transient failures (rate limits,
        5xx, network errors) are retried with exponential backoff; fatal ones raise immediately.
        With require_complete=False any successful response is accepted, even an empty or
        truncated one (used by the preflight check, which only tests connectivity).
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            data["top_p"] = self.top_p

        wait_time, max_wait_time = 2, 60
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = requests.post(self.url, headers=headers, json=data, timeout=self.timeout)
                if response.status_code == 200:
                    choice = response.json()["choices"][0]
                    content = choice["message"].get("content")
                    if not require_complete:
                        return content or ""
                    if choice.get("finish_reason") == "length":
                        # Reasoning models spend hidden thinking tokens out of max_tokens too, so a
                        # long think can leave the visible answer empty or cut off mid-JSON
                        print(f"Attempt {attempt}: judge reply was cut off at max_tokens={data['max_tokens']} "
                              f"(raise --judge_max_tokens if this is frequent), retrying...")
                    elif content:
                        return content
                    else:
                        print(f"Attempt {attempt}: judge returned an empty reply, retrying...")
                elif response.status_code in FATAL_STATUS_CODES:
                    raise FatalJudgeError(f"Judge request failed with status {response.status_code}: {response.text[:500]}")
                else:
                    print(f"Attempt {attempt}: judge returned status {response.status_code}: {response.text[:300]}, retrying...")
            except requests.exceptions.RequestException as e:
                print(f"Attempt {attempt}: judge request failed due to network error: {e}, retrying...")
            except (KeyError, IndexError, TypeError, ValueError) as e:
                print(f"Attempt {attempt}: unexpected judge response format ({e!r}), retrying...")

            if attempt < self.max_attempts:
                # Exponential backoff with jitter so concurrent workers don't retry in lockstep on rate limits
                time.sleep(wait_time + random.uniform(0, wait_time))
                wait_time = min(wait_time * 2, max_wait_time)

        raise Exception(f"Judge failed after {self.max_attempts} attempts.")

    def preflight(self):
        """
        One tiny request before a run starts, so a wrong URL, key or model name fails in seconds
        rather than once per query. Any successful response passes: thinking models may use up
        the small token budget on reasoning, which is fine here.
        """
        self.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=64, require_complete=False)

    def describe(self):
        return f"{self.model} @ {self.url}"

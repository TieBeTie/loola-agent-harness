"""Check whether the LLM server reuses the KV cache of a shared prompt prefix.

Two requests share a long prefix (made unique per run by a random nonce, so the first
one is cold) and differ only in the last user message. Three independent signals:

1. usage.prompt_tokens_details.cached_tokens of each response (OpenAI semantics;
   vLLM fills it only with --enable-prompt-tokens-details, and some V1 versions leave it null).
2. Latency with max_tokens=1 (about time to first token): a hit makes the second request faster.
3. vLLM /metrics counters prefix_cache_hits / prefix_cache_queries, delta over the run
   (if the endpoint is exposed).

    LLM_BASE_URL=http://host:port/v1 LLM_API_KEY=... LLM_MODEL=... python check_cache.py
"""
import os, re, sys, time, uuid
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loola.config import CONFIG

BASE = CONFIG["llm"]["base_url"].rstrip("/")
KEY = CONFIG["llm"]["api_key"]
MODEL = CONFIG["llm"]["model"]
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}


def prefix_messages() -> list[dict]:
    nonce = uuid.uuid4().hex  # unique start: nothing from earlier runs can be cached
    return [{"role": "system", "content": f"Session {nonce}.\nYou are a coding agent.\n" + "Rule: be precise.\n" * 400}]


def ask(prefix: list[dict], question: str) -> tuple[int | None, int | None, float]:
    payload = {"model": MODEL, "messages": prefix + [{"role": "user", "content": question}],
               "temperature": 0, "max_tokens": 1}
    start = time.perf_counter()
    response = requests.post(f"{BASE}/chat/completions", json=payload, headers=HEADERS, timeout=120)
    seconds = time.perf_counter() - start
    response.raise_for_status()
    usage = response.json().get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return usage.get("prompt_tokens"), cached, seconds


def prefix_counters() -> dict[str, float] | None:
    """Sum of vLLM prefix-cache counters from /metrics, or None if unavailable."""
    try:
        text = requests.get(BASE.removesuffix("/v1") + "/metrics", headers=HEADERS, timeout=10).text
    except requests.RequestException:
        return None
    sums: dict[str, float] = {}
    for name, value in re.findall(r"^(vllm:(?:gpu_)?prefix_cache_(?:hits|queries))(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", text, re.M):
        sums[name] = sums.get(name, 0.0) + float(value)
    return sums or None


if __name__ == "__main__":
    before = prefix_counters()
    prefix = prefix_messages()
    runs = [ask(prefix, q) for q in ("Say one.", "Say two.")]
    after = prefix_counters()

    for i, (prompt_tokens, cached, seconds) in enumerate(runs, 1):
        print(f"request {i}: prompt_tokens={prompt_tokens} cached_tokens={cached} latency={seconds:.3f}s")

    cached_2 = runs[1][1]
    t1, t2 = runs[0][2], runs[1][2]
    verdicts = []
    if cached_2 is not None:
        verdicts.append(f"usage: {'HIT' if cached_2 > 0 else 'MISS'} ({cached_2} cached tokens)")
    else:
        verdicts.append("usage: no cached_tokens field (server does not report it)")
    verdicts.append(f"latency: second/first = {t2 / t1:.2f} ({'likely HIT' if t2 < 0.7 * t1 else 'no clear speedup'})")
    if before and after:
        hits = sum(v for k, v in after.items() if "hits" in k) - sum(v for k, v in before.items() if "hits" in k)
        queries = sum(v for k, v in after.items() if "queries" in k) - sum(v for k, v in before.items() if "queries" in k)
        verdicts.append(f"/metrics: {hits:.0f} of {queries:.0f} queried tokens hit the prefix cache (all traffic in between counts)")
    else:
        verdicts.append("/metrics: not available")
    print("\n".join(verdicts))

"""OpenAI-compatible /chat/completions client: optional streaming (for time to first token) and retries.

`chat` returns (message, usage, ttft_s). With streaming, content and tool-call deltas are
assembled into the same message shape as a non-streaming response, and usage is requested
with stream_options.include_usage.
"""
import json, time
import requests

RETRY_STATUS = {429, 500, 502, 503, 504}


class ContextOverflow(Exception):
    """The server refused the request because the prompt does not fit the window."""


def _assemble(lines) -> tuple[dict, dict | None, float | None, float]:
    start, ttft, usage = time.perf_counter(), None, None
    content, calls = [], {}
    for raw in lines:
        if not raw or not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if ttft is None and (delta.get("content") or delta.get("tool_calls")):
                ttft = time.perf_counter() - start
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
    message = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return message, usage, ttft, start


def chat(llm: dict, messages: list[dict], tools: list[dict] | None, *, stream: bool = False, retries: int = 0,
         on_retry=None) -> tuple[dict, dict | None, float | None]:
    payload = {"model": llm["model"], "messages": messages, "temperature": llm["temperature"], "max_tokens": llm["max_tokens"]}
    if tools:
        payload |= {"tools": tools, "tool_choice": "auto"}
    if stream:
        payload |= {"stream": True, "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {llm['api_key']}"}
    for attempt in range(retries + 1):
        start = time.perf_counter()
        r = requests.post(f"{llm['base_url']}/chat/completions", json=payload, headers=headers,
                          timeout=llm["http_timeout_s"], stream=stream)
        if r.status_code in RETRY_STATUS and attempt < retries:
            if on_retry:
                on_retry(f"http_{r.status_code}")
            time.sleep(min(2 ** attempt, 30))
            continue
        if r.status_code == 400 and "context" in r.text.lower():
            raise ContextOverflow(r.text[:500])
        r.raise_for_status()
        if stream:
            message, usage, ttft, _ = _assemble(r.iter_lines())
            return message, usage, ttft
        data = r.json()
        if "choices" not in data:  # some gateways return 200 with an error body
            if attempt < retries:
                if on_retry:
                    on_retry("error_body")
                time.sleep(min(2 ** attempt, 30))
                continue
            raise RuntimeError(f"LLM error: {json.dumps(data)[:500]}")
        return data["choices"][0]["message"], data.get("usage"), None
    raise RuntimeError("LLM retries exhausted")

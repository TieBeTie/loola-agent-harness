"""End-to-end check of run metrics against a fake OpenAI-compatible server (no network, no key).

The fake model asks for the same bash command twice (one wasted turn), then one failing
command, then answers. Each response reports usage with cached tokens.
"""
import json, os, sys, threading

import pytest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loola import agent
from loola.metrics import RunMetrics

SCRIPT = [
    {"tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "echo hi"})}}]},
    {"tool_calls": [{"id": "2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "echo hi"})}}]},
    {"tool_calls": [{"id": "3", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "exit 3"})}}]},
    {"content": "done"},
]


class FakeLLM(BaseHTTPRequestHandler):
    step = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = 100 * len(body["messages"])
        message = {"role": "assistant", "content": None, **SCRIPT[FakeLLM.step]}
        FakeLLM.step += 1
        usage = {"prompt_tokens": prompt, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": prompt - 100}}
        if body.get("stream"):  # SSE: content/tool-call deltas, then a usage chunk, then [DONE]
            delta = {k: v for k, v in message.items() if k != "role" and v is not None}
            if "tool_calls" in delta:
                delta["tool_calls"] = [{**tc, "index": i} for i, tc in enumerate(delta["tool_calls"])]
            events = [{"choices": [{"index": 0, "delta": delta}]}, {"choices": [], "usage": usage}]
            data = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
        else:
            data = json.dumps({"choices": [{"message": message}], "usage": usage}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("stream", [False, True])
def test_run_metrics(tmp_path, stream):
    server = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    agent.LLM["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
    agent.LLM["stream"] = stream
    FakeLLM.step = 0
    metrics = RunMetrics(task="t", model="fake", tools_chars=len(json.dumps(agent.LLM_TOOLS)))
    agent.agent_loop("t", metrics)
    s = metrics.finish(f'"{sys.executable}" -c "raise SystemExit(0)"', str(tmp_path))
    server.shutdown()

    # history: 2 initial messages, +2 per tool call -> prompts 200, 400, 600, 800
    assert s["turns"] == 4
    assert s["prompt_tok"] == 2000 and s["cached_tok"] == 1600 and s["new_tok"] == 400
    assert s["out_tok"] == 40 and s["peak_ctx"] == 800 and s["hit_rate"] == 0.8
    assert s["tool_errors"] == 1 and s["wasted_turns"] == 1 and s["success"] == 1
    assert len(list(tmp_path.glob("run-*.json"))) == 1
    ttfts = [t.ttft_s for t in metrics.turns]
    assert all(t is not None for t in ttfts) if stream else all(t is None for t in ttfts)

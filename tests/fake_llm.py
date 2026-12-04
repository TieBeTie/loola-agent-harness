"""Scripted OpenAI-compatible server for tests: records every request, answers from a script.

A script step is either a message dict or a callable(request_body) -> message dict.
Usage reports prompt tokens as len(json(messages)) // 4 and caches the longest common
prefix (in messages) with the previous request, like a prefix cache would.
"""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer


def tool_call(name, arguments, id_="c"):
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


class FakeLLM:
    def __init__(self, script, fail_first=0, summary="SUMMARY: printed x six times"):
        self.script, self.requests, self.fail_first, self.summary = list(script), [], fail_first, summary
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if fake.fail_first:
                    fake.fail_first -= 1
                    self.send_response(503)
                    self.end_headers()
                    return
                fake.requests.append(body)
                last = body["messages"][-1]
                if last["role"] == "user" and str(last.get("content", "")).startswith("[harness] Summarize"):
                    step = {"content": fake.summary}  # summary requests do not consume the script
                else:
                    step = fake.script.pop(0) if fake.script else {"content": "done"}
                message = {"role": "assistant", "content": None, **(step(body) if callable(step) else step)}
                tokens = len(json.dumps(body["messages"])) // 4
                cached = 0
                if len(fake.requests) > 1:
                    prev, cur = fake.requests[-2]["messages"], body["messages"]
                    n = 0
                    while n < min(len(prev), len(cur)) and prev[n] == cur[n]:
                        n += 1
                    cached = len(json.dumps(cur[:n])) // 4
                data = json.dumps({"choices": [{"message": message}], "usage": {
                    "prompt_tokens": tokens, "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": cached}}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()

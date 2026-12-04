"""Improved agent harness: dynamic tool and skill loading, cache-friendly context compaction.

Prefix-cache rules this harness keeps (model card, «Префикс запроса»):
  * the tools array and the system prompt are fixed for the whole run;
  * the history is append-only between compactions: loaded tool schemas, skills and
    errors arrive as new tool results at the end, nothing earlier is edited;
  * a compaction rewrites the history once: system + task stay, a summary and the
    recent turns follow; the summary request itself is the old history plus one
    user message, so it is read from the cache.

    python -m loola.harness --config configs/improved.json
"""
import argparse, difflib, json, os, re, subprocess, time

from loola import config, llm
from loola.metrics import RunMetrics
from loola.tools import REGISTRY, catalog, clip, validate, MAX_OUTPUT_CHARS

CHARS_PER_TOKEN = 4

BASE_PROMPT = """\
You are a coding agent. Your job is to help the user with programming tasks.

Workflow:
1. Plan what needs to be done.
2. Use tools to read files, run commands, write code, etc.
3. After gathering enough information or completing the task, give your final answer in plain text.
4. To finish, reply with a regular message (no tool call).

Be concise. Explain what you're doing before each command."""

DYNAMIC_PROMPT = """

Tools. `bash` is always available. More tools exist; below is one line per tool. To use one,
first call `tool_search` (query "select:name1,name2" or keywords) to get its schema, then call
`use_tool` with its name and arguments.
{catalog}

Skills. A skill is a short instruction for a kind of work. Call `load_skill` with its name to read it.
{skills}"""

SUMMARY_PROMPT = """[harness] Summarize the work so far for yourself: the task, what is done, \
key facts (paths, commands, errors, decisions), and what remains. This summary will replace the \
earlier history. Reply with text only, no tool calls."""

META_TOOLS = [
    {"type": "function", "function": {"name": "tool_search", "description": "Get full schemas of tools from the catalog.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "\"select:a,b\" or keywords"}},
                    "required": ["query"]}}},
    {"type": "function", "function": {"name": "use_tool", "description": "Call a tool from the catalog by name.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                    "required": ["name", "arguments"]}}},
    {"type": "function", "function": {"name": "load_skill", "description": "Read a skill's instructions.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
]


def load_skills(directory: str) -> dict[str, dict]:
    skills = {}
    if not os.path.isdir(directory):
        return skills
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name, "SKILL.md")
        if os.path.exists(path):
            text = open(path, encoding="utf-8").read()
            meta = dict(re.findall(r"^(\w+):\s*(.+)$", text.split("---")[1], re.M)) if text.startswith("---") else {}
            body = text.split("---", 2)[2].strip() if text.startswith("---") else text
            skills[meta.get("name", name)] = {"description": meta.get("description", ""), "body": body}
    return skills


class Harness:
    def __init__(self, cfg: dict):
        self.cfg, self.llm = cfg, cfg["llm"]
        self.ctx = cfg["context"]
        self.dynamic = cfg["tools"]["mode"] == "dynamic"
        self.skills = load_skills(os.path.join(config.ROOT, cfg["tools"]["skills_dir"]))
        if self.dynamic:
            self.tools = [REGISTRY["bash"]["schema"]] + META_TOOLS
            skills = "\n".join(f"- {n}: {s['description']}" for n, s in self.skills.items())
            self.system = BASE_PROMPT + DYNAMIC_PROMPT.format(
                catalog="\n".join(l for l in catalog().splitlines() if not l.startswith("- bash:")), skills=skills)
        else:
            self.tools = [t["schema"] for t in REGISTRY.values()]
            self.system = BASE_PROMPT
        self.loaded: list[str] = []
        self.loaded_skills: list[str] = []
        self.metrics: RunMetrics | None = None

    # --- model calls -------------------------------------------------------------------
    def _chat(self, messages):
        return llm.chat(self.llm, messages, self.tools, stream=self.llm.get("stream", False),
                        retries=self.llm.get("retries", 0), on_retry=self.metrics.on_harness_catch)

    # --- compaction --------------------------------------------------------------------
    def _estimate(self, messages, last_prompt, last_len) -> int:
        if last_prompt is None:
            return len(json.dumps(messages)) // CHARS_PER_TOKEN
        return last_prompt + len(json.dumps(messages[last_len:])) // CHARS_PER_TOKEN

    def _compact(self, messages: list[dict]) -> list[dict]:
        msg, _, _ = self._chat(messages + [{"role": "user", "content": SUMMARY_PROMPT}])
        summary = (msg.get("content") or "").strip()
        if not summary or msg.get("tool_calls"):  # the model ignored the instruction: keep a deterministic note
            self.metrics.on_harness_catch("summary_fallback")
            summary = summary or "(no summary; earlier tool calls: " + ", ".join(
                tc["function"]["name"] for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []) + ")"
        budget, cut, size = self.ctx["keep_recent_tokens"] * CHARS_PER_TOKEN, len(messages), 0
        for i in range(len(messages) - 1, 1, -1):
            size += len(json.dumps(messages[i]))
            if size > budget:
                break
            if messages[i]["role"] == "assistant":
                cut = i
        text = f"[harness] The history was compacted. Summary of earlier work:\n{summary}"
        if self.loaded:
            schemas = [REGISTRY[n]["schema"]["function"] for n in self.loaded]
            text += "\n\nTool schemas you loaded earlier (still usable via use_tool):\n" + json.dumps(schemas, ensure_ascii=False)
        for name in self.loaded_skills:
            text += f"\n\nSkill {name} you loaded earlier:\n{self.skills[name]['body']}"
        self.metrics.on_compaction()
        return messages[:2] + [{"role": "user", "content": text}] + messages[cut:]

    # --- tools -------------------------------------------------------------------------
    def _search(self, query: str) -> str:
        if query.startswith("select:"):
            names = [n.strip() for n in query[7:].split(",") if n.strip() in REGISTRY]
        else:
            words = query.lower().split()
            scored = [(sum(w in (n + " " + t["schema"]["function"]["description"]).lower() for w in words), n) for n, t in REGISTRY.items()]
            names = [n for s, n in sorted(scored, reverse=True) if s > 0][:5]
        if not names:
            return f"No tools match {query!r}. Available: {', '.join(REGISTRY)}"
        for n in names:
            if n not in self.loaded:
                self.loaded.append(n)
                self.metrics.on_load(n)
        return json.dumps([REGISTRY[n]["schema"]["function"] for n in names], ensure_ascii=False, indent=1)

    def _run_registry(self, name: str, arguments: dict) -> str:
        if name not in REGISTRY:
            close = difflib.get_close_matches(name, REGISTRY, n=3)
            return f"Error: unknown tool '{name}'. Did you mean: {', '.join(close) or ', '.join(REGISTRY)}?"
        if not isinstance(arguments, dict):
            return f"Error: arguments of {name} must be a JSON object."
        error = validate(name, arguments)
        if error:
            return error
        try:
            return str(REGISTRY[name]["func"](**arguments))
        except Exception as e:
            return f"Error calling {name}: {type(e).__name__}: {e}"

    def _execute(self, name: str, raw_arguments: str) -> tuple[str, str, dict]:
        """Run one call; returns (result, executed tool name, its arguments)."""
        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as e:
            return f"Error: arguments are not valid JSON ({e}). Resend the call with a JSON object.", name, {}
        if self.dynamic and name == "tool_search":
            return self._search(str(arguments.get("query", ""))), name, arguments
        if self.dynamic and name == "load_skill":
            skill = self.skills.get(arguments.get("name", ""))
            if skill and arguments["name"] not in self.loaded_skills:
                self.loaded_skills.append(arguments["name"])
            return (skill["body"] if skill else f"Error: no skill {arguments.get('name')!r}. Skills: {', '.join(self.skills)}"), name, arguments
        if self.dynamic and name == "use_tool":
            inner, inner_args = arguments.get("name", ""), arguments.get("arguments", {})
            return self._run_registry(inner, inner_args), inner, inner_args if isinstance(inner_args, dict) else {}
        return self._run_registry(name, arguments), name, arguments

    # --- loop --------------------------------------------------------------------------
    def run(self, task: str, check: str | None = None) -> dict:
        self.metrics = RunMetrics(task=task, model=self.llm["model"], tools_chars=len(json.dumps(self.tools)))
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": task}]
        last_prompt, last_len, continues = None, 0, 0
        try:
            for turn in range(1, self.cfg["agent"]["max_turns"] + 1):
                limit = self.ctx["window_tokens"] * self.ctx["compact_at"]
                estimate = self._estimate(messages, last_prompt, last_len)
                if self.ctx.get("compaction") and estimate > limit:
                    messages, last_prompt = self._compact(messages), None
                elif estimate > self.ctx["window_tokens"]:
                    # the window is a hard limit, as on a real server: without compaction the run ends here
                    self.metrics.on_harness_catch("window_exceeded")
                    print(f"⛔ Context window exceeded: ~{estimate} > {self.ctx['window_tokens']} tokens")
                    break
                start = time.perf_counter()
                try:
                    msg, usage, ttft = self._chat(messages)
                except llm.ContextOverflow:
                    if not self.ctx.get("compaction"):
                        raise
                    self.metrics.on_harness_catch("context_overflow")
                    messages = self._compact(messages)
                    msg, usage, ttft = self._chat(messages)
                tool_calls = msg.get("tool_calls") or []
                self.metrics.on_llm(turn, usage, time.perf_counter() - start, len(tool_calls), ttft)
                last_prompt, last_len = (usage or {}).get("prompt_tokens"), len(messages)
                content = (msg.get("content") or "").strip()
                if content:
                    print(f"\n🤖 {content}")
                if not tool_calls:
                    continues_left = self.cfg.get("run", {}).get("continue_until_check", 0) - continues
                    if check and continues_left > 0 and subprocess.run(check, shell=True, capture_output=True).returncode != 0:
                        # binary feedback only: the check's output is not shown to the model
                        continues += 1
                        self.metrics.on_harness_catch("continue_until_check")
                        messages += [{"role": "assistant", "content": content or "(no text)"},
                                     {"role": "user", "content": "[harness] The task is not solved yet: the check fails. Continue working."}]
                        continue
                    print("✅ Agent finished")
                    break
                messages.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    result, executed, args = self._execute(name, tc["function"].get("arguments", ""))
                    if len(result) > MAX_OUTPUT_CHARS:
                        self.metrics.on_harness_catch("clipped_output")
                        result = clip(result)
                    self.metrics.on_tool(executed, args, result, dynamic=self.dynamic and executed != "bash" and name not in ("tool_search", "load_skill"))
                    print(f"🔧 {executed}({json.dumps(args, ensure_ascii=False)[:200]}) → {result[:200]}")
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            else:
                print(f"⚠️  Max turns reached.")
        finally:
            summary = self.metrics.finish(check, self.cfg["logs_dir"])
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coding agent with dynamic tools and context compaction.")
    parser.add_argument("task", nargs="*")
    parser.add_argument("--config", help="run config JSON (default: config.json)")
    parser.add_argument("--check", help="shell command that exits 0 when the task is solved")
    args = parser.parse_args()
    cfg = config.load(args.config)
    run = cfg.get("run", {})
    task = " ".join(args.task) or run.get("task", "")
    if not task.strip():
        parser.error("no task: pass it as an argument or set run.task in the config")
    if run.get("setup"):
        subprocess.run(run["setup"], shell=True, check=True)
    Harness(cfg).run(task, args.check or run.get("check"))

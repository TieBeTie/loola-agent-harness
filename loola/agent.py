"""Minimal coding agent loop — one tool: bash."""
import argparse, json, os, subprocess, time

from loola import config, llm
from loola.config import CONFIG
from loola.metrics import RunMetrics


LLM: dict = {}
MAX_TURNS = BASH_TIMEOUT_S = 0
LLM_MODEL = ""


def configure(cfg: dict) -> None:
    """Apply a loaded config to the module settings."""
    global LLM, MAX_TURNS, BASH_TIMEOUT_S, LLM_MODEL
    LLM = cfg["llm"]
    LLM_MODEL = LLM["model"]
    MAX_TURNS = cfg["agent"]["max_turns"]
    BASH_TIMEOUT_S = cfg["agent"]["bash_timeout_s"]


configure(CONFIG)

SYSTEM_PROMPT = """\
You are a coding agent. Your job is to help the user with programming tasks.

You have access to ONE tool: `bash` — which executes shell commands and returns stdout/stderr.

Workflow:
1. Plan what needs to be done.
2. Use `bash` to read files, run commands, write code, etc.
3. After gathering enough information or completing the task, give your final answer in plain text.
4. To finish, reply with a regular message (no tool call).

Be concise. Explain what you're doing before each command."""

LLM_TOOLS = [
    {"type": "function",
     "function": {"name": "bash",
                  "description": "Execute a shell command and return the output.",
                  "parameters": {"type": "object",
                                 "properties": {
                                     "command": {"type": "string", "description": "The bash command to execute."},
                                 },
                                 "required": ["command"]}
                  }
     }]


def run_bash(command: str) -> str:
    try:
        command_result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=BASH_TIMEOUT_S)
        out = command_result.stdout + (f"\nSTDERR:\n{command_result.stderr}" if command_result.stderr else "")
        return f"Exit code: {command_result.returncode}\n{out}"
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {BASH_TIMEOUT_S}s"


def call_tool(name: str, arguments: dict) -> str:
    func = {"bash": run_bash}.get(name)
    if not func:
        return f"Error: unknown tool '{name}'"
    try:
        return func(**arguments)
    except Exception as e:
        return f"Error calling {name}: {e}"


def call_llm(messages):
    msg, usage, ttft = llm.chat(LLM, messages, LLM_TOOLS, stream=LLM.get("stream", False))
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    return content, tool_calls, usage, ttft


def agent_loop(user_message: str, metrics: RunMetrics) -> None:
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message},
    ]
    for turn in range(1, MAX_TURNS + 1):
        print(f"\n{'='*60}\n🔄 Turn {turn}\n{'='*60}")
        start = time.perf_counter()
        content, tool_calls, usage, ttft = call_llm(messages)
        metrics.on_llm(turn, usage, time.perf_counter() - start, len(tool_calls), ttft)
        if content:
            print(f"\n🤖 {content}")
        if not tool_calls:
            print("(no text output)" if not content else "")
            print("✅ Agent finished")
            return
        prefix = "\n" if content else ""
        for tool_call in tool_calls:
            function = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"]["arguments"])
            tool_call_id = tool_call["id"]
            print(f"{prefix}🔧 Tool: {function}({json.dumps(arguments, ensure_ascii=False)})")
            result = call_tool(function, arguments)
            metrics.on_tool(function, arguments, result)
            print(f"   → {result[:500]}{'...' if len(result)>500 else ''}")
            messages.append({"role": "assistant", "content": content or None, "tool_calls": [tool_call]})
            messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": result})
    print(f"\n⚠️  Max turns ({MAX_TURNS}) reached. Stopping.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Minimal coding agent with run metrics.")
    parser.add_argument("task", nargs="*", help="task for the agent (default: run.task of the config)")
    parser.add_argument("--config", help="run config JSON (default: config.json)")
    parser.add_argument("--check", help="shell command that exits 0 when the task is solved (default: run.check)")
    args = parser.parse_args()
    cfg = config.load(args.config) if args.config else CONFIG
    configure(cfg)
    run = cfg.get("run", {})
    prompt = " ".join(args.task) or run.get("task", "")
    if not prompt.strip():
        parser.error("no task: pass it as an argument or set run.task in the config")
    metrics = RunMetrics(task=prompt, model=LLM_MODEL, tools_chars=len(json.dumps(LLM_TOOLS)))
    try:
        agent_loop(prompt, metrics)
    finally:
        metrics.finish(args.check or run.get("check"), cfg["logs_dir"])

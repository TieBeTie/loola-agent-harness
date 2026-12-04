"""Run metrics of the agent: tokens, prefix cache, tool errors, wasted turns, time, success.

One `RunMetrics` per run. The loop calls `on_llm` after each model call and `on_tool`
after each tool call; `finish` runs the external check and writes the log as JSON.
Names follow the model card «Разбор agent harness» (Метрики).
"""
import json, os, subprocess, time
from dataclasses import dataclass, field, asdict


@dataclass
class Turn:
    turn: int
    prompt: int | None          # prompt_t: prompt tokens of this request
    cached: int | None          # cached_t: of them taken from the prefix cache (None: not reported)
    completion: int | None      # completion_t: answer tokens
    latency_s: float            # wall time of the HTTP call
    tool_calls: int


@dataclass
class RunMetrics:
    task: str
    model: str
    tools_chars: int            # size of tool schemas sent each request (toolsTok needs a tokenizer)
    started: float = field(default_factory=time.time)
    turns: list[Turn] = field(default_factory=list)
    tool_errors: int = 0
    wasted_turns: int = 0
    compactions: int = 0
    loads: int = 0
    _seen_calls: set = field(default_factory=set, repr=False)

    def on_llm(self, turn: int, usage: dict | None, latency_s: float, tool_calls: int) -> None:
        usage = usage or {}
        details = usage.get("prompt_tokens_details") or {}
        self.turns.append(Turn(turn, usage.get("prompt_tokens"), details.get("cached_tokens"),
                               usage.get("completion_tokens"), round(latency_s, 3), tool_calls))

    def on_tool(self, name: str, arguments: dict, result: str) -> None:
        if result.startswith("Error") or (result.startswith("Exit code: ") and not result.startswith("Exit code: 0\n")):
            self.tool_errors += 1
        key = (name, json.dumps(arguments, sort_keys=True))
        if key in self._seen_calls:
            self.wasted_turns += 1  # the same call repeated
        self._seen_calls.add(key)

    def summary(self, success: int | None) -> dict:
        def total(attr):
            values = [getattr(t, attr) for t in self.turns if getattr(t, attr) is not None]
            return sum(values) if values else None
        prompt_tok, cached_tok, out_tok = total("prompt"), total("cached"), total("completion")
        return {
            "success": success,
            "turns": len(self.turns),
            "tool_errors": self.tool_errors,
            "wasted_turns": self.wasted_turns,
            "prompt_tok": prompt_tok,
            "cached_tok": cached_tok,
            "new_tok": None if prompt_tok is None or cached_tok is None else prompt_tok - cached_tok,
            "out_tok": out_tok,
            "hit_rate": None if not prompt_tok or cached_tok is None else round(cached_tok / prompt_tok, 4),
            "peak_ctx": max((t.prompt for t in self.turns if t.prompt is not None), default=None),
            "tools_chars": self.tools_chars,
            "loads": self.loads,
            "compactions": self.compactions,
            "wall_time_s": round(time.time() - self.started, 2),
        }

    def finish(self, check: str | None, log_dir: str = "logs") -> dict:
        success = None
        if check:
            success = int(subprocess.run(check, shell=True).returncode == 0)
        summary = self.summary(success)
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, time.strftime("run-%Y%m%d-%H%M%S.json"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"task": self.task, "model": self.model, "summary": summary,
                       "turns": [asdict(t) for t in self.turns]}, f, ensure_ascii=False, indent=2)
        print(f"\n📊 {json.dumps(summary, ensure_ascii=False)}\n   log: {path}")
        return summary

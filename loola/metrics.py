"""Run metrics of the agent, grouped by the goal they check (model card «Разбор agent harness», Метрики).

The loop reports events to one `RunMetrics` per run:
  on_llm          after each model call      -> tokens, cache, ttft, peak context
  on_tool         after each tool call       -> tool errors, self-fixes, wasted calls, missed loads
  on_load         a tool schema was loaded   -> loads, unused loads
  on_compaction   the history was compacted  -> compactions, recomputed tokens
  on_recall_probe a fact check after compaction
  on_harness_catch an error handled by the harness, never shown to the model
`finish` runs the external check, writes the JSON log and returns the summary;
`aggregate` combines several runs into success rate, pass^k and cost per success.
"""
import json, os, re, subprocess, time
from collections import Counter
from dataclasses import dataclass, field, asdict

CHARS_PER_TOKEN = 4  # rough estimate for tool schemas, which the API does not count separately


@dataclass
class Turn:
    turn: int
    prompt: int | None          # prompt_t: prompt tokens of this request
    cached: int | None          # cached_t: of them from the prefix cache (None: not reported)
    completion: int | None      # completion_t: answer tokens
    latency_s: float            # wall time of the call
    tool_calls: int
    ttft_s: float | None = None  # time to first token (streaming only)
    after_compaction: bool = False


def _is_error(result: str) -> bool:
    return result.startswith("Error") or (result.startswith("Exit code: ") and not result.startswith("Exit code: 0\n"))


@dataclass
class RunMetrics:
    task: str
    model: str
    tools_chars: int            # size of the tool schemas sent with every request
    started: float = field(default_factory=time.time)
    turns: list[Turn] = field(default_factory=list)
    tool_errors: int = 0
    wasted_turns: int = 0
    compactions: int = 0
    loaded: list[str] = field(default_factory=list)
    called: set = field(default_factory=set)
    missed_loads: int = 0
    recall_hits: int = 0
    recall_probes: int = 0
    harness_caught: Counter = field(default_factory=Counter)
    _seen_calls: set = field(default_factory=set, repr=False)
    _open_errors: set = field(default_factory=set, repr=False)    # tools whose last call failed
    _fixed: int = 0
    _pending_compaction: bool = False

    # --- events ---------------------------------------------------------------------
    def on_llm(self, turn: int, usage: dict | None, latency_s: float, tool_calls: int, ttft_s: float | None = None) -> None:
        usage = usage or {}
        details = usage.get("prompt_tokens_details") or {}
        self.turns.append(Turn(turn, usage.get("prompt_tokens"), details.get("cached_tokens"), usage.get("completion_tokens"),
                               round(latency_s, 3), tool_calls, None if ttft_s is None else round(ttft_s, 3),
                               self._pending_compaction))
        self._pending_compaction = False

    def on_tool(self, name: str, arguments: dict, result: str, dynamic: bool = False) -> None:
        if dynamic and name not in self.loaded:
            self.missed_loads += 1
        self.called.add(name)
        if _is_error(result):
            self.tool_errors += 1
            self._open_errors.add(name)
        elif name in self._open_errors:
            self._fixed += 1
            self._open_errors.discard(name)
        key = (name, json.dumps(arguments, sort_keys=True))
        if key in self._seen_calls:
            self.wasted_turns += 1
        self._seen_calls.add(key)

    def on_load(self, name: str) -> None:
        self.loaded.append(name)

    def on_compaction(self) -> None:
        self.compactions += 1
        self._pending_compaction = True

    def on_recall_probe(self, correct: bool) -> None:
        self.recall_probes += 1
        self.recall_hits += int(correct)

    def on_harness_catch(self, kind: str) -> None:
        self.harness_caught[kind] += 1

    # --- results --------------------------------------------------------------------
    def summary(self, success: int | None) -> dict:
        def total(attr):
            values = [getattr(t, attr) for t in self.turns if getattr(t, attr) is not None]
            return sum(values) if values else None
        prompt_tok, cached_tok, out_tok = total("prompt"), total("cached"), total("completion")
        ttfts = [t.ttft_s for t in self.turns if t.ttft_s is not None]
        recompute = [t.prompt - (t.cached or 0) for t in self.turns if t.after_compaction and t.prompt is not None]
        return {
            # success
            "success": success,
            "turns": len(self.turns),
            "tool_errors": self.tool_errors,
            "self_fixed": round(self._fixed / self.tool_errors, 4) if self.tool_errors else None,
            "harness_caught": dict(self.harness_caught),
            "wasted_turns": self.wasted_turns,
            # token spend
            "prompt_tok": prompt_tok,
            "new_tok": None if prompt_tok is None or cached_tok is None else prompt_tok - cached_tok,
            "out_tok": out_tok,
            # prefix cache
            "cached_tok": cached_tok,
            "hit_rate": None if not prompt_tok or cached_tok is None else round(cached_tok / prompt_tok, 4),
            "ttft_mean_s": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
            # tool loading
            "tools_chars": self.tools_chars,
            "tools_tok_est": self.tools_chars // CHARS_PER_TOKEN,
            "loads": len(self.loaded),
            "missed_loads": self.missed_loads,
            "unused_loads": len(set(self.loaded) - self.called),
            # history compaction
            "peak_ctx": max((t.prompt for t in self.turns if t.prompt is not None), default=None),
            "compactions": self.compactions,
            "recompute_tok": sum(recompute) if recompute else 0,
            "recall": round(self.recall_hits / self.recall_probes, 4) if self.recall_probes else None,
            # latency
            "wall_time_s": round(time.time() - self.started, 2),
        }

    def finish(self, check: str | None, log_dir: str = "logs") -> dict:
        success = None
        if check:
            r = subprocess.run(check, shell=True, capture_output=True, text=True)
            print(r.stdout + r.stderr)
            success = int(r.returncode == 0)
            if found := re.search(r"RECALL (\d+)/(\d+)", r.stdout):
                self.recall_hits, self.recall_probes = int(found.group(1)), int(found.group(2))
        summary = self.summary(success)
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, time.strftime("run-%Y%m%d-%H%M%S.json"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"task": self.task, "model": self.model, "summary": summary,
                       "turns": [asdict(t) for t in self.turns]}, f, ensure_ascii=False, indent=2)
        print(f"\n📊 {json.dumps(summary, ensure_ascii=False)}\n   log: {path}")
        return summary


def aggregate(runs: list[dict]) -> dict:
    """Combine run logs ({"task", "summary"}) into success rate, pass^k and cost per success."""
    by_task: dict[str, list[int]] = {}
    for r in runs:
        by_task.setdefault(r["task"], []).append(r["summary"]["success"] or 0)
    successes = sum(sum(v) for v in by_task.values())
    new_tok = sum(r["summary"].get("new_tok") or 0 for r in runs)
    return {
        "runs": len(runs),
        "success_rate": successes / len(runs) if runs else None,
        "pass_k": sum(all(v) for v in by_task.values()) / len(by_task) if by_task else None,
        "cost_per_success": new_tok / successes if successes else None,
    }

# Loola agent harness: dynamic tools and compaction without breaking the prefix cache

Can a minimal coding agent load tools on demand and compact its history on overflow, and still read almost every prompt token from the server's prefix cache?

**Yes, by design; the numbers are pending** (see [Results](#results)).

$$
\underbrace{\mathrm{hist}_{t-1}\ \text{is a prefix of}\ \mathrm{hist}_t}_{\text{cache hit on every step}}
\quad\text{except}\quad
\underbrace{\mathrm{compactions}\ll\mathrm{turns}}_{\text{one recompute per compaction}}
$$

## Criteria

The task is done when the improved harness, on the same long task and the same model, keeps or raises success and lowers the spend, with every metric below measured `baseline → improved`. Each group checks one part of the goal; all are written to `logs/run-*.json` ([metrics.py](metrics.py), tests in [tests/test_metric_units.py](tests/test_metric_units.py)).

| Goal | Metric | Better |
| :--- | :--- | :--- |
| Success | `success` (external check script), `pass^k` (solved in all k runs) | ↑ |
| | `turns`, `tool_errors`, `wasted_turns` (repeated calls) | ↓ |
| | `self_fixed` (errors the model fixed itself), `harness_caught` (errors caught by the harness) | ↑ / reported |
| Token spend | `prompt_tok`, `new_tok = prompt_tok − cached_tok`, `out_tok`, `cost_per_success` | ↓ |
| Prefix cache | `hit_rate = cached_tok / prompt_tok` | ↑ |
| | `ttft_mean_s` (time to first token) | ↓ |
| Tool loading | `tools_tok_est` (tool schemas per request), `missed_loads`, `unused_loads` | ↓ |
| | `loads` | reported |
| Compaction | `peak_ctx` | ≤ window |
| | `recompute_tok` (recomputed after a compaction) | ↓ |
| | `recall` (facts kept through a compaction) | ↑ |
| | `compactions` | reported |
| Latency | `wall_time_s` | ↓ |

## Context

$$
\begin{aligned}
&\mathrm{hist}_0=(\mathrm{sysPrompt},\ \mathrm{task}),&&\text{consider an agent whose history starts with the system prompt and the task;}\\
&(\mathrm{text}_t,\ \mathrm{calls}_t)=\mathrm{LLM}(\mathrm{hist}_{t-1};\ \mathrm{tools}),&&\text{on step } t \text{ the model answers with text or tool calls,}\\
&\mathrm{hist}_t=\mathrm{hist}_{t-1}\,\|\,(\mathrm{callMsg}_t,\ \mathrm{result}_k)_{k\in\mathrm{calls}_t},&&\text{and the calls and their results are appended.}\\
&|\mathrm{sysPrompt}|+|\mathrm{tools}|+|\mathrm{hist}_t|\le\mathrm{window},&&\text{The difficulty: the history grows without bound,}\\
&|\mathrm{tools}|\ \text{grows with the number of tools},&&\text{every tool description is paid on every step,}\\
&\mathrm{hitRate}=\mathrm{cachedTok}/\mathrm{promptTok},&&\text{and any edit of the prefix makes the server recompute everything after it.}
\end{aligned}
$$

## Goal

Keep the run inside the window and the tool descriptions out of the prompt,<br>with the highest task success and the fewest recomputed tokens.

$$
\begin{aligned}
\max_{\mathrm{cfg}}\quad&\mathrm{success}(\mathrm{cfg})\\
\text{then}\ \min_{\mathrm{cfg}}\quad&\mathrm{newTok}(\mathrm{cfg})=\mathrm{promptTok}-\mathrm{cachedTok}\\
\text{subject to}\quad&\mathrm{peakCtx}(\mathrm{cfg})\le\mathrm{window}.
\end{aligned}
$$

# Task 1

Model the harness so that every mechanism is one map with a fixed contract, and measure each goal with its own metric. Full model: [Разбор agent harness.canvas](docs/model/) (Obsidian).

| Version | Tools in the request | Compaction | Errors | Run |
| :--- | :--- | :--- | :--- | :--- |
| General model | $`\displaystyle \mathrm{tools}:\ \text{fixed for the run}`$ | $`\displaystyle \Phi_{\rm compact}:\ \mathrm{hist}\mapsto(\mathrm{sysPrompt},\mathrm{task},\mathrm{summary},\mathrm{tail})`$ | $`\displaystyle \mathrm{error}\mapsto\begin{cases}\text{model},&\text{it can fix it}\\\text{harness},&\text{deterministic}\end{cases}`$ | |
| [Baseline](agent.py)<br>[baseline.json](configs/baseline.json) | $`\displaystyle \mathrm{tools}^{(0)}=\{\text{all 12 schemas}\}`$ | $`\displaystyle \text{none: } \mathrm{hist}\ \text{grows until the server refuses}`$ | $`\displaystyle \text{all errors go to the model as text;}\ \text{HTTP errors crash the run}`$ | `python harness.py --config configs/baseline.json` |
| [Improved](harness.py)<br>[improved.json](configs/improved.json) | $`\displaystyle \begin{aligned}&\mathrm{tools}^{(1)}=\{\mathrm{bash},\ \mathrm{tool\_search},\ \mathrm{use\_tool},\ \mathrm{load\_skill}\}\\&\text{catalog: one line per tool and skill in }\mathrm{sysPrompt}\\&\text{schemas and skills arrive as tool results}\end{aligned}`$ | $`\displaystyle \begin{aligned}&\text{trigger: }\widehat{\mathrm{prompt}}_t>0.75\cdot\mathrm{window}\\&\mathrm{summary}=\mathrm{LLM}(\mathrm{hist}\,\|\,\text{"summarize"})\ \ \text{(cache hit)}\\&\mathrm{tail}=\text{last turns}\le\mathrm{keepRecent},\ \text{cut at a turn}\\&\text{loaded schemas restated in the summary}\end{aligned}`$ | $`\displaystyle \begin{aligned}&\text{model: bad JSON, wrong arguments + schema,}\\&\quad\text{unknown tool + close names, exit}\ne0\\&\text{harness: HTTP 429/5xx retry, output clip,}\\&\quad\text{context overflow}\to\Phi_{\rm compact}\end{aligned}`$ | `python harness.py --config configs/improved.json` |

All constants live in [config.json](config.json); a run config in [configs/](configs/) names it as `base` and overrides only what differs.

# Results

Not measured yet: the long multi-step task and the before/after runs are next. The table will hold `baseline → improved` for every metric above, same task, several runs each.

# Questions of the task

**1. How to compact and load skills without invalidating the prompt cache on every step?**

- The tools array and the system prompt never change during a run. Dynamic loading does not add tools to the array (that would rewrite the prefix); the array holds four fixed entries, the catalog is one line per tool in the system prompt, and a loaded schema or skill comes back as a **tool result at the end** of the history.
- The history is append-only. Large outputs are clipped **once**, when they enter the history, never later.
- Compaction is rare (threshold at 75% of the window) and costs one recompute: the summary request is the old history plus one user message, so it is a cache hit; the new history keeps `sysPrompt` and `task` byte-identical, so they stay cached too.

**2. Which tool errors go back to the model, which does the harness catch?**

- **To the model** — errors it can fix by changing its next call: invalid JSON arguments, missing or unknown arguments (with the schema), unknown tool name (with close names), non-zero exit codes, file not found, timeouts of its own commands.
- **Harness, deterministically** — errors the model cannot fix or should not see: HTTP 429/5xx and gateway error bodies (retry with backoff), context overflow (compact and retry), oversized outputs (clip with a note), a summary that came back with tool calls (deterministic fallback). They are counted in `harness_caught`.

# Run

```
pip install -r requirements.txt
echo LLM_API_KEY=... > .env
python -m pytest -q tests                       # 26 tests, fake server, no key needed
python harness.py --config configs/improved.json
```

| File | Role |
| :--- | :--- |
| [agent.py](agent.py) | the original loop from the task, plus metrics |
| [harness.py](harness.py) | improved loop: dynamic tools and skills, compaction, error policy |
| [tools.py](tools.py) | tool registry, argument validation, output clipping |
| [llm.py](llm.py) | `/chat/completions` client: streaming (TTFT), retries |
| [metrics.py](metrics.py) | run metrics and aggregation over runs |
| [skills/](skills/) | example skills, loaded on demand |
| [AGENTS.md](AGENTS.md) | notes for coding agents; the session log is in [logs/](logs/) |

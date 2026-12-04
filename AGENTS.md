# AGENTS.md

Guide for coding agents working in this repo.

- Layout: code in `loola/` (`harness.py` improved loop, `agent.py` original loop, `tools.py`, `llm.py`, `metrics.py`, `config.py`), run configs in `configs/`, benchmark in `bench/`, tests in `tests/`, one-off scripts in `scripts/`.
- Run: `python -m loola.harness --config configs/improved-long.json`; tests: `python -m pytest -q tests`.
- `loola/agent.py` — the original agent loop (OpenAI-compatible `/chat/completions`, tools via function calling).
- `TASK.md` — the assignment; keep answers to its two questions in README when done.
- `logs/` — session logs with the development agent and benchmark runs.
- Keep the system prompt and tool list a stable prefix: do not mutate earlier messages (prompt cache).
- Measure tokens via `usage` from the API response; compare baseline vs. changed harness on the same task.

- `SESSION_LOG.md` — the log of the development session with the agent (key and email redacted).

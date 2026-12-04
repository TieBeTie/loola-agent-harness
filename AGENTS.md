# AGENTS.md

Guide for coding agents working in this repo.

- `agent.py` — the agent loop (OpenAI-compatible `/chat/completions`, tools via function calling).
- `TASK.md` — the assignment; keep answers to its two questions in README when done.
- `logs/` — session logs with the development agent and benchmark runs.
- Keep the system prompt and tool list a stable prefix: do not mutate earlier messages (prompt cache).
- Measure tokens via `usage` from the API response; compare baseline vs. changed harness on the same task.

- `SESSION_LOG.md` — the log of the development session with the agent (key and email redacted).

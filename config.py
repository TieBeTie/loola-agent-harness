"""Harness settings: config.json, overridden by environment variables; the API key comes only from the environment or .env."""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


def load(path: str | None = None) -> dict:
    _load_dotenv(os.path.join(ROOT, ".env"))
    with open(path or os.environ.get("HARNESS_CONFIG", os.path.join(ROOT, "config.json")), encoding="utf-8") as f:
        cfg = json.load(f)
    llm = cfg["llm"]
    llm["base_url"] = os.environ.get("LLM_BASE_URL", llm["base_url"])
    llm["model"] = os.environ.get("LLM_MODEL", llm["model"])
    llm["api_key"] = os.environ.get(llm["api_key_env"], "")
    return cfg


CONFIG = load()

"""Harness settings.

`config.json` holds every constant. A run config in `configs/` names it as `base` and
overrides only what differs, plus `run.task` and `run.check`:

    python -m loola.harness --config configs/baseline.json

Environment variables LLM_BASE_URL and LLM_MODEL override the config; the API key comes
only from the environment or `.env` (variable named by llm.api_key_env).
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root


def _load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if "base" in cfg:
        base = _read(os.path.join(os.path.dirname(os.path.abspath(path)), cfg.pop("base")))
        cfg = _merge(base, cfg)
    return cfg


def load(path: str | None = None) -> dict:
    _load_dotenv(os.path.join(ROOT, ".env"))
    cfg = _read(path or os.environ.get("HARNESS_CONFIG", os.path.join(ROOT, "config.json")))
    llm = cfg["llm"]
    llm["base_url"] = os.environ.get("LLM_BASE_URL", llm["base_url"])
    llm["model"] = os.environ.get("LLM_MODEL", llm["model"])
    llm["api_key"] = os.environ.get(llm["api_key_env"], "")
    return cfg


CONFIG = load()

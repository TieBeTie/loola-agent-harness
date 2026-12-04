"""Tool registry: a JSON schema and a Python function per tool, plus argument validation.

The harness never puts this whole registry into the request in dynamic mode: the model
sees one line per tool in the system prompt and fetches full schemas with `tool_search`.
"""
import json, os, re, shutil, subprocess, urllib.request

from loola.config import CONFIG

MAX_OUTPUT_CHARS = CONFIG["context"]["tool_output_chars"]  # one tool result never floods the window


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Deterministic head + tail truncation, applied once when the result enters the history."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [harness cut {len(text) - limit} chars; narrow the command to see them] ...\n{text[-half:]}"


def _shell(command: str, timeout: int) -> str:
    bash = shutil.which("bash")
    argv = [bash, "-c", command] if bash else command
    try:
        result = subprocess.run(argv, shell=bash is None, capture_output=True, text=True,
                                timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        partial = (e.stdout or "") if isinstance(e.stdout, str) else ""
        return f"Error: command timed out after {timeout}s. Partial output:\n{partial}"
    out = result.stdout + (f"\nSTDERR:\n{result.stderr}" if result.stderr else "")
    return f"Exit code: {result.returncode}\n{out}"


def bash(command: str, timeout: int = 120) -> str:
    return _shell(command, min(int(timeout), 600))


def read_file(path: str, offset: int = 1, limit: int = 400) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    chunk = lines[offset - 1: offset - 1 + limit]
    body = "".join(f"{i}\t{line}" for i, line in enumerate(chunk, offset))
    more = f"\n[{len(lines) - (offset - 1 + len(chunk))} more lines]" if offset - 1 + len(chunk) < len(lines) else ""
    return body + more


def write_file(path: str, content: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


def edit_file(path: str, old: str, new: str) -> str:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    count = text.count(old)
    if count != 1:
        return f"Error: `old` occurs {count} times in {path}; it must occur exactly once. Add surrounding lines."
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(old, new))
    return f"Edited {path}"


def list_dir(path: str = ".", depth: int = 2) -> str:
    rows, base = [], os.path.abspath(path)
    for root, dirs, files in os.walk(base):
        level = root[len(base):].count(os.sep)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__"))
        if level >= depth:
            dirs[:] = []
        rows += [os.path.relpath(os.path.join(root, n), base) for n in sorted(files)]
    return "\n".join(rows) or "(empty)"


def grep(pattern: str, path: str = ".", glob: str = "") -> str:
    regex, hits = re.compile(pattern), []
    walk = [(os.path.dirname(path), [], [os.path.basename(path)])] if os.path.isfile(path) else os.walk(path)
    for root, dirs, files in walk:
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
        for name in files:
            if glob and not re.fullmatch(glob.replace(".", r"\.").replace("*", ".*"), name):
                continue
            full = os.path.join(root, name)
            try:
                with open(full, encoding="utf-8") as f:
                    hits += [f"{full}:{i}: {line.rstrip()}" for i, line in enumerate(f, 1) if regex.search(line)]
            except (UnicodeDecodeError, OSError):
                continue
    return "\n".join(hits[:200]) or "(no matches)"


def run_python(code: str, timeout: int = 60) -> str:
    import sys
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"Error: python timed out after {timeout}s"
    return f"Exit code: {r.returncode}\n{r.stdout}" + (f"\nSTDERR:\n{r.stderr}" if r.stderr else "")


def run_tests(path: str = ".", args: str = "-q") -> str:
    return _shell(f"cd {json.dumps(path)} && python -m pytest {args}", 600)


def git(args: str) -> str:
    return _shell(f"git {args}", 120)


def http_get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read(200_000).decode("utf-8", errors="replace")


def json_query(path: str, expression: str) -> str:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key in [k for k in re.split(r"[.\[\]]", expression) if k]:
        data = data[int(key)] if isinstance(data, list) else data[key]
    return json.dumps(data, ensure_ascii=False, indent=2)


def find_files(name_glob: str, path: str = ".") -> str:
    rx = re.compile(name_glob.replace(".", r"\.").replace("*", ".*") + "$")
    out = [os.path.join(r, n) for r, _, fs in os.walk(path) for n in fs if rx.match(n)]
    return "\n".join(out[:300]) or "(none)"


def _schema(name, description, properties, required, func):
    return name, {"schema": {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}, "func": func}


S, I = {"type": "string"}, {"type": "integer"}
REGISTRY = dict([
    _schema("bash", "Execute a shell command and return exit code, stdout and stderr.",
            {"command": {**S, "description": "The bash command to execute."}, "timeout": {**I, "description": "Seconds, max 600."}},
            ["command"], bash),
    _schema("read_file", "Read a text file with line numbers.",
            {"path": S, "offset": {**I, "description": "First line, 1-based."}, "limit": {**I, "description": "Number of lines."}},
            ["path"], read_file),
    _schema("write_file", "Create or overwrite a file with the given content.", {"path": S, "content": S}, ["path", "content"], write_file),
    _schema("edit_file", "Replace one exact occurrence of `old` with `new` in a file.", {"path": S, "old": S, "new": S},
            ["path", "old", "new"], edit_file),
    _schema("list_dir", "List files under a directory.", {"path": S, "depth": I}, [], list_dir),
    _schema("grep", "Search files for a regular expression.", {"pattern": S, "path": S, "glob": {**S, "description": "File name glob, e.g. *.py"}},
            ["pattern"], grep),
    _schema("find_files", "Find files by name glob.", {"name_glob": S, "path": S}, ["name_glob"], find_files),
    _schema("run_python", "Run a Python snippet in a fresh interpreter.", {"code": S, "timeout": I}, ["code"], run_python),
    _schema("run_tests", "Run pytest in a directory.", {"path": S, "args": S}, [], run_tests),
    _schema("git", "Run a git command, e.g. `status` or `diff HEAD~1`.", {"args": S}, ["args"], git),
    _schema("http_get", "Fetch a URL and return the body text.", {"url": S}, ["url"], http_get),
    _schema("json_query", "Read a JSON file and return the value at a dotted path, e.g. `items[0].name`.",
            {"path": S, "expression": S}, ["path", "expression"], json_query),
])

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def validate(name: str, arguments: dict) -> str | None:
    """Return an error for the model if arguments do not match the schema, else None."""
    params = REGISTRY[name]["schema"]["function"]["parameters"]
    missing = [k for k in params["required"] if k not in arguments]
    unknown = [k for k in arguments if k not in params["properties"]]
    wrong = [k for k, v in arguments.items() if k in params["properties"]
             and not isinstance(v, _TYPES[params["properties"][k]["type"]])]
    if not (missing or unknown or wrong):
        return None
    parts = [f"missing {missing}" if missing else "", f"unknown {unknown}" if unknown else "", f"wrong type {wrong}" if wrong else ""]
    return (f"Error: invalid arguments for {name}: {'; '.join(p for p in parts if p)}. "
            f"Schema: {json.dumps(params, ensure_ascii=False)}")


def catalog() -> str:
    """One line per tool: what the model sees in the system prompt in dynamic mode."""
    return "\n".join(f"- {n}: {t['schema']['function']['description']}" for n, t in REGISTRY.items())

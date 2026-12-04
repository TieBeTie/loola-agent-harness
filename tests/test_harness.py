"""Tests for the improved harness: dynamic tool/skill loading, compaction, prefix stability, error handling."""
import json, os, sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loola import config
from loola.harness import Harness
from loola.tools import REGISTRY
from fake_llm import FakeLLM, tool_call


def make(fake, tmp_path, *, mode="dynamic", compaction=True, window=16000, keep=4000):
    cfg = config.load()
    cfg["llm"] |= {"base_url": fake.url, "api_key": "x", "stream": False, "retries": 2}
    cfg["tools"]["mode"] = mode
    cfg["context"] |= {"compaction": compaction, "window_tokens": window, "keep_recent_tokens": keep}
    cfg["logs_dir"] = str(tmp_path)
    return Harness(cfg)


@pytest.fixture
def fakes():
    made = []
    yield lambda *a, **k: made.append(FakeLLM(*a, **k)) or made[-1]
    for f in made:
        f.close()


# --- dynamic loading ---------------------------------------------------------------------

def test_dynamic_mode_sends_only_core_tools_and_a_catalog(fakes, tmp_path):
    fake = fakes([{"content": "done"}])
    make(fake, tmp_path).run("t")
    req = fake.requests[0]
    assert {t["function"]["name"] for t in req["tools"]} == {"bash", "tool_search", "use_tool", "load_skill"}
    system = req["messages"][0]["content"]
    assert "- grep:" in system and "- json_query:" in system         # one line per deferred tool
    assert "python-debugging" in system                               # skill catalog


def test_all_mode_sends_every_schema(fakes, tmp_path):
    fake = fakes([{"content": "done"}])
    make(fake, tmp_path, mode="all").run("t")
    assert {t["function"]["name"] for t in fake.requests[0]["tools"]} == set(REGISTRY)


def test_tool_search_then_use_tool(fakes, tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    fake = fakes([
        {"tool_calls": [tool_call("tool_search", {"query": "select:read_file"})]},
        {"tool_calls": [tool_call("use_tool", {"name": "read_file", "arguments": {"path": str(tmp_path / "a.txt")}})]},
        {"content": "done"},
    ])
    h = make(fake, tmp_path)
    h.run("t")
    search_result = fake.requests[1]["messages"][-1]["content"]
    assert '"name": "read_file"' in search_result                       # full schema came back as a tool result
    assert "1\thello" in fake.requests[2]["messages"][-1]["content"]
    s = h.metrics.summary(None)
    assert s["loads"] == 1 and s["missed_loads"] == 0 and s["unused_loads"] == 0


def test_load_skill_returns_body(fakes, tmp_path):
    fake = fakes([{"tool_calls": [tool_call("load_skill", {"name": "test-driven-fix"})]}, {"content": "done"}])
    make(fake, tmp_path).run("t")
    assert "FAILS for the right reason" in fake.requests[1]["messages"][-1]["content"]


# --- prefix stability ----------------------------------------------------------------------

def test_prefix_is_stable_and_history_append_only(fakes, tmp_path):
    fake = fakes([
        {"tool_calls": [tool_call("tool_search", {"query": "grep"})]},
        {"tool_calls": [tool_call("bash", {"command": "echo a"}, "1"), tool_call("bash", {"command": "echo b"}, "2")]},
        {"content": "done"},
    ])
    make(fake, tmp_path).run("t")
    first = fake.requests[0]
    for prev, cur in zip(fake.requests, fake.requests[1:]):
        assert cur["tools"] == first["tools"]                            # tools never change
        assert cur["messages"][:len(prev["messages"])] == prev["messages"]  # only appended
    # two calls of one turn live in ONE assistant message, followed by two tool results
    msgs = fake.requests[2]["messages"]
    assert len(msgs[-3]["tool_calls"]) == 2 and [m["role"] for m in msgs[-2:]] == ["tool", "tool"]


# --- compaction ----------------------------------------------------------------------------

def big_output_turns(n):
    return [{"tool_calls": [tool_call("bash", {"command": f"python -c \"print('x' * 3000)\" # {i}"}, str(i))]} for i in range(n)]


def test_compaction_shrinks_history_and_keeps_prefix(fakes, tmp_path):
    script = big_output_turns(7) + [{"content": "done"}]
    fake = fakes(script)
    h = make(fake, tmp_path, window=6000, keep=1500)
    h.run("t")
    assert h.metrics.compactions >= 1
    summary_req = next(r for r in fake.requests if "Summarize" in str(r["messages"][-1].get("content")))
    before = fake.requests[fake.requests.index(summary_req) - 1]["messages"]
    assert summary_req["messages"][:len(before)] == before                # summary request reuses the cached history
    after = fake.requests[fake.requests.index(summary_req) + 1]["messages"]
    assert after[:2] == before[:2]                                       # system + task unchanged
    assert "SUMMARY: printed x six times" in after[2]["content"]
    assert after[3]["role"] == "assistant"                               # tail starts at a turn boundary
    ids = {tc["id"] for m in after if m["role"] == "assistant" for tc in m.get("tool_calls") or []}
    assert all(m["tool_call_id"] in ids for m in after if m["role"] == "tool")  # no orphan results
    assert len(json.dumps(after)) < len(json.dumps(before))


def test_no_compaction_when_disabled(fakes, tmp_path):
    fake = fakes(big_output_turns(6) + [{"content": "done"}])
    h = make(fake, tmp_path, compaction=False, window=6000, keep=1500)
    h.run("t")
    assert h.metrics.compactions == 0


def test_loaded_schemas_survive_compaction(fakes, tmp_path):
    script = [{"tool_calls": [tool_call("tool_search", {"query": "select:git"})]}] + big_output_turns(6) + \
             [{"content": "SUMMARY"}, {"content": "done"}]
    fake = fakes(script)
    make(fake, tmp_path, window=6000, keep=1500).run("t")
    last = fake.requests[-1]["messages"]
    assert '"name": "git"' in last[2]["content"]                         # re-stated in the summary message


# --- errors --------------------------------------------------------------------------------

def test_invalid_json_arguments_go_back_to_model(fakes, tmp_path):
    fake = fakes([{"tool_calls": [tool_call("bash", '{"command": "ls"')]}, {"content": "done"}])
    make(fake, tmp_path).run("t")
    assert "not valid JSON" in fake.requests[1]["messages"][-1]["content"]


def test_wrong_arguments_get_schema(fakes, tmp_path):
    fake = fakes([{"tool_calls": [tool_call("use_tool", {"name": "grep", "arguments": {"patern": "x"}})]}, {"content": "done"}])
    make(fake, tmp_path).run("t")
    msg = fake.requests[1]["messages"][-1]["content"]
    assert "missing ['pattern']" in msg and "Schema:" in msg


def test_unknown_tool_lists_names(fakes, tmp_path):
    fake = fakes([{"tool_calls": [tool_call("use_tool", {"name": "grpe", "arguments": {}})]}, {"content": "done"}])
    make(fake, tmp_path).run("t")
    assert "Did you mean" in fake.requests[1]["messages"][-1]["content"]


def test_long_output_is_clipped_once(fakes, tmp_path):
    fake = fakes([{"tool_calls": [tool_call("bash", {"command": "python -c \"print('y' * 50000)\""})]}, {"content": "done"}])
    h = make(fake, tmp_path)
    h.run("t")
    content = fake.requests[1]["messages"][-1]["content"]
    assert "harness cut" in content and len(content) < 13_000
    assert h.metrics.harness_caught["clipped_output"] == 1


def test_server_errors_are_retried_by_harness(fakes, tmp_path):
    fake = fakes([{"content": "done"}], fail_first=2)
    h = make(fake, tmp_path)
    h.run("t")
    assert h.metrics.harness_caught["http_503"] == 2 and len(fake.requests) == 1


def test_loaded_skills_survive_compaction(fakes, tmp_path):
    script = [{"tool_calls": [tool_call("load_skill", {"name": "test-driven-fix"})]}] + big_output_turns(6) + [{"content": "done"}]
    fake = fakes(script)
    h = make(fake, tmp_path, window=6000, keep=1500)
    h.run("t")
    assert h.metrics.compactions >= 1
    assert "FAILS for the right reason" in fake.requests[-1]["messages"][2]["content"]  # skill body restated


def test_direct_call_of_catalog_tool_is_executed(fakes, tmp_path):
    (tmp_path / "a.txt").write_text("hi\n")
    fake = fakes([{"tool_calls": [tool_call("read_file", {"path": str(tmp_path / "a.txt")})]}, {"content": "done"}])
    h = make(fake, tmp_path)
    h.run("t")
    assert "1\thi" in fake.requests[1]["messages"][-1]["content"]
    assert h.metrics.summary(None)["missed_loads"] == 1        # still counted as a missed load


def test_continue_until_check(fakes, tmp_path):
    flag = tmp_path / "ok"
    fake = fakes([{"content": "I think I am done"},
                  {"tool_calls": [tool_call("bash", {"command": f"touch '{flag.as_posix()}'"})]},
                  {"content": "done"}])
    h = make(fake, tmp_path)
    h.cfg["run"] = {"continue_until_check": 3}
    check = f'python -c "import os,sys; sys.exit(0 if os.path.exists(r\'{flag}\') else 1)"'
    s = h.run("t", check)
    assert s["success"] == 1 and len(fake.requests) == 3
    assert "not solved yet" in fake.requests[1]["messages"][-1]["content"]


def test_window_is_enforced_without_compaction(fakes, tmp_path):
    fake = fakes(big_output_turns(6) + [{"content": "done"}])
    h = make(fake, tmp_path, compaction=False, window=4000, keep=1500)
    h.run("t")
    assert h.metrics.harness_caught["window_exceeded"] == 1      # stopped like a real server would refuse
    assert all(len(json.dumps(r["messages"])) // 4 <= 4000 for r in fake.requests)

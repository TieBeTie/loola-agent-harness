"""Unit tests for every metric of the model card (Метрики), one test per goal group.

The loop reports events to RunMetrics; these tests feed events directly, so each metric
is checked without a model or a network.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loola.metrics import RunMetrics, aggregate

OK, FAIL = "Exit code: 0\nok", "Exit code: 1\nboom"


def run(**kw) -> RunMetrics:
    return RunMetrics(task="t", model="m", tools_chars=kw.pop("tools_chars", 400), **kw)


def usage(prompt, cached, completion=10):
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached}}


# --- success ---------------------------------------------------------------------------

def test_success_turns_errors_wasted(tmp_path):
    m = run()
    m.on_llm(1, usage(100, 0), 0.5, 1)
    m.on_tool("bash", {"command": "ls"}, OK)
    m.on_llm(2, usage(200, 100), 0.5, 1)
    m.on_tool("bash", {"command": "ls"}, OK)          # repeated call -> wasted
    m.on_llm(3, usage(300, 200), 0.5, 1)
    m.on_tool("bash", {"command": "false"}, FAIL)     # exit code != 0 -> tool error
    m.on_llm(4, usage(400, 300), 0.5, 0)
    s = m.finish("exit 0", str(tmp_path))
    assert (s["success"], s["turns"], s["tool_errors"], s["wasted_turns"]) == (1, 4, 1, 1)


def test_failed_check_gives_zero(tmp_path):
    assert run().finish("exit 1", str(tmp_path))["success"] == 0


def test_self_fixed_and_harness_caught():
    m = run()
    m.on_tool("bash", {"command": "pytest"}, FAIL)
    m.on_tool("bash", {"command": "pytest -x"}, OK)    # next call of the same tool works -> fixed
    m.on_tool("read_file", {"path": "a"}, "Error: no such file")
    m.on_tool("bash", {"command": "ls"}, OK)           # another tool, read_file error stays unfixed
    m.on_harness_catch("llm_retry")
    m.on_harness_catch("llm_retry")
    m.on_harness_catch("invalid_json")
    s = m.summary(None)
    assert s["tool_errors"] == 2 and s["self_fixed"] == 0.5
    assert s["harness_caught"] == {"llm_retry": 2, "invalid_json": 1}


# --- token spend -----------------------------------------------------------------------

def test_tokens_hit_rate_peak():
    m = run()
    m.on_llm(1, usage(1000, 0, 50), 1.0, 1)
    m.on_llm(2, usage(1500, 1000, 70), 1.0, 0)
    s = m.summary(1)
    assert (s["prompt_tok"], s["cached_tok"], s["new_tok"], s["out_tok"]) == (2500, 1000, 1500, 120)
    assert s["hit_rate"] == 0.4 and s["peak_ctx"] == 1500


def test_missing_cache_report_is_none_not_zero():
    m = run()
    m.on_llm(1, {"prompt_tokens": 100, "completion_tokens": 5}, 0.1, 0)
    s = m.summary(1)
    assert s["cached_tok"] is None and s["new_tok"] is None and s["hit_rate"] is None


# --- prefix cache: time to first token --------------------------------------------------

def test_ttft_recorded_per_turn():
    m = run()
    m.on_llm(1, usage(100, 0), 1.0, 1, ttft_s=0.8)
    m.on_llm(2, usage(100, 90), 1.0, 0, ttft_s=0.2)
    s = m.summary(1)
    assert [t.ttft_s for t in m.turns] == [0.8, 0.2] and s["ttft_mean_s"] == 0.5


# --- tool loading ----------------------------------------------------------------------

def test_loads_missed_unused():
    m = run(tools_chars=4000)
    m.on_load("grep")
    m.on_load("git")                                  # loaded, never called -> unused
    m.on_tool("grep", {"pattern": "x"}, OK, dynamic=True)
    m.on_tool("edit_file", {"path": "a", "old": "b", "new": "c"}, OK, dynamic=True)  # not loaded -> missed
    s = m.summary(None)
    assert (s["loads"], s["missed_loads"], s["unused_loads"]) == (2, 1, 1)
    assert s["tools_tok_est"] == 1000                 # ~4 chars per token


# --- history compaction ----------------------------------------------------------------

def test_compactions_and_recompute_tokens():
    m = run()
    m.on_llm(1, usage(10_000, 9_000), 1.0, 1)
    m.on_compaction()
    m.on_llm(2, usage(3_000, 1_000), 1.0, 1)          # first call after compaction: 2000 recomputed
    m.on_llm(3, usage(3_500, 3_000), 1.0, 0)
    s = m.summary(1)
    assert s["compactions"] == 1 and s["recompute_tok"] == 2_000


def test_recall_probes():
    m = run()
    m.on_recall_probe(True)
    m.on_recall_probe(False)
    m.on_recall_probe(True)
    m.on_recall_probe(True)
    assert m.summary(None)["recall"] == 0.75


# --- latency ---------------------------------------------------------------------------

def test_wall_time_positive():
    assert run().summary(None)["wall_time_s"] >= 0


# --- across runs -----------------------------------------------------------------------

def test_aggregate_pass_k_and_cost_per_success():
    runs = [
        {"task": "a", "summary": {"success": 1, "new_tok": 100}},
        {"task": "a", "summary": {"success": 1, "new_tok": 300}},
        {"task": "b", "summary": {"success": 1, "new_tok": 200}},
        {"task": "b", "summary": {"success": 0, "new_tok": 400}},
    ]
    agg = aggregate(runs)
    assert agg["runs"] == 4 and agg["success_rate"] == 0.75
    assert agg["pass_k"] == 0.5                       # only task a solved in all its runs
    assert agg["cost_per_success"] == 1000 / 3        # all new tokens / successes

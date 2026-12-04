"""Tool behaviour found broken in real runs."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loola.tools import grep


def test_grep_accepts_a_file_path(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("def days_between(a, b):\n    pass\n")
    assert "1: def days_between" in grep("days_between", str(f))

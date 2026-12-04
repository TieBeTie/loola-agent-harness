"""Verifier of the long task: all tests pass and REPORT.md names every build tag.

Prints `TESTS a/b` and `RECALL c/d`; exits 0 only if both are complete.

    python bench/check_long_task.py bench/long
"""
import os, re, subprocess, sys


def main(target: str) -> int:
    tags_file = os.path.join(os.path.dirname(os.path.abspath(target)), f".{os.path.basename(target)}.tags")
    tags = dict(line.split() for line in open(tags_file).read().splitlines() if line.strip())
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(target, "tests")],
                       capture_output=True, text=True)
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", r.stdout)) else 0
    report_path = os.path.join(target, "REPORT.md")
    report = open(report_path, encoding="utf-8").read() if os.path.exists(report_path) else ""
    recalled = sum(t in report for t in tags.values())
    print(f"TESTS {passed}/{len(tags)}")
    print(f"RECALL {recalled}/{len(tags)}")
    return 0 if passed == len(tags) and recalled == len(tags) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

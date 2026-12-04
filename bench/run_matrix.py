"""Run several configs several times and print a `baseline → improved` table.

    python bench/run_matrix.py configs/baseline-long.json configs/improved-long.json --repeats 3 --out logs/matrix-long.json
"""
import argparse, glob, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loola.metrics import aggregate

KEYS = ["success", "turns", "tool_errors", "wasted_turns", "prompt_tok", "new_tok", "out_tok", "hit_rate",
        "ttft_mean_s", "tools_tok_est", "loads", "missed_loads", "peak_ctx", "compactions", "recompute_tok", "recall", "wall_time_s"]


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", default="logs/matrix.json")
    p.add_argument("--timeout", type=int, default=None, help="seconds per run")
    args = p.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results = {}
    for cfg in args.configs:
        name, runs = os.path.splitext(os.path.basename(cfg))[0], []
        for i in range(args.repeats):
            before = set(glob.glob(os.path.join(root, "logs", "run-*.json")))
            with open(os.path.join(root, "logs", f"{name}-{i}.out"), "w", encoding="utf-8") as out:
              try:
                subprocess.run([sys.executable, "-u", "-X", "utf8", "-m", "loola.harness", "--config", cfg], cwd=root, stdout=out, stderr=subprocess.STDOUT, timeout=args.timeout)
              except subprocess.TimeoutExpired:
                print(f"{name} #{i}: timed out after {args.timeout}s", flush=True)
            time.sleep(1)  # run logs are named by the second
            new = sorted(set(glob.glob(os.path.join(root, "logs", "run-*.json"))) - before)
            if new:
                runs.append(json.load(open(new[-1], encoding="utf-8")))
            print(f"{name} #{i}: {runs[-1]['summary'] if new else 'no log'}", flush=True)
        results[name] = {"runs": [r["summary"] for r in runs], "aggregate": aggregate(runs),
                         "mean": {k: mean([r["summary"].get(k) for r in runs]) for k in KEYS}}
    json.dump(results, open(os.path.join(root, args.out), "w", encoding="utf-8"), indent=2)
    names = list(results)
    print("\n| metric | " + " | ".join(names) + " |\n| :--- |" + " :--- |" * len(names))
    for k in ["success_rate", "pass_k", "cost_per_success"]:
        print(f"| {k} | " + " | ".join(str(results[n]["aggregate"][k]) for n in names) + " |")
    for k in KEYS[1:]:
        print(f"| {k} | " + " | ".join(str(results[n]["mean"][k]) for n in names) + " |")


if __name__ == "__main__":
    main()

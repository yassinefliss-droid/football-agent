"""Regression gate for CI: fail when the evaluation scores drop below the committed baseline.

    python -m eval.judge.regression            # compare eval/results.json with eval/judge/baseline.json
    python -m eval.judge.regression --update   # accept the current results as the new baseline

Metrics: accuracy and tool-routing rate per question type (from eval/run_eval.py) and,
if present, the mean score of every judge configuration. A drop larger than --tolerance
(default 0.10 = 10 points) on any metric exits with code 1, which blocks the pull request.
With 26-38 questions one question is ~3-4 points: the tolerance absorbs LLM noise, not bugs of 1 question.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.judge.common import DATA_DIR, EVAL_DIR, JUDGE_DIR, METRICS, read_jsonl  # noqa: E402

BASELINE = JUDGE_DIR / "baseline.json"
RESULTS = EVAL_DIR / "results.json"


def compute_metrics(details: list[dict], judge_scores: dict[str, list[dict]] | None = None) -> dict[str, float]:
    metrics = {}
    for qtype in ["sql", "rag", "mixed", "all"]:
        subset = [d for d in details if qtype == "all" or d["type"] == qtype]
        if subset:
            metrics[f"accuracy/{qtype}"] = sum(d["correct"] for d in subset) / len(subset)
            metrics[f"routing/{qtype}"] = sum(d["routed"] for d in subset) / len(subset)
    for name, rows in (judge_scores or {}).items():
        for m in METRICS:
            values = [r[m] for r in rows if r.get(m) is not None]
            if values:
                metrics[f"judge/{name}/{m}"] = sum(values) / len(values)
    return metrics


def find_regressions(current: dict[str, float], baseline: dict[str, float], tolerance: float) -> list[str]:
    """Metrics that dropped by more than `tolerance` (relative to the baseline scale: 1-5 judges use 5x tolerance)."""
    problems = []
    for key, base in baseline.items():
        if key not in current:
            problems.append(f"{key}: missing from the current run (baseline {base:.2f})")
            continue
        allowed = tolerance * (5 if key.startswith("judge/") and "/custom/" in key else 1)
        if base - current[key] > allowed:
            problems.append(f"{key}: {current[key]:.2f} < baseline {base:.2f} (allowed drop {allowed:.2f})")
    return problems


def load_current() -> dict[str, float]:
    details = json.loads(RESULTS.read_text())
    judge_scores = {}
    for path in sorted(DATA_DIR.glob("scores_*.jsonl")):
        _, tool, judge = path.stem.split("_", 2)
        judge_scores[f"{tool}/{judge}"] = read_jsonl(path)
    return compute_metrics(details, judge_scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.10)
    args = parser.parse_args()

    current = load_current()
    if args.update:
        BASELINE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        print(f"Baseline updated ({len(current)} metrics) -> {BASELINE}")
        return
    if not BASELINE.exists():
        sys.exit("No baseline: run with --update on a known-good version first.")
    problems = find_regressions(current, json.loads(BASELINE.read_text()), args.tolerance)
    if problems:
        print("REGRESSION:\n- " + "\n- ".join(problems))
        sys.exit(1)
    print(f"OK: no metric dropped by more than {args.tolerance:.0%} ({len(current)} metrics checked).")


if __name__ == "__main__":
    main()

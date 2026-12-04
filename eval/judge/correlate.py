"""Step 4: do the judges agree with the human? Spearman correlation + bootstrap 95% CI.

    python -m eval.judge.correlate

For every (tool, judge) pair and metric, compares its scores with:
  - the human annotations (data/annotations.csv), when filled: the real question of the study;
  - the deterministic check `auto_correct` (eval/checks.py): available right away, but it measures
    factual correctness, not faithfulness, so read it as a sanity check only.
It also compares the pairs with each other (does the judge change the verdict?).
Spearman compares rankings, so it works across scales (1-5, 0-1, pass/fail).
"""
import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scipy.stats import spearmanr  # noqa: E402

from eval.judge.annotate import load_annotations  # noqa: E402
from eval.judge.common import ANSWERS, DATA_DIR, EVAL_DIR, METRICS, read_jsonl  # noqa: E402


def spearman_ci(x: list[float], y: list[float], n_boot: int = 2000, seed: int = 0):
    """(rho, low, high, n). rho is None when undefined (constant scores, or fewer than 5 pairs)."""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    if n < 5 or len({a for a, _ in pairs}) < 2 or len({b for _, b in pairs}) < 2:
        return None, None, None, n
    rho = spearmanr(*zip(*pairs)).statistic
    rng, boots = random.Random(seed), []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        xs, ys = zip(*sample)
        if len(set(xs)) > 1 and len(set(ys)) > 1:
            boots.append(spearmanr(xs, ys).statistic)
    boots.sort()
    if len(boots) < 100:
        return rho, None, None, n
    return rho, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], n


def fmt(res) -> str:
    rho, lo, hi, n = res
    if rho is None:
        return f"n/a (n={n})"
    ci = f" [{lo:+.2f}, {hi:+.2f}]" if lo is not None else ""
    return f"{rho:+.2f}{ci} (n={n})"


def load_all_scores() -> dict[str, dict[str, dict]]:
    """name 'tool/judge' -> id -> {faithfulness, relevance}"""
    out = {}
    for path in sorted(DATA_DIR.glob("scores_*.jsonl")):
        _, tool, judge = path.stem.split("_", 2)
        out[f"{tool}/{judge}"] = {r["id"]: r for r in read_jsonl(path)}
    return out


def build_report() -> str:
    scores = load_all_scores()
    answers = {r["id"]: r for r in read_jsonl(ANSWERS)} if ANSWERS.exists() else {}
    human = load_annotations()
    ids = sorted(answers)
    lines = ["# LLM-as-a-Judge vs human annotations", "",
             f"{len(answers)} answers, {len(human)} annotated ({', '.join(sorted({r.get('annotator') or 'human' for r in human.values()}))}), "
             f"{len(scores)} judge configurations.", "",
             "Spearman rho, bootstrap 95% CI in brackets. With so few questions the CI is wide: read the sign "
             "and the order of magnitude, not the second decimal.", ""]

    def column(name: str, metric: str, subset: list[str]) -> list:
        return [scores[name].get(i, {}).get(metric) for i in subset]

    if human:
        h_ids = [i for i in ids if i in human]
        lines += ["## Judge vs human", "", "| Tool / judge | Faithfulness | Relevance |", "|---|---|---|"]
        for name in scores:
            cells = [fmt(spearman_ci(column(name, m, h_ids), [human[i][f"human_{m}"] for i in h_ids])) for m in METRICS]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines += ["## Judge vs human", "", "_No human annotation yet: fill data/annotations.csv "
                  "(python -m eval.judge.annotate) and rerun._", ""]

    if answers:
        auto = [answers[i]["auto_correct"] for i in ids]
        lines += ["## Judge vs automatic check (factual correctness, sanity check)", "",
                  "| Tool / judge | Faithfulness | Relevance |", "|---|---|---|"]
        for name in scores:
            lines.append(f"| {name} | " + " | ".join(fmt(spearman_ci(column(name, m, ids), auto)) for m in METRICS) + " |")
        lines.append("")

    if len(scores) > 1:
        lines += ["## Agreement between judges (does the choice of judge change the scores?)", "",
                  "| Pair | Faithfulness | Relevance |", "|---|---|---|"]
        for a, b in itertools.combinations(scores, 2):
            cells = [fmt(spearman_ci(column(a, m, ids), column(b, m, ids))) for m in METRICS]
            lines.append(f"| {a} vs {b} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = build_report()
    (EVAL_DIR / "judge" / "results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()

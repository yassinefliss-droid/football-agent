"""Step 2: create the human annotation sheet (the part only YOU can do).

    python -m eval.judge.annotate        # writes data/annotations.csv (never overwrites your scores)

Open the CSV and fill the 3 score columns for every row, from 1 (bad) to 5 (perfect):
  human_faithfulness : is every claim of the answer supported by the 'contexts' column? (invented = low)
  human_relevance    : does the answer really address the question?
  human_correctness  : is it factually correct? (optional, not scored by the judges)
Judge the answer as a user would, BEFORE looking at any judge score, to avoid anchoring.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.judge.common import ANNOTATIONS, ANSWERS, read_jsonl  # noqa: E402

COLUMNS = ["id", "question", "answer", "contexts", "human_faithfulness", "human_relevance", "human_correctness", "annotator"]


def load_annotations() -> dict[str, dict]:
    """id -> row, for rows where the human scores are filled (integers 1-5)."""
    if not ANNOTATIONS.exists():
        return {}
    out = {}
    with ANNOTATIONS.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                row["human_faithfulness"] = int(row["human_faithfulness"])
                row["human_relevance"] = int(row["human_relevance"])
            except (ValueError, KeyError):
                continue  # not annotated yet
            out[row["id"]] = row
    return out


def main() -> None:
    existing = {}
    if ANNOTATIONS.exists():
        with ANNOTATIONS.open(newline="") as f:
            existing = {r["id"]: r for r in csv.DictReader(f)}
    with ANNOTATIONS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in read_jsonl(ANSWERS):
            old = existing.get(r["id"], {})
            writer.writerow({
                "id": r["id"], "question": r["question"], "answer": r["answer"],
                "contexts": " ||| ".join(r["contexts"])[:3000],
                **{c: old.get(c, "") for c in COLUMNS[4:]},  # keep scores already entered
            })
    print(f"Annotation sheet: {ANNOTATIONS}")


if __name__ == "__main__":
    main()

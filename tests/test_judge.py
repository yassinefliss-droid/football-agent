import random

from eval.judge.correlate import spearman_ci
from eval.judge.judges import judge_row, parse_score
from eval.judge.regression import compute_metrics, find_regressions
from eval.judge.synth import passages


def test_parse_score_variants():
    assert parse_score('{"score": 4, "reason": "ok"}') == 4
    assert parse_score('Score: 3 because...') == 3
    assert parse_score('{"score": 9}') is None
    assert parse_score("no idea") is None


def test_judge_row_uses_both_metrics():
    class FakeLLM:
        def invoke(self, prompt):
            return type("R", (), {"content": '{"score": 5, "reason": "x"}'})()

    row = {"id": "q1", "question": "q", "answer": "a", "contexts": ["ctx"]}
    assert judge_row(FakeLLM(), row) == {"id": "q1", "faithfulness": 5, "relevance": 5}


def test_spearman_perfect_and_undefined():
    rho, lo, hi, n = spearman_ci([1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60])
    assert abs(rho - 1.0) < 1e-9 and n == 6
    assert spearman_ci([1, 1, 1, 1, 1], [1, 2, 3, 4, 5])[0] is None  # constant scores: undefined
    assert spearman_ci([1, None, 3], [1, 2, 3])[0] is None  # too few pairs, None ignored


def test_spearman_ignores_missing_scores():
    rho, *_, n = spearman_ci([1, 2, 3, 4, 5, None], [1, 2, 3, 4, 5, 9])
    assert abs(rho - 1.0) < 1e-9 and n == 5


def test_regression_gate():
    details = [{"type": "sql", "correct": True, "routed": True}, {"type": "sql", "correct": False, "routed": True}]
    metrics = compute_metrics(details)
    assert metrics["accuracy/sql"] == 0.5 and metrics["routing/all"] == 1.0
    assert find_regressions(metrics, metrics, 0.1) == []
    worse = {**metrics, "accuracy/sql": 0.3}
    assert len(find_regressions(worse, metrics, 0.1)) == 1  # -20 points > 10 allowed
    assert find_regressions({**metrics, "accuracy/sql": 0.45}, metrics, 0.1) == []  # noise is tolerated
    assert "missing" in find_regressions({}, metrics, 0.1)[0]


def test_synth_passages_picks_long_paragraphs(tmp_path):
    (tmp_path / "Maracanazo.md").write_text("short\n\n" + "Uruguay won the 1950 final. " * 20)
    assert passages(tmp_path, random.Random(0), 5)[0][0] == "Maracanazo"


def test_resume_only_rescores_missing_rows(tmp_path, monkeypatch):
    import eval.judge.common as common

    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    monkeypatch.setattr(common, "ANSWERS", tmp_path / "answers.jsonl")
    common.write_jsonl(common.ANSWERS, [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    common.write_jsonl(common.scores_path("t", "j"), [
        {"id": "a", "faithfulness": 1, "relevance": 1},
        {"id": "b", "faithfulness": 1, "relevance": None},  # judge crashed on this one
    ])
    done, todo = common.resume("t", "j")
    assert [r["id"] for r in todo] == ["b", "c"]
    common.save_merged("t", "j", done, [{"id": "b", "faithfulness": None, "relevance": 0}, {"id": "c", "faithfulness": 1, "relevance": 1}])
    saved = {r["id"]: r for r in common.read_jsonl(common.scores_path("t", "j"))}
    assert saved["b"] == {"id": "b", "faithfulness": 1, "relevance": 0}  # old value kept, new one filled
    assert common.resume("t", "j")[1] == []

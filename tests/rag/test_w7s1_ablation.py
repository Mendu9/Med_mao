"""W7-S1 (S1A): the graph weight is selected on the tuning split with gold relevance only."""
from __future__ import annotations

from scripts import w7s1_ablation as A


def _q(qid, split):
    return {"question_id": qid, "category": "C-MH", "split": split,
            "hops": [{"hop": 1, "gold": [{"doc_id": f"{qid}-g1"}]}, {"hop": 2, "gold": [{"doc_id": f"{qid}-g2"}]}]}


def _rows(qids, good_weight):
    rows = {}
    for qid in qids:
        rows[qid] = {f"C@{w}": ([f"{qid}-g1", f"{qid}-g2"] if w == good_weight else ["x"] * 10) for w in A.WEIGHTS}
    return rows


def test_the_weight_that_wins_on_tuning_is_selected_whatever_held_out_says() -> None:
    questions = [_q("t1", "tuning"), _q("t2", "tuning"), _q("h1", "held_out")]
    rows = _rows(["t1", "t2"], 0.5) | _rows(["h1"], 1.0)
    assert A.select_weight("C", rows, questions)["weight"] == 0.5


def test_ties_go_to_the_smaller_weight() -> None:
    questions = [_q("t1", "tuning")]
    rows = {"t1": {f"C@{w}": ["t1-g1", "t1-g2"] for w in A.WEIGHTS}}
    assert A.select_weight("C", rows, questions)["weight"] == min(A.WEIGHTS)

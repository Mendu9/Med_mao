"""Gate 3's verdict (T-12): a comparison that called two different lists "equivalent" would be worthless.

The live run needs the cluster's credentials and is the owner's; what decides the verdict is tested here.
"""
from __future__ import annotations

import json

import pytest

import scripts.check_replica_equivalence as gate
from mao.rag.retrieval import replica_identity
from tests.rag.local_replica import replica_env


def _list(ids: str, base: float = 0.9) -> list[dict]:
    return [{"chunk_id": cid, "score": base - i * 0.01} for i, cid in enumerate(ids)]


class TestTheVerdict:
    @pytest.mark.parametrize("other", ["acb", "abz", "ab", ""])
    def test_any_difference_fails(self, other: str) -> None:
        assert gate.compare(_list("abc"), _list(other), top=3)["ids_match"] is False

    def test_identical_lists_match(self) -> None:
        assert gate.compare(_list("abc"), _list("abc"), top=3)["ids_match"] is True

    def test_two_empty_lists_prove_nothing(self) -> None:
        assert gate.compare([], [])["ids_match"] is False

    def test_only_the_compared_positions_count(self) -> None:
        assert gate.compare(_list("abc"), _list("abz"), top=2)["ids_match"] is True

    def test_a_score_difference_is_reported_not_failed(self) -> None:
        verdict = gate.compare(_list("ab"), _list("ab", base=0.5))
        assert verdict["ids_match"] is True and verdict["scores_within_tolerance"] is False

    def test_an_error_is_a_mismatch_and_carries_no_message(self) -> None:
        def broken(query: str) -> list[dict]:
            raise ConnectionError("https://cluster.example:6333 SECRET")

        rows = gate.compare_all([{"question_id": "q1", "question": "x"}], broken, lambda q: _list("a"), 10)
        assert rows == [{"question_id": "q1", "ids_match": False, "error": "cloud: ConnectionError"}]


@pytest.fixture
def run(tmp_path, capsys, monkeypatch):
    """``main`` against a real local store; the "cloud" answers from a list the test can change."""
    def _run(*argv: str, pin: str | None = None, cloud: str | None = None) -> tuple[int, dict | None, str]:
        with replica_env(tmp_path, stage=False, pin=pin) as r:
            monkeypatch.setattr("scripts.w7s1_evalset.load_frozen",
                                lambda: {"questions": [{"question_id": "q1", "question": "amyloid plaque"}]})
            real = gate.compare_all

            def compare_all(questions, _cloud, replica, top):
                answer = replica if cloud is None else (lambda q: _list(cloud))
                return real(questions, answer, replica, top)

            monkeypatch.setattr(gate, "compare_all", compare_all)
            body = json.loads((r.image / replica_identity.IDENTITY_FILE).read_text())
            (r.image / replica_identity.IDENTITY_FILE).write_text(json.dumps({**body, "host": "laptop"}))
            code = gate.main(["--replica", str(r.image), *argv])
            out = capsys.readouterr()
            assert not (r.image / "store" / ".lock").exists()  # Qdrant opened a copy, not the image
            return code, (json.loads(out.out) if out.out else None), r.digest + out.err
    return _run


def test_the_gate_pass_reports_the_digest_to_pin(run) -> None:
    code, body, tail = run("--pass", "gate")
    assert code == 0 and body["verdict"] == "EQUIVALENT"
    assert tail.startswith(body["content_digest"])
    assert "host" not in body["replica_identity"] and "numpy" in body["checked_with"]


def test_the_default_pass_requires_a_pin(run) -> None:
    code, body, tail = run()
    assert code == 2 and body is None and "no digest is pinned" in tail


def test_the_default_pass_refuses_another_digest(run) -> None:
    assert run(pin="f" * 64)[0] == 2


def test_the_default_pass_with_the_pin(run) -> None:
    assert run(pin="built")[0] == 0


def test_a_difference_fails_the_run(run) -> None:
    code, body, _ = run("--pass", "gate", cloud="xyz")
    assert code == 1 and body["verdict"] == "NOT EQUIVALENT"


def test_a_partial_run_is_never_a_verdict(run) -> None:
    code, body, _ = run("--pass", "gate", "--limit", "1")
    assert code == 1 and body["verdict"] == "PARTIAL"


def test_no_questions_is_not_equivalence() -> None:
    from tests.rag.reachable_package import fake_package

    assert gate.report(fake_package(), {}, "d", [], 10)["verdict"] == "NOT EQUIVALENT"

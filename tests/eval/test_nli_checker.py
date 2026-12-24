"""NLI-F1: the entailment score is read by the model's own label names, as a probability.

`cross-encoder/nli-deberta-v3-small` orders its classes 0 contradiction, 1 entailment, 2 neutral and
`predict()` returns raw logits. The checker read index 2 and compared a logit with a probability
threshold, so neutral claims passed as supported and supported claims counted towards the block. The
tests that used to live here mocked the encoder in the wrong order, which is how it stayed hidden.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from mao.core.config import NLI_ENTAILMENT_THRESHOLD
from mao.eval import nli_checker
from mao.eval.nli_checker import NLIUnavailable, check_all_claims, check_claim

#: The real model's `config.id2label` at fa2804872c3b4bd748f38c0185cc85775361e735.
REAL_LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}


class _Encoder:
    """Returns logits, exactly as `CrossEncoder.predict` does, and softmaxes only when asked to."""

    def __init__(self, rows: list[list[float]], labels: Any = REAL_LABELS) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=labels))
        self.rows, self.pairs = rows, []

    def predict(self, pairs: list[list[str]], apply_softmax: bool = False, batch_size: int = 32) -> list[list[float]]:
        self.pairs = pairs
        if not apply_softmax:
            return self.rows
        return [[math.exp(x) / sum(map(math.exp, row)) for x in row] for row in self.rows]


@pytest.fixture()
def use(monkeypatch: pytest.MonkeyPatch):
    def bind(rows: list[list[float]], labels: Any = REAL_LABELS) -> _Encoder:
        encoder = _Encoder(rows, labels)
        monkeypatch.setattr(nli_checker, "_get_encoder", lambda: encoder)
        return encoder
    return bind


ENTAILS, NEUTRAL, CONTRADICTS = [-3.0, 5.0, -2.0], [-2.0, -1.0, 4.0], [5.0, -3.0, -2.0]


@pytest.mark.parametrize(("logits", "entailed"), [(ENTAILS, True), (NEUTRAL, False), (CONTRADICTS, False)])
def test_only_an_entailed_claim_is_supported(use, logits, entailed) -> None:
    use([logits])
    assert check_claim("premise", "claim")["entailed"] is entailed
    assert check_all_claims(["claim"], "premise")[0]["entailed"] is entailed


def test_the_scores_are_the_probabilities_of_their_own_classes(use) -> None:
    use([[math.log(0.1), math.log(0.8), math.log(0.1)], [math.log(0.7), math.log(0.1), math.log(0.2)]])
    first, second = check_all_claims(["a", "b"], "premise")
    assert (first["score"], first["contradiction_score"]) == pytest.approx((0.8, 0.1))
    assert (second["score"], second["contradiction_score"]) == pytest.approx((0.1, 0.7))


def test_the_threshold_is_compared_with_a_probability_not_a_logit(use) -> None:
    """Logit 1.0 is above 0.75; its probability here is about 0.39."""
    use([[0.0, 1.0, 0.9]])
    result = check_claim("premise", "claim")
    assert result["score"] < NLI_ENTAILMENT_THRESHOLD and result["entailed"] is False


@pytest.mark.parametrize("labels", [
    {0: "entailment", 1: "neutral", 2: "contradiction"},
    {"0": "Entailment", "1": "NEUTRAL", "2": "Contradiction"},
])
def test_the_index_follows_the_models_own_labels(use, labels) -> None:
    use([[5.0, -2.0, -3.0]], labels)
    result = check_claim("premise", "claim")
    assert result["entailed"] is True and result["contradiction_score"] < 0.01


@pytest.mark.parametrize("labels", [
    {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
    {0: "entailment", 1: "not_entailment"},
    {0: "contradiction", 1: "entailment", 2: "neutral", 3: "other"},
    {0: "entailment", 1: "entailment", 2: "neutral"},
    {}, None,
])
def test_an_unknown_label_set_is_not_a_verdict(use, labels) -> None:
    encoder = use([ENTAILS, ENTAILS], labels)
    with pytest.raises(NLIUnavailable):
        check_all_claims(["a", "b"], "premise")
    assert encoder.pairs == [], "a model whose labels are unknown must not be scored at all"


def test_an_encoder_without_a_config_is_not_a_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nli_checker, "_get_encoder", lambda: SimpleNamespace(predict=None))
    with pytest.raises(NLIUnavailable):
        check_claim("premise", "claim")


@pytest.mark.parametrize("rows", [[], [ENTAILS], [ENTAILS, [0.1, 0.9]], [ENTAILS, [float("nan")] * 3]])
def test_an_unreadable_result_is_not_a_verdict(use, rows) -> None:
    use(rows)
    with pytest.raises(NLIUnavailable):
        check_all_claims(["a", "b"], "premise")


def test_a_crash_while_scoring_is_not_a_verdict(use) -> None:
    use([ENTAILS]).predict = None
    with pytest.raises(NLIUnavailable):
        check_claim("premise", "claim")


def test_no_evidence_is_not_a_verdict(use) -> None:
    use([])
    with pytest.raises(NLIUnavailable):
        check_all_claims(["a"], [])


def test_no_claims_is_no_results(use) -> None:
    use([])
    assert check_all_claims([], "premise") == []


class TestWindows:
    def test_a_claim_is_scored_against_sentences_and_pairs_never_across_passages(self, use) -> None:
        encoder = use([NEUTRAL] * 4)
        check_all_claims(["claim"], ["One is here. Two is there.", "Three is apart."])
        assert encoder.pairs == [["One is here.", "claim"], ["Two is there.", "claim"],
                                 ["One is here. Two is there.", "claim"], ["Three is apart.", "claim"]]

    def test_the_best_window_decides_and_a_contradiction_elsewhere_is_recorded(self, use) -> None:
        use([NEUTRAL, ENTAILS, CONTRADICTS])
        result = check_all_claims(["claim"], "One is here. Two is there.")[0]
        assert result["entailed"] is True and result["contradiction_score"] > 0.9

    def test_each_claim_keeps_its_own_best(self, use) -> None:
        use([ENTAILS, NEUTRAL])
        assert [r["entailed"] for r in check_all_claims(["a", "b"], "One sentence only.")] == [True, False]

    def test_a_decimal_does_not_end_a_sentence(self) -> None:
        assert nli_checker.evidence_windows(["It fell by 1.5 points (p = 0.001) overall."]) == [
            "It fell by 1.5 points (p = 0.001) overall."]

    def test_the_work_per_claim_is_bounded_and_keeps_the_closest_window(self, use) -> None:
        limit = nli_checker._MAX_WINDOWS_PER_CLAIM
        encoder = use([NEUTRAL] * limit)
        passages = [f"Filler number {i} stands alone." for i in range(200)] + ["Donepezil improves cognition."]
        check_all_claims(["Donepezil improves cognition in adults."], passages)
        assert len(encoder.pairs) == limit and encoder.pairs[0][0] == "Donepezil improves cognition."


class TestLoading:
    @pytest.fixture()
    def loader(self, monkeypatch: pytest.MonkeyPatch):
        state = SimpleNamespace(now=1000.0, attempts=0, fail=True)

        def load() -> Any:
            state.attempts += 1
            if state.fail:
                raise OSError("no such model")
            return "encoder"

        for name, value in (("_cross_encoder", None), ("_load_failures", 0), ("_retry_at", 0.0),
                            ("_load", load), ("_clock", lambda: state.now)):
            monkeypatch.setattr(nli_checker, name, value)
        return state

    def test_a_failed_load_is_retried_after_a_backoff_not_latched(self, loader) -> None:
        for _ in range(3):
            with pytest.raises(NLIUnavailable):
                nli_checker._get_encoder()
        assert loader.attempts == 1, "no load attempt inside the backoff"
        loader.now += nli_checker._RETRY_AFTER[0]
        loader.fail = False
        assert nli_checker._get_encoder() == "encoder" and loader.attempts == 2

    def test_the_backoff_grows(self, loader) -> None:
        waits = []
        for _ in range(6):
            with pytest.raises(NLIUnavailable):
                nli_checker._get_encoder()
            waits.append(nli_checker._retry_at - loader.now)
            loader.now = nli_checker._retry_at
        assert waits[:4] == list(nli_checker._RETRY_AFTER) and waits[4:] == [nli_checker._RETRY_AFTER[-1]] * 2

    @pytest.mark.parametrize("directory", ["", "/opt/mao/nli"])
    def test_the_model_is_pinned_wherever_it_comes_from(self, monkeypatch, directory) -> None:
        import sentence_transformers

        calls: list[Any] = []
        monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda *a, **k: calls.append((a, k)))
        monkeypatch.setenv(nli_checker.NLI_MODEL_DIR_ENV, directory)
        nli_checker._load()
        from mao.core.config import NLI_MODEL, NLI_MODEL_REVISION
        assert len(NLI_MODEL_REVISION) == 40
        assert calls == [((directory,), {"local_files_only": True}) if directory
                         else ((NLI_MODEL,), {"revision": NLI_MODEL_REVISION})]

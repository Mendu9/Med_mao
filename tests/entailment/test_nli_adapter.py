"""The offline NLI adapter. The predictor is injected everywhere: no test loads weights."""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from mao.entailment import EntailerUnavailable, Verdict, available_methods, base, entails, ready, register
from mao.entailment import nli
from mao.entailment.nli import NLIEntailer, NLIUnavailable, PairNotSupported, StubNLIEntailer
from mao.observability.run_event import is_ident1
from mao.providers.llm import local_hf

ROOT = Path(__file__).resolve().parents[2]
REVISION = "0123456789abcdef0123456789abcdef01234567"
MODEL = "cross-encoder/nli-example"
LABELS = {"0": "contradiction", "1": "entailment", "2": "neutral"}       # the order of the cross-encoder family


@pytest.fixture(autouse=True)
def registry(monkeypatch) -> Iterator[None]:
    monkeypatch.setattr(base, "_ENTAILERS", dict(base._ENTAILERS))
    yield


@pytest.fixture()
def offline(monkeypatch) -> None:
    monkeypatch.setattr(local_hf, "offline_in_force", lambda: True)


@pytest.fixture()
def model_dir(tmp_path: Path) -> Path:
    (tmp_path / nli.REVISION_MARKER).write_text(REVISION + "\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"id2label": LABELS}), encoding="utf-8")
    return tmp_path


def _fixed(logits: Sequence[float], seen: list | None = None) -> Callable:
    def load(_: Path) -> nli.Predictor:
        def predict(premise: str, hypothesis: str) -> Sequence[float]:
            if seen is not None:
                seen.append((premise, hypothesis))
            return logits
        return predict
    return load


def _forbidden(_: Path) -> nli.Predictor:
    raise AssertionError("the model must not be loaded")


def _entailer(model_dir: Path, load: Callable = _forbidden, **over) -> NLIEntailer:
    return NLIEntailer(**{"model_id": MODEL, "revision": REVISION, "model_dir": model_dir, "load_predictor": load,
                          **over})


# -- identity -----------------------------------------------------------------

def test_the_identity_names_the_model_at_its_revision(tmp_path: Path) -> None:
    entailer = _entailer(tmp_path)
    assert entailer.name == "nli"
    assert entailer.method == f"model:hf-local/{MODEL}@{REVISION}" and is_ident1(entailer.method)


@pytest.mark.parametrize("over", [{"revision": "main"}, {"revision": REVISION[:12]}, {"revision": REVISION + "\n"},
                                  {"model_id": "has space/x"}, {"model_id": ""}])
def test_a_floating_or_malformed_model_is_refused(tmp_path: Path, over: dict) -> None:
    with pytest.raises(ValueError):
        _entailer(tmp_path, **over)


# -- availability --------------------------------------------------------------

def test_unavailable_is_the_common_exception() -> None:
    assert issubclass(NLIUnavailable, EntailerUnavailable)
    assert issubclass(PairNotSupported, EntailerUnavailable)


def test_loading_is_refused_when_offline_is_not_in_force(model_dir: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    entailer = _entailer(model_dir)
    for call in (entailer.load, entailer.ready, lambda: entailer.check("c", "e")):
        with pytest.raises(NLIUnavailable, match="HF_HUB_OFFLINE"):
            call()


@pytest.mark.parametrize("marker", [None, "f" * 40, ""])
def test_a_directory_without_the_pinned_revision_is_refused(model_dir: Path, offline, marker: str | None) -> None:
    path = model_dir / nli.REVISION_MARKER
    path.unlink() if marker is None else path.write_text(marker, encoding="utf-8")
    with pytest.raises(NLIUnavailable, match="revision"):
        _entailer(model_dir).check("c", "e")


def test_an_undecodable_marker_is_unavailable(model_dir: Path, offline) -> None:
    (model_dir / nli.REVISION_MARKER).write_bytes(b"\xff\xfe\x80")
    with pytest.raises(NLIUnavailable):
        _entailer(model_dir).ready()


@pytest.mark.parametrize("config", [
    None, "not json", "[]", "{}",
    '{"id2label": {"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"}}',
    '{"id2label": {"0": "entailment", "1": "not_entailment"}}',
    '{"id2label": {"0": "entailment", "1": "entailment", "2": "neutral"}}',
    '{"id2label": {"0": "entailment", "1": "neutral", "5": "contradiction"}}',
    '{"id2label": {"a": "entailment", "1": "neutral", "2": "contradiction"}}',
    '{"id2label": {"0": "entailment", "1": "neutral", "2": "contradiction", "3": "other"}}',
])
def test_an_unrecognised_label_set_is_refused(model_dir: Path, offline, config: str | None) -> None:
    path = model_dir / "config.json"
    path.unlink() if config is None else path.write_text(config, encoding="utf-8")
    with pytest.raises(NLIUnavailable):
        _entailer(model_dir).load()


def test_the_marker_is_the_one_the_downloader_writes() -> None:
    assert nli.REVISION_MARKER == local_hf.REVISION_MARKER


def test_a_model_that_fails_to_load_is_unavailable(model_dir: Path, offline) -> None:
    def load(_: Path) -> nli.Predictor:
        raise OSError("weights missing")
    with pytest.raises(NLIUnavailable, match="OSError"):
        _entailer(model_dir, load).ready()


def test_a_prediction_that_fails_is_unavailable_never_a_verdict(model_dir: Path, offline) -> None:
    def load(_: Path) -> nli.Predictor:
        def predict(premise: str, hypothesis: str) -> Sequence[float]:
            raise IndexError("position embeddings")
        return predict
    with pytest.raises(NLIUnavailable):
        _entailer(model_dir, load).check("c", "e")


@pytest.mark.parametrize("logits", [[], [1.0], [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [float("nan"), 0.0, 0.0],
                                    [0.0, float("inf"), 0.0]])
def test_malformed_logits_are_refused(model_dir: Path, offline, logits: list[float]) -> None:
    with pytest.raises(NLIUnavailable):
        _entailer(model_dir, _fixed(logits)).check("c", "e")


# -- verdicts -------------------------------------------------------------------

@pytest.mark.parametrize("logits,verdict", [
    ([-4.0, 6.0, 0.0], Verdict.ENTAILED),
    ([-4.0, 0.0, 6.0], Verdict.NOT_ENTAILED),          # index 2 is neutral here: the legacy checker read it as support
    ([6.0, 0.0, -4.0], Verdict.CONTRADICTED),
    ([1.0, 1.1, 1.0], Verdict.NOT_ENTAILED),           # most likely, but not more likely than not
    ([0.0, 0.0, 0.0], Verdict.NOT_ENTAILED),
])
def test_the_label_order_comes_from_the_model_config(model_dir: Path, offline, logits, verdict) -> None:
    result = _entailer(model_dir, _fixed(logits)).check("c", "e")
    assert result.verdict is verdict and 0.0 <= result.score <= 1.0
    assert result.method == f"model:hf-local/{MODEL}@{REVISION}"


def test_the_score_is_the_entailment_probability_whatever_the_label_order(model_dir: Path, offline) -> None:
    logits = [2.0, 1.0, 0.0]
    probabilities = [0.66524096, 0.24472847, 0.09003057]
    for index in range(3):
        names = ["neutral", "contradiction"]
        names.insert(index, "ENTAILMENT")
        (model_dir / "config.json").write_text(json.dumps({"id2label": dict(enumerate(names))}), encoding="utf-8")
        result = _entailer(model_dir, _fixed(logits)).check("c", "e")
        assert result.score == pytest.approx(probabilities[index])


def test_huge_logits_do_not_overflow(model_dir: Path, offline) -> None:
    assert _entailer(model_dir, _fixed([0.0, 5000.0, 0.0])).check("c", "e").score == 1.0


def test_the_span_is_the_premise_and_the_claim_the_hypothesis(model_dir: Path, offline) -> None:
    seen: list = []
    _entailer(model_dir, _fixed([0.0, 9.0, 0.0], seen)).check("the claim", "the span")
    assert seen == [("the span", "the claim")]


def test_the_model_is_loaded_once(model_dir: Path, offline) -> None:
    loads = []

    def load(path: Path) -> nli.Predictor:
        loads.append(path)
        return lambda premise, hypothesis: [0.0, 0.0, 0.0]
    entailer = _entailer(model_dir, load)
    entailer.ready()
    entailer.check("c", "e")
    assert loads == [model_dir]


@pytest.mark.parametrize("claim,span", [("", "e"), ("c", " \n"), (" ", "")])
def test_empty_text_is_not_entailed(model_dir: Path, offline, claim: str, span: str) -> None:
    assert _entailer(model_dir, _fixed([0.0, 9.0, 0.0])).check(claim, span)[:2] == (Verdict.NOT_ENTAILED, 0.0)


# -- the pair sent to the tokenizer ------------------------------------------------

class FakeTokenizer:
    all_special_tokens = ["[CLS]", "[SEP]"]

    def __init__(self, model_max_length: int = 10) -> None:
        self.model_max_length = model_max_length

    def __call__(self, premise: str, hypothesis: str, *, truncation: bool, return_tensors: str) -> dict:
        assert truncation is False
        return {"input_ids": SimpleNamespace(shape=(1, len(premise.split()) + len(hypothesis.split()) + 3))}


def test_an_over_long_pair_is_refused_not_truncated() -> None:
    assert nli.encode_pair(FakeTokenizer(), "a b c d", "e f g", 512)["input_ids"].shape == (1, 10)
    with pytest.raises(PairNotSupported, match="11"):
        nli.encode_pair(FakeTokenizer(), "a b c d e", "e f g", 512)
    with pytest.raises(PairNotSupported):
        nli.encode_pair(FakeTokenizer(10**30), "a b c d", "e f g", 9)      # the tokenizer states no limit


def test_a_pair_of_unknown_limit_is_refused() -> None:
    with pytest.raises(PairNotSupported):
        nli.encode_pair(FakeTokenizer(10**30), "a", "b", None)


@pytest.mark.parametrize("premise,hypothesis", [("a [SEP] b", "c"), ("a", "b [CLS]")])
def test_text_that_spells_a_control_token_is_refused(premise: str, hypothesis: str) -> None:
    with pytest.raises(PairNotSupported, match="control token"):
        nli.encode_pair(FakeTokenizer(), premise, hypothesis, 512)


def test_a_refused_pair_reaches_the_caller_as_itself(model_dir: Path, offline) -> None:
    def load(_: Path) -> nli.Predictor:
        def predict(premise: str, hypothesis: str) -> Sequence[float]:
            raise PairNotSupported("600 tokens")
        return predict
    with pytest.raises(PairNotSupported):
        _entailer(model_dir, load).check("c", "e")


# -- selection --------------------------------------------------------------------

def test_the_adapter_is_selectable_only_once_registered(model_dir: Path, offline) -> None:
    with pytest.raises(KeyError):
        entails("c", "e", method="nli")
    register(_entailer(model_dir, _fixed([0.0, 9.0, 0.0])))
    ready("nli")
    assert entails("c", "e", method="nli").verdict is Verdict.ENTAILED
    assert entails("c", "e").verdict is Verdict.NOT_ENTAILED                # the default stays lexical


def test_the_stub_is_selectable_and_deterministic() -> None:
    stub = StubNLIEntailer({("c", "e"): Verdict.ENTAILED, ("d", "e"): Verdict.CONTRADICTED})
    register(stub)
    ready("nli/stub")
    assert is_ident1(stub.method)
    assert entails("c", "e", method="nli/stub") == (Verdict.ENTAILED, 1.0, stub.method)
    assert entails("d", "e", method="nli/stub") == (Verdict.CONTRADICTED, 0.0, stub.method)
    assert StubNLIEntailer({("c", "e"): Verdict.NOT_ENTAILED}).method != stub.method


def test_the_stub_raises_on_a_pair_it_was_not_given() -> None:
    with pytest.raises(EntailerUnavailable):
        StubNLIEntailer({}).check("c", "e")
    assert StubNLIEntailer({}).check("", "e")[:2] == (Verdict.NOT_ENTAILED, 0.0)


def test_no_stub_is_left_registered() -> None:
    assert available_methods() == ("lexical",)


def test_importing_the_adapter_loads_no_model_library() -> None:
    code = ("import sys, mao.entailment.nli\n"
            "bad = {'torch', 'transformers', 'sentence_transformers'} & set(sys.modules)\n"
            "sys.exit(repr(bad) if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

"""Entailment by a pinned local NLI cross-encoder, on CPU. Not registered by default.

Local and offline by construction, in the pattern of :mod:`mao.providers.llm.local_hf`: :meth:`NLIEntailer.load`
refuses unless ``HF_HUB_OFFLINE`` is in force, reads a directory that carries the pinned-revision marker, and loads
local files only. Importing this module loads no model library.

The label order is read from the model's own ``id2label``. It differs between model families, and reading a fixed
index silently turns "neutral" into support.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mao.entailment.base import EntailerUnavailable, EntailmentResult, Verdict
from mao.observability.run_event import is_ident1

REVISION_MARKER = "W8_PINNED_REVISION"
#: ENTAILED needs the entailment label to be more likely than not. A floor, not a calibrated threshold.
MIN_ENTAILMENT_PROBABILITY = 0.5

_LABELS = {"entailment": Verdict.ENTAILED, "neutral": Verdict.NOT_ENTAILED, "contradiction": Verdict.CONTRADICTED}

#: (premise, hypothesis) -> one raw logit per label index.
Predictor = Callable[[str, str], Sequence[float]]


class NLIUnavailable(EntailerUnavailable):
    """The NLI model cannot be loaded, or failed on this pair."""


class PairNotSupported(NLIUnavailable):
    """This pair cannot be judged as it stands (too long, or it spells a control token)."""


def encode_pair(tokenizer: Any, premise: str, hypothesis: str, max_positions: int | None) -> Any:
    """Tokenize the pair whole, or refuse it. Nothing is truncated: the part cut off could be the negation."""
    for token in tokenizer.all_special_tokens:
        if token in premise or token in hypothesis:
            raise PairNotSupported(f"the text spells the control token {token!r}")
    limit = min(int(tokenizer.model_max_length), max_positions or 10**9)
    if limit >= 10**9:
        raise PairNotSupported("the model states no maximum length")
    encoded = tokenizer(premise, hypothesis, truncation=False, return_tensors="pt")
    length = int(encoded["input_ids"].shape[1])
    if length > limit:
        raise PairNotSupported(f"the pair is {length} tokens; the model takes {limit}")
    return encoded


def _load_predictor(model_dir: Path) -> Predictor:  # pragma: no cover - loads weights, which no test may do
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    model.eval()
    max_positions = getattr(model.config, "max_position_embeddings", None)

    def predict(premise: str, hypothesis: str) -> Sequence[float]:
        encoded = encode_pair(tokenizer, premise, hypothesis, max_positions)
        with torch.inference_mode():
            return [float(x) for x in model(**encoded).logits[0]]

    return predict


def _label_order(model_dir: Path) -> tuple[Verdict, ...]:
    """The verdict at each logit index, from the model config; refused unless it is exactly the three NLI labels."""
    try:
        id2label = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["id2label"]
        order = tuple(_LABELS[str(id2label[str(i)]).lower()] for i in range(3))
        if len(id2label) != 3 or len(set(order)) != 3:
            raise ValueError(f"labels {id2label!r}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise NLIUnavailable(f"{model_dir}: config.json does not name the three NLI labels ({exc!r})") from exc
    return order


def _softmax(logits: Sequence[float]) -> list[float]:
    top = max(logits)
    weights = [math.exp(x - top) for x in logits]
    total = sum(weights)
    return [w / total for w in weights]


class NLIEntailer:
    """Entailment by one pinned local NLI model."""

    name = "nli"

    def __init__(self, *, model_id: str, revision: str, model_dir: Path | str,
                 load_predictor: Callable[[Path], Predictor] = _load_predictor) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"{model_id}: revision must be an exact 40-hex commit, got {revision!r}")
        self.model_id = model_id
        self.revision = revision
        self.model_dir = Path(model_dir)
        self.method = f"model:hf-local/{model_id}@{revision}"
        if not is_ident1(self.method):
            raise ValueError(f"{self.method!r} is not an IDENT-1 identity")
        self._load_predictor = load_predictor
        self._loaded: tuple[Predictor, tuple[Verdict, ...]] | None = None

    def load(self) -> tuple[Predictor, tuple[Verdict, ...]]:
        """Load the model once; raise :class:`NLIUnavailable` if it cannot run here."""
        if self._loaded is not None:
            return self._loaded
        from mao.providers.llm.local_hf import offline_in_force

        if not offline_in_force():
            raise NLIUnavailable("HF_HUB_OFFLINE is not in force in this process; local inference performs no "
                                 "network egress")
        try:
            marker = (self.model_dir / REVISION_MARKER).read_text(encoding="utf-8").strip()
        except (OSError, ValueError) as exc:
            raise NLIUnavailable(f"{self.model_dir} has no readable revision marker ({type(exc).__name__})") from exc
        if marker != self.revision:
            raise NLIUnavailable(f"{self.model_dir} does not carry pinned revision {self.revision}")
        order = _label_order(self.model_dir)
        try:
            predict = self._load_predictor(self.model_dir)
        except Exception as exc:
            raise NLIUnavailable(f"{self.method} cannot be loaded: {exc!r}") from exc
        self._loaded = (predict, order)
        return self._loaded

    def ready(self) -> None:
        self.load()

    def check(self, claim: str, evidence_span: str) -> EntailmentResult:
        if not claim.strip() or not evidence_span.strip():
            return EntailmentResult(Verdict.NOT_ENTAILED, 0.0, self.method)
        predict, order = self.load()
        try:
            logits = [float(x) for x in predict(evidence_span, claim)]
        except NLIUnavailable:
            raise
        except Exception as exc:  # the text of a library error could quote the pair: name its type only
            raise NLIUnavailable(f"{self.method} failed on this pair: {type(exc).__name__}") from None
        if len(logits) != len(order) or not all(math.isfinite(x) for x in logits):
            raise NLIUnavailable(f"{self.method} returned malformed logits")
        by_verdict = dict(zip(order, _softmax(logits)))
        score = by_verdict[Verdict.ENTAILED]
        if score > MIN_ENTAILMENT_PROBABILITY:
            verdict = Verdict.ENTAILED
        elif by_verdict[Verdict.CONTRADICTED] > max(score, by_verdict[Verdict.NOT_ENTAILED]):
            verdict = Verdict.CONTRADICTED
        else:
            verdict = Verdict.NOT_ENTAILED
        return EntailmentResult(verdict, score, self.method)


class StubNLIEntailer:
    """A deterministic stand-in for tests: it answers only the pairs it was given."""

    name = "nli/stub"

    def __init__(self, verdicts: Mapping[tuple[str, str], Verdict]) -> None:
        self._verdicts = dict(verdicts)
        rows = sorted([claim, span, verdict.value] for (claim, span), verdict in self._verdicts.items())
        digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()[:12]
        self.method = f"component:verifier/nli-stub@0.1.0#{digest}"

    def ready(self) -> None:
        """Always ready."""

    def check(self, claim: str, evidence_span: str) -> EntailmentResult:
        if not claim.strip() or not evidence_span.strip():
            return EntailmentResult(Verdict.NOT_ENTAILED, 0.0, self.method)
        verdict = self._verdicts.get((claim, evidence_span))
        if verdict is None:
            raise NLIUnavailable("the stub was not given this pair")
        return EntailmentResult(verdict, 1.0 if verdict is Verdict.ENTAILED else 0.0, self.method)


__all__ = ["MIN_ENTAILMENT_PROBABILITY", "REVISION_MARKER", "NLIEntailer", "NLIUnavailable", "PairNotSupported",
           "Predictor", "StubNLIEntailer", "encode_pair"]

"""The NLI entailment check: does the evidence support each claim of an answer?

Each claim is matched against single sentences and two-sentence windows of the evidence, and the best
match is kept. It is not matched against the evidence as one long premise: the model was trained on
sentence pairs, and with the correct full passages as one premise 141 of 149 correct answers failed.

A checker that cannot answer raises :class:`NLIUnavailable`. It never returns a result that looks like
a verdict, and never returns an empty list for claims it did not check: the caller withholds the answer
and says it could not be checked, which is not the same as saying the answer was unsupported.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Sequence
from typing import Any

from mao.core.config import NLI_ENTAILMENT_THRESHOLD, NLI_MODEL, NLI_MODEL_REVISION
from mao.rag.chunking import sentence_spans
from mao.rag.evidence_bundle import content_terms

logger = logging.getLogger(__name__)

#: A directory holding the pinned model, set by the image that ships it. Unset: the Hugging Face cache.
NLI_MODEL_DIR_ENV = "MAO_NLI_MODEL_DIR"

_cross_encoder = None
_nli_lock = threading.Lock()
#: Seconds before the next load attempt after the 1st, 2nd, ... consecutive failure.
_RETRY_AFTER = (5.0, 30.0, 120.0, 300.0)
_load_failures = 0
_retry_at = 0.0
_clock = time.monotonic

_NLI_CLASSES = {"contradiction", "entailment", "neutral"}
#: Windows scored per claim: the ones sharing the most words with it. Bounds one request's CPU cost.
_MAX_WINDOWS_PER_CLAIM = 16
_BATCH_SIZE = 16


class NLIUnavailable(RuntimeError):
    """The entailment check could not be made: no model, a crash, or a result that cannot be read."""


def _load() -> Any:
    from sentence_transformers import CrossEncoder

    directory = os.environ.get(NLI_MODEL_DIR_ENV, "").strip()
    if directory:
        return CrossEncoder(directory, local_files_only=True)
    return CrossEncoder(NLI_MODEL, revision=NLI_MODEL_REVISION)


def _get_encoder() -> Any:
    """The loaded model. A failed load is retried after a backoff, not latched until a restart."""
    global _cross_encoder, _load_failures, _retry_at
    if _cross_encoder is not None:
        return _cross_encoder
    with _nli_lock:
        if _cross_encoder is not None:
            return _cross_encoder
        if _load_failures and _clock() < _retry_at:
            raise NLIUnavailable("the NLI model failed to load; waiting before the next attempt")
        try:
            _cross_encoder = _load()
        except Exception as exc:  # noqa: BLE001
            wait = _RETRY_AFTER[min(_load_failures, len(_RETRY_AFTER) - 1)]
            _load_failures += 1
            _retry_at = _clock() + wait
            logger.error("NLI model failed to load (attempt %d; next in %.0fs): %s", _load_failures, wait, exc)
            raise NLIUnavailable("the NLI model failed to load") from exc
        _load_failures = 0
        return _cross_encoder


def _class_indices(encoder: Any) -> tuple[int, int] | None:
    """`(entailment, contradiction)` positions, from the model's own `id2label`; None if unrecognised.

    The order differs between NLI models (NLI-F1: index 2 was read as entailment on a model where it
    is neutral), so it is never assumed. Anything but exactly the three NLI classes is refused.
    """
    labels = getattr(getattr(getattr(encoder, "model", None), "config", None), "id2label", None)
    if not isinstance(labels, dict):
        return None
    index = {str(name).strip().lower(): int(position) for position, name in labels.items()}
    if set(index) != _NLI_CLASSES or sorted(index.values()) != [0, 1, 2] or len(labels) != 3:
        return None
    return index["entailment"], index["contradiction"]


def evidence_windows(passages: Sequence[str]) -> list[str]:
    """Every sentence, and every pair of neighbouring sentences, of each passage. Never across passages."""
    windows: list[str] = []
    for passage in passages:
        spans = sentence_spans(passage)
        windows.extend(passage[a:b] for a, b in spans)
        windows.extend(passage[a:d] for (a, _), (_, d) in zip(spans, spans[1:]))
    return list(dict.fromkeys(windows))


def _words(text: str) -> set[str]:
    return set(content_terms(text))


def _closest(claim: str, windows: Sequence[str], words: Sequence[set[str]]) -> list[str]:
    if len(windows) <= _MAX_WINDOWS_PER_CLAIM:
        return list(windows)
    wanted = _words(claim)
    order = sorted(range(len(windows)), key=lambda i: (-len(wanted & words[i]), i))
    return [windows[i] for i in order[:_MAX_WINDOWS_PER_CLAIM]]


def check_claim(premise: str, claim: str) -> dict:
    return check_all_claims([claim], premise)[0]


def check_all_claims(claims: list[str], evidence: str | Sequence[str]) -> list[dict]:
    """Whether the evidence entails each claim. `score` and `contradiction_score` are probabilities.

    *evidence* is the passages (or one text). Raises :class:`NLIUnavailable` when no verdict can be
    read; every claim passed in has a result otherwise.
    """
    if not claims:
        return []
    windows = evidence_windows([evidence] if isinstance(evidence, str) else list(evidence))
    if not windows:
        raise NLIUnavailable("there is no evidence text to check the claims against")
    encoder = _get_encoder()
    classes = _class_indices(encoder)
    if classes is None:
        raise NLIUnavailable(f"the NLI model {NLI_MODEL} does not declare the three NLI classes")
    entailment, contradiction = classes

    words = [_words(w) for w in windows]
    pairs: list[list[str]] = []
    owner: list[int] = []
    for index, claim in enumerate(claims):
        for window in _closest(claim, windows, words):
            pairs.append([window, claim])
            owner.append(index)
    try:
        # `predict` returns raw logits by default; the threshold is a probability.
        rows = encoder.predict(pairs, apply_softmax=True, batch_size=_BATCH_SIZE)
        if len(rows) != len(pairs):
            raise NLIUnavailable(f"the NLI model returned {len(rows)} results for {len(pairs)} pairs")
        best: list[tuple[float, float] | None] = [None] * len(claims)
        worst = [0.0] * len(claims)
        for index, row in zip(owner, rows, strict=True):
            if len(row) != 3:
                raise NLIUnavailable("the NLI model returned a row without three scores")
            support, against = float(row[entailment]), float(row[contradiction])
            if not (math.isfinite(support) and math.isfinite(against)):
                raise NLIUnavailable("the NLI model returned a score that is not a number")
            worst[index] = max(worst[index], against)
            current = best[index]
            if current is None or support > current[0]:
                best[index] = (support, against)
    except NLIUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise NLIUnavailable(f"the NLI model failed while scoring: {type(exc).__name__}") from exc

    results = []
    for claim, scores, contradicted in zip(claims, best, worst, strict=True):
        if scores is None:
            raise NLIUnavailable("a claim was left unscored")
        support, against = scores
        results.append({
            "claim": claim,
            "entailed": support >= NLI_ENTAILMENT_THRESHOLD and support > against,
            "score": support,
            # The strongest contradiction anywhere in the evidence, not only beside the best support.
            "contradiction_score": contradicted,
        })
    return results


async def async_check_all_claims(claims: list[str], evidence: str | Sequence[str]) -> list[dict]:
    """Async wrapper — runs check_all_claims in a thread executor to avoid blocking the event loop."""
    import asyncio
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, check_all_claims, claims, evidence)

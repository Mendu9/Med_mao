"""Which PubMed candidates the public demo shows (owner rulings on the seventh run, 2026-12-17, point 1).

PubMed returns about forty candidates in its Best Match order (`pubmed.search`). The first `CANDIDATES` of them are
scored against the whole question by a cross-encoder, from its title with its conclusion, or its whole abstract when it
has no labelled conclusion. The top one is shown if it reaches `LOW_FLOOR`, each further one only if it reaches
`HIGH_FLOOR`, best first, at most `pubmed.MAX_STUDIES` (owner rulings on the dev benchmark, 2026-12-18); showing
fewer, or none, is acceptable. One rerank runs at a time, and a question waits behind at most one: a further one is
refused as busy at once, and so is a wait past `MAX_WAIT_SECONDS` (owner ruling on the tuning, 2026-12-18).

The scorer is a registered, pinned model (`mao.rag.reranker_registry`): its weights are checked against the pinned
sha256 before it scores anything. If it cannot be loaded, nothing is shown (`RerankUnavailable`): an unranked list is
never shown in its place.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from mao.public_search import pubmed

logger = logging.getLogger(__name__)

#: The registered scorer (bge-reranker-v2-m3 measured ~35 s for 39 candidates on two CPU threads at 128 tokens, far
#: over the 3 s budget; MedCPT, a 110M PubMedBERT cross-encoder trained on PubMed search logs, ~5 s fp32).
SPEC_ID = "medcpt-cross-encoder"
#: Names the directory the image ships the pinned model in.
MODEL_DIR_ENV = "MAO_RERANK_MODEL_DIR"
#: Owner ruling on the tuning (2026-12-18), point 1: the setting that meets every dev target
#: (reports/p11_dev_benchmark/TUNING.md), its rerank compute p95 capped at 9 s in the Space image. Candidates scored,
#: first in PubMed's order (all of them):
CANDIDATES = 40
#: Tokens scored per candidate, question included.
MAX_LENGTH = 192
#: "int8" (dynamic quantisation of the linear layers) or "fp32".
PRECISION = "fp32"
#: The Space's CPU threads.
THREADS = 2
#: Point 2: the top-ranked study is shown if it reaches LOW_FLOOR, each further one only if it reaches HIGH_FLOOR, at
#: most `pubmed.MAX_STUDIES` (the cross-encoder's raw logit), calibrated on the dev benchmark (TUNING.md).
LOW_FLOOR = 1.5
HIGH_FLOOR = 12.0
#: One rerank at a time; at most this many questions wait behind it, and a further one is refused as busy at once.
MAX_WAITING = 1
#: A bound on that wait: one rerank at the 9 s cap, with margin. Past it the question is refused as busy.
MAX_WAIT_SECONDS = 15.0

_lock = threading.Lock()
_turn = threading.Lock()
_slots = threading.BoundedSemaphore(1 + MAX_WAITING)
_model: tuple | None = None


class RerankUnavailable(Exception):
    """The scorer could not be loaded or run. Carries no text."""


class RerankBusy(RerankUnavailable):
    """Too many questions are being ranked at once (owner rulings on the eighth run, point 4: the busy message, not
    "PubMed cannot be reached"). A kind of RerankUnavailable, so any handler of that still shows nothing."""


def text_of(study: pubmed.Study) -> str:
    """What is scored: the title, then the conclusion sections, or every abstract section when there is none."""
    sections = study.conclusions or study.abstract
    return " ".join([study.title, *(text for _, text in sections)]).strip()


def _load() -> tuple:
    global _model
    with _lock:
        if _model is None:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                from mao.rag import reranker_registry

                spec = reranker_registry.get_spec(SPEC_ID)
                # The image ships the pinned model (deploy/fetch_rerank_model.py, at build time): when its directory
                # is named, it is the only place the model is read from, and nothing is downloaded.
                baked = os.environ.get(MODEL_DIR_ENV)
                snapshot = (Path(baked) if baked
                            else reranker_registry.pinned_snapshot(spec.model_id, spec.pin.revision))
                actual = reranker_registry._sha256_file(snapshot / spec.weights_file)
                if actual != spec.pin.weights_sha256:
                    raise RerankUnavailable("the scorer's weights are not the pinned ones")
                tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
                model = AutoModelForSequenceClassification.from_pretrained(str(snapshot)).eval()
                torch.set_num_threads(THREADS)
                if PRECISION == "int8":
                    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                _model = (torch, tokenizer, model)
            except RerankUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001 - any load failure fails closed, with no text
                logger.warning("public search: the reranker cannot be loaded (%s)", type(exc).__name__)
                raise RerankUnavailable("the scorer cannot be loaded") from None
        return _model


def _score(question: str, texts: Sequence[str]) -> list[float]:
    """The cross-encoder's score of each text against *question*."""
    if not texts:
        return []
    torch, tokenizer, model = _load()
    try:
        with torch.inference_mode():
            encoded = tokenizer([[question, t] for t in texts], truncation=True, padding=True,
                                return_tensors="pt", max_length=MAX_LENGTH)
            return [float(x) for x in model(**encoded).logits.reshape(-1)]
    except Exception as exc:  # noqa: BLE001
        logger.warning("public search: the reranker failed (%s)", type(exc).__name__)
        raise RerankUnavailable("the scorer failed") from None


def warm() -> float | None:
    """Load the scorer and score once, at start-up (owner rulings on the eighth run, point 4): the first question
    does not pay the load inside its turn. The seconds it took, or None if the scorer cannot be loaded (each question
    then fails closed, as before)."""
    started = time.perf_counter()
    try:
        _load()
        _score("warm-up", ["warm-up"])
    except RerankUnavailable:
        return None
    return time.perf_counter() - started


def scored(question: str, studies: Sequence[pubmed.Study]) -> list[tuple[pubmed.Study, float]]:
    """Each candidate with its score, best first (ties keep PubMed's order)."""
    scores = _score(question, [text_of(s) for s in studies])
    order = sorted(range(len(studies)), key=lambda i: -scores[i])
    return [(studies[i], scores[i]) for i in order]


def chosen(question: str, studies: Sequence[pubmed.Study]) -> list[pubmed.Study]:
    """The candidates shown: the first `CANDIDATES` in PubMed's order scored, then the top one if it reaches
    `LOW_FLOOR` and each further one if it reaches `HIGH_FLOOR`, best first, at most `pubmed.MAX_STUDIES`."""
    candidates = list(studies[:CANDIDATES])
    if not candidates:
        return []
    if not _slots.acquire(blocking=False):
        raise RerankBusy("busy")
    try:
        if not _turn.acquire(timeout=MAX_WAIT_SECONDS):
            raise RerankBusy("busy")
        try:
            ranked = scored(question, candidates)
        finally:
            _turn.release()
    finally:
        _slots.release()
    if not all(math.isfinite(score) for _, score in ranked):  # review LOW-1: NaN passes no floor test
        raise RerankUnavailable("the scorer failed")
    shown: list[pubmed.Study] = []
    for i, (study, score) in enumerate(ranked):
        if score < (LOW_FLOOR if i == 0 else HIGH_FLOOR) or len(shown) == pubmed.MAX_STUDIES:
            break
        shown.append(study)
    return shown

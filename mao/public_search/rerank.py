"""Which PubMed candidates the public demo shows (owner rulings on the seventh run, 2026-12-17, point 1).

`pubmed.search` returns the candidates: the discussed studies, then about forty in PubMed's Best Match order. The first
`FIRST_READ` that pass the route's rules are scored against the whole question by a cross-encoder, from its title with
its conclusion, or its whole abstract when it has no labelled conclusion. A discussed one (`DISCUSSED` published
comments or more) below the floor is scored once more, from its title with its abstract, and keeps the better score: a
trial's conclusion often leaves out what the question asks about (reports/p11_evidence_quality). The owner ruled on
2026-12-23 that this second reading may score the abstract, beside the seventh-run ruling that a study is ranked on the
text shown: it decides the ranking only, and the text shown is unchanged. At most `CANDIDATES`
texts are scored for a question. The top one is shown if it reaches `LOW_FLOOR`, each further one only if it reaches
`HIGH_FLOOR`, best first, at most `pubmed.MAX_STUDIES` (owner rulings on the dev benchmark, 2026-12-18); showing
fewer, or none, is acceptable. When fewer than `FEW` would be, a second search's candidates are scored too, within
what `CANDIDATES` leaves (C2 rulings, 2026-12-24; the turn is given back while PubMed is asked): a study shown at `HIGH_FLOOR` stays and only others at
it are added; otherwise the same two floors are applied to all of them together. One rerank runs at a time, and a question waits behind at most one: a further one is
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
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from mao.public_search import leaving, pubmed

logger = logging.getLogger(__name__)

#: The registered scorer (bge-reranker-v2-m3 measured ~35 s for 39 candidates on two CPU threads at 128 tokens, far
#: over the 3 s budget; MedCPT, a 110M PubMedBERT cross-encoder trained on PubMed search logs, ~5 s fp32).
SPEC_ID = "medcpt-cross-encoder"
#: Names the directory the image ships the pinned model in.
MODEL_DIR_ENV = "MAO_RERANK_MODEL_DIR"
#: Owner ruling on the tuning (2026-12-18), point 1: the setting that meets every dev target
#: (reports/p11_dev_benchmark/TUNING.md), its rerank compute p95 capped at 9 s in the Space image. Texts scored for a
#: question, both readings together:
CANDIDATES = 40
#: Candidates scored on what would be shown, first in the order given; the rest of `CANDIDATES` is for second readings.
FIRST_READ = 34
#: Published comments that make a study a discussed one, read again when it scored below `HIGH_FLOOR`.
DISCUSSED = 3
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
#: A library passage is shown only if it reaches this score against the question (senior reviewer's ruling, 2026-12-27):
#: chosen on 38 passages read by two blind readers (73% bear on the question), then tested on 91 others (83%; 7 of the
#: 16 good ones were lost). The closeness of the embeddings had no such floor.
PASSAGE_FLOOR = 6.9
#: Fewer studies than this start the second search (C2 rulings, 2026-12-24, point 1).
FEW = 3
#: One rerank at a time; at most this many questions wait behind it, and a further one is refused as busy at once.
MAX_WAITING = 1
#: A bound on that wait: one rerank at the 9 s cap, with margin. Past it the question is refused as busy.
MAX_WAIT_SECONDS = 15.0
#: How often a waiting question looks whether its visitor is still there.
LOOK_SECONDS = 0.25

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


def abstract_of(study: pubmed.Study) -> str:
    """What a second reading scores: the title, then the whole abstract (owner ruling, 2026-12-23: for ranking only)."""
    return " ".join([study.title, *(text for _, text in study.abstract)]).strip()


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


#: Candidates with their scores, best first.
Ranked = list[tuple[pubmed.Study, float]]
#: The second search: the candidates every rule of the route admits, given the PMIDs read already.
More = Callable[[Collection[str]], Sequence[pubmed.Study]]


def _read(question: str, studies: Sequence[pubmed.Study], most: int) -> tuple[Ranked, int]:
    """*studies* scored, the discussed ones below the floor read again, and how many texts that took, at most *most*."""
    ranked = scored(question, studies)
    leaving.stop_if_left()
    ranked, again = _read_again(question, ranked, most - len(ranked))
    return ranked, len(ranked) + again


def _read_again(question: str, ranked: Ranked, most: int) -> tuple[Ranked, int]:
    """*ranked* with each discussed study below `HIGH_FLOOR` scored on its abstract too, the closest to the floor
    first, at most *most*; each keeps its better score. Best first again, with how many were read."""
    again = [i for i, (study, score) in enumerate(ranked)
             if score < HIGH_FLOOR and study.comments >= DISCUSSED and study.conclusions][:max(0, most)]
    if not again:
        return ranked, 0
    out = list(ranked)
    for i, score in zip(again, _score(question, [abstract_of(ranked[i][0]) for i in again])):
        study, first = ranked[i]
        out[i] = (study, score if not math.isfinite(score) else max(first, score))
    return sorted(out, key=lambda pair: -pair[1]), len(again)


def _finite(ranked: Ranked) -> bool:
    return all(math.isfinite(score) for _, score in ranked)


def _above_the_floors(ranked: Ranked) -> Ranked:
    """The top one if it reaches `LOW_FLOOR`, each further one if it reaches `HIGH_FLOOR`, at most five."""
    shown: Ranked = []
    for study, score in ranked[:pubmed.MAX_STUDIES]:
        if score < (HIGH_FLOOR if shown else LOW_FLOOR):
            break
        shown.append((study, score))
    return shown


@contextmanager
def _my_turn() -> Iterator[None]:
    """One rerank at a time, at most `MAX_WAITING` waiting, none longer than `MAX_WAIT_SECONDS`: else `RerankBusy`."""
    if not _slots.acquire(blocking=False):
        raise RerankBusy("busy")
    try:
        until = time.monotonic() + MAX_WAIT_SECONDS
        while not _turn.acquire(timeout=max(0.0, min(LOOK_SECONDS, until - time.monotonic()))):
            leaving.stop_if_left()  # (a visitor who left gives the place back at once)
            if time.monotonic() >= until:
                raise RerankBusy("busy")
        try:
            leaving.stop_if_left()
            yield
        finally:
            _turn.release()
    finally:
        _slots.release()


def _ranked(question: str, studies: Sequence[pubmed.Study], most: int) -> tuple[Ranked, int]:
    """`_read` in this question's turn; nothing to read takes none."""
    if not studies:
        return [], 0
    with _my_turn():
        ranked, used = _read(question, studies, most)
    if not _finite(ranked):  # review LOW-1: NaN passes no floor test
        raise RerankUnavailable("the scorer failed")
    return ranked, used


def fitting(question: str, passages: Sequence[str]) -> list[bool]:
    """Whether each library passage reaches `PASSAGE_FLOOR`, scored in this question's own turn, under the same bounds as
    the studies. `RerankUnavailable` when that cannot be told: the caller then shows none."""
    if not passages:
        return []
    with _my_turn():
        scores = _score(question, passages)
    if not all(math.isfinite(score) for score in scores):
        raise RerankUnavailable("the scorer failed")
    return [score >= PASSAGE_FLOOR for score in scores]


def ranked(question: str, studies: Sequence[pubmed.Study]) -> Ranked:
    """*studies* with their scores, best first (search 1.3: the related studies, an extra: another question is not waited
    for)."""
    if _turn.locked():
        raise RerankBusy("busy")
    return _ranked(question, studies, len(studies))[0]


def _with_more(question: str, ranked: Ranked, used: int, more: More, also: Ranked | None = None) -> Ranked:
    """What is shown when the first search shows too few: *ranked* and the second search's candidates together. The
    turn is not held while *more* asks PubMed. When the new candidates cannot be ranked, the first result is shown;
    with none to show, the reason is raised, so that "busy" is never read as "nothing found". When fewer than `FEW` are
    shown even so, what the first search would have shown stays, last. *also* takes the second search's ranking."""
    first = _above_the_floors(ranked)
    left = CANDIDATES - used
    if len(first) >= FEW or left <= 0:
        return first
    read = {study.pmid for study, _ in ranked}
    new = [study for study in more(read) if study.pmid not in read][:left]
    try:
        extra, _ = _ranked(question, new, left)
    except RerankUnavailable:
        if first:
            return first
        raise
    if also is not None:
        also += extra
    if first and first[0][1] >= HIGH_FLOOR:
        added = [pair for pair in extra if pair[1] >= HIGH_FLOOR][:pubmed.MAX_STUDIES - len(first)]
        return sorted(first + added, key=lambda pair: -pair[1])
    shown = _above_the_floors(sorted(ranked + extra, key=lambda pair: -pair[1]))
    if len(shown) < FEW:  # ruling on C2, 2026-12-24: a second search never makes a thin result thinner
        shown += [pair for pair in first if pair not in shown]
    return shown


def chosen(question: str, studies: Sequence[pubmed.Study], more: More | None = None,
           first: Callable[[pubmed.Study], int] | None = None) -> list[pubmed.Study]:
    """The candidates shown: the first `FIRST_READ` in the order given scored, the discussed ones below the floor read
    again, then the top one if it reaches `LOW_FLOOR` and each further one if it reaches `HIGH_FLOOR`, best first, at
    most `pubmed.MAX_STUDIES`. *more* is the second search, called at most once, when these would be fewer than
    `FEW`. *first* counts what a study says of the outcomes asked: among the studies above the floors, those that say
    more of them come first (search 1.2; order only)."""
    ranked, used = _ranked(question, studies[:FIRST_READ], CANDIDATES)
    also: Ranked = []
    shown = _with_more(question, ranked, used, more, also) if more else _above_the_floors(ranked)
    if first:
        pool = [pair for pair in ranked + also if pair[1] >= HIGH_FLOOR and pair not in shown]
        shown = sorted(shown + pool, key=lambda pair: (-first(pair[0]), -pair[1]))[:pubmed.MAX_STUDIES]
    return [study for study, _ in shown]

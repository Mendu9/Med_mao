"""
mao/rag/retrieval/sparse.py
---------------------------
The BM25 sparse retrieval leg.

Owns the BM25 index, its corpus, its on-disk paths and the lock that guards
them. The lock discipline is load-bearing and was moved intact: every global
write happens under `_bm25_lock`, `_bm25_loaded` is set LAST so no thread
observes partial state, and `_bm25_search` snapshots under the lock.

R18/R6: nothing in this module reaches the network. `tests/rag/test_bm25_loader.py`
reads this module's source text and patches this module's globals — it is the
regression guard for both properties, so it points here and not at the facade.

W3.2 added one source above the legacy ones: a sparse corpus derived from the
PINNED Corpus V1 artifact, verified by checksum on every load. It is verified
here and built elsewhere — `scripts/materialize_corpus.py` — because R-18 puts
materialization on an explicit build path and never on a query. A mismatch is
refused outright rather than falling through to an unverified corpus.

Moved verbatim out of `mao/rag/retriever.py` (W3.5). Behaviour-preserving.

P2-6 (W4) made the tokenizer part of the index's declared identity. The verified
Corpus V1 path builds the index AND tokenizes every query with the tokenizer,
k1 and b the shipped sparse manifest declares (`build_parameters`), through the
versioned registry in `mao.rag.retrieval.tokenize`. The parameters are stored
with the index under the lock, so a query is always tokenized the way the index
it runs against was. A declaration the leg cannot honour — an unregistered
tokenizer, a different implementation, an out-of-range k1/b — disables BM25 with
an ERROR; it never substitutes another tokenizer. The legacy JSON/pickle and
ingestion paths have no manifest behind them and keep the incumbent
`lowercase-whitespace@1.0.0` explicitly. Under the shipped manifest the output
is byte-identical to the old `text.lower().split()` path.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mao.artifacts.derived import DerivedArtifactError
from mao.artifacts.index_manifest import IndexManifest, IndexManifestError, shipped_index_manifest
from mao.core.config import cfg
from mao.rag.contracts import BM25_OKAPI
from mao.rag.retrieval.scales import BM25_RETRIEVER_ID, RETRIEVER_ID_KEY, SCORE_SCALE_KEY
from mao.rag.retrieval.sparse_corpus import SPARSE_CORPUS_PATH, load_verified_sparse_corpus
from mao.rag.retrieval.tokenize import INCUMBENT_TOKENIZER_ID, TokenizerError, get_tokenizer

if TYPE_CHECKING:
    import numpy as np
    from rank_bm25 import BM25Okapi

#: The only BM25 implementation this leg runs. A manifest declaring another one
#: describes an index this leg cannot build, so it is refused, not approximated.
BM25_IMPLEMENTATION = "rank_bm25.BM25Okapi"


class BM25ParameterError(ValueError):
    """A declared BM25 build is one this leg cannot honour exactly."""


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BM25ParameterError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise BM25ParameterError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class BM25Parameters:
    """Everything that changes a BM25 index's output: tokenizer, k1, b.

    Validated on construction: the tokenizer id must be registered (a typed
    :class:`~mao.rag.retrieval.tokenize.TokenizerError` otherwise, re-raised as
    :class:`BM25ParameterError`), ``k1 >= 0`` and ``0 <= b <= 1``.
    """

    tokenizer_id: str
    k1: float
    b: float

    def __post_init__(self) -> None:
        try:
            get_tokenizer(self.tokenizer_id)
        except TokenizerError as exc:
            raise BM25ParameterError(str(exc)) from exc
        k1 = _real(self.k1, "k1")
        b = _real(self.b, "b")
        if k1 < 0.0:
            raise BM25ParameterError(f"k1 must be >= 0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise BM25ParameterError(f"b must be in [0, 1], got {b}")
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "b", b)

    @classmethod
    def from_manifest(cls, manifest: IndexManifest) -> BM25Parameters:
        """The parameters a sparse manifest declares, or :class:`BM25ParameterError`."""
        declared = manifest.build_parameters
        implementation = declared.get("implementation")
        if implementation != BM25_IMPLEMENTATION:
            raise BM25ParameterError(
                f"{manifest.manifest_id} declares implementation {implementation!r}; this "
                f"leg builds {BM25_IMPLEMENTATION!r} only"
            )
        # Raw manifest values, validated by __post_init__ — a missing key arrives
        # as None and is refused there, never defaulted.
        tokenizer_id: Any = declared.get("tokenizer_id")
        k1: Any = declared.get("k1")
        b: Any = declared.get("b")
        return cls(tokenizer_id=tokenizer_id, k1=k1, b=b)

    def as_dict(self) -> dict[str, Any]:
        """The ``build_parameters`` block a sparse manifest declares for these."""
        return {
            "k1": self.k1,
            "b": self.b,
            "tokenizer_id": self.tokenizer_id,
            "implementation": BM25_IMPLEMENTATION,
        }


#: The incumbent: the shipped manifest's declaration, and the parameters every
#: path WITHOUT a manifest behind it (legacy JSON, legacy pickle, ingestion)
#: keeps explicitly. Equal to `BM25Okapi`'s own defaults, which is what makes the
#: incumbent byte-identical to the pre-P2-6 `BM25Okapi(tokenized)` call.
INCUMBENT_BM25 = BM25Parameters(tokenizer_id=INCUMBENT_TOKENIZER_ID, k1=1.5, b=0.75)


def build_bm25_index(texts: Sequence[str], parameters: BM25Parameters) -> BM25Okapi:
    """Tokenize *texts* with the declared tokenizer and build the index.

    Pure: the leg and `scripts/run_sparse_benchmark.py` both build through this,
    so the benchmark measures the leg's own code.
    """
    from rank_bm25 import BM25Okapi

    tokenize = get_tokenizer(parameters.tokenizer_id)
    return BM25Okapi([tokenize(text) for text in texts], k1=parameters.k1, b=parameters.b)


def bm25_scores(index: BM25Okapi, query: str, parameters: BM25Parameters) -> np.ndarray:
    """Score *query* against *index*, tokenized exactly as the index was."""
    return index.get_scores(get_tokenizer(parameters.tokenizer_id)(query))


_bm25_index: "BM25Okapi | None" = None
_bm25_corpus: list[str] = []
_bm25_chunk_ids: list[str] = []
_bm25_metadata: list[dict] = []  # parallel to _bm25_corpus — stores source + other chunk metadata
#: What the loaded corpus actually was: verified or not, and which pin it came
#: from. Task 9's §5.4 run record reads this rather than re-deriving the revision
#: from a manifest on disk, which could have changed since the process loaded.
_bm25_provenance: dict[str, Any] = {}
#: The tokenizer/k1/b the loaded index was BUILT with. Written with the index,
#: under the lock, and snapshotted with it by `_bm25_search`, so a query is
#: tokenized the way its index was — never with a guess. P2-6.
_bm25_parameters: BM25Parameters | None = None
_bm25_lock = threading.Lock()  # guards all _bm25_* globals

_BM25_PICKLE_PATH = cfg.data_dir / "bm25_index.pkl"   # legacy — migrated to JSON
_BM25_JSON_PATH   = cfg.data_dir / "bm25_corpus.json"  # safe serialization (no pickle)
# Derived from the pinned Corpus V1 artifact and checksum-verified before use.
# Module-level so tests can redirect it exactly as they redirect the two above.
_SPARSE_CORPUS_PATH = SPARSE_CORPUS_PATH

logger = logging.getLogger(__name__)


_bm25_loaded: bool = False


def _incumbent_provenance() -> dict[str, Any]:
    return {
        "tokenizer_id": INCUMBENT_BM25.tokenizer_id,
        "k1": INCUMBENT_BM25.k1,
        "b": INCUMBENT_BM25.b,
    }


def _load_bm25_from_disk() -> None:
    """Load BM25 corpus from disk on first call; rebuilds index in memory.

    ALL global writes happen inside _bm25_lock. _bm25_loaded is set LAST,
    after every global is populated, to prevent other threads from seeing
    a partially-initialised state.
    """
    global _bm25_index, _bm25_corpus, _bm25_chunk_ids, _bm25_metadata, _bm25_loaded
    global _bm25_provenance, _bm25_parameters
    import os
    with _bm25_lock:
        if _bm25_loaded:
            return
        if os.getenv("MAO_DISABLE_BM25", "0") == "1":
            logger.info("BM25 index loading skipped (MAO_DISABLE_BM25=1)")
            _bm25_loaded = True
            return
        try:
            # Availability probe, kept where it was: without rank-bm25 the load
            # fails here and degrades, exactly as before. The build imports it.
            import rank_bm25  # noqa: F401

            # Local disk only (R6). This used to fall back to an
            # `hf_hub_download` with no `revision=`, no checksum, and a
            # hardcoded POSIX-only /tmp local_dir — a floating, unverified fetch
            # into a path that does not exist on Windows. What it fetched was
            # the legacy 161 MB
            # corpus, which the P2-0 audit found carries no redistribution right
            # for 35% of its documents, so pinning that download was not the fix.
            #
            # A published corpus artifact is materialized through `mao.artifacts`
            # instead, which verifies an immutable revision and SHA-256 before
            # anything reads the bytes.
            #
            # Preferred source (W3.2): the sparse corpus derived from the PINNED
            # Corpus V1 artifact, carrying a checksum recorded when it was built.
            # `load_verified_sparse_corpus` re-hashes it here, on every load.
            # It cannot fetch — that is the whole point of R-18, and
            # `tests/rag/test_query_path_cannot_fetch.py` holds it to that.
            try:
                verified = load_verified_sparse_corpus(_SPARSE_CORPUS_PATH)
            except (DerivedArtifactError, IndexManifestError) as exc:
                # Refuse, and do NOT fall through to an unverified corpus: bytes
                # that are not the bytes the build recorded would make every
                # measurement taken against them unattributable. Degrading to
                # dense-only is the honest outcome, and it is the same degradation
                # a fresh clone already takes.
                #
                # Both families are caught because the loader answers two
                # different questions here: `DerivedArtifactError` is "these are
                # not the bytes the build wrote" (integrity), `IndexManifestError`
                # is "this is not the corpus the C6 manifests describe" (identity).
                # Either one makes the corpus unusable; neither may crash a query.
                logger.error(
                    "Derived Corpus V1 sparse artifact at %s failed verification — BM25 "
                    "disabled for this session rather than falling back to an unverified "
                    "corpus: %s",
                    _SPARSE_CORPUS_PATH, exc,
                )
                _bm25_loaded = True
                return

            if verified is not None:
                # P2-6: the verified corpus is the artifact the shipped sparse
                # manifest describes, so it is built — and queried — with the
                # tokenizer, k1 and b that manifest declares. A declaration this
                # leg cannot honour disables BM25: substituting another tokenizer
                # would answer a different question under the declared name, and
                # falling through to the unverified legacy corpus is refused for
                # the same reason a checksum failure is.
                try:
                    parameters = BM25Parameters.from_manifest(shipped_index_manifest("sparse"))
                except (BM25ParameterError, IndexManifestError) as exc:
                    logger.error(
                        "The sparse manifest declares a BM25 build this leg cannot honour — "
                        "BM25 disabled for this session rather than substituting another "
                        "tokenizer or falling back to an unverified corpus: %s",
                        exc,
                    )
                    _bm25_loaded = True
                    return
                corpus    = verified["corpus"]
                chunk_ids = verified["chunk_ids"]
                metadata  = verified.get("metadata", [{} for _ in corpus])
                _bm25_index      = build_bm25_index(corpus, parameters)
                _bm25_parameters = parameters
                _bm25_corpus    = corpus
                _bm25_chunk_ids = chunk_ids
                _bm25_metadata  = metadata
                # W3.2/F3: keep the provenance of what was ACTUALLY loaded, so a run
                # record names the pin this process measured rather than re-deriving
                # it from whatever manifest happens to be on disk at report time.
                _bm25_provenance = {
                    "verified": True,
                    "corpus_revision": verified.get("corpus_revision"),
                    "schema": verified.get("schema"),
                    "chunker_id": verified.get("chunker_id"),
                    "source": str(_SPARSE_CORPUS_PATH),
                    "documents": len(corpus),
                    "tokenizer_id": parameters.tokenizer_id,
                    "k1": parameters.k1,
                    "b": parameters.b,
                }
                _bm25_loaded    = True   # set last — after all globals are populated
                logger.info(
                    "BM25 index rebuilt from the VERIFIED Corpus V1 sparse artifact: "
                    "%d documents, corpus_revision=%s, schema=%s (%s)",
                    len(corpus),
                    _bm25_provenance["corpus_revision"],
                    _bm25_provenance["schema"],
                    _SPARSE_CORPUS_PATH,
                )
                return

            _bm25_json_resolved = _BM25_JSON_PATH

            if _bm25_json_resolved.exists():
                import json as _json
                with open(_bm25_json_resolved, "r", encoding="utf-8") as fh:
                    saved = _json.load(fh)
                corpus    = saved["corpus"]
                chunk_ids = saved["chunk_ids"]
                metadata  = saved.get("metadata", [{} for _ in corpus])
                # No manifest describes a legacy corpus: incumbent, explicitly.
                _bm25_index      = build_bm25_index(corpus, INCUMBENT_BM25)
                _bm25_parameters = INCUMBENT_BM25
                _bm25_corpus    = corpus
                _bm25_chunk_ids = chunk_ids
                _bm25_metadata  = metadata
                _bm25_provenance = {
                    "verified": False,
                    "corpus_revision": None,
                    "schema": None,
                    "chunker_id": None,
                    "source": str(_bm25_json_resolved),
                    "documents": len(corpus),
                    **_incumbent_provenance(),
                }
                _bm25_loaded    = True   # set last — after all globals are populated
                # F2 / 00_RULES "Never hide failures": this corpus carries no
                # checksum and no pin. Anything measured against it is measured
                # against whatever happens to be on disk, which is the exact
                # condition B2 exists to stop being invisible. Loading it is still
                # allowed; doing so quietly is not.
                logger.warning(
                    "BM25 index rebuilt from UNVERIFIED LEGACY corpus %s: %d documents. "
                    "This data has NO checksum and NO pinned revision behind it — it is "
                    "whatever is on disk. Results measured against it are NOT reproducible "
                    "and must not be reported as pinned. Build the verified corpus with "
                    "`python -m scripts.materialize_corpus` to replace it.",
                    _bm25_json_resolved, len(corpus),
                )
                return

            if _BM25_PICKLE_PATH.exists():
                import pickle
                logger.warning(
                    "Loading BM25 from legacy pickle %s — will migrate to JSON on next ingestion",
                    _BM25_PICKLE_PATH,
                )
                with open(_BM25_PICKLE_PATH, "rb") as fh:
                    saved = pickle.load(fh)  # noqa: S301 — legacy only; migrated on next write
                corpus    = saved["corpus"]
                chunk_ids = saved["chunk_ids"]
                metadata  = saved.get("metadata", [{} for _ in corpus])
                # No manifest describes a legacy corpus: incumbent, explicitly.
                _bm25_index      = build_bm25_index(corpus, INCUMBENT_BM25)
                _bm25_parameters = INCUMBENT_BM25
                _bm25_corpus    = corpus
                _bm25_chunk_ids = chunk_ids
                _bm25_metadata  = metadata
                _bm25_provenance = {
                    "verified": False,
                    "corpus_revision": None,
                    "schema": None,
                    "chunker_id": None,
                    "source": str(_BM25_PICKLE_PATH),
                    "documents": len(corpus),
                    **_incumbent_provenance(),
                }
                _bm25_loaded    = True   # set last
                # F2: same as the JSON branch — unverified legacy data, said plainly.
                logger.warning(
                    "BM25 index rebuilt from UNVERIFIED LEGACY pickle %s: %d documents. "
                    "This data has NO checksum and NO pinned revision behind it — it is "
                    "whatever is on disk. Results measured against it are NOT reproducible "
                    "and must not be reported as pinned. Build the verified corpus with "
                    "`python -m scripts.materialize_corpus` to replace it.",
                    _BM25_PICKLE_PATH, len(corpus),
                )
                return

            # No corpus on disk at all — the normal state of a fresh clone.
            # Degrade to dense-only retrieval rather than retrying this load on
            # every query; `_bm25_loaded` is the "we tried" flag, not "we have it".
            logger.warning(
                "No BM25 corpus found at %s or %s — BM25 disabled for this session; "
                "dense retrieval is unaffected. Build the pinned one with "
                "`python -m scripts.materialize_corpus`; the query path will not "
                "fetch it (R-18)",
                _SPARSE_CORPUS_PATH, _BM25_JSON_PATH,
            )
            _bm25_loaded = True
        except Exception as exc:
            logger.warning("BM25 disk load failed — BM25 disabled for this session: %s", exc)
            _bm25_loaded = True  # prevent infinite retry on corrupt data


def _build_bm25_index(chunks: list[dict[str, Any]]) -> None:
    """Build BM25 index from chunk dicts; persists to disk. No-op if rank-bm25 absent."""
    global _bm25_index, _bm25_corpus, _bm25_chunk_ids, _bm25_metadata, _bm25_loaded
    global _bm25_provenance, _bm25_parameters
    try:
        import rank_bm25  # noqa: F401 — availability probe; the build imports it
    except ImportError:
        logger.warning("rank-bm25 not installed — BM25 retrieval disabled. pip install rank-bm25")
        return

    # Build index and corpus outside the lock (CPU-bound, can take seconds)
    # No manifest describes an ingestion build: incumbent tokenizer, explicitly.
    new_corpus = [c["text"] for c in chunks]
    new_ids    = [c.get("chunk_id", str(i)) for i, c in enumerate(chunks)]
    new_meta   = [{k: v for k, v in c.items() if k != "text"} for c in chunks]
    new_index  = build_bm25_index(new_corpus, INCUMBENT_BM25)

    # Swap globals atomically under lock so _bm25_search never sees partial state
    with _bm25_lock:
        _bm25_corpus    = new_corpus
        _bm25_chunk_ids = new_ids
        _bm25_metadata  = new_meta
        _bm25_index     = new_index
        _bm25_parameters = INCUMBENT_BM25
        # F3: an ingestion-built index has no pin behind it either. Recording that
        # explicitly stops a stale "verified" provenance from an earlier load
        # outliving the corpus it described.
        _bm25_provenance = {
            "verified": False,
            "corpus_revision": None,
            "schema": None,
            "chunker_id": None,
            "source": "ingestion",
            "documents": len(chunks),
            **_incumbent_provenance(),
        }
        _bm25_loaded    = True
    logger.info("BM25 index built from ingestion (unpinned): %d documents", len(chunks))

    # Persist corpus to disk as JSON (safe) — index is rebuilt from corpus on load.
    try:
        import json as _json
        _BM25_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "corpus":    _bm25_corpus,
            "chunk_ids": _bm25_chunk_ids,
            "metadata":  _bm25_metadata,
        }
        with open(_BM25_JSON_PATH, "w", encoding="utf-8") as fh:
            _json.dump(payload, fh, ensure_ascii=False)
        logger.info("BM25 corpus persisted to JSON: %s (%d docs)", _BM25_JSON_PATH, len(chunks))
        # Remove legacy pickle if it exists to avoid confusion
        if _BM25_PICKLE_PATH.exists():
            _BM25_PICKLE_PATH.unlink()
            logger.info("Legacy BM25 pickle removed: %s", _BM25_PICKLE_PATH)
    except Exception as exc:
        logger.warning("BM25 JSON save failed (non-fatal): %s", exc)


def _bm25_search(query: str, n: int = 20) -> list[dict[str, Any]]:
    """BM25 sparse retrieval; returns [] if index not loaded or rank-bm25 absent."""
    _load_bm25_from_disk()  # no-op after first call

    # Snapshot globals under lock to prevent race with concurrent _build_bm25_index
    with _bm25_lock:
        index    = _bm25_index
        corpus   = _bm25_corpus
        cids     = _bm25_chunk_ids
        metadata = _bm25_metadata
        parameters = _bm25_parameters

    if index is None:
        logger.debug("BM25 index not loaded — sparse retrieval disabled")
        return []
    if parameters is None:
        # Every writer sets the parameters with the index. An index without them
        # cannot say how its corpus was tokenized, and guessing is substituting.
        logger.error("BM25 index has no recorded tokenizer — refusing to guess one")
        return []

    try:
        import numpy as np

        tokenized_query = get_tokenizer(parameters.tokenizer_id)(query)
        scores = index.get_scores(tokenized_query)
        # W4-A2-2: descending score, ties in corpus order - the order the benchmark
        # measured. `argsort(scores)[::-1]` broke ties by an unstable sort, reversed.
        top_indices = np.argsort(-np.asarray(scores), kind="stable")[:n]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            if scores[idx] > 0 and idx < len(corpus):
                meta = metadata[idx] if idx < len(metadata) else {}
                results.append({
                    "chunk_id": cids[idx] if idx < len(cids) else str(idx),
                    "text": corpus[idx],
                    "score": float(scores[idx]),
                    "source": meta.get("source", ""),
                    "metadata": meta,
                    "retrieval_method": "bm25",
                    SCORE_SCALE_KEY: BM25_OKAPI,  # R-15: unbounded, never comparable with cosine
                    RETRIEVER_ID_KEY: BM25_RETRIEVER_ID,
                })
        logger.debug("BM25 search: %d results for query len=%d", len(results), len(tokenized_query))
        return results
    except Exception as exc:
        logger.error("BM25 search failed: %s", exc)
        return []


#: The promoted corpus's vocabulary: its sorted unique tokens, one per line.
VOCABULARY_PATH = Path(__file__).resolve().parents[2] / "data" / "corpus_v1_vocabulary.txt"
_verified_texts: tuple[str, ...] | None = None


def verified_corpus_texts() -> tuple[str, ...] | None:
    """The promoted corpus's words, one per entry, or ``None`` if the word list is absent. Cached.

    The native hybrid leg and its in-image replica (P2-12, D-03 HA) need the corpus VOCABULARY, not
    its documents, so a deployment carries this word list and never the papers' text. A word list is
    its own vocabulary: the caller (``hybrid._package_vocabulary``) derives it, checks it against the
    ``vocabulary_sha256`` the package manifest pins, and refuses on any difference, so a changed word
    list cannot serve. The path does not follow ``DATA_DIR``: the list ships with the code.
    """
    global _verified_texts
    if _verified_texts is None:
        if not VOCABULARY_PATH.is_file():
            return None
        # An undecodable byte becomes a wrong word, which the digest check refuses.
        _verified_texts = tuple(VOCABULARY_PATH.read_text(encoding="utf-8", errors="replace").split())
    return _verified_texts


def bm25_corpus_provenance() -> dict[str, Any]:
    """What the loaded BM25 corpus actually is, for a run record (F3).

    Returns a snapshot taken under the lock: ``verified`` (was it checksum-checked
    against a pinned artifact), ``corpus_revision`` (the pin it was derived from,
    ``None`` when unverified), ``schema``, ``chunker_id``, ``source`` and
    ``documents``, plus (P2-6) ``tokenizer_id``, ``k1`` and ``b`` — the build
    the loaded index was made with. Empty before any load has been attempted.

    Task 9's §5.4 run record should read the revision from **here**, not from
    ``manifests/corpus.manifest.json``: the manifest describes what is pinned
    *now*, whereas this describes what this process actually measured. Those
    differ precisely when it matters — after a re-pin, or when the loaded corpus
    was unverified legacy data, in which case ``corpus_revision`` is ``None`` and
    no reproducibility claim can honestly be made.
    """
    _load_bm25_from_disk()
    with _bm25_lock:
        return dict(_bm25_provenance)

"""The two typed doors between execution and evidence.

Execution asks the Evidence domain for evidence with an :class:`EvidenceRequest`,
and receives :class:`EvidenceRef` values back. Both are deliberately thin:

* An ``EvidenceRef`` is a **pointer** onto the existing contracts — the C4
  :class:`~mao.schemas.evidence.Evidence` id and source, the C2 chunk id, the C1
  document id and the C6 index-manifest checksum. It carries no text, no score
  and no verdict, so it cannot become a second evidence schema competing with
  C4, and an execution-side string has no field to be smuggled into.
* A ref cannot exist without provenance. :meth:`EvidenceRef.from_evidence`
  refuses C4 evidence with no ``source_id``: execution state, a worker's claim
  or a model assertion does not become evidence by being handed to this door.
* An ``EvidenceRequest`` carries a :class:`~mao.trust.classes.SafeEvidenceQuery`
  and nothing else. The Safe Handoff compiler is the only producer of that type,
  so a task or worker cannot route raw or protected content to retrieval
  through this interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mao.control.errors import ControlContractError, require_text
from mao.rag.contracts import ChunkRef, is_chunk_id, require_chunk_id
from mao.schemas.evidence import Evidence
from mao.trust.classes import SafeEvidenceQuery

#: Held only by the two provenance doors below (L3-9r). A ref built any other way
#: has asserted provenance rather than been given it.
_DOOR = object()


@dataclass(frozen=True)
class EvidenceRef:
    """A provenance-bearing pointer to evidence. Identity only; no content.

    Constructible only through :meth:`from_evidence` and :meth:`from_chunk_ref`
    (L3-9r): each reads provenance off an existing C4/C2 object, so a ref cannot
    come into being from two free strings.
    """

    evidence_id: str
    source_id: str
    chunk_id: str = ""
    doc_id: str = ""
    index_manifest_checksum: str = ""
    _door: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._door is not _DOOR:
            raise ControlContractError(
                "an EvidenceRef is built by EvidenceRef.from_evidence() or "
                "EvidenceRef.from_chunk_ref(), which read its provenance off C4/C2; "
                "direct construction would assert provenance instead"
            )
        require_text(self.evidence_id, "evidence_id")
        require_text(self.source_id, "source_id")
        if self.chunk_id:
            require_chunk_id(self.chunk_id)  # C2 ids only; legacy positional ids are invalid by design
            if not self.doc_id.strip():
                raise ControlContractError("a ref to a C2 chunk must carry the chunk's doc_id")

    @classmethod
    def from_evidence(cls, evidence: Evidence, *, index_manifest_checksum: str = "") -> EvidenceRef:
        """Point at C4 evidence. Refused when the evidence names no source."""
        if not isinstance(evidence, Evidence):
            raise ControlContractError(
                f"only C4 Evidence can become an EvidenceRef, got {type(evidence).__name__}"
            )
        if not evidence.evidence_id.strip():
            raise ControlContractError(
                "evidence with no evidence_id cannot be referenced; falling back to its source "
                "would give every chunk of one document the same ref"
            )
        if not evidence.source_id.strip():
            raise ControlContractError(
                f"evidence {evidence.evidence_id!r} has no source_id; without provenance it "
                "cannot cross from execution into the evidence domain"
            )
        chunk_id = str(evidence.metadata.get("chunk_id", "") or "")
        doc_id = str(evidence.metadata.get("doc_id", "") or "")
        return cls(
            evidence_id=evidence.evidence_id,
            source_id=evidence.source_id,
            chunk_id=chunk_id if is_chunk_id(chunk_id) and doc_id.strip() else "",
            doc_id=doc_id,
            index_manifest_checksum=index_manifest_checksum,
            _door=_DOOR,
        )

    @classmethod
    def from_chunk_ref(cls, chunk: ChunkRef, *, index_manifest_checksum: str = "") -> EvidenceRef:
        """Point at a C2 chunk. Its document id is its source."""
        return cls(
            evidence_id=chunk.chunk_id,
            source_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            index_manifest_checksum=index_manifest_checksum,
            _door=_DOOR,
        )


@dataclass(frozen=True)
class EvidenceRequest:
    """What execution may ask of the evidence domain: a safe query and a bound."""

    task_id: str
    query: SafeEvidenceQuery
    top_k: int

    def __post_init__(self) -> None:
        require_text(self.task_id, "task_id")
        if not isinstance(self.query, SafeEvidenceQuery):
            raise ControlContractError(
                "an EvidenceRequest carries a SafeEvidenceQuery only, got "
                f"{type(self.query).__name__}; raw or protected content reaches retrieval "
                "through the Safe Handoff compiler, not through a task"
            )
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ControlContractError(f"top_k must be a positive int, got {self.top_k!r}")


__all__ = ["EvidenceRef", "EvidenceRequest"]

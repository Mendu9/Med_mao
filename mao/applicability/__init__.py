"""MAO-P3-APPLICABILITY@0.3.0: deterministic study applicability with a separate, caller-stated research intent.

A CANDIDATE engine, built test-first by an implementer independent of the contract and gold authors, from the
ratified contract and the frozen ev3-applicability@0.2.0 data only; amendment 0.3.0 adds rules N1 to N11. It is wired to nothing: no production module
imports it, so every production path has `intent = None` (contract s.12). Synthetic rule conformance only; not
clinically validated (L1).
"""
from __future__ import annotations

from mao.applicability.engine import assess, assess_evidence, assess_ranked
from mao.applicability.model import (
    AGE_BANDS,
    LABELS,
    NAMED_UNKNOWNS,
    REASON_CODES,
    RESERVED_CODES,
    RULE_VERSION,
    ApplicabilityAssessment,
    ApplicabilityInputError,
    Attributed,
    ResearchIntent,
    StudyProfile,
)

__all__ = [
    "AGE_BANDS", "LABELS", "NAMED_UNKNOWNS", "REASON_CODES", "RESERVED_CODES", "RULE_VERSION",
    "ApplicabilityAssessment", "ApplicabilityInputError", "Attributed", "ResearchIntent", "StudyProfile",
    "assess", "assess_evidence", "assess_ranked",
]

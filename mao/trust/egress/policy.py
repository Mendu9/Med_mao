r"""Which trust class may reach which destination, for which purpose.

## Why a table and not a predicate

`00_RULES.md` requires that the egress layer "enforce trust class, destination,
and purpose and reject unnamed/unapproved flows by default". A predicate that
answers from the data cannot do that: it can only ever say what it was written
to notice, and the six waves before this one are a record of what a predicate
does not notice.

A table can. Every allowed flow is a row somebody wrote down, and everything
that is not a row is refused — including a destination or a purpose added later
by code that never heard of this module. That is what "fail closed" means here.

## The M-1 decision, encoded

    No external model or service is approved to receive RawSensitiveInput or
    ProtectedCaseContext. External clinical synthesis receives only
    SafeSynthesisContext plus PublicEvidence.

`NEVER_EXTERNAL` in `mao.trust.classes` states the first half and no row here
may contradict it — `_validate` refuses to build a table that does, so the two
statements cannot drift. The second half is the `CLINICAL_SYNTHESIS` row: it
admits `SAFE_SYNTHESIS_CONTEXT` and nothing else. Notably it does NOT admit
`SAFE_DERIVED_TEXT`, which is what makes "a scrubbed free-text report is not a
valid synthesis payload" an executable rule rather than a sentence in a
document.

## SAFE_DERIVED_TEXT, and what it is doing here

Phase 1 does not finish typing every route. The purposes below that still accept
`SAFE_DERIVED_TEXT` are exactly the ones whose payload is a de-identified string
— routing, general synthesis, safety verification, evidence search. Recording
that in the table makes the residual countable and gives a later phase a precise
list, instead of leaving it as an untyped `str` indistinguishable from any
other. `CLINICAL_SYNTHESIS` is deliberately absent from that list, because it is
the one M-1 decided.
"""
from __future__ import annotations

from enum import Enum

from mao.trust.classes import NEVER_EXTERNAL, TrustClass

#: Bumped whenever a row changes. A trace citing a version must be able to
#: reconstruct the decision that was made, which means the version has to move
#: when the decision does.
EGRESS_POLICY_VERSION = "2026.09-5"


class Destination(str, Enum):
    """A kind of external service, not a hostname.

    Kinds rather than URLs because the policy question is "may this class of
    data go to a third-party model at all", and answering it per hostname would
    make the table a configuration file that drifts.
    """

    MODEL_PROVIDER = "model_provider"
    WEB_SEARCH = "web_search"
    SCHOLARLY_API = "scholarly_api"
    VECTOR_STORE = "vector_store"
    EXTERNAL_MEMORY = "external_memory"
    MCP_TOOL = "mcp_tool"
    ANALYTICS = "analytics"


class EgressPurpose(str, Enum):
    """Why a call is being made. Required, and never defaulted.

    A default would be the unnamed flow the rules forbid: whichever purpose was
    chosen as the default would silently become the one every new call site
    inherits, and the table would stop meaning anything.
    """

    CLINICAL_SYNTHESIS = "clinical_synthesis"
    GENERAL_SYNTHESIS = "general_synthesis"
    EVIDENCE_SEARCH = "evidence_search"
    #: Building the evidence corpus, not answering a request with it. P2-1-1.
    #: Separate from EVIDENCE_SEARCH because they differ in every way the table
    #: exists to record: what is sent, when, and on whose behalf. See the row.
    CORPUS_ACQUISITION = "corpus_acquisition"
    SAFETY_VERIFICATION = "safety_verification"
    #: Grading (need, document) pairs for the corpus-v2 gold set: BUILD time, on
    #: behalf of nobody (contract amendment P08-A2). Not GENERAL_SYNTHESIS, which
    #: runs on the request path and admits request-derived text.
    BENCHMARK_JUDGING = "benchmark_judging"
    ROUTING = "routing"
    EXTRACTION = "extraction"
    IMAGE_ANALYSIS = "image_analysis"
    EMBEDDING = "embedding"
    MEMORY_WRITE = "memory_write"
    MEMORY_READ = "memory_read"
    HEALTH_PROBE = "health_probe"


#: (destination, purpose) -> the trust classes that flow may carry.
#:
#: Absent key => refused. Empty value => refused. Both spellings mean the same
#: thing and both are tested, because "I forgot to add a row" and "I added a row
#: that allows nothing" must not behave differently.
_ALLOWED: dict[tuple[Destination, EgressPurpose], frozenset[TrustClass]] = {
    # The M-1 row. SafeSynthesisContext only: not a scrubbed note, not history,
    # not a transcript, not the protected case.
    (Destination.MODEL_PROVIDER, EgressPurpose.CLINICAL_SYNTHESIS): frozenset(
        {TrustClass.SAFE_SYNTHESIS_CONTEXT}
    ),
    # Not-yet-typed routes. Each is a de-identified string and is named as one.
    (Destination.MODEL_PROVIDER, EgressPurpose.GENERAL_SYNTHESIS): frozenset(
        {TrustClass.SAFE_DERIVED_TEXT, TrustClass.PUBLIC_EVIDENCE}
    ),
    (Destination.MODEL_PROVIDER, EgressPurpose.ROUTING): frozenset(
        {TrustClass.SAFE_DERIVED_TEXT}
    ),
    (Destination.MODEL_PROVIDER, EgressPurpose.EXTRACTION): frozenset(
        {TrustClass.SAFE_DERIVED_TEXT}
    ),
    # The verifier judges an answer against retrieved evidence. Both are already
    # outside the protected plane by the time they reach it.
    (Destination.MODEL_PROVIDER, EgressPurpose.SAFETY_VERIFICATION): frozenset(
        {TrustClass.SAFE_DERIVED_TEXT, TrustClass.PUBLIC_EVIDENCE,
         TrustClass.VERIFIED_OUTPUT}
    ),
    # A liveness check sends a fixed string and no request data at all.
    (Destination.MODEL_PROVIDER, EgressPurpose.HEALTH_PROBE): frozenset(),
    # Vision. DISABLED FOR PHASE 1 - control decision M-2.
    #
    # There WAS a row here admitting SAFE_DERIVED_TEXT, and it is why both
    # b63311d reviews raised the same finding independently (A-5, ADV16-7). A
    # base64 patient scan is not "de-identified text minted by the protected
    # input boundary": it has been through no boundary at all, it has no
    # InputChannel origin, and `gateway._outgoing_text` read only the text
    # parts of a multipart turn AT THE TIME - so the run-scoped identifier
    # assertion, the second wall, was a structural no-op for the image half.
    # `_validate` refuses any row admitting a NEVER_EXTERNAL class and was
    # satisfied here only because the call site declared a class the payload
    # does not have. A fail-closed table is defeated by one false declaration,
    # invisibly.
    #
    # That "read only the text parts" clause is HISTORY: it is why the row
    # went, and it stopped being true at 13c1642, when SR-17 made
    # `_outgoing_text` a structural walk. EGR3-X2 then exempted one field's
    # base64 payload until the EGR3-R12 ruling deleted it, so the walk now
    # asserts EVERY string, a `data:` URI included. Read on: that is not a
    # reason to re-add this row.
    #
    # The row is REMOVED rather than re-typed. Removing it makes the refusal
    # structural: `authorise` rejects an unnamed flow before it considers a
    # trust class at all, so no future call site can re-enable imagery by
    # declaring something. Adding a truthful raw-imagery class and an approved
    # row would be RE-ENABLING the flow, and that is a control-plane decision
    # this wave does not have. PROJECT_STATE.md records the four conditions.
    #
    # RE-ADDING THIS ROW HAS A FURTHER PRECONDITION (owner ruling EGR3-R12,
    # 2026-12-09). The text walk now asserting every string does NOT make
    # imagery safe to carry here, and must not be read as having removed the
    # obstacle: asserting a multi-megabyte base64 payload as text costs
    # seconds per call and coincidentally refuses real answers (measured: 2 of
    # 10 random 2 Mchar payloads against one registered four-character record
    # value). The answer is NOT a string exemption - two were written and both
    # had to be corrected, once as a caller-controlled bypass of the whole
    # second wall. Image bytes must instead reach `authorise` as a TYPED
    # NON-`str` PAYLOAD that `_outgoing_text` never walks, checked by
    # `_validate` like any other declared payload type. That is a new Tier A
    # design, and it must exist and have been independently reviewed BEFORE
    # this row is added. See reports/p3/egress_r3/EGRESS_R3_FINDINGS.md s.8.
    #
    # Nothing here forecloses VISION as a capability. It forecloses carrying it
    # under a class it does not have.
    # Evidence retrieval. `SafeEvidenceQuery` is the typed form; the derived
    # string is the Phase 1 residual for routes not yet migrated.
    (Destination.WEB_SEARCH, EgressPurpose.EVIDENCE_SEARCH): frozenset(
        {TrustClass.SAFE_EVIDENCE_QUERY, TrustClass.SAFE_DERIVED_TEXT}
    ),
    (Destination.SCHOLARLY_API, EgressPurpose.EVIDENCE_SEARCH): frozenset(
        {TrustClass.SAFE_EVIDENCE_QUERY, TrustClass.SAFE_DERIVED_TEXT}
    ),
    # P2-1-1. `mao/corpus/ncbi.py` reaches NCBI E-utilities to resolve the
    # provenance of the corpus documents — the ADV17-6 shape re-created inside
    # P2-0's own code, and NON_BLOCKING only because it is unreachable from the
    # request graph. An undeclared flow is an unnamed flow, and `00_RULES.md`
    # says unnamed flows are refused; so it is named here rather than left as a
    # call nothing accounts for.
    #
    # A SEPARATE PURPOSE, not `EVIDENCE_SEARCH`, because the two differ in every
    # way this table exists to record. `EVIDENCE_SEARCH` runs on the request
    # path, on behalf of one patient, carrying text derived from that request.
    # This runs at BUILD time, on behalf of nobody, carrying a list of PMC ids
    # read from the corpus manifest. Overloading the request-path purpose would
    # make the coverage test think one call site covered both, which is exactly
    # the granularity defect AR17-5b closed.
    #
    # PUBLIC_EVIDENCE ALONE, and that is the narrowest set that is TRUE.
    #  - Not `SAFE_DERIVED_TEXT` or `SAFE_EVIDENCE_QUERY`: both are minted from a
    #    request. Admitting either would let a future call site route a patient's
    #    query out through the build-time flow, which is the one thing this row
    #    must make impossible. Note that the EVIDENCE_SEARCH row above admits
    #    both — so this row is strictly narrower than its own destination's
    #    other row, in the direction that matters.
    #  - Not the empty frozenset, which is how `HEALTH_PROBE` says "carries no
    #    data at all". This call does carry a payload: twenty PMC ids in a URL.
    #    Declaring that as nothing would be a false declaration, and a false
    #    declaration getting past `_validate` is precisely how the vision row
    #    above came to admit a patient scan.
    #  - PUBLIC_EVIDENCE is "came from outside; may go back outside", and a PMCID
    #    is literally that: NCBI minted it, and it is being handed back to NCBI.
    (Destination.SCHOLARLY_API, EgressPurpose.CORPUS_ACQUISITION): frozenset(
        {TrustClass.PUBLIC_EVIDENCE}
    ),
    (Destination.VECTOR_STORE, EgressPurpose.EVIDENCE_SEARCH): frozenset(
        {TrustClass.SAFE_EVIDENCE_QUERY, TrustClass.SAFE_DERIVED_TEXT}
    ),
    # P08-A2 (owner ratification 2026-12-13). Two bulk judges grade the corpus-v2
    # gold pool: open-access article text and the public test queries, which the
    # owner ruled are public evidence. PUBLIC_EVIDENCE ALONE, for the reason the
    # CORPUS_ACQUISITION row gives: admitting any request-minted class would let
    # a future call site route a patient's text out through a build-time flow.
    # The hosts and model ids are pinned in `mao.corpus.judge_client`, not here,
    # because this table records kinds of destination, not hostnames.
    (Destination.MODEL_PROVIDER, EgressPurpose.BENCHMARK_JUDGING): frozenset(
        {TrustClass.PUBLIC_EVIDENCE}
    ),
    # (VECTOR_STORE, EMBEDDING) was here and is REMOVED — AR17-5b / ADV17-4,
    # deferred from Phase 1 and closed in P2-1.
    #
    # Both reviews found `authorise_vector_embedding` with ZERO call sites.
    # Embeddings resolve to a LOCAL sentence-transformers model, so the wrapper
    # was dead code rather than an open sink — but the row is the part that
    # mattered: it documented a flow the application cannot make, and the
    # destination-level coverage test could not see the gap because it keys on
    # the prefix `authorise_vector_`, which `authorise_vector_query` satisfies.
    # Removing the wrapper ALONE would have left the row unread and made the gap
    # LESS visible, which is why both are retired together and why the coverage
    # test is now (destination, purpose)-granular.
    #
    # `EgressPurpose.EMBEDDING` is deliberately KEPT as vocabulary. P2-5 may
    # select a HOSTED embedding model, which would be a real egress — at that
    # point re-add this row together with a wrapper that has a real call site,
    # and bump the version again. The enum member is not a claim of coverage;
    # a row is.
    #
    # Absent key => refused, so an embedding call that appears before that
    # decision is made fails closed rather than inheriting a stale allowance.
    # External memory. `01_ARCHITECTURE.md`: protected patient context must not
    # flow into external/general memory by default, so this row is narrow.
    (Destination.EXTERNAL_MEMORY, EgressPurpose.MEMORY_WRITE): frozenset(
        {TrustClass.SAFE_DERIVED_TEXT}
    ),
    # A memory READ sends this request's query to the same third party the
    # write sends its content to, and there was no row for it at b63311d - so
    # `search_memories` could not have been authorised even by a call site that
    # wanted to be. A-4 counted the write; the read is the same sink.
    (Destination.EXTERNAL_MEMORY, EgressPurpose.MEMORY_READ): frozenset(
        {TrustClass.SAFE_DERIVED_TEXT, TrustClass.SAFE_EVIDENCE_QUERY}
    ),
}


def _validate() -> None:
    """No row may contradict `NEVER_EXTERNAL`.

    Run at import. The policy document and the table are two statements of one
    decision, and this is what stops them drifting apart silently — which is how
    `PROJECT_STATE.md` came to record a blocking finding as deferred.
    """
    for key, classes in _ALLOWED.items():
        forbidden = classes & NEVER_EXTERNAL
        if forbidden:
            raise ValueError(
                f"egress policy row {key} admits {sorted(c.value for c in forbidden)}, "
                "which no external destination is approved to receive. Changing "
                "that is a control-plane decision, not a code edit."
            )


_validate()


def allowed_classes(
    destination: Destination, purpose: EgressPurpose
) -> frozenset[TrustClass]:
    """What this flow may carry. Empty for an unnamed or empty-valued flow."""
    return _ALLOWED.get((destination, purpose), frozenset())


def is_named(destination: Destination, purpose: EgressPurpose) -> bool:
    """Whether anybody wrote this flow down at all.

    Distinguished from "wrote it down as carrying nothing" so a refusal can say
    which it was. `HEALTH_PROBE` is named and carries nothing; a typo is neither.
    """
    return (destination, purpose) in _ALLOWED


def named_flows() -> list[tuple[Destination, EgressPurpose, frozenset[TrustClass]]]:
    """Every approved flow, for the trace, the report and the policy test."""
    return [
        (destination, purpose, classes)
        for (destination, purpose), classes in sorted(
            _ALLOWED.items(), key=lambda item: (item[0][0].value, item[0][1].value)
        )
    ]


# ---------------------------------------------------------------------------
# Version registry (P2-1 review F7, carried from Phase 1; closed in Phase 2 U-3)
# ---------------------------------------------------------------------------
#
# `EGRESS_POLICY_VERSION` promises that "a trace citing a version must be able to
# reconstruct the decision that was made". Until this registry it could not: a
# trace recorded `2026.09-2`, and nothing could dereference that string to the
# table that included the since-removed rows. The pattern is
# `mao.safety.policy.PolicyRegistry`'s; the content is the four tables exactly as
# they were committed (reconstructed from the commits named per version).
#
# A version is immutable once recorded here. Changing a row without bumping the
# version, or bumping it without recording the new table, fails at import
# (`_validate_registered`) — the same fail-closed discipline as `_validate`.

#: version -> the full table at that version, as (destination, purpose, classes).
_HISTORY: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    # introduced by ea8609c
    "2026.09-1": (
        ("external_memory", "memory_write", ("safe_derived_text",)),
        ("model_provider", "clinical_synthesis", ("safe_synthesis_context",)),
        ("model_provider", "extraction", ("safe_derived_text",)),
        ("model_provider", "general_synthesis", ("public_evidence", "safe_derived_text",)),
        ("model_provider", "health_probe", ()),
        ("model_provider", "image_analysis", ("safe_derived_text",)),
        ("model_provider", "routing", ("safe_derived_text",)),
        ("model_provider", "safety_verification", ("public_evidence", "safe_derived_text", "verified_output",)),
        ("scholarly_api", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "embedding", ("public_evidence", "safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("web_search", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
    ),
    # introduced by a0bdb30
    "2026.09-2": (
        ("external_memory", "memory_read", ("safe_derived_text", "safe_evidence_query",)),
        ("external_memory", "memory_write", ("safe_derived_text",)),
        ("model_provider", "clinical_synthesis", ("safe_synthesis_context",)),
        ("model_provider", "extraction", ("safe_derived_text",)),
        ("model_provider", "general_synthesis", ("public_evidence", "safe_derived_text",)),
        ("model_provider", "health_probe", ()),
        ("model_provider", "routing", ("safe_derived_text",)),
        ("model_provider", "safety_verification", ("public_evidence", "safe_derived_text", "verified_output",)),
        ("scholarly_api", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "embedding", ("public_evidence", "safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("web_search", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
    ),
    # introduced by f60a887
    "2026.09-3": (
        ("external_memory", "memory_read", ("safe_derived_text", "safe_evidence_query",)),
        ("external_memory", "memory_write", ("safe_derived_text",)),
        ("model_provider", "clinical_synthesis", ("safe_synthesis_context",)),
        ("model_provider", "extraction", ("safe_derived_text",)),
        ("model_provider", "general_synthesis", ("public_evidence", "safe_derived_text",)),
        ("model_provider", "health_probe", ()),
        ("model_provider", "routing", ("safe_derived_text",)),
        ("model_provider", "safety_verification", ("public_evidence", "safe_derived_text", "verified_output",)),
        ("scholarly_api", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("web_search", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
    ),
    # introduced by 190ff20
    "2026.09-4": (
        ("external_memory", "memory_read", ("safe_derived_text", "safe_evidence_query",)),
        ("external_memory", "memory_write", ("safe_derived_text",)),
        ("model_provider", "clinical_synthesis", ("safe_synthesis_context",)),
        ("model_provider", "extraction", ("safe_derived_text",)),
        ("model_provider", "general_synthesis", ("public_evidence", "safe_derived_text",)),
        ("model_provider", "health_probe", ()),
        ("model_provider", "routing", ("safe_derived_text",)),
        ("model_provider", "safety_verification", ("public_evidence", "safe_derived_text", "verified_output",)),
        ("scholarly_api", "corpus_acquisition", ("public_evidence",)),
        ("scholarly_api", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("web_search", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
    ),
    # P08-A2: build-time benchmark judging, public evidence only
    "2026.09-5": (
        ("external_memory", "memory_read", ("safe_derived_text", "safe_evidence_query",)),
        ("external_memory", "memory_write", ("safe_derived_text",)),
        ("model_provider", "benchmark_judging", ("public_evidence",)),
        ("model_provider", "clinical_synthesis", ("safe_synthesis_context",)),
        ("model_provider", "extraction", ("safe_derived_text",)),
        ("model_provider", "general_synthesis", ("public_evidence", "safe_derived_text",)),
        ("model_provider", "health_probe", ()),
        ("model_provider", "routing", ("safe_derived_text",)),
        ("model_provider", "safety_verification", ("public_evidence", "safe_derived_text", "verified_output",)),
        ("scholarly_api", "corpus_acquisition", ("public_evidence",)),
        ("scholarly_api", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("vector_store", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
        ("web_search", "evidence_search", ("safe_derived_text", "safe_evidence_query",)),
    ),
}


EgressRow = tuple[str, str, tuple[str, ...]]


def _live_rows() -> tuple[EgressRow, ...]:
    """The current table in the registry's canonical, sorted form."""
    return tuple(
        sorted(
            (destination.value, purpose.value, tuple(sorted(c.value for c in classes)))
            for (destination, purpose), classes in _ALLOWED.items()
        )
    )


def policy_versions() -> list[str]:
    """Every recorded egress policy version, oldest first."""
    return list(_HISTORY)


def table_for(version: object) -> tuple[EgressRow, ...]:
    """The table a recorded `policy_version` refers to.

    Fails CLOSED on anything that is not exactly a recorded version: an absent,
    empty or non-string value is a malformed citation, and an unknown string is a
    decision nobody can reconstruct. Neither is ever answered with the current
    table, which would silently re-describe a historical decision.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"malformed egress policy version: {version!r}")
    try:
        return _HISTORY[version]
    except KeyError:
        raise KeyError(
            f"unknown egress policy version {version!r}; known: {policy_versions()}"
        ) from None


def _validate_registered() -> None:
    """The live table must be exactly the one recorded for the live version."""
    recorded = _HISTORY.get(EGRESS_POLICY_VERSION)
    if recorded is None:
        raise ValueError(
            f"EGRESS_POLICY_VERSION {EGRESS_POLICY_VERSION!r} is not recorded in the "
            "version registry; record the table under the new version"
        )
    if recorded != _live_rows():
        raise ValueError(
            f"the egress table differs from the one recorded for {EGRESS_POLICY_VERSION!r}; "
            "a row changed without a version bump"
        )


_validate_registered()

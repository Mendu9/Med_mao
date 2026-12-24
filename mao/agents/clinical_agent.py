"""Clinical AI agent: PDF report analysis and AD research retrieval.

Control decision M-3 retired the MRI stage-prediction workflow. The
EfficientNetB3 predictor, the image sub-mode that called it, and the confidence
gate that turned its output into an uncertainty flag are gone — not disabled
behind a toggle, removed. What remains is the report path and the text path.

An image attachment still has a branch, because the router sends every
attachment here and an attachment with no branch is answered as though it were
never sent. That branch now reaches `handle_image`, which under M-2 refuses
before any I/O, so the caller is told the modality is unavailable.
"""

from __future__ import annotations

import base64
import logging


from mao.agents.evidence_refusal import refusal_state
from mao.agents.multimodal_agent import handle_audio, handle_image
from mao.core.state import MAOState
from mao.domains import UNSCOPED
from mao.memory.mem0_handler import build_system_prompt
from mao.prompts import get_prompt
from mao.providers import gateway
from mao.providers.registry import ModelRole
from mao.rag.evidence_bundle import CORPUS, EXTERNAL, build_bundle, papers_read, render_bundle
from mao.rag.retrieval.hybrid import PackageUnavailable
from mao.rag.retrieval.serving import note_tier
from mao.rag.retriever import retrieve
from mao.report.report_card import SourceEntry, build_report_card
from mao.safety.verification import CLINICAL_DISCLAIMER
from mao.schemas.evidence import Evidence
from mao.trust.classes import (
    InputChannel,
    PublicEvidence,
    SafeDerivedText,
    SafeSynthesisContext,
    TrustClass,
)
from mao.trust.egress.gateway import current_protection
from mao.trust.egress.policy import EgressPurpose
from mao.trust.handoff.accounting import CompletenessReport
from mao.trust.handoff.compiler import SafeHandoff, compile_handoff
from mao.trust.inputs import limits
from mao.trust.inputs.boundary import protect_channel

logger = logging.getLogger(__name__)

# Medical disclaimer — always appended, never omitted. Defined in
# mao.safety.verification so output_guardrails can re-assert it without
# importing this agent (P0-2).
_DISCLAIMER = CLINICAL_DISCLAIMER

# Answer budgets, named so the live call-site probe can assert against the
# values this module really uses. The bound model's analysis channel is paid for
# on top of these by the gateway — see mao/providers/registry.py.
_SYNTHESIS_MAX_TOKENS = 1024

# ---------------------------------------------------------------------------
# System prompts
#
# Read from the registry on every call, never copied into module constants.
# This agent used to carry inline prompt text, and the registered
# `clinical.extraction` spec had already diverged from it: the registry copy
# carries a de-identification instruction the inline copy lacked. The prompt
# test asserted registration, not consumption, so the registry stayed green
# while the highest-risk agent in the system ran unversioned, untraceable text.
# ---------------------------------------------------------------------------

def _clinical_system() -> str:
    return get_prompt("clinical.synthesis").template


# ---------------------------------------------------------------------------
# Main node
# ---------------------------------------------------------------------------

def clinical_node(state: MAOState) -> MAOState:
    """LangGraph node: clinical decision support."""
    user_query: str = state.get("pii_scrubbed_query") or state["user_query"]
    domain: str     = state.get("domain", UNSCOPED)
    metadata: dict  = state.get("metadata", {})
    memory_context: str = state.get("memory_context", "")


    # --- Detect sub-mode ---
    #
    # The router sends *every* attachment here, so every attachment type needs a
    # branch. Audio had none: an uploaded voice sample was accepted, priced HIGH
    # risk, and then fell through to the plain-text path, which answered the
    # caption and never mentioned that the recording had been discarded. Voice is
    # a recognised Alzheimer's biomarker modality, so silently dropping it is a
    # clinical failure, not a missing nicety.
    has_image  = bool(metadata.get("image_b64") or metadata.get("image_url"))
    has_report = bool(metadata.get("report_b64") or metadata.get("report_path"))
    has_audio  = bool(metadata.get("audio_b64") or metadata.get("audio_path"))

    try:
        if has_image:
            # M-3. The stage predictor this branch used to call is retired, so an
            # image has no local workflow left to reach. It goes to the one image
            # capability that remains, which under M-2 refuses before any I/O —
            # including before any fetch of a caller-supplied `image_url`.
            #
            # Falling through to the text path instead would answer the caption and
            # never say the scan had been discarded, which is exactly the audio
            # defect recorded above.
            response, result_meta = handle_image(user_query, metadata, memory_context)
            result_meta = {**result_meta, "mode": result_meta.get("mode", "image")}
        elif has_report:
            response, result_meta = _handle_pdf_report(user_query, metadata, memory_context, domain=domain)
        elif has_audio:
            # One shared transcription implementation, owned by multimodal_agent.
            response, result_meta = handle_audio(user_query, metadata, memory_context)
            result_meta = {**result_meta, "mode": result_meta.get("mode", "audio")}
        else:
            response, result_meta = _handle_text_question(user_query, memory_context, domain=domain)
    except PackageUnavailable as exc:
        # D-03 v1 (SR-01): the evidence package could not be queried. The highest-risk route
        # answers with the refusal and nothing else: no web search, no synthesis, no report card.
        return refusal_state(state, agent="clinical", mode="pdf_report" if has_report else "text_question",
                             classification=exc.classification)
    note_tier(state, result_meta.get("_ranked_chunks"))

    # NOTE: the NLI entailment check used to live here. It now runs in
    # mao.safety.verification.verification_node, which sees every agent's output
    # rather than only this one's (P1-2). Do not reintroduce it here.

    # --- Uncertainty flag ---
    #
    # M-3. The MRI confidence gate was the only thing on this route that ever
    # produced a measurement of uncertainty, and it is retired. Nothing here
    # measures it now, so the flag is a constant False rather than a number
    # derived from a predictor that no longer runs.
    #
    # The FIELD stays. It is a column on the audit row, a key in the SSE
    # envelope and a field on the report card, and those are not MRI-specific;
    # a later control with a real measurement is what should set it. What is
    # gone is the false measurement, not the channel.
    uncertainty_flag = False

    # --- Build ReportCard ---
    sources = [
        SourceEntry(tool="retriever", snippet=str(s.get("snippet", ""))[:500], query=user_query)
        for s in result_meta.get("sources", [])[:3]
    ]
    report = build_report_card(
        # No staging model runs in this release. The card says that, rather
        # than carrying "N/A" next to a `confidence_score` of 1.0 — which is
        # what the retired code passed whenever there was no prediction, and
        # which reads as "fully confident" rather than "never assessed".
        stage="Not assessed",
        stage_interpretation=(
            "No disease stage was assessed for this request. The imaging stage "
            "predictor was retired from this release."
        ),
        clinical_significance=response[:300],
        medications=[],
        literature_evidence=[s.get("source", "") for s in result_meta.get("sources", [])[:3]],
        recommended_next_steps=["Consult a specialist for comprehensive evaluation."],
        confidence_score=None,
        sources=sources,
        uncertainty_flag=uncertainty_flag,
    )

    # An empty synthesis must not become a response whose entire body is the
    # disclaimer (adversarial L-3). The substitution itself now lives at the API
    # boundary in `mao/api/finalize.py`, because this copy was the whole defect:
    # the guard went into this agent only, and `graphrag_agent` — the route real
    # clinical traffic takes — kept returning an empty string.
    #
    # What has to stay here is *not appending the disclaimer to nothing*. An
    # empty body plus the mandatory disclaimer is not an answer, and it is
    # non-empty, so it would sail past the boundary guard looking like content.
    if response.strip():
        response = response + _DISCLAIMER
    else:
        logger.warning(
            "Clinical synthesis produced no text for mode=%s — leaving the body "
            "empty for the boundary guard to report as a failure",
            result_meta.get("mode", "unknown"),
        )

    state["response"]     = response
    state["agent_used"]   = "clinical"
    # The response carries what this agent PRODUCED. Nothing the caller sent is
    # echoed back.
    #
    # Stripping `ATTACHMENT_KEYS` and echoing the rest was not enough, because
    # that list describes which keys mean "patient data is attached" — not which
    # keys may contain it. Both shipped frontends send `filename`, and
    # `Doe_Jane_MRN4471023_1948-03-12.pdf` reached Redis intact, where it is
    # cached under two keys and returned to the client. M5's "persist only
    # de-identified text" held for Postgres and for the provider; it did not
    # hold here.
    #
    # Scrubbing the echo instead would not have worked: that filename has no
    # field labels for the labelled rules, and its underscores suppress the word
    # boundaries the shape rules need. There is no general way to de-identify an
    # arbitrary caller-chosen string, so the fix is to not carry it.
    state["metadata"]     = {
        **{k: v for k, v in result_meta.items() if not k.startswith("_")},
        "uncertainty_flag": uncertainty_flag,  # API reads this from metadata
    }
    state["report_card"]  = report.to_dict()
    state["uncertainty_flag"] = uncertainty_flag
    # Publish the evidence this answer was built from.
    #
    # This route used to publish none: the chunks stayed under `_ranked_chunks`
    # in `result_meta`, which the `_`-prefix filter above strips. So on the
    # HIGHEST-risk route in the system, `state["retrieved_docs"]` was empty and
    # three controls quietly degraded at once — the NLI gate had no premise and
    # returned no flags, the judge scored groundedness against nothing, and
    # `_members_for("")` seated only the safety member, so the accuracy and
    # hallucination vetoes never ran on a clinical answer.
    state["retrieved_docs"] = list(result_meta.get("_bundle") or [])
    return state


def _rag_is_sufficient(ranked_chunks: list) -> bool:
    """Whether retrieval covered the question. See graphrag_agent.rag_is_sufficient.

    One implementation, imported — the 0.20 literal here and the 0.10 literal
    there were two uncalibrated thresholds applied to the same ambiguous score,
    which is exactly the drift the safety policy centralisation exists to stop.
    """
    from mao.agents.graphrag_agent import rag_is_sufficient

    return rag_is_sufficient(ranked_chunks)


# ---------------------------------------------------------------------------
# Mode 1 — MRI image: RETIRED under control decision M-3.
#
# `_handle_mri_image`, `_run_mri_prediction`, `_format_prediction`,
# `_interpret_stage` and `_describe_image` are GONE, not disabled. So is
# `mao/models/mri_predictor.py`, the EfficientNetB3 loader they called.
#
# `_run_mri_prediction` is also where ADV17-5 lived. It called
# `fetch_image_bytes(metadata["image_url"])` BEFORE any image gate, so a
# caller-supplied URL was fetched with the deployment's own network position on
# a route whose image egress M-2 had already shut. Deleting the caller is what
# closes that structurally: the only `fetch_image_bytes` call site left in the
# codebase is in `multimodal_agent.handle_image`, and it sits after the
# `IMAGE_ENABLED` refusal, which returns before any I/O.
#
# `mao/safety/fetch.py` itself STAYS. It still has that one caller, and
# `validate_fetch_url` is the SSRF guard the API tests bind to.
#
# An image attachment is now handled by the `has_image` branch in
# `clinical_node`, which calls `handle_image` and gets the M-2 refusal.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Mode 2 — PDF report
# ---------------------------------------------------------------------------

def _handle_pdf_report(
    user_query: str,
    metadata: dict,
    memory_context: str,
    domain: str = UNSCOPED,
) -> tuple[str, dict]:
    r"""Protected text -> typed facts -> SafeEvidenceQuery -> SafeSynthesisContext.

    The shape of this function is the M-1 migration. It used to be:

        extract PDF -> scrub -> send the scrubbed note to a model three times

    and the scrubbed note WAS the payload — for the summary, for the structured
    extraction, and for the final synthesis prompt. Under the approved policy a
    scrubbed free-text report is not a payload any external model may receive,
    so the note now stops here. What crosses the boundary is a typed projection
    the Safe Handoff Compiler built field by field, and if it cannot build one
    the request is refused with the fields that would resolve it.
    """
    protected = _protected_report(metadata)
    if protected is None:
        return (
            "Could not extract text from the provided PDF. "
            "Please ensure the file is a readable PDF.",
            {"mode": "pdf_report", "error": "pdf_extraction_failed"},
        )
    report_text = protected.text

    # The safe projections. `HandoffRefused` is a deliberate outcome, not a
    # failure: it means no payload could be built that both excludes the
    # identifiers and carries enough of the case to answer, and the caller is
    # told which structured fields would resolve that.
    handoff = compile_handoff(
        report_text,
        question=user_query,
        structured=_structured_fields(metadata),
        provenance=("report",),
        # The boundary's OWN record of what it removed. The accounting reads
        # these rather than re-deriving them from the shape of what is left,
        # which is what let a clinician's `Pacing mode: [DDDR]` be accounted as
        # an identifier removal and a whole clinical line disappear with it.
        events=tuple(protected.events),
    )

    # Retrieval is seeded from the SAFE EVIDENCE QUERY, not from the first 500
    # characters of the note. The old seed was a slice of a patient document
    # sent to the vector store; this one is the concepts the case is about.
    retrieval_query = " ".join(
        [
            handoff.evidence_query.search_intent,
            *handoff.evidence_query.condition,
            *handoff.evidence_query.intervention,
            *handoff.evidence_query.findings,
        ]
    ).strip()
    # D-03: an outage is a refusal in clinical_node, before the web search and the synthesis below.
    ranked_chunks = retrieve(retrieval_query, domain=domain)

    web_results = _web_search_clinical(
        " ".join(
            [
                *handoff.evidence_query.condition[:2],
                *handoff.evidence_query.intervention[:2],
                "clinical guidelines",
            ]
        ).strip()
        or "Alzheimer disease clinical guidelines"
    )

    bundle = build_bundle(retrieval_query, ranked_chunks, web=web_results)
    evidence = _public_evidence(bundle)
    system_prompt = build_system_prompt(_clinical_system(), memory_context)
    response = _synthesise(system_prompt, handoff.synthesis_context, evidence)

    top_score = ranked_chunks[0].score if ranked_chunks else 0.0
    sources = [
        {"source": c.metadata.get("source", ""), "chunk_id": c.metadata.get("chunk_id", ""),
         "doc_id": c.metadata.get("title", c.metadata.get("source", "")),
         "score": round(c.score, 4), "snippet": _cited_text(bundle, c)}
        for c in ranked_chunks
        if str(c.metadata.get("chunk_id") or "") in papers_read(bundle)
    ]
    return response, {
        "mode": "pdf_report",
        # The safe projection's own fields, never the note. This dictionary is
        # echoed into the response metadata, cached in Redis and written to a
        # trace, so what goes in it is an egress decision like any other.
        "safe_case_fields": sorted(handoff.evidence_query.provenance),
        # This was `round(handoff.facts.coverage(), 3)` against a `coverage()`
        # that returned a hardcoded 1.0, so the field asserted to the caller -
        # and to the Redis cache and the trace - that nothing had been lost, in
        # exactly the requests where everything had (A-1). The system did not
        # merely fail to detect the loss; it published a measurement denying it.
        #
        # It then became a real measurement with the residue reported BESIDE it,
        # as a list of the actual unparsed lines - which put a personal name and
        # a contact extension into this dictionary, and therefore into the
        # response, the Redis cache and the trace (AR17-2). This dictionary is
        # an egress surface and what goes in it is an egress decision.
        #
        # So what travels is the ACCOUNT: how many segments were carried, how
        # many were not, whether the projection is complete, and which SOURCE
        # LINE NUMBERS to look at. A line number says where to look, not what is
        # there. The residue itself stays on `handoff.facts.accounting`, which
        # never leaves the process.
        "clinical_coverage": round(_completeness(handoff).coverage(), 3),
        "clinical_projection_complete": _completeness(handoff).complete,
        "clinical_segments_carried": _completeness(handoff).carried,
        "clinical_segments_not_carried": _completeness(handoff).unresolved,
        "clinical_lines_not_carried": list(_completeness(handoff).unresolved_lines),
        "sources": sources,
        "chunks_retrieved": len(ranked_chunks),
        "top_rag_score": round(top_score, 4),
        "rag_sufficient": _rag_is_sufficient(ranked_chunks),
        "score_scorer": getattr(ranked_chunks[0], "scorer", "") if ranked_chunks else "",
        "report_length": len(report_text),
        "_ranked_chunks": ranked_chunks,  # carries the tier (D-03 HA); `clinical_node` reads it
        "_bundle": bundle,
    }


def _extract_pdf_text(metadata: dict) -> str:
    """Extract text from PDF in metadata (base64 or file path), size-capped.

    Two caps, both before any expensive work, both refusing rather than
    truncating. A 194 KB request extracted to 520,318 characters and held one of
    eight worker threads for 34 seconds inside `find_ambiguities` and
    `scrub_pii`, and doubling the page count roughly quadrupled the cost;
    `ChatRequest.query` was capped at 8,000 characters while `metadata` was an
    unvalidated dict, so the cap was on the one channel that did not need it.

    The remaining quadratic in `layout._pair_by_type` is deferred. The cap is
    what makes deferring it safe, which is why the review called it the minimum
    viable fix and why it is Phase 1 scope while the rewrite is not.
    """
    try:
        from pypdf import PdfReader
        import io
    except ImportError:
        logger.error("pypdf not installed. Run: pip install pypdf")
        return ""

    try:
        if metadata.get("report_b64"):
            pdf_bytes = base64.b64decode(metadata["report_b64"])
            limits.check(
                "the decoded report",
                len(pdf_bytes),
                limits.MAX_DECODED_ATTACHMENT_BYTES,
            )
            reader = PdfReader(io.BytesIO(pdf_bytes))
        elif metadata.get("report_path"):
            reader = PdfReader(metadata["report_path"])
        else:
            return ""

        pages: list[str] = []
        extracted = 0
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(text)
                    extracted += len(text)
                    # Checked per page rather than once at the end, so an
                    # oversized document costs the pages read so far and not the
                    # whole extraction.
                    limits.check(
                        "the extracted report text",
                        extracted,
                        limits.MAX_EXTRACTED_TEXT_CHARS,
                        "characters",
                    )
            except limits.InputTooLarge:
                raise
            except Exception:  # noqa: BLE001
                continue
        return "\n\n".join(pages)
    except limits.InputTooLarge:
        # A refusal, not a failure. It must reach the route, which turns it into
        # a 413 telling the caller what to do; swallowing it here would answer
        # the request from an empty report and say nothing about why.
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("PDF extraction failed: %s", exc)
        return ""


def _completeness(handoff: SafeHandoff) -> CompletenessReport:
    """The content-free account. The only thing about the loss that may travel."""
    return handoff.facts.completeness()


def _protected_report(metadata: dict) -> SafeDerivedText | None:
    """The report, de-identified exactly once, recorded against this request.

    Returns None when there was no readable report. Raises `AmbiguousDocument`
    when the patient header cannot be resolved — the upload path refuses rather
    than guessing, because the document is processed unseen and a wrong guess is
    silent either way it goes wrong.

    The caller's structured patient fields go in FIRST, by exact match. That is
    the remedy the refusal itself names, and it is what makes the 422 an
    actionable request: a header the caller has already stated needs no boundary
    to be established, so the same document processes correctly once the fields
    are supplied.
    """
    raw = _extract_pdf_text(metadata)
    if not raw:
        return None
    return protect_channel(
        raw,
        InputChannel.REPORT,
        refuse_ambiguity=True,
        structured=_structured_fields(metadata),
    )


#: Metadata keys carrying caller-supplied structured patient fields.
#:
#: This is the pathway a refusal points at. A caller told "send the patient
#: identifiers as structured metadata fields" needs somewhere to send them, and
#: without this key the advice was unactionable.
_STRUCTURED_KEY = "patient_fields"


def _structured_fields(metadata: dict) -> dict[str, str]:
    """The caller's structured patient fields, if any, as strings."""
    fields = metadata.get(_STRUCTURED_KEY)
    if not isinstance(fields, dict):
        return {}
    return {str(k): str(v) for k, v in fields.items() if v is not None}


def _public_evidence(bundle: list[Evidence]) -> list[PublicEvidence]:
    """The evidence bundle as the trust class it is.

    Registered with this request's protection as it is built, so the egress
    assertion masks it out before looking for identifiers. A memory clinic's
    corpus says `Parkinson` on almost every page, and refusing an answer because
    the evidence mentions Parkinson's disease while the patient is also called
    Parkinson would be a false refusal on the clinical path — a patient-safety
    cost paid for no privacy gain.

    Only what is sent is registered: the passages, and the titles that label
    them in the checkers' copy. EM-1 still decides which of those may mask.
    """
    protection = current_protection()
    evidence: list[PublicEvidence] = []
    for item in bundle:
        evidence.append(PublicEvidence(
            evidence_id=item.evidence_id, text=item.text, source_id=item.source_id,
            title=f"External source: {item.title}" if item.trust_tier == EXTERNAL else item.title,
        ))
        if protection is not None:
            protection.register_evidence(item.text)
            protection.register_evidence(item.title)
    return evidence


def _synthesise(
    system_prompt: str,
    context: SafeSynthesisContext,
    evidence: list[PublicEvidence],
) -> str:
    """External clinical synthesis, from the typed projection only."""
    try:
        return gateway.synthesise_clinical(
            system_prompt=system_prompt,
            context=context,
            evidence=evidence,
            max_tokens=_SYNTHESIS_MAX_TOKENS,
        ).text.strip()
    except Exception as exc:
        logger.error("Clinical synthesis failed: %s", exc)
        return f"Response generation failed: {exc}"


# ---------------------------------------------------------------------------
# `_summarize_report` and `_extract_structured_fields` are GONE, not moved.
#
# Both sent the de-identified report text to an external `CLINICAL_SYNTHESIS`
# model — one to summarise it, one to ask it for JSON. The approved M-1 policy
# names "raw/scrubbed free-text clinical reports" among the payloads no external
# model may receive, so migrating only the FINAL synthesis call would have left
# the whole document leaving the process one call earlier, twice.
#
# The extraction they performed still happens; it happens in-process, in
# `mao.trust.handoff.extract`, where sending the document nowhere is the whole
# point. That extractor is deliberately conservative: it carries what has a
# shape and REPORTS what it could not carry, and the compiler refuses rather
# than letting an answer be built on a minority of a clinical document.
#
# The summary is not replaced. It existed to compress the report for a prompt
# that no longer receives the report — `SafeSynthesisContext` is already the
# minimum-necessary projection, so summarising it would be compressing a
# compression, and the thing lost would be clinical detail.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Mode 3 — Text question only
# ---------------------------------------------------------------------------

def _handle_text_question(
    user_query: str,
    memory_context: str,
    domain: str = UNSCOPED,
) -> tuple[str, dict]:
    """GraphRAG retrieval + synthesis with clinical framing."""
    # D-03: an outage is a refusal in clinical_node, before the synthesis below.
    ranked_chunks = retrieve(user_query, domain=domain)

    bundle = build_bundle(user_query, ranked_chunks)
    research_block = render_bundle(bundle) or "No relevant research found in knowledge base."

    system_prompt = build_system_prompt(_clinical_system(), memory_context)
    user_prompt = (
        f"## Relevant Research\n{research_block}\n\n"
        f"User question: {user_query}\n\n"
        "Provide a clear, evidence-based answer citing the research sources above."
    )
    response = _call_llm(system_prompt, user_prompt)

    top_score = ranked_chunks[0].score if ranked_chunks else 0.0
    sources = [
        {"source": c.metadata.get("source", ""), "chunk_id": c.metadata.get("chunk_id", ""),
         "doc_id": c.metadata.get("title", c.metadata.get("source", "")),
         "score": round(c.score, 4), "snippet": _cited_text(bundle, c)}
        for c in ranked_chunks
        if str(c.metadata.get("chunk_id") or "") in papers_read(bundle)
    ]
    return response, {
        "mode": "text_question",
        "sources": sources,
        "chunks_retrieved": len(ranked_chunks),
        "top_rag_score": round(top_score, 4),
        "rag_sufficient": _rag_is_sufficient(ranked_chunks),
        "score_scorer": getattr(ranked_chunks[0], "scorer", "") if ranked_chunks else "",
        "_ranked_chunks": ranked_chunks,  # carries the tier (D-03 HA); `clinical_node` reads it
        "_bundle": bundle,
    }


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _cited_text(bundle: list[Evidence], chunk) -> str:
    """What this answer read from one paper, for the source list. Empty when it read nothing of it."""
    chunk_id = chunk.metadata.get("chunk_id", "")
    return " [...] ".join(
        e.text for e in bundle if e.trust_tier == CORPUS and e.metadata.get("chunk_id", "") == chunk_id
    )[:300]


def _web_search_clinical(query: str) -> list[dict]:
    """Web search for clinical evidence — uses multi-provider fallback chain."""
    from mao.safety.public_notice import on_public_space

    if on_public_space():
        # The public demo answers from the library only (owner, 2026-12-13).
        return []
    from mao.core.web_search import web_search

    return web_search(query, num_results=4) or []


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    """Synthesis for the paths whose payload is a de-identified QUESTION.

    The MODEL role stays `CLINICAL_SYNTHESIS` — that is a statement about which
    model is capable of the reasoning. The EGRESS purpose is
    `GENERAL_SYNTHESIS`, which is a statement about what is being sent, and the
    two are deliberately separate: the payload here is the caller's own question
    after the protected boundary, plus public evidence, and neither is a patient
    document.

    The report path does not come through here. It carries a patient document,
    so it goes through `gateway.synthesise_clinical` with a typed projection,
    and `complete()` refuses `CLINICAL_SYNTHESIS` outright so the two cannot be
    confused by a later edit.
    """
    try:
        return gateway.complete(
            role=ModelRole.CLINICAL_SYNTHESIS,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            purpose=EgressPurpose.GENERAL_SYNTHESIS,
            trust_class=TrustClass.SAFE_DERIVED_TEXT,
            temperature=0.1,
            max_tokens=_SYNTHESIS_MAX_TOKENS,
        ).text.strip()
    except Exception as exc:
        logger.error("Clinical LLM call failed: %s", exc)
        return f"Response generation failed: {exc}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    from mao.core.state import make_initial_state
    state = make_initial_state(
        "My patient has LMCI. What treatment options exist?",
        "user-test",
    )
    state = clinical_node(state)
    print(state["response"][:500])
    print("\nAgent:", state["agent_used"])
    print("Mode:", state["metadata"].get("mode"))
    print("Chunks:", state["metadata"].get("chunks_retrieved"))

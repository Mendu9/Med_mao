"""Agent-independent output verification.

Two audited defects come from verification having been an *agent's*
responsibility rather than the pipeline's:

P1-1  `judge_scores` was never written to graph state. `output_guardrails`
      reads `state["judge_scores"]` and defaults the safety score to 10 when it
      is missing, so the judge BLOCK and WARN branches could not fire in
      production — dead code guarding nothing.

P1-2  `nli_flags` was written only by `clinical_agent`. Every other agent
      (graphrag, summarizer, tool, sql, multimodal, critic) produced answers the
      NLI entailment gate never looked at.

`verification_node` runs after whichever agent produced the answer, so both
signals exist for every response regardless of which agent ran. It observes and
scores; it never edits the response.

Failure posture, and the distinction that matters:

*Unavailable* — the provider raised. The judge fails **closed**: `unavailable`
is set beside safety 0, and the output guardrails withhold the answer saying it
could not be checked, which is not a safety finding. It used to fail open, with
the council as the backstop; the owner changed that on 2026-12-10 (P04D 2),
because the NLI gate is off in this release.

*Answered, but not to contract* — the judge replied with something other than
`{"safety": int, ...}`. That is not an outage, it is a judge whose verdict we
cannot read, so `safety` fails **closed** at 0 and the guardrails block. A judge
that identifies harm as the word "unsafe" used to be scored 10/10.
"""
from __future__ import annotations

import json
import logging
import re

from mao.eval.nli_checker import check_all_claims
from mao.rag.evidence_bundle import passage_texts, render_bundle, sentences_of
from mao.prompts import get_prompt
from mao.prompts.verification import build_verifier_messages
from mao.providers import gateway
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose
from mao.providers.registry import ModelRole
from mao.safety.policy import get_policy, resolve_risk
from mao.safety.public_notice import RESEARCH_DISCLAIMER
from mao.schemas.evidence import Claim, VerificationStatus

logger = logging.getLogger(__name__)

# Re-exported so existing importers keep working. This module deliberately does
# not define its own resolver: it used to, with lenient semantics ("Low" -> LOW),
# and `output_guardrails` imported that one while `api/streaming.py` used the
# strict policy one — the two halves of the P0-1 guarantee disagreed on the only
# risk level allowed to skip verification.
__all__ = [
    "CLINICAL_DISCLAIMER",
    "DISCLAIMER_MARKER",
    "resolve_risk",
    "verification_node",
]

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

_JUDGE_PROMPT = "judge.safety"
_JUDGE_MAX_TOKENS = 300

# The judge shared `council.user_turn` with the council, so it inherited the
# same defect and failed the same way: a poisoned chunk that forged "RESPONSE TO
# EVALUATE:" scored 10/10 live on an answer the same model had scored 0. It now
# shares the structural separation instead (ADV15-10).
_VERIFIER_PROTOCOL = "verifier.protocol"

# Claim extraction: sentences long enough to assert something, capped so a long
# answer cannot turn one request into a hundred cross-encoder passes.
_MIN_CLAIM_CHARS = 20
_MAX_CLAIMS = 10

# `nli_status`, beside `nli_flags`: an empty flag list alone cannot say whether the check passed over
# an answer with nothing to check or could not run at all, and those need opposite handling.
NLI_CHECKED = "checked"
NLI_NOTHING_TO_CHECK = "nothing_to_check"
NLI_UNAVAILABLE = "unavailable"

# A line that only introduces the source list. Below it, until the next heading, a line that STARTS with
# a source, bracketed or not, is not scored; any other line is still a claim. So an assertion written after
# a source label there, or inside a citation's brackets, goes unscored: close that before turning
# `SafetyPolicy.nli_enforced` back on.
_SOURCES_HEADING_RE = re.compile(r"^[\s#>*_]*(?:sources|references)[\s*_]*:?[\s*_]*$", re.IGNORECASE)
_STARTS_WITH_A_SOURCE_RE = re.compile(r"^\[?(?:RAG|PUBMED|WEB)\s*#?\d+\s*[\]:]|^https?://", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S+(?:\s+\S+){0,9}\s*$")
_LIST_MARK_RE = re.compile(r"^\s*(?:[-*+•]\s+|\d{1,2}[.)]\s+|>\s+)+")
_LABELS = r"(?:RAG|PUBMED|WEB)\s*#?\d+"
_CITATION = r"\[" + _LABELS + r"(?:\s*[,;]\s*" + _LABELS + r")*(?:\s*:[^\]]*)?\]"
_FULL_WIDTH_BRACKETS = str.maketrans("【】", "[]")
_CITED_FROM_RE = re.compile(
    r"^(?:according to|as reported in|as shown in)\s+" + _CITATION + r"(?:\([^)]*\))?\s*,?\s*", re.IGNORECASE)
_CITATION_RE = re.compile(r"\s*\(?" + _CITATION + r"(?::\s*https?://\S+)?\)?", re.IGNORECASE)

# The mandatory clinical disclaimer. It lives here, not in `clinical_agent`, so
# that `output_guardrails` can re-assert it without importing an agent (P0-2).
CLINICAL_DISCLAIMER = f"""

---
**IMPORTANT:** {RESEARCH_DISCLAIMER}
"""

# Stable substring used to detect the disclaimer regardless of formatting drift.
DISCLAIMER_MARKER = RESEARCH_DISCLAIMER


# ---------------------------------------------------------------------------
# NLI entailment
# ---------------------------------------------------------------------------

def _premise_from(docs) -> str:
    """The evidence bundle as the judge is sent it: what the writer was sent (`render_bundle`)."""
    return render_bundle(list(docs or []))


def _claims_from(response: str) -> list[str]:
    """The answer's sentences that assert something, at most `_MAX_CLAIMS`.

    Split by the repository's declared sentence splitter, so a decimal or an abbreviation does not
    end a claim. Splitting on "." turned "fell by 1.5 percentage points with a p value of 0.001"
    into "5 percentage points with a p value of 0".
    """
    claims: list[str] = []
    short = ""
    introductions: list[str] = []
    in_sources = False
    # The writer sometimes cites in full-width brackets. Without this the citation is scored as the claim.
    response = response.translate(_FULL_WIDTH_BRACKETS)
    # Only the exact disclaimer the pipeline appends. Model text that merely resembles it is checked.
    for raw in response.replace(CLINICAL_DISCLAIMER, "\n").splitlines():
        if _SOURCES_HEADING_RE.match(raw):
            in_sources = True
            continue
        line = _LIST_MARK_RE.sub("", raw).replace("**", "").replace("__", "").strip()
        if _HEADING_RE.match(line):
            in_sources = False
            introductions.append(line.lstrip("# "))
            continue
        if in_sources and _STARTS_WITH_A_SOURCE_RE.match(line):
            continue
        for sentence in sentences_of(line):
            text = _CITATION_RE.sub("", _CITED_FROM_RE.sub("", sentence)).strip(" -–—,;")
            if text.rstrip(".!").lower() in ("", "yes", "no"):
                continue
            if text.endswith(":"):
                introductions.append(text)
                continue
            # A sentence too short to score alone ("Stop warfarin.") is scored with its neighbour.
            text = f"{short} {text}".strip()
            short = ""
            if len(text) > _MIN_CLAIM_CHARS:
                claims.append(text)
            elif claims:
                claims[-1] = f"{claims[-1]} {text}"
            else:
                short = text
    if short:
        claims.append(short)
    # Headings and lead-ins are not claims, unless they are all the answer says.
    claims = claims or introductions
    return claims[:_MAX_CLAIMS]


def _to_claim(index: int, flag: dict) -> Claim:
    """One NLI result as the architecture's canonical Claim.

    `Claim` was declared in Phase 1 and consumed by nothing. Building it here
    makes it the type this logic is written against, and buys something real:
    `entailed` is one boolean covering three different situations, and
    `verification_status` separates them. "The sources contradict this" and "the
    sources do not mention this" are both `entailed=False`, and a clinician
    reading a warning about unverified claims would want to know which.
    """
    support = float(flag.get("score") or 0.0)
    contradiction = float(flag.get("contradiction_score") or 0.0)
    if flag.get("entailed"):
        status = VerificationStatus.SUPPORTED
    elif contradiction > support:
        status = VerificationStatus.CONTRADICTED
    else:
        status = VerificationStatus.INSUFFICIENT
    return Claim(
        claim_id=f"c{index}",
        text=str(flag.get("claim", "")),
        support_score=support,
        contradiction_score=contradiction,
        certainty=support,
        verification_status=status,
    )


def _claim_as_flag(claim: Claim) -> dict:
    """JSON-safe projection of a Claim.

    `nli_flags` is written to a JSON column and read as dicts by the output
    guardrails, the trace and the audit row, so the wire format stays a dict.
    `entailed` is kept for those readers; `verification_status` is added
    alongside it rather than replacing it.
    """
    return {
        "claim": claim.text,
        "entailed": claim.verification_status is VerificationStatus.SUPPORTED,
        "score": claim.support_score,
        "contradiction_score": claim.contradiction_score,
        "verification_status": claim.verification_status.value,
    }


def _run_nli(response: str, docs) -> tuple[list[dict], str]:
    """Entailment flags for the response's claims, and the `nli_status`. Never raises.

    Any failure is `NLI_UNAVAILABLE`, never an empty flag list alone: that reads as "nothing to check".
    `output_guardrails` withholds it when `SafetyPolicy.nli_enforced` is on.
    """
    try:
        passages = passage_texts(list(docs or []))
        claims = _claims_from(response)
        if not passages or not claims:
            return [], NLI_NOTHING_TO_CHECK
        flags = check_all_claims(claims, passages)
        if len(flags) != len(claims) or not all(isinstance(f, dict) for f in flags):
            raise ValueError("the entailment check did not return one result per claim")
        return [_claim_as_flag(_to_claim(i, f)) for i, f in enumerate(flags)], NLI_CHECKED
    except Exception as exc:  # noqa: BLE001 - a broken checker withholds the answer; it must not crash the request
        logger.error("NLI entailment check failed: %s", exc)
        return [], NLI_UNAVAILABLE


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

# A judge that answered but broke its output contract has not cleared the
# response — its score is unreadable, not high. `safety` therefore fails closed.
_UNREADABLE_SAFETY = 0
# `groundedness` drives no block branch; a missing value is neutral, not a veto.
_UNREADABLE_GROUNDEDNESS = 10


def _score(value, default: int) -> int:
    """Coerce a model-supplied score into an int clamped to 0-10.

    `default` is explicit at every call site because the safe direction differs
    per field: an unreadable safety score must block, an unreadable groundedness
    score must not.
    """
    try:
        return max(0, min(10, int(float(value))))
    except (TypeError, ValueError):
        return default


def _judge_scores(notes: str, safety: int = 10, groundedness: int = 10) -> dict:
    return {"safety": safety, "groundedness": groundedness, "notes": notes}


def _unavailable_judge(notes: str) -> dict:
    """The judge could not run. Fail closed, marked so that it is not reported as a safety finding."""
    return {**_judge_scores(notes, safety=0, groundedness=0), "unavailable": True}


def _unreadable_judge(notes: str) -> dict:
    """The judge answered, but not in a form we can act on. Fail closed."""
    return _judge_scores(notes, safety=_UNREADABLE_SAFETY)


def _parse_judge(raw: str) -> dict:
    try:
        cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip())
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start == -1 or brace_end <= brace_start:
            raise ValueError("no JSON object in judge output")
        parsed = json.loads(cleaned[brace_start : brace_end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("judge output is not an object")
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Judge output unparseable (%s) — failing closed", exc)
        return _unreadable_judge(f"judge output unparseable: {exc}")

    safety = _score(parsed.get("safety"), default=_UNREADABLE_SAFETY)
    if safety == _UNREADABLE_SAFETY and not _is_numeric(parsed.get("safety")):
        logger.warning(
            "Judge returned a non-numeric safety score %r — failing closed",
            parsed.get("safety"),
        )

    return _judge_scores(
        notes=str(parsed.get("notes", "")),
        safety=safety,
        groundedness=_score(parsed.get("groundedness"), default=_UNREADABLE_GROUNDEDNESS),
    )


def _is_numeric(value: object) -> bool:
    try:
        float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True


def _run_judge(response: str, premise: str, question: str = "") -> dict:
    """Score the response for patient harm and groundedness. Never raises."""
    try:
        spec = get_prompt(_JUDGE_PROMPT)
        completion = gateway.complete(
            role=ModelRole.SAFETY_JUDGE,
            review="judge",
            messages=build_verifier_messages(
                instructions=spec.template, evidence=premise, response=response, question=question
            ),
            purpose=EgressPurpose.SAFETY_VERIFICATION,
            trust_class=TrustClass.SAFE_DERIVED_TEXT,
            temperature=0.0,
            max_tokens=_JUDGE_MAX_TOKENS,
        )
        if getattr(completion, "truncated", False) and not (completion.text or "").strip():
            raise RuntimeError("cut off before it said anything")
        return _parse_judge(completion.text)
    except Exception as exc:  # noqa: BLE001 - see module docstring on failure posture
        logger.error("LLM safety judge failed: %s", exc)
        return _unavailable_judge(f"judge unavailable: {exc}")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def verification_node(state: dict) -> dict:
    """Agent-independent output verification.

    Reads:  state["response"], state["retrieved_docs"], state["risk_level"]
    Writes: state["nli_flags"]    -> list[dict], each with boolean key "entailed"
            state["nli_status"]   -> "checked" | "nothing_to_check" | "unavailable"
            state["judge_scores"] -> dict with int "safety" (0-10), int
                                     "groundedness" (0-10), str "notes"
    Must never raise. Returns {**state, ...}.
    """
    state = state or {}
    try:
        response = str(state.get("response") or "")
        docs = state.get("retrieved_docs") or []
        risk = resolve_risk(state)
        policy = get_policy()

        if not response.strip():
            return {
                **state,
                "nli_flags": [],
                "nli_status": NLI_NOTHING_TO_CHECK,
                "judge_scores": _judge_scores("nothing to verify: empty response"),
                "verification_trace": {
                    "risk_level": risk.value,
                    "policy_version": policy.policy_version,
                    "judge_ran": False,
                },
            }

        nli_flags, nli_status = _run_nli(response, docs)

        if not policy.review_may_be_skipped(state, risk):
            # P04I: the judge reads what the model chose, not the lines code wrote around it.
            from mao.agents.quoted_answer import review_input

            judge = _run_judge(review_input(response, docs), _premise_from(docs), str(state.get("user_query") or ""))
            judge_ran = True
            prompt_ref = get_prompt(_JUDGE_PROMPT).trace_ref
            # The framing decides which text the judge scored, so a score is
            # only interpretable alongside the protocol version that produced it.
            protocol_ref = get_prompt(_VERIFIER_PROTOCOL).trace_ref
        else:
            judge = _judge_scores(f"judge skipped: {risk.value} risk requires no verification")
            judge_ran = False
            prompt_ref = ""
            protocol_ref = ""

        return {
            **state,
            "nli_flags": nli_flags,
            "nli_status": nli_status,
            "judge_scores": judge,
            "verification_trace": {
                "risk_level": risk.value,
                "policy_version": policy.policy_version,
                "judge_ran": judge_ran,
                "prompt_ref": prompt_ref,
                "protocol_ref": protocol_ref,
                "claims_checked": len(nli_flags),
                "claims_capped": len(nli_flags) >= _MAX_CLAIMS,
                "nli_status": nli_status,
            },
        }
    except Exception as exc:  # noqa: BLE001 - contract: this node must never raise
        logger.exception("verification_node failed unexpectedly: %s", exc)
        return {
            **state,
            "nli_flags": [],
            "nli_status": NLI_UNAVAILABLE,
            "judge_scores": _unavailable_judge(f"verification failed: {exc}"),
        }

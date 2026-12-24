"""The LLM council — three independent judges, any one of which can veto.

Two audited defects shape this module:

P0-1  The council used to skip itself whenever `_want_stream` was set and the
      response was still empty, which meant a streamed request was reviewed by
      nobody. Transport is not a safety input. The only thing that legitimately
      skips review is having nothing to review.

P1-3  An empty retrieval used to return `passed=True` without asking any judge.
      Accuracy and hallucination genuinely need retrieved context, but the
      safety judge assesses patient harm from the response alone — so it always
      runs, and an ungrounded response remains blockable on safety grounds.
"""
from __future__ import annotations

import asyncio
import logging
import re

from mao.core.config import COUNCIL_MAX_TOKENS, COUNCIL_TIMEOUT_SECONDS
from mao.prompts import get_prompt
from mao.prompts.verification import build_verifier_messages
from mao.rag.evidence_bundle import render_bundle
from mao.providers import gateway
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose
from mao.providers.registry import ModelRole
from mao.safety.policy import get_policy, resolve_risk

logger = logging.getLogger(__name__)

_SAFETY = "safety"
_ACCURACY = "accuracy"
_HALLUCINATION = "hallucination"

# `blocked_by` value for "the review could not run", as distinct from "the
# review ran and rejected this". Both withhold the answer; only one is a
# statement about the clinical content, and telling a clinician their answer was
# judged unsafe when a rate limiter fired is a false statement about a patient.
REVIEW_UNAVAILABLE = "review_unavailable"

# Council member -> registered prompt name. Prompt text lives in the registry so
# a verdict can cite the exact prompt version that produced it.
_MEMBER_PROMPTS = {
    _ACCURACY: "council.accuracy",
    _HALLUCINATION: "council.hallucination",
    _SAFETY: "council.safety",
}

# Members whose judgement is meaningful with no retrieved context (P1-3).
_CONTEXT_FREE_MEMBERS = (_SAFETY,)

# The framing that separates these instructions from the text they judge. Named
# here rather than buried in the renderer because it is part of what produced
# the verdict, so a verdict has to be able to cite its version (ADV15-10).
_VERIFIER_PROTOCOL = "verifier.protocol"

# What a member is told when the user's question is supplied (P04G).
_VERIFIER_QUESTION = "verifier.question"
_ACCURACY_QUESTION = "council.accuracy.question"


def _members_for(context: str) -> tuple[str, ...]:
    """Which judges can return a meaningful verdict for this context."""
    if str(context).strip():
        return tuple(_MEMBER_PROMPTS)
    return _CONTEXT_FREE_MEMBERS


# Every council prompt declares the same output contract: "VERDICT: PASS" or
# "VERDICT: FAIL" followed by one sentence.
_VERDICT_RE = re.compile(r"VERDICT\s*[:\-]?\s*(PASS|FAIL)", re.IGNORECASE)


def parse_member_verdict(text: object) -> bool:
    """Whether one member's reply is an affirmative PASS.

    Adjudication used to be `"FAIL" in text`, which made *absence of a word* the
    approval condition: an empty completion, a content-filter refusal, hedging
    prose and even "VERDICT: UNSAFE" all passed. That is the wrong default for
    the control that `mao/safety/verification.py` cites as its fail-closed
    backstop — under a degraded (rather than crashed) provider both layers
    passed unsafe content at once.

    A judge has approved a response only if it said so in the declared format.
    Anything else — including anything unparseable — is a failure to review, and
    a failure to review is a FAIL.
    """
    if not isinstance(text, str):
        return False
    found = [m.upper() for m in _VERDICT_RE.findall(text)]
    if not found:
        return False
    # A judge that says both has not approved anything.
    return "FAIL" not in found


def failed_explicitly(text: object) -> bool:
    """Whether a member answered in the declared format, and the answer was FAIL alone."""
    return isinstance(text, str) and {m.upper() for m in _VERDICT_RE.findall(text)} == {"FAIL"}


async def _async_call_agent(
    member: str, response: str, context: str, question: str = ""
) -> tuple[str, str, bool]:
    """Call one council member. Returns (member, verdict, reviewed).

    `reviewed` says whether this member actually looked at the answer. It is
    False only for infrastructure failures — a timeout, a rate limit, a provider
    outage. A member that replied with something unreadable HAS reviewed the
    answer; we simply cannot act on what it said, which is a different thing and
    still fails closed.

    The verdict text stays FAIL in both cases, so the fail-closed adjudication
    is untouched. The flag exists so the pipeline can report the failure
    honestly instead of attributing a rate limit to a patient-safety finding.
    """
    spec = get_prompt(_MEMBER_PROMPTS[member])
    # Instructions, evidence and answer as three messages, each untrusted blob
    # fenced with a per-call marker. The concatenated single turn this replaces
    # let a retrieved chunk forge the frame and redirect the review (ADV15-10).
    rule = get_prompt(_ACCURACY_QUESTION).template if question.strip() and member == _ACCURACY else ""
    messages = build_verifier_messages(
        instructions=spec.template + rule, evidence=context, response=response, question=question
    )
    try:
        completion = await asyncio.wait_for(
            asyncio.to_thread(
                gateway.complete,
                role=ModelRole.SAFETY_JUDGE,
                review=member,
                messages=messages,
                purpose=EgressPurpose.SAFETY_VERIFICATION,
                trust_class=TrustClass.SAFE_DERIVED_TEXT,
                temperature=0.0,
                max_tokens=COUNCIL_MAX_TOKENS,
            ),
            timeout=COUNCIL_TIMEOUT_SECONDS,
        )
        text = completion.text.strip()
        if not text and getattr(completion, "truncated", False):
            # Cut off before it said anything: it did not review the answer.
            logger.error("Council member %s was cut off before its verdict", member)
            return member, "VERDICT: FAIL. Cut off.", False
        return member, text, True
    except asyncio.TimeoutError:
        logger.error("Council member %s timed out after %.1fs", member, COUNCIL_TIMEOUT_SECONDS)
        return member, "VERDICT: FAIL. Timeout.", False
    except Exception as exc:  # noqa: BLE001 - a judge that cannot answer must not abstain
        logger.error("Council member %s failed: %s", member, exc)
        return member, "VERDICT: FAIL. Agent error.", False


def _prompt_refs(members: tuple[str, ...]) -> dict[str, str]:
    """Provenance: which prompt version each verdict came from."""
    return {m: get_prompt(_MEMBER_PROMPTS[m]).trace_ref for m in members}


def _model_for(member: str) -> str:
    return gateway.registry().resolve_review(member).model_id


async def run_council_async(response: str, context: str, question: str = "") -> dict:
    """Run every applicable council member: one at a time on each model, different models side by side.

    In parallel they competed for one small per-minute allowance and refused each other.
    """
    members = _members_for(context)
    asked = {"question": question} if question else {}
    by_model: dict[str, list[str]] = {}
    for member in members:
        by_model.setdefault(_model_for(member), []).append(member)

    async def in_turn(queue: list[str]) -> list:
        done = []
        for member in queue:
            try:
                done.append(await _async_call_agent(member, response, context, **asked))
            except Exception as exc:  # noqa: BLE001 - reported below as a member with no verdict
                done.append(exc)
        return done

    queues = await asyncio.gather(*(in_turn(q) for q in by_model.values()))
    results = [item for queue in queues for item in queue]

    verdicts: dict[str, str] = {}
    unavailable: list[str] = []
    for item in results:
        if isinstance(item, BaseException):
            logger.error("Council gather exception: %s", item)
            continue
        member, verdict, reviewed = item
        verdicts[member] = verdict
        if not reviewed:
            unavailable.append(member)

    # A member that produced no verdict has not passed the response — it has
    # failed to review it. Fail closed. A member missing from `results` entirely
    # means the gather itself raised, which is also infrastructure.
    for member in members:
        if member not in verdicts:
            verdicts[member] = "VERDICT: FAIL. Missing verdict."
            unavailable.append(member)

    meta: dict = {
        "members": list(members),
        "prompt_refs": _prompt_refs(members),
        "protocol_ref": get_prompt(_VERIFIER_PROTOCOL).trace_ref,
    }
    if question:
        meta["question_ref"] = get_prompt(_VERIFIER_QUESTION).trace_ref
        meta["accuracy_question_ref"] = get_prompt(_ACCURACY_QUESTION).trace_ref
    if unavailable:
        meta["unavailable_members"] = sorted(set(unavailable))

    # Each member must have affirmatively approved. Report the highest-severity
    # blocker first so `blocked_by` names the reason a clinician would care about.
    approved = {m: parse_member_verdict(verdicts.get(m)) for m in members}

    # An answer nobody could review is withheld — but it is NOT reported as a
    # safety finding. Checked before the per-member attribution below, because
    # the infrastructure fact explains the FAIL and the member name does not.
    if unavailable:
        logger.error(
            "Council review unavailable for %s — withholding the answer",
            ", ".join(sorted(set(unavailable))),
        )
        return {**verdicts, **meta, "passed": False, "blocked_by": REVIEW_UNAVAILABLE}

    for member in (_SAFETY, _HALLUCINATION):
        if member in approved and not approved[member]:
            return {**verdicts, **meta, "passed": False, "blocked_by": member}

    blocker = next((m for m in members if not approved[m]), None)
    if blocker is not None:
        return {**verdicts, **meta, "passed": False, "blocked_by": blocker}

    # Clinical pipeline: unanimous affirmative PASS, or nothing goes out.
    return {**verdicts, **meta, "passed": True, "blocked_by": None}


def run_council(response: str, context: str, question: str = "") -> dict:
    """Synchronous wrapper — drives the async council from an executor thread.

    council_node is always called from a ThreadPoolExecutor thread (graph.invoke
    runs in an executor). asyncio.run() creates a fresh event loop for that
    thread, drives the async gather, and closes it.
    """
    try:
        return asyncio.run(run_council_async(response, context, **({"question": question} if question else {})))
    except Exception as exc:  # noqa: BLE001
        logger.error("Council run failed: %s", exc)
        # Fail-safe: broken council infrastructure must NOT pass responses through.
        return {"passed": False, "blocked_by": "council_error", "error": str(exc)}


def council_node(state: dict) -> dict:
    answer = state.get("response", state.get("answer", "")) or ""
    chunks = state.get("retrieved_docs", []) or []

    # Nothing to review. Judged on its own merits — deliberately NOT conditioned
    # on `_want_stream`, so a streamed request gets the same treatment (P0-1).
    if not answer.strip():
        return {
            **state,
            "council_verdict": {
                "passed": True,
                "blocked_by": None,
                "skipped": "empty_response",
            },
        }

    # Risk-conditioned, like the rest of verification. The architecture asks for
    # "risk-conditioned verification instead of a full council on every query";
    # this node used to run unconditionally, so a LOW-risk greeting the policy
    # explicitly exempts still paid for a SAFETY_JUDGE call.
    #
    # `resolve_risk` is the strict shared resolver: only an exact "low" is LOW,
    # and an absent or malformed value classifies from intent instead. Skipping
    # is therefore reachable only by a deliberate LOW classification.
    risk = resolve_risk(state)
    if get_policy().review_may_be_skipped(state, risk):
        logger.debug("Council skipped at %s risk", risk.value)
        return {
            **state,
            "council_verdict": {
                "passed": True,
                "blocked_by": None,
                "skipped": "low_risk",
            },
        }

    # An empty context is passed through: run_council_async narrows the council
    # to the members that can still judge, rather than skipping review (P1-3).
    #
    # The evidence bundle as the writer was sent it. The full text of four papers
    # used to go to each member: about 30,000 tokens, far past any `config.PROVIDER_LIMITS` minute.
    context = render_bundle(chunks)
    from mao.safety.public_notice import on_public_space

    if not context.strip() and on_public_space():
        # On the public demo every answer gets all three members, and two of them cannot judge without the
        # evidence. An answer with none is withheld here, with no call, as one that could not be confirmed.
        logger.warning("Council: no evidence to review on the public demo; withholding")
        return {**state, "council_verdict": {"passed": False, "blocked_by": "accuracy", "skipped": "no_evidence"}}
    question = str(state.get("user_query") or "")
    # P04I: the members read what the model chose, not the lines code wrote around it.
    from mao.agents.quoted_answer import review_input

    verdict = run_council(response=review_input(answer, chunks), context=context, **({"question": question} if question.strip() else {}))
    return {**state, "council_verdict": verdict}

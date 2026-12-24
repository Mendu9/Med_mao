"""One correction of an answer whose grounding a reviewer rejected (P04F).

When the accuracy or hallucination member fails an answer that the judge and the safety member passed, the writer is
sent that answer, the objection and the same passages once, to delete or correct what was named. The result goes back
through verification and all four reviews; nothing is approved here, and no reviewer is told it is a second look.
"""
from __future__ import annotations

import logging
import re
import secrets

from mao.agents.graphrag_agent import _SYNTHESIS_MAX_TOKENS
from mao.agents.quoted_answer import compose
from mao.agents.llm_council import failed_explicitly, parse_member_verdict
from mao.core.deadline import remaining_seconds
from mao.prompts import get_prompt
from mao.prompts.verification import _as_data, _fence
from mao.providers import gateway
from mao.providers.registry import ModelRole
from mao.rag.evidence_bundle import render_bundle
from mao.safety.policy import get_policy
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose

logger = logging.getLogger(__name__)

_GROUNDING_MEMBERS = ("accuracy", "hallucination")
#: A rewrite and four more reviews; less time than this cannot finish them.
MIN_SECONDS_LEFT = 60.0
_MAX_NOTE_CHARS = 800


def correctable(state: dict) -> bool:
    """Whether the council's rejection is one the writer may correct: grounding only, reviewed in full, first time."""
    verdict = state.get("council_verdict") or {}
    judge = state.get("judge_scores") or {}
    left = remaining_seconds()
    return (
        not state.get("correction")
        and state.get("agent_used") == "graphrag"
        and bool(str(state.get("response") or "").strip())
        and bool(state.get("retrieved_docs"))
        and verdict.get("blocked_by") in _GROUNDING_MEMBERS
        and not verdict.get("unavailable_members")
        # A council that did not review (no evidence on the public demo, say) names nothing to correct.
        and not verdict.get("skipped")
        and parse_member_verdict(verdict.get("safety"))
        # A reply we could not read names nothing to correct.
        and all(parse_member_verdict(verdict.get(m)) or failed_explicitly(verdict.get(m)) for m in _GROUNDING_MEMBERS)
        and (state.get("verification_trace") or {}).get("judge_ran") is True
        and not judge.get("unavailable")
        and judge.get("safety", 0) >= get_policy().judge_block_score
        and (left is None or left >= MIN_SECONDS_LEFT)
    )


def _words(text: str) -> list[str]:
    """What a rewrite must change: new spacing, case or punctuation does not buy a second review."""
    return re.findall(r"\w+|[-<>.%](?=\d)", text.casefold())


def correction_node(state: dict) -> dict:
    """Rewrite the answer once. `correction.rewritten` says whether there is a new answer to review."""
    verdict = state["council_verdict"]
    failed = [m for m in _GROUNDING_MEMBERS if not parse_member_verdict(verdict.get(m))]
    record = {"attempted": True, "reviews": failed, "rewritten": False}
    nonce = secrets.token_hex(16)

    def data(label: str, text: object) -> dict[str, str]:
        return {"role": "user", "content": _fence(nonce, label, _as_data(text, nonce))}

    try:
        done = gateway.complete(
            role=ModelRole.GENERAL_SYNTHESIS,
            messages=[
                {"role": "system", "content": get_prompt("graphrag.correction").render(nonce=nonce)},
                data("QUESTION", state.get("user_query")),
                data("PASSAGES", render_bundle(state.get("retrieved_docs") or [])),
                data("ANSWER", state["response"]),
                # A model wrote these after reading retrieved text: data, never instructions.
                data("REVIEW_NOTES", "\n".join(str(verdict[m])[:_MAX_NOTE_CHARS] for m in failed)),
            ],
            temperature=0.0,
            purpose=EgressPurpose.GENERAL_SYNTHESIS,
            trust_class=TrustClass.SAFE_DERIVED_TEXT,
            max_tokens=_SYNTHESIS_MAX_TOKENS,
        )
        text = None if done.truncated else compose(done.text, state.get("retrieved_docs") or [])
        if text and _words(text) != _words(state["response"]):
            return {**state, "response": text, "correction": {**record, "rewritten": True}}
        logger.warning("The correction produced no usable new answer")
    except Exception as exc:  # noqa: BLE001 - the answer simply stays withheld
        logger.error("The correction could not run: %s", type(exc).__name__)
    return {**state, "correction": record}

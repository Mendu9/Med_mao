"""Assigns a biomedical domain, used downstream to scope retrieval."""
from __future__ import annotations

import logging

from pydantic import BaseModel, field_validator

from mao.domains import DOMAIN_LABELS, UNSCOPED
from mao.prompts import get_prompt
from mao.providers.structured import StructuredRefused, complete_validated
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose
from mao.providers.registry import ModelRole

logger = logging.getLogger(__name__)

# R5. Derived, not spelled. This used to be the literal
# `{"alzheimer", "stroke", "general"}`, which shared exactly one member with the
# tags the corpus actually carries — so the ×1.2 domain boost was inert on the
# default path and nothing said so. The labels, the prompt that asks the model
# for them, the corpus categories and both ingesters now all read
# `mao/domains.py`. See that module for why the corpus's spellings won.
_VALID_DOMAINS = DOMAIN_LABELS

# Budget for the one-word domain label. Named rather than inline so the live
# call-site probe can assert against the value this module actually uses — an
# `inspect.getsource` check for the string "max_tokens=5" passed at 6 and could
# not see the bound model at all.
#
# Not 5: a model that emits any preamble returns an empty string at that budget,
# and every query then silently classifies as "general". The model's analysis
# channel is paid for separately by the gateway, from the record's declared
# reasoning overhead.
_DOMAIN_MAX_TOKENS = 32


# WHY THERE IS A MODEL CALL HERE AT ALL — decided, with a destination.
#
# The P2-0 audit proposed retiring this per-query call on the ground that it
# "produces a label that cannot boost". That was true and is no longer: it was a
# statement about R5, not about the router, and unifying the vocabulary above
# discharges it. Retiring the call now would be fixing a symptom whose cause has
# just been removed.
#
# It also is not this wave's decision to take. `classifier_node` is wired into
# the request graph (`mao/graph.py`), `tests/providers/test_live_call_sites.py`
# pins this module's real token budget against a live model, and retiring the
# call is a product-behaviour change on the request path — which Wave 3, a
# reconciliation wave, has no mandate for.
#
# `00_RULES.md`: "Do not optimize an architecture component before measuring
# whether it should exist." Measuring this router — is a model call worth its
# latency and tokens against a deterministic classifier, on the unified
# vocabulary — is P2-13, which the plan assigns to Wave 7-10 D2, the wave where a
# second SDK actually arrives and there is something to measure against.
#
# So: the call survives Wave 3. If you are here to remove it, P2-13 is the place.
class _DomainReply(BaseModel):
    """The one-field reply: a label the vocabulary declares, lower-cased and stripped as it always was."""

    label: str

    @field_validator("label")
    @classmethod
    def _declared(cls, value: str) -> str:
        label = value.strip().lower()
        if label not in _VALID_DOMAINS:
            raise ValueError("not a declared domain label")
        return label


def _llm_classify(query: str) -> str:
    """The model's label for *query*; raises `StructuredRefused` if it never names a declared one."""
    reply = complete_validated(
        schema=_DomainReply,
        role=ModelRole.EXTRACTION_FAST,
        messages=[
            {"role": "system", "content": get_prompt("domain.classify").template},
            {"role": "user", "content": query},
        ],
        purpose=EgressPurpose.ROUTING,
        trust_class=TrustClass.SAFE_DERIVED_TEXT,
        max_tokens=_DOMAIN_MAX_TOKENS,
        temperature=0.0,
    )
    assert isinstance(reply, _DomainReply)
    return reply.label


def classify_domain(query: str) -> str:
    """The declared domain of this query, or `UNSCOPED` if the model did not
    name one.

    The fallback is `UNSCOPED` and not a domain. It used to be `"general"`,
    which meant a model that emitted nothing usable was indistinguishable from
    one that confidently said "this is a general-health question" — and since
    `general` matched no corpus tag, neither of them could boost. Separating the
    two is what lets `general_health` become a real boostable domain while "we
    could not tell" stays a declared no-op.
    """
    try:
        label = _llm_classify(query)
    except StructuredRefused:
        return UNSCOPED
    return label if label in _VALID_DOMAINS else UNSCOPED


def classifier_node(state: dict) -> dict:
    query = state.get("pii_scrubbed_query") or state.get("user_query", "")
    domain = classify_domain(query)
    return {**state, "domain": domain}

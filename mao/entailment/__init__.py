"""Citation entailment (P07 Task 3). Used by the claims and the gate of the case-to-evidence slice (S5); the public demo does not reach it.

**It does not judge context. The caller owns the choice of span.** ``entails`` asks whether the span states the claim,
so a whole quoted sentence is ENTAILED even when a neighbouring sentence retracts or limits it: "The study was done in
mice. Drug X reduces mortality." entails "Drug X reduces mortality." (controller ruling R3-10). Some neighbouring
denials are recognised, and none can be relied on. Slice metric M2 is what measures this risk.

**Gate on the verdict only.** The score is not a probability of support.

``entails(claim, evidence_span)`` uses the deterministic lexical baseline. The NLI adapter is in
:mod:`mao.entailment.nli` and is never registered implicitly, so no caller depends on a local model unawares.
"""
from mao.entailment.base import (
    Entailer,
    EntailerUnavailable,
    EntailmentResult,
    TextTooLong,
    Verdict,
    available_methods,
    entails,
    ready,
    register,
    unregister,
)
from mao.entailment.lexical import LexicalEntailer

register(LexicalEntailer())

__all__ = ["Entailer", "EntailerUnavailable", "EntailmentResult", "LexicalEntailer", "TextTooLong", "Verdict",
           "available_methods", "entails", "ready", "register", "unregister"]

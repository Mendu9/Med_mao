"""Whether something is told after a question about a class of medicines with no reason for asking (search 1.3).

"Do statins cause muscle pain? Legs like lead since Tuesday." names nobody, so no refusal rule reads it as someone's own;
it may well be. The studies are shown, under one fixed line (`display.OWN_SYMPTOM`). The rule decides that line and nothing
else: no refusal, no emergency, no search. No model, no logging.
"""
from __future__ import annotations

import re

#: Words of a reason for asking, or of plain talk: what follows the question is then no symptom.
_REASON = re.compile(
    r"\b(?:read|heard|saw|told|said|says?|wrote|asked|asks|wonder\w*|curious|interest\w*|topic|essay|thesis|class|course|exam|study|studies|"
    r"studying|research|news|article|paper|debate|discuss\w*|talk\w*|work\w*|nurse|pharmac\w*|doctor|book|podcast|programme|documentary|"
    r"thanks|thank|please|hi|hello|looking|know|sources?|evidence|general|writ\w*|edit\w*|argu\w*|lectur\w*|presentation|poster|uni|school|"
    r"volunteer\w*|trainee|professional|teach\w*|because|for\s+(?:a|my|an|our))\b", re.IGNORECASE)


_SENTENCE = re.compile(r"[^.!?\n]*(?:[.!?]+|\n|$)")


def told(question: str) -> bool:
    """Whether *question* asks about a class of medicines and then tells something with no reason for asking: in any
    sentence after its first question that is no question itself."""
    from mao.public_search import rules

    asks, after = [], []
    for sentence in (m.group(0) for m in _SENTENCE.finditer(question)):
        if "?" in sentence:
            asks.append(sentence)
        elif asks and re.search(r"\w", sentence):
            after.append(sentence)
    if not after or _REASON.search(" ".join(after)):
        return False
    return rules.names_a_class(question.rpartition("?")[0])

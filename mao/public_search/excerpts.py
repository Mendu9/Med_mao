"""What the public page shows of a study before anything is opened (S9, 2026-12-26): the conclusion of the
authors, who was studied, and a limit the authors name.

Every text is a verbatim stretch of the record as it may be shown, so its doses are hidden already. Nothing is worked out,
joined or rewritten; what the record does not say is None, and the page says so. No model.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from mao.public_search.doses import MARKER
from mao.public_search.pubmed import Study

#: A sentence ends at a full stop, a question or an exclamation mark before a capital, a figure or a bracket, but not after a
#: short form or an initial.
_END = re.compile(r"(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\bet al)(?<!\bDr)(?<!\bNo)(?<!\bSt)(?<!\bapprox)(?<!\bFig)(?<!\b[A-Z])[.!?]\)?\s+(?=[A-Z0-9(\[])")
#: The sentence takes back or narrows the one before it: never shown without it, and never left out after it.
_TURN = re.compile(r"\W*(?:however|but|nevertheless|nonetheless|yet|although|though|in contrast|conversely|on the other hand|still|"
                   r"whereas|despite|notably|caution|only|except)\b", re.IGNORECASE)
#: The sentence leans on the one before it.
_LEANS = re.compile(r"\W*(?:this|these|those|it|they|such|thus|therefore|hence|moreover|furthermore|also|both|neither|similarly|"
                    r"the (?:latter|former|same))\b", re.IGNORECASE)
#: "Conclusion:" written inside an abstract that has no labelled sections.
_INLINE = re.compile(r"\b(?:(?i:conclusions?|interpretation)\s*:|(?:Conclusions?|CONCLUSIONS?|Interpretation)\s*[-\u2013\u2014](?=\s))\s*")
_NO_FINDING = re.compile(r"\b(?:regist\w*|funding|funded|trial number|clinicaltrials|keywords?|copyright|background|objectives?|aims?|purpose|methods?|design)\b", re.IGNORECASE)
#: The opening of an abstract speaks of what was known before, never of this study.
_CONCLUDES = re.compile(r"\b(?:conclusions?|interpretation|conclude\w*)\b", re.IGNORECASE)
_OPENING = re.compile(r"\b(?:background|importance|introduction|context|rationale|objectives?|aims?|purpose)\b(?!.*\b(?:methods?|results?|findings)\b)", re.IGNORECASE)
_WHO_LABEL = re.compile(r"\b(?:participants?|patients?|population|subjects|sample|eligibility)\b", re.IGNORECASE)
_PEOPLE = (r"(?:patients?|participants?|people|persons?|adults?|women|men|children|adolescents|individuals|subjects|survivors|"
           r"volunteers|veterans|residents|infants|trials?|studies|rcts|cohorts)")
_COUNTED = re.compile(rf"(?:\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty)\b|\bdose hidden on this demo\])"
                      rf"[^.;]{{0,60}}?\b{_PEOPLE}\b", re.IGNORECASE)
_TAKEN_IN = re.compile(r"\b(?:includ\w*|enrol\w*|recruit\w*|randomi[sz]\w*|assigned|participat\w*|analy[sz]ed|identified|eligible|"
                       r"compris\w*|involv\w*|studied|examined|followed|n\s*=)", re.IGNORECASE)
_ONLY_STUDIES = re.compile(r"^(?:trials?|studies|rcts|cohorts)$", re.IGNORECASE)
#: Work of the authors, an aim, or a result: not who was studied.
_NOT_WHO = re.compile(r"\b(?:authors|reviewers|researchers|investigators|databases?|searched|we aimed|(?:previous|prior|earlier|past) (?:\w+ ){0,3}(?:trials?|studies|reviews?|research)|occurred in|have been studied|(?-i:HR|OR|RR|CI)|mean difference)\b|^\W*To \w+", re.IGNORECASE)
#: A limit that is denied, or a look for one: taken out of the sentence before it is read for a limit, so that a real one
#: beside it still counts ("not pooled because of substantial heterogeneity").
_TERM = r"(?:risk of bias|heterogene\w+|publication bias|imprecis\w+)"
_NO_LIMIT = re.compile(rf"\b(?:no|not|without)\s+(?:(?:significant|substantial|considerable|serious|high|marked|evidence|of|for|a|any)\s+){{0,4}}{_TERM}"
                       rf"|\bnone of the (?:\w+ ){{1,3}}(?:had|were at|was at|showed) (?:a |an )?(?:\w+ )?{_TERM}"
                       rf"|\b{_TERM}\s+(?:was|were)\s+(?:assessed|investigated|explored|evaluated)", re.IGNORECASE)
_LIMIT = re.compile(r"\b(?:limitations?|limited (?:by|evidence|number|data)|(?:very )?low[- ](?:certainty|quality)|small (?:sample|number|studies|trials)|"
                    r"(?:high|serious|substantial|considerable|significant|marked) (?:heterogene\w+|risk of bias)|publication bias|wide confidence|imprecis\w+|"
                    r"with caution|cautiously|uncertain\w*|inconclusive|insufficient evidence|underpowered|not powered|"
                    r"further (?:\w+ ){0,3}(?:research|trials?|studies|investigation)|more (?:\w+ ){0,3}(?:research|trials|studies) (?:is|are)|"
                    r"(?:certainty|quality)(?: of (?:the )?(?:\w+ )?evidence)?,? (?:was|were|is|are|remains?|remained|ranged from|rated|judged)(?: \w+){0,2}? (?:low|poor)|"
                    r"(?:high|unclear|serious) risks? of bias|stopped (?:early|prematurely)|terminated early|"
                    r"larger (?:\w+ ){0,2}(?:trials|studies)|need(?:s|ed)? to be (?:confirmed|replicated))\b", re.IGNORECASE)


def sentences(text: str) -> list[str]:
    """The sentences of *text*, each a verbatim stretch of it."""
    out, at = [], 0
    for m in _END.finditer(text):
        end = m.start() + len(m.group(0).rstrip())
        out.append(text[at:end])
        at = m.end()
    return [s for s in (*out, text[at:].strip()) if s.strip()]


def _with_its_turns(parts: Sequence[str], at: int) -> tuple[int, int]:
    """The run of sentences around *at* that must stand together: what it leans on, and what takes it back."""
    start = end = at
    while start > 0 and (_TURN.match(parts[start]) or _LEANS.match(parts[start])):
        start -= 1
    while end + 1 < len(parts) and _TURN.match(parts[end + 1]):
        end += 1
    return start, end


def _ending(study: Study) -> dict[str, object] | None:
    """The end of an abstract that has no labelled conclusion: what follows "Conclusion:", or its last two sentences."""
    sections = [(label, text) for label, text in study.abstract if text.strip() and not _NO_FINDING.search(label or "")]
    if not sections:
        return None
    label, text = sections[-1]
    if _CONCLUDES.search(label or ""):
        return {"text": text, "concluded": True}
    marks = list(_INLINE.finditer(text))
    if marks and len(text) - marks[-1].end() > 20:
        return {"text": text[marks[-1].end():], "concluded": True}
    parts = sentences(text)
    start, _ = _with_its_turns(parts, max(0, len(parts) - 2))
    return {"text": text[text.index(parts[start]):], "concluded": False}


def fitting(study: Study) -> dict[str, object] | None:
    """The authors' conclusion, always whole: a part of it can hide a harm or the other side of a comparison (safety
    reading, 2026-12-26). Without a labelled conclusion, the end of the abstract, and `concluded` says so."""
    sections = [text for _, text in study.conclusions if text.strip()]
    return {"text": "\n\n".join(sections), "concluded": True} if sections else _ending(study)


def who(study: Study) -> str | None:
    """The first sentence that says who was studied: of a section named so, or one that counts people or studies."""
    for label, text in study.abstract:
        if _WHO_LABEL.search(label or ""):
            named = [s for s in sentences(text) if re.search(rf"\b{_PEOPLE}\b", s, re.IGNORECASE) and not _NOT_WHO.search(s)]
            if named:
                return next((s for s in named if _COUNTED.search(s)), named[0])
    found = [s for label, text in study.abstract if not _OPENING.search(label or "") for s in sentences(text)
             if _COUNTED.search(s) and _TAKEN_IN.search(s) and not _NOT_WHO.search(s)]
    people = [s for s in found if any(not _ONLY_STUDIES.match(w) for w in re.findall(rf"\b{_PEOPLE}\b", s, re.IGNORECASE))]
    found = people or found
    return next((s for s in found if MARKER not in s), found[0] if found else None)  # (one with nothing hidden reads best)


_LIMIT_LABEL = re.compile(r"\blimitations?\b", re.IGNORECASE)


def _names_a_limit(text: str) -> bool:
    return bool(_LIMIT.search(_NO_LIMIT.sub(" ", text)))


def limit(study: Study, shown: str = "") -> str | None:
    """The last sentence in which the authors name a limit of what they found, unless *shown* holds it already. The opening
    of an abstract is not read: there "uncertain" is said of what was known before."""
    named = next((sentences(text)[0] for label, text in study.abstract
                  if _LIMIT_LABEL.search(label or "") and not re.search(r"conclu", label, re.IGNORECASE) and text.strip()), None)
    if named:  # a section of their own on it: its first sentence, whatever its words
        return None if named in shown else named
    found = []
    for label, text in (*study.abstract, *study.conclusions):
        parts = sentences(text)
        if _NO_FINDING.search(label or "") or _OPENING.search(label or ""):
            continue
        if not label:
            parts = parts[len(parts) // 2:]
        found += [s for s in parts if _names_a_limit(s) and s not in shown]
    return found[-1] if found else None


def of(study: Study) -> dict[str, object]:
    """What the page shows of *study* at once."""
    fits = fitting(study)
    return {"fits": fits, "who": who(study), "limit": limit(study, str(fits["text"]) if fits else ""),
            "limit_in_text": bool(fits and _names_a_limit(str(fits["text"])))}


__all__ = ["fitting", "limit", "of", "sentences", "who"]

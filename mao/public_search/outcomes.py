"""What a question asks to know, for the order of the studies shown (search 1.2, senior reviewer, 2026-12-24).

A study can be about the right treatment and report another outcome. When the question names an outcome of the closed list
below, or a length of time, the studies that name it in their title or conclusion come first. Order only: which studies
may be shown is decided by the other rules. No model, no logging.
"""
from __future__ import annotations

import re
from functools import cache

from mao.public_search import pubmed

#: Each outcome: how questions and studies name it.
_OUTCOMES = {
    "death": r"dea(?:th|ths|dly)|die[sd]?|dying|mortality|surviv\w+|life expectancy|live longer|fatal\w*|prognosis",
    "bleeding": r"bleed\w*|ha?emorrhag\w+",
    "falls": r"falls?|falling|fallers?",
    "admission": r"hospitali[sz]\w+|admissions?|readmi\w+|out of hospital",
    "recurrence": r"recurren\w+|recur\w*|relaps\w+|com\w+ back|another|second|again",
    "memory and thinking": r"memory|cogniti\w+|thinking|dementia",
    "quality of life": r"quality of life|well[- ]?being|daily (?:life|living|activities)|independen\w+|function(?:al|ing)?|disabilit\w+",
    "side effects": r"side effects?|adverse|safe(?:ty|r)?|harm\w*|tolerab\w+|complications?|risks? of",
    "weight": r"weight|bmi|body mass",
    "blood pressure": r"blood pressure|systolic|diastolic|hypertens\w+",
    "pain": r"pain\w*|aches?|myalgia",
    "swelling": r"swell\w*|o?edema",
    "sleep": r"sleep\w*|insomnia",
    "mood": r"depress\w+|anxi\w+|mood",
    "dyspnea": r"dyspn(?:o)?ea|breathless\w*",
    "diabetes": r"diabet\w+|blood sugar|glyc[ae]?em\w+",
    "attack frequency": r"attacks?|frequency|how often|(?:headache|migraine) days?|seizures?",
    "diagnosis": r"diagnos\w+|detect\w*|screen\w+|accura\w+|sensitivity|specificity",
    "cost": r"costs?|cost[- ]effective\w*",
}
_FIVE_YEARS = r"\b(?:long[- ]?(?:term|run)|years? (?:later|after\w*)|after \w+ years?|(?:\d+|two|three|five|ten|twenty)[- ]years?|still work\w*)\b"
_LONG = re.compile(r"\b(?:long[- ]term|\d+[- ]years?|(?:two|three|five|ten|fifteen|twenty)[- ]years?|extended follow[- ]?up)\b", re.IGNORECASE)


@cache
def _patterns() -> dict[str, re.Pattern[str]]:
    return {name: re.compile(rf"\b(?:{words})\b", re.IGNORECASE) for name, words in _OUTCOMES.items()} | {
        "a length of time": re.compile(_FIVE_YEARS, re.IGNORECASE)}


def asked(question: str) -> tuple[str, ...]:
    """The outcomes *question* names. One that is its condition too is named by nearly every study and changes little."""
    return tuple(name for name, pattern in _patterns().items() if pattern.search(question))


def named(outcomes: tuple[str, ...], study: pubmed.Study) -> int:
    """How many of *outcomes* the study's title or conclusion names."""
    text = " ".join([study.title, *(t for _, t in study.conclusions or study.abstract)])
    return sum(bool((_LONG if name == "a length of time" else _patterns()[name]).search(text)) for name in outcomes)


#: A paper that announces a trial and has no result: the title says so of itself, and does not study designs or baselines.
_DESIGN = re.compile(
    r"\b(?:study|trial|review|research) protocol\b|\bprotocol (?:for|of) [^.:]{0,120}\b(?:trial|study|review|meta-analysis)\b|(?:^|[:.] )(?:an? |the )?(?:\w+ )?protocol\b(?=\s*(?:$|[.,:(]|for\b|of\b))"
    r"|\bprotocol: [^.]{0,200}\b(?:trial|rct|study|review)\b|\b(?:study|trial) design(?=\s*(?:\.?$|\. |to\b))"
    r"|\brationale\b.{0,60}\bdesign\b|\bdesign\b.{0,40}\brationale\b|\bstatistical analysis plan\b"
    r"|(?:^|[:.] |\band )(?:the )?(?:study |trial )?design(?=\s*(?:$|[.,(]|(?:of|for) (?:the|a|an)\b|and (?:methods?|baseline|protocol|rationale|patient|organi[sz]ation)\b))"
    r"|(?:^|[:.,] |\band )(?:the )?(?:patient )?baseline characteristics(?!.*\bresults?\b)(?=\s*(?:$|[.,(]|(?:of|in) (?:the )?(?:\w+ )?(?:patients|participants|subjects)\b|(?:of|from|in|and)\b[^.:]{0,120}\b(?:trial|study|registry|cohort|program(?:me)?)\b))",
    re.IGNORECASE)


def without_results(study: pubmed.Study) -> bool:
    """Whether the title says that the paper is a trial's design or protocol."""
    return bool(_DESIGN.search(study.title))

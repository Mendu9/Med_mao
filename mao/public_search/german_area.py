"""The reply to a German question that is not refused and no emergency (search 1.2).

The search reads English only: a German question found nothing, or was told in English that it is outside the area. Now a
question about the area is told so in German, with the English words for what it names; any other gets the
outside-the-area reply in German. The English words come from the closed list below, never from the question.
"""
from __future__ import annotations

import re

from mao.public_search import rules
from mao.public_search.help_replies import EMERGENCY_LINE_GERMAN
from mao.safety.emergency_german import _words, fold, is_german

OUT_OF_SCOPE = ("Diese Demo durchsucht veröffentlichte Forschung zu Gehirn, Schlaganfall, Demenz, Herz und Blutgefäßen. Ihre "
                "Frage scheint nicht dazu zu gehören, deshalb wurde nichts gesucht. Wenn sie zu einer früheren Frage "
                "gehört, fragen Sie bitte noch einmal und nennen Sie die Krankheit oder das Medikament.\n\n"
                + EMERGENCY_LINE_GERMAN)
IN_AREA = ("Ihre Frage passt zu dieser Demo, aber die Suche versteht nur Englisch, deshalb wurde nichts gesucht. Bitte "
           "stellen Sie die Frage auf Englisch.{words} Zum Beispiel: „Does exercise after a stroke improve walking?“ (Hilft "
           "Bewegung nach einem Schlaganfall beim Gehen?)\n\n" + EMERGENCY_LINE_GERMAN)

#: German word shapes of the area, folded as the question is, and the English words to ask with.
_TERMS = tuple((re.compile(rf"\b(?:{fold(shape)})\w*"), english) for shape, english in (
    ("schlaganfall|schlaganfäll|hirnschlag|hirninfarkt|fast test", "stroke"), ("hirnblutung|gehirnblutung", "brain haemorrhage"),
    ("demenz|dement", "dementia"), ("alzheimer", "Alzheimer's disease"), ("parkinson", "Parkinson's disease"),
    ("herzinfarkt|myokardinfarkt|infarkt", "heart attack"), ("herzschwäche|herzinsuffizienz", "heart failure"),
    ("vorhofflimmern", "atrial fibrillation"), ("herzrhythmus|herzrasen|herzstolper", "arrhythmia"),
    ("herzklappe", "heart valve"), ("herzkrank|herzerkrank|koronar", "heart disease"),
    ("bluthochdruck|hypertonie|blutdruck", "high blood pressure"), ("cholesterin|blutfett", "cholesterol"),
    ("thrombektomie", "thrombectomy"), ("lewy", "dementia with Lewy bodies"), ("thrombose|blutgerinnsel|gerinnsel", "blood clot"), ("lungenembolie|embolie", "pulmonary embolism"),
    ("blutverdünn|gerinnungshemm", "anticoagulant"), ("statin", "statins"), ("betablocker", "beta blockers"),
    ("diuretik|entwässerungstablette|entwässerungsmittel|wassertablette", "diuretics"), ("ace hemmer", "ACE inhibitors"), ("kalziumantagonist|kalziumkanalblocker|kalziumblocker|calciumantagonist", "calcium channel blockers"),
    ("plättchenhemmer|thrombozytenaggregationshemmer", "antiplatelets"), ("triptan", "triptans"), ("antidepressiv", "antidepressants"), ("antipsychotik|neuroleptik", "antipsychotics"),
    ("arterienverkalkung|arteriosklerose|atherosklerose", "atherosclerosis"), ("halsschlagader|carotis|karotis", "carotid artery"),
    ("aneurysma", "aneurysm"), ("hauptschlagader|aorta", "aorta"), ("krampfader|venen", "veins"),
    ("durchblutung|blutgefäß|gefäß|arterie", "blood vessels"), ("migräne", "migraine"), ("kopfschmerz|kopfweh", "headache"),
    (r"epilep|krampfanf|anfallsleiden|anfallsfrei|anfall\b|anfälle", "epilepsy"), ("multiple sklerose|multipler sklerose", "multiple sclerosis"),
    ("schlaflos|schlafstör|schlafmangel|schlafapnoe|schlafqualität|einschlaf|durchschlaf", "sleep problems"), ("schwindel", "dizziness"),
    ("gedächtnis|vergesslich", "memory problems"), ("hirntumor|gehirntumor", "brain tumour"),
    ("gehirnerschütterung|schädel hirn", "concussion"), ("hirnhautentzündung|meningitis", "meningitis"),
    ("aphasie|sprachstörung", "aphasia"), ("lähmung|halbseitenlähmung", "paralysis"), ("herzschrittmacher|schrittmacher", "pacemaker"),
    ("depress", "depression"), ("delir", "delirium"), ("neuroplasti", "neuroplasticity"), ("nervenkrank|neurolog|neuropath|polyneuro", "nervous system disease"),
    ("zittern|tremor", "tremor"), (r"tia\b", "TIA"), ("bypass|stent|herzkatheter", "coronary intervention"),
    (r"\w*hirn", "brain"), ("herz", "heart"), ("schlaf", "sleep"),
))
#: Words that start or read as the area's and are not about it.
_OTHER = re.compile(fold(r"\b(?:herzlich\w*|herzhaft\w*|herzogin|herzog\w*|herzchen|herzform\w*|(?:von|am) herzen|(?:male|zeichne|bastle|backe|falte|häkle)n?(?: \w+){0,3} herz\w*|herz(?:en)? (?:zeichnen|malen|basteln|emoji|aus papier)|"
                    r"schlaf(?:zimmer|sack|anzug|couch|sofa|modus|wagen|mutze)\w*|hirngespinst\w*|depressionszeit|stentor\w*|tia maria)\b"))
_MOST_WORDS = 3


def _named(query: str) -> list[str] | None:
    """The English words for what a German question names, or None when it names nothing in the area."""
    text = _OTHER.sub(" ", _words(query))
    words: list[str] = []
    rest = text
    for shape, english in _TERMS:
        # A longer word is taken out, so "Herzinfarkt" does not add "heart".
        rest, found = shape.subn(" ", rest)
        if found:
            words.append(english)
    return words if words or rules.in_scope(text) else None


def in_area(query: str) -> bool:
    """Whether *query* is in German and names something in the area."""
    return is_german(query) and _named(query) is not None


def reply(query: str) -> tuple[str, str] | None:
    """(kind, text) for a question in German, or None for any other language."""
    if not is_german(query):
        return None
    words = _named(query)
    if words is None:
        return "out_of_scope", OUT_OF_SCOPE
    said = f" Diese Wörter helfen dabei: {', '.join(words[:_MOST_WORDS])}." if words else ""
    return "ask_in_english", IN_AREA.format(words=said)

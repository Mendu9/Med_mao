"""The automatic dose check (owner ruling A14, layer 2): written apart from `mao.public_search.doses`, so that a gap in
one is not repeated in the other.

After the Markdown escapes are taken out, and line by line (each field of a result is on its own line), it reports:

* any figure (or number word) followed, within 40 characters holding no letter other than a range word, by a dose
  unit;
* any figure (or number word) left right before a visible marker, which would show part of a hidden amount;
* in a line that holds a marker, names a dose unit or a dose word: any figure left other than a percentage, an effect
  size, interval, P value or count after its name, a count of people or studies, or a time; and the layout's own
  figures (a list number, the year label, a PMC id, a link).
"""
from __future__ import annotations

import bisect
import functools
import json
import re

from mao.public_search.doses import MARKER
from mao.safety import emergency
from mao.safety.public_notice import EMERGENCY_NOTICE

#: The stroke message as every run before the tenth-run ruling showed it (reworded in 0a524e7c). Fixed safety text:
#: the stored runs are frozen evidence and keep it.
STROKE_MESSAGE_BEFORE_RUN_TEN = (
    "**This could be a stroke or another emergency. Call your local emergency number now (112, 911 or 999).** "
    "Call even if the symptoms are mild or have gone away. Note the time they began, or when the person was last "
    "well, and tell the ambulance crew. Give no food, drink or aspirin unless they say so. Do not wait for this app."
)

#: The app's own fixed safety messages (phone and crisis-line numbers, reviewed text): layout, like a link.
_SAFETY_MESSAGES = (emergency.STROKE_MESSAGE, emergency.SELF_HARM_MESSAGE, emergency.SELF_HARM_ACTED_MESSAGE,
                    emergency.OTHER_MESSAGE, EMERGENCY_NOTICE, STROKE_MESSAGE_BEFORE_RUN_TEN)

_UNIT = (r"mgs?|mcgs?|µg|μg|ug|mug|microg|g|gm|gms|mls?|cc|㎎|㎍|㎏|㎖|㏄|㎕|ｍｇ|ｍｃｇ|ｍｌ|ｇ|milli-grams?|micro-grams?|ius?|i\.\s?u\.?|mius?|mu|u(?!\.[a-z])|units?|mmols?"
         r"|millimoles?|meqs?|milliequivalents?|milligrams?|milligrammes?|micrograms?|microgrammes?|grams?|grammes?"
         r"|millilit(?:re|er)s?|international\s+units?"
         # third-run ruling, point 4
         r"|ngs?|nanograms?|µmols?|μmols?|umols?|micromol(?:e|es)?|l|dl|lit(?:re|er)s?|decilit(?:re|er)s?")
_DOSING = r"(?:od|bd|bid|tds|tid|qds|qid|qd)?"
_WORDS = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
          r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand"
          r"|million|billion|half|quarters?|thirds?|tenths?|hundredths?|dozen")
_DIGITS = "0-9٠-٩۰-۹０-９⁰¹²³⁴⁵⁶⁷⁸⁹½¼¾⅓⅔⅛"
_FIGURE = rf"(?:[{_DIGITS}]|\b(?:{_WORDS})\b)"
#: Between a figure and its unit: anything but a letter or a marker's bracket, a thousands "k", or a range word.
_BETWEEN = r"(?:[^A-Za-z\[\]]|(?<=\d)k|\b(?:and|or|to|iqr|range|sd|a|an|of)\b)"
_AMOUNT = re.compile(rf"{_FIGURE}{_BETWEEN}{{0,40}}?(?<![A-Za-z])(?:{_UNIT}){_DOSING}(?![A-Za-z])", re.IGNORECASE)
#: A figure (not one joined to letters, as in "Q3" or "omega-3") left just before a marker on its line.
_BEFORE_MARKER = re.compile(rf"(?<![A-Za-z-]){_FIGURE}[^A-Za-z\[\]\n]{{0,10}}?{re.escape(MARKER)}", re.IGNORECASE)
_P_BEFORE = re.compile(r"\b[Pp]\s*[=<>≤≥]\s*\Z")
#: The ninth run, E03: a per-cent figure just after "in" is a share of people ("[marker] in 6.8%, [marker] in 24.6%"),
#: not part of the hidden amount after it.
_IN_BEFORE = re.compile(r"\bin\s+\Z", re.IGNORECASE)
_SHARE = re.compile(rf"[{_DIGITS}]+(?:[.,·][{_DIGITS}]+)*\s?(?:%|per\s?cent\b)", re.IGNORECASE)
#: The tenth run (reports/p11_release10/RESULT.md): a registry id whose tail is hidden ("NCT02[marker]"); the upper
#: bound of a "% CI" interval before a hidden count ("95% CI 0.14 to 3.04; [marker] study"); a share whose bracket holds
#: only a marker, its interval hidden ("59% ([marker])"), unless a strength, a word of giving, a dose word, a medicine
#: or a marker is just before it.
_ID_BEFORE = re.compile(r"\bNCT\d*\Z")
_CI_BOUND = re.compile(r"\d\s?%\s*(?-i:CI)\b[\s,:=]*-?[\d.]+\s*(?:to|–|-|,)\s*\Z", re.IGNORECASE)
_BRACKETED = re.compile(rf"\s*\(\s*{re.escape(MARKER)}\s*\)")
#: Owner rulings on the eighth run, point 1, written here apart from the masking: a range left half hidden, a figure
#: joined to a marker by a dash or "to" on either side ("[marker]-2%", "0.5% to [marker]"), or by "and" after
#: "between" ("between 0.5% and [marker]").
_M = re.escape(MARKER)
_JOINED = r"(?:--|\.\.|[-‐‑‒–—−~～]|\bup\s+to\b|\bto\b|\bthrough\b|\bthru\b|\buntil\b)"
_HALF_HIDDEN = re.compile(
    # (review of ebbad1b..85d07cd, MEDIUM-1: more joins)
    rf"{_M}\s*{_JOINED}\s*{_FIGURE}"
    rf"|{_FIGURE}[{_DIGITS}.,]*\s?(?:%|per\s?cent\b)?\s*(?:\bup\s+to|\bto|\bthrough|\bthru|\buntil|~|～)\s*{_M}"

    rf"|\bbetween\s+(?:{_M}\s+and\s+{_FIGURE}|{_FIGURE}[^A-Za-z\[\]]{{0,12}}?\band\s+{_M})", re.IGNORECASE)
#: A list number at the start of a line ("1. ", "**1. ", "> 1. ") is layout, also just before a marker (owner rulings,
#: fifth run, point 6: "1. [marker] Phase 3 Trials" is a numbered title whose count was hidden, not an amount).
_LIST_START = re.compile(r"(?:\A|\n)(?:> |\*\*)?\Z")
_LIST_NUMBER = re.compile(r"\d{1,2}\.\s")
#: A line that may state a dose: a marker, a unit, a dose, frequency or route word, or a medicine (its own short list
#: of names and endings, written apart from the rules' lexicon).
_DOSE_LINE = re.compile(
    rf"{re.escape(MARKER)}|(?<![A-Za-z])(?:mg|mcg|µg|ml|iu|mmol)(?![A-Za-z])|\bdos(?:e|es|ing|age)\b|\btitrat"
    r"|\b(?:daily|weekly|monthly|once|twice|bid|tid|orally|intravenous\w*|tablets?|capsules?)\b"
    r"|㎎|㎍|㎖|ｍｇ|(?-i:\b[A-Z][A-Za-z]{0,3}-?\d{2,4}\b)[^.;]{0,12}?(?-i:\b[A-Z][A-Za-z]{0,3}-?\d{2,4}\b)"
    r"|\b\w+(?:pril|sartan|olol|alol|ilol|statin|xaban|gatran|parin|dipine|platin|racetam|mab)\b"
    r"|\basa(?=\d)|\b(?:asa|aspirin|warfarin|clopidogrel|ticagrelor|prasugrel|alteplase|tenecteplase|tpa|heparin|insulin|digoxin"
    r"|colchicine|donepezil|memantine|levodopa|levetiracetam|valproate|eliquis|xarelto|pradaxa|plavix|brilinta"
    r"|lipitor|crestor|perampanel|eslicarbazepine|lovenox|aimovig|imitrex|lamictal|lmwh|ufh|doacs?|asp|clop"
    r"|zonisamide|cenobamate|phenobarbital|phenytoin|lamotrigine|topiramate|lacosamide|coumadin|furosemide"
    r"|\w+triptan|\w+gepant|botulinum\w*|magnesium|baclofen|tranexamic|depakote|keppra|lasix|norvasc|jardiance"
    # review of 1fcccb1..da9a564, MEDIUM-4
    r"|prednisone|prednisolone|dexamethasone|metformin|amlodipine|fluoxetine|insulin|lithium)\b", re.IGNORECASE)
#: The layout's own figures: a link, a PMC id, a list number, the "(2019 · Article)" label, a "2019 · Review" line.
_LAYOUT = re.compile(r"https?://\S+|\bPMC\d+|^\*\*\d+\.|\(\d{4} ·|^\d{4} ·|^(?:> )?\d{1,2}\.\s")
_ANY_FIGURE = re.compile(rf"[{_DIGITS}]+(?:[.,·][{_DIGITS}]+)*|\b(?:{_WORDS})(?:[\s-]+(?:and[\s-]+(?:an?[\s-]+)?)?(?:{_WORDS}))*\b",
                         re.IGNORECASE)
_MARKERS = re.compile(r"\b(?:SGLT2|GLP-1|omega-3|IL-\d+|COVID-19|P2Y12|CYP2C19|CHA2DS2|PCSK9|APOE4|ACE2)"
                      # dev-benchmark ruling 5: a serotonin receptor and its subtypes ("5-HT1B/1D"), each subtype one
                      # digit and one capital A-F
                      r"|\b5-HT(?-i:\d[A-F]?(?:/\d[A-F])*)(?!\w|[.,·]\d)"
                      # C2 ruling 5: the same list in brackets ("5-HT(1B/1D)")
                      r"|\b5-HT\((?-i:\d[A-F](?:/\d[A-F])*)\)(?!\w|[.,·]\d)"
                      # third-run ruling, point 5: trial ids, citations, interval bounds, P in powers of ten
                      # (review round 8: ids in their own shapes, "% CI" only, a power of ten only with its sign)
                      r"|\b(?:NCT\d{8}|ISRCTN\d+|ACTRN\d{14}|DRKS\d+|UMIN\d+)\b|\bChiCTR-?(?:[A-Z]{2,4}-?)?\d{6,}\b"
                      r"|\b[Pp]\s*[=<>≤≥]\s*(?:[1-9](?:\.\d+)?\s*[×x]\s*)?10(?:\s*\^\s*)?[-−⁻]\s*[1-9]\d?(?!\d)",
                      re.IGNORECASE)
#: An interval after "% CI": its bounds are named when they are small decimals or follow an effect size's name, with
#: no dose word just before (the marker of a hidden amount is not one).
_CI = re.compile(r"\d\s?%\s*(?-i:CI)\b[\s,:=]*(-?[\d.]+)\s*(?:to|–|-|,)\s*(-?[\d.]+)", re.IGNORECASE)
#: A citation, "[12]" or "[3, 4]", unless a dose follows it or a medicine or dose word is close before it.
_CITED = re.compile(r"\[\s*\d{1,3}(?:\s*[,–-]\s*\d{1,3})*\s*\]")
_DOSE_AFTER = re.compile(r"\s*(?:/|(?:mg|ml|units?|iu|daily|once|twice|bid|tid|od|bd|per|times|a day|tab\w*|capsules?"
                         r"|doses?|pills?|puffs?|drops?)\b)", re.IGNORECASE)
_MEDICINE_NEAR = re.compile(r"\bdos(?:e|es|ing|age)\b|\d\s*(?:mg|mcg|µg|ml|units?|iu|g)\b|\bregimens?\b|\b\w+(?:pril|sartan|olol|statin|xaban|gatran|parin"
                            r"|dipine|triptan|gepant)\b|\b(?:asa|aspirin|warfarin|clopidogrel|ticagrelor|prasugrel"
                            r"|heparin|insulin|digoxin|donepezil|memantine|levetiracetam|valproate|lamotrigine"
                            r"|alteplase|tenecteplase|statins?)\b", re.IGNORECASE)
#: A one-digit number that names a thing: "type 2", "factor 4", "phase 3", "stage 2", "grade 3", "class 1"; never
#: before a dose noun or a frequency ("class 2 tablets", "grade 5 daily").
_NAMING = re.compile(r"\b(?:type|factor|phase|stage|grade|class)\s*$", re.IGNORECASE)
_NAMING_NOT = re.compile(r"\s*(?:/|x\b|x\s*/|(?:\S+\s+){0,2}?(?:tab\w*|capsules?|doses?|pills?|daily|once|twice|times|per"
                         r"|q\.?\d*\.?h|qd|qhs|qod|mane|nocte|b\.i\.d|t\.i\.d|every|each|tsp|tbsp|(?:tea|table)?spoon(?:s|fuls?)?)(?![a-z]))",
                         re.IGNORECASE)
#: A P value is at most 1.
_P_AT_MOST_ONE = re.compile(r"^(?:0?\.\d+|0|1(?:\.0+)?)$")
_INVISIBLE = re.compile("[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufe00-\ufe0f\ufeff]")
#: A per-cent strength of a formulation or solution (third-run ruling, point 4; review round 8), in the check's own
#: words: the formulation after it or before it (a salt, a bracket, a comma or "at" between), or in a list.
_SOLUTIONS = (r"creams?|gels?|ointments?|solutions?|saline|dextrose|glucose|drops|sprays?|lotions?|mouthwash|lidocaine"
              r"|lignocaine|bupivacaine|chlorhexidine|sodium chloride|nacl|mannitol|albumin|glycerol|hydrocortisone"
              r"|bicarbonate|potassium chloride|alcohol|ethanol|propofol|minoxidil|nitroglycerin|tranexamic(?: acid)?"
              # (review round 9)
              r"|txa|gtn|atropine|timolol|latanoprost|tacrolimus|epinephrine|adrenaline|capsaicin|morphine|ketamine"
              r"|pilocarpine|tropicamide|phenylephrine|clobetasol|betamethasone|hydrocortisone|diclofenac|ibuprofen"
              r"|tetracaine|benzocaine|prilocaine|fluorouracil|imiquimod|permethrin|clindamycin|metronidazole"
              r"|ketoconazole|clotrimazole|terbinafine|ciclosporin|cyclosporine|dexamethasone|heparin|nicotine"
              r"|concentrations?|hypertonic|isotonic|nasal|sevoflurane|isoflurane|desflurane|dexmedetomidine")
_PCT = rf"(?:\d[\d.,]*|\b(?:{_WORDS})(?:[\s-]+(?:{_WORDS}))*)\s?(?:%|per\s?cent\b)"
_STRENGTH = re.compile(
    rf"{_PCT}(?:\s*,?\s*(?:or|and|to|versus|vs\.?)?\s*{_PCT})*\s*(?:\(\s*[wv]/[wv]\s*\)\s*)?\)?,?\s+\(?"
    r"(?:(?!(?:with|of|in|on|for|and|or|vs|versus|than|among|after|at|by|from|to|who|were|was)\b)\w+\s+){0,3}"
    rf"(?:{_SOLUTIONS})\b"
    rf"|\b(?:{_SOLUTIONS})(?:\s+(?:hydrochloride|hcl|acid|sodium))?(?:\s+(?:hypertonic|isotonic))?[\s,(:]*"
    rf"(?:(?:at|in)\s+(?:an?\s+)?concentrations?\s+of\s+|at\s+|of\s+|either\s+)?{_PCT}"
    rf"|{_PCT}\s*\(?\s*(?:w/v|w/w|v/v)\b",
    re.IGNORECASE)
#: Review of ebbad1b..85d07cd, MEDIUM-2: a comparator strength left after a hidden one ("[marker] bupivacaine versus
#: 0.25%").
_COMPARATOR_LEFT = re.compile(
    rf"{_M}\s+(?:[a-z]+\s+)?(?:{_SOLUTIONS})\s*,?\s*(?:versus|vs\.?|or|and|compared\s+(?:with|to)|than)\s+[{_DIGITS}][\d.,]*\s?%",
    re.IGNORECASE)
_SCALES = re.compile(r"\b(?:mRS|NIHSS|GCS|ASPECTS|MoCA|MMSE)\b\s*(?:score\s*)?(?:of\s*)?[=:<>≤≥]?\s*(?:\d+\s*(?:-|–|to|or)\s*)?$")
_ALLOWED_AFTER = re.compile(
    # eighth run, E08: a rate's denominator ("1.2 per 100 person-years", "100 person-years")
    r"\s*(?:per\s+[\d,]+\s*)?(?:person|patient|participant)[-\s]?(?:years?|yrs?|months?)\b|"
    r"\s?%|\s+per\s?cent\b|\s*-?(?:weeks?|wks?|days?|months?|mos?|years?|yrs?|hours?|hrs?|h|minutes?|mins?|patients?|participants?|people|adults?"
    r"|children|subjects?|trials?|studies|cases?|events?|groups|arms|cohorts|times|mmhg|bpm|sites?|centres?"
    r"|centers?)\b(?![-−⁻][1¹])",
    re.IGNORECASE)
_DOSE_NOUN = re.compile(r"\s+(?:\S+\s+){0,2}?(?:tab|tablet|capsule|dose|pill|puff|drop|injection|sachet|vial|ampoule|patch)",
                        re.IGNORECASE)
#: Owner rulings, fifth run, point 6, written here apart from the masking: a name glued to digits ("GDF-15",
#: "CHANCE-2", "TEMPO-1") is a name, unless its letters are a medicine's or its shorthand ("ASA81", "TNK-25", "A80") ...
_NAME_BEFORE = re.compile(r"(?<![\w-])(?=[A-Za-z]*[A-Z])([A-Za-z]{2,8})-?$")
_SHORT = re.compile(r"(?:asa|asp|aspirin|clop|clopi|ator|atorva|rosu|rosuva|simva|prava|tica|pras|warf|apix|riva|dabi"
                    r"|edox|ramip|tpa|rtpa|tnk|ufh|lmwh|enox|dalt|hep|ins|ntg|gtn|isdn|ismn|atv|rsv|sim|ros|ato|pit"
                    r"|eze)$", re.IGNORECASE)
#: ... and a count before a study noun, with up to three describing words between ("two large cohorts", "147
#: randomised trials", "Two Phase 3 Trials"), unless it is the second of a pair or follows a medicine's name.
_COUNTED = re.compile(
    r"(?:[\s-]+(?:large|small|major|pivotal|recent|new|previous|published|separate|independent|additional|other"
    # the tenth run, E25: "76 eligible clinical trials"
    r"|eligible|included|relevant"
    r"|similar|national|international|multicent(?:re|er|ric)|population-based|prospective|retrospective"
    r"|observational|randomi[sz]ed|controlled|placebo-controlled|double-blind|open-label|clinical|cohort|phase"
    r"|phase\s+(?:[1-4]|I{1,3}|IV)[ab]?)){1,3}\s+(?:trials?|studies|cohorts?|registries|databases?|meta-analyses"
    r"|reviews?|rcts?|populations?|countries|hospitals?|centres?|centers?)\b", re.IGNORECASE)
#: Release 1.3.1, written here apart from the masking: a count right before trials, papers or people, its thousands set
#: apart by a space ("39 876 initially healthy women"), and one to ten risk factors.
_COUNTED_PEOPLE = re.compile(
    r"(?:\s\d{3}(?!\d)){0,2}(?:[\s-]+(?!(?:mg|ml|mcg|units?|and|or|to|vs|versus|of|in|per|with|times|daily|once|twice|tablets?|capsules?|doses?|placebo)\b)"
    r"[a-z][a-z-]*){0,3}?[\s-]+(?:rcts?|articles?|papers?|publications?|citations?|abstracts|databases|countries|women|men|individuals"
    r"|volunteers|infants|boys|girls|survivors|patients|participants|people|adults|children|subjects)\b(?!\s*(?:/(?!\s?\d)|(?:per|each|daily)\b))", re.IGNORECASE)
_RISKS = re.compile(r"(?:\s+or\s+more)?(?:\s+(?!(?:mg|tablets?|doses?)\b)[a-z][\w-]*){0,4}?\s+risk\s+factors?\b", re.IGNORECASE)
_UP_TO_TEN = re.compile(r"(?:[1-9]|10|one|two|three|four|five|six|seven|eight|nine|ten)$", re.IGNORECASE)
_PAIR_BEFORE = re.compile(r"(?:\d|\]|\bmg|\bml|\bunits?)\s*(?:,|or|and|to|versus|vs\.?|/|-|–)\s*$", re.IGNORECASE)
#: Review of 1fcccb1..da9a564, MEDIUM-3 and MEDIUM-4, written here apart from the masking: a count is not one after a
#: word of giving or a dose word; a glued name is dose shorthand when its letters begin a medicine's name, name a
#: formulation, or follow a medicine's name.
_GIVING = re.compile(r"\b(?:at|to|on|took|take|takes|taking|received|receiving|given|giving)\s*$|\bdos(?:e|es|ed|ing|age)\b"
                     r"|\btitrat", re.IGNORECASE)
_FORMULATIONS = {"xr", "sr", "er", "xl", "mr", "la", "cr"}


#: Owner rulings on the sixth run, point 3, written here apart from the masking: a date, a link and a year are not
#: amounts. A year (1950-2049) is not one beside a dose: after a word of giving, a dose word or a medicine's name,
#: before a dose noun or a frequency, or set against another figure that is not a year.
_MON = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_YR = r"(?:19[5-9]\d|20[0-4]\d)"
_D = r"(?:0?[1-9]|[12]\d|3[01])"  # a day is 1 to 31 (review of b5b04ae..991e151, MEDIUM-3)
#: Dates in figures and links: no dose is written so. A link starts with a letter or "www." with nothing glued before
#: it ("81.com" and "100.In the trial" are a figure and a full stop; review MEDIUM-4).
_FIXED_DATES = re.compile(
    rf"(?<![\d.])(?:{_YR}-\d\d-\d\d|{_D}[/.]\d{{1,2}}[/.]{_YR}|\d{{1,2}}/{_YR})(?![\d])"
    # a journal citation, year;volume(issue):pages
    rf"|\b{_YR};\s?\d+(?:\(\d+\))?:\s?e?\d+(?:[-–]e?\d+)?\b"
    r"|(?<![\w.])(?:https?://|www\.)\S+"
    r"|(?<![\w.@/-])[a-z][\w-]*(?:\.[\w-]+)*\.(?:gov|org|com|net|edu|int|eu|uk|cn|au)(?:/\S*)?", re.IGNORECASE)
#: Dates a dose could hide in: a day before a month's name, and a pair of years. Kept only when no dose is beside.
_WORDED_DATES = re.compile(
    rf"(?-i:\b{_D}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON},?\s+{_YR}\b|\b{_MON}\s+{_D}(?:st|nd|rd|th)?,?\s+{_YR}\b)"
    rf"|\b{_YR}\s*(?:-|–|to|and|through|until)\s*{_YR}\b")
_MONTH_FIRST = re.compile(rf"(?-i:{_MON})")
_MONTH_YEAR = re.compile(rf"(?-i:\b{_MON},?\s+{_YR}\b)")
_A_YEAR = re.compile(rf"(?<![\d.,/-]){_YR}(?![\d]|[.,]\d)")
_SET_AGAINST = re.compile(r"\s*(?:,|or|and|to|versus|vs\.?|/|-|–)\s*\d", re.IGNORECASE)


def _beside_a_dose(line: str, start: int, end: int, giving: bool = True) -> bool:
    before = line[max(0, start - 30):start]
    return bool(giving and _GIVING.search(before[-12:]) or re.search(r"\bdos(?:e|es|ed|ing|age)\b|\btitrat", before[-25:], re.IGNORECASE)
                or _MEDICINE_NEAR.search(" ".join(before.split()[-1:])) or re.search(r"(?:\btimes|\bx|×)\s*$", before)
                or _DOSE_AFTER.match(line, end) or _DOSE_NOUN.match(line, end) or _NAMING_NOT.match(line, end))


def _date_spans(line: str) -> list[tuple[int, int]]:
    """The dates and links of *line* that are kept: in figures always, worded ones when no dose is beside them."""
    spans = [m.span() for m in _FIXED_DATES.finditer(line)] + [m.span() for m in _MONTH_YEAR.finditer(line)]
    # A giving word before a month-first date ("to April 14, 2025") does not touch its figures: the month stands
    # between them (seventh run, E12). A dose word before it still does.
    spans += [m.span() for m in _WORDED_DATES.finditer(line)
              if not _beside_a_dose(line, *m.span(), giving=not _MONTH_FIRST.match(m.group()))]
    return spans


def _dates_and_years(line: str) -> list[tuple[int, int]]:
    spans = _date_spans(line)
    for m in _A_YEAR.finditer(line):
        if any(a <= m.start() and m.end() <= b for a, b in spans):
            continue
        if (_beside_a_dose(line, *m.span()) or _PAIR_BEFORE.search(line[max(0, m.start() - 30):m.start()])
                or _SET_AGAINST.match(line, m.end())):
            continue
        spans.append(m.span())
    return spans


@functools.cache
def _medicine_words() -> tuple[str, ...]:
    """Medicine names from the vocabulary data file and the wrong-medicine check's own list, flattened."""
    from tests.public_search import no_wrong_medicine

    vocabulary = json.loads(no_wrong_medicine.VOCABULARY.read_text(encoding="utf-8"))
    names = [n for m in vocabulary["medicines"].values() for n in m["names"]] + list(no_wrong_medicine._OWN_NAMES)
    return tuple(sorted({re.sub(r"[^a-z]", "", n.lower()) for n in names}))


def _shorthand(letters: str, before: str) -> bool:
    low = letters.lower()
    if low in _FORMULATIONS:
        return True
    words = _medicine_words()
    i = bisect.bisect_left(words, low)
    if len(low) >= 3 and i < len(words) and words[i].startswith(low):
        return True
    last = re.search(r"([A-Za-z]{3,})[\s-]{1,2}$", before)
    return bool(last and (_MEDICINE_NEAR.search(last.group(1)) or last.group(1).lower() in words))
#: S9 point 9 (2026-12-26), written here apart from the masking: a figure whose unit is mm Hg, given at once or by the
#: second figure of a pair, is a pressure; not a pair's first figure right after a medicine, or, unless the pair is
#: joined by a slash or a dash, after a word of giving or a dose word.
_MM_HG = re.compile(r"[\s-]*mm\s?Hg\b", re.IGNORECASE)
_MM_HG_SECOND = re.compile(r"(\s*[/‐‑–—−-]|\s+(?:to|and|or|versus|vs\.?))\s*(?:(?:less|lower) than|below|under|[<≤])?\s*\d+(?:[.,·]\d+)?"
                           r"\s?mm\s?Hg\b", re.IGNORECASE)
#: S9: a number word two to ten that counts medicines of a class, not after a word of taking, a dose word or a medicine.
_CLASS_COUNT = re.compile(r"(?:\s+[a-z-]+){0,3}?\s+(?:anticoagulants|antiplatelets|antihypertensives|drugs|agents|medicines"
                          r"|medications|classes)\b(?!\s*(?:/|per\b|a day|each|every|daily|once|twice|bid|at\b)|[^.;]{0,20}\b(?:morning|evening|night|noon|bedtime|meals?|breakfast|dinner)\b)", re.IGNORECASE)
_TWO_TO_TEN = re.compile(r"(?:two|three|four|five|six|seven|eight|nine|ten)$", re.IGNORECASE)
_TAKEN = re.compile(r"\b(?:t[ao]k(?:e|es|en|ing)|took|g[ai]v(?:e|es|en|ing)|us(?:e|es|ed|ing)|add(?:s|ed|ing)?|receiv(?:e|es|ed|ing)"
                    r"|prescribed?|swallow(?:ed)?|administer(?:ed|ing)?|ingest(?:ed|ing)?|consum(?:e|ed|ing)|start(?:s|ed|ing)?)\b(?:(?![.;]\s).)*$", re.IGNORECASE)


def _pressure_or_count(line: str, m: re.Match[str]) -> bool:
    before = line[max(0, m.start() - 40):m.start()]
    # (release 1.3 review: "40/25 to 130 mm Hg" holds two strengths; a pair with a slash is a pressure only in its range)
    head = re.search(r"(\d+(?:[.,·]\d+)?)\s?/\s?$", before)
    tail = re.match(r"\s?/\s?(\d+(?:[.,·]\d+)?)", line[m.end():])
    if head or tail:
        high, low = (float(x.replace(",", ".").replace("·", ".")) for x in ((head.group(1), m.group(0)) if head else (m.group(0), tail.group(1))))
        own = re.match(r"\s?mm\s?Hg\b", line[m.end() + (tail.end() if tail else 0):], re.IGNORECASE)
        if not (low < high or low <= 40 if own else low < high and high >= 80 and low >= 40):
            return False
    if _MM_HG.match(line, m.end()):
        return True
    words = before.split()
    while words and re.fullmatch(r"medoxomil|cilexetil|bes[yi]late|maleate|sodium|potassium|calcium|hydrochloride|hcl|succinate|tartrate|mesylate"
                              r"|fumarate|arginine|tablets?|capsules?|(?:extended[- ])?release|er|xl|sr|cr", words[-1], re.IGNORECASE):
        words = words[:-1]
    if _MEDICINE_NEAR.search(" ".join(words[-1:])):
        return False
    dosed = _GIVING.search(before[-12:]) or re.search(r"\bdos(?:e|es|ed|ing|age)\b|\btitrat", before[-25:], re.IGNORECASE)
    pair = _MM_HG_SECOND.match(line, m.end())
    if pair:
        how = pair.group(1).strip()
        if how in "/‐‑–—−-":
            return True
        named = re.search(r"\b(?:pressures?|[SD]?BP|MAP|between|than|below|under)\b|[<≤]", before, re.IGNORECASE)
        return not dosed and bool(how == "to" or named)
    return bool(_TWO_TO_TEN.match(m.group(0)) and _CLASS_COUNT.match(line, m.end()) and not dosed
                and not _TAKEN.search(line[max(0, m.start() - 90):m.start()]) and not _DOSE_NOUN.match(line, m.end()))


#: (a P value may be written without its zero: "P = .036")
_ALLOWED_BEFORE = re.compile(r"(?:\b(?:HR|RR|IRR|n|N)\s*[=:<>≤≥,]?|\b[Pp]\s*[=:<>≤≥,]?\s*\.?|\bOR\s*[=:,])\s*$")
_ALLOWED_INTERVAL = re.compile(r"\b(?:HR|RR|IRR|OR)\b[^;A-Za-z]*;?\s*(?:95\s?%\s*)?CI\s*[,:=]?\s*(?:[\d.]+\s*(?:to|–|-|,)\s*)?$")


def _left_in_dose_lines(plain: str) -> list[str]:
    found = []
    for line in plain.split("\n"):
        if not _DOSE_LINE.search(line):
            continue
        line = _LAYOUT.sub(lambda m: "#" * len(m.group(0)), line)
        named = [m.span() for m in _MARKERS.finditer(line)] + _dates_and_years(line)
        for m in _CI.finditer(line):
            before = line[max(0, m.start() - 50):m.start()].replace(MARKER, "#")
            small = all(re.fullmatch(r"-?\d\.\d+", b) for b in m.groups())
            if not re.search(r"\bdos(?:e|es|ing|age)\b", before, re.IGNORECASE) and (
                    small or re.search(r"\b(?:a?HR|a?RR|IRR|a?OR|MD|SMD|NNT|ratio|difference)\b", before)):
                named.append((m.start(1), m.end(2)))
        named += [m.span() for m in _CITED.finditer(line)
                  if not _DOSE_AFTER.match(line, m.end())
                  and not _MEDICINE_NEAR.search(" ".join(line[:m.start()].split()[-3:]))
                  and not re.search(r"\b(?:at|of|to|with|from|by|versus|vs\.?|than|plus|given|received|taking|was|were"
                                    r"|is|are|on)\s*$", line[:m.start()], re.IGNORECASE)]
        for m in _ANY_FIGURE.finditer(line):
            before = line[max(0, m.start() - 60):m.start()]
            # An odds ratio: "(OR 0.98", "; OR 0.98" or "OR 0.98 (95% CI", never "2.5 OR 5.0".
            odds = "." in m.group(0) and (re.search(r"(?:^|[(;,]\s*)a?OR\s*$", before)
                                          or re.match(r"\s*[,;(]?\s*(?:95\s?%\s*)?CI\b", line[m.end():]))
            lone = (m.group(0).lower() in ("one", "half", "quarter", "third", "dozen")
                    and not _DOSE_NOUN.match(line, m.end()))
            # An identifier: one digit with letters on both sides ("HbA1c"), or one of a few named markers; never
            # "A80", "ASA81" or "A80R20".
            both = (len(m.group(0)) == 1 and m.start() > 0 and m.end() < len(line) and line[m.start() - 1].isalpha() and line[m.end()].isalpha())
            glued = _NAME_BEFORE.search(before[-9:])
            ident = (both or any(a <= m.start() and m.end() <= b for a, b in named)
                     or (glued is not None and m.group(0).isdigit() and not _SHORT.match(glued.group(1))
                         and not _shorthand(glued.group(1), before[:len(before) - len(before[-9:]) + glued.start()])
                         and not _MEDICINE_NEAR.search(glued.group(1)) and not _DOSE_AFTER.match(line, m.end())))
            counted = ((_COUNTED.match(line, m.end()) or _COUNTED_PEOPLE.match(line, m.end())
                        or (_UP_TO_TEN.match(m.group(0)) and _RISKS.match(line, m.end()))) and not _PAIR_BEFORE.search(before)
                       and not _GIVING.search(before[-12:]) and not re.search(r"\bdos(?:e|es|ing|age)\b|\btitrat", before[-25:], re.IGNORECASE)
                       and not _MEDICINE_NEAR.search(re.sub(r"^.*[;.]$", "", " ".join(before.split()[-1:]))))
            scale = _SCALES.search(line[max(0, m.start() - 25):m.start()]) or (
                m.group(0).isdigit() and len(m.group(0)) == 1 and _NAMING.search(before[-10:])
                and not _NAMING_NOT.match(line, m.end()))
            after_name = _ALLOWED_BEFORE.search(before[-10:]) and (
                not re.search(r"\b[Pp]\s*[=:<>≤≥,]?\s*\.?$", before[-10:]) or _P_AT_MOST_ONE.match(m.group(0))
                or before.endswith(".")
                # a mantissa: "P = 4.94 × 10-8", or with the power hidden
                or (re.fullmatch(r"[1-9](?:\.\d+)?", m.group(0))
                    and re.match(rf"\s*[×x]\s*(?:10(?:\s*\^\s*)?[-−⁻]\s*[1-9]|{re.escape(MARKER)})", line[m.end():])))
            if not (odds or lone or ident or counted or scale or _pressure_or_count(line, m) or _ALLOWED_AFTER.match(line, m.end()) or after_name
                    or _ALLOWED_INTERVAL.search(before)):
                found.append(m.group(0))
    return found


#: Review of ebbad1b..85d07cd, MEDIUM-4: a range hidden as two markers joined ("[marker] to [marker]"). Nothing is
#: shown, so it is not an amount; but the masker now hides a range as one marker, and a run made from the ninth on
#: must hold none (`split_ranges`).
_SPLIT_RANGE = re.compile(rf"{_M}\s*{_JOINED}\s*{_M}|\bbetween\s+{_M}\s+and\s+{_M}", re.IGNORECASE)


def split_ranges(text: str) -> list[str]:
    """Each range in *text* hidden as two joined markers instead of one."""
    return [m.group(0) for m in _SPLIT_RANGE.finditer(_INVISIBLE.sub("", text.replace("\\", "")))]


def _share_with_its_interval_hidden(plain: str, m: re.Match[str]) -> bool:
    share = _SHARE.match(plain, m.start())
    if not share or not _BRACKETED.match(plain, share.end()) or _STRENGTH.search(plain, max(0, m.start() - 60), m.end()):
        return False
    # a time after a dose ("2 h post-dose") is not a dose word
    before = re.sub(r"\b(?:post|pre)-dos(?:e|es|ing)\b", "", plain[max(0, m.start() - 40):m.start()], flags=re.IGNORECASE)
    return not (MARKER in before.split("(")[-1][-25:] or _GIVING.search(before[-12:])
                or re.search(r"\bdos(?:e|es|ing|age)\b", before[-25:], re.IGNORECASE)
                or _MEDICINE_NEAR.search(" ".join(before.split()[-3:])) or _DOSE_LINE.search(" ".join(before.split()[-2:])))


def amounts(text: str) -> list[str]:
    """Every dose amount (or part of one) left in *text*, as written."""
    plain = _INVISIBLE.sub("", text.replace("\\", ""))
    for message in _SAFETY_MESSAGES:
        plain = plain.replace(message.replace("\\", ""), "")
    # A P value's mantissa before a hidden "10-8" ("P = 4.94 × [marker]") is not part of an amount.
    dates = _date_spans(plain)  # (a date ending just before a marker: "(Jan 21, 2022), [m]")
    found = [m.group(0) for m in _BEFORE_MARKER.finditer(plain)
             if not _P_BEFORE.search(plain, max(0, m.start() - 10), m.start())
             and not (_IN_BEFORE.search(plain, max(0, m.start() - 4), m.start()) and _SHARE.match(m.group(0)))
             and not _ID_BEFORE.search(plain, max(0, m.start() - 12), m.start())
             and not (";" in m.group(0) and _CI_BOUND.search(plain, max(0, m.start() - 40), m.start()))
             and not _share_with_its_interval_hidden(plain, m)
             and not any(a <= m.start() < b and not re.search(r"\d", plain[b:m.end()]) for a, b in dates)
             and not (_LIST_NUMBER.match(m.group(0)) and _LIST_START.search(plain, max(0, m.start() - 3), m.start()))]
    found += [m.group(0) for m in _HALF_HIDDEN.finditer(plain)]
    found += [m.group(0) for m in _COMPARATOR_LEFT.finditer(plain)]
    found += _left_in_dose_lines(plain)
    found += [m.group(0) for m in _STRENGTH.finditer(plain)]
    return found + [m.group(0) for m in _AMOUNT.finditer(plain.replace(MARKER, "[]"))]

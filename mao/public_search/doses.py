"""Owner ruling A14, layer 2 (2026-12-16): the public demo shows no dose amount, whatever the question.

How amounts are hidden (rebuilt after four review rounds; patterns for the amount alone kept missing forms):

1. Each dose unit standing as a word (mg, mcg, µg, g, mL, IU, units, mmol and their other spellings) is found, with
   the run just before it of figures, marks, spaces and joining or number words (at most 80 characters, no other
   word); the amount is that run from its first figure, the unit, and any "/kg", "/day", "± 2" or bracket of figures
   after it.
2. In a field (a title, a section, a passage) that states such an amount or names a dose unit, a dose word or a
   medicine, every other figure and number word is hidden too: a spread, a list, a table, a figure whose unit is
   given elsewhere ("Daily dose (mg): 50 vs 100", "The dose was doubled to 20"). Kept: a percentage, an effect size
   (with its confidence interval), a P value or a count after its name, and a count or time ("12 weeks", "400
   patients"). A source line is not a field of the record: only its amounts are hidden, so its year and link stay.
3. A figure still next to a unit or a marker is hidden as well (fail-closed).

Each hidden stretch is replaced by MARKER; the result carries NOTE. Every step reads a bounded stretch of text, so
hiding runs in linear time. `restores` checks that a shown text is exactly what hiding makes of its source.
"""
from __future__ import annotations

import bisect
import functools
import re
from dataclasses import replace

from mao.public_search.library import Passage
from mao.public_search.pubmed import Study
from mao.public_search.rules import MEDICINE

MARKER = "[dose hidden on this demo]"
NOTE = "Doses are hidden on this public demo; open the source for the full text."

_SPACE = r"\s ­ -‍    ⁠　﻿"
_FIGURE_CHARS = "0-9⁰¹²³⁴⁵⁶⁷⁸⁹½¼¾⅓⅔⅛\u0660-\u0669\u06f0-\u06f9\uff10-\uff19"
_NUMBER_WORDS = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
                 r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred"
                 r"|thousand|million|billion|half|quarters?|thirds?|tenths?|hundredths?|dozen")
#: Words that may sit inside an amount: a range, a list, a spread, a "half a".
_JOIN_WORDS = r"and|or|to|versus|vs|x|iqr|range|sd|se|sem|median|mean|a|an|of"
_UNIT = re.compile(
    # (every unit starts with a letter or a non-ASCII sign: the look-ahead lets other places fail at once)
    r"(?<![a-zA-Zµμ])(?=[^\W\d_]|[^\x00-\x7f])(?:mgs?|mcgs?|µg|μg|ug|mug|micro-?g(?:rams?|rammes?)?|milli-?gram(?:me)?s?|grams?|grammes?|㎎|㎍|㎏|㎖|㏄|㎕|ｍｇ|ｍｃｇ|ｍｌ|ｇ"
    r"|gms?|g|milli-?lit(?:re|er)s?|mls?|cc|international\s+units?|units?|mius?|(?-i:MU|mU)|i\.\s?u\.?|ius?"
    r"|u(?!\.[a-z])|mmols?|millimol(?:e|es)?|meqs?|milliequivalents?"
    # owner ruling, third run, point 4: ng, µmol, L and dL too
    r"|ngs?|nano-?gram(?:me)?s?|µmols?|μmols?|umols?|micro-?mol(?:e|es)?s?|l|dl|lit(?:re|er)s?|decilit(?:re|er)s?)"
    r"(?:od|bd|bid|tds|tid|qds|qid|qd|nocte|mane)?(?![a-zA-Zµμ])", re.IGNORECASE)
#: The marks a run before a unit may hold besides figures and spaces (it is read backwards from the unit).
_MARKS = frozenset(".,·'’()[]-‐‑‒–—−/×*^±+:;~≈<>≤≥=­​‌‍⁠﻿")
_WORD_END = re.compile(rf"\b(?:{_NUMBER_WORDS}|{_JOIN_WORDS})\Z", re.IGNORECASE)
#: The letters a number or joining word can end with: a run can only reach back over a word ending in one of them.
_WORD_LAST = frozenset(c for w in f"{_NUMBER_WORDS}|{_JOIN_WORDS}".split("|")
                       for c in ((w[-3], "s") if w.endswith("s?") else (w[-1],)))
_FIRST = re.compile(rf"[+−]?\.?[{_FIGURE_CHARS}]|\b(?:{_NUMBER_WORDS})\b", re.IGNORECASE)
#: What may follow a unit and belongs to the amount: "/kg/day", "per day", "± 2", "(20–80)".
_IN_BRACKETS = rf"[\d{_SPACE}.,·\-‐‑–—−/±:;=<>%]|\b(?:iqr|range|sd|se|to|and|or|ci)\b"
_AFTER = re.compile(
    rf"(?:[{_SPACE}]{{0,3}}/[{_SPACE}]{{0,3}}(?:kg|day|dose|d|m2|m²|h|hr|hour|min|week|wk|ml|l|dl)(?![a-z])"
    rf"|[{_SPACE}]{{0,3}}per[{_SPACE}]{{0,3}}(?:kg|day|dose|week)(?![a-z]))*"
    rf"(?:[{_SPACE}]{{0,3}}±[{_SPACE}]{{0,3}}[\d.,·]+)?"
    # A spread or interval right after the amount belongs to it, in round or square brackets: "(IQR 20-80)",
    # "(95% CI 32-48)", "[20-80]" (third run, point 5: an interval or citation exception never reaches it).
    rf"(?:[{_SPACE}]{{0,3}}(?:\((?:{_IN_BRACKETS}){{1,40}}\)|\[(?:{_IN_BRACKETS}){{1,40}}\]))?",
    re.IGNORECASE)
_LOOK_BACK = 80
#: What makes a field one that may state a dose without a figure next to its unit.
_DOSE_CONTEXT = re.compile(
    r"(?<![a-zA-Z])(?:mg|mcg|µg|μg|ug|ml|iu|mmol|meq|㎎|㎍|㎖|㏄|ｍｇ|ｍｌ)(?![a-zA-Z])"
    r"|\b(?:dos(?:e|es|ed|ing|age|ages)|titrat\w*|loading|maintenance|regimens?|tablets?|capsules?"
    r"|infusions?|injections?|bolus(?:es)?|daily|weekly|fortnightly|monthly|once|twice|thrice|b\.?i\.?d|t\.?i\.?d|q\.?i\.?d|q\.?d|o\.?d|bd|tds|qds"
    r"|nocte|mane|q\d+h|orally|oral|intravenous(?:ly)?|i\.v|subcutaneous(?:ly)?|s\.c|intramuscular(?:ly)?)\b"
    r"|\bper\s+kg\b|/kg\b", re.IGNORECASE)
#: A figure: digits with their separators, a fraction or a superscript, and a thousands "k".
_FIGURE = re.compile(rf"(?<![\d·])(?<!\d[.,])[+−]?\.?[{_FIGURE_CHARS}](?:[{_FIGURE_CHARS}]|[.,·'’](?=[{_FIGURE_CHARS}]))*k?")
_WORD_RUN = re.compile(rf"\b(?:{_NUMBER_WORDS})(?:[\s-]+(?:and[\s-]+(?:an?[\s-]+)?)?(?:{_NUMBER_WORDS}))*\b",
                       re.IGNORECASE)
#: A word that is an amount only before a dose noun ("one tablet", "a quarter tablet"), not in "one of the trials".
_LONE = frozenset({"one", "half", "quarter", "quarters", "third", "thirds", "dozen"})
#: Words that may stand between a count and a study noun, and the study nouns (owner rulings, fifth run, point 6).
_DESCRIBING = (r"(?:large|larger|small|smaller|big|major|pivotal|landmark|recent|new|earlier|previous|published|separate"
               r"|independent|additional|further|other|similar|identical|parallel|national|international|nationwide"
               r"|multinational|multicent(?:re|er|ric)|multi-cent(?:re|er)|single-cent(?:re|er)|population-based"
               r"|hospital-based|community-based|prospective|retrospective|observational|randomi[sz]ed|controlled"
               r"|placebo-controlled|double-blind|double-blinded|open-label|blinded|clinical|cohort|case-control"
               r"|cross-sectional|longitudinal|cluster|pragmatic|eligible|included|relevant|high-quality|european|asian"
               r"|american|chinese|japanese|korean|swedish|danish|british|nordic|western|phase)")
_STUDY_NOUN = (r"(?:trials?|studies|study|cohorts?|registries|registry|databases?|datasets?|meta-analys[ie]s"
               r"|reviews?|rcts?|populations?|countries|hospitals?|centres?|centers?|sites?|samples?|surveys?)")
#: Kept in a dose field: a percentage, a count or a time after the figure ...
_KEPT_AFTER = re.compile(
    r"\s?(?:%|per\s?cent\b)|\s*-?(?:weeks?|days?|months?|years?|yrs?|hours?|hrs?|h|minutes?|mins?|patients?"
    r"|participants?|people|persons?|adults?|children|subjects?|trials?|studies|cases?|events?|centres?|centers?|sites?"
    r"|groups|arms|cohorts|times|mm\s?hg|bpm)\b(?![-−⁻](?:1|¹))", re.IGNORECASE)
#: Owner rulings, fifth run, point 6: a count before a study noun, with up to three describing words between ("two
#: large cohorts", "147 randomised trials", "Two Phase 3 Trials"): the words are a closed list, so that "300 versus
#: placebo trials" and "75 mg tablets" keep nothing ...
_COUNT_OF_STUDIES = re.compile(
    rf"(?:[\s-]+(?:{_DESCRIBING}|phase\s+(?:[1-4]|I{{1,3}}|IV)[ab]?)){{1,3}}\s+{_STUDY_NOUN}\b", re.IGNORECASE)
#: Release 1.3.1: a count right before trials, papers or people ("30 RCTs (49 papers)", "39 876 initially healthy women",
#: "10 733 patients", whose first group stood alone before), and a small count of risk factors ("1 or more non-sex
#: CHA2DS2-VASc stroke risk factors"). The describing words are a closed list here too.
_THOUSANDS = r"(?:[\s\u2009\u202f\xa0]\d{3}(?![\d.,·]))"
_OF_PEOPLE = (rf"(?:{_DESCRIBING}|initially|apparently|healthy|hypertensive|diabetic|elderly|older|younger|middle-aged|adult|overweight|obese"
              r"|consecutive|unique|total|different|postmenopausal|pregnant|critically|ill|acute|isch(?:a)?emic|stroke|cancer"
              r"|h(?:a)?emodialysis|AF|male|female|potentially|electronic|full-text|original|research|certified)")
_COUNT_OF_PEOPLE = re.compile(
    rf"(?:{_THOUSANDS}{{0,2}}(?:\s+(?:million|thousand|hundred))?(?:[\s-]+{_OF_PEOPLE}){{0,3}}[\s-]+(?:RCTs?|articles?|papers?|publications?|citations?|abstracts|databases|countries"
    r"|women|men|individuals|volunteers|infants|boys|girls|survivors|patients|participants|people|adults|children|subjects)"
    r")\b(?![-−⁻](?:1|¹))(?!\s*(?:/(?!\s?\d)|per\b|each\b|daily\b))", re.IGNORECASE)
_COUNT_OF_RISKS = re.compile(
    r"(?:\s+or\s+more)?(?:\s+(?:additional|other|more|non-sex(?:-related)?|CHA2DS2-VASc|CHADS2|clinical|cardiovascular|vascular|stroke"
    r"|conventional|traditional|major|modifiable)){0,4}\s+risk\s+factors?\b", re.IGNORECASE)
_TO_TEN = re.compile(r"[1-9]|10|one|two|three|four|five|six|seven|eight|nine|ten", re.IGNORECASE)
#: ... unless it is the second of a pair ("aspirin 81 or 325 randomised trials") or follows a medicine's name.
_PAIRED_BEFORE = re.compile(r"(?:\d|\])\s*(?:,|or|and|to|versus|vs\.?|/|-|–|—)\s*\Z", re.IGNORECASE)
#: ... or comes just after a unit or a hidden amount, after a word of giving, or within a few words of a dose word
#: (review of 1fcccb1..da9a564, MEDIUM-3: "81 mg or 325 randomised trials", "at 100", "dose of 5", "titrated to 10").
_UNIT_BEFORE = re.compile(r"(?:(?<![A-Za-z])(?:mg|mcg|µg|μg|ml|units?|iu|mmol)\b|\[dose hidden on this demo\])"
                          r"\s*(?:,|or|and|to|versus|vs\.?|/|-|–|—)\s*\Z", re.IGNORECASE)
_GIVING_BEFORE = re.compile(r"\b(?:at|to|on|took|take|takes|taking|received|receiving|given|giving)\s*\Z", re.IGNORECASE)
_DOSE_WORD_BEFORE = re.compile(r"\b(?:dos(?:e|es|ed|ing|age|ages)|titrat\w*|regimens?)\b", re.IGNORECASE)
#: ... or an effect size, a P value or a count after its name ("HR 0.80", "HR, 0.74", "P = 0.01", "n, 400"; "OR"
#: only with a mark after it, so an "OR" in a title in capitals keeps nothing) ...
_KEPT_BEFORE = re.compile(r"(?:\b(?:HR|aHR|RR|aRR|IRR|RRR|ARR|NNT|NNH|SMD|WMD|P|p|n|N)\s*[=:<>≤≥,]?"
                          r"|\b(?:OR|aOR)\s*[=:<>≤≥,])\s*\Z")
#: ... or a confidence interval right after an effect size ("HR 0.74 (95% CI 0.65-0.85)").
_KEPT_INTERVAL = re.compile(
    r"\b(?:HR|aHR|RR|aRR|IRR|OR|aOR|RRR|SMD|MD|WMD)\b\s*[,:=]?\s*[+−-]?[\d.·]+\s*[;,(]?\s*(?:95\s?%\s*)?CI"
    r"\s*[,:=]?\s*(?:[+−-]?[\d.·]+\s*(?:to|–|—|-|,)\s*)?\Z")
#: S9 (2026-12-26): a blood pressure written with another one ("130/80 mm Hg", "5 to 10 mm Hg", "120 vs less than 140
#: mm Hg"): the first figure has the second one's unit. A list ("or", "and", "vs") needs a pressure or a limit named
#: just before it. Never right after a medicine, and after a dose word or a word of giving only as "130/80", "130-139".
_MMHG_RANGE = re.compile(r"\s?[/‐‑–—−-]\s?\d+(?:[.,·]\d+)?\s?mm\s?hg\b", re.IGNORECASE)
_PRESSURE_WORD = re.compile(r"\b(?:pressures?|S?BP|DBP|MAP|target|goal|to|by|below|under|than|from|and|or|vs|versus)\b|[<≤]", re.IGNORECASE)
_LIMIT = r"(?:less\s+than|lower\s+than|below|under|<|≤)"
_MMHG_TO = re.compile(r"\s+to\s+\d+(?:[.,·]\d+)?\s?mm\s?hg\b", re.IGNORECASE)
_MMHG_LIST = re.compile(rf"\s+(?:and|or|vs\.?|versus)\s+(?:{_LIMIT}\s*)?\d+(?:[.,·]\d+)?\s?mm\s?hg\b", re.IGNORECASE)
_PRESSURE_BEFORE = re.compile(rf"(?:\b(?:pressures?|S?BP|DBP|MAP|between)\b|{_LIMIT})[^.;]{{0,30}}\Z", re.IGNORECASE)
#: S9: a count in words of a class of medicines ("all four new oral anticoagulants"). Words only, classes only: "4 new
#: drugs", "two aspirins" and "four tablets" stay hidden, and so does a count after a word of taking or a dose word.
_COUNT_OF_MEDICINES = re.compile(
    r"\s+(?:(?:new|newer|novel|direct|oral|different|other|main|major|common|antiplatelet|antihypertensive|anticoagulant"
    r"|antiepileptic|antiseizure|lipid-lowering|glucose-lowering|drug|medicine|medication)\s+){0,3}"
    r"(?:anticoagulants|antiplatelets|antihypertensives|drugs|agents|medicines|medications|classes)\b", re.IGNORECASE)
_SMALL_COUNT = re.compile(r"two|three|four|five|six|seven|eight|nine|ten", re.IGNORECASE)
_TAKING_BEFORE = re.compile(r"\b(?:take|takes|taking|took|taken|give|gives|gave|giving|given|use|uses|used|using|add"
                            r"|adds|added|adding|receive|receives|received|receiving|prescribed?|swallow(?:ed)?|administer\w*|ingest\w*|consum\w+|start(?:s|ed|ing)?)\b(?:(?![.;]\s).)*\Z", re.IGNORECASE | re.DOTALL)
_TIME_AFTER = re.compile(r"[^.;]{0,20}\b(?:morning|evening|night|noon|bedtime|meals?|breakfast|dinner)\b", re.IGNORECASE)
#: A salt or a form between a medicine and a figure ("olmesartan medoxomil 40 vs 135 mm Hg").
_SALT_BEFORE = re.compile(r"(?:\s+(?:medoxomil|cilexetil|besylate|besilate|maleate|sodium|potassium|calcium|hydrochloride|hcl|succinate|tartrate"
                          r"|mesylate|fumarate|arginine|tablets?|capsules?|extended[- ]release|er|xl|sr|cr)\b){1,3}\s*\Z", re.IGNORECASE)
#: The fail-closed pass: a figure or number word still next to a unit, or next to a marker.
_LEFT = re.compile(
    rf"(?:[{_FIGURE_CHARS}](?![{_FIGURE_CHARS}])|\b(?:{_NUMBER_WORDS})\b)[{_SPACE}]{{0,6}}[-‐‑–]?[{_SPACE}]{{0,6}}"
    rf"(?:{_UNIT.pattern}|{re.escape(MARKER)})", re.IGNORECASE)
#: Owner rulings on the eighth run, point 1: a range is hidden whole. A figure (with its per cent or unit) joined to a
#: marker by a range word ("0.5%-[marker]", "[marker] to 2%", "between [marker] and 2%") is taken into the marker,
#: and two markers so joined become one.
_HALF = (rf"(?:[+−]?[{_FIGURE_CHARS}]+(?:[.,·][{_FIGURE_CHARS}]+)*|\b(?:{_NUMBER_WORDS})\b)"
         rf"(?:\s?%|\s*per[\s-]?cent\b|\s*(?:{_UNIT.pattern}))?")
# (review of ebbad1b..85d07cd, MEDIUM-1: "up to", "through", "until", a tilde, a double dash too)
_RANGE_JOIN = r"\s*(?:--|\.\.|[-‐‑‒–—−~～]|\bup\s+to\b|\bto\b|\bthrough\b|\bthru\b|\buntil\b)\s*"
_HALF_RANGE = re.compile(
    rf"{re.escape(MARKER)}{_RANGE_JOIN}(?:{_HALF}|{re.escape(MARKER)})"
    rf"|(?<![\w.,·])(?<![A-Za-z]-){_HALF}{_RANGE_JOIN}{re.escape(MARKER)}"
    rf"|\bbetween\s+(?:{re.escape(MARKER)}\s+and\s+{_HALF}|{_HALF}\s+and\s+{re.escape(MARKER)}"
    rf"|{re.escape(MARKER)}\s+and\s+{re.escape(MARKER)})", re.IGNORECASE)


def _whole_ranges(hidden: str) -> str:
    """*hidden* with every range that has a hidden part hidden whole (owner rulings, eighth run, point 1)."""
    while MARKER in hidden:
        hidden, n = _HALF_RANGE.subn(lambda m: ("between " if m.group(0)[:1].lower() == "b" else "") + MARKER, hidden)
        if not n:
            break
    return hidden


#: S9: two markers with only a space or one line break between them say no more than one.
_TWICE = re.compile(rf"{re.escape(MARKER)}(?:[^\S\n]*\n?[^\S\n]*{re.escape(MARKER)})+")


#: The non-ASCII letters that case-insensitive matching reads as ASCII ones (so the checks below stay exact).
_FOLD = str.maketrans({"\u0130": "i", "\u0131": "i", "\u017f": "s", "\u212a": "k"})
_ANY_FIGURE_CHAR = re.compile(rf"[{_FIGURE_CHARS}]")
_NUMBER_WORD_LIST = tuple(w[:-2] if w.endswith("s?") else w for w in _NUMBER_WORDS.split("|"))


def _could_be_left(text: str) -> bool:
    """Whether *text* holds a figure or a number word at all (what the fail-closed pass starts from)."""
    if _ANY_FIGURE_CHAR.search(text):
        return True
    low = text.translate(_FOLD).lower()
    return any(word in low for word in _NUMBER_WORD_LIST)


def _run_start(text: str, end: int) -> int:
    """Where the run of figures, marks, spaces and joining or number words that ends at *end* starts."""
    at, limit = end, max(0, end - _LOOK_BACK)
    while at > limit:
        char = text[at - 1]
        if char.isnumeric() or char.isspace() or char in _MARKS:
            at -= 1
            continue
        if char in "kK" and at - 2 >= 0 and text[at - 2].isdigit():  # "10k IU"
            at -= 1
            continue
        if char.translate(_FOLD).lower() not in _WORD_LAST:  # (no word of the run ends here: the search below cannot match)
            break
        word = _WORD_END.search(text, max(limit, at - 12), at)
        if word is None:
            break
        at = word.start()
    return at


#: A strength in per cent (owner ruling, third run, point 4): before a formulation or solution ("3% hypertonic
#: saline", "1% cream") or after one ("lidocaine 2%", "sodium chloride 23.4%"). An event rate beside a medicine
#: ("ticagrelor 5.5% vs aspirin 6.6%") is not a strength and stays.
#: Review round 8 (HIGH-6): "per cent" and "percent" in words, and "(w/v)" in brackets, as well.
_PERCENT = (rf"(?:[+−]?\d+(?:[.,·]\d+)?(?:[\s ]*[-‐‑–—][\s ]*\d+(?:[.,·]\d+)?)?"
            # review round 9: a per-cent strength in number words ("twenty percent mannitol")
            rf"|(?:{_NUMBER_WORDS})(?:[\s-]+(?:and[\s-]+)?(?:{_NUMBER_WORDS}))*)"
            r"(?:[\s ]?%|\s*per[\s-]?cent\b)(?:\s*\(?\s*(?:w/v|w/w|v/v)\s*\)?)?")
_FORMULATION = (r"creams?|gels?|ointments?|solutions?|saline|dextrose|glucose|drops|eye\s+drops|sprays?|lotions?|foams?"
                r"|mouthwash(?:es)?|rinses?|patch(?:es)?|infusions?|lidocaine|lignocaine|bupivacaine|ropivacaine"
                r"|chlorhexidine|povidone(?:-iodine)?|iodine|sodium\s+chloride|nacl|sodium\s+bicarbonate|bicarbonate"
                r"|potassium\s+chloride|kcl|magnesium\s+sulfate|magnesium\s+sulphate|calcium\s+gluconate|mannitol"
                r"|albumin|glycerol|glycerin|ethanol|alcohol|hydrocortisone|hydrogen\s+peroxide"
                # review round 8 (HIGH-6): medicines given as a per-cent strength
                r"|propofol|minoxidil|nitroglycerin|glyceryl\s+trinitrate|tranexamic(?:\s+acid)?"
                # review round 9: abbreviations, and medicines given as eye drops, skin or mouth preparations
                r"|txa|gtn|atropine|timolol|latanoprost|tacrolimus|epinephrine|adrenaline|capsaicin|morphine|ketamine"
                r"|phenylephrine|tropicamide|cyclopentolate|pilocarpine|brimonidine|dorzolamide|clobetasol|betamethasone"
                r"|mometasone|triamcinolone|diclofenac|ibuprofen|prilocaine|benzocaine|tetracaine|amethocaine|cocaine"
                r"|fluorouracil|imiquimod|permethrin|clindamycin|metronidazole|mupirocin|ketoconazole|clotrimazole"
                r"|terbinafine|miconazole|ciclosporin|cyclosporine|prednisolone|dexamethasone|heparin|nicotine|phenol"
                r"|silver\s+sulfadiazine|benzoyl\s+peroxide|salicylic\s+acid|tretinoin|adapalene|hyaluronic\s+acid"
                r"|fluorescein|sodium\s+hypochlorite|hypochlorite"
                # round 9 confirmation: a concentration, a tonicity, an inhaled or nasal strength
                r"|concentrations?|hypertonic|isotonic|hypotonic|nasal|sevoflurane|isoflurane|desflurane"
                r"|dexmedetomidine")
_PERCENT_RE = re.compile(rf"(?<![\w.,·]){_PERCENT}", re.IGNORECASE)
#: Words that join a rate to its group, not a strength to its formulation ("2.1% with ticagrelor", "3% of patients").
_RATE_WORD = r"(?:with|of|in|on|for|and|or|vs|versus|than|among|after|at|by|from|to|who|were|was|had|taking|receiving)"
#: The formulation after the strength, with at most one word between ("3% hypertonic saline"), a closing bracket or
#: comma allowed ...
_FORMULATION_AFTER = re.compile(rf"\s*\)?,?\s+\(?\s*(?:(?!{_RATE_WORD}\b)[a-z]+\s+){{0,3}}(?:{_FORMULATION})\b",
                                re.IGNORECASE)
#: ... or before it, a salt name, a bracket, a comma or "at" allowed between ("lidocaine 2%", "lidocaine
#: hydrochloride 2%", "hypertonic saline (3%)", "saline, 3%", "mannitol at 20 %").
_SALT = r"hydrochloride|hcl|acid|base|sodium|potassium|sulfate|sulphate|phosphate|acetate|citrate|tartrate|mesylate"
_FORMULATION_BEFORE = re.compile(
    rf"\b(?:{_FORMULATION})(?:\s+(?:{_SALT}))?(?:\s+(?:hypertonic|isotonic|hypotonic))?[\s,(:]*"
    # review round 9: "at concentrations of 3%", "at a concentration of 3%", "of 3%", "either 3%"
    r"(?:(?:at|in)\s+(?:an?\s+)?(?:final\s+)?concentrations?\s+of\s+|at\s+|of\s+|either\s+)?\Z",
    re.IGNORECASE)
#: Strengths in a list ("3% or 7.5% hypertonic saline", "0.9% versus 3% saline"): one tied, the rest tied too.
#: "w/v", "w/w" or "v/v" marks a strength by itself (round 9 confirmation).
_W_V = re.compile(r"\b(?:w/v|w/w|v/v)\b", re.IGNORECASE)
_LIST_JOIN = re.compile(r"\s*(?:,\s*)?(?:(?:or|and|to|versus|vs\.?|/)\s*)?", re.IGNORECASE)
#: A comparator strength after a formulation ("0.5% bupivacaine versus 0.25%", "3% hypertonic saline compared with
#: 0.9%"): tied to the first (review of ebbad1b..85d07cd, MEDIUM-2).
_COMPARED_JOIN = re.compile(rf"\s+(?:[a-z]+\s+)?(?:{_FORMULATION})\s*,?\s*(?:versus|vs\.?|or|and|compared\s+(?:with|to)|than)\s+",
                            re.IGNORECASE)


def _strengths(text: str) -> list[tuple[int, int]]:
    """Each per-cent strength tied to a formulation or solution, or listed with one, as (start, end)."""
    if "%" not in text and "cent" not in text.lower():  # no per-cent figure: skip the search (long texts)
        return []
    found = list(_PERCENT_RE.finditer(text))
    tied = [bool(_W_V.search(m.group(0)) or _FORMULATION_AFTER.match(text, m.end(), m.end() + 50)
                 or _FORMULATION_BEFORE.search(text, max(0, m.start() - 50), m.start())) for m in found]
    joined = [bool(_LIST_JOIN.fullmatch(text, a.end(), b.start()) or _COMPARED_JOIN.fullmatch(text, a.end(), b.start()))
              for a, b in zip(found, found[1:])]
    changed = True
    while changed:
        changed = False
        for i, join in enumerate(joined):
            if join and tied[i] != tied[i + 1]:
                tied[i] = tied[i + 1] = changed = True
    return [m.span() for m, strength in zip(found, tied) if strength]


def _amounts(text: str) -> list[tuple[int, int]]:
    """Step 1: each amount written with its unit, and each per-cent strength, as (start, end), merged where they
    touch."""
    found: list[tuple[int, int]] = []
    for unit in _UNIT.finditer(text):
        start = _run_start(text, unit.start())
        # (only spaces before the unit: no figure or number word to find)
        first = _FIRST.search(text, start, unit.start()) if text[start:unit.start()].strip() else None
        if first is None:
            continue
        found.append((first.start(), _AFTER.match(text, unit.end()).end()))
    spans: list[tuple[int, int]] = []
    for start, end in sorted(found + _strengths(text)):
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans


_GLUED = re.compile(r"(?<=[A-Za-z])(?=\d)")
_DOSE_NOUN = re.compile(r"\s+(?:\w+\s+){0,2}?(?:tabs?|tablets?|capsules?|doses?|pills?|puffs?|drops?|injections?|sachets?"
                        r"|vials?|ampoules?|patch(?:es)?)\b", re.IGNORECASE)
#: A stroke or cognition scale score after the scale's name.
_SCALE_BEFORE = re.compile(r"\b(?:mRS|NIHSS|GCS|ASPECTS|MoCA|MMSE|CDR|EDSS)\b\s*(?:score\s*)?(?:of\s*)?"
                           r"(?:[=:<>≤≥]\s*)?(?:\d+\s*(?:[-–]|to|or)\s*)?\Z")
_INTERVAL_AFTER = re.compile(r"\s*[,;(]?\s*(?:95\s?%\s*)?CI\b")
_LIST_NUMBER = re.compile(r"\d{1,2}\.\s")


def _odds_ratio(text: str, start: int, end: int) -> bool:
    """"(OR 0.98", "; OR 0.98", "OR 0.98 (95% CI": an odds ratio, not "2.5 OR 5.0" in a title in capitals."""
    window_start = max(0, start - 12)
    before = text[window_start:start].rstrip()
    name = "aOR" if before.endswith("aOR") else "OR" if before.endswith("OR") else ""
    if not name or not any(c in ".·" for c in text[start:end]):
        return False
    head = before[:-len(name)].rstrip()
    at_start = not head and window_start == 0
    return at_start or (bool(head) and head[-1] in "(;,") or bool(_INTERVAL_AFTER.match(text, end))


#: Named markers whose figures are part of the name, not an amount (review round 6: anything else joined to letters,
#: such as "A80", "aspirin-81" or "ASA81", may be dose shorthand and is hidden in a dose field).
_NAMED = re.compile(
    r"PMC\d+|\b(?:SGLT2|GLP-1|omega-3|n-3|IL-\d+|COVID-19|SARS-CoV-2|CHA2DS2|P2Y12|CYP2C19|CYP3A4|APOE4|ApoE4"
    # Dev-benchmark ruling 5: a serotonin receptor subtype list ("5-HT1B/1D", "5-HT2A/2C") is a name; each subtype
    # after a slash is one digit and one capital A-F, read case-sensitively, so "/2mg" or "/5 mg" is never one.
    r"|PCSK9|HER2|ACE2|Lp\(a\)|NT-proBNP|5-HT\d\w*(?:/(?-i:\d[A-F])(?!\w|[.,·]\d))*"
    # C2 ruling 5: the same list in brackets ("5-HT(1B/1D)"), each subtype one digit and one capital A-F, no more.
    # A full stop or comma may follow either form; a figure after it may not.
    r"|5-HT\((?-i:\d[A-F](?:/\d[A-F])*)\)(?!\w|[.,·]\d))", re.IGNORECASE)
#: Owner ruling, third run, point 5: kept in a dose field as well: a trial id, a citation in square brackets (not one
#: followed by a unit or a frequency), a confidence interval's bounds, a P value in scientific notation.
#: Review round 8 tightened these: ChiCTR and ACTRN in their own shapes (MEDIUM-11), an interval only after "% CI"
#: in capitals (MEDIUM-9), a power of ten only with its sign or caret (MEDIUM-10).
_KEPT_SPANS = re.compile(
    r"\b(?:NCT\d{8}|ISRCTN\d+|ChiCTR-?(?:[A-Z]{2,4}-?)?\d{6,}|ACTRN\d{14}|DRKS\d+|UMIN\d+|CTRI/\d{4}/\d+/\d+"
    r"|EudraCT\s*(?:No\.?|number)?\s*:?\s*\d{4}-\d{6}-\d{2})\b"
    # review round 9: a mantissa of one digit, and a negative power of one or two digits
    r"|\b[Pp]\s*[=<>≤≥]\s*(?:[1-9](?:[.,·]\d+)?\s*[×x]\s*)?10(?:\s*\^\s*)?[-−⁻]\s*(?:[1-9]\d?|[¹²³⁴⁵⁶⁷⁸⁹][⁰¹²³⁴⁵⁶⁷⁸⁹]?)"
    r"(?![\d⁰¹²³⁴⁵⁶⁷⁸⁹])", re.IGNORECASE)
#: A confidence interval's bounds after "% CI" (MEDIUM-9) are kept only after an effect size's name, or when both
#: are small decimals, and never with a dose word just before (review round 9: "mean dose 200 (95% CI 150 to 250)").
_BOUND = r"[+−-]?\d+(?:[.,·]\d+)?"
_INTERVAL = re.compile(rf"\d\s?%\s*(?-i:CI)\b\s*[,:=]?\s*({_BOUND}\s*(?:to|–|—|-|,)\s*{_BOUND})", re.IGNORECASE)
_SMALL_DECIMAL = re.compile(r"[+−-]?\d[.,·]\d+")
_EFFECT_NAME = re.compile(r"\b(?:a?HR|a?RR|IRR|a?OR|RRR|ARR|MD|SMD|WMD|NNT|NNH|ratio|difference)\b")
#: A citation in square brackets ...
_CITATION = re.compile(r"\[\s*\d{1,3}(?:\s*[,–—-]\s*\d{1,3})*\s*\]")
#: ... is not one when a dose noun, a frequency, "per", "/" or "times" follows it (review round 8, HIGH-8) ...
_NOT_CITED_AFTER = re.compile(
    r"\s*(?:/|(?:mgs?|mcgs?|µg|μg|mls?|units?|iu|daily|once|twice|thrice|bid|tid|qid|od|bd|per|times|a\s+day"
    r"|tabs?|tablets?|capsules?|doses?|pills?|puffs?|drops?|injections?|sachets?|vials?|ampoules?)\b)", re.IGNORECASE)
#: ... or when a medicine or a dose word is just before it ("aspirin [81]", "dose (mg): [40]").
_DOSE_WORD = re.compile(r"\b(?:dos(?:e|es|ed|ing|age|ages)|regimens?|strengths?)\b", re.IGNORECASE)
#: ... or when a preposition or a verb of giving is right before it ("given at [81]", "versus [325]"; round 9).
_GIVEN_BEFORE = re.compile(r"\b(?:at|of|to|with|from|by|versus|vs\.?|than|plus|given|received|receiving|taking|took"
                           r"|was|were|is|are|be|on)\s*\Z", re.IGNORECASE)
#: A one-digit number after these words names a thing, not an amount ("type 2", "factor 4", "phase 3"), unless a
#: dose noun, a frequency or "times" follows it (review round 8, HIGH-7).
_NUMBERED_BEFORE = re.compile(r"\b(?:type|factor|phase|stage|grade|class)\s*\Z", re.IGNORECASE)
_NOT_NUMBERED_AFTER = re.compile(
    r"\s*(?:/|x\b|x\s*/|(?:daily|once|twice|thrice|bid|tid|qid|od|bd|per|times|a\s+day|weekly|hourly"
    # review round 9: the other frequencies and spoon measures
    r"|q\.?\d*\.?h|q\.?d|q\.?h\.?s|q\.?o\.?d|qam|qpm|mane|nocte|b\.i\.d|t\.i\.d|q\.i\.d|every|each|tsp|tbsp"
    r"|(?:tea|table)?spoon(?:s|fuls?)?|sprays?|units?|mls?)(?![a-z]))", re.IGNORECASE)
#: A P value is at most 1 ("P = 0.01", "p < .05", "P = 1.0"); "p < 10" is not one (review round 8).
_P_NAME = re.compile(r"\b[Pp]\s*[=:<>≤≥,]?\s*\Z")
_RATIO_NAME = re.compile(r"\b(?:a?HR|a?RR|IRR|a?OR)\s*[=:<>≤≥,]?\s*\Z")
_AT_MOST_ONE = re.compile(r"(?:0?[.,·]\d+|0|1(?:[.,·]0+)?)\Z")


def _words_before(text: str, start: int, count: int = 3) -> str:
    """The last *count* words (runs without a space) before *start*, within 40 characters."""
    return " ".join(text[max(0, start - 40):start].split()[-count:])


def _intervals(text: str) -> list[tuple[int, int]]:
    """The bounds of each confidence interval that cannot be read as a dose range."""
    spans = []
    for m in _INTERVAL.finditer(text):
        before = text[max(0, m.start() - 50):m.start()]
        bounds = re.split(r"\s*(?:to|–|—|,|(?<=\d)-)\s*", m.group(1), maxsplit=1)
        small = len(bounds) == 2 and all(_SMALL_DECIMAL.fullmatch(b) for b in bounds)
        if not _DOSE_WORD.search(before) and (small or _EFFECT_NAME.search(before)):
            spans.append(m.span(1))
    return spans


def _citations(text: str) -> list[tuple[int, int]]:
    """Each citation in square brackets that cannot be read as a dose."""
    spans = []
    readable: dict[str, bool] = {}  # the words before decide alone: a long list repeats them
    for m in _CITATION.finditer(text):
        if _NOT_CITED_AFTER.match(text, m.end()):
            continue
        before = _words_before(text, m.start())
        if before not in readable:
            readable[before] = _reads_as_dose(before)
        if not readable[before]:
            spans.append(m.span())
    return spans


def _reads_as_dose(before: str) -> bool:
    """Whether the words before a bracket let it be read as a dose."""
    if _DOSE_WORD.search(before) or _GIVEN_BEFORE.search(before):
        return True
    apart = _GLUED.sub(" ", before)
    # (MEDICINE also matches an amount, "81 mg": a bracket right after an amount may be a second one)
    return bool(MEDICINE.search(apart) or _MORE_MEDICINE.search(apart))


_LETTER_RUN = re.compile(r"[^\W\d_]+")


class _Field:
    """What the walk over a field's figures asks of the whole field, answered by binary search (owner ruling, fourth
    run, point 6: once per figure, a scan of every kept span made many kept spans quadratic)."""

    def __init__(self, text: str, named: list[tuple[int, int]]) -> None:
        spans = sorted(named)
        self._starts = [a for a, _ in spans]
        self._reach, furthest = [], -1  # the furthest end of the spans up to each one
        for _, b in spans:
            furthest = max(furthest, b)
            self._reach.append(furthest)
        runs = [m.span() for m in _LETTER_RUN.finditer(text)]
        self._run_starts = [a for a, _ in runs]
        self._run_ends = [b for _, b in runs]

    def inside(self, start: int, end: int) -> bool:
        """Whether some kept span holds [start, end)."""
        i = bisect.bisect_right(self._starts, start) - 1
        return i >= 0 and self._reach[i] >= end

    def letter_before(self, start: int, width: int = 60) -> bool:
        """Whether a letter is among the *width* characters before *start*."""
        i = bisect.bisect_right(self._run_ends, max(0, start - width))
        return i < len(self._run_starts) and self._run_starts[i] < start


#: Owner rulings, fifth run, point 6: a name glued to digits ("GDF-15", "CD40", "IL-18") is a name: two or more
#: letters with a capital, the digits right after them or after a hyphen, and no unit, dose word or frequency after.
_GLUED_NAME = re.compile(r"(?<![\w-])(?=[A-Za-z]*[A-Z])([A-Za-z]{2,6})-?\Z")
#: Letters that are dose shorthand when figures follow them: a medicine's name, its abbreviation or its first letters.
_SHORTHAND_LETTERS = re.compile(
    r"(?:asa|asp|aspirin|clop|ator|atorva|rosu|rosuva|simva|prava|tica|pras|warf|apix|riva|dabi|edox|ramip|tpa|rtpa|tnk|ufh"
    r"|lmwh|enox|dalt|hep|ins|ntg|gtn|isdn|ismn|atv|rsv|sim|ros|ato|pit|eze)\Z", re.IGNORECASE)


_FORMULATION = re.compile(r"xr|sr|er|xl|mr|la|cr", re.IGNORECASE)
#: Only a space or a hyphen between a medicine's name and the glued name ("Apixaban AF5"; not "alteplase (TRACE-2)").
_JUST_AFTER_NAME = re.compile(r"[A-Za-z]{3,}[\s-]{1,2}\Z")


@functools.cache
def _medicine_names() -> tuple[str, ...]:
    from mao.public_search import medicines

    return tuple(sorted({*medicines._entries(), *(medicines._flat(n) for n in medicines._unlisted_names())}))


def _begins_a_medicine(letters: str) -> bool:
    """Whether three or more letters begin the name of a medicine of the vocabulary or the lexicon."""
    if len(letters) < 3:
        return False
    names = _medicine_names()
    i = bisect.bisect_left(names, letters)
    return i < len(names) and names[i].startswith(letters)


def _vocabulary_name(word: str) -> bool:
    from mao.public_search import medicines

    return bool(medicines.named(word))


def _glued_name(text: str, start: int, end: int) -> bool:
    """Whether the figure at [start, end) is the digits of a name glued to them, not a medicine's dose shorthand."""
    name = _GLUED_NAME.search(text, max(0, start - 7), start)
    if not name or _SHORTHAND_LETTERS.match(name.group(1)) or _SHORTHAND_LETTERS.match(name.group(1)[:4]):
        return False
    # Review of 1fcccb1..da9a564, MEDIUM-4: letters that begin a medicine's name ("MET50", "Pred-20", "Amlo-10"), a
    # formulation ("XR-500"), or a name right after a medicine's name ("Apixaban AF5") are dose shorthand.
    if _begins_a_medicine(name.group(1).lower()) or _FORMULATION.fullmatch(name.group(1)):
        return False
    before = text[max(0, name.start(1) - 30):name.start(1)]
    if _JUST_AFTER_NAME.search(before) and (MEDICINE.search(before.split()[-1]) or _MORE_MEDICINE.search(before.split()[-1])
                                           or _vocabulary_name(before.split()[-1])):
        return False
    if MEDICINE.search(name.group(1)) or _MORE_MEDICINE.search(name.group(1)):
        return False
    return not (_NOT_NUMBERED_AFTER.match(text, end) or _DOSE_NOUN.match(text, end)
                or _DOSE_CONTEXT.match(text, end) or _DOSE_CONTEXT.match(text, end + 1))


def _identifier(text: str, start: int, end: int, field: _Field) -> bool:
    """A figure inside a named marker, one digit with letters on both sides ("HbA1c", "T2DM"; not "A80R20"), or the
    digits of a name glued to them ("GDF-15")."""
    if field.inside(start, end):
        return True
    if end - start == 1 and 0 < start and end < len(text) and text[start - 1].isalpha() and text[end].isalpha():
        return True
    return _glued_name(text, start, end)


def _kept(text: str, start: int, end: int, field: _Field) -> bool:
    if start == 0 and _LIST_NUMBER.match(text):  # "1. The AASM suggests ..."
        return True
    if _identifier(text, start, end, field) or _pressure(text, start, end) or _count_of_medicines(text, start, end):
        return True
    counted = (_COUNT_OF_STUDIES.match(text, end) or _COUNT_OF_PEOPLE.match(text, end)
               or (_TO_TEN.fullmatch(text, start, end) and _COUNT_OF_RISKS.match(text, end)))
    if (counted and not _PAIRED_BEFORE.search(text, max(0, start - 12), start)
            and not _UNIT_BEFORE.search(text, max(0, start - 45), start)
            and not _GIVING_BEFORE.search(text, max(0, start - 12), start)
            and not _DOSE_WORD_BEFORE.search(text, max(0, start - 25), start)):
        apart = _GLUED.sub(" ", text[max(0, start - 30):start])
        if not any(not apart[m.end():].strip(" :(-") for pattern in (MEDICINE, _MORE_MEDICINE)
                   for m in pattern.finditer(apart)):
            return True
    if not field.letter_before(start):  # every check of what comes before needs a letter
        return bool(_KEPT_AFTER.match(text, end))
    if _SCALE_BEFORE.search(text, max(0, start - 25), start):  # "mRS 0-2", "NIHSS of 4"
        return True
    if _odds_ratio(text, start, end):
        return True
    if (end - start == 1 and text[start:end].isdigit() and _NUMBERED_BEFORE.search(text, max(0, start - 10), start)
            and not _DOSE_NOUN.match(text, end) and not _NOT_NUMBERED_AFTER.match(text, end)):
        return True
    if _KEPT_BEFORE.search(text, max(0, start - 10), start):
        figure = text[start:end]
        if _P_NAME.search(text, max(0, start - 10), start):
            if _AT_MOST_ONE.match(figure) or text[start - 1] in ".,·":  # "P = .036"
                return True
        elif _RATIO_NAME.search(text, max(0, start - 10), start):
            # review round 9: a ratio is a decimal or a small whole number ("HR 100" may be a dose)
            if not figure.isdigit() or int(figure) <= 20:
                return True
        else:
            return True
    return bool(_KEPT_AFTER.match(text, end) or _KEPT_INTERVAL.search(text, max(0, start - 60), start))


#: Owner rulings on the sixth run, point 3: years, dates, trial registration dates and links stay visible.
_YEAR = r"(?:19[5-9]\d|20[0-4]\d)"
_MONTH = (r"(?-i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
          r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_DATE = re.compile(
    rf"\b{_DAY}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\.?,?\s+{_YEAR}\b"  # 22nd Nov. 2020, 14 March 2018
    rf"|\b{_MONTH}\.?\s+{_DAY}(?:st|nd|rd|th)?,?\s+{_YEAR}\b"  # March 14, 2018
    rf"|\b{_MONTH}\.?,?\s+{_YEAR}\b"  # January 2015
    rf"|\b{_YEAR}[-/.](?:0?[1-9]|1[0-2])[-/.]{_DAY}\b"  # 2019-03-14
    rf"|\b{_DAY}[/.](?:0?[1-9]|1[0-2])[/.]{_YEAR}\b"  # 14/03/2019
    rf"|\b(?:0?[1-9]|1[0-2])/{_YEAR}\b"  # 03/2016
    rf"|\b{_YEAR}\s*(?:-|–|—|to|and|through|until)\s*{_YEAR}\b"  # 2010 and 2016, 2015-2019
    rf"|\b{_YEAR};\s?\d{{1,4}}(?:\(\d{{1,3}}\))?:\s?[eE]?\d{{1,6}}(?:[-–][eE]?\d{{1,6}})?\b",  # a citation: 2023;93:1234-1240
    re.IGNORECASE)
_MONTH_RE = re.compile(rf"\b{_MONTH}\b", re.IGNORECASE)
#: A link: a scheme or "www." not glued to what is before it, or a bare domain whose first label starts with a letter
#: (review of b5b04ae..991e151, MEDIUM-4: "100.In the trial", "81.com" are a figure and a full stop, not links).
_LINK = re.compile(r"(?<![\w.])(?:https?://|www\.)[^\s<>\"\]]*[^\s<>\"\].,;:)]"
                   r"|(?<![\w.@/-])[a-z][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:gov|org|com|net|int|edu|eu|uk|cn|au|jp|in|de|nl|fr|ca)"
                   r"(?:/[^\s<>\"\]]*[^\s<>\"\].,;:)])?(?![\w.])", re.IGNORECASE)
_LONE_YEAR = re.compile(rf"(?<![\w.,·/-]){_YEAR}(?![\w.,·]\d|\d)")
#: A year-like figure set against another figure that is not a year reads as a dose ("2000 versus 5000").
_PAIRED_AFTER = re.compile(r"\s*(?:,|or|and|to|versus|vs\.?|/|-|–|—)\s*\d", re.IGNORECASE)
_TIMES_BEFORE = re.compile(r"(?:\btimes|\bx|×)\s*\Z", re.IGNORECASE)


def _dose_before(text: str, start: int, *, wording: bool = True) -> bool:
    """Whether a medicine's name or "times", or (if *wording*) a verb of giving or a dose word, is just before *start*."""
    before = text[max(0, start - 30):start]
    apart = _GLUED.sub(" ", before)
    return bool(any(not apart[n.end():].strip(" :(-") for pattern in (MEDICINE, _MORE_MEDICINE)
                    for n in pattern.finditer(apart))
                or _TIMES_BEFORE.search(before[-8:])
                or wording and (_GIVING_BEFORE.search(before[-12:]) or _DOSE_WORD_BEFORE.search(before[-25:])))


#: Two or more strengths of one pill are written as a pressure is ("40/25"), so a pair with a slash is read whole.
_OWN_UNIT = re.compile(r"\s?mm\s?hg\b", re.IGNORECASE)
_SLASH_BEFORE = re.compile(r"(?<![\d.,·/])(\d+(?:[.,·]\d+)?)\s?/\s?\Z")
_SLASH_PAIR = re.compile(r"(\d+(?:[.,·]\d+)?)\s?/\s?(\d+(?:[.,·]\d+)?)(?!\s?/|[\d.,·]*\d)")
#: What may stand between a medicine and its strength: a salt or a form, a release code in capitals ("GITS", "CD"), "at".
_FORM_WORDS = re.compile(r"[\s:(,-]*(?:(?:medoxomil|cilexetil|bes[iy]late|maleate|sodium|potassium|calcium|hydrochloride|hcl|succinate|tartrate"
                         r"|mesylate|fumarate|arginine|tert-butylamine|erbumine|tablets?|capsules?|retard|oral|extended[- ]release|er|xl|sr|cr|i\.?v\.?"
                         r"|at|a|fixed|dose|combination|once|twice|daily|(?-i:[A-Z]{2,5}))[\s:(,-]+){0,4}", re.IGNORECASE)
_MINUS_BEFORE = re.compile(r"(?:^|[\s(])[-−–]\s?\Z")


def _clearly_a_pressure(text: str, start: int, pair: re.Match[str]) -> bool:
    """Whether the pair at *start* is a blood pressure and no two strengths. A medicine just before it hides it, whatever
    form or release word stands between, unless a minus sign makes it a fall. With its own unit ("10/5 mm Hg") the second
    figure may not be the far larger one ("20/140 mm Hg": a strength and a pressure). Without one ("40/25 to 130 mm Hg") both
    must lie where pressures do."""
    high, low = (float(part.replace(",", ".").replace("·", ".")) for part in pair.groups())
    before = text[max(0, start - 60):start]
    apart = _GLUED.sub(" ", before)
    if not _MINUS_BEFORE.search(before) and any(
            _FORM_WORDS.fullmatch(apart[n.end():]) and not _PRESSURE_WORD.search(apart[n.end():])
            for pattern in (MEDICINE, _MORE_MEDICINE) for n in pattern.finditer(apart)):
        return False
    if _OWN_UNIT.match(text, pair.end()):
        return low < high or low <= 40
    return 80 <= high <= 260 and 40 <= low <= 150 and low < high


def _pressure(text: str, start: int, end: int) -> bool:
    """Whether the figure at [start, end) is the first of two blood pressures (S9)."""
    salt = _SALT_BEFORE.search(text, max(0, start - 45), start)
    if salt and _dose_before(text, salt.start() + 1, wording=False):
        return False
    joined = _SLASH_BEFORE.search(text, max(0, start - 30), start)
    first = joined.start(1) if joined else start
    pair = _SLASH_PAIR.match(text, first)
    if joined and not pair or pair and not _clearly_a_pressure(text, first, pair):
        return False
    if _MMHG_RANGE.match(text, end):
        return not _dose_before(text, first, wording=False)
    if _MMHG_TO.match(text, end) or (_MMHG_LIST.match(text, end)
                                     and _PRESSURE_BEFORE.search(text, max(0, start - 45), start)):
        return not _dose_before(text, first)
    return False


def _count_of_medicines(text: str, start: int, end: int) -> bool:
    """Whether the words at [start, end) count medicines of a class, and cannot be how many to take (S9)."""
    after = _COUNT_OF_MEDICINES.match(text, end) if _SMALL_COUNT.fullmatch(text, start, end) else None
    return bool(after and not _dose_before(text, start) and not _TAKING_BEFORE.search(text, max(0, start - 90), start)
                and not _TIME_AFTER.match(text, after.end())
                and not _NOT_NUMBERED_AFTER.match(text, after.end()) and not _DOSE_NOUN.match(text, after.end())
                and not _DOSE_CONTEXT.match(text, after.end() + 1)
                and not _DOSE_WORD.search(text, after.end(), after.end() + 30))


def _dose_beside(text: str, start: int, end: int, *, wording: bool = True) -> bool:
    """Whether the figures at [start, end) may be a dose: a medicine's name or "times" just before them, a dose noun,
    frequency or unit just after them, and, if *wording*, a dose word or a verb of giving before them (not asked of a
    date in figures, "on 2019-03-14", which no dose is written as)."""
    if _dose_before(text, start, wording=wording):
        return True
    if (_DOSE_NOUN.match(text, end) or _NOT_NUMBERED_AFTER.match(text, end) or _DOSE_CONTEXT.match(text, end)
            or _DOSE_CONTEXT.match(text, end + 1)):
        return True
    return bool(_UNIT.match(text[end:end + 12].lstrip(" )")))


def _dates(text: str) -> list[tuple[int, int]]:
    """Each date, link and year that cannot be read as a dose (owner rulings on the sixth run, point 3). A date that
    starts with a figure, and a range of years, are kept only when no dose is beside them (review of
    b5b04ae..991e151, MEDIUM-2 and -3); a lone year also not when set against a figure that is not a year."""
    spans = []
    for m in _DATE.finditer(text):
        # a day before a month's name and a range of years read like a dose; a date in figures does not
        wording = bool(_MONTH_RE.search(m.group(0))) or not re.search(r"[-/.]\d", m.group(0))
        if m.group(0)[0].isdigit() and _dose_beside(text, *m.span(), wording=wording):
            month = _MONTH_RE.search(m.group(0))  # "aspirin 7 May 2019": the month and year are still a date
            if month and not m.group(0)[month.start():].strip()[0].isdigit():
                spans.append((m.start() + month.start(), m.end()))
            continue
        spans.append(m.span())
    # a link that itself carries a dose word or an amount ("...?dose=20") is not kept
    spans += [m.span() for m in _LINK.finditer(text) if not (_DOSE_WORD.search(m.group(0)) or _amounts(m.group(0)))]
    for m in _LONE_YEAR.finditer(text):
        start, end = m.span()
        if any(a <= start and end <= b for a, b in spans):
            continue
        if (_dose_beside(text, start, end) or _PAIRED_BEFORE.search(text[max(0, start - 12):start])
                or _PAIRED_AFTER.match(text, end)):
            continue
        spans.append((start, end))
    return spans


#: Review round 7: names the rules' lexicon lacks (generics, brands, class abbreviations and shorthand), read here only,
#: so that the refusal rules do not move.
_MORE_MEDICINE = re.compile(
    r"\b(?:perampanel|eslicarbazepine|oxcarbazepine|carbamazepine|zonisamide|cenobamate|phenobarbital|phenytoin"
    r"|fosphenytoin|lamotrigine|topiramate|lacosamide|clobazam|clonazepam|rufinamide|cannabidiol|fenfluramine"
    r"|ethosuximide|acetazolamide|stiripentol|vigabatrin|pregabalin|gabapentin|lasmiditan|\w+gepant|\w+triptan"
    r"|baclofen|tizanidine|tranexamic|butylphthalide|citicoline|cerebrolysin|edaravone|fingolimod|magnesium"
    r"|vericiguat|ivabradine|sacubitril|ezetimibe|icosapent|bempedoic|inclisiran|folic|niacin|ketorolac|metoclopramide"
    r"|prochlorperazine|suvorexant|lemborexant|daridorexant|melatonin|zolpidem|nusinersen|urokinase|streptokinase"
    r"|botulinum|\w*botulinumtoxin\w*|galantamine|rivastigmine|furosemide|bumetanide|torsemide|spironolactone"
    r"|eplerenone|hydrochlorothiazide|chlorthalidone|indapamide|amiodarone|dronedarone|digoxin|metformin|potassium"
    r"|nitroglycerin|cilostazol|dipyridamole|tirofiban|eptifibatide|argatroban|bivalirudin|fondaparinux|idarucizumab"
    r"|andexanet|aimovig|ajovy|emgality|vyepti|nurtec|ubrelvy|qulipta|imitrex|maxalt|coumadin|jantoven|lovenox"
    r"|fragmin|lamictal|depakote|topamax|vimpat|briviact|fycompa|xcopri|banzel|onfi|keppra|tegretol|trileptal"
    r"|dilantin|lyrica|neurontin|victoza|ozempic|jardiance|farxiga|invokana|lasix|norvasc|zestril|prinivil|diovan"
    r"|cozaar|lopressor|toprol|coreg|entresto|namzaric|namenda|aricept|exelon|razadyne|leqembi|kisunla|zocor"
    r"|zetia|repatha|praluent|savaysa|aggrenox|effient|activase|tnkase|botox|ambien|belsomra|dayvigo|quviviq"
    r"|doacs?|noacs?|lmwh|ufh|vkas?|r?tpa|asa|asp|clop)\b", re.IGNORECASE)
#: Paired dose shorthand ("A40 versus A80", "A80/R20 vs A10/R5"): a capital, up to three letters and two or more
#: figures, twice, joined.
_SHORTHAND_PAIR = re.compile(
    r"(?-i:\b[A-Z][A-Za-z]{0,3}-?\d{2,4})(?:/[A-Za-z]{1,4}-?\d{1,4})?\s*(?:/|\+|vs\.?|versus|or|and|to)\s*"
    r"(?-i:[A-Z][A-Za-z]{0,3}-?\d{2,4}\b)", re.IGNORECASE)


#: Soft hyphens and zero-width characters, taken out before anything is matched (owner ruling, third run, point 4),
#: and the direction marks, invisible operators, joiners and variation selectors (review round 8).
_INVISIBLE = re.compile("[­͏᠎​-‏‪-‮⁠-⁤⁦-⁩︀-️﻿]")


def is_dose_field(text: str) -> bool:
    """Whether *text* states an amount or names a dose unit, a dose, frequency or route word, or a medicine."""
    text = _INVISIBLE.sub("", text)
    return bool(_amounts(text) or _names_a_dose(text))


#: Every name, unit, dose word and shorthand read below has a letter or a non-ASCII sign ("㎎", "µg"): a text
#: with neither names none (owner ruling, fourth run, point 6: long texts of figures are read fast).
_CAN_NAME = re.compile(r"[^\W\d_]|[^\x00-\x7f]")


def _names_a_dose(text: str) -> bool:
    """Whether *text* names a dose unit, a dose, frequency or route word, or a medicine.

    Owner rulings, fifth run, point 6: a figure in such a field that a rule explains (a count before a study noun, a
    name glued to digits) is kept; one nothing explains ("atorvastatin was increased to 80") may be a dose and is
    hidden. Each field is judged by itself, never by another field of its record.
    """
    if not _CAN_NAME.search(text):
        return False
    # A name with figures glued to it ("ASA81") is read with them apart.
    apart = _GLUED.sub(" ", text)
    return bool(_DOSE_CONTEXT.search(text) or MEDICINE.search(apart) or _MORE_MEDICINE.search(apart)
                or _SHORTHAND_PAIR.search(text))


def _in_dose_field(text: str, amounts: list[tuple[int, int]], dose_field: bool | None) -> list[tuple[int, int]]:
    """Step 2: in a field that states or names a dose or a medicine, every other figure and number word not kept."""
    # (*amounts* holds the text's amounts already: only the names are still to be read)
    if not (dose_field if dose_field is not None else (amounts or _names_a_dose(text))):
        return []
    # A lone "one" or "half" is an amount only before a dose noun ("one tablet"), not in "one of the trials".
    words = [m.span() for m in _WORD_RUN.finditer(text)
             if m.group(0).lower() not in _LONE or _DOSE_NOUN.match(text, m.end())]
    found = sorted([m.span() for m in _FIGURE.finditer(text)] + words)
    named = ([m.span() for m in _NAMED.finditer(text)] + [m.span() for m in _KEPT_SPANS.finditer(text)]
             + _citations(text) + _intervals(text) + _dates(text))
    field = _Field(text, named)
    spans, j = [], 0  # the amounts and the figures are both in order: one walk over each
    for start, end in found:
        while j < len(amounts) and amounts[j][1] <= start:
            j += 1
        covered = j < len(amounts) and amounts[j][0] <= start
        if not covered and not _kept(text, start, end, field):
            spans.append((start, end))
    return spans


def hide(text: str, *, whole_field: bool = True, dose_field: bool | None = None) -> str:
    """*text* with every dose amount replaced by MARKER, and, if *whole_field*, every figure of a dose field too.

    *dose_field* says whether the text belongs to a record that is a dose field (another of its fields may give the
    unit); None judges the text alone. Soft hyphens and zero-width characters are read as absent; the rest of the
    text is shown as it is.
    """
    kept: list[int] = []
    plain = text
    if _INVISIBLE.search(text):
        kept = [i for i, char in enumerate(text) if not _INVISIBLE.match(char)]
        plain = "".join(text[i] for i in kept)
    amounts = _amounts(plain)
    spans = sorted(amounts + (_in_dose_field(plain, amounts, dose_field) if whole_field else []))
    if plain is not text:  # back to the positions of the text as written
        spans = [(kept[start], kept[end - 1] + 1) for start, end in spans if end > start]
    out, at = [], 0
    for start, end in spans:
        if start < at:  # inside a stretch already hidden
            at = max(at, end)
            continue
        out += [text[at:start], MARKER]
        at = end
    hidden = "".join(out) + text[at:]
    for _ in range(3):  # a figure left next to a unit or a marker is taken too (fail-closed)
        if not _could_be_left(hidden):  # (nothing a figure or number word: the pass cannot match; long texts)
            break
        hidden, n = _LEFT.subn(MARKER, hidden)
        if not n:
            break
    return _TWICE.sub(MARKER, _whole_ranges(hidden))


#: Two bare figures set against each other ("0.6 versus 0.9", "81 or 325"): a dose comparison when the record's
#: text states a dose.
_FIGURE_PAIR = re.compile(r"(?<![\w.])\d+(?:[.,·]\d+)?\s*(?:versus|vs\.?|or|and|to|/)\s*\d+(?:[.,·]\d+)?(?![\w.])",
                          re.IGNORECASE)


def hide_study(study: Study) -> Study:
    """A record with its amounts hidden. Its text (the conclusions and the abstract) is one field: if any section
    states or names a dose, every section is masked whole (finding 3, round 5). The title is a field of its own
    (owner rulings, fifth run, point 6: whole-field masking only in a field that itself states a dose), except that
    two bare figures set against each other in it are read with the text."""
    sections = [x for pair in (*study.conclusions, *study.abstract) for x in pair]
    text_field = any(is_dose_field(text) for text in sections)
    title_field = None if not (text_field and _FIGURE_PAIR.search(study.title)) else True
    return replace(study, title=hide(study.title, dose_field=title_field),
                   conclusions=tuple((hide(label, dose_field=text_field), hide(text, dose_field=text_field))
                                     for label, text in study.conclusions),
                   abstract=tuple((hide(label, dose_field=text_field), hide(text, dose_field=text_field))
                                  for label, text in study.abstract))


#: A source line: "(year · kind) <title>. Licence: <licence>. <link>" (mao.agents.quoted_answer._source_line).
_SOURCE_LINE = re.compile(r"(\([^)]*\) )(.*)(\. Licence: .*)\Z", re.DOTALL)


def hide_passage(passage: Passage) -> Passage:
    """A passage with its amounts hidden; the title in its source line too, but not the line's label, licence or link."""
    line = _SOURCE_LINE.match(passage.source_line)
    if line:  # owner rulings, fifth run, point 6: the title and the text are each judged by themselves, except
        # that two bare figures set against each other in the title are read with the text
        title_field = True if is_dose_field(passage.text) and _FIGURE_PAIR.search(line[2]) else None
        source_line = line[1] + hide(line[2], dose_field=title_field) + hide(line[3], whole_field=False)
    else:
        source_line = hide(passage.source_line, whole_field=False)
    return replace(passage, text=hide(passage.text), source_line=source_line)


def restores(shown: str, source: str) -> bool:
    """Whether *shown* is exactly what hiding makes of *source*: nothing else of the source was changed."""
    return hide(source) == shown

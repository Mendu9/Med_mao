"""The population gate (owner rulings on the eighth run, 2026-12-18, point 2).

Every condition or population a question names must be named, with its synonyms, in a shown study's title or
conclusion (a study with no labelled conclusion: its title or abstract, the text it is shown with). A study naming a
conflicting subtype (preserved against reduced ejection fraction, episodic against chronic migraine, venous
thromboembolism against atrial fibrillation, flutter against fibrillation, large-vessel against minor stroke) is
dropped. A phrase that is not recognised does not gate, and showing nothing is acceptable.

The concepts are the concept vocabulary's conditions and populations (`concepts`), with the subtypes, extra names,
narrower concepts and conflicts of a second frozen file, `mao/data/population_gate.json`. Phrases are read whole, the
longest first, as `concepts` reads them.

* A phrase of the question is matched when the study names any concept the phrase itself names ("cryptogenic
  stroke": an ischaemic stroke or an embolic stroke of undetermined source). Where the gate file names a phrase, its
  concept takes the phrase from the vocabulary: "chronic migraine" asks for chronic migraine, not for migraine.
* A study names each concept of each phrase it holds, of each shorter phrase inside it ("sudden unexpected death in
  epilepsy" names epilepsy), and the broader concept of each ("acute ischemic stroke" names a stroke). So
  "without reduced ejection fraction" names a reduced fraction and a preserved one, and is dropped by the conflict.
"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from mao.public_search import concepts, medicines

if TYPE_CHECKING:
    from mao.public_search import pubmed

GATE_PATH = Path(__file__).resolve().parents[1] / "data" / "population_gate.json"
#: The kinds of concept that gate: what the question says about the people or their condition, not the treatment.
GATING_KINDS = frozenset({"condition", "population"})
#: A requirement of the question on a group's absence ("in people with no history of stroke").
ABSENT = "not:"
#: A first outcome of the question (ruling (b)): a study whose population has it is of another group.
PRIOR = "had:"
#: Owner ruling on the ninth run (2026-12-19): a qualifier and a medicine the question names, or excludes.
QUALIFIER, NOT_QUALIFIER, MEDICINE, NOT_MEDICINE = "q:", "qnot:", "m:", "mnot:"
_SPECIAL = (ABSENT, PRIOR, QUALIFIER, NOT_QUALIFIER, MEDICINE, NOT_MEDICINE)
#: The medicines asked, by name, for the study side (filled by `asked`).
_MEDICINES: dict[str, medicines.Medicine] = {}


@cache
def _gate() -> dict:
    return json.loads(GATE_PATH.read_text(encoding="utf-8"))


@cache
def _direct() -> dict[str, frozenset[str]]:
    """Each phrase (normalised) and the gating concepts it names itself: the gate file's, or else the vocabulary's."""
    gate = _gate()
    phrases: dict[str, set[str]] = {}
    for key, entry in concepts._vocabulary()["concepts"].items():
        if entry["kind"] in GATING_KINDS:
            for name in [*entry["names"], *entry["search"]]:
                phrases.setdefault(concepts.normalise(name), set()).add(key)
    for key, names in gate["extra_names"].items():  # more names of a vocabulary concept: added to a phrase's
        for name in names:
            phrases.setdefault(concepts.normalise(name), set()).add(key)
    from_gate: dict[str, set[str]] = {}  # a subtype of the gate file: it takes the phrase
    for key, entry in gate["concepts"].items():
        for name in entry["names"]:
            from_gate.setdefault(concepts.normalise(name), set()).add(key)
    phrases.update(from_gate)
    return {phrase: frozenset(keys) for phrase, keys in phrases.items() if phrase}


@cache
def _broader() -> dict[str, frozenset[str]]:
    """Each concept and every concept broader than it (the gate file's narrower lists, followed through)."""
    up: dict[str, set[str]] = {}
    for wide, narrow in _gate()["narrower"].items():
        for key in narrow:
            up.setdefault(key, set()).add(wide)
    out = {}
    for key in up:
        seen, todo = set(), [key]
        while todo:
            for wide in up.get(todo.pop(), ()):
                if wide not in seen:
                    seen.add(wide)
                    todo.append(wide)
        out[key] = frozenset(seen)
    return out


def _widened(keys: frozenset[str] | set[str]) -> frozenset[str]:
    broader = _broader()
    return frozenset(keys).union(*(broader.get(k, frozenset()) for k in keys))


@cache
def _names() -> dict[str, frozenset[str]]:
    """Each phrase and every concept it names in a study: its own, those of each phrase inside it, and broader ones.
    A phrase inside does not name a concept that conflicts with the phrase's own ("bipolar depression" is not a
    depression; "without reduced ejection fraction" is not a reduced one: review of ebbad1b..85d07cd, HIGH-2)."""
    direct, conflicting = _direct(), _conflicting()
    out = {}
    for phrase, keys in direct.items():
        words = phrase.split()
        against = frozenset().union(*(conflicting.get(k, frozenset()) for k in keys))
        inside = set(keys)
        for n in range(1, len(words)):
            for i in range(len(words) - n + 1):
                inside |= direct.get(" ".join(words[i:i + n]), frozenset()) - against
        out[phrase] = _widened(inside)
    return out


@cache
def _siblings() -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for group in _gate().get("siblings", []):
        for key in group:
            out.setdefault(key, set()).update(k for k in group if k != key)
    return {k: frozenset(v) for k, v in out.items()}


@cache
def _regex() -> re.Pattern[str]:
    phrases = sorted(_direct(), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in phrases) + r")(?:s|es)?\b")


#: "Child-Pugh class A" is a liver score, not a child.
_LIVER_SCORE = re.compile(r"\bChild(?:s|'s)?(?=[\s-]+(?:Turcotte|Pugh)\b)", re.IGNORECASE)


def _read(text: str) -> str:
    # ("don't have diabetes" is read as "do not have diabetes")
    return concepts._read(_CONTRACTION.sub(" not", _LIVER_SCORE.sub(" ", text)))


@cache
def _age_conflicts() -> dict[str, frozenset[str]]:
    """Each age group and the age groups a study restricted to one of which does not meet it (ruling (a))."""
    return {k: frozenset(v) for k, v in _gate()["age_conflicts"].items()}


@cache
def _conflicting() -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for group in _gate()["conflicts"]:
        for key in group:
            out.setdefault(key, set()).update(k for k in group if k != key)
    return {k: frozenset(v) for k, v in out.items()}


#: Words that join two qualifiers of one noun ("episodic and chronic migraine", "minor or moderate stroke").
_JOINS = frozenset({"and", "or", "versus", "vs"})


#: Review of ebbad1b..85d07cd, HIGH-1: a phrase just after a negation names the group's absence, not the group
#: ("non-dialysis", "pre-dialysis", "not on dialysis", "without dialysis", "no history of stroke", "excluding").
_NEGATING = frozenset({"non", "not", "without", "no", "excluding", "except", "pre", "free", "absence", "lack"})
#: Words that may stand between the negation and the phrase ("not on", "no history of", "without any").
_BETWEEN_NEGATION = frozenset({"on", "in", "receiving", "undergoing", "with", "requiring", "prior", "previous", "known",
                               "history", "of", "any", "evidence", "a",
                               # (review MEDIUM-7: "who do not have", "free of")
                               "have", "has", "had", "do", "does", "did"})


def _negated(read: str, start: int) -> bool:
    words = read[:start].split()[-4:]
    for i in range(len(words) - 1, -1, -1):
        if words[i] in _NEGATING:
            # "with or without dialysis" names both groups
            return not (words[i] == "without" and words[max(0, i - 2):i] in (["with", "or"], ["with", "and"]))
        if words[i] not in _BETWEEN_NEGATION:
            return False
    return False


#: Ruling (b) on the ninth-round stop: words that make the phrase after them an outcome to prevent or reduce
#: ("reduce strokes", "the risk of a stroke"); in a study's text, also the outcomes it reports ("an increase in the
#: incidence of hemorrhagic stroke": ruling (c)).
_OUTCOME_CUES = frozenset({"prevent", "prevents", "preventing", "prevention", "reduce", "reduces", "reducing",
                           "reduction", "reduced", "lower", "lowers", "lowering", "lowered", "cut", "cuts",
                           "decrease", "decreases", "decreased", "risk", "risks", "chance", "chances", "odds",
                           "incidence", "rate", "rates", "likelihood", "avoid", "avoids", "increase", "increases",
                           "increased", "occurrence", "fewer"})
#: Words that may stand between the cue and the phrase ("the risk of a first", "the chance of getting").
_BETWEEN_OUTCOME = frozenset({"the", "a", "an", "of", "developing", "having", "getting", "another", "further",
                              "recurrent", "first", "future", "new", "repeat", "subsequent", "later", "overall"})
#: Review of 9f2c8e3..6363441, HIGH-1: a cue that is a noun makes an outcome only of what follows it with "of" ("the
#: risk of a stroke"; not "the bleeding risk in older adults").
_NOUN_CUES = frozenset({"risk", "risks", "chance", "chances", "odds", "incidence", "rate", "rates", "likelihood",
                        "occurrence", "reduction", "prevention", "increase", "decrease"})
#: HIGH-2: the words of an age phrase that name a sex group ("older women"); the vocabulary's group is women.
_SEX_WORDS = frozenset({"women", "woman"})
#: Words that join an outcome to the next one ("prevent strokes and heart attacks").
_OUTCOME_JOINS = (["and"], ["or"], ["and", "or"], ["or", "a"], ["and", "a"], ["or", "an"], ["and", "an"])


#: Words between the cue and the phrase that make the outcome a repeat one ("prevent another stroke"): the people
#: asked about have had it already.
_REPEAT = frozenset({"another", "further", "recurrent", "repeat", "subsequent"})
#: An outcome to prevent: a first one (people without it yet) or a repeat one (people who have had it).
FIRST, REPEAT = "first", "repeat"


def _cued(read: str, start: int) -> str | None:
    words = read[:start].split()[-6:]
    seen: list[str] = []
    for word in reversed(words):
        if word in _OUTCOME_CUES:
            if word in _NOUN_CUES and seen[-1:] != ["of"]:
                return None
            return REPEAT if _REPEAT & set(seen) else FIRST
        if word not in _BETWEEN_OUTCOME:
            return None
        seen.append(word)
    return None


def _outcomes(read: str, matches: list[re.Match[str]]) -> list[str | None]:
    """For each phrase matched in *read*, whether it is an outcome, a first or a repeat one: just after a cue, or
    joined by \"and\" or \"or\" to an outcome just before it."""
    out: list[str | None] = []
    people = _population_kind()
    for i, m in enumerate(matches):
        if _direct()[m.group(1)] & people:  # (HIGH-1: a population is who is asked about, never an outcome)
            out.append(None)
            continue
        joined = (i > 0 and out[-1] and read[matches[i - 1].end():m.start()].split() in _OUTCOME_JOINS)
        out.append(_cued(read, m.start()) or (out[-1] if joined else None))
    return out


@cache
def _population_kind() -> frozenset[str]:
    """The concepts of kind population: the vocabulary's and the gate file's."""
    vocabulary = concepts._vocabulary()["concepts"]
    return frozenset([*(k for k, e in vocabulary.items() if e["kind"] == "population"),
                      *(k for k, e in _gate()["concepts"].items() if e["kind"] == "population")])


def _phrases_in(text: str) -> list[tuple[str, bool, bool]]:
    """The phrases of *text*, read whole, the longest first, each with whether it is negated and whether it is an
    outcome; and, where two qualifiers share a noun ("episodic and chronic migraine"), the phrase of the first one
    with it ("episodic migraine")."""
    read = _read(text)
    matches = list(_regex().finditer(read))
    found = [(m.group(1), _negated(read, m.start()), o is not None) for m, o in zip(matches, _outcomes(read, matches))]
    direct, words = _direct(), read.split()
    for i in range(len(words) - 3):
        if words[i + 1] in _JOINS:
            for n in (1, 2, 3):
                shared = " ".join([words[i], *words[i + 3:i + 3 + n]])
                if shared in direct:
                    found.append((shared, False, False))
    return found


def _named_both(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """The gating concepts *text* names, and those it names only as absent (negated)."""
    names = _names()
    found = _phrases_in(text)
    return (frozenset().union(*(names[p] for p, negated, _ in found if not negated)),
            frozenset().union(*(_direct()[p] for p, negated, _ in found if negated)))


#: Words that mark a phrase as the people studied ("stroke patients", "after a stroke", "survivors of a stroke").
_PEOPLE_AFTER = frozenset({"patients", "patient", "survivors", "survivor", "sufferers"})
_PEOPLE_BEFORE = (["after"], ["after", "a"], ["after", "an"], ["post"], ["following"], ["following", "a"],
                  ["survivors", "of"], ["patients", "with"], ["people", "with"], ["patients", "with", "a"],
                  ["people", "with", "a"], ["patients", "with", "prior"], ["patients", "with", "previous"],
                  ["patients", "with", "recent"], ["after", "recent"])


def _people(text: str) -> frozenset[str]:
    """The gating concepts *text* marks as the people studied (not negated), each by its own phrase only."""
    read, direct = _read(text), _direct()
    out: set[str] = set()
    for m in _regex().finditer(read):
        before, after = read[:m.start()].split(), read[m.end():].split()
        if _negated(read, m.start()):
            continue
        if (after[:1] and after[0] in _PEOPLE_AFTER) or any(before[-len(p):] == p for p in _PEOPLE_BEFORE):
            out |= direct[m.group(1)]
    return frozenset(out)


def _population(text: str) -> frozenset[str]:
    """The gating concepts *text* names as its population: not negated, and not an outcome it reports (ruling (c))."""
    names = _names()
    return frozenset().union(*(names[p] for p, negated, outcome in _phrases_in(text) if not negated and not outcome))


def named(text: str) -> frozenset[str]:
    """Every gating concept *text* names, not negated (each phrase read whole, the longest first)."""
    return _named_both(text)[0]


@cache
def _specific() -> frozenset[str]:
    """The subtypes: the gate file's concepts and every concept with a conflicting sibling. Only their own names
    match them; a broader concept does not. A kind marked `broader_meets` is met by a study of the whole condition, and
    only a study of its sibling is dropped (search 1.2: relapsing and progressive multiple sclerosis)."""
    gate = _gate()
    return frozenset(k for k, entry in gate["concepts"].items() if not entry.get("broader_meets")).union(*(frozenset(g) for g in gate["conflicts"]))


def asked(question: str) -> tuple[frozenset[str], ...]:
    """For each condition or population phrase of *question*, the concepts that match it, in the order asked: its
    own, and, unless it is a subtype, each broader one (a study of a broader group includes the group asked: "after
    stroke or TIA" for an ischaemic stroke, "dementia" for Alzheimer's disease)."""
    direct, specific, broader = _direct(), _specific(), _broader()
    read = _read(question)
    out: list[frozenset[str]] = []
    last_end = None
    matches = list(_regex().finditer(read))
    for match, outcome in zip(matches, _outcomes(read, matches)):
        keys = direct[match.group(1)]
        # ruling (b): an outcome to prevent or reduce does not gate. A subtype still does: it names who is treated
        # ("preventing chronic migraine"). A first outcome asks about people who have not had it, so a study whose
        # population has it is of another group ("walking to prevent a stroke": not a trial in stroke patients).
        if outcome and not _negated(read, match.start()) and not keys & specific:
            if outcome == FIRST and not _REPEAT & set(match.group(1).split()):
                out.append(frozenset(PRIOR + k for k in keys))
            last_end = None
            continue
        if _negated(read, match.start()):  # the question asks about people without it: shown studies must not be of it
            out.append(frozenset(ABSENT + k for k in keys))
            last_end = None
            continue
        keys = keys | frozenset().union(*(broader.get(k, frozenset()) for k in keys if k not in specific))
        # phrases joined by "or" are one group, met by either ("after a minor stroke or TIA")
        if out and last_end is not None and read[last_end:match.start()].split() in (["or"], ["and", "or"]):
            out[-1] = out[-1] | keys
        elif keys not in out:
            out.append(keys)
        # HIGH-2: an age phrase naming a sex ("older women") asks for that group too
        if keys & _age_conflicts().keys() and _SEX_WORDS & set(match.group(1).split()):
            if frozenset({"women"}) not in out and "women" not in keys:
                out.append(frozenset({"women"}))
        last_end = match.end()
    # "diabetes drugs in people who do not have diabetes": the people asked about are those without it (search 1.2)
    without = {k[len(ABSENT):] for keys in out for k in keys if k.startswith(ABSENT)}
    out = [keys for keys in out if not keys <= without]
    # the ninth-run ruling: the qualifiers and the medicines of the question, each named or excluded
    positive, negated = _qualifiers_in(question)
    out += [frozenset({QUALIFIER + g}) for g in sorted(positive)]
    out += [frozenset({NOT_QUALIFIER + g}) for g in sorted(negated - positive)]
    for medicine, (named_, excluded) in _medicines_in(question, medicines.named(question)).items():
        _MEDICINES[medicine.name] = medicine
        if named_:
            out.append(frozenset({MEDICINE + medicine.name}))
        elif excluded:
            out.append(frozenset({NOT_MEDICINE + medicine.name}))
    return tuple(out)


def _shown_text(title: str, conclusions: list[str], abstract: list[str]) -> str:
    return " ".join([title, *(conclusions or abstract)])


#: A note of who paid ("(Funded by the National Institute of Neurological Disorders and Stroke; ...)"): the whole
#: bracket, or the sentence. "Supported by" needs a grant or a proper name after it ("supported by trials in stroke"
#: is a finding).
_PAID = (r"(?:funded\s+(?:in\s+(?:part|full)\s+)?by\b|(?:supported|sponsored|financed)\s+(?:in\s+(?:part|full)\s+)?by\s+"
         r"(?:(?:an?|the|unrestricted|research|funding|from)\s+)*(?:grants?\b|(?-i:[A-Z])))")
_FUNDING = re.compile(
    r"\((?:[^()]*[^()\w])?" + _PAID + r"[^()]*(?:\([^()]*\)[^()]*)*(?:\)|$)"
    r"|(?:^|(?<=[.;:]\s)|\b(?:study|trial|work|research|review|project|analysis)\s+(?:was|were|is)\s+)"
    + _PAID + r".*?(?:\.(?=\s+[A-Z(]|\s*$)|$)", re.IGNORECASE | re.DOTALL)


def admits_text(asked_phrases: tuple[frozenset[str], ...], text: str, title: str | None = None) -> bool:
    """Whether *text* names something for every phrase asked, and no subtype that conflicts with one asked. *title* is
    the study's title, where it has one (a library passage has not: its text stands for it).

    A funder's name says nothing about who was studied, so the text must pass without its funding note too. It must
    still pass with it: leaving the note out can only drop a study, never admit one."""
    if not _admits_as_written(asked_phrases, text, title):
        return False
    unfunded = _FUNDING.sub(" ", text)
    return unfunded == text or _admits_as_written(asked_phrases, unfunded, title)


#: Search 1.2 (ruling of 2026-12-24): a group asked that a study of a wider one meets as well. The page says so
#: (`display.also_counted`). Children, adolescents, pregnancy, kidney and liver disease are not here and stay strict.
MET_BY = {"memory loss": frozenset({"mild cognitive impairment", "dementia"}),
          "pulmonary embolism": frozenset({"venous thromboembolism"}),
          # a kind of what is asked, so nothing is said of it: seizures that come back, a hole in the heart
          "seizures": frozenset({"epilepsy"}), "congenital heart disease": frozenset({"patent foramen ovale"}),
          "blood pressure": frozenset({"hypertension"})}  # (search 1.3: "blood pressure tablets")

#: Search 1.3: "heart failure and a preserved ejection fraction" is heart failure with one, though its words stand apart.
_PRESERVED, _NOT_REDUCED, _FAILURE = "preserved ejection fraction", "non-reduced ejection fraction", "heart failure"


#: The group stands right after these words: "with or without metformin in patients with diabetes" says nothing of diabetes.
_BOTH_KINDS = re.compile(r"\b(?:with (?:and|or) without|without (?:and|or) with|regardless of|irrespective of|independent(?:ly)? of|whether or not)"
                         r"(?: (?:a|an|the|their|any|prior|previous|past|history|of|type|1|2|i|ii|known|baseline|pre|existing|preexisting|established|concomitant|"
                         r"concurrent|coexisting|comorbid|underlying|diagnosed|chronic|presence|or|absence|whether|they|patients|had|have|has|with)){0,6} ?$")


def _of_both(text: str) -> frozenset[str]:
    """The groups *text* says it has people with and without of ("in patients with and without diabetes")."""
    read, direct = _read(text), _direct()
    return frozenset().union(*(direct[m.group(1)] for m in _regex().finditer(read) if _BOTH_KINDS.search(read[:m.start()])))


def _admits_as_written(asked_phrases: tuple[frozenset[str], ...], text: str, title: str | None) -> bool:
    if not asked_phrases:
        return True
    found = _named_both(text)[0]
    required = [keys for keys in asked_phrases if not any(k.startswith(_SPECIAL) for k in keys)]
    if not _qualifiers_and_medicines_admit(asked_phrases, text):
        return False
    prior = frozenset(k[len(PRIOR):] for keys in asked_phrases for k in keys if k.startswith(PRIOR))
    absent = frozenset(k[len(ABSENT):] for keys in asked_phrases for k in keys if k.startswith(ABSENT))
    wanted = _widened(set().union(*required))  # (a broader concept has no conflicting sibling)
    if _PRESERVED in wanted and {_NOT_REDUCED, _FAILURE} <= found:
        found = found - {_NOT_REDUCED} | {_PRESERVED}
    ages = _age_conflicts()
    for keys in required:
        if found & keys or any(found & MET_BY.get(k, frozenset()) for k in keys):
            continue
        # ruling (a): an age group is met by a study with no age restriction, not by one of a conflicting age group
        against = frozenset().union(*(ages.get(k, frozenset()) for k in keys))
        if not (keys & ages.keys()) or found & against:
            return False
    if found & absent and not absent <= _of_both(text):
        return False
    conflicts = frozenset().union(*(_conflicting().get(k, frozenset()) for k in wanted)) - wanted
    # (HIGH-1: a negated mention, "non-dialysis", does not name the group, so it cannot meet a requirement; it does not
    # drop a study either, since negations in a conclusion are mostly outcomes or subgroups: "no headache at 2 h")
    if found & conflicts:
        return False
    # HIGH-2: a sibling subtype named without the one asked ("haemorrhagic stroke" for an ischaemic stroke); named
    # beside it, as an outcome, it is kept
    # (ruling (c): the sibling is read in the study's population, not in the outcomes it reports)
    # ruling (b), tuned on dev: a first outcome asked of people the question describes by age only, or not at all; a
    # study titled as one of people who have had it is of another group ("walking to lower the chance of a stroke in
    # older women": not a training trial for stroke patients). A question naming a condition is often answered by
    # trials after an event in it (a patent foramen ovale: trials after a stroke), so there it does not apply.
    if prior and all(keys <= _age_conflicts().keys() for keys in required) and _people(title or text) & prior:
        return False
    # (search 1.2: a title that names only the sibling is of the sibling, whatever its text compares it with: oxygen "for
    # acute migraine" is no study of cluster headache)
    titled = _population(title) if title else frozenset()
    if any(titled & _siblings().get(k, frozenset()) and k not in titled for k in wanted):
        return False
    population = _population(text)
    return not any(population & _siblings().get(k, frozenset()) and k not in found for k in wanted)


def admits(asked_phrases: tuple[frozenset[str], ...], title: str, conclusions: list[str], abstract: list[str]) -> bool:
    """Whether a study with this title and these conclusions (or, with none, this abstract) may be shown."""
    return admits_text(asked_phrases, _shown_text(title, conclusions, abstract), title)


_YOUNG = frozenset({"children", "adolescents"})
_AGE_OF_HEADING = {"Infant, Newborn": "children", "Infant": "children", "Child, Preschool": "children",
                   "Child": "children", "Adolescent": "adolescents", "Young Adult": "young adults", "Adult": "adults",
                   "Middle Aged": "middle-aged adults", "Aged": "older people", "Aged, 80 and over": "very old people"}

_SEVERITY = frozenset({"mild", "moderate", "severe"})


def severity_admits(asked_phrases: tuple[frozenset[str], ...], study: pubmed.Study) -> bool:
    """Whether *study* may be shown for the severity asked (search 1.2): where its shown text names none, the one its
    whole abstract names decides ("565 patients with mild to moderate Alzheimer's disease" is not of the severe stage).
    A study that names none may be shown."""
    wanted = {k[len(QUALIFIER):] for keys in asked_phrases for k in keys if k.startswith(QUALIFIER)} & _SEVERITY
    if not wanted:
        return True
    named_ = _qualifiers_in(" ".join([study.title, *(text for _, text in study.abstract)]))[0] & _SEVERITY
    return not named_ or bool(named_ & wanted)


# ---- Search 1.3 (2026-12-26): the stage asked, read against the study's title ----

_EVENT = (r"(?:strokes?|tias?|mini[- ]?strokes?|transient isch\w+ attacks?|heart attacks?|(?:myocardial |cerebral )?infarct\w*|"
          r"(?:blood )?clots?|(?:pulmonary )?embolisms?|thrombos[ie]s|dvt|h(?:a)?emorrhages?|bleeds?|cardiac arrests?)")
#: The question is about a first event, or about people who have had none.
_ASKS_BEFORE = re.compile(rf"\b(?:primary prevention|first (?:ever )?{_EVENT}|(?:never|not|n['’]t) (?:yet )?had (?:a |an |any )?{_EVENT}|"
                          rf"without (?:a )?(?:previous|prior|known|existing) (?:{_EVENT}|heart disease|cardiovascular disease))\b", re.IGNORECASE)
#: It is about people who have had one.
_ASKS_AFTER = re.compile(rf"\b(?:secondary prevention|(?:second|another|recurr\w+|repeat|further|next) (?:\w+ )?{_EVENT}|{_EVENT} (?:again|recurrence)|"
                         rf"(?:after|since|following|survived|had|having) (?:(?:a|an|the|my|his|her|their|one|first|recent|previous) )*{_EVENT}|"
                         rf"{_EVENT} (?:survivors?|patients?))\b", re.IGNORECASE)
#: "the risk of having a stroke", "keep people from having one": nobody is said to have had it (release 1.3 review).
_MAY_HAVE = re.compile(r"\b(?:(?:risks?|chances?|likelihood|odds|probability|possibility|danger)\s+(?:of|for)|from|against|"
                       r"(?:prevent|avoid|stop)(?:s|ing)?)(?:\s+(?:me|you|us|them|people|someone|patients|adults|ever|actually|my \w+))?\s+having\b", re.IGNORECASE)
_BEFORE_IN_TITLE = re.compile(r"\bprimary (?:\w+ )?prevention\b|\bwithout (?:(?:a|prior|previous|known|established|history of|clinical) )*(?:cardiovascular|coronary|heart|vascular) (?:heart )?disease\b", re.IGNORECASE)
_AFTER_IN_TITLE = re.compile(r"\bsecondary\b|\brecurren\w+|\bsurvivors?\b|\b(?:prior|previous) (?:stroke|myocardial|tia|cardio\w+)|\bafter (?:an? )?(?:\w+ ){0,2}(?:stroke|infarction|attack|embolism)\b", re.IGNORECASE)
_EARLY_TITLE = re.compile(r"\bearly[- ](?:stage )?(?:symptomatic )?(?:alzheimer\w*|parkinson\w*|dementia|multiple sclerosis|heart failure|disease|stage)\b|\bearly[- ]stage\b|\b(?:mild|prodromal) (?:alzheimer\w*|parkinson\w*|dementia|cognitive)\b", re.IGNORECASE)
_LATE_TITLE = re.compile(r"\b(?:advanced|severe|late[- ]stage|end[- ]stage)\b", re.IGNORECASE)
_LATE_ASKED = re.compile(r"\b(?:advanced|severe|late|end|final|last)[- ](?:stages?|alzheimer\w*|parkinson\w*|dementia|multiple sclerosis|heart failure)\b", re.IGNORECASE)


def stage_asked(question: str) -> frozenset[str]:
    """The stages *question* asks about: "before" or "after" a first event, "early" or "late" in an illness; both of a
    pair are none."""
    question = _MAY_HAVE.sub("risk of", question)
    found = {name for name, shape in (("before", _ASKS_BEFORE), ("after", _ASKS_AFTER), ("early", _EARLY_TITLE), ("late", _LATE_ASKED))
             if shape.search(question)}
    if "before" in found:  # ("had" stands in "never had a stroke")
        found.discard("after")
    return frozenset(found - {"early", "late"} if {"early", "late"} <= found else found)


def stage_admits(stages: frozenset[str], title: str) -> bool:
    """Whether a study with this *title* may be shown for the *stages* asked: not when the title names only the other
    one of a pair."""
    named_ = {name for name, shape in (("before", _BEFORE_IN_TITLE), ("after", _AFTER_IN_TITLE), ("early", _EARLY_TITLE), ("late", _LATE_TITLE))
              if shape.search(title)}
    return not any(ours in stages and other in named_ and ours not in named_
                   for ours, other in (("before", "after"), ("after", "before"), ("early", "late"), ("late", "early")))


def age_admits(asked_phrases: tuple[frozenset[str], ...], study: pubmed.Study) -> bool:
    """Whether *study* may be shown for the age asked (senior reviewer's ruling, 2026-12-24): a study of adults only is
    not for a question about children, nor the reverse. Its age is the one its shown text names, which `admits` judges;
    else the one its whole abstract names; else its MeSH age headings. For a question about adults the headings are read
    beside the abstract. A study that gives no age may be shown."""
    conflicts = _age_conflicts()
    asked_ages = frozenset().union(*asked_phrases) & conflicts.keys()
    if not asked_ages or asked_ages & _YOUNG and asked_ages - _YOUNG:
        return True
    abstract = [text for _, text in study.abstract]
    if named(_shown_text(study.title, [text for _, text in study.conclusions], abstract)) & conflicts.keys():
        return True
    ages = named(" ".join(abstract)) & conflicts.keys()
    if not ages or not asked_ages & _YOUNG:  # ("children" may be the babies of the women studied: the headings too)
        ages |= frozenset(_AGE_OF_HEADING[a] for a in study.ages)
    other_side = ages - _YOUNG if asked_ages & _YOUNG else ages & _YOUNG
    against = frozenset().union(*(conflicts[a] for a in asked_ages))
    return not ages or ages != other_side or not ages <= against


# ---- Owner ruling on the ninth run (2026-12-19): the qualifier categories and the negation of what is asked ----

@cache
def _qualifier_phrases() -> dict[str, frozenset[str]]:
    """Each qualifier phrase (normalised) and its groups."""
    out: dict[str, set[str]] = {}
    for groups in _gate()["qualifiers"].values():
        for group, names in groups.items():
            for name in names:
                out.setdefault(concepts.normalise(name), set()).add(group)
    return {k: frozenset(v) for k, v in out.items()}


@cache
def _qualifier_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Review of a6d8c08..4b1c8d66: the generic forms of a group ("<any>-naive", "failed", "mild", "after any surgery"),
    read on the normalised text."""
    return tuple((group, re.compile(p)) for group, patterns in _gate().get("qualifier_patterns", {}).items()
                 for p in patterns)


@cache
def _qualifier_regex() -> re.Pattern[str]:
    phrases = sorted(_qualifier_phrases(), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in phrases) + r")\b")


@cache
def _qualifier_conflicts() -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for pairs in _gate()["qualifier_conflicts"].values():
        for a, b in pairs:
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)
    return {k: frozenset(v) for k, v in out.items()}


def _qualifiers_in(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """The qualifier groups *text* names, and those it names only negated ("without early disease", "non-surgical")."""
    read = concepts._read(text)
    phrases = _qualifier_phrases()
    positive, negated = set(), set()
    for m in _qualifier_regex().finditer(read):
        (negated if _negated(read, m.start()) else positive).update(phrases[m.group(1)])
    for group, pattern in _qualifier_patterns():
        for m in pattern.finditer(read):
            (negated if _negated(read, m.start()) else positive).add(group)
    return frozenset(positive), frozenset(negated)


#: (b) Words that exclude a medicine named just after them ("not receiving statins", "without statins", "intolerant of
#: statins", "non-statin") or just before them ("statin-intolerant", "statin-naive", "statin-free").
_MEDICINE_EXCLUDED_BEFORE = re.compile(
    # (review of a6d8c08..4b1c8d66, HIGH-1 and HIGH-2: "do not take", "never taken", "stopped", "in the absence of",
    # "non-users of", "ineligible for", "contraindication to", and an article before the medicine)
    r"(?:\b(?:not|never|no\s+longer)\s+(?:currently\s+|already\s+|yet\s+|previously\s+|been\s+)?"
    r"(?:receiving|receive|received|taking|take|took|taken|on|treated\s+with|using|use|used|given|prescribed|"
    r"tolerate|tolerating|eligible\s+for)"
    r"|\bwithout|\bno|\bfree\s+of|\bintoleran(?:t|ce)\s+(?:of|to)|\bna[iï]ve\s+to|\bunable\s+to\s+(?:take|tolerate)"
    r"|\bcan\s*not\s+(?:take|tolerate)|\bnon(?:[\s-]?users?\s+of)?|\babsence\s+of|\black\s+of"
    r"|\b(?:stopped|discontinued|stopping|discontinuing|withdrew|withdrawn\s+from)|\b(?:withdrawal|discontinuation)\s+of"
    r"|\bineligible\s+for|\bcontraindications?\s+to|\brefus\w*)"
    r"(?:\s+(?:prior|previous|concomitant|background|any|a|an|the|their|his|her))*[\s-]*$", re.IGNORECASE)
_MEDICINE_EXCLUDED_AFTER = re.compile(
    r"^[\s-]*(?:intoleran(?:t|ce)|na[iï]ve|free|unexposed|non[\s-]?users?"
    r"|(?:(?:therapy|treatment|use)\s+)?(?:(?:is|are|was|were)\s+)?(?:contraindicated|stopped|discontinued|withdrawn))\b",
    re.IGNORECASE)
_BOTH = re.compile(r"\bwith\s+(?:or|and)\s+without\s*$", re.IGNORECASE)
#: People on a medicine ("in patients receiving statins", "statin-treated"): what a question excluding it rules out.
_MEDICINE_TAKEN_BEFORE = re.compile(r"\b(?:on|receiving|taking|take|takes|treated\s+with|using|already\s+on|users\s+of|added\s+to|on\s+top\s+of)\s+"
                                    r"(?:background\s+|concomitant\s+|ongoing\s+|existing\s+|stable\s+|maximally[\s-]+tolerated\s+|a\s+|an\s+)?$",
                                    re.IGNORECASE)
#: Contractions, written out before reading ("don't take", "aren't taking").
_CONTRACTION = re.compile(r"n[’']t\b", re.IGNORECASE)
_MEDICINE_TAKEN_AFTER = re.compile(r"^[\s-]*(?:treated|users?)\b", re.IGNORECASE)


@cache
def _anywhere(medicine_pattern: str) -> re.Pattern[str]:
    """A medicine's pattern without its "not after non" guard, so a "non-statin" mention is read too."""
    return re.compile(medicine_pattern.replace("(?<!non-)(?<!non )(?<!non)", ""), re.IGNORECASE)


def _mentions(text: str, medicine: medicines.Medicine) -> list[tuple[bool, bool]]:
    """For each mention of *medicine* in *text*: whether it is excluded, and whether it names people taking it."""
    out = []
    text = _CONTRACTION.sub(" not", text)
    for m in _anywhere(medicine.pattern.pattern).finditer(text):
        before, after = text[max(0, m.start() - 40):m.start()], text[m.end():m.end() + 20]
        excluded = not _BOTH.search(before) and bool(_MEDICINE_EXCLUDED_BEFORE.search(before)
                                                     or _MEDICINE_EXCLUDED_AFTER.match(after))
        taken = not excluded and bool(_MEDICINE_TAKEN_BEFORE.search(before) or _MEDICINE_TAKEN_AFTER.match(after))
        out.append((excluded, taken))
    return out


def _medicines_in(question: str, named_: tuple[medicines.Medicine, ...]) -> dict:
    """Each medicine of the question: (named positively, only excluded)."""
    out = {}
    for medicine in named_:
        mentions = _mentions(question, medicine)
        positive = any(not excluded for excluded, _ in mentions) or not mentions
        out[medicine] = (positive, not positive)
    return out


def _qualifiers_and_medicines_admit(asked_phrases: tuple[frozenset[str], ...], text: str) -> bool:
    """(a) and (b): a qualifier asked is met by the text naming it or naming no conflicting one, and not when the text
    names it only negated; a qualifier the question excludes must not be named; a medicine asked must not be only
    excluded; a medicine the question excludes must not be named as one the people take."""
    keys = {k for phrase in asked_phrases for k in phrase}
    asked_q = {k[len(QUALIFIER):] for k in keys if k.startswith(QUALIFIER)}
    excluded_q = {k[len(NOT_QUALIFIER):] for k in keys if k.startswith(NOT_QUALIFIER)}
    if asked_q or excluded_q:
        positive, negated = _qualifiers_in(text)
        conflicts = _qualifier_conflicts()
        for group in asked_q:
            if group not in positive and (positive & conflicts.get(group, frozenset()) or group in negated):
                return False
        if positive & excluded_q:
            return False
    for k in keys:
        if k.startswith((MEDICINE, NOT_MEDICINE)):
            medicine = _MEDICINES.get(k.split(":", 1)[1])
            if medicine is None:  # (review LOW-9: a medicine not read by `asked` in this process: fail closed)
                return False
            mentions = _mentions(text, medicine)
            if k.startswith(MEDICINE) and mentions and all(excluded for excluded, _ in mentions):
                return False
            if k.startswith(NOT_MEDICINE) and any(taken for _, taken in mentions):
                return False
    return True


def qualifier_categories() -> dict[str, list[list[str]]]:
    """Every group qualifier category and its conflict pairs, as the result lists them."""
    out = {category: [list(p) for p in pairs] for category, pairs in _gate()["qualifier_conflicts"].items()}
    ages = _age_conflicts()
    out["age group"] = sorted({tuple(sorted((a, b))) for a, against in ages.items() for b in against})
    out["age group"] = [list(p) for p in out["age group"]]
    out["comorbidity"] = [["a condition the question names", "the same condition negated (without, non-, no)"]]
    out["medicine taken"] = [["a medicine the question names", "the same medicine excluded (not receiving, without, "
                                                               "-intolerant, -naive, non-)"]]
    return out

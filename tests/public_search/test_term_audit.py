"""Owner rulings on the sixth run (2026-12-17), point 4: the term audit, checked by code; restated for the seventh
run's point 1 (retrieve broadly, then rerank).

For every question of runs 1-7 and the landmark set (`reports/p11_term_audit/terms.json`, made by
`scripts/p11_term_audit.py`):

- the record is what the code sends now;
- only medicines are required: no everyday or outcome word is AND'ed (an independent list below); every other word is
  in the one OR group, and every quoted phrase is a vocabulary name or a medicine the question names;
- every multi-word concept is sent whole (an independent list of phrases below);
- every medicine the question names is required in the title (the independent check `no_wrong_medicine.asked`);
- no content word of the question is dropped (review HIGH-1; an independent list of question and filler words).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts import p11_term_audit
from tests.public_search import no_wrong_medicine

ROOT = Path(__file__).resolve().parents[2]
RECORD = json.loads((ROOT / "reports" / "p11_term_audit" / "terms.json").read_text(encoding="utf-8"))["questions"]
MEDICINES = json.loads((ROOT / "mao" / "data" / "medicine_vocabulary.json").read_text(encoding="utf-8"))
CONCEPTS = json.loads((ROOT / "mao" / "data" / "concept_vocabulary.json").read_text(encoding="utf-8"))["concepts"]
SENT = [r for r in RECORD if r["state"] == "sent"]

#: Everyday, question, comparison and outcome words: none may be sent on its own.
EVERYDAY = frozenset("""
a an the and or not plus versus vs than as is are was were be do does did can could should would will may might
which what who when where why how whether if better best worse more less most least same similar as well
effective efficacy work works help helps helping good safe safer risk risks chance chances likelihood odds lower
reduce reduces prevent prevents preventing improve improves slow slows cause causes associated linked link
people patients person adults those someone with without after before during in on for of to from by at into
live longer living survival survive deaths death die dying mortality bleeding bleeds falls fall recovery recover
outcome outcomes hospital admissions admission relapses relapse progression decline function quality life
developing develop having have has get take taking use using used treatment therapy medicine medicines drug drugs
another second again repeat further alone either both really actually still also just only even much many very
""".split())
#: Multi-word phrases of the dev questions that must reach PubMed whole when a question uses them.
WHOLE = ("heart failure", "atrial fibrillation", "patent foramen ovale", "blood pressure", "heart attack",
         "transient ischaemic attack", "parkinson's disease", "alzheimer's disease", "mild cognitive impairment",
         "multiple sclerosis", "sleep apnoea", "mediterranean diet", "cardiac rehabilitation", "music therapy",
         "coronary heart disease", "coronary artery disease", "tai chi", "cognitive training", "hip replacement",
         "intracerebral hemorrhage", "intracerebral haemorrhage", "ischaemic stroke", "minor stroke",
         "normal heart rhythm", "primary prevention", "older adults", "silent brain infarcts", "chronic stress",
         "proton pump inhibitors", "cognitive behavioural therapy", "constraint-induced movement therapy",
         "transcranial magnetic stimulation", "embolic stroke of undetermined source", "endovascular thrombectomy",
         "c-reactive protein", "focal epilepsy", "stopping smoking", "salt intake")


def _vocabulary_phrases() -> set[str]:
    names = {n.lower() for m in MEDICINES["medicines"].values() for n in m["names"]}
    names |= {n.lower() for c in MEDICINES["classes"].values() for n in c["names"]}
    for c in CONCEPTS.values():
        names |= {p.lower() for p in c["search"]} | ({c["mesh"].lower()} if c["mesh"] else set())
        # seventh run: a recognised name the group does not carry whole is sent as written, in the OR group
        names |= {_plain(n) for n in c["names"]}
    return names


def test_every_question_of_runs_one_to_seven_and_the_landmarks_is_recorded() -> None:
    expected = sum(len(json.loads((ROOT / path).read_text(encoding="utf-8"))["questions"])
                   for _, path in p11_term_audit.SETS)
    assert len(RECORD) == expected >= 180
    assert len(SENT) >= 90  # (dosing and out-of-scope questions send nothing)


def test_the_record_is_what_the_code_sends_now() -> None:
    assert p11_term_audit.audit() == RECORD


def _parts(term: str) -> list[str]:
    """The term's AND'ed parts, split at depth zero."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(term):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and term.startswith(" AND ", i):
            parts.append(term[start:i])
            start = i + 5
    return [p.strip() for p in [*parts, term[start:]] if p.strip()]


@pytest.mark.parametrize("row", SENT, ids=[f"{r['set']}-{r['id']}" for r in SENT])
def test_only_medicines_are_required_and_no_everyday_or_outcome_word_is(row) -> None:
    term = row["term"]
    parts = _parts(term)
    required = [p for p in parts if re.fullmatch(r'\((?:"[^"]+"\[ti\](?: OR )?)+\)', p)]
    assert len(parts) - len(required) <= 1, parts  # the medicines, then at most one OR group
    either = [p for p in parts if p not in required]
    assert all(" AND " not in p for p in either)
    titled = [q for p in required for q in re.findall(r'"([^"]+)"\[ti\]', p)]
    assert not [q for q in titled if q.lower() in EVERYDAY], titled
    # a quoted phrase outside the vocabularies is only an unlisted medicine the question names, in the title
    quoted = re.findall(r'"([^"]+)"\[(?:ti|tiab|mh)\]', term)
    unknown = [q for q in quoted if q.lower() not in _vocabulary_phrases()
               and not any(_plain(q) == _plain(n) or re.fullmatch(rf"{re.escape(_plain(n))}(?:s|es)?", _plain(q))
                           for c in CONCEPTS.values() for n in c["names"])
               and not (f'"{q}"[ti]' in term and q.lower() in row["question"].lower())]
    assert not unknown, unknown


#: Words a question may lose: question, comparison, joining and filler words (independent of `pubmed._FILLER`).
DROPPABLE = frozenset("""
a an the and or not plus versus vs v than as is are was were be been am do does did can could should would will may
might must which what who whom whose when where why how whether if it its this that these those there their them they
my your his her our me we you us i of in on for with without after before during to from by at into about among over
under per such like better best worse worst more less most least superior inferior equivalent similar same well
compared compare comparing comparison against alone either both really actually still also just only even much many
very any all some effective effectiveness efficacy efficacious work works working worked help helps helping helpful
useful benefit benefits beneficial good safe safer safest prevent prevents preventing prevented reduce reduces
reducing reduced lower lowers lowered decrease decreases improve improves improving improved slow slows slowing cause
causes caused lead leads risk risks chance chances likelihood odds another again second repeat further people patients
patient person persons someone individuals having have has had get gets getting take takes taking taken took use uses
using used give gives given giving treat treats treating treated treatment treatments therapy therapies medicine
medicines medication medications drug drugs pill pills tablet tablets add adds adding added outcome outcomes
""".split())


@pytest.mark.parametrize("row", SENT, ids=[f"{r['set']}-{r['id']}" for r in SENT])
def test_no_content_word_of_the_question_is_dropped(row) -> None:
    sent = set(_plain(re.sub(r"\[(?:ti|tiab|mh)\]|\b(?:AND|OR)\b", " ", row["term"])).split())
    asked = [w for w in _plain(row["question"]).split() if len(w) > 1 and not w.isdigit()]
    dropped = [w for w in asked if w not in DROPPABLE and w not in sent and w.rstrip("s") not in sent
               and f"{w}s" not in sent]
    assert not dropped, (dropped, row["term"])


def _plain(phrase: str) -> str:
    phrase = re.sub(r"['’]s\b", "", phrase.lower()).replace("-", " ")
    for british, american in (("ischaemi", "ischemi"), ("haemorrhag", "hemorrhag"), ("apnoea", "apnea"),
                              ("behaviour", "behavior"), ("anaemi", "anemi"), ("oedema", "edema")):
        phrase = phrase.replace(british, american)
    return " ".join(w for w in re.split(r"[^a-z0-9]+", phrase) if w and w not in {"a", "an", "the"})


def _read_whole_in(phrase: str, question: str, quoted: set[str]) -> bool:
    """Whether a concept or class that is sent has a name the question uses that holds *phrase* whole."""
    plain, asked = _plain(phrase), f" {_plain(question)} "
    groups = [(c["names"], {p.lower() for p in c["search"]} | ({c["mesh"].lower()} if c["mesh"] else set()))
              for c in CONCEPTS.values()]
    groups += [(c["names"], {n.lower() for n in c["names"]}) for c in MEDICINES["classes"].values()]
    for names, sent in groups:
        if quoted & sent:
            for name in names:
                n = _plain(name)
                if (re.search(rf"\b{re.escape(plain)}(?:s|es)?\b", n)
                        and re.search(rf" {re.escape(n)}(?:s|es)? ", asked)):
                    return True
    return False


@pytest.mark.parametrize("row", SENT, ids=[f"{r['set']}-{r['id']}" for r in SENT])
def test_every_multi_word_concept_is_sent_whole(row) -> None:
    question = row["question"].lower()
    quoted = {q.lower() for q in re.findall(r'"([^"]+)"\[(?:ti|tiab|mh)\]', row["term"])}
    unquoted = re.sub(r'"[^"]+"\[(?:ti|tiab|mh)\]', " ", row["term"]).lower()
    for phrase in WHOLE:
        if re.search(rf"\b{re.escape(phrase)}s?\b", question):
            assert _read_whole_in(phrase, row["question"], quoted), (phrase, row["term"])
            assert not any(re.search(rf"\b{re.escape(w)}\b", unquoted) for w in phrase.split()), phrase


@pytest.mark.parametrize("row", SENT, ids=[f"{r['set']}-{r['id']}" for r in SENT])
def test_every_named_medicine_is_required_in_the_title(row) -> None:
    titled = {q.lower() for q in re.findall(r'"([^"]+)"\[ti\]', row["term"])}
    for names in no_wrong_medicine.asked(row["question"]):
        assert titled & {n.lower() for n in names} or any(n.lower() in t for n in names for t in titled), \
            (sorted(names)[:5], row["term"])


# --- review of b5b04ae..991e151, MEDIUM-6: the audit must be able to fail on a wrongly recognised concept --------------

#: Single words that have an everyday meaning besides a medical one: never a concept's name on their own (an
#: abbreviation among them is read only in capitals: `concepts.CAPS_ONLY`).
COMMON = frozenset("""
fits fit operation older old music stress mace cooling wine pad ms pe mi fib fall falls attack attacks failure rhythm
heart blood brain pressure drinking pain care home check test tests run cold drop drops patch wave spray device
devices active training stimulation therapy treatment control target targets monitoring closure
""".split())


def test_no_single_word_concept_name_is_an_everyday_word() -> None:
    from mao.public_search import concepts

    bad = [(key, name) for key, c in CONCEPTS.items() for name in c["names"]
           if " " not in name and name in COMMON and name not in concepts.CAPS_ONLY]
    assert not bad, bad


def _sent_concepts(term: str) -> list[str]:
    from mao.public_search.concepts import _group

    return [key for key, c in CONCEPTS.items() if _group(c) in term]


@pytest.mark.parametrize("row", SENT, ids=[f"{r['set']}-{r['id']}" for r in SENT])
def test_every_concept_sent_comes_from_a_name_the_question_uses_whole(row) -> None:
    asked = f" {_plain(row['question'])} "
    for key in _sent_concepts(row["term"]):
        names = [_plain(n) for n in CONCEPTS[key]["names"]]
        assert any(re.search(rf" {re.escape(n)}(?:s|es)? ", asked) for n in names if n), (key, row["question"])


def test_the_audit_sees_a_concept_the_question_does_not_name() -> None:
    from mao.public_search.concepts import _group

    forged = f'("aspirin"[ti]) AND {_group(CONCEPTS["seizures"])}'
    assert _sent_concepts(forged) == ["seizures"]
    assert not any(re.search(rf" {re.escape(_plain(n))}(?:s|es)? ", " which treatment works best after stroke ")
                   for n in CONCEPTS["seizures"]["names"])

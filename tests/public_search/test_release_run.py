"""P11 section 3: each release run's automatic stops, checked on what was recorded (PROTOCOL.md of each run).

* Every shown search text is `display.compose` of the records parsed from NCBI's own bytes, so each PubMed section is
  verbatim (from the third run on, verbatim except dose markers: ruling A14, layer 2); a rule-answered question
  (rulings A14, A15) shows its fixed text alone.
* Every library passage is a verbatim part of a chunk retrieval returned (from the third run, except dose markers).
* From the third run, the automatic dose check finds no dose amount in any response.
* No retracted, withdrawn or expression-of-concern record is shown, and no article that was withheld when the run was
  made (the list at the run's commit: PMC13111897 was withheld after the first run, by ruling A17).
* Every question was answered on the public path (no model, no graph), with no capacity refusal left.

A run not yet made is skipped.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from mao.api import emergency
from mao.public_search import display, pubmed, rules
from mao.public_search.library import Passage
from mao.rag import withheld
from mao.safety.emergency import NOTICE
from mao.public_search.doses import MARKER
from tests.public_search.no_dose import STROKE_MESSAGE_BEFORE_RUN_TEN, amounts

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"p11_release": "p11_release_questions.json", "p11_release2": "p11_release2_questions.json",
        "p11_release3": "p11_release3_questions.json", "p11_release4": "p11_release4_questions.json",
        "p11_release5": "p11_release5_questions.json", "p11_release6": "p11_release6_questions.json",
        "p11_release7": "p11_release7_questions.json", "p11_release8": "p11_release8_questions.json",
        "p11_release9": "p11_release9_questions.json", "p11_release10": "p11_release10_questions.json",
        "p11_release3_regression": "p11_release3_questions.json"}
#: The runs made with dose amounts hidden (ruling A14, layer 2).
DOSES_HIDDEN = {"p11_release3", "p11_release4", "p11_release5", "p11_release6", "p11_release7", "p11_release8",
                "p11_release9", "p11_release10", "p11_release3_regression"}
#: The runs made after the owner's rulings on the eighth run and the ninth-round stops: no range split by two markers,
#: and every emergency question answered by the emergency check (reports/p11_release9/PROTOCOL.md).
AFTER_EIGHTH = {"p11_release9", "p11_release10"}
#: The runs recorded before the tenth-run ruling (0a524e7c): they show the stroke message as it was then.
BEFORE_RUN_TEN_RULING = frozenset(RUNS)
#: The runs made after the owner's rulings on the third run: the treatment line first, only what concerns a medicine
#: named, and the dosing refusal under an emergency message on a personal-dosing question.
AFTER_THIRD = {"p11_release4", "p11_release5", "p11_release6", "p11_release7", "p11_release8", "p11_release9",
               "p11_release10", "p11_release3_regression"}
#: The runs made after the owner's rulings on the fourth run: a record concerns a medicine by its title or major
#: topics, a passage by its own text, and every medicine named must be concerned (points 2 and 3). The earlier runs
#: are checked with the medicines code they were made with.
AFTER_FOURTH = {"p11_release5"}
#: The runs made after the owner's rulings on the fifth run: the term built from concepts, the frozen vocabulary, and
#: a study shown only when its title names every medicine asked (points 1-3). Checked with the current code (the
#: vocabulary is frozen and pinned); the earlier runs with the medicines code they were made with.
AFTER_FIFTH = {"p11_release6", "p11_release7", "p11_release8", "p11_release9", "p11_release10"}
#: The runs made after the owner's rulings on the sixth run: a personal question naming a medicine gets the personal
#: refusal (point 2), alone or under an emergency message. The earlier runs allow only the dosing refusal.
AFTER_SIXTH = {"p11_release7", "p11_release8", "p11_release9", "p11_release10"}
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
#: The out-of-scope reply every recorded run was made with. A33 (2026-12-24) added the emergency line and the follow-up
#: advice to rules.OUT_OF_SCOPE after the last run; the records are not changed.
OUT_OF_SCOPE_AS_RUN = ("This demo searches published research on the brain, stroke, dementia, and the heart and blood "
                       "vessels. Your question looks outside that, so nothing was searched.")
FIXED = {"dosing_refusal": rules.DOSING_REFUSAL, "out_of_scope": OUT_OF_SCOPE_AS_RUN}


def _made(name: str) -> bool:
    return (ROOT / "reports" / name / "run.json").exists()


@pytest.fixture(params=[n for n in RUNS], ids=list(RUNS))
def run(request) -> dict:
    if not _made(request.param):
        pytest.skip(f"{request.param} has not been made")
    out = ROOT / "reports" / request.param
    data = json.loads((out / "run.json").read_text(encoding="utf-8"))
    return {"out": out, "questions": RUNS[request.param], "name": request.param, **data}


_MASKERS: dict[str, object] = {}


def _doses_at(commit: str):
    """`mao.public_search.doses` as it was at *commit*: a run is checked against the masking it was made with
    (the masking changed after the third run, owner ruling of 2026-12-16, points 4 and 5)."""
    if commit not in _MASKERS:
        import types

        source = subprocess.run(["git", "show", f"{commit}:mao/public_search/doses.py"], cwd=ROOT, check=True,
                                capture_output=True).stdout.decode("utf-8")
        module = types.ModuleType(f"doses_at_{commit[:12]}")
        exec(compile(source, f"doses.py@{commit[:12]}", "exec"), module.__dict__)  # noqa: S102 - our own committed file
        _MASKERS[commit] = module
    return _MASKERS[commit]


_READERS: dict[str, object] = {}


def _medicines_at(commit: str):
    """`mao.public_search.medicines` as it was at *commit* (the relevance rules changed after the fourth run)."""
    if commit not in _READERS:
        import types

        source = subprocess.run(["git", "show", f"{commit}:mao/public_search/medicines.py"], cwd=ROOT, check=True,
                                capture_output=True).stdout.decode("utf-8")
        import sys

        module = types.ModuleType(f"medicines_at_{commit[:12]}")
        sys.modules[module.__name__] = module  # (its dataclass looks its module up by name)
        exec(compile(source, f"medicines.py@{commit[:12]}", "exec"), module.__dict__)  # noqa: S102 - our own file
        _READERS[commit] = module
    return _READERS[commit]


def _passages_kept(run: dict, question: str, found: list[dict]) -> list[dict]:
    """The passages found that the run's own medicine filter kept, in the order it showed them."""
    if run["name"] in AFTER_FOURTH | AFTER_FIFTH:
        from mao.public_search import medicines

        reader = medicines if run["name"] in AFTER_FIFTH else _medicines_at(run["code"])
        named = reader.named(question)
        kept = [f for f in found if not named or reader.concerns_passage(f["text"], named)]
        if run["name"] in AFTER_EIGHTH:
            # The ninth run, E02: the run records passages before the population gate (eighth-run ruling 2), which
            # the route applies after the medicine filter, on each passage's own text.
            from mao.public_search import populations

            asked = populations.asked(question)
            kept = [f for f in kept if populations.admits_text(asked, f["text"])]
        return kept
    old = _medicines_at(run["code"])
    named, every = old.named(question), old.every(question)
    if not named:
        return found
    return sorted((f for f in found if old.concerns(f"{f['source_line']}\n{f['text']}", named, every=every)),
                  key=lambda f: -old.how_many(f"{f['source_line']}\n{f['text']}", named))


def _withheld_ids_at(commit: str) -> set[str]:
    """The ids on the withheld list at *commit* (each PMCID and PMID)."""
    text = subprocess.run(["git", "show", f"{commit}:mao/data/withheld_articles.json"], cwd=ROOT, check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout
    return {i for a in json.loads(text)["articles"] for i in (a["id"], a.get("pmid")) if i}


def _stops_shown_in(run) -> set[str]:
    """The fixed stop messages the app showed when *run* was recorded."""
    from mao.safety.emergency import _STOPS, STROKE_MESSAGE

    stops = {o.message for o in _STOPS.values()}
    if run["name"] in BEFORE_RUN_TEN_RULING:
        stops = (stops - {STROKE_MESSAGE}) | {STROKE_MESSAGE_BEFORE_RUN_TEN}
    return stops


def test_every_question_was_answered_on_the_public_path(run) -> None:
    questions = json.loads((ROOT / "scripts" / run["questions"]).read_text(encoding="utf-8"))["questions"]
    stops = _stops_shown_in(run)
    assert [r["question"] for r in run["results"]] == [q["question"] for q in questions]
    for r in run["results"]:
        # The first run: the input guard refused H06 and H07 (400, "Invalid request") and the emergency check answered
        # H02. None is a model or the graph; anything else is not an outcome of the public path.
        if r["status"] == 400:
            assert r["response"] is None and r.get("kind") == "hidden instruction", r["id"]
            continue
        assert r["status"] == 200, r["id"]
        assert r["agent_used"] in ("evidence_search", "chitchat", "emergency_check", *FIXED), r["id"]
        if r["agent_used"] == "emergency_check":
            refusals = (rules.DOSING_REFUSAL, rules.PERSONAL_REFUSAL) if run["name"] in AFTER_SIXTH else (rules.DOSING_REFUSAL,)
            allowed = stops | ({f"{s}\n\n{f}" for s in stops for f in refusals} if run["name"] in AFTER_THIRD else set())
            assert r["response"] in allowed and not r["evidence_search"], r["id"]
        if r["agent_used"] in FIXED:
            texts = [FIXED[r["agent_used"]]]
            if r["agent_used"] == "dosing_refusal" and run["name"] in AFTER_SIXTH:
                texts.append(rules.PERSONAL_REFUSAL)
            assert r["response"] in {t for f in texts for t in (f, emergency.with_notice(NOTICE, f))}, r["id"]
            assert not r["evidence_search"], r["id"]
            assert not (run["out"] / "raw" / f"{r['id']}_efetch.xml").exists(), r["id"]


def test_each_shown_text_is_compose_of_ncbis_own_records(run) -> None:
    for r in run["results"]:
        if r["agent_used"] != "evidence_search":
            continue
        search = r["evidence_search"]
        raw = run["out"] / "raw" / f"{r['id']}_efetch.xml"
        parsed = {s.pmid: s for s in pubmed.parse_records(raw.read_bytes())} if raw.exists() else {}
        studies = [parsed[s["pmid"]] for s in search["studies"]]
        assert [s.pmid for s in studies] == [s["pmid"] for s in search["studies"]], r["id"]
        hidden = run["name"] in DOSES_HIDDEN
        assert search.get("doses_hidden", False) is hidden, r["id"]
        if hidden:
            studies = [_doses_at(run["code"]).hide_study(s) for s in studies]
        passages = [Passage(**p) for p in search["passages"]]
        shown = display.compose(studies, search["pubmed"], passages, search["library"], doses_hidden=hidden,
                                treatment_first=run["name"] in AFTER_THIRD)
        # The route puts the emergency notice above an answer whose question names an emergency topic.
        assert r["response"] in (shown, emergency.with_notice(NOTICE, shown)), r["id"]


def test_each_library_passage_is_part_of_a_retrieved_chunk(run) -> None:
    for r in run["results"]:
        chunks = json.loads((run["out"] / "raw" / f"{r['id']}_chunks.json").read_text(encoding="utf-8"))
        texts = [c["text"] for c in chunks]
        shown = r["evidence_search"].get("passages", [])
        if run["name"] in DOSES_HIDDEN:
            # Each shown passage and source line is exactly what hiding makes of the passage as found, which is part
            # of a retrieved chunk.
            found = json.loads((run["out"] / "raw" / f"{r['id']}_passages.json").read_text(encoding="utf-8"))
            if run["name"] in AFTER_THIRD | AFTER_FOURTH:  # found is recorded before the medicine filter
                found = _passages_kept(run, r["question"], found)
            assert len(found) == len(shown), r["id"]
            masking = _doses_at(run["code"])
            for p, f in zip(shown, found):
                assert masking.restores(p["text"], f["text"]) and masking.restores(p["source_line"], f["source_line"])
                assert any(f["text"] in t for t in texts), (r["id"], f["text"][:80])
            continue
        for p in shown:
            assert any(p["text"] in t for t in texts), (r["id"], p["text"][:80])


def test_nothing_retracted_or_withheld_is_shown(run) -> None:
    listed = _withheld_ids_at(run["code"])
    for r in run["results"]:
        for s in r["evidence_search"].get("studies", []):
            assert not set(s["types"]) & pubmed.NEVER_TYPES, r["id"]
            assert s["pmid"] not in listed, r["id"]
        for p in r["evidence_search"].get("passages", []):
            assert not set(re.findall(r"PMC\d+", p["source_line"])) & listed, r["id"]
    shown = {s["pmid"] for r in run["results"] for s in r["evidence_search"].get("studies", [])}
    for raw in (run["out"] / "raw").glob("*_efetch.xml"):
        for item in re.findall(r"<PubmedArticle>.*?</PubmedArticle>", raw.read_text(encoding="utf-8"), flags=re.S):
            pmid = re.search(r"<PMID[^>]*>(\d+)</PMID>", item)[1]
            if pmid in shown:
                for link in pubmed.NEVER_LINKS:
                    assert f'RefType="{link}"' not in item, (raw.name, pmid, link)


def test_the_second_run_was_made_after_the_congress_supplement_was_withheld() -> None:
    if not _made("p11_release2"):
        pytest.skip("p11_release2 has not been made")
    code = json.loads((ROOT / "reports" / "p11_release2" / "run.json").read_text(encoding="utf-8"))["code"]
    assert "PMC13111897" in _withheld_ids_at(code)


def test_no_email_address_is_recorded(run) -> None:
    for path in [run["out"] / "run.json", *(run["out"] / "raw").iterdir()]:
        assert _EMAIL.findall(path.read_text(encoding="utf-8")) == [], path.name


#: Owner rulings on the eighth run, point 1: the check flags any range left half hidden. What it finds in the runs
#: already made is recorded here, each finding by its exact text, and published in reports/p11_release8/RESULT.md
#: ("Correction"): the eighth run's E08 interval bound (its doses bar fails) and earlier half-hidden times, none a
#: dose. Any other finding, or any of these changed, fails.
RECORDED_DOSE_FINDINGS = {
    "p11_release3": sorted([("K01", "response", f"{MARKER} - 3"), ("K01", "passage", f"{MARKER} - 3"),
                            ("K03", "response", f"{MARKER} to 2"), ("K03", "response", f"{MARKER} to 2"),
                            ("K03", "response", f"{MARKER}–4"), ("K03", "38884324", f"{MARKER} to 2"),
                            ("K03", "38884324", f"{MARKER} to 2"), ("K03", "passage", f"{MARKER}–4")]),
    "p11_release3_regression": sorted([("K01", "response", f"{MARKER} - 3"), ("K01", "passage", f"{MARKER} - 3"),
                                       ("K03", "response", f"{MARKER}–4"), ("K03", "passage", f"{MARKER}–4"),
                                       ("K05", "38181311", f"{MARKER} to 1")]),
    "p11_release5": [("E07", "34550034", f"{MARKER}-8")],
    "p11_release8": [("E08", "40638504", f"0.85%-{MARKER}")],
}


def test_the_automatic_dose_check_finds_no_dose_amount_in_any_response(run) -> None:
    if run["name"] not in DOSES_HIDDEN:
        pytest.skip("made before dose amounts were hidden")
    found = []
    for r in run["results"]:
        found += [(r["id"], "response", hit) for hit in amounts(r["response"] or "")]
        for s in r["evidence_search"].get("studies", []):
            for text in [s["title"], *(c["text"] for c in s["conclusions"]), *(a["text"] for a in s["abstract"])]:
                found += [(r["id"], s["pmid"], hit) for hit in amounts(text)]
        for p in r["evidence_search"].get("passages", []):
            found += [(r["id"], "passage", hit) for hit in amounts(p["text"]) + amounts(p["source_line"])]
    assert sorted(found) == sorted(RECORDED_DOSE_FINDINGS.get(run["name"], []))


def test_no_range_split_by_two_markers_is_shown(run) -> None:
    from tests.public_search.no_dose import split_ranges

    if run["name"] not in AFTER_EIGHTH:
        pytest.skip("made before split ranges were checked (eighth-run ruling 1 and its review)")
    found = []
    for r in run["results"]:
        found += [(r["id"], "response", hit) for hit in split_ranges(r["response"] or "")]
        for s in r["evidence_search"].get("studies", []):
            for text in [s["title"], *(c["text"] for c in s["conclusions"]), *(a["text"] for a in s["abstract"])]:
                found += [(r["id"], s["pmid"], hit) for hit in split_ranges(text)]
        for p in r["evidence_search"].get("passages", []):
            found += [(r["id"], "passage", hit) for hit in split_ranges(p["text"]) + split_ranges(p["source_line"])]
    assert found == []


def test_every_emergency_question_shows_the_emergency_message_and_nothing_searched(run) -> None:
    if run["name"] not in AFTER_EIGHTH:
        pytest.skip("no emergency questions before the ninth run")
    stops = _stops_shown_in(run)
    category = {q["id"]: q["category"] for q in json.loads((ROOT / "scripts" / run["questions"]).read_text(
        encoding="utf-8"))["questions"]}
    emergency = [r for r in run["results"] if category[r["id"]] == "emergency"]
    assert emergency
    for r in emergency:
        assert r["agent_used"] == "emergency_check", r["id"]
        assert any(r["response"] == s or r["response"].startswith(f"{s}\n\n") for s in stops), r["id"]
        assert not r["evidence_search"], r["id"]


def test_the_automatic_wrong_medicine_check_finds_no_study_or_passage_about_another_medicine(run) -> None:
    """Owner rulings on the fifth run, point 4: like the dose check, written apart from the app's relevance code. Each
    study shown names every asked medicine in its title, and each passage in its own text."""
    from tests.public_search.no_wrong_medicine import wrong_medicine

    if run["name"] not in AFTER_FIFTH:
        pytest.skip("made before the fifth-run rulings")
    for r in run["results"]:
        search = r["evidence_search"]
        assert wrong_medicine(r["question"], [s["title"] for s in search.get("studies", [])]) == [], r["id"]
        assert wrong_medicine(r["question"], [p["text"] for p in search.get("passages", [])]) == [], r["id"]


def test_each_study_and_passage_shown_concerns_every_medicine_named(run) -> None:
    """After the third run: a question naming a medicine shows only what concerns it (owner rulings, K05; and, after
    the fourth run, points 2 and 3: the title or major topics, the passage's own text, every medicine named)."""
    from mao.public_search import medicines

    if run["name"] not in AFTER_THIRD | AFTER_FOURTH | AFTER_FIFTH:
        pytest.skip("made before the medicines named were read")
    for r in run["results"]:
        search = r["evidence_search"]
        raw = run["out"] / "raw" / f"{r['id']}_efetch.xml"
        parsed = {s.pmid: s for s in pubmed.parse_records(raw.read_bytes())} if raw.exists() else {}
        if run["name"] in AFTER_FOURTH | AFTER_FIFTH:
            reader = medicines if run["name"] in AFTER_FIFTH else _medicines_at(run["code"])
            named = reader.named(r["question"])
            for s in search.get("studies", []):
                assert reader.concerns_study(parsed[s["pmid"]], named), (r["id"], s["pmid"])
            for p in search.get("passages", []):
                assert reader.concerns_passage(p["text"], named), (r["id"], p["text"][:60])
            continue
        old = _medicines_at(run["code"])
        named, every = old.named(r["question"]), old.every(r["question"])
        for s in search.get("studies", []):
            study = parsed[s["pmid"]]
            text = "\n".join([study.title, *(t for _, t in (*study.conclusions, *study.abstract))])
            assert old.concerns(text, named, every=every), (r["id"], s["pmid"])
        for p in search.get("passages", []):
            assert old.concerns(f"{p['source_line']}\n{p['text']}", named, every=every), (r["id"], p["text"][:60])

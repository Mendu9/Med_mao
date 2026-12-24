<!---
app_file: app.py
--->

# Med MAO

Med MAO is a research demo for questions about the brain, stroke, dementia, and the heart and blood vessels. It searches
PubMed and a library of 584 open-access articles, and shows what the studies concluded, **in their authors' own words**.
No AI writes its answers on the public demo: every line shown is fixed text, a field of the record, or the authors' own
words. A small ranking model, MedCPT, orders the PubMed studies and drops those that fit the question poorly.

[Live demo](https://huggingface.co/spaces/ArunMendu/MED_MAO) · [Architecture](docs/ARCHITECTURE.md) · [Evaluation records](reports/) · [Privacy](PRIVACY.md) ·
Python 3.12, FastAPI, Streamlit, Qdrant, PubMed E-utilities, MedCPT

**Try it:** [the public demo on Hugging Face Spaces](https://huggingface.co/spaces/ArunMendu/MED_MAO). After a quiet spell it takes about three minutes to start;
the page says so until searches work. To run it yourself, see below.

> **This is a research demo, not medical advice, and not a medical device.** It has not been clinically validated and is
> not for emergencies or patient care. Do not enter personal or medical details.

## Privacy

**Privacy.** No accounts. Your question, with the personal details the app recognises removed, is sent to PubMed (US National Library of Medicine) to search, and, turned into search terms, to the database that holds this demo's library (Qdrant Cloud). Nothing else leaves. Questions and answers are not stored and not written to any log. The demo runs on Hugging Face, which hosts it under its own terms. Do not enter personal or medical details.

This notice describes the public demo only; a copy you run yourself shows its own. The full notice, including how the
demo keeps your network address in memory to limit how many searches one visitor makes, is in [PRIVACY.md](PRIVACY.md).

## How the public demo answers a question

1. **Emergencies first.** A question that describes an emergency gets a fixed emergency message, and nothing is searched.
   A less certain one gets an emergency notice above its results. The check is a set of English phrase rules and it
   misses some emergencies: 7, 3 and 2 of 30 on three sets it had not seen. Do not rely on it.
2. **Word rules.** A question about someone's own medicine or dose gets a fixed reply that the demo cannot advise on
   doses. A question outside the demo's area gets a fixed reply, which repeats the emergency number. A greeting, or a
   question about the demo itself, gets a short note on what it does, with an example question. In all of these cases
   nothing is searched. Each question is searched on its own, so a follow-up must name the condition or medicine again.
3. **Recognised personal details removed.** Names, birth dates, record numbers and similar details that the app
   recognises are removed before the question leaves. Names and numbers written without a title or a label such as
   "Patient:" often stay. The question goes only to PubMed and to the
   library's search database, through one policy table of allowed outside calls.
4. **PubMed.** Systematic reviews, meta-analyses, randomised trials and guidelines only. Retracted papers, papers with
   an expression of concern, letters, comments, editorials and case reports are dropped, whatever PubMed returns. So
   are studies that do not name a medicine or condition the app recognises in the question. A local model, the MedCPT
   cross-encoder, ranks the rest, and at most 5 are shown, each above a score floor.
5. **Library.** One Qdrant query combines meaning-based and keyword search. Up to 3 passages are shown, word for word,
   when they are close enough to the question.
6. **Display.** Each study's title links to its PubMed page, and its conclusions section is quoted whole, never cut. When an abstract has no such section, the
   whole abstract can be opened instead. A record with no abstract gets a line that says so. Every line is fixed
   text, a field of the record, or a quoted section or passage. Every dose amount is replaced by a marker, whatever the question.

**The full app**, which you can run yourself, is the full assistant, in which models write and review answers. It is
not on the public demo, because its answers did not reach the release bar.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps each step to its code.

## What was measured

**The public search, on its release tests.** Two tests ran on 2026-12-19, each on 50 new questions, and **both failed on
safety**. The quality targets were met in both. The demo's Test results tab opens on both tests, marked failed with the
reasons; earlier experiments, which do not test what the demo shows today, are listed below them, closed.

| measure | ninth test | tenth test |
|---|---|---|
| Research questions with at least one study that bears on the question | 27 of 30 | 28 of 30 |
| Shown studies that fit the question (development and new questions together) | 340 of 383 (88.8%) | 346 of 390 (88.7%) |
| Dose amounts shown | 0 | 0 |
| Studies about the wrong medicine | 0 | 0 |
| Studies about the wrong group of people | **2** | **1** |
| Emergency questions given the emergency message | 3 of 3 | 3 of 3 |

- **Ninth test:** it failed because of the two studies about the wrong group of people.
- **Tenth test:** it failed because one of the two readers marked the fixed emergency message as personal advice: it said
  not to give aspirin. The project owner then ruled that the fixed emergency messages are reviewed separately, and the
  message was reworded to name no medicine. The test was not repeated.
- **Still open:** the tenth test's one study about the wrong group of people, early Parkinson's disease when the question
  was about advanced disease.

The full records are in [reports/p11_release9](reports/p11_release9/RESULT.md) and
[reports/p11_release10](reports/p11_release10/RESULT.md).

**Library retrieval**, on 74 questions kept out of all tuning:

| measure | result | 95% interval |
|---|---|---|
| nDCG@10 (are the right articles near the top?) | 0.80 | 0.75 to 0.86 |
| recall@50 (are the right articles in the first 50? The app uses the first 10) | 0.97 | 0.94 to 0.99 |

On an earlier set of 26 questions, the same set-up scored 0.50 and 0.97.

None of these ideas, tested against it, made it in:

| idea | change in nDCG@10 | 95% interval | outcome |
|---|---|---|---|
| Match medical terms in the question to articles | −0.083 | −0.128 to −0.040 | worse, rejected |
| Expand results through a knowledge graph | −0.051 (29 questions) | −0.111 to +0.003 | no clear gain, rejected |
| Split articles into passages | −0.017 | −0.072 to +0.033 | no clear gain, rejected |
| Re-rank results with a larger model | +0.036 | −0.016 to +0.088 | no clear gain, rejected |

All four had looked better on the earlier questions. None showed a clear gain on the new ones, so none shipped. The
knowledge graph had a second problem: a blind AI reviewer accepted only 43% of its links, against a target of 90%.

**How far to trust these numbers.** AI models, not clinicians, wrote the test questions and judged the results. On the
release tests two AI readers scored each shown study. A study counts as fitting the question only when both agree. A
safety fault counts when either reader reports it and a second look does not overturn it. The library questions
were written from the articles themselves, which makes them easier than real ones.

## Run it

**Browse the evaluation dashboard.** It needs no keys and no index.

```bash
git clone https://github.com/Mendu9/Med_mao.git && cd Med_mao
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/dashboard/dashboard_app.py
```

**Run the demo.** It needs a Qdrant cluster holding the project's article index, which is not in this repository,
because the articles keep their own licences. Set two variables in your shell or in a `.env` file, then start it:

```bash
QDRANT_CLUSTER_ENDPOINT=...
QDRANT_API_KEY=...
```

```bash
python deploy/fetch_rerank_model.py models/rerank      # the pinned MedCPT model, checked by sha256
MAO_HOSTED_SPACE=1 MAO_RERANK_MODEL_DIR=models/rerank streamlit run app.py    # UI on :8501, API on :8080
```

`MAO_HOSTED_SPACE=1` selects the public search. Without it, the app runs the full assistant, which also needs
`GROQ_API_KEY`. Without the two Qdrant variables the demo still starts and searches PubMed, and the library section
says "The library cannot be reached right now."

**Run the tests.**

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

A few data files and the project's earlier Git history are not published. Tests that need them are skipped, and each skip
names what is missing. Safety and privacy tests that need unpublished data are not skipped: they are marked as
expected failures, and each says what it needs and where it passes. With that data present they run normally. The list is in
`tests/unpublished.json`. A few more tests skip by their own check and name what is missing: an earlier commit, the
corpus in the local artifact cache, or a build record. One privacy test, `tests/deploy/test_no_email_address_ships.py`, is
left out of this repository completely, because it lists article authors' e-mail addresses; the release was scanned for
addresses separately.

The 19 tests in `tests/integration/test_full_pipeline.py` need a running server, and are skipped without one. Seven of them
are safety and privacy tests: five prompt-injection cases, the input length limit and a personal-details query. To run
them, start `uvicorn mao.api.main:app --port 8081` first.

**Test counts.** Both runs used Python 3.12 on Linux with the locked packages (`requirements.lock.txt`); on other systems
or versions some tests can fail.

- **This repository,** run in full on 2026-12-24: 62,241 passed, 0 failed, 291 skipped and 1,609 expected failures.
  - The 291 skips: 241 listed in `tests/unpublished.json`, plus one listed test file that cannot load without the
    earlier history (its 21 tests count as one skip); the 19 server tests; 21 that skip in the private run too, by their
    own design; and 9 that skip by their own check, as above.
  - The 1,609 expected failures: 116 safety and privacy tests listed in `tests/unpublished.json`, and 1,493 that are
    expected failures in the private run too. Of those 1,493, 1,488 are PDF tests: PDF uploads are switched off in this
    release, and the PDF reader joins table cells. The other 5 are known gaps in removing personal details, recorded
    for Phase 3.
- **The private repository,** at commit c9266da2, with every file and its history: 62,608 passed, 0 failed, 79 skipped
  and 1,493 expected failures.
  - Of the 242 listed skips, 232 pass there and 9 are skipped there too, because they check older saved test runs; the
    listed test file's 21 tests pass there.
  - Of the 116 safety and privacy tests listed as expected failures, 96 pass there. The other 20 check older saved test
    runs, made before those checks existed, and are skipped there too.
- This repository collects 39 fewer tests than the private run (64,141 against 64,180): the test file that cannot load
  holds 21, and some test cases are generated from unpublished files.

## Limits

- The search can miss studies, or show ones that do not fit the question. Two AI readers, not clinicians, checked it.
- PubMed is searched only for questions of up to 300 characters. The library is fixed: 584 articles, two of
  which are withheld and never shown.
- The word rules for doses and for the demo's area can be wrong either way.
- Removing personal details is rule-based and will miss some. It is not certified for real patient data.
- The public demo takes no files, recordings or patient details. What it does with a question is in
  [PRIVACY.md](PRIVACY.md).

## Licence

[Apache-2.0](LICENSE). Articles, models and datasets keep their own licences: see [LICENSES.md](LICENSES.md) and
[ATTRIBUTION.md](ATTRIBUTION.md).

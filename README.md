<!---
app_file: app.py
--->

# Med MAO

Med MAO is a research demo for questions about the brain, stroke, dementia, and the heart and blood vessels. It searches
PubMed and a library of 580 open-access articles, and shows what the studies concluded, **in their authors' own words**.
No AI writes its answers on the public demo: every line shown is fixed text, a field of the record, or the authors' own
words. A small ranking model, MedCPT, orders the PubMed studies and drops those that fit the question poorly.

[Live demo](https://huggingface.co/spaces/ArunMendu/MED_MAO) · [Architecture](docs/ARCHITECTURE.md) · [Privacy](PRIVACY.md) ·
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
   A less certain one gets an emergency notice above its results. The check is a set of English and German phrase rules
   and it misses some emergencies: 7, 3 and 2 of 30 on three English sets it had not seen. On 30 German messages it had
   not seen, 28 got the full message and the other two the notice. Do not rely on it.
   A question for an emergency number gets the numbers of the country it names, from a fixed list with its sources.
2. **Word rules.** A question about someone's own medicine, type of medicine or dose gets a fixed reply that the demo
   cannot advise on doses. A question outside the demo's area gets a fixed reply, which repeats the emergency number. A
   greeting, or a question about the demo itself, gets a short note on what it does, with an example question. A question
   in German gets a reply in German, with English words to search for where the app knows them. In all of these cases
   nothing is searched. Each question is searched on its own, so a follow-up must name the condition or medicine again.
3. **Recognised personal details removed.** Names, birth dates, record numbers and similar details that the app
   recognises are removed before the question leaves. Names and numbers written without a title or a label such as
   "Patient:" often stay. The question goes only to PubMed and to the
   library's search database, through one policy table of allowed outside calls.
4. **PubMed.** Systematic reviews, meta-analyses, randomised trials and guidelines only. Retracted papers, papers with
   an expression of concern, letters, comments, editorials and case reports are dropped, whatever PubMed returns. So
   are studies that do not name a medicine or condition the app recognises in the question. A local model, the MedCPT
   cross-encoder, ranks the rest, and at most 5 are shown, each above a score floor. Everyday words are searched as
   medical terms, and the page says which. When few studies match every part of the question, one part is left out and
   the page says so, but never a medicine or a group of people such as children.
5. **Library.** One Qdrant query combines meaning-based and keyword search. Up to 3 passages are shown, word for word,
   when they are close enough to the question.
6. **Display.** Each study's title links to its PubMed page, and its conclusions section is quoted whole, never cut. When an abstract has no such section, the
   whole abstract can be opened instead. A record with no abstract gets a line that says so. Every line is fixed
   text, a field of the record, or a quoted section or passage. Every dose amount is replaced by a marker, whatever the question.

**The Medical updates tab** is separate from the search. It lists new titles, with dates and links, from the World Health
Organization (WHO), the European Medicines Agency (EMA), the European Centre for Disease Prevention and Control (ECDC) and
the US registry ClinicalTrials.gov. The demo asks these sources about twice a day and sends them nothing about the visitor;
the titles are not checked by us and are not used in the search or its answers. For WHO, the tab shows about the last year
of news and the last 100 outbreak notices, from WHO's own list. For EMA, ECDC and ClinicalTrials.gov, a GitHub job
(`.github/workflows/updates-history.yml`) keeps older entries and earlier titles in one file on the branch
`updates-history`; trials stay in it for 90 days after their last change. The demo's server reads that file from GitHub;
the visitor's browser does not. WHO's titles are for information, not for commercial use: whoever earns money with a copy
of this app must ask WHO first.

**The full app**, which you can run yourself, is the full assistant, in which models write and review answers. It is
not on the public demo, because its answers did not reach the release bar.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps each step to its code.

## What was measured

**The search of version 1.2, on 100 new questions, 2026-12-25.** At least one study was shown for 91 of them. Two AI
readers each judged the same 200 shown studies, drawn at random: 83% and 82% said something about the question, and 4 of
the 200 were about the wrong group of people. So about one shown study in six does not help with the question. After this
test only rules for refusals and emergencies were changed; the 301 other test questions still show the same studies, except
one. Versions 1.2.1 and 1.2.2 search in the same way. They also leave out studies that were retracted and then published
again, and two more library articles.

**An earlier version, on its release tests.** Two tests ran on 2026-12-19, each on 50 new questions, and **both failed on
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

The demo's Test results tab shows both tests.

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
MAO_HOSTED_SPACE=1 MAO_RERANK_MODEL_DIR=models/rerank python -m app.serve run app.py    # UI on :8501, API on :8080
```

`MAO_HOSTED_SPACE=1` selects the public search. Without it, the app runs the full assistant, which also needs
`GROQ_API_KEY`. Without the two Qdrant variables the demo still starts and searches PubMed, and the library section
says "The library cannot be reached right now."

**Run the tests.**

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

This repository holds the app and the tests of the app. The tests of the project's own experiments and the run records
they read are not published. A few tests that need such a file are skipped, and each skip names what is missing; the
list is in `tests/unpublished.json`. The 19 tests in `tests/integration/test_full_pipeline.py` need a running server:
start `uvicorn mao.api.main:app --port 8081` first, or they are skipped. On each change, GitHub runs a quick part of the
tests (`.github/workflows/tests.yml`).

**Test counts.** Python 3.12 on Linux with the locked packages (`requirements.lock.txt`); on other systems or versions
some tests can fail.

- **This repository,** version 1.2.1, run in full on 2026-12-26: 58,677 passed, 0 failed, 62 skipped and 75 expected
  failures. Most of the expected failures are PDF tests: PDF uploads are switched off in this release. A few are known gaps in removing
  personal details.
- **The private repository,** version 1.2.1 (commit cc9be28c), with every file and test: 68,293 passed, 0 failed, 88 skipped and
  79 expected failures.

## Limits

- The search can miss studies, or show ones that do not fit the question. Two AI readers, not clinicians, checked it.
- PubMed is searched only for questions of up to 300 characters. The library is fixed: 584 articles, four of
  which are withheld and never shown.
- The word rules for doses and for the demo's area can be wrong either way.
- Removing personal details is rule-based and will miss some. It is not certified for real patient data.
- The public demo takes no files, recordings or patient details; its server refuses a file and does not keep it. What it
  does with a question is in [PRIVACY.md](PRIVACY.md).

## Licence

[Apache-2.0](LICENSE). Articles, models and datasets keep their own licences: see [LICENSES.md](LICENSES.md) and
[ATTRIBUTION.md](ATTRIBUTION.md).

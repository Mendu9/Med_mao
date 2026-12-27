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
   not seen, 28 got the full message and the other two the notice. Do not rely on it. A plain question on the risk of
   having a heart attack or a stroke is searched; one that also tells of a sign someone has gets the emergency message.
   A question for an emergency number gets the numbers of the country it names, from a fixed list with its sources.
2. **Word rules.** A question about someone's own medicine, type of medicine or dose gets a fixed reply that the demo
   cannot advise on doses. A question outside the demo's area gets a fixed reply, which repeats the emergency number. A
   question that introduces a person by name is not searched; a name without such an introduction can be missed. A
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
   the page says so, but never a medicine or a group of people such as children. A study whose title names another stage
   of the illness than the question does, such as early instead of advanced disease, is left out. When fewer than 3
   studies are shown and there is still time, up to 3 more can follow under the heading "Related studies that may not
   answer your question exactly", with their conclusions folded. That is rare.
5. **Library.** One Qdrant query combines meaning-based and keyword search. Up to 3 passages are shown, word for word,
   when MedCPT finds that they fit the question; otherwise the page says "No close match in the library."
6. **Display.** While the search runs, the page names the step it is at. Then three studies are open and the others are
   folded, and so are the library passages below them. For each study the page shows:
   - its title, which links to its PubMed page, with the year, the journal and the type of study;
   - the authors' conclusion, whole, never cut. When an abstract has no conclusions section, the page shows the end of the
     abstract and says so, and the whole abstract can be opened;
   - one sentence on who was studied, and one on a limit or a doubt that the authors name. Fixed rules pick them from the
     abstract. When they pick none, the page says so and asks you to read the source; the authors may still name one.

   A record with no abstract, or with no conclusion that the page can find, gets a line that says so. Every line is fixed text, a field of the record, or the authors' own
   words. Every dose amount is replaced by a marker, whatever the question. When a question about a type of medicine is
   followed by something that may be the visitor's own symptom, a fixed line on top says to ask a doctor or pharmacist.

**The Medical updates tab** is separate from the search. It shows news from the World Health Organization (WHO), the
European Medicines Agency (EMA), the European Centre for Disease Prevention and Control (ECDC) and the US registry
ClinicalTrials.gov: titles, dates, links and, where the source gives one with its list, a short text of at most 50 words.
Titles and texts are the sources' own words, cut but never rewritten.

- **Most relevant** shows at most 8 events of the last four weeks: safety alerts, outbreaks and decisions on medicines
  first, then news on the tab's topics. Fixed word rules choose them, not AI, and they can misjudge a title. **Everything**
  has all entries.
- **Trials** are listed only when they are on illnesses of the brain, the heart or the blood vessels. They show their purpose, who can take part, status, countries, whether results are posted, and the date of the last
  update. What changed is said only when the demo has the record from before the change; otherwise it says "Record updated".
- The demo asks these sources about twice a day and sends them nothing about the visitor. We do not check the news, and the
  search and its answers do not use it.
- For WHO, the tab shows about the last year of news and the last 100 outbreak notices, from WHO's own list. For EMA, ECDC
  and ClinicalTrials.gov, a GitHub job (`.github/workflows/updates-history.yml`) keeps older entries, earlier titles and the
  record of a trial before its last change in one file on the branch `updates-history`, without the short texts. Trials stay
  in it for 90 days after their last change. The demo's server reads that file from GitHub; the visitor's browser does not.
- WHO's titles and texts are for information, not for commercial use: whoever earns money with a copy of this app must ask
  WHO first.

**The full app**, which you can run yourself, is the full assistant, in which models write and review answers. It is
not on the public demo, because its answers did not reach the release bar.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps each step to its code.

## What was measured

**Versions 1.3, 1.3.1 and 1.3.2, the version of this release, have not had a new test of their own yet.** There is one comparison
of 1.3 with 1.2, on 100 questions kept out of the work on 1.3: both versions show the same 262 studies as results. Two AI readers
each judged 90 of these studies: 81% said something about the question, and 1 of the 90 was about the wrong group of people.
The related studies are new in 1.3, and too few were read for a figure.

**The search of version 1.2, on 100 new questions, 2026-12-25.** At least one study was shown for 91 of them. Two AI
readers each judged the same 200 shown studies, drawn at random: 83% and 82% said something about the question, and 4 of
the 200 were about the wrong group of people. So about one shown study in six does not help with the question. After this
test only rules for refusals and emergencies were changed; the 301 other test questions still show the same studies, except
one. Versions 1.2.1 and 1.2.2 search in the same way. They also leave out studies that were retracted and then published
again, and two more library articles.

**An earlier version, on its release tests.** Two tests ran on 2026-12-19, each on 50 new questions, and **both failed on
safety**. The quality targets were met in both.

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

The demo's Evaluation & Reliability tab opens on the test of version 1.2 and says that version 1.3.2 has none of its own. Below
it stand both failed tests with their reasons. Their full results, and earlier experiments that do not test what the demo
shows today, are folded.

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
- **The private repository,** version 1.3.2 (commit a8c551ec), with every file and test, on 2026-12-27: 68,930 passed, 0 failed,
  100 skipped and 79 expected failures.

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

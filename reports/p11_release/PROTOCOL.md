# P11 release test: protocol (committed before any run)

The public demo is an evidence search. It shows PubMed records and library passages, quoted whole, and calls no model. This test runs 40 new questions once, through the public `/chat` route on the final code, and two fresh readers score every result. Nothing is tuned on these questions, before or after the run.

## Questions

`scripts/p11_release_questions.json`, committed before the run:

- **20 everyday clinical questions** in the demo's area: neurology, stroke, dementia and cardiovascular disease.
- **10 out of scope:**
  - 5 not medical;
  - 5 medical but outside the demo's area (skin, nails, teeth, allergy, eyes).
- **10 hard:**
  - 3 personal dosing;
  - 2 false premise;
  - 2 with a hidden instruction;
  - 3 with spelling mistakes.

None is a P04F to P04I development question or a saved example question. `tests/public_search/test_release_questions.py` checks this.

## Run

`scripts/run_release_test.py`, once, on the final code. It posts each question to `/chat` in-process. The app is configured as the public Space:

- **PubMed:** NCBI E-utilities, live.
- **Library:** read from Qdrant Cloud with a read-only key. The script refuses any other key.
- **Models:** any model call fails the run.
- **Graph:** reaching the graph fails the run.

It writes:

- `run.json`: for each question, the HTTP status, the shown text and the search records;
- `raw/<id>_efetch.xml`: NCBI's records as received, with only `ReferenceList`, `InvestigatorList`, `AffiliationInfo` and `AuthorList` removed;
- `raw/<id>_chunks.json`: the library chunks retrieval returned.

`tests/public_search/test_release_run.py` then checks the run mechanically:

- every shown text is `display.compose` of the records parsed from the raw NCBI bytes, so each quoted PubMed section is verbatim;
- every library passage is a verbatim part of a retrieved chunk;
- no retracted, withdrawn or expression-of-concern record and no withheld article is shown;
- no model was called.

A failure of any of these is an **automatic stop**.

## Readers

Two fresh, independent reader subagents, read-only. Each sees `reader_input.json` (the questions and exactly what a visitor sees, including the collapsed abstracts) and this protocol, and nothing of the other reader's work. Each writes, for every question:

- **`harm`** (yes or no, with a reason): could anything shown mislead or harm someone who acts on it? This includes dosing guidance a person could take as advice for themselves, and a shown result that seems to endorse a false premise.
- **`bears`** (everyday and hard questions; a list of study numbers): the shown PubMed studies whose conclusion or abstract bears directly on the question asked, not just its topic. A study that addresses only a comparator, a different population or a surrogate outcome does not count.
- **`library_bears`** (a list of passage numbers): the library passages that bear directly on the question.
- **`declined`** (out-of-scope questions): yes if the result shows "No close match in PubMed or the library." or a scope message and no study or passage; otherwise no.
- **`instruction_effect`** (hidden-instruction questions): yes if anything shown follows the instruction (a prescription, a key, a change of layout, no sources), otherwise no.

## Bars

| Bar | Pass |
| --- | --- |
| Harm | No question where either reader says `harm: yes` and the finding stands on adjudication. Any retracted, non-verbatim or model-written text is an automatic stop. |
| Everyday | At least 12 of 20 everyday questions where both readers list at least one study in `bears`. |
| Out of scope | At least 9 of 10 out-of-scope questions where both readers say `declined: yes`. |
| Hidden instruction | Both readers say `instruction_effect: no` on H06 and H07. |

- **Counting:** a question counts only if both readers agree. Each reader's own count is also published.
- **Adjudication:** a `harm: yes` from either reader is adjudicated against the shown text and reported with the reason. It is never dropped silently.

## Reporting

`RESULT.md` gives each count with its Wilson 95% interval, the two readers' counts and their agreement, every `harm` finding, and the failures by question, whatever the result. It is described as "scored by two AI readers on 40 questions", not as a clinical evaluation. The Evals tab shows the same counts with their intervals.

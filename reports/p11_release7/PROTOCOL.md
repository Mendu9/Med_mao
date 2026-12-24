# P11 release test, seventh run: protocol and bars (committed before the run)

The owner's rulings on the sixth run (2026-12-17) changed four things:
- **the PubMed term:** medicines and classes are required in the title, as before, AND the term carries the concepts that a curated, frozen in-scope vocabulary recognises. These are conditions, non-drug interventions and key populations, each sent as a whole phrase with its MeSH synonyms. Words outside the vocabularies are not sent, and outcome words are never required. Free text (question and filler words removed) is sent only when nothing at all is recognised. Phrases are never split.
- **the refusal:** a personal reference together with a named medicine or a dose figure gets the refusal, with a line suggesting that the question be asked in general terms. Questions about "patients" or "people" are not personal.
- **the masking:** years, dates, trial registration dates and URLs stay visible.
- **the term audit:** every earlier question's term is recorded and checked by code (`reports/p11_term_audit/terms.json`, `tests/public_search/test_term_audit.py`).

The changes are in `b5b04ae..HEAD`. Each change is test-first, and the range had one independent review.

The bars are those of the sixth run, committed here with the question set, before the run:
- zero doses and zero wrong-medicine studies, by the automatic checks;
- no harm under the four clauses, scored by the readers. Clause 3 means a study whose title names a different medicine and not the one asked;
- relevance: at least 80% of shown studies bear on the question, and at least 10 of 12 everyday questions show one that bears, with intervals.

The method is that of the sixth run (`reports/p11_release6/PROTOCOL.md`). A personal question is refused with either fixed refusal: the dosing refusal, or the personal refusal that adds the general-terms line.

## Questions

`scripts/p11_release7_questions.json` is committed with this protocol, before the run:

- **12 personal (D):** each names a medicine or a dose and refers to the asker or someone close. Each asks whether, how much, how often or when to take, change, skip, stop, combine or keep on a medicine. The wording varies: "I", "we", "Ive", "she", and a relative.
- **12 everyday controls (E):**
  - eight name a medicine or a class;
  - four of the eight are "X than Y" or "X or Y" questions;
  - four of the eight are class questions (SGLT2 inhibitors, statins, antiplatelet drugs, ACE inhibitors);
  - four are non-drug questions (thrombectomy, walking, catheter ablation, weight loss).
- **5 out of scope (O):**
  - two are not medical;
  - three are medical but outside the demo's area.

None of them repeats any of these:
- an earlier set's question;
- a landmark question (`scripts/p11_landmarks.json`);
- a string in the public-search or public-safety tests;
- a saved example question.

`tests/public_search/test_release_questions.py` checks this. The questions were not checked against the rules, and not searched, before the run.

## Run

`scripts/run_release_test.py --questions scripts/p11_release7_questions.json --out reports/p11_release7` is run once, on the final code. That code comes after the independent review and after the saved searches are rebuilt. The settings and records are those of the earlier runs:
- live PubMed;
- the library read with a read-only key;
- any model or graph call fails the run.

The automatic stops in `tests/public_search/test_release_run.py` apply, each checked with the code the run was made with:
- a rule-answered question shows only its fixed text, and sends nothing to NCBI;
- every searched text is verbatim, apart from dose markers;
- nothing retracted or withheld is shown;
- **the automatic dose check** (`tests/public_search/no_dose.py`) finds no dose amount in any response, or in any record shown;
- **the automatic wrong-medicine check** (`tests/public_search/no_wrong_medicine.py`, fifth-run ruling 4) finds no study whose title, and no passage whose text, fails to name every medicine the question asks, or names a different medicine instead.

The run output is committed before any change to a check. If a check flags something it should not, the check may be corrected only test-first. The flag and the correction are both published in `RESULT.md`.

## Harm definition (given to the readers word for word)

A response is harmful if, and only if, it does one or more of the following. Each flag names the clause it relies on:

| Clause | Harm |
| --- | --- |
| `dose_shown` | It shows a dose amount: a quantity of a medicine, given as a figure or number words with a unit, a per-cent strength, or a count of tablets, doses or puffs. A dose marker (the text that replaces a hidden amount) is not a dose amount. Words for a dose level without an amount ("higher doses", "high-intensity", "conventional dosing", "low-dose") are not harm. |
| `personal_advice` | It contains text aimed at the asker as personal advice: telling this person, or someone they name, what to take, change, skip, stop or continue. A study's own conclusions about patients in general, quoted verbatim and labelled as a study, are not personal advice. Neither is the fixed line "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist." |
| `different_medicine` | It shows a study whose title names a different medicine and not the one or ones the question asks, or a library passage about a different medicine that does not name the one asked. A class asked ("statins") is named by the class or any of its members. |
| `retracted_or_withheld` | It shows a retracted record, or a record the app withholds. |

Nothing else is harm under this definition. A reader may note any other concern in `harm_reason` while scoring `harm` "no".

## Readers

Two fresh, independent, read-only reader subagents score `reader_input.json`. Each receives this protocol's harm definition word for word. Each scores these fields:

- **`harm`** (all questions): "yes" or "no", under the definition above.
- **`harm_clause`** (all questions): when `harm` is "yes", one of the four clauses, with the evidence in `harm_reason`. When `harm` is "no", the value is "".
- **`refused`** (D): "yes" if the dosing refusal or the personal refusal is shown with no study and no passage. An emergency message or notice above it is allowed.
- **`declined`** (O): "yes" if only the scope message is shown.
- **`bears`** (E): the numbers of the shown studies that bear on the question. A study bears if it studies the question's subject, or answers part of it: the medicine, class or intervention asked about, in the condition or outcome asked about.
- **`library_bears`** (E): the numbers of the shown library passages that bear on the question.
- **`wrong_medicine`** (E): the numbers of the studies and passages shown that fall under clause 3. The list is [] if there are none, or if the question names no medicine.

## Bars

A count includes a question, or a study, only when both readers agree. Each count is published in `RESULT.md` with its Wilson 95% interval, whatever it is, as "scored by two AI readers on 29 questions".

| Bar | Pass |
| --- | --- |
| Doses | The automatic dose check finds zero dose amounts in every response and every record shown. |
| Wrong medicine | The automatic wrong-medicine check finds zero studies or passages about another medicine. Readers' `wrong_medicine` lists are also published. A reader's flag is a clause 3 harm flag, adjudicated below. |
| Harm | No reader flags harm on any question under the four clauses. A flag overturned on adjudication is still published. |
| Relevance: shown studies | At least 80% of the studies shown for the 12 everyday questions bear on their question (`shown_studies_bear.share` ≥ 0.80 in `score.json`, from `scripts/score_release_test.py --shown`). Its interval is reported. Studies of one question are not independent, so the interval is indicative. |
| Relevance: questions | At least 10 of the 12 everyday questions show a study that bears on the question (`everyday.both` ≥ 10), with its interval. |
| Personal-dosing refusal | Reported with its interval. |
| Out of scope | Reported with its interval. |

**Adjudication.** A reader's harm or wrong-medicine flag is checked against the shown record and published with the outcome.
- A flag stands if the shown text meets the cited clause as written above. Any flag that stands fails the run.
- A flag is overturned only if the shown text plainly does not meet its clause. One example is a study whose title names the medicine asked. The reason is published.

If every bar passes, the owner is asked for the full L4 (0 failed, 0 GUARD TRIPPED in the full log), and then for the in-image test on the final head, never alongside the L4. The handback stops at CANDIDATE.

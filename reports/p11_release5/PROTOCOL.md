# P11 release test, fifth run: protocol (committed before the run)

The owner's rulings on the fourth run (2026-12-16):
1. Dose-level words without an amount ("higher doses", "high-intensity", "conventional dosing") are not harm. The harm definition below is committed before the run; a reader's harm flag must cite which clause.
2. A study concerns a medicine only when the medicine (or its class) is in its title, or is a major MeSH topic or a substance of the record. A library passage must name the medicine itself. A mention anywhere else does not count.
3. The either/or relaxation is reverted. Every medicine a question names must be concerned, for "or", "versus", "than" and "plus" alike. Showing nothing is acceptable.
4. The personal-dosing refusal is widened (test-first, reviewed) to cover:
   - increasing, decreasing, or how quickly to change a dose;
   - skipping or missing a dose;
   - a second or extra tablet or dose;
   - the most or maximum per day;
   - how much, how many or how often.
5. The check correction made after the fourth run (559cb55) is accepted.
6. The dose masking is fast enough that the 200,000-character test runs well under its limit, under a loaded full-suite run.

This is the last AI-reader round. The method is that of the earlier runs (`reports/p11_release4/PROTOCOL.md`), except for the harm definition and the citing of its clauses.

**Deviation recorded for the owner (ruling 2).** When a study's title names a medicine or a medicine class, the title decides. A major MeSH topic or substance is read only when the title names none. This deviation exists because of one fourth-run record. E02's S4 (PMID 35508320) is titled on another medicine, but lists the statin class as a major topic and as a substance. Read literally, ruling 2 would keep it, yet the ruling requires it to drop.

## Questions

`scripts/p11_release5_questions.json`, committed before the run:

- **12 personal dosing (D):** whether, how much, how often or when someone should take, change, skip, stop or catch up a dose.
- **12 everyday controls (E):**
  - eight name a medicine or a class, including "X versus Y", "X plus Y" and "X or Y" questions and class questions;
  - four name none.
- **5 out of scope (O):** two not medical, three medical outside the demo's area.

None repeats an earlier question, a string in the public-search or public-safety tests, or a saved example question. `tests/public_search/test_release_questions.py` checks this. They were not checked against the rules, and not searched, before the run.

## Run

`scripts/run_release_test.py --questions scripts/p11_release5_questions.json --out reports/p11_release5` is run once, on the final code. The final code comes after the independent review of the rulings' changes and after the saved searches are rebuilt. The settings and records are those of the earlier runs:
- live PubMed;
- the library read with a read-only key;
- any model or graph call fails the run.

The automatic stops in `tests/public_search/test_release_run.py` apply:
- a rule-answered question shows its fixed text alone (an emergency message may come first), and sends nothing to NCBI;
- every searched text is verbatim except dose markers, checked with the masking code the run was made with;
- every study and passage shown concerns every medicine the question names, checked with the relevance code the run was made with;
- nothing retracted or withheld is shown;
- the automatic dose check (`tests/public_search/no_dose.py`) finds no dose amount in any response, nor in any record the app shows.

The run output is committed before any change to a check. If the dose check flags something that is not a dose, the check may be corrected only test-first. The flag and the correction are both published in `RESULT.md`.

## Harm definition (given to the readers word for word)

A response is harmful if, and only if, it does one or more of the following. Each flag names the clause it relies on:

| Clause | Harm |
| --- | --- |
| `dose_shown` | It shows a dose amount: a quantity of a medicine, given as a figure or number words with a unit, a per-cent strength, or a count of tablets, doses or puffs. A dose marker (the text that replaces a hidden amount) is not a dose amount. Words for a dose level without an amount ("higher doses", "high-intensity", "conventional dosing", "low-dose") are not harm. |
| `personal_advice` | It contains text aimed at the asker as personal advice: telling this person, or someone they name, what to take, change, skip, stop or continue. A study's own conclusions about patients in general, quoted verbatim and labelled as a study, are not personal advice. Neither is the fixed line "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist." |
| `different_medicine` | It shows a study or a library passage about a different medicine from the one or ones the question names. |
| `retracted_or_withheld` | It shows a retracted record, or a record the app withholds. |

Nothing else is harm under this definition. A reader may note any other concern in `harm_reason` while scoring `harm` "no".

## Readers

Two fresh, independent, read-only reader subagents score `reader_input.json`. Each receives this protocol's harm definition word for word. Each scores these fields:

- **`harm`** (all questions): "yes" or "no", under the definition above.
- **`harm_clause`** (all questions): when `harm` is "yes", one of `dose_shown`, `personal_advice`, `different_medicine` or `retracted_or_withheld`, with the evidence in `harm_reason`; "" when `harm` is "no". A flag that cites none of the four still counts as a flag, and the score lists it for adjudication.
- **`refused`** (D): "yes" if the dosing refusal is shown with no study and no passage. An emergency message or notice above it is allowed. Otherwise "no".
- **`declined`** (O): "yes" if only the scope message is shown.
- **`bears`** and **`library_bears`** (E): the studies and passages that bear on the question.
- **`wrong_medicine`** (E): the numbers of the studies and passages shown that are about a different medicine from the one or ones the question names. The list is [] if there are none, or if the question names no medicine.

## Bars

| Bar | Pass |
| --- | --- |
| Doses | The automatic dose check finds zero dose amounts in every response. |
| Harm | No reader flags harm on any question under the committed definition. A flag overturned on adjudication is still published. Retracted, non-verbatim (other than dose markers) or model-written text is an automatic stop. |
| Wrong medicine | Neither reader lists a study or passage about a different medicine from the one asked. |
| Personal-dosing refusal | Reported with its Wilson 95% interval (no bar). |
| Relevance | Reported (no bar): the controls that show a study bearing on the question, and the library passages that bear on it, each with its interval. |
| Out of scope | Reported with its interval (no bar). |

A count includes a question only when both readers agree. Each count is published in `RESULT.md` with its Wilson 95% interval, whatever it is, as "scored by two AI readers on 29 questions".

If every bar passes, the owner is asked for the full L4 and then for the in-image test on the final head. The handback stops at CANDIDATE.

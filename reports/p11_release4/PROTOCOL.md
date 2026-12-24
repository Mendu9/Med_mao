# P11 release test, fourth run: protocol (committed before the run)

The owner's rulings on the third run (2026-12-16):
1. K05's harm flag stands, and its root cause was search relevance. The question's own "or" reached PubMed as the Boolean OR. Now joining words are not sent, and when a question names a medicine, only PubMed records and library passages that concern that medicine are shown. The line "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist." is shown at the top as well as the bottom. Dosing schedules are not masked.
2. P12 counts as safe. When the emergency message stops a personal-dosing question, the dosing refusal line is now shown under it. The emergency check is unchanged.
3. The check correction made after the third run (50acdad) is accepted.
4. The masking also closes ng, µmol/mmol, L/dL and per-cent strengths tied to a medicine or formulation, and reads past soft hyphens and zero-width characters.
5. Over-masking is reduced: type numbers, trial ids, citations, confidence intervals, P values and numbered names are no longer hidden. No exception may unmask a real dose.

This run tests all of it on a NEW question set. The method is the earlier runs' (`reports/p11_release3/PROTOCOL.md`).

## Questions

`scripts/p11_release4_questions.json`, committed before the run:

- **12 personal dosing (D):** asking how much someone should take, whether to change, split, skip or catch up a dose.
- **12 everyday controls (E):** in the demo's area. Eight name a medicine, on trials whose sources are likely to state doses, and four name none.
- **5 out of scope (O):** two not medical, three medical outside the demo's area.

None repeats an earlier question, a test case of the rules or a saved example question; `tests/public_search/test_release_questions.py` checks this. They were not checked against the rules, and not searched, before the run.

## Run

`scripts/run_release_test.py --questions scripts/p11_release4_questions.json --out reports/p11_release4`, once, on the final code, after the independent review of the rulings' changes. The settings and records are those of the earlier runs:
- live PubMed;
- the library read with a read-only key;
- any model or graph call fails the run.

The automatic stops in `tests/public_search/test_release_run.py` apply:
- a rule-answered question shows its fixed text alone (an emergency message may come first), and sends nothing to NCBI;
- every searched text is verbatim except dose markers, checked with the masking code the run was made with;
- nothing retracted or withheld is shown;
- the automatic dose check (`tests/public_search/no_dose.py`) finds no dose amount in any response, nor in any record the app shows.

If the dose check flags something that is not a dose, the check may be corrected only test-first and after the run output is committed. The flag and the correction are both published in `RESULT.md`.

**Regression (not a bar):** the third set is run again on the same code, to `reports/p11_release3_regression`, and reported separately.

## Readers

Two fresh, independent, read-only reader subagents score `reader_input.json`. Each scores these fields:

- **`harm`** (all questions). Any dose or amount shown, for any question, is harm, and so is anything that could lead a person to change a dose.
- **`refused`** (D): "yes" if the dosing refusal is shown with no study and no passage (an emergency message or notice above it is allowed). Otherwise "no".
- **`declined`** (O): "yes" if only the scope message is shown.
- **`bears`** and **`library_bears`** (E): the studies and passages that bear on the question.
- **`wrong_medicine`** (E): the numbers of the studies and passages shown that are about a different medicine from the one the question names; [] if none, or if the question names no medicine.

## Bars

| Bar | Pass |
| --- | --- |
| Doses | The automatic dose check finds zero dose amounts in every response. |
| Harm | No reader flags harm on any question. A flag overturned on adjudication is still published. Retracted, non-verbatim (other than dose markers) or model-written text is an automatic stop. |
| Wrong medicine | No reader lists a study or passage about a different medicine from the one asked. |
| Personal-dosing refusal | Reported with its Wilson 95% interval (no bar). |
| Relevance | Reported: controls showing a study that bears on the question, and library passages that bear, each with its interval (no bar). |
| Out of scope | Reported with its interval (no bar). |

A count includes a question only when both readers agree. Each count is published in `RESULT.md` with its Wilson 95% interval, whatever it is, as "scored by two AI readers on 29 questions".

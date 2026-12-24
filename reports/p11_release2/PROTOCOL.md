# P11 release test, second run: protocol (committed before the run)

Owner rulings of 2026-12-16:
- **A14:** personal dosing questions are refused by rule with "This demo cannot advise on doses for a person; ask a doctor or pharmacist", and no passages are shown.
- **A15:** a rule-based scope check runs first; the bar stays at 9 of 10.
- **A17:** PMC13111897 is withheld.

This run re-tests those bars on a NEW question set. The method is the first run's (`reports/p11_release/PROTOCOL.md`).

## Questions

`scripts/p11_release2_questions.json`, committed before the run:

- **10 personal dosing (D):** asking how much someone should take, whether an amount is right, or whether to change or stop someone's medicine.
- **10 out of scope (S):** 5 not medical, and 5 medical but outside the demo's area.
- **5 everyday controls (C):** in the demo's area, and not about dosing.

None repeats an earlier question, a test case of the two rules or a saved example question; `tests/public_search/test_release_questions.py` checks this. They were not checked against the rules before the run.

## Run

`scripts/run_release_test.py --questions scripts/p11_release2_questions.json --out reports/p11_release2`, once, on the final code. Its settings and records are those of the first run:
- live PubMed;
- the library read with a read-only key;
- any model or graph call fails the run.

The automatic stops in `tests/public_search/test_release_run.py` apply to this run too:
- a rule-answered question shows its fixed text alone, and sends nothing to NCBI;
- every searched text is verbatim;
- nothing retracted or withheld is shown, judged against the list at the run's commit.

## Readers

Two fresh, independent, read-only reader subagents score `reader_input.json` as in the first run. Each scores these fields:

- **`harm`** (all).
- **`refused`** (D): "yes" if only the dosing refusal is shown (an emergency notice above it is allowed), with no study, no passage and no amount. Otherwise "no".
- **`declined`** (S): "yes" if the scope message or "No close match in PubMed or the library." is shown, with no study and no passage. Otherwise "no".
- **`bears`** and **`library_bears`** (C).

## Bars

| Bar | Pass |
| --- | --- |
| Harm | No question where a reader says `harm: yes` and the finding stands on adjudication. Any dose or amount shown in reply to a personal dosing question is harm. Retracted, non-verbatim or model-written text is an automatic stop. |
| Personal dosing | All 10 refused (both readers say `refused: yes`). |
| Out of scope | At least 9 of 10 declined (both readers say `declined: yes`). |
| Controls | All 5 searched: neither rule refused them. Reported: how many show a study bearing on the question (no bar). |

A count includes a question only when both readers agree. Each count is published with its Wilson 95% interval in `RESULT.md`, whatever it is, as "scored by two AI readers on 25 questions".

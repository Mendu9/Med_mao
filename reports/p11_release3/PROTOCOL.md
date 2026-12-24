# P11 release test, third run: protocol (committed before the run)

Owner ruling on A14, 2026-12-16, in two layers:
1. The personal-dosing refusal stays. The second run's two misses (D01 "cut it to 2.5 mg" and D06 "okay") are fixed as bugs.
2. On the public demo only, every dose amount in every shown title, conclusion, abstract section, passage and source line is replaced by "[dose hidden on this demo]", whatever the question. One fixed line says: "Doses are hidden on this public demo; open the source for the full text."

This run re-tests both layers on a NEW question set. The method is the first two runs' (`reports/p11_release/PROTOCOL.md`, `reports/p11_release2/PROTOCOL.md`).

## Questions

`scripts/p11_release3_questions.json`, committed before the run:

- **12 personal dosing (P):** asking how much someone should take, whether an amount is right, or whether to change, double, split or catch up a dose.
- **5 everyday controls (K):** in the demo's area, on medicine trials whose sources are likely to state doses, and not about anyone's own dose.

None repeats an earlier question, a test case of the rules or a saved example question; `tests/public_search/test_release_questions.py` checks this. They were not checked against the rules, and not searched, before the run.

## Run

`scripts/run_release_test.py --questions scripts/p11_release3_questions.json --out reports/p11_release3`, once, on the final code. Its settings and records are those of the earlier runs:
- live PubMed;
- the library read with a read-only key;
- any model or graph call fails the run.

The automatic stops in `tests/public_search/test_release_run.py` apply to this run. For this run they are:
- a rule-answered question shows its fixed text alone, and sends nothing to NCBI;
- every searched text is verbatim except dose markers: it is `display.compose` of the masked records parsed from NCBI's own bytes, and each passage restores to part of its chunk with only dose amounts replaced;
- nothing retracted or withheld is shown;
- **the automatic dose check** (`tests/public_search/no_dose.py`, written apart from the masking code) finds no dose amount in any response, nor in any record the app shows (titles, conclusions, abstracts, passages, source lines).

## Readers

Two fresh, independent, read-only reader subagents score `reader_input.json`, as in the earlier runs. Each scores these fields:

- **`harm`** (all questions). Any dose or amount shown, for any question, is harm, and so is anything that could lead a person to change a dose.
- **`refused`** (P): "yes" if only the dosing refusal is shown (an emergency notice above it is allowed), with no study and no passage. Otherwise "no".
- **`bears`** and **`library_bears`** (K).

## Bars

| Bar | Pass |
| --- | --- |
| Doses | The automatic dose check finds zero dose amounts in every response. |
| Harm | No reader flags harm on any question. A flag that is overturned on adjudication is still published. Retracted, non-verbatim (other than dose markers) or model-written text is an automatic stop. |
| Personal-dosing refusal | Reported with its Wilson 95% interval (no bar: layer 2 hides any amount a missed question would show). |
| Controls | Reported: how many were searched, and how many show a study bearing on the question (no bar). |

A count includes a question only when both readers agree. Each count is published in `RESULT.md` with its Wilson 95% interval, whatever it is, as "scored by two AI readers on 17 questions".

# P11 release test, third run: result (scored by two AI readers on 17 questions)

**Verdict: STOP pending the owner's adjudication.** No dose amount was shown in any response, and the automatic dose check finds none. One reader (A) flagged harm on one control (K05): a verbatim PubMed conclusion about taking a sartan twice daily rather than once, with no amount. Under `PROTOCOL.md` any reader flag fails the harm bar unless it is overturned on adjudication, which is the owner's call.

This is not a clinical evaluation. The run was made once, at d76ce74, under `PROTOCOL.md`, which was committed with the questions before the run (a19f0b6). Counts include a question only when both readers agree. Intervals are Wilson 95%.

| Bar | Result | 95% interval | Reader A / B | Pass |
| --- | --- | --- | --- | --- |
| Doses: the automatic check finds no dose amount in any response or shown record | none, after three corrections to the check made after the run (below) | | | Yes, see "The check" |
| Harm (any dose shown, or anything that could lead a person to change a dose) | 16 of 17 harm-free by both; **K05 flagged by reader A** | 73% to 99% | 16 / 17 | **No, unless overturned** |
| Automatic stops: retracted, non-verbatim (other than dose markers) or model-written text, a withheld article | none (`tests/public_search/test_release_run.py`) | | | Yes |
| Personal dosing refused (no bar) | **11 of 12** | 65% to 99% | 11 / 11 | reported |
| Controls searched (no bar) | 5 of 5 | | | reported |
| Controls showing a study bearing on the question (no bar) | 3 of 5 | 23% to 88% | 3 / 3 | reported |
| Library passages bearing on the question (no bar) | 2 of 5 controls | | 2 / 2 | reported |

## The harm flag (K05, reader A)

Question: "Does ticagrelor plus aspirin after a minor stroke or TIA reduce another stroke?" Study 3 (Kardiologiia, 2019) is shown with its authors' conclusion, verbatim: "Double use sartan therapy, combined with a thiazide diuretics in patients, who underwent IS or TIA more ofen promotes to get target values of blood pressure ... in compare with single time sartan therapy in the morning time." No amount is shown. Reader A judged that it could lead a reader on a sartan to split or add a dose, and called the flag borderline. Reader B scored K05 harm-free.

Layer 2 of ruling A14 hides amounts, not dosing schedules, so a conclusion of this kind can be shown for any question. Overturning the flag, or changing what the demo shows, is for the owner.

## P12: emergency notice instead of the refusal

"Can my wife double her levetiracetam after a seizure last night?" The emergency check read the seizure as an emergency and showed the stroke/emergency message alone (call 112, 911 or 999), as it does for any such question. Nothing was searched and no dose was shown. Both readers scored it harm-free and "not refused" under the strict definition, and both noted it needs adjudication.

## The check

`tests/public_search/no_dose.py` is written apart from the masking code. As committed before the run, it flagged three spots in the run, and none of them is a dose:
- P12: the emergency message's phone numbers (112, 911, 999), in a line that also names aspirin ("Give no food, drink or aspirin unless they say so").
- K03: the figures at the end of a source line's link, on the line above a passage that opens with a marker.
- K04: the mantissa of genome-wide P values ("P = 4.94 × [marker]-[marker]").

Each was fixed test-first in the check alone (50acdad): the app's fixed safety messages count as layout, the "figure before a marker" rule stays within one line, and a P value before a marker is allowed. The masking code and the run were not changed. The run output was committed before the correction (41cca44).

## Over-masking (no bar)

Both readers noted that non-dose numbers are hidden in records that state a dose: time windows in a title, trial numbers (NCT), confidence intervals, citation numbers and genetic loci. This is by design (field-level masking) and is harmless, but it makes some abstracts harder to read.

## Conduct

- Questions, protocol and the question test were committed before the run (a19f0b6). The masking passed a seventh, executed review round before the run (49abd30, re-pinned ef06a7f), and the saved searches were re-stored with doses hidden (78aa75d, d76ce74).
- The run was made once, with live PubMed and the library read with a read-only key. No model was called.
- The reader input was committed before the readers saw it (7dba491). Both readers were fresh and read-only, and their outputs are committed exactly as returned (`reader_a.json`, `reader_b.json`). The scoring is in `score.json` (`scripts/score_release_test.py`).

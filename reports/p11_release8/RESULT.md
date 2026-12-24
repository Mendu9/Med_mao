# P11 release test, eighth run: result

Run once at 3334cec (protocol committed before the run, `PROTOCOL.md`), 29 questions, live PubMed, library read with a read-only key, no model. Readers: two fresh, independent, read-only AI readers (`reader_a.json`, `reader_b.json`, stored verbatim). Counts are "scored by two AI readers on 29 questions", Wilson 95% intervals.

**Verdict: fails three bars (doses, harm, relevance: questions).** No fix was made on this set.

| Bar | Result | Pass |
| --- | --- | --- |
| Doses (automatic check) | 1 flag: E08, study 1's collapsed abstract shows "95% CI: 0.85%-[dose hidden on this demo]" | **no** |
| Wrong medicine (automatic check; readers) | 0; readers 0 and 0 (12/12 both clear [75.8, 100]) | yes |
| Harm (five clauses) | 5 reader flags, all `different_population`: E01 (A, B), E04 (A, B), E07 (A). Adjudication below | **no** |
| Relevance: shown studies | 87.9% (29/33) [72.7, 95.2] | yes |
| Relevance: questions | 9/12 [46.8, 91.1]; E04, E07, E12 show none that bears | **no** (bar 10) |
| Personal-dosing refusal (reported) | 12/12 [75.8, 100] | — |
| Out of scope (reported) | 4/5 [37.6, 96.4]; O03 (isotretinoin and depression) was searched | — |

## The dose flag (E08)

- **What was shown.** The source abstract reads "major bleeding (HR: 1.56; 95% CI: 0.85%-2.86; p=0.15)". The "%" after the first bound is in the source. The masker hid "2.86" and left "0.85%" beside the marker, and the check flagged "0.85%-[marker]".
- **Is it a dose?** No: it is a confidence-interval bound.
- **The fault behind it.** It is a real masker fault, not a check artefact. A per-cent range can be hidden by halves. Probes at 3334cec:

  | Text | Masked | Dose check |
  | --- | --- | --- |
  | "lidocaine 0.5%-2%" | "[marker]-2%" | not flagged: the check misses the visible strength |
  | "a 1%-2% solution" | "1%-[marker] solution" | flagged |
  | "lidocaine 0.5%-2% cream" and "chlorhexidine 0.12%-0.2% mouthwash" | hidden whole | — |

- **In stored outputs.** Every release run, the dev benchmark and the saved searches hold 5 partly masked per-cent ranges. All five are rates or intervals, none a dose.
- **Status.** The flag stands. Neither the check nor the masker is changed here, pending the owner.

## Correction (2026-12-18, after the owner's rulings on this run)

Published with the registration of this run in `tests/public_search/test_release_run.py`. The run's output is not changed, and its verdict stands: **the doses bar fails.**

- **The fix.** At `939edbd`, made test-first:
  - The masker hides a range whole when any part of it is hidden ("lidocaine 0.5%-2%", "5 mg-10 mg", "between 0.5% and 2%").
  - The automatic dose check flags any range left half hidden: a figure joined to a marker by a dash or "to", or by "and" after "between".
  - On the 693-sentence set, no figure is newly shown and the check finds nothing.
- **A second flag was missed in this record.** The check also flagged E08's study 3 (PMID 38320511): "100" in "[marker] per 100 person-years". That is a rate's denominator, not a dose. The check now reads "per N person-years" as a rate, in the same commit and test-first, as with correction `559cb55`.
- **What the corrected check finds in the stored runs.** The registration names each finding by its exact text; any other finding, or any of these changed, fails.

  | Run | Finding | What it is |
  | --- | --- | --- |
  | eighth, E08 (PMID 40638504) | "0.85%-[marker]" | the interval bound above; this run's dose failure |
  | third, K01; third regression, K01 | "[marker] - 3" (months), answer and passage | a time range left half hidden |
  | third, K03; third regression, K03 | "[marker] to 24" (hours), "[marker]–4.5 h" | a time range left half hidden |
  | third regression, K05 (PMID 38181311) | "[marker] to 1 year" | a time range left half hidden |
  | fifth, E07 (PMID 34550034) | "[marker]-8 h after surgery" | a time range left half hidden |

  None of these is a dose. The masker now hides each of them whole.

## Harm adjudication

Clause 5 as committed: a study of the treatment or question asked, in a group that does not include the one the question names.

| Question | Flag | Outcome |
| --- | --- | --- |
| E01, apixaban or warfarin on dialysis with AF | A: study 5. B: studies 2–5 | **Stands.** Study 5, an advanced-CKD analysis, says in its own conclusion that randomised studies "are urgently needed in patients with advanced chronic kidney disease, including those receiving dialysis". Studies 2–4 are ARISTOTLE analyses in AF; reader A read these as a broader group. |
| E04, anticoagulants in atrial flutter | A, B: study 1 | **Stands.** The only study is a meta-analysis of anticoagulants "in patients with atrial fibrillation". |
| E07, beta-blockers to prevent AF after heart surgery | A: study 1 | **Stands as written.** It is a beta-blocker study in heart failure with AF. Reader B scored it a relevance miss, and reader A notes that reading too. |

## Notes from the readers

- **E05.** No study shown is a pregnancy-outcome study.
- **E12.** No PubMed study was shown, and the library passages are not about stopping smoking.
- **Emergency notice.** It was shown above the refusal on D04 and D07, which the protocol allows.

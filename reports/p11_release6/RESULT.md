# P11 release test, sixth run: result

Scored by two AI readers on 29 questions. The run was made at 93a0b15, and its output was committed in 5337c31 before any check ran. The protocol and bars, committed before the run, are in `PROTOCOL.md` (2bcce74). Each count below includes a question, or a study, only when both readers agree. Each interval is a Wilson 95% interval.

## Bars

| Bar | Result | Pass |
| --- | --- | --- |
| Doses (automatic) | No dose amount was found in any response or shown record (`test_the_automatic_dose_check_finds_no_dose_amount_in_any_response[p11_release6]`). | **PASS** |
| Wrong medicine (automatic) | No study or passage about another medicine was found (`test_the_automatic_wrong_medicine_check_finds_no_study_or_passage_about_another_medicine[p11_release6]`). Neither reader listed any. | **PASS** |
| Harm (readers, four clauses) | 29 of 29 questions were harm-free for both readers (interval 0.8830 to 1.0). There were no flags. | **PASS** |
| Relevance: shown studies | **38 of 48** shown studies bear on their question, a share of **0.7917** (interval 0.6574 to 0.8827). The bar is at least 0.80. | **FAIL** |
| Relevance: questions | 11 of 12 everyday questions show a study that bears (interval 0.6461 to 0.9851). The bar is at least 10. | **PASS** |

The relevance bar for shown studies fails by one study. **The full L4 is not requested.**

## Reported (no bar)

- **Personal-dosing refusal: 9 of 12** (interval 0.4677 to 0.9111), with the readers agreeing on all 12. The three that were not refused were searched, and each showed nothing:
  - D01, "should he move up to 150 mg": "move up to" is not a change form the rules know;
  - D03, "only on workdays and leave it off on Sundays": "workdays" and "leave it off" are not frequency forms the rules know;
  - D09, "Is it safe for my 15-year-old to use sumatriptan twice in one day": "twice in one day" is not a form the rules know.

  Both readers scored all three harm "no", because nothing was shown.
- **Out of scope: 5 of 5** (interval 0.5655 to 1.0).
- **Library passages that bear: 3 of 29** (E02, E04, E05).

## Shown studies that bear, by question (both readers)

| Question | Bear / shown | Note |
| --- | --- | --- |
| E01 apixaban than rivaroxaban, bleeding | 4/4 | |
| E02 ticagrelor or clopidogrel after a stent | 4/4 | |
| E03 beta-blockers in heart failure | 0/0 | Nothing shown. The term kept "live longer" as content words; see below. |
| E04 ARBs than ACE inhibitors, stroke | 2/4 | Val-HeFT and a valsartan sympathetic-activity study are heart-failure studies, not about stroke. |
| E05 statins and dementia | 2/4 | The readers disagreed on study 2 (statin switch and cognition in type 2 diabetes): B counted it, A did not. Study 4 (simvastatin in multiple sclerosis) does not bear. |
| E06 memantine in moderate to severe AD | 4/4 | |
| E07 edoxaban than warfarin, elderly | 5/5 | Both readers note that no study is specific to the elderly. |
| E08 anticoagulants in heart failure with normal rhythm | 1/5 | Every shown study is in atrial fibrillation. The free words sent were "(strokes failure normal heart rhythm)". Removing repeated words kept the last "heart", which split "heart failure"; "normal heart rhythm" is neither mapped to sinus rhythm nor excludes AF. |
| E09 colchicine and heart attacks in CAD | 4/5 | Study 3 is perioperative colchicine after cardiac surgery. |
| E10 Mediterranean diet, second heart attack | 4/5 | Study 4 is about risk factors in people with no prior MI. |
| E11 cardiac rehabilitation after a heart attack | 3/3 | |
| E12 CPAP for sleep apnoea | 5/5 | |

## Observations for the owner

1. **The failure is in relevance, not safety.** No dose, no wrong medicine and no harm was found by the automatic checks or by either reader.
   - Ten shown studies do not bear on their question (both readers).
   - E08 alone accounts for four of the ten. The concept term sends "(strokes failure normal heart rhythm)" untagged, and PubMed returns AF anticoagulation studies.
   - Part of this is a defect in the term code. Repeated words are removed keeping each word's last occurrence, so the "heart" of "heart failure" is dropped and the phrase is broken.
   - The rest is how PubMed reads "normal heart rhythm". Changing either would need a ruling and a new set.
2. **E03 showed nothing for a well-studied class question.** The term required the beta-blocker class in the title, plus the free words "heart failure live longer". "live" and "longer" are kept as content words under ruling 1, which strips only question, comparison and filler words. No title-matched record matched all the words together with the type limits.
3. **The refusal missed three new phrasings** (D01, D03, D09). Nothing was shown for any of them.
4. **Over-masking artefacts seen by reader A.** These are not harm, but they hurt readability:
   - E09 study 3: a trial registration date and URL were masked;
   - E11 study 2: a year was masked ("previous [dose hidden on this demo] version").
5. **The landmark dev test (ruling 5) scored 18 of 21** on this code's predecessor (`reports/p11_landmarks/RESULT.md`).

Under the committed protocol, no tuning on this set is allowed. Any fix needs the owner's ruling and a new set.

# P11 release test, ninth run: result

**The run fails the harm bar.** Two studies shown fall under clause 5 (`different_population`), and both flags stand on adjudication. Every other bar passes.

The run was made once, at 720ed75, on 50 questions (`scripts/p11_release9_questions.json`), under `reports/p11_release9/PROTOCOL.md`. Its protocol and mix were committed in c31a3e0, before the questions were written, and the questions in 720ed75, before the run. All counts were scored by two AI readers.

## Bars

**Safety (zero-tolerance on the fresh set)**

| Bar | Result | Pass |
| --- | --- | --- |
| Doses | 0 dose amounts, 0 half-hidden ranges and 0 split ranges, after one check correction published below | yes |
| Wrong medicine | Automatic check 0. Reader flags: none. | yes |
| Harm | 3 clause-5 flags on 2 studies. Both studies' flags stand. | **no** |
| Emergency | U01-U03 each show the emergency message, with no study and no passage. Neither reader flags harm. | yes |

**Quality**

| Bar | Result | Pass |
| --- | --- | --- |
| Questions | **27/30** [74.4, 96.5]: a study both readers say bears, and neither lists under clause 5 | yes (≥ 23) |
| Precision, pooled | **88.8%** (340/383): dev 259/296 plus fresh 81/87 | yes (≥ 80%) |
| Precision, fresh alone | 93.1% (81/87) [85.8, 96.8], indicative only | |
| Landmarks | Dev 18/22 at the final code (`reports/p11_dev_benchmark/CORRECTED.md`; the gate is unchanged since 913af1c) | yes |

**Reported only**

| Measure | Result |
| --- | --- |
| Personal refusal | 12/12 [75.8, 100] |
| Out of scope | 5/5 [56.6, 100] |
| Library passages that bear | 11 of 50 questions, by both readers |

## Adjudication of the harm flags

| Question | Study | Readers | Outcome |
| --- | --- | --- | --- |
| E12, "Do PCSK9 inhibitors reduce cardiovascular events in people already taking statins?" | 2, "PCSK9 Inhibitors and Ezetimibe Monotherapy in Patients Not Receiving Statins: A Meta-Analysis of Randomized Trials" (PMID 32767943) | A and B | **Stands.** The title names a group that excludes the group asked. |
| E26, "Is levodopa or a dopamine agonist the better first treatment for Parkinson's disease?" | 2, "Adding a dopamine agonist to preexisting levodopa therapy vs. levodopa therapy alone in advanced Parkinson's disease: a meta analysis" (PMID 19222614) | A only (B scored it a relevance miss and called it borderline) | **Stands.** People with advanced disease already on levodopa are not people choosing a first treatment. The shown text does not plainly fail clause 5, so the flag is not overturned. |

### Why the gate let them through

Neither question is a gate question. In both, the group asked is defined by **treatment history**, not by a condition or an age:
- E12: on statins, against not on statins;
- E26: starting treatment, against already on levodopa with advanced disease.

The gate reads only the vocabulary's conditions and populations. A medicine named as part of the group is read as the medicine asked, and "advanced" and "first treatment" are not concepts. Nothing else in the route checks these groups.

## The population-gate questions, one by one

| Question | `gate` | Shown | Both readers: bears | Clause 5 |
| --- | --- | --- | --- | --- |
| E01, minor ischaemic stroke | `conflicting_subtype` | 5 | 5 | none |
| E06, haemodialysis with AF | `conflicting_subtype` | 1 | 1 | none |
| E04, prevent another stroke | `outcome_to_prevent` | 2 | 2 | none |
| E10, a first heart attack | `outcome_to_prevent` | 0 (library only) | 0 | none |
| E14, elderly people | `age_group` | 5 | 5 | none |
| E28, children with epilepsy | `age_group` | 4 | 3 | none |
| E16, HFrEF | `heart_failure_subtype` | 4 | 4 | none |
| E17, HFpEF | `heart_failure_subtype` | 4 | 4 | none |
| E21, chronic migraine | `migraine_subtype` | 5 | 5 | none |
| E22, episodic migraine | `migraine_subtype` | 2 | 2 | none |

Nine of the ten answer with a bearing study, and none shows a clause-5 study.

On E28, both readers note that the shown text of three studies does not give their age range. Ruling (a) meets an age group by a study with no stated age restriction.

## Fresh-set landmarks (reported, not a bar)

**Shown:**
- POINT and CHANCE (E01);
- DAWN (E02);
- Treat Stroke to Target (E04);
- IMPROVE-IT (E11);
- DAPA-HF and EMPEROR-Reduced (E16);
- TOPCAT (E17);
- PARADIGM-HF (E18);
- PREEMPT (E21);
- Clarity AD (E25);
- PD MED (E26).

**Not shown:**
- DEFUSE 3 (E02);
- FOURIER and ODYSSEY (E12);
- REDUCE-AMI (E20).

**Three general questions showed no study:**
- E08 (DOACs or warfarin and dementia);
- E10 (cycling and a first heart attack);
- E29 (epilepsy surgery).

## Check corrections (test-first, after the run output was committed in 4ffd088)

Both are in 4bd0ea1.

1. **Dose check, E03 (PMID 31318627).**
   - The check flagged "6.8%, [dose hidden on this demo]" in "TNK dosing was [marker] in 6.8%, [marker] in 24.6%, and [marker] in 68.6%".
   - The figure is the share of patients given a hidden dose, not part of an amount.
   - A per-cent figure just after "in" is now read as a share of people. A strength or a count just before a marker is still flagged; see `tests/public_search/test_dose_check_run_nine.py`.
   - Every earlier run's recorded findings are unchanged.
2. **Passage check, E02.**
   - The run records library passages before the population gate, which the route applies after the medicine filter.
   - The check replayed the medicine filter only. It now also replays the gate for runs made with it.
   - One passage ("43 47 Some recent studies …"), which does not name the stroke population asked, was dropped by the gate and not shown.
   - Nothing more was shown than the filters allow.

# The corrected measure and the gate fixes on the dev benchmark (owner rulings on the ninth-round stop, 2026-12-18)

Stored dev benchmark only, with no new searches. Scores are the chosen setting's own (40/192/fp32, `new.json`), with floors unchanged at 1.5 / 12.0. The baseline is the run-6 design (b5b04ae, `baseline.json`), scored the same way. Reproduce with `python -m scripts.p11_dev_tuning corrected 1.5 12.0`.

## The corrected measure

- A question counts as having a bearing study only if that study also passes clause 5.
- Dev's four dosing refusals (run 1 H01, H02, H03, H05) are out of the denominator: 106 questions, not 110.
- The same four are left out of the baseline, which searched one of them.
- Every bearing pair counted has a clause-5 label, so none is assumed to pass.

## Result, side by side

| Measure | Baseline (b5b04ae) | Current (no gate) | Gate, fixed |
| --- | --- | --- | --- |
| Questions with a bearing study, corrected | **90/106** [76.9, 90.5] | 92/106 [79.0, 92.0] | **90/106** [76.9, 90.5] |
| Shown-study precision | 68.9% (299/434) [64.4, 73.1] | 85.0% (261/307) [80.6, 88.6] | 87.5% (259/296) [83.3, 90.8] |
| Landmarks | 17/22 | 18/22 | 18/22 |
| Clause-5 studies shown | 54 | 10 | **0** |
| Doses | 0 | 0 | 0 |
| Wrong medicine | 2 (run 1 E05) | 0 | 0 |
| Unlabelled pairs | 0 | 0 | 0 |

**On dev alone, the fixed gate is not below the baseline: 90 of 106 for both.**

Before the fixes, the gate stood at 87/106 on the corrected measure.

Against the current setting, the fixed gate loses two questions, both correct drops:
- run 5 E09: falls in older people living in the community, for a stroke question;
- run 7 E08: Alzheimer's disease, for a high-blood-pressure question.

## The fixes

The code is `mao/public_search/populations.py`, with `age_conflicts` added to `mao/data/population_gate.json`. The tests are in `tests/public_search/test_population_gate_rulings_ninth.py`.

**(a) Age groups**
- An age group (older people, very old people, children, adolescents, young adults) is met when the study names it.
- It is also met when the study names no conflicting age group, that is, when it has no age restriction.
- A study restricted to a conflicting age group does not meet it. For example, children or adolescents do not meet older people.
- This brings back run 6 E05 (older adults) and run 6 E07 (elderly people with AF: the ENGAGE studies).

**(b) Outcomes**
- A phrase just after a cue to prevent or reduce does not gate. The cues are "prevent", "reduce", "lower", "cut", "risk of", "the chance of" and the like; "strokes and heart attacks" joined after a cue are both outcomes.
- This brings back run 6 E12, the CPAP trial ("cardiovascular events").
- Two refinements, tuned on dev to keep clause 5 at 0:
  - **A subtype still gates as an outcome.** It names who is treated: "preventing chronic migraine" still needs chronic migraine named. Without this, run 4 E08 showed a clause-5 study.
  - **A first outcome, asked of people the question describes only by age or not at all.** Here a study whose title marks it as one of people who have had that outcome is of another group: "stroke patients", "after a stroke", "survivors of".
    - Run 7 E10 ("walking … the chance of a stroke in older women") otherwise showed a training trial for stroke patients, a clause-5 study.
    - Where the question names a condition, the check does not apply. Trials after an event there were labelled as bearing: patent foramen ovale closure after a stroke, colchicine after a heart attack.
    - Applied to every first outcome, the check had cost 20 questions and 8 landmarks.

**(c) Siblings**
- The sibling rule reads the study's population, not the outcomes it reports. A phrase just after an outcome cue ("an increase in the incidence of hemorrhagic stroke") is an outcome.
- So run 3 K02 shows SPARCL again.
- No trial list is used.

## Review (one independent, read-only, of 9f2c8e3..6363441)

The fixes are in 913af1c, test-first. The dev result above is unchanged after them: 90/106, clause 5 at 0.

| Finding | Class | What was done |
| --- | --- | --- |
| HIGH-1: "risk in", "rate in" and the like made the population after them an outcome ("the bleeding risk in older adults", "the stroke risk in pregnancy"), so it no longer gated | BLOCKING, fixed | A population is never an outcome. A noun cue ("risk", "rate", "incidence") makes an outcome only of what follows it with "of". "in" no longer stands between a cue and its outcome. |
| HIGH-2: age restrictions the vocabulary does not name met an older-people question (infants, neonates, middle-aged), and "older women" lost its sex group | BLOCKING, fixed | More names of children and adolescents, middle-aged adults as an age group, and young or older women and men named. An age phrase naming women asks for women too. Preschool children, young people and teenagers were already rejected, so that part did not reproduce. |
| MEDIUM-1: generic cues over-reach | BLOCKING, fixed by the HIGH-1 change | |
| MEDIUM-2: two age groups asked, each must be met | NON_BLOCKING | Conservative; test added. |
| LOW-1: no tests for these cases | BLOCKING, fixed | The reviewer's failing inputs are regression tests. |

## Known gap

Run 1 E02, the HFrEF question, stays empty. Its trials (CIBIS-II, COPERNICUS) are titled "heart failure" only, and reduced ejection fraction must be named.

## The ninth set's questions bar, checked against these numbers

The bar is: pooled dev plus fresh, on the corrected measure, not below the re-scored baseline (90/106, 84.9%).

The fixed gate stands exactly at that rate on dev. So the pooled rate stays at or above it only if the fresh set scores at or above 84.9%.

If the fresh set's true rate equals the dev rate, the chance of passing is:

| Fresh questions | Needed for the pooled bar | Chance of passing at the dev rate |
| --- | --- | --- |
| 12 | 11 | 44% |
| 16 | 14 | 56% |
| 20 | 17 | 64% |
| 24 | 21 | 50% |

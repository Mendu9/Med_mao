# Landmark dev test, re-run: sixth-run ruling 4

Run at 4bb71c4 (`scripts/run_release_test.py --questions scripts/p11_landmarks.json --out reports/p11_landmarks_run7`),
after sixth-run rulings 1-3. Same 21 questions and expected PMIDs as `reports/p11_landmarks` (fifth-run code, 18 of 21).
Development data, not a release bar. A hit means one of the expected PMIDs is among the shown studies.

## Result: 17 of 21 hits

| Id | Trial | Now | At the fifth-run code |
|----|-------|-----|-----------------------|
| L01 | RE-LY | hit (1st) | hit |
| L02 | ARISTOTLE | hit (1st) | hit |
| L03 | ROCKET AF | hit (2nd) | hit |
| L04 | ENGAGE AF-TIMI 48 | hit (1st) | hit |
| L05 | THALES | hit (1st) | hit |
| L06 | POINT or CHANCE | hit (both shown) | hit |
| L07 | CHANCE or POINT | hit (both shown) | hit |
| L08 | SPARCL | hit (1st) | hit |
| L09 | PRoFESS | **miss** | hit |
| L10 | NAVIGATE ESUS | hit (2nd) | hit |
| L11 | NINDS rt-PA | hit (2nd) | miss |
| L12 | AcT | hit (2nd) | hit |
| L13 | MR CLEAN or HERMES | **miss** | miss |
| L14 | exercise after TIA (non-drug) | hit (3rd) | hit |
| L15 | PFO closure (non-drug) | hit (4th) | hit |
| L16 | intensive blood pressure lowering after stroke (non-drug) | **miss** | miss |
| L17 | SPRINT MIND | hit (2nd) | hit |
| L18 | Clarity AD | hit (1st) | hit |
| L19 | GRADUATE (gantenerumab, an unlisted lookalike) | hit (1st) | hit |
| L20 | JUPITER | hit (5th) | hit |
| L21 | INSURE (indobufen, a medicine in no list) | **miss** | hit |

## Misses, investigated

- **L21 (indobufen): caused by ruling 1.** "Indobufen" is in neither vocabulary, is not in the rules' lexicon, and has
  no medicine ending, so it is not recognised; ruling 1 sends no unrecognised word. The term is aspirin (title) AND
  ischaemic stroke, and five aspirin trials are shown (TEACH, SPS3 clopidogrel, THALES, POINT, CHANCE). Under the
  fifth-run term "indobufen" went as free text and INSURE was found. The shown studies name the asked aspirin, so the
  wrong-medicine check passes, but none compares indobufen. Not fixed: adding indobufen to a list would only hide what
  this landmark was set to test. Any medicine outside the lists without a medicine ending is lost the same way.
- **L09 (PRoFESS): ranking.** All five shown studies compare aspirin with dipyridamole against clopidogrel (PRoFESS
  secondary analyses among them); the main PRoFESS record is ranked lower now that "recurrent stroke" is sent as the
  stroke concept.
- **L13 (MR CLEAN, HERMES): ranking.** Five thrombectomy records are shown (a 2026 stroke guideline, SELECT2, a
  cost-effectiveness model, a medium-vessel trial, TENSION); each bears on the question.
- **L16 (SPS3, RESPECT): ranking, and two shown studies do not bear.** PROGRESS and SPRINT bear. Two do not: a
  blood-pressure-target trial after cardiac arrest (38103857) and intensive control in type 2 diabetes (39555827). A
  third, 39688187, is about blood-pressure targets in older people without a stroke focus. The stroke concept is met
  by any record whose abstract names stroke (as an outcome), so "after a stroke" does not restrict to people who have
  had one.

## Automatic checks on this run

- **Wrong medicine** (`tests/public_search/no_wrong_medicine.py`): none.
- **Doses** (`tests/public_search/no_dose.py`): none, after the check's ruling-3 correction (dates, years and links
  kept, in the check's own words). Before it, the check flagged the enrolment dates the masking now keeps ("From May
  2014 to December 2015", "Between Dec 10, 2019, and Jan 25, 2022", "Jan 21, 2022").

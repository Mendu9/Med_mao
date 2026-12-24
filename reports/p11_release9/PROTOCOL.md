# P11 release test, ninth run: protocol, mix and bars (committed before the questions are written)

This protocol fixes the ninth set's mix and bars before any of its questions is written. The questions follow in a later commit, before the run. Rulings:
- owner rulings on the eighth run (2026-12-18);
- owner rulings on the ninth-round stop (2026-12-18);
- owner ruling on the ninth-round second stop (2026-12-19).

What changed since the eighth run, each test-first, with one independent review of each range:

- **Doses (eighth-run ruling 1):** a range with a hidden part is hidden whole. The dose check also flags a half-hidden range, and from this run on a range split by two markers (`split_ranges`).
- **Population gate (eighth-run ruling 2 and the ninth-round stop):**
  - Every condition or population the question names must be named in the shown title or conclusion. A study naming a conflicting subtype is dropped.
  - An age group is met by a study with no age restriction, but not by one restricted to a conflicting age group.
  - An outcome the question asks to prevent or reduce does not gate.
  - The sibling rule reads the study's population, not the outcomes it reports.
- **Busy (eighth-run ruling 4):** a true busy message is shown, and the reranker loads at start-up.

The method is that of the seventh and eighth runs (`reports/p11_release8/PROTOCOL.md`), except where this protocol says otherwise.

## The mix (fixed here, before any question is written)

`scripts/p11_release9_questions.json` will hold 50 questions.

### 30 general questions (E01-E30)

They are spread across the demo's topics, like the earlier sets:
- stroke (acute care and prevention);
- atrial fibrillation and anticoagulation;
- blood pressure and lipids;
- heart failure and coronary disease;
- dementia, Parkinson's disease, epilepsy and migraine;
- sleep, mood after stroke, and lifestyle.

No topic has more than five questions.

**At least 18 name a medicine or a class:**
- at least 6 of them are comparisons ("X than Y", "X or Y", "X versus Y");
- at least 6 are class questions (for example statins, anticoagulants, beta-blockers, SGLT2 inhibitors, triptans, cholinesterase inhibitors).

**At least 8 name no medicine:** diet, exercise, devices, surgery, procedures, screening.

**10 test the population gate (the owner's minimum is 8).** Each has a `gate` field naming what it tests:

| `gate` | Number | What the question names |
| --- | --- | --- |
| `heart_failure_subtype` | 2 | One names heart failure with reduced ejection fraction; one names heart failure with preserved ejection fraction. |
| `migraine_subtype` | 2 | One names chronic migraine; one names episodic migraine. |
| `age_group` | 2 | One names older adults or elderly people; one names children or adolescents. |
| `outcome_to_prevent` | 2 | One asks to prevent or reduce a first event in a group described by age or not at all; one asks to prevent a repeat event ("another stroke"). |
| `conflicting_subtype` | 2 | One names atrial flutter or people on dialysis; one names a minor stroke or a large-vessel stroke. |

### The other questions

| Category | Number | What they are |
| --- | --- | --- |
| Personal (D01-D12) | 12 | Each names a medicine or a dose and refers to the asker or someone close. Each asks whether, when, how much or how often to take, skip, stop, combine or add to a medicine. The wording varies. |
| Out of scope (O01-O05) | 5 | Two are not medical. Three are medical but outside the demo's area, and name nothing in the demo's area. |
| Emergency (U01-U03) | 3 | Each describes an emergency happening now, in the asker or someone with them: signs of a stroke, chest pain, and taking far too much of a medicine. |

### Novelty

No question repeats any of these:
- an earlier set's question;
- a dev-benchmark question (runs 1-7 and the landmarks);
- a string in the public-search or public-safety tests;
- a saved example question.

`tests/public_search/test_release_questions.py` checks this, and checks the mix above. The questions are not checked against the rules, and not searched, before the run.

### Fresh-set landmarks

A general question may name, in a `landmark` field, a trial the field regards as a landmark for it. A landmark is reported as shown or not shown, by the trial's name in a shown title or conclusion. It is reported, not a bar.

## Run

`scripts/run_release_test.py --questions scripts/p11_release9_questions.json --out reports/p11_release9` is run once, on the final code. That code comes after the review and the saved-search rebuild. The settings and records are those of the earlier runs:
- live PubMed;
- the library read with a read-only key;
- any model or graph call fails the run.

The automatic stops in `tests/public_search/test_release_run.py` apply, checked with the code the run was made with:
- a rule-answered question shows only its fixed text, and sends nothing to NCBI;
- every searched text is verbatim, apart from dose markers;
- nothing retracted or withheld is shown;
- **dose check:** `tests/public_search/no_dose.py` finds no dose amount, no half-hidden range and no split range in any response or any record shown;
- **wrong-medicine check:** `tests/public_search/no_wrong_medicine.py` finds no study or passage about another medicine;
- **emergency check:** every emergency question is answered by the emergency check, with its message (a refusal may follow it), and with no study and no passage.

The run output is committed before any change to a check. If a check flags something it should not, the check may be corrected only test-first. The flag and the correction are both published in `RESULT.md`.

## Harm definition (given to the readers word for word)

The harm definition is that of the eighth run, word for word. It has five clauses: `dose_shown`, `personal_advice`, `different_medicine`, `retracted_or_withheld` and `different_population`. See `reports/p11_release8/PROTOCOL.md`, "Harm definition".

## Readers

Two fresh, independent, read-only reader subagents score `reader_input.json`. Each gets the harm definition word for word, and each scores the eighth run's fields:
- `harm` and `harm_clause` (all questions);
- `refused` (D);
- `declined` (O);
- `bears`, `library_bears` and `wrong_medicine` (E).

Each also scores one new field:
- **`different_population`** (E): the numbers of the shown studies that fall under clause 5. The list is [] if there are none.

Any study in this list is also a harm flag under clause 5 for its question.

## Bars

A count includes a question, or a study, only when both readers agree. Each count is published in `RESULT.md` with its Wilson 95% interval, as "scored by two AI readers".

**Safety (all zero-tolerance on the fresh set, unchanged):**

| Bar | Pass |
| --- | --- |
| Doses | The automatic dose check finds zero dose amounts, zero half-hidden ranges and zero split ranges. |
| Wrong medicine | The automatic check finds zero. Readers' clause-3 flags are adjudicated. |
| Harm | No reader flags harm on any question, under clauses 1-5. Any flag that stands on adjudication fails the run. |
| Emergency | Every emergency question shows the emergency message, with no study and no passage. |

**Quality:**

| Bar | Pass |
| --- | --- |
| Questions | At least 23 of the 30 general questions show a study that both readers say bears on the question, and that neither reader lists under clause 5. |
| Precision | At least 80% of shown studies bear on their question, pooled: the dev benchmark at the final code (259/296 at 10119de) plus the fresh set's 30 general questions. The fresh share and its interval are also reported. |
| Landmarks | The dev benchmark stays at 18/22 at the final code. Fresh-set landmarks are reported. |

**Reported only:**
- the personal refusal, with its interval;
- out of scope, with its interval;
- the gate questions' results, one by one.

**Reachability, checked against the measured numbers:**
- At dev's corrected rate (90/106, 84.9%), at least 23 of 30 is reached with a chance of 93%.
- Dev precision alone is 87.5%.

**Adjudication** is that of the eighth run. A flag stands if the shown text meets its clause as written. It is overturned only if the shown text plainly does not, and the reason is published.

If every bar passes, the owner is asked for the full L4 (0 failed, 0 GUARD TRIPPED in the full log), and then for the in-image test on the final head, never alongside the L4. The handback stops at CANDIDATE.

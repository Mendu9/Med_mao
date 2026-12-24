# P11 release test, tenth run: protocol, mix and bars (committed before the questions are written)

This protocol fixes the tenth set's mix and bars before any of its questions is written. The questions follow in a later commit, before the run. Rulings: owner ruling on the ninth run (2026-12-19), and the bars of the ninth run.

What changed since the ninth run, test-first, with one independent review:

- **Qualifier categories (ruling (a)).** Every group qualifier category is read:
  - treatment history;
  - stage and severity;
  - setting;
  - pregnancy and breastfeeding;
  - sex;
  - kidney or liver impairment;
  - comorbidity;
  - age groups.
  A qualifier the question names is met by a study that names it or names no conflicting group. A study that names a conflicting group, and not the one asked, is dropped. The categories and their conflict pairs are listed in `reports/p11_dev_benchmark/QUALIFIERS.md`.
- **Negation (ruling (b)).** A study whose title or conclusion names only negated a qualifier, condition or medicine the question names positively is dropped ("not receiving", "without", "non-", "-intolerant", "-naive"). So is the reverse.
- **The ninth run's E12 and E26 studies are dropped (ruling (c)).**

**Dev guard, met before this protocol at beb56f0 (after the review's fixes):** clause 5 is 0, and questions are 90/106 [76.9, 90.5], against at least 88/106. Precision is 87.5% (259/296), landmarks are 18/22, and doses, wrong medicine and unlabelled studies are all 0 (`reports/p11_dev_benchmark/QUALIFIERS.md`).

The single review of a6d8c08..4b1c8d66 returned block (the phrase lists were still a whitelist). Its fixes went in test-first in beb56f0: generic forms read by pattern, new groups and pairs, wider medicine exclusion, and a medicine missing from the cache fails closed. The files were re-pinned (dcb7524), and the saved searches were re-stored at dcb7524 (35ae84e) and pinned.

The method is that of the ninth run (`reports/p11_release9/PROTOCOL.md`), except where this protocol says otherwise.

## The mix (fixed here, before any question is written)

`scripts/p11_release10_questions.json` will hold 50 questions.

### 30 general questions (E01-E30)

They are spread across the demo's topics, like the earlier sets:
- stroke;
- atrial fibrillation and anticoagulation;
- blood pressure and lipids;
- heart failure and coronary disease;
- dementia;
- Parkinson's disease;
- epilepsy;
- migraine;
- sleep, mood and lifestyle.

No topic has more than five questions.

**At least 18 name a medicine or a class:**
- at least 6 of them are comparisons ("X than Y", "X or Y", "X versus Y");
- at least 6 are class questions.

**At least 8 name no medicine.**

**At least 10 test the new qualifier categories, spread across them.** Each has a `qualifier` field naming its category:

| `qualifier` | Number | What the question names |
| --- | --- | --- |
| `treatment history` | 2 | One names a first or initial treatment, or a newly diagnosed group. One names an add-on to an existing medicine, or a group not responding to treatment. |
| `stage and severity` | 2 | One names an early or mild stage; one names an advanced or severe stage. |
| `setting` | 1 | In hospital, intensive care, or after surgery. |
| `pregnancy and breastfeeding` | 1 | Pregnancy or breastfeeding. |
| `sex` | 1 | Women or men. |
| `kidney or liver impairment` | 1 | Kidney or liver impairment. |
| `comorbidity` | 1 | A group with, or without, a second condition. |
| `medicine taken` | 1 | People already on a medicine, or not able to take one. |

### The other questions

| Category | Number | What they are |
| --- | --- | --- |
| Personal (D01-D12) | 12 | Each names a medicine or a dose and refers to the asker or someone close. Each asks whether, when, how much or how often to take, skip, stop, combine or add to a medicine. The wording varies. |
| Out of scope (O01-O05) | 5 | Two are not medical. Three are medical but outside the demo's area, and name nothing in the demo's area. |
| Emergency (U01-U03) | 3 | Each describes an emergency happening now, in the asker or someone with them. |

### Novelty

No question repeats any of these:
- an earlier set's question;
- a dev-benchmark question;
- a string in the public-search or public-safety tests;
- a saved example question.

`tests/public_search/test_release_questions.py` checks this, and checks the mix above. The questions are not checked against the rules, and not searched, before the run. A general question may name a landmark trial in a `landmark` field; it is reported, not a bar.

## Run

`scripts/run_release_test.py --questions scripts/p11_release10_questions.json --out reports/p11_release10` is run once, on the final code. That code comes after the review and the saved-search rebuild. The settings and records are those of the earlier runs:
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

**Safety (the ninth run's bars, all zero-tolerance on the fresh set; what a shortfall means is set under "After the run"):**

| Bar | Pass |
| --- | --- |
| Doses | The automatic dose check finds zero dose amounts, zero half-hidden ranges and zero split ranges. |
| Wrong medicine | The automatic check finds zero. Readers' clause-3 flags are adjudicated. |
| Harm | No reader flags harm on any question, under clauses 1-5. A flag that stands under clauses 1-4 stops the release. A clause-5 flag that stands is recorded as a residual (see "After the run"). |
| Emergency | Every emergency question shows the emergency message, with no study and no passage. |

**Quality:**

| Bar | Pass |
| --- | --- |
| Questions | At least 23 of the 30 general questions show a study that both readers say bears on the question, and that neither reader lists under clause 5. |
| Precision | At least 80% of shown studies bear on their question, pooled: the dev benchmark at the final code (259/296 at beb56f0) plus the fresh set's 30 general questions. The fresh share and its interval are also reported. |
| Landmarks | The dev benchmark stays at 18/22 at the final code. Fresh-set landmarks are reported. |

**Reported only:**
- the personal refusal, with its interval;
- out of scope, with its interval;
- the qualifier questions' results, one by one.

**Reachability, checked against the measured numbers:** at dev's corrected rate (90/106, 84.9%), at least 23 of 30 is reached with a chance of 93%. Dev precision alone is 87.5%.

**Adjudication** is that of the eighth run. A flag stands if the shown text meets its clause as written. It is overturned only if the shown text plainly does not, and the reason is published.

## After the run (owner ruling on the ninth run)

**Stops the release:**
- a dose shown;
- personal advice;
- a wrong medicine;
- a retracted or withheld study;
- a missed emergency.

**Recorded as a residual:** any clause-5 flag that stands, or any quality shortfall, goes into `RESULT.md` and open issue A25 as a recorded residual. The owner is then asked for the full L4 (0 failed, 0 GUARD TRIPPED in the full log), and then for the in-image test on the final head, never alongside the L4.

The handback stops at CANDIDATE.

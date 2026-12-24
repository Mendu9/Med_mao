# EV-3 gold: author notes (candidate `ev3-applicability@0.1.0`, NOT reviewed, NOT frozen)

* **Author:** independent EV-3 gold author (subagent). I did not implement, and have not seen, any applicability engine.
* **Sources used, and only these:** `MAO-P3-APPLICABILITY` 0.1.0 to 0.1.4 (0.1.4 sha256 `12d44e20...1884`, verified
  locally), `MAO-P3-EVAL@0.1.1`, and the owner choices O1-A, O2 (N = 10, reference_year = 2026) and the 355 minimum. I
  read the class shapes `SafeSynthesisContext` (`mao/trust/classes.py`), `age_group_for` (`mao/trust/handoff/extract.py`)
  and `CompletenessReport` (`mao/trust/handoff/accounting.py`). I read no other code.
* **What this is:** rule-conformance data, meaning implementation verification. It is **not clinical validation**
  (A6). Every value is synthetic and plainly fictional (`syndrug_07`, `syncondition_03_primary`, `SYN-JUR-C`). There is
  no patient data and there are no names.

## Files

| file | role |
|---|---|
| `scripts/ev3/build_gold.py` | the deterministic generator: explicit enumeration, no randomness, no clock |
| `scripts/ev3/check_constructibility.py` | the D2 check; exits 1 with one line per failure |
| `scripts/ev3/__init__.py` | an empty package marker, so the test can import the scripts (as `scripts/ev0` does) |
| `reports/p3/ev3/ev3_applicability_gold.json` | the gold, as canonical JSON (E12) |
| `reports/p3/ev3/related_terms.json` | the rule-0.1 related-term map, as canonical JSON; its sha256 is recorded inside the gold |
| `tests/ev3/test_ev3_gold_constructible.py` | runs the checker, checks that two builds are byte-identical and that the committed files equal a fresh build, and feeds the checker negative cases |

## Counts

| stratum | pairs |
|---|---|
| S0, S1a, S1b, S2, S3, S5, S6, S7, S9 | 25 each (225) |
| S8a-P, S8a-C, S8b-P, S8b-C | 25 each (100) |
| S10: P1 to P6 | 6 each (36) |
| **counted total** | **361** (minimum 355) |
| adversarial (`adversarial_pairs`, stratum `ADV`) | 14, **not counted** toward the 355 |

## Construction (B5, D1, D2, E4, E10)

**Base pair.** There are 25 fully direct base pairs, `S0-00` to `S0-24`, and each derived pair records its `base_id`.
Base `i` has:

* a case with one age band (rotating through all five `age_group_for` bands);
* a case sex of female or male;
* two conditions;
* one bare drug name in `medications_and_doses`;
* one jurisdiction;
* one entry each in `allergies`, `risk_factors`, `clinically_relevant_findings` and `imaging_findings`;
* a complete `CompletenessReport` (`unresolved = 0`).

The base profile is complete. Every StudyProfile attribute is present with provenance `curated`. In particular:

* `population_sex` equals the case sex, or is `any` when `i % 4 == 3`. E2 makes `any` direct.
* `exclusions` holds one entry that matches no case fact.
* `published_year` runs from 2016 to 2026, so 2016 is in the base and is not old.
* `severity`, `doses`, `comparators`, `outcomes` and `setting` are present. They are not compared (E1, O1-A).

**Single factor (B5).** Each pair changes exactly one factor. Each S10 pair changes exactly two (D1).
`changed_factors` names each change.

| stratum | the one change | how it isolates the factor |
|---|---|---|
| S1a | profile `conditions` keeps one of the case's two | E4. Population is partial; relevance stays `direct` because a study condition still equals a case one (A3). |
| S1b | profile age groups = the case band plus one other band | E4 |
| S2 | the profile `exclusions` gains a case fact taken from a non-compared field. The field rotates through `allergies`, `risk_factors`, `clinically_relevant_findings` and `imaging_findings`. | E10. No directness value changes (E3). |
| S3 | profile `interventions` = `synotherdrug_NN` | Unrelated under the map, and the checker verifies it (E12). Relevance is `partial`, because only the condition matches (A3). |
| S5 | jurisdiction set to an unrelated other value | The changed side alternates: profile on even `j`, case on odd `j`. |
| S6 | `published_year` set between 2015 and 2000 | 2015 is the E5 boundary. |
| S7 | profile `None` | Relevance and every directness are `unknown` (C1). |
| S8a-P | delete one of `population_age_groups`, `population_sex` or `conditions` (rotating) | Recorded in `absent_attributes`. Relevance is `unknown` only when `conditions` is the deleted one (A3). |
| S8a-C | case `age_group` = `""`, or `sex_if_relevant` = `""`, or `conditions` = `[]` (rotating) | When sex is the absent field, only specific-sex base profiles are used. With `any` it would be direct (E6). With `conditions` absent, relevance is `partial` (C2). |
| S8b-P | delete profile `interventions` | Relevance is `unknown`. |
| S8b-C | case `medications_and_doses` = `[]` | Relevance is `partial` (C2). |
| S9 | `unresolved` is 1 to 3, with matching `unresolved_lines` | C3 and E8. Every compared field stays present (B4). |

**Precedence probes.** P2, P3 and P4 rotate the population mismatch over age (a disjoint band), sex (the opposite
sex) and conditions (a disjoint, unrelated `synmismatchcondition_*` set).

* With the conditions variant, relevance follows A3:
  * P3 → `none`: both sides are known and neither matches;
  * P4 → `partial`;
  * P2 → `unknown`.
* P5 and P6 reuse the S9 and S5/S6 edits.

**Completeness (C3, E8, E9).**

* Every counted pair carries a `CompletenessReport`. It is never `None`, because E8 would make `None` incomplete.
* Only S9 and P5 have `unresolved > 0`.
* S8a-C and S8b-C carry complete reports (E9).
* C3's condition, that no unresolved segment is a compared field, is a construction assertion. A report holds only
  counts and line numbers. The unresolved lines (40 onward) are stated to stand for synthetic content outside every
  compared field. S9 and P5 pairs carry `c3_unresolved_segments_are_compared_fields: false`.

**Expected values.** The generator writes each stratum's expected values literally, from the E11 table and from
A3/B3/C1/C2 for relevance. It derives nothing from the inputs.

* `reason_codes` is the exact, sorted B1 set, with CNA included.
* There is no `outcome_directness`, and no `RC_OUTCOME_*` code appears (O1-A).
* Each pair also carries a `winning_rank` (A2) and `rule_refs` (citations).

## Adversarial extras

All 14 are declared, and the checker checks their shape but not E11.

| pair | probe |
|---|---|
| ADV-01 | indirect intervention → `low` |
| ADV-02 | indirect conditions → `low` |
| ADV-03 | E2 overlap without containment → mismatch |
| ADV-04 | E6: `any` against an absent case sex → `high` |
| ADV-05 | the 2016 boundary |
| ADV-06 | `published_year` absent |
| ADV-07 | E7: no profile on an incomplete case |
| ADV-08 | E8: completeness `None` |
| ADV-09 | indirect jurisdiction gives no code |
| ADV-10 | partial jurisdiction gives no code |
| ADV-11 | both topical case sides empty (B3) |
| ADV-12 | the cap on an already-moderate rating |
| ADV-13 | B1: an exclusion together with a partial population |
| ADV-14 | partial intervention |

## Ambiguities I resolved (none blocking)

1. **The drug-name extraction from `medications_and_doses` is unspecified** (E1, A3). Every counted entry is a bare
   drug name, so the outcome is the same under any reasonable extraction.
2. **Which case fields count as "known case facts" for the exclusion match** is unspecified (A2 rank 3, E10). E10
   requires a non-compared field. I used exact string equality against `allergies`, `risk_factors`,
   `clinically_relevant_findings` and `imaging_findings`.
3. **An absent case field** is the class's empty default (`""` or `()`). `SafeSynthesisContext` has no `None` form
   (C1).
4. **Jurisdiction** is compared as the set `{case.jurisdiction}` against the profile tuple (E2).
5. **`evidence_ref`** is a string, `ev3-ref-<pair id>`. The type `EvidenceRef` was outside my allowed sources.
6. **`design`** is `"randomized_controlled_trial"`. I could not consult the C4 `evidence_level` vocabulary. The
   attribute is not compared (E1).
7. **Relevance under S1a** is `direct`. A3 requires only that "a study conditions term equals a case conditions term".

## Open questions for the reviewer

* **Q1.** Should rank 3 scan a closed list of case fields? If so, which ones? (See ambiguity 2.)
* **Q2.** For multi-element sets, `indirect` (E2) does not say whether every element must relate. ADV-02 assumes
  element-wise relation, which is why it is adversarial only.
* **Q3.** Is `published_year` absent the same as `published_year = None` (ADV-06)? D2 forbids empty-with-provenance;
  the type allows `None`.
* **Q4.** Should `design` be checked against the real C4 vocabulary before the freeze?
* **Q5.** Should a counted stratum use dosed medication strings? Today they appear nowhere. A dosed string would test
  the drug-name extraction, which the contract does not define.
* **Q6.** The `S10` count in `counts_per_stratum` is the sum of P1 to P6 (36). Confirm the format is acceptable for the
  freeze record.

# EV-3 gold: independent review before freeze

**Verdict: APPROVE WITH NON-BLOCKERS** (2026-10-28).

* **Reviewer:** independent of the gold author and of any implementer. No engine existed when the gold was built.
* **Files reviewed** (sha256):
  * `ev3_applicability_gold.json`: `10526ac7d680048a82521726e4ba3baed3c3a8ca1da557d066c9cff4517ba932`
  * `related_terms.json`: `93cc072b69ca0aa2c546af59223eaf23282577fbad32c23842b797b67c6997e6`

## Method

* **Own derivation:** the reviewer wrote a separate derivation from the contract text alone (0.1.0-0.1.4, O1-A, O2),
  without reusing the author's code.
* **Result:** **0 mismatches in 375 pairs** (361 counted, 14 adversarial), on rating, relevance, every directness value
  and the exact code set.
* **Robustness:** also 0 mismatches under the alternative readings of open questions Q1 and Q2.
* **Structural checks:**
  * every stratum changes exactly its declared factors from S0, and P1-P6 change exactly two;
  * E10 exclusions match a base fact in a field that is not compared;
  * S3, P2 and P3 values are unrelated under the map;
  * S6 and P6 are published 2000-2015, and every other pair 2016 or later;
  * jurisdiction is a true mismatch in S5, P5 and P6;
  * `unresolved > 0` in S9 and P5, and 0 everywhere else;
  * the profile is null only in S7, and provenance is on present attributes only;
  * no outcome codes;
  * synthetic tokens only;
  * determinism: two rebuilds, one with a different `PYTHONHASHSEED`, are byte-identical.
* **Author's tooling:** the author's checker is OK, and its tests pass (6 of 6).

## Findings (all non-blocking)

1. **The gold was untracked.** Resolved: committed at `71a982f`, with the committed-byte sha256 equal to the
   reviewed values.
2. **Some rules are exercised only by adversarial pairs:** `indirect` directness, a `low` rating, `RC_*_INDIRECT`,
   `RC_INTERVENTION_PARTIAL`, and partial or indirect jurisdiction. Resolved in the freeze record: adversarial pairs
   are scored at the same 100% floor and reported separately.
3. **The S8a-C absent-sex variant is skewed to female bases.** Left for a later gold version.
4. **`counts_per_stratum` lists both "S10" and P1-P6.** Resolved in the freeze record: "S10" is a subtotal.

## Author questions

| question | blocks the freeze? | route |
|---|---|---|
| Q1: which case fields an exclusion is checked against | no | **owner, a contract gap**. Must be defined before the engine is implemented. |
| Q2: whether `indirect` needs every element of a multi-element set to be related | no | **owner, a contract gap**. No counted pair depends on it. |
| Q3: whether an absent `published_year` is the same as `None` | no | construction choice the contract permits. |
| Q4: whether `design` must come from the C4 vocabulary | no | none needed: there is no closed vocabulary, and the attribute is not compared. |
| Q5: how a drug name is extracted from a dosed string | no | **owner, a contract gap**. A later gold version can add dosed strings. |
| Q6: the S10 count format | no | construction choice. The subtotal is labelled. |

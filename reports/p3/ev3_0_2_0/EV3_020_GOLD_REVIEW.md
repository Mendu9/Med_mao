# ev3-applicability@0.2.0: independent gold review

**Status: CANDIDATE, NOT FROZEN.** The review verdict is **APPROVE FOR FREEZE**, subject only to the owner ratifying
the proposed `MAO-P3-EVAL@0.2.1` at sha256 `42568fd1c71702fd6b81ba29d1438a786de465c64a169c362da51d4ba64a77cc`. The
owner ruling of 2026-10-30 forbids a freeze until the governing texts and the candidate are consistent and approved.

## Roles and authority

* **Authority:**
  * `MAO-P3-APPLICABILITY@0.2.0` (`67d4beef...c67f`), ratified 2026-10-29
    (`reports/p3/RATIFICATION_RECORD_APPLICABILITY_0_2_0.json`), unchanged;
  * `MAO-P3-EVAL@0.2.0` (`d5c489e7...a349`), ratified and unchanged;
  * the proposed successor `MAO-P3-EVAL@0.2.1` (`42568fd1...77cc`), drafted under the owner decision "EV-3 0.2.0
    final conflict resolution" (2026-10-30). It resolves OD-1 (option 3), OD-2 (30 rebuilt) and OD-3 (four relevance
    corrections). It also adds Unicode family U, the C5 traceback exemption and the C6 S11 variant.
* **Author:** an independent gold author, who built from the texts alone. Their notes are in `EV3_020_AUTHOR_NOTES.md`.
* **Reviewer:** independent of the contract author, the gold author and any implementer. They wrote their own engine
  from the contract text.
* **Implementer:** not yet authorized. Implementation needs a separate owner GO.

## Artifacts reviewed (round 3, final)

| artifact | sha256 |
|---|---|
| `ev3_applicability_gold.json` | `3553dc7789d1f2eb8cf436a774b6c66139a1fd02ac53e8202589fbd6007583e4` |
| `ev3_adversarial_probes.json` | `d36c771e77efe2339be8524221d9e3941a828da6d39d448b0f5bfc856b068d54` |
| `related_terms_rule_0_2.json` | `2f759eb95269b8f5c05c8ecfabbe7624803aa8994fef557d5a07be7bab9cef8b` |
| `EV3_020_AUTHOR_NOTES.md` | `8bb964fd3f44eca60c5c9cdd5cd44d2325a38b7c871ce19b76ed0c62bac62306` |
| `scripts/ev3/build_gold_020.py` | `3287a88c45a78bbea68f138ad637e6382043b2e22b60b0d7821655464e8fa716` |
| `scripts/ev3/check_constructibility_020.py` | `3f714a037cfd18d43fd02341224d3cdeec2499746e0a44092e089a65ed3a559d` |
| `tests/ev3/test_ev3_020_gold_constructible.py` | `93916123f56e8489c576c2ae124679b03efe92cb7098ae6e628883ab3c8fc5e6` |

The frozen base `ev3-applicability@0.1.0` (`10526ac7...ba932`) and its map (`93cc072b...97e6`) are byte-identical.

## Rounds

1. **Round 1:** gold `47c9508d...a9fe`, probes `34b31dc2...bca6`, under EVAL 0.2.0.
   * Verdict: APPROVE, conditional on OD-1 to OD-3.
   * Non-blocking findings: no Unicode coverage, closed-vocabulary traceback false positives, and a weak S11 variant.
2. **Round 2:** gold `cf64a8de...7e98`, probes `7233bb77...ea07`, under proposed EVAL 0.2.1 `435be67d...c537`.
   * Verdict: APPROVE FOR FREEZE; text READY.
   * Four non-blocking findings:
     1. the s.5 G free-text sentence was too narrow;
     2. s.0 was incomplete, and s.6 listed one hash twice;
     3. no probe catches a missing inner NFC (optional);
     4. the author notes were stale.
   * Findings 1 and 2 were fixed in the text, giving `42568fd1...77cc`. The gold pins the eval hash, so it was
     rebuilt.
3. **Round 3:** the bytes above.
   * The text changes between the reviewed copy and the live copy are editorial only. Section 0 now itemizes every
     difference from 0.2.0 (C1-C8).
   * The gold and probes differ from the round-2 bytes only by the eval hash string and the gold's pinned probe-set
     sha256. The reviewer confirmed this by substitution in both directions.
   * The builder with the old hash reproduces the round-2 bytes exactly.
   * Finding 4 is fixed. No new factual error.

## Results

* **Reproduction:** fresh builds into scratch, run twice, are byte-identical. The files are canonical JSON: UTF-8,
  `ensure_ascii=False`, `sort_keys=True`, separators `(",", ":")`, no trailing newline.
* **Tests:** 51 pass: 45 in the 0.2.0 constructibility test and 6 in the 0.1.0 test.
* **Counts:**
  * 413 counted pairs: 13 single-factor strata of 25, S10 36, S11 27 and S12 25;
  * 14 ADV pairs;
  * 179 recorded probes = 172 input-bearing (A 90, B 11, B2 16, C 12, D 8, E 15, F 6, U 14; 24 typed errors) + 7 G
    specification records. The 0.2.0 equivalent was 158 + 7 = 165; family U accounts for the difference.
* **The reviewer's own engine:**
  * 427 records, 0 mismatches, on every field and the winning rank;
  * 172 input-bearing probes, 0 mismatches. All 24 typed errors raise.
* **Family A:** evaluated against the frozen rule-0.2 map only, with no overlay. It uses the existing pair
  `syndrug_24`/`syndrug_24_analogue` and the unpaired `synotherdrug_90`. All 15 invariance groups hold.
* **Family U mutation check:** each of these broken engines fails at least one probe: `.lower()`, no NFC, no outer
  NFC, NFKC, `split(" ")`, ASCII-only letters, Unicode digits allowed, and combining marks allowed.
* **Migration, verified by id:**
  * 345 carried, 30 rebuilt (18 + 4 + 2 + 2 + 4) and 52 new.
  * After the rebuilds, the only rating differences against 0.1.0 are S3 ×25 and ADV-03, both `not_applicable` →
    `abstain`. ADV-03's population_directness also moves from `mismatch` to `unknown`.
  * Relevance corrections, with ratings unchanged: P3-02 and P3-05 go from `none` to `partial`; P4-02 and P4-05 go
    from `partial` to `direct`.
  * There are 97 code changes by id, all reconciled with the frozen 0.1.0 gold.
* **C5:** no negative test is weakened. Free-text values are searched on all six surfaces; closed-vocabulary values on
  five, with a no-`repr` check in place of the traceback search.
* **C6:** S11-08, 17 and 26 hold `"  SynDrug_{NN+1}\t"`. That value is N-equal to another S0 base's intervention,
  unrelated under R, and leaves completeness identical to the base.

## Residuals (non-blocking)

* No probe catches a missing *inner* NFC (for example `α` + U+0345 + U+0301). This is optional: the 0.2.1 U table
  does not require it, and adding it later needs a new dataset version.
* Author items F3, F4, F6 and F7 are acceptable as recorded.
* The checker validates structure and table expectations. It does not replace this review's full re-derivation.

## GO / NO-GO

* **Freeze: NO-GO until the owner ratifies `MAO-P3-EVAL@0.2.1` at `42568fd1...77cc`.** After ratification, the
  candidate is approved for a reproducible freeze at the bytes above.
* **Engine implementation: NO-GO.** It needs a frozen gold and a separate owner GO.

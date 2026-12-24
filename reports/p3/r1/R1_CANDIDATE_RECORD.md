# P3-GLUED-F1-R1 candidate: extraction substitution glyphs refused at egress

**Status: CANDIDATE.** Not merged and not rolled out. Owner ruling "Phase-3 foundation integration and next safety
gates" s.3 requires an independent privacy and preservation review before any merge. External patient-document
processing stays restricted.

* **Design:** `PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0` R1.
* **Branch:** `p3/r1-glyph` from `5b0882a` (the foundation integration candidate).
* **Commits:** `8ef6967` (fix), `a82518d` (provenance pin `RULING_P3_R1`).

## Change

Detection side only. `mao/trust/egress/gateway.py` `_visible` now also drops a closed set of substitution glyphs:
U+FFFD, U+25A0, U+25A1, U+25AF and U+FFFC. That is an 8-line change.

`_visible` is used only by the egress assertion (`leaked_in`, `_assertable_spans`) and by evidence masking. So:

* no outgoing text is rewritten;
* removal is unchanged;
* de-identified output is unchanged;
* every registered corpus is unchanged.

## Tests (written first; RED 45 failing, 3 controls passing)

`tests/p3_privacy/test_substituted_glyphs_are_refused.py`:

* 5 glyphs x 5 registered kinds (name, NHS, MRN, phone, DOB) are flagged;
* 5 glyphs x 4 sinks are refused;
* 3 glyph-bullet clinical texts are **not** refused;
* the two route-level R1 strict xfails (a real PDF where the font draws U+25A0) now pass, and their marks are removed.

## Results

* **Suites:**
  * `tests/p3_privacy` under the offline guard: 204 passed, 6 xfailed (4 removal-side, 2 R2);
  * provenance, W8 identity and `tests/trust` (the registered Phase-1 corpus tests, unchanged): 14,280 passed.
* **Measurement** (66 synthetic cases, hermetic, guard 0 trips; `R1_MEASUREMENT.json`). Against `5b0882a`:
  * 3 LEAK -> REFUSED (the glyph-split letters), so 0 leaks remain in the set;
  * 56 answered -> answered, including the 4 group-I glyph-bullet preservation cases with clinical facts intact;
  * 7 refused -> refused;
  * **0 new false refusals**.

## Residual

A clinical word that is itself a registered multi-word value, split by a substitution glyph, would be refused. That is
the same exposure as R-a's whole-value assertion. No such case is known.

## Independent privacy review (2026-10-28): PASS WITH NON-BLOCKERS

* **Confirmed detection-only:** `_visible` is used only by `leaked_in`, `_assertable_spans` and `register_evidence`.
* **The set is enumerated, not exhaustive** (LOW, DEFERRED -> an R1 follow-up or R-b).
  * U+25AA, U+2B1B, U+25CF, U+2588, U+2022 and U+FFFE are not dropped. `Nkem▪dirim` is not caught.
  * A literal `?` substitution cannot be handled by dropping characters.
* **Joining** (LOW, NON_BLOCKING): a glyph glued between two fragments that together spell a registered value
  (`ABC■12345` for `ABC12345`) is refused. Fail-closed; no realistic case is known.
* **Evidence masking:** symmetric, and no practical leak-hiding path was found.
* **Merge with R2:** the two compose. A glyph-split one-word name is caught only with both R1 and R2, and only if R2's
  `_ignorable` includes R1's glyphs.

## Integrated (owner directive "Close critical Phase-3 boundaries" s.3)

* **Merged** into `phase/3-integration` at `9220047`, after the P3-CTX-F1 repair, via `p3/integrate-ctx-r1`. The merge
  is `c3dff5a`: the provenance pins `RULING_P3_CTX_F1` and `RULING_P3_R1` were both kept, in order.
* **Gates on the actual candidate:**
  * focused suites: 15,238 passed, 0 failed;
  * full L4: 58,728 passed, 0 failed, 0 regressed, 0 trips. The only outcome changes are R1's two declared flips
    from strict xfail to pass;
  * no protected corpus, frozen hold-out, de-identified output or historical record is changed.

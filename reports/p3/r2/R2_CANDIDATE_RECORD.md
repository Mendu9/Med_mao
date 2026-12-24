# P3-GLUED-F1-R2 candidate: obfuscated one-word names refused at egress

**Integrated (v3)** into `phase/3-integration` at `8d3bec4`; see `reports/p3/INTEGRATION_RECORD_8d3bec4.json`.
The candidate history below is kept as written.

**Status: CANDIDATE.** Not merged and not rolled out. Owner ruling "Phase-3 foundation integration and next safety
gates" s.3 requires an independent privacy and preservation review. External patient-document processing stays
restricted.

* **Design:** `PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0` R2.
* **Branch:** `p3/r2-surname` from `5b0882a`.
* **Commits:** `2765860` (fix), `ab54ca5` (provenance pin `RULING_P3_R2`).
* **Independence:** R2 is independent of the R1 candidate. Both touch `gateway.py`, so the merge order is a review
  item.

## Change

Detection side only (20 lines):

* `mao/api/protected_input.py`: a one-word NAME value is now registered under `OBFUSCATED_ONLY_<KEY>`. It is still
  never registered for ordinary matching, which keeps the measured fix for 8 of 10 common-word surnames.
* `mao/trust/egress/gateway.py` `leaked_in`: an obfuscation-only value is flagged only where it is readable in the
  visible form more often than it occurs verbatim. Evidence is masked in both domains, so a plain occurrence never
  triggers it.

No text is rewritten. Removal, de-identified output and every registered corpus are unchanged.

## Tests (written first)

`tests/p3_privacy/test_obfuscated_one_word_names_are_refused.py`:

* registration kind;
* 4 obfuscations x 4 sinks are refused;
* 10 plain common-word surnames in clinical text are **not** refused;
* an obfuscated value is caught even when public evidence holds the plain word;
* a plain value beside masked evidence is not refused;
* a short value is not asserted.

Updated integrated tests:

* the 2 R2 route strict xfails now pass;
* the one-word registration tests now state ordinary versus obfuscation-only registration precisely.

## Results

* **Suites:**
  * `tests/p3_privacy` under the offline guard: 189 passed, 6 xfailed (4 removal side, 2 R1 because R1 is not on this
    branch);
  * provenance, W8 identity, `tests/trust` and `tests/api`: 14,551 passed.
* **Measurement** (71 synthetic cases, hermetic, guard 0 trips; `R2_MEASUREMENT.json`). Against `5b0882a`:
  * 2 LEAK -> REFUSED: the bare soft-hyphenated and zero-width-split surname queries;
  * 58 answered -> answered, including every plain common-word surname;
  * 7 refused -> refused;
  * 3 LEAK -> LEAK: the R1 glyph cases, outside this candidate.

## Measured cost: one false refusal, needing an owner decision

`J-hyphenated-clinical-word`: for a patient whose surname is `Parkinson`, the query "No features of Parkin­son
disease", where a soft hyphen from PDF hyphenation splits the clinical word, is refused, fail-closed.

This is inherent to R2. The soft hyphen is also the realistic leak vector that started P3-GLUED-F1. It occurs only
when all of the following are true:

* the patient's one-word name equals a clinical word;
* that word appears hyphenated inside it;
* the word is in the outgoing text.

Options for the owner:

* accept it;
* exempt U+00AD (soft hyphen) only where the split falls at a hyphenation-plausible position. This weakens leak
  detection and needs a new measurement;
* keep R2 for invisible and combining characters only, and leave soft-hyphen surnames to R-b (removal).

## Independent privacy review (2026-10-28) and rework

**First review:** PASS WITH NON-BLOCKERS, but two defects had to be fixed before merge:

* **R2-1 (MEDIUM):** a plain accented or compatibility-form one-word name (`García`, `José`, `Müller`, `Baﬃn`) was
  refused on its own verbatim occurrence. The count comparison searched the raw text for the mark-stripped form.
* **R2-2 (MEDIUM):** evidence containing an invisible character masked in the visible domain but not in the raw
  domain, which hid an obfuscated surname.

**Rework (`243b9b2`, re-pinned at `a9698e0`):** one decomposed domain and a per-occurrence judgement
(`gateway._obfuscated_occurrences`).

1. The text is NFKD-decomposed once.
2. A stripped copy with an index map is built.
3. Evidence is masked in the same stripped domain.
4. Each occurrence of the value is judged by its **own raw characters**. It is obfuscated only if it contains an
   ignorable character **and** is not the registered value's own decomposition.

The count comparison is gone. New tests, written first (RED reproduced R2-1 for 6 names, and R2-2):

* plain accented names in NFC, NFD and NFC-recomposed forms are not flagged;
* an ASCII spelling counts as plain;
* obfuscated accented forms are flagged;
* evidence with an invisible character no longer hides a split name;
* an obfuscated name inside registered evidence is masked.

**Results:**

* `test_obfuscated_one_word_names_are_refused.py`: 46 passed;
* `tests/p3_privacy`, provenance, W8 identity and `tests/trust` under the guard: 14,482 passed, 6 xfailed (4 removal
  side, 2 R1), 0 trips.
* **Re-measurement** (75 cases, with group K for accented names; `R2_MEASUREMENT.json`
  `rework_243b9b2_75_cases`):
  * 3 LEAK -> REFUSED: the bare soft-hyphen surname, the bare ZWSP surname and the obfuscated accented surname;
  * 61 answered -> answered, including plain `García` in NFC, NFD and ASCII;
  * 7 refused -> refused;
  * 3 LEAK -> LEAK (the R1 glyph cases, not on this branch);
  * 1 ANSWERED -> REFUSED: the disclosed soft-hyphenated clinical word, unchanged.

**Scope notes:**

* A full-width form (`Ｐarkinson`) is now treated as a plain spelling variant, because NFKD folds it. Like any plain
  one-word name, it is not flagged; that is G-12.
* **Merge with R1:** `_ignorable` mirrors what `_visible` drops on this branch. If R1 is merged as well, R1's
  substitution glyphs must be added to `_ignorable`, together with a test.
* The kind label `OBFUSCATED_ONLY_<KEY>` reaches logs and the exception message. F4's closed category vocabulary
  removes it from any response.

## Re-gate (2026-10-28): R2-1 CLOSED, R2-2 CLOSED

New non-blocking findings, recorded with their destinations:

* **R2b-1 (MEDIUM, DEFERRED -> a performance fix before merge).** Evidence masking is quadratic on pathological
  repetitive input: 17.2 s for 100k characters of text with 5k of evidence. Ordinary 500k text takes 0.46 s.
  * The fix: interval or difference-array marking, with masking computed once per `leaked_in` call.
* **R2b-2 (MEDIUM, a HARD requirement if R1 and R2 are merged together).** `_ignorable` duplicates `_visible`'s
  dropped set. R1 changes `_visible` in a different hunk, so a textual merge would silently diverge.
  * Required at merge: `_visible` calls `_ignorable` as the single predicate, plus a test that the two sets are
    identical.
* **R2b-3 (LOW).** Evidence that partly overlaps an occurrence masks the whole occurrence. This is unchanged from the
  pre-rework behaviour.
  * To consider: a minimum evidence length, or a word-boundary match.

## v3 (owner directive "Close critical Phase-3 boundaries" s.4)

**Branch:** `p3/r2v3`, built on the P3-CTX-F1 + R1 candidate `c3dff5a`. **Commits:** merge `bac8470`, pin `d7cb6fe`.
Not integrated; it awaits independent integration review.

**Changes:**

* **One predicate (R2b-2).** `gateway._ignorable` is THE definition of what `_visible` drops: Cf, Cc (except tab and
  newlines), Mn, Me, the fillers, and R1's substitution glyphs. `_visible` calls it, so R1 and R2 cannot drift.
  * Tested: a glyph-split one-word name is refused;
  * every listed character is both ignorable and dropped by `_visible`.
* **Linear masking (R2b-1).** `_ObfuscationScan` is built at most once per `leaked_in` call. Evidence is found
  non-overlapping in the stripped domain, marked with a difference array, and occurrences are checked with a prefix
  sum.
  * Worst case on pathological repetitive input: **0.15 s** for 100k text / 5k evidence (was 17.2 s), and **0.34 s**
    for 200k / 50k.
  * Asserted at under 1.0 s under the bounded input contract: an outgoing payload of at most 200,000 characters and at
    most 50,000 characters of evidence.
* **U+00AD explicit.** A soft hyphen inside an occurrence is hyphenation, not obfuscation, **only** when the registered
  one-word name is in `mao.core.deident.lexicon.NOT_A_NAME`, the clinical and common-word stop list. That is the
  P3E-R-1 class, whose plain occurrences are already never asserted.
  * Every other ignorable still counts for such names (ZWSP, WJ, combining marks and glyphs are all refused).
  * Soft hyphens still count for every other name.

**Measurement** (75 synthetic cases, hermetic, guard 0 trips). Against `c3dff5a` (P3-CTX-F1 + R1):

* 3 LEAK -> REFUSED (bare soft-hyphen surname, bare ZWSP surname, obfuscated accented surname). **0 leaks remain** in
  the set.
* 62 answered -> answered, **including `J-hyphenated-clinical-word`**: the Parkinson / soft-hyphen false refusal is
  gone.
* 10 refused -> refused.
* **0 new false refusals.**

**Suites:** `tests/p3_privacy` under the guard: 287 passed, 4 xfailed (only the removal side, R-b). The identity
guards pass.

**Measured tradeoff (residual).** A patient whose one-word name is itself a clinical or common word (in `NOT_A_NAME`),
appearing soft-hyphenated, is **not** refused. That is the same exposure class as a plain eponym surname, which is
never asserted (P3E-R-1 / G-12, tracked separately). Every other obfuscation of such a name is still refused.

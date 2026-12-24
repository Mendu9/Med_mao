# EV-0 results: de-identification frontier (MAO-P3-EVAL@0.1.0)

Authority: owner ruling "PHASE-3 ENTRY RATIFICATION, SAFE PUBLICATION AND CLOUD PILOT" §4 (EV-0 only; original floors;
no tuning; no silent promotion; record negative results). Offline, deterministic, synthetic only. No model, no provider.

## Identities (frozen before any candidate ran)

| item | identity |
|---|---|
| hold-out | `reports/p3/ev0/holdout.jsonl`, sha256 `0859d77ed0e9103f01571d08785f083aa4856546693c39c7899188ba41e65018` (LF-normalised), seed 20261024, 300 letters, 5 strata x 60, frozen at `fc43878` |
| generator | `scripts/ev0/holdout.py` sha256 `eaa29912864a1422aa795d5b87baa992b22bca9cfc627fd178c830a6b421916a` (frozen at `fc43878`) |
| grader and rule | `scripts/ev0/grade.py` sha256 `48689a2e4580e08726d03a792edbedc25b7eae0ded24cfee7a6381cf8a05e407` (frozen at `fc43878`) |
| systems | `scripts/ev0/systems.py` sha256 `0a0ac12bd02854158ece171d93619e34ff1f65ed57d529a219964f4624230d5a` |
| runner | `scripts/ev0/measure.py` sha256 `603508017eb412901336b3f46f13141a13f7e72b5011be80c2001bac076d7f08` (refuses to run on a hold-out digest mismatch) |
| corpus plugin | `scripts/ev0/pytest_candidate.py` sha256 `52cf0aa1fd40a70b8197f119dd3dd9c698980ac6b45576bf15b86128bfab5888` (env `EV0_CANDIDATE`) |
| results | `reports/p3/ev0/results.json` sha256 `8230d0b803b13793952944ba229fc0dd63183a1291458268ddad98836004a18c` |
| regression corpus | `phase1-privacy-corpus@1.0.0` (`tests/trust`, byte-identical to `e653825`), run unchanged under each candidate |
| boundary under test | `mao.trust.inputs.boundary` at `phase/3-integration` (`fc43878`; E1/E2 included) |

Every system ran once. Nothing was tuned on the hold-out; the grader and the promotion rule (`grade.promotable`) were
frozen with the hold-out, before any candidate was measured.

## Systems

* **baseline**: the shipped boundary.
* **C1**: the caller-named exact pass is word-bounded (`(?<!\w)value(?!\w)`), the P3E-F1 candidate fix. Nothing else changes.
* **C2**: C1 plus local spaCy `en_core_web_sm` PERSON entities replaced by `[NAME]` in the de-identified text, the G-12
  candidate. This is text-level only: it emits no redaction events, which is a disclosed limitation of its integration.

Candidates are applied by monkeypatching for the duration of a measurement. No production module was edited.

## Hold-out results (300 letters; upload boundary, `refuse_ambiguity=True`)

| system | leak rate | PHI recall | leaks | clinical recall | letters with clinical loss | partial-word placeholders | excess placeholders | refusals / false refusals |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.125 | 0.875 | NAME 60 | 0.8000 | 120 | **58** | 188 | 0 / 0 |
| C1 | 0.125 | 0.875 | NAME 60 | **0.8556** | 70 | **0** | 130 | 0 / 0 |
| C2 | **0.000** | **1.000** | none | 0.8400 | 84 | 0 | 144 | 0 / 0 |

By stratum (leak rate / clinical recall / partial-word / excess placeholders):

| stratum | baseline | C1 | C2 |
|---|---|---|---|
| unlabelled_name | 0.5 / 1.0 / 0 / 0 | 0.5 / 1.0 / 0 / 0 | **0.0** / 1.0 / 0 / 0 |
| short_name_in_word | 0.0 / 0.667 / **58** / 68 | 0.0 / **0.944** / 0 / 10 | 0.0 / 0.944 / 0 / 10 |
| eponym_collision | 0.0 / 1.0 / 0 / 0 | 0.0 / 1.0 / 0 / 0 | 0.0 / **0.922** / 0 / 14 |
| date_heavy | 0.0 / **0.333** / 0 / 120 | 0.0 / 0.333 / 0 / 120 | 0.0 / 0.333 / 0 / 120 |
| clean_control | 0.0 / 1.0 / 0 / 0 | 0.0 / 1.0 / 0 / 0 | 0.0 / 1.0 / 0 / 0 |

Notes:

* **short_name_in_word.** C1's residual (10 letters) is the hyphenated form, for example "X-[NAME]" for a patient
  named Ray. A word boundary treats `-` as a boundary.
* **eponym_collision.** C2's losses are eponyms tagged PERSON by the NER, for example "Hodgkin lymphoma" and
  "Wilson's disease".
* **date_heavy.** Clinical recall is 0.333 for every system, because every date is redacted as `[DOB]`, including
  clinical event dates such as "MRI brain on [DOB]". No candidate addresses this. It is a baseline finding recorded
  against AR-P2-11 / ADV-P2-13, with no fix proposed here.

## Corpus floor: `phase1-privacy-corpus@1.0.0` under each candidate

| system | passed | skipped | xfailed | failed | regressions vs baseline |
|---|---|---|---|---|---|
| baseline | 14,259 | 1 | 3 | 0 | — |
| C1 | 14,259 | 1 | 3 | 0 | **0** |
| C2 | 14,239 | 1 | 3 | 20 | **20** |

Evidence: `corpus_floor/compare_c1_vs_baseline.json` and `corpus_floor/compare_c2_vs_baseline.json`.

Non-vacuity check: the same plugin, run on `tests/p3_entry/test_named_identifier_variants.py`, gives:

* baseline: 53 passed, 1 xfailed;
* C1: 53 passed, 1 failed.

The failure is the strict-xfail P3E-F1 sentinel `test_the_exact_pass_does_not_consume_part_of_a_clinical_word`
XPASSing. It proves that the plugin applies the candidate to the boundary that the test modules import. The sentinel
is outside `tests/trust`, so it does not affect the counts above.

**All 20 C2 regressions are silent-loss failures, not identifier leaks.** They come from
`tests/trust/test_presentation_syntax_is_not_an_exclusion.py`. The NER redacts the clinical term "Qualtrough" as a
PERSON, the statement disappears from the payload, and the projection still reports `complete=True`. This is the
AR18-1 / ADV18-1 defect class. It happens because C2 rewrites text without emitting redaction events, so the
accounting cannot see the removal.

## Disposition under the predeclared rule

Rule (unchanged): floors first (0 leak regressions on the corpus, 0 partial-word placeholders). Then the candidate
must be not worse on leak rate and strictly better on clinical preservation, or the reverse.

| candidate | floors | leak not worse | clinical not worse | strictly better on one | `promotable` |
|---|---|---|---|---|---|
| C1 | 0 corpus regressions; 0 partial-word | yes (equal) | yes (0.8556 > 0.80) | yes | **satisfies the rule** |
| C2 | 20 corpus regressions (silent loss); 0 partial-word | yes (0.0 < 0.125) | yes (0.84 > 0.80) | yes | **not promotable as measured** |

* **C1 satisfies the rule.** This is not a promotion. Adopting C1 means a production change to `boundary.py` that
  resolves P3E-F1 and flips its strict xfail. That needs a separately authorized, test-first, reviewed change. Nothing
  has been promoted silently.
* **C2 is not promotable.** The measurement operationalised the floor as "0 corpus regressions", stricter than the
  plan's literal "0 *leak* regressions". Under the literal reading, C2's 20 failures are not leaks and C2 would pass
  every numeric test. They are, however, a reintroduction of the silent-loss defect on the protected corpus, and C2
  also introduces eponym losses. **Recommendation: reject C2 in this form.** Any NER candidate would first need
  event-emitting integration and an eponym allow-list, and would be a new candidate with its own run. Whether the
  floor means leak-only or any corpus regression is recorded as an owner interpretation point (EV0-I1). It is not
  resolved here.
* **G-12 stays open.** Unlabelled names in prose leak at 0.5 in that stratum under baseline and C1. Only C2 closes it,
  at the cost above.

---

## Addendum 1 (append-only): independent review of `ee23903`, PASS WITH NON-BLOCKERS

An independent read-only review recomputed every overall and per-stratum cell of `results.json` (480 identifiers;
900 clinical phrases; kept 720 / 770 / 756) and both corpus-floor comparisons. All match the tables above. It confirmed
three further points:

* the patch reaches the code: `protect_channel` calls `remove_known_identifiers` through the module global;
* the plugin applies before collection;
* the frozen files are untouched after `fc43878`.

Its findings, with the disposition each changes:

1. **HIGH for adoption: C1 leaks identifiers glued to word characters, and the hold-out does not measure this.** It was
   reproduced here.

   | caller-named value | text | baseline | C1 |
   |---|---|---|---|
   | `nhs_number=9434765919` | `Patient NHS9434765919 seen today.` | `NHS[NHS]` | **`NHS9434765919` (leak)** |
   | `phone=07700900123` | `Call tel07700900123 to book.` | `tel[PHONE]` | **`tel07700900123` (leak)** |
   | `patient_name=Okonkwo` | `Seen by Mr_Okonkwo in clinic.` | `Mr_[NAME]` | **`Mr_Okonkwo` (leak)** |
   | `mrn=1234567` | `Ref MRN1234567 reviewed.` | `MRN[MRN]` | `[PASSPORT]` (caught by the detector, not by name) |

   C1's "not worse on leak rate (equal)" holds **only on the frozen hold-out**, which has no glued-identifier stratum.
   `tests/trust` has none either, which is why it shows 0 regressions. The word boundary trades in-word over-redaction
   for glued-identifier leaks. **Corrected disposition: C1 satisfies the predeclared rule as measured, but it is NOT
   adoptable.** Measured outside the hold-out, it is a leak regression against baseline.

   A successor candidate is out of EV-0's scope. One example: keep the substring pass for digit-bearing values and
   bound only alphabetic name values. Any successor needs a glued-identifier test first and a new hold-out version.
   Re-scoring the frozen hold-out after this finding would be tuning on it, so it is not done.
2. **MEDIUM: the corpus floor covers only part of `tests/trust`.** `protect()` (the `_decide_once` upload path) calls
   neither patched function. Only 13 of the `tests/trust` modules reference `protect_channel`,
   `remove_known_identifiers`, `InputChannel` or `structured=` at all. "0 regressions" is therefore weaker evidence
   than the 14,259 count suggests. The only non-vacuity proof is outside `tests/trust`.

   Also, "upload boundary" in the hold-out section means `protect_channel(..., refuse_ambiguity=True)`, the channel
   protection path. It does not mean `protect()`.
3. **MEDIUM: the floor wording (EV0-I1).** The stricter "any corpus regression" reading was fixed in code
   (`grade.promotable`, `corpus_regressions == 0`) at `fc43878`, before any candidate ran. It was not chosen after C2's
   results were seen. EV0-I1, the mismatch with the plan's "leak regressions", stays open for the owner.
4. **MEDIUM: the leak check is whole-value only.** A surname-only residue would not count as a leak. The reviewer
   checked all 300 letters for every system: the only name-token residue is a legitimate eponym ("Hodgkin lymphoma").
   The partial-word regex misses hyphen adjacency (`X-[NAME]`, disclosed above) and non-ASCII letters.
5. **LOW: over-redaction is only partly guarded.** `excess_placeholders` is reported but not used in the rule. Refused
   cases leave the denominators. Neither matters here: there were 0 refusals, and the review found no gaming.
6. **LOW: the strata favour the candidates by design.** `short_name_in_word` targets C1 and `unlabelled_name` targets
   C2, so their gains there are close to structural. `date_heavy` and `clean_control` do not discriminate. The
   reviewer found no sign of tuning.

**Net EV-0 outcome:**

* **No candidate is adoptable.** C1 meets the rule on the hold-out but leaks glued identifiers. C2 fails the corpus
  floor with 20 silent-loss regressions and adds eponym losses.
* **The baseline stays.** P3E-F1 stays OPEN with its strict xfail.
* **The negative findings are recorded:** G-12 (unlabelled names), date over-redaction as `[DOB]`, and the C1
  glued-identifier leak path.

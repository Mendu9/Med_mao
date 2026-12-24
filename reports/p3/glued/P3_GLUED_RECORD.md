# P3-GLUED: glued caller-named identifier guard, and finding P3-GLUED-F1

**Status:** P3-GLUED-F1 is repaired by R-a at `487567a` (pinned at `53dddf3`). This was authorized by the owner
ruling `OWNER_RULING_P3_GLUED_F1.md`, and the independent re-gate gave **PASS**. The repair is not merged: per the
ruling, nothing merges into `phase/3-integration` before the applicable gate. See "Repair R-a" at the end. The
original finding record follows.

Branch `p3/glued-guard`, from `phase/3-integration` @ `1835b9c`. The guard (`8a7b65f`, `72e789d`) was test-only. The
R-a repair (below) changes one production file, `mao/api/protected_input.py`. No corpus, hold-out or protected test
is changed. Synthetic data only, offline, no provider calls.

## Why

EV-0 review finding 1 (`reports/p3/ev0/EV0_RESULTS.md`): candidate C1 (word-bounded exact pass, the P3E-F1 fix)
leaks identifiers glued to word characters, the frozen hold-out has no glued stratum, and any successor needs a
glued-identifier test first. Nothing in `tests/` covered glued forms before this branch.

## What it adds

`tests/p3_privacy/test_glued_named_identifiers.py`:

* **Guard (passes on baseline).** Caller-named values glued to word characters (`NHS9434765919`, `tel07700900123`,
  `ph07700900123ext`, `idRX12345`, `MrNkemdirim`) are removed with typed placeholders and recorded, so the egress
  assertion flags the original. At the `/chat` upload route they never reach the provider, and the request is not
  refused.
* **Mutation.** With C1 substituted for the whole session, 11 tests fail: 5 removal, 5 recording, 1 route. The 3
  gateway-seam tests pass by design. They build the identifier directly.
* **Additional C1 effect, not in the EV-0 record.** Under C1 the boundary records nothing for a glued form. The egress
  assertion over the same text therefore has nothing to assert.

## Finding P3-GLUED-F1: HIGH, OPEN, strict xfail, not repaired

At **baseline**, a caller-named value split by an invisible or combining character survives removal. This covers a
zero-width space, a soft hyphen, a word joiner and a combining mark. It reaches the provider at the real `/chat` PDF
upload route with HTTP 200.

Reproduction: `Collateral history from Harold Nkem­dirim was unavailable.`, sent with
`patient_fields.patient_name = "Harold Nkemdirim"`. The surname is present in the classification call's payload.

Root cause:

* `remove_known_identifiers` (`mao/trust/inputs/boundary.py`) matches raw text.
* It records an identifier **only when its pass matched**.
* On the upload route, `patient_fields` reach the boundary only through that function, via
  `clinical_agent._protected_report` and `_structured_fields`.
* The only unconditional recorder, `protect()`, is fed by `protect_chat_request` without structured fields.

So a removal miss is also invisible to `leaked_in`. The egress assertion would otherwise see through the character
(`_visible`).

Soft hyphens are common in word-processor PDFs, so this is plausibly reachable with real documents.

Not repaired: this is a privacy-control change and needs its own versioned authority. Under 00_RULES, no privacy
failure is repaired automatically. Candidate repairs, for an owner decision:

* **R-a (recommended, smallest).** Record every identifying `patient_fields` value against the request's protection
  unconditionally, at the boundary entry used by the upload route. The existing `_visible` assertion then refuses
  fail-closed.
  * No de-identified output changes.
  * No corpus changes.
  * Cost: some uploads that leak today are refused instead.
* **R-b.** Additionally match removal on `_visible`-normalised text, so these forms are removed rather than refused.
  This changes de-identified output and needs corpus and hold-out accounting under the Promotion Rule.

Either repair turns the strict xfails into XPASS. The marks must then be removed.

## Verification

Commands ran in this worktree with `MAO_ARTIFACT_CACHE` set to a session scratch directory. No `.env` was used.

* Module on baseline: **24 passed, 5 xfailed (strict)**.
* Adjacent suites, all passing:
  * suites covered: `tests/p3_privacy`, `tests/p3_entry`, `tests/ev0`, `tests/trust`, `tests/trust_handoff_contract`,
    `tests/trust_structured_schema`, `tests/integration/test_groupd_provenance.py` and
    `tests/w8_reproduction/test_execute_wiring.py`;
  * result: **14,506 passed, 1 skipped, 6 xfailed** (5 new, plus P3E-F1).
* `ruff`: clean.
* Full L4 was **not** run, to avoid heavy CPU load while W8 is executing on the same host.

## Independent review of `8a7b65f`

Verdict: **PASS WITH NON-BLOCKERS**. The review used a fresh context against the frozen SHA. It reproduced claims 1-3
independently, including the route leak with `--runxfail`, and confirmed the root cause and that no other path
records `patient_fields` unconditionally.

Findings:

| # | finding | severity | classification | status |
|---|---|---|---|---|
| 1 | P3-GLUED-F1 itself | HIGH | DEFERRED -> versioned privacy-control repair | pre-existing |
| 2 | The route xfail returned early on a non-200 response | LOW | NON_BLOCKING | **fixed** in the follow-up commit: it now asserts only the sink, in both outcomes |
| 3 | The boundary xfail checks the substring `dirim` | LOW | NON_BLOCKING | the route test covers the sink |
| 4 | The mutation covers C1 only | LOW | NON_BLOCKING | by design |
| 5 | The module imports private helpers and fixtures from other test modules | LOW | NON_BLOCKING | — |

## Repair R-a (owner ruling 2026-10-26)

Ruling: `OWNER_RULING_P3_GLUED_F1.md`, reproduced verbatim.

### Code

Only one production file changed: `mao/api/protected_input.py`. The function `register_patient_identifiers` is called
at the end of `protect_chat_request`. Both `/chat` and `/chat/stream` cross that boundary before any egress.

The function registers each identifying `patient_fields` value against the request's `RequestProtection`, whether or
not removal matched it. Every sink goes through `authorise()`: model provider, web search, scholarly API, vector
store, and memory read and write. So a removal miss is now refused fail-closed. The existing `leaked_in`, with its
`_visible` normalisation, sees through the soft hyphen, zero-width space, word joiner and combining mark. That proves
ruling item 4: registration plus the existing matching is sufficient, and no canonicalisation was added.

Removal, the de-identified document, the corpus and the hold-outs are unchanged. No clinical key is registered.

Commits:

| commit | content |
|---|---|
| `6025842` | first rule |
| `8055807` | provenance pin |
| `487567a` | review F1-F3 narrowing |
| `53dddf3` | re-pin, and declaration to the W8 identity check (precedent `1ff0e28`, `16f5d44`) |

What is not registered. Each exclusion was measured as a false-refusal source:

* **A one-word name.** `surname: Parkinson` refused every query about Parkinson disease, and 8 of 10 common-word
  surnames did the same. This is the E1 rule, P3E-R-1. Such a value keeps record-on-match.
* **A one-token value with no digit and no `@`.** These are words, such as `unknown`, `None` and `n/a`.
* **A bool, list or dict.**

Values register under the kind `FIELD_<KEY>`. That kind is never token-wise, so a value is asserted whole. Under the
first rule, review F1 found that `dob: 12 March 1950` armed `March` and `1950` against all outgoing text, and
`phone: 020 7946 1000` armed `1000`.

### Before and after, at the `/chat` provider seam

The harness is `MEASURE_R_A.pytest.txt` and the data is `R_A_MEASUREMENT.json`: 62 synthetic cases. "Before" means
the registration was patched to a no-op.

| rule | answered → answered | leak → refused | leak → leak | new false refusals |
|---|---|---|---|---|
| 1: all identifying values, kind = key (49 cases) | 31 | 7 | 3 | **8** (common-word surnames, query path) |
| 2: multi-word names only (49 cases) | 39 | 7 | 3 | 0 |
| 3: final (62 cases; group H = review F1-F3) | 52 | 7 | 3 | **0** |

**Closed leaks.** These now refuse:

* the NFD-accented name, in the document and in the query;
* a soft-hyphenated name in a real PDF;
* all four obfuscations in the query.

**Refusal surface.** On the query path a refusal is the existing generic HTTP 500 ("could not be completed",
reference id). On the letter-synthesis path it is HTTP 200 with a failure answer. In both, nothing is sent and no
value is logged.

**Clinical facts.** Every answered case carried both checked facts.

### Verification

* **Tests.** `tests/p3_privacy`: 132 cases in the R-a module plus the guard module, run together with the provenance
  guard and the W8 wiring check: **172 passed, 8 xfailed**.
* **Revert.** With `register_patient_identifiers` replaced by a no-op, **49 fail**. The independent reviewer
  reproduced 49.
* **Wide regression at `53dddf3`.** Across `p3_privacy`, `p3_entry`, `ev0`, `trust*`, `api`, `agents`, `guardrails`,
  `integration`, `w8_reproduction` and `egress_registry`:
  * **15,533 passed, 9 xfailed** (8 new plus P3E-F1);
  * **1 failed**: `test_groupd_re1_compat::...re_derive`. It is pre-existing and environmental. `core.autocrlf=true`
    checks the tracked `.jsonl` run files out as CRLF, so their sha256 values differ. It fails identically in the
    untouched `phase/3-integration` checkout.
* **Not run.** The full L4 was not run, because W8 is executing on this host.
* **ruff:** clean.

### Independent privacy/adversarial review

* **Round 1** at `8055807`: **PASS WITH NON-BLOCKERS**. F1 (MEDIUM) was a token-wise false-refusal surface the
  corpus did not cover. F2 and F3 were LOW. All three are fixed in `487567a`.
* **Re-gate** at `53dddf3`: **PASS**.
  * F1 to F3 are closed.
  * The leak direction was re-verified as still refused, across ten obfuscated value shapes and every sink.
  * Two new LOW findings, both NON_BLOCKING:
    * a one-token value containing a digit (`mrn: 2019`) is armed whole, which is the caller's choice;
    * a partial-value leak, such as one 4-digit group of a phone number, is no longer caught token-wise. This is the
      intended F1 trade-off.

### Residuals

| id | status | residual | destination |
|---|---|---|---|
| removal side | OPEN, 4 strict xfails | `protect_channel` still does not REMOVE a split value. It is refused at egress instead. | R-b, which is not authorized |
| P3-GLUED-F1-R1 | OPEN, 2 strict xfails | A PDF font with no glyph substitutes U+25A0 (U+FFFD with other producers), and `_visible` does not strip it, so `Nkem■dirim` leaks. It leaked before too. | Detection-side canonicalisation in the shared gateway; owner decision |
| P3-GLUED-F1-R2 | OPEN, 2 strict xfails | A bare one-word surname, obfuscated and without an honorific, leaks. This is the G-12 / ADV20-5-R5 class. | Owner decision |
| F4 | DEFERRED | A refusal surfaces as a generic 500, or as a 200 with a failure answer, rather than a structured 422 with remediation. | UX / route-contract follow-up |
| F5 | INFO | A refused retrieval sink may degrade to "no results". The provider call is still refused. | Backlog |

**Operational.** Until this branch is gated and merged, R1 and R2 mean the external patient-document path should stay
operationally restricted. That is an operator action, outside this branch.

## Integration gate (owner directive "Phase-3 integration and engineering readiness", 2026-10-26)

The reviewed candidate `6e8e39e` is preserved. One test-only correction made the candidate `7464b44`.

**L4.** The full suite ran at `6e8e39e` in the main checkout, following the established procedure. The offline guard
tripped (exit 3). The new route tests had not opted into `tests/conftest.py` `HERMETIC_MODULES`, so they built the
real query encoder and performed one public DNS lookup. All data was synthetic, and every test still passed.

`7464b44` lists the two modules in `HERMETIC_MODULES`, which is the documented opt-in. It changes no assertion and no
production code. Under the guard:

* `tests/p3_privacy`: 154 passed, 8 xfailed, 0 trips;
* all 62 measurement cases have outcomes identical to the earlier run (`R_A_MEASUREMENT.json`).

**L4 at `7464b44`** (`L4_compare_7464b44.json`): 58,601 passed, 45 skipped, 9 xfailed, 0 failed, 0 removed,
0 trips. Against the `495d7b6` baseline (58,453 / 39 / 1), the differences are all declared:

* the 8 new strict xfails;
* 6 artifact-dependent skips, caused by the scratch artifact cache this run used to stay away from W8's tree.

Those 6 pass at `7464b44` against the real cache, under the guard, with the cache unchanged (541 entries identical
before and after). **Result: 0 regressions.**

**Cross-contract.** Against `1835b9c`, the candidate changes:

* one production file, `mao/api/protected_input.py`;
* two additive guard declarations: the provenance pin `RULING_P3_GLUED_F1` and the W8 identity entry;
* a 2-line hermetic opt-in;
* new tests and reports.

No frozen corpus, hold-out, protected trust, safety or guardrails test, EV-0 harness or fixture is touched.

**Checkout defect, recorded for the owner and not fixed here.** `reports/groupd/re1_compat_validation.json` and
`run_id_map.json` hash the CRLF working copy for 102 of 105 runs; only 3 match the committed LF bytes. So
`test_run_id_map_and_validation_record_re_derive` passes only in a checkout with that machine's line endings, such
as the main checkout. With the committed bytes restored in a worktree (all 1,404 converted files verified
blob-identical), it still fails. Resolving it needs either a re-derived evidence record or a `.gitattributes` /
test-side normalisation decision. The directive forbids changing the test or the registered evidence.

**Open limitations.** These do not change. This repair does **not** make all patient-identifier egress safe, and it
does not authorize clinical-facing use:

* **R1:** a substituted PDF glyph;
* **R2:** a bare one-word surname;
* **F4:** a generic 500 refusal surface;
* **R-b:** removal.

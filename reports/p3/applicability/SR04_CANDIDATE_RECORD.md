# SR-04 candidate: the trust boundary refuses the applicability engine's local-only objects

Status: **CANDIDATE READY (Tier A).** Not integrated. The owner integrates on GO (owner decision OD-5,
2026-12-07). Branch `p3/app-sr04`. It descends from `phase/3-integration` @ `99f8e15` through a `--no-ff` merge of
that head, so the owner can integrate it by fast-forward while the head stays at `99f8e15`.

## Defect

Before this change, `authorise` (`mao/trust/egress/gateway.py`) never inspected the payload's type, and the outbound
classes in `mao/trust/classes.py` type-checked nothing. A `ResearchIntent` or `ApplicabilityAssessment` therefore
reached an `ExternalSafePayload`:

* on every declared (destination, purpose, class) row;
* inside a str, tuple or dict field of `SafeSynthesisContext` or `SafeEvidenceQuery`.

Four strict owner-decision xfails pinned this at `c5f800c`.

## Design: an allowlist, fail-closed

Trust never names what it refuses, and it imports nothing from `mao/applicability`. The marker-protocol alternative
was not taken: it would have required editing the blob-pinned engine, and it would refuse only objects that carry
the marker.

* **Exact types, not `isinstance`.** A `str`, `tuple` or `dict` subclass, or a NamedTuple, can carry arbitrary
  attributes, so a subclass is the smuggling vehicle.
* **`__post_init__` field validation**, re-runnable as `_validate_fields`:
  * `SafeSynthesisContext` and `SafeEvidenceQuery`: each str field is exactly `str`, each tuple field is exactly a
    tuple of exactly `str`, and each map is exactly a dict of `str` to `str`.
  * `SafeSynthesisContext.completeness` is `None` or exactly `CompletenessReport`. The import is deferred, so no
    import-time dependency is added.
  * `PublicEvidence`: every field is exactly `str`.
  * `SafeDerivedText`: `text` is exactly `str`, `origin` is exactly `InputChannel`, and `events` is exactly a tuple.
* **`OUTBOUND_PAYLOAD_TYPES`** names the one payload type each class may carry; `None` (no request data) carries none.
  * `check_outbound_payload` refuses any other type and re-runs the payload's field validation, which catches
    `object.__setattr__` forgery.
  * `check_outbound_evidence` requires exactly a tuple of exactly `PublicEvidence`.
  * `ExternalSafePayload.__post_init__` applies both checks, and also checks its own str fields and its trust class.
* **`authorise`** runs the same checks, plus "every asserted text is a str", after the class admission check and
  before any protection bookkeeping. It converts a `TypeError` into `EgressRefused`.
* **Messages** name a class, a field or a flow, and never a value. Chaining is suppressed (`from None`).
* **No other behaviour changed.** Policy rows, the identifier assertion, logging and the envelope contents are as
  before. A `None` payload, which most sinks use, is unchanged.

## Measurement: legitimate callers

Full L4 at `81e273f`:

* 61,394 passed, 41 skipped, 48 deselected, 5 xfailed, 0 failed.
* Against the `3151d21` L4: 0 removed, 0 regressed, 0 failures.
* The only outcome changes are the four xfails, which now pass.
* 223 tests were added: `tests.p3_privacy` 221 and `tests.reports` 2.
* The 4 guard trips are pre-existing and identical at `6634f8e`, `c5f800c` and `3151d21` (SR-03, P02 scope).
* **No legitimate payload is newly refused.**
  * Production construction sites checked: `compile_evidence_query`, `compile_synthesis_context`,
    `synthesise_clinical`, `complete`, `stream`, `sinks.py`, `PublicEvidence.from_evidence`, the `SafeDerivedText`
    producers.
  * The reviewer independently traced the same sites.

Intermediate L4 at `fedb399`: one regression, `tests/evallab/test_arenas.py::test_stored_datasets_re_derive_from_their_sources`.

* **Cause:** the new test file was placed under `tests/trust/`. That directory is a glob input of the frozen
  `phase1-privacy-corpus@1.1.0`, whose digest moved from `1411bcca…` to `1a99c87…`.
* **Not a behaviour change.**
* **Fix:** the file moved to `tests/p3_privacy/`. The frozen corpus is untouched and re-derives at `81e273f`.

## Tests

* **New:** `tests/p3_privacy/test_outbound_values_are_declared_types.py`, 221 tests. It covers:
  * per-field checks with nested tuples, dict values and keys, str, tuple and dict subclasses, NamedTuples and lists;
  * payload and `PublicEvidence` subclass smuggling;
  * forged payloads at the envelope and at the gateway;
  * every declared row accepting `None` and its declared type, and refusing anything else with a value-free message;
  * an AST check and a fresh-process check that trust loads no `mao.applicability` module.
* **Flipped:** the two strict xfails in `tests/applicability/test_privacy.py` (four cases). Each case passed for the
  allowlist's reason: all rows and constructions were refused by the new checks, and nothing was accepted.
* **Adapted, not weakened:** `TripwireContext` in `tests/applicability/test_medications_never_read.py` arms its wire
  after construction. Construction-time validation is a read by the trust class itself; every read by the engine
  still trips.
* **Guards:**
  * `RULING_P3_SR04` pins `classes.py` and `gateway.py` at `69c3942` and is checked first.
  * `mao/trust/classes.py` is declared to the W8 identity check.

## Independent review

A security/privacy reviewer subagent reviewed `3151d21..fedb399` read-only. It was not the author. Verdict: **READY
WITH NON-BLOCKERS**, with no CRITICAL, HIGH or MEDIUM findings.

| id | severity | finding | classification |
|---|---|---|---|
| SR04-L1 | LOW | `texts` admits a `str` subclass (`isinstance`); texts are only asserted, never carried | NON_BLOCKING |
| SR04-L2 | LOW | `SafeDerivedText.events` is checked only as a tuple, not per `RedactionEvent` | DEFERRED -> trust hardening backlog |
| SR04-L3 | LOW | `CompletenessReport` internals are not deep-validated (a forged report could hold an object) | DEFERRED -> trust hardening backlog |
| SR04-L4 | LOW | a non-iterable `evidence` raises a bare `TypeError` (value-free, fail-closed; as before) | NON_BLOCKING |
| SR04-L5 | LOW | test gap: no str subclass inside a tuple for every class | NON_BLOCKING |
| SR04-L6 | LOW | the foundation-merge guard comment was detached by the insertion | INVALID / ALREADY_FIXED (`78a518b`) |

## Not done

* Integration, which is owner GO.
* Wiring.
* Any F0 or gold change.
* Any change to egress policy rows.
* Any push.

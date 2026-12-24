# P3-GLUED-F1-R2 residual: a soft-hyphenated surname that is also a clinical word (OPEN)

**Status: OPEN, kept and characterised.** Owner ruling "Phase-3 closeout and applicability re-gate" s.3.

* R2 v3 is integrated at `8d3bec4`.
* Its 75-case measurement (0 leaks, 0 new false refusals) is **not** a claim of complete identifier-leakage
  prevention.
* External patient-document processing stays restricted.
* R-b (removal) and date over-redaction (AR-P2-11) are separate, versioned work.

## Exact boundary

Applies to a caller-named **one-word** NAME value, registered for obfuscation-only matching
(`OBFUSCATED_ONLY_<KEY>`).

Measured on the integrated gateway (`phase/3-integration @ 279123b`, synthetic names, `leaked_in`):

| registered name | in `lexicon.NOT_A_NAME` | plain | U+00AD inside | U+200B inside | U+00AD + U+200B |
|---|---|---|---|---|---|
| Parkinson | yes | not flagged | **not flagged** | flagged | flagged |
| Down | yes | not flagged | **not flagged** | flagged | flagged |
| Lewy | yes | not flagged | **not flagged** | flagged | flagged |
| Nkemdirim | no | not flagged | flagged | flagged | flagged |
| Okafor | no | not flagged | flagged | flagged | flagged |

**The residual is exactly this:** an occurrence is not refused when **all** of the following hold:

1. the registered one-word name, casefolded, is in `NOT_A_NAME` (646 clinical and common words);
2. the occurrence's only ignorable character is U+00AD (SOFT HYPHEN);
3. the occurrence is outside masked evidence.

Everything else is still refused:

* any other ignorable character (zero-width, joiner, combining mark, filler, substitution glyph);
* a soft hyphen combined with any of those;
* a soft hyphen in any name that is not in `NOT_A_NAME`.

## Classification

* **Class:** P3E-R-1 (a surname that is also a clinical or common word). It is the same class as the plain occurrence,
  which is never asserted by design.
* **Marginal exposure: none beyond P3E-R-1.**
  * A soft hyphen has no advance width, so a reader recovers exactly the plain word.
  * The plain word is already passed, so the plain spelling reveals the same thing.
* **Why not refused:** refusing it would bring back the rejected false refusal, where hyphenated clinical text such as
  "Park-inson's disease" from PDF or web extraction is refused.
* **Severity:** inherits P3E-R-1, which is accepted and restricted. No new severity.

## Bounded correction: none proposed

Neither candidate meets both the privacy floor and the clinical-preservation floor:

* **Flag every soft hyphen in a `NOT_A_NAME` name:** this breaks preservation. The Parkinson false refusal returns,
  which the owner has already rejected.
* **Flag a soft hyphen only outside a known clinical phrase:** this needs contextual disambiguation of names, which
  is the R-b / G-12 problem, not a bounded correction.

Closing the residual therefore depends on the same work that closes P3E-R-1. No floor is weakened, and none is
changed.

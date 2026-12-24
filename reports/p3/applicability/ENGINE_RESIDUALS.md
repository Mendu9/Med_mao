# MAO-P3-APPLICABILITY@0.2.0 engine: recorded residuals

Engine: `mao/applicability/` as integrated into `phase/3-integration` at `c5f800c` (owner decision OD-5,
2026-12-07). Both residuals below are **recorded, not fixed**. Fixing either changes F0 or the NAME grammar, so it
would change the rule that the frozen gold `ev3-applicability@0.2.0` (sha256 `3553dc77…83e4`) pins. That needs a
contract erratum and a governed gold successor, not an engine patch. The engine is unwired (contract s.12), so
neither residual is reachable from a request path today.

## SR-10: F0 keeps format characters and homoglyphs on the case side (MEDIUM)

* **What:** F0 is `N(x) = " ".join(NFC(casefold(NFC(x))).split())` (contract s.4). It does not remove Unicode format
  characters (general category Cf, such as U+200B ZERO WIDTH SPACE or U+00AD SOFT HYPHEN). It does not fold
  confusables either: Cyrillic U+0435 stays distinct from Latin `e`.
* **Effect:** case allergies go through `normalised_set` and are never NAME-checked. So a recorded allergy written
  `peni​cillin`, or `pеnicillin`, is not N-equal to an intent `penicillin`. The s.10 recorded-allergy
  rule (`RC_INTENT_MATCHES_RECORDED_ALLERGY`, which withholds a positive rating) does not fire.
* **Verified** on the integrated engine (2026-12-07):
  * `N("peni​cillin") == N("penicillin")` is `False`;
  * `N("pеnicillin") == N("penicillin")` is `False`;
  * on the intent side, `is_name(N("peni​cillin"))` is `False` (refused), but the Cyrillic form `is_name`
    is `True`.
* **Direction of failure:** unsafe-quiet. A precaution is lost, not a false alarm raised. The exact-match scope of the
  allergy check is already a s.16 limitation ("non-exact allergy forms are not checked"). Invisible and confusable
  characters are a sharper case of it that s.16 does not name.
* **Proposal:** list this explicitly as a contract s.16 limitation in a future contract erratum. Any fix, such as
  stripping Cf or applying a confusable skeleton on both sides before comparison, changes F0 for every field. It
  therefore needs a successor contract and a re-frozen gold, re-derived and independently reviewed.
* **Before any wiring:** the identifier boundary required by s.12 (`protect_channel` on `STRUCTURED_FIELDS`) applies
  to the intent only. Wiring should not rely on it to clean case allergies.

## SR-18: the NAME grammar rejects non-composing combining marks (LOW)

* **What:** a WORD is `letter ( letter | digit | "_" | "-" | "'" )*` over general category L* (contract s.4). A
  combining mark (Mn or Mc) that NFC cannot compose into its base stays a separate code point that is not a letter.
  The WORD is then refused.
* **Verified** (2026-12-07):
  * `is_name(N("áspirin"))` is `True`, because NFC composes it to `á`;
  * `is_name(N("q́uinine"))` is `False`;
  * the Devanagari `क` + vowel sign `ि` (U+093F, category Mc) is `False`.
* **Effect:** fail-closed. An intent or profile intervention in many non-Latin scripts, or with a decomposed
  diacritic that has no precomposed form, is a typed error (`INTENT_NOT_A_NAME`,
  `PROFILE_INTERVENTION_NOT_A_NAME`). It is never misread. The grammar is Latin-centric.
* **Related pin note:** the engine's guard pins in `tests/integration/test_groupd_provenance.py`
  (`RULING_P3_APPLICABILITY_020`) name branch commits (`1cecc37`, `ab6c6d9`, `b361a1f`). The engine must reach the
  integration branch by fast-forward or `--no-ff` merge, never by squash or rebase, or the pinned commits disappear.
* **Proposal:** record it beside SR-10 in the same future erratum, as a s.16 limitation ("WORD letters are general
  category L*; combining marks that do not compose under NFC are refused"). Widening the grammar to admit M* changes
  the NAME rule and the probes that pin it, so it needs a successor.

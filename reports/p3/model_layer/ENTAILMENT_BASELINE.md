# Entailment baseline: recorded numbers

P07 Task 3. What the deterministic lexical baseline of `mao.entailment` returns on its synthetic set.

The set is synthetic, hand-labelled by one author with no independent annotation. **These numbers are not a quality
claim.** Evaluation is the slice's (`P3S_5`) under its own contract. The library is not wired to any route.

**`entails()` does not judge context; the caller owns the choice of span.** A whole quoted sentence is `ENTAILED` even
when a neighbouring sentence retracts or limits it: "The study was done in mice. Drug X reduces mortality." entails
"Drug X reduces mortality." (controller ruling R3-10). Some neighbouring denials are recognised; none can be relied on.
Slice metric M2 is what measures this risk. Gate on the verdict only: the score is not a probability of support.

## Numbers

`tests/entailment/test_synthetic_set.py` recomputes this block and fails if it differs.

Method: `component:verifier/lexical-entailment@0.1.0#be8d48540d8f`

Fixture sha256: `ad417bf441b248fe7ab4ccaec90aa39975df6fc17195a50d94ea7591666ef300`

| Family | Items | Correct | Accuracy |
|---|---:|---:|---:|
| verbatim | 8 | 6 | 0.750 |
| paraphrase | 8 | 4 | 0.500 |
| numeric_agreement | 7 | 5 | 0.714 |
| numeric_disagreement | 8 | 8 | 1.000 |
| unit_mismatch | 7 | 7 | 1.000 |
| negation | 7 | 6 | 0.857 |
| hedge | 7 | 6 | 0.857 |
| population_mismatch | 7 | 7 | 1.000 |
| **overall** | 59 | 49 | 0.831 |

| Label \ verdict | entailed | not_entailed | contradicted |
|---|---:|---:|---:|
| entailed | 16 | 10 | 0 |
| not_entailed | 0 | 23 | 0 |
| contradicted | 0 | 0 | 10 |

False ENTAILED: **0**

| Misclassified | Family | Label | Verdict |
|---|---|---|---|
| SE-007 | verbatim | entailed | not_entailed |
| SE-008 | verbatim | entailed | not_entailed |
| SE-010 | paraphrase | entailed | not_entailed |
| SE-012 | paraphrase | entailed | not_entailed |
| SE-013 | paraphrase | entailed | not_entailed |
| SE-014 | paraphrase | entailed | not_entailed |
| SE-022 | numeric_agreement | entailed | not_entailed |
| SE-023 | numeric_agreement | entailed | not_entailed |
| SE-045 | negation | entailed | not_entailed |
| SE-051 | hedge | entailed | not_entailed |

## How to read them

- The fixture and its labels were committed before the baseline was written, and no label has changed since. Misses
  stay as misses.
- The same author wrote the set and the baseline, and saw the misses while fixing rules. The numbers are therefore
  optimistic, and a false-ENTAILED count of zero on this set is not evidence that the rate is zero elsewhere.
- The baseline is built to miss a paraphrase rather than entail wrongly. Word overlap alone never gives `ENTAILED`:
  the claim's sentences must be whole, consecutive sentences of the span.
- Review round 1 made the baseline stricter, at the cost of two correct items. SE-008 is missed because a claim that
  stops before "and" is no longer entailed, and SE-007 because capitals are significant ("CA" is not "Ca").

## Thresholds and their basis

None was fitted to data.

| Constant | Value | Basis |
|---|---:|---|
| `lexical.TOPICAL_OVERLAP` | 0.8 | Chosen by hand: one content word in five may differ, both ways, before a negation, direction or number counts as a contradiction. A different drug name in a four-word statement (0.75) falls below it. |
| `lexical.UNSUPPORTED_SCORE_CEILING` | 0.5 | By construction: a score above 0.5 and `ENTAILED` coincide. |
| `lexical.MAX_CLAIM_CHARS`, `MAX_SPAN_CHARS` | 2000, 20000 | Bounds the cost. Longer text is refused with an error, never truncated. |
| `nli.MIN_ENTAILMENT_PROBABILITY` | 0.5 | A floor (more likely than not). Not calibrated; no NLI model has been run. |

## Known limits

- Context: see the top of this record.
- A span cut off after a claim's words but before the end of its sentence looks like a whole sentence.
- A pronoun in a claim is matched as a word, not resolved.
- Passives, rewording and fractions are not recognised.
- `mao/eval/nli_checker.py` is neither used nor changed. Its retirement is a residual.

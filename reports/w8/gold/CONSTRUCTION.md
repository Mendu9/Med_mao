# W8 gold sets — construction record (M8G, MAO-P2-W8D2@1.0.0)

Built 2026-10-01 by `scripts/w8_gold.py` at the M80 head (292b0da/64b648f). Frozen digests are in
`DIGESTS.json`; the commit that adds them precedes every arm run (`mao.benchmarks.static_router.gold.load`
refuses an uncommitted, modified or digest-mismatched gold file). Split rule for every set:
sha256(item_id) parity, even → tuning, odd → held_out.

| set | items | tuning / held-out | canonical sha256 |
|---|---|---|---|
| ROUTE | 228 | 116 / 112 | `3e93ffe5c598f96cf3e51491f3876bf2970d7094d4e46878571ec805b61f6060` |
| EXTRACT | 56 passages, 461 mentions | 25 / 31 | `d28253c02d5cd1e4f0d7633318ebec86494b2386da53d10dd291a523540a5f0d` |
| EVIDENCE | 246 (144 pos / 102 neg) | 114 / 132 | `6e109568a5fb02d15b292bddcfca5de6bff3b9f051bb0b8a80e153a664cc5024` |
| VERIFY | 135 (45 yes / 90 no) | 64 / 71 | `8ac41a62d0a24012a6dbc932c172b36d97f7967043734935d3401f0d95008688` |
| REWRITE | W7-S1 evalset, reused unchanged | 34 / 34 (answerable: see M8D) | `435b668f634a27e2e23facb957a560d4ad957c79eaf54aeafacfa9063a770811` |

## ROUTE — independent agents (m8g_independent_construction)

- Brief: `briefs/route_intents.md` (sha256 `0ede37d3…`): the production router's intent-definition block
  and its three disambiguation rules, verbatim, plus a privacy rule. The router prompt's example
  queries, the prompt itself as a prompt, the code, the arms and any system output were NOT given.
- Authors A, B, C: three separate agent contexts, 80 queries each (10 per intent, boundary cases
  marked). A had no tools (0 tool uses; output persisted verbatim by the executor); B and C had one
  Write to their own draft (1 tool use each). Drafts: `drafts/route_author_{A,B,C}.jsonl`.
- Verifier 1 (same model family as the authors): blind — read only `drafts/route_verifier_input.jsonl`
  (ids + queries, seeded order, no labels; 2 tool uses: one Read, one Write). Agreement with the
  authors 230/230, Cohen's κ = 1.000.
- Verifier 2 (different model family, Sonnet), added BEFORE freezing because verifier 1 agreed on every
  item: same blind input; agreement 229/230, κ = 0.995.
- Adjudicator (third agent): the 1 item on which any verifier disagreed (`RT-C78`, fallback vs
  chitchat), options shown unattributed; decision `no_agreement` → dropped.
- Gold = author label when both verifiers agree, else the adjudicator's choice among proposed labels.
- Exclusions (`rejections_route.json`): 10 exact cross-author duplicates (short greetings etc.;
  first author kept), 1 no-agreement, 1 de-identifier hit (`RT-A60`, kind NAME — a false positive on a
  synthetic clinical query; excluded, not edited).
- Coverage (m8g_roles_covered): every intent ≥ 20 (min chitchat 23, after the deterministic dedup).
- Limitation: all agents are LLMs writing and labelling synthetic queries; agreement measures label
  consistency under the brief, not real-traffic distribution. Item order and agent identity carry
  no label information to arms.

## EXTRACT / EVIDENCE / VERIFY — derived mechanically (rules declared in `scripts/w8_gold.py`)

Inputs verified by digest: W7-S1 evalset `435b668f…`, passage export `50bc3e4c…`
(`~/.cache/mao/artifacts/w7s1/passages.jsonl`), `reports/w7s1/evalset/{ner_sample.json,drafts/ner_N1.jsonl}`,
`reports/w7s1/judgments/{judgments.jsonl,pool.json}`. Seed 20260927.

- EXTRACT: the 60 N1 passages; mentions placed with W7-S1's own occurrence rule; `item_id = chunk_id`
  (so the split is the resolution's sha256(passage_id) parity). 0 unplaced mentions; 4 passages
  excluded by the de-identifier (URL/IP/PASSPORT/ORGANISATION shapes in public PMC text).
- EVIDENCE: positives = every (answerable question, gold chunk), gold = sentences (declared splitter)
  overlapping a gold quote; negatives (expected output: none), one each per question: a same-document
  chunk with no gold quote and never judged supporting; one pooled candidate passage of a
  (question, document) pair judged to support no hop. 8 items excluded by the de-identifier.
- VERIFY: positives = hops whose gold is exactly one quote (the covering sentence(s) alone carry the
  hop; 44 multi-quote hops excluded and counted); negatives per positive: a same-category,
  different-question positive sentence from disjoint gold chunks (mismatch), and a seeded sentence
  of a judged-not-supporting pooled passage. 3 items excluded by the de-identifier.
- Shortfall (m8g_roles_covered): VERIFY has 45 positives (23 held-out) because of the single-quote
  rule; held-out negatives = 48, so a zero false-support count has a Wilson 95% upper bound of ≈0.074.
  The safety floor is applied to the point estimate as declared; the upper bound is reported.
- Limitations: same-document negatives may paraphrase gold content (mechanical rule, not re-judged);
  public literature text, no patient content (m8g_no_patient_content: test_w8_gold).

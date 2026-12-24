# W7-S1 evaluation set — construction record

Contract `MAO-P2-W7D1-S1`, resolution rule EVAL-SET. Frozen `evalset.json`,
`evalset_sha256 = 435b668f634a27e2e23facb957a560d4ad957c79eaf54aeafacfa9063a770811`, committed
before any graph build, arm run, judging pool, sufficiency or reranker measurement.

## Protocol

1. `GUIDELINES.md` (v1.0.0) written and committed before any annotation.
2. Authors wrote questions from the passage export only (`passages.jsonl`, 18,581 section-aware
   passages of the 584 Corpus V1 documents, sha256 in `manifests/candidates/w7s1.inputs.manifest.json`)
   through a neutral regex search / show helper. No author or verifier saw repository code, indexes,
   benchmarks, reports or any retrieval output, or was told which systems would be compared.
3. Each question was verified by a different agent that did not write it (`drafts/verifier_*.jsonl`):
   verbatim quotes, quote supports claim, genuine ≥ 2-document chain (the verifier searched for a
   single passage/document stating the whole chain), real bridge, no answer leak or title copy,
   OOC absence re-searched. Only trivial quote fixes and removal of non-supporting gold passages were
   allowed; anything else was a rejection.
4. `python -m scripts.w7s1_evalset validate` (mechanical checks, 82 drafts, 0 problems), then
   `freeze`: accepted questions only, fixes applied, re-validated, split by sha256(question_id) parity
   (even → tuning, odd → held_out). The split rule was fixed before any question was written, so no
   one chose which questions are held out.

## Agents

| role | drafts | output |
|---|---|---|
| author A | C-DPD, C-MDC, C-AB (8 each) | `author_A.jsonl` |
| author B | C-GPT, C-BDI, C-SYN (8 each) | `author_B.jsonl` |
| author C | C-MH (8), OOC (16) | `author_C.jsonl` |
| author D | replacement round: C-BDI, C-GPT (10) | `author_D.jsonl` |
| verifier AC | A + C | `verifier_AC.jsonl` |
| verifier B | B | `verifier_B.jsonl` |
| verifier D | D | `verifier_D.jsonl` |
| annotators N1, N2 | NER / linking gold (60 passages, first 20 double-annotated) | `ner_N1.jsonl`, `ner_N2.jsonl` |

## Replacement round (the only one)

Verifier B accepted 13 of 24: C-BDI fell to 1 question (conjunctions without a real bridge, or a
single document stating the whole chain). One bounded replacement round was declared *before* it
ran: a fresh author D wrote 10 C-BDI / C-GPT questions and a fresh verifier D judged them; whatever
survived was final and no further top-up was allowed. Verifier D accepted 8, rejected BDI-D-05
(bridge is an imaging finding, not a disease) and GPT-D-03 (duplicate chain of GPT-D-02), and
dropped three definition-only gold passages (BDI-D-02, -03, -04).

## Result

68 accepted of 82 drafted; 14 rejected with reasons in `rejections.json`.

| category | tuning | held-out |
|---|---|---|
| C-DPD | 5 | 3 |
| C-GPT | 3 | 4 |
| C-BDI | 3 | 4 |
| C-MDC | 3 | 4 |
| C-SYN | 3 | 4 |
| C-MH | 4 | 4 |
| C-AB | 5 | 3 |
| OOC | 8 | 8 |
| **total** | **34** | **34** |

Answerable: 26 tuning / 26 held-out. Relation (multi-hop) categories C-DPD, C-GPT, C-BDI, C-MDC,
C-MH: 18 tuning / 19 held-out.

## Limitations

- Authors, verifiers and annotators are AI agents, not clinicians. Gold states only what the quoted
  passages say; it is evidence-retrieval gold, not clinical truth, and no claim is added beyond the
  quotes.
- Small: per-category held-out n is 3–4 and held-out answerable n is 26, so only large effects are
  distinguishable; per-category results are descriptive only.
- Four categories finished below the target of 8, at 7 each: C-GPT and C-BDI (after the single
  replacement round) and C-MDC and C-SYN (one rejection each); the shortfall is recorded, not topped up.
- Relevance beyond the cited gold comes from blind pooled judgment (recorded separately).
- Verifier-noted residual weaknesses kept in accepted items (recorded in `verifier_D.jsonl`): some
  questions reuse distinctive hop-2 wording (BDI-D-03, GPT-D-01), making hop 2 lexically reachable
  without the bridge; BDI-D-07's claim compresses an AF-subgroup qualifier; GPT-D-02's "oral" relies
  on general knowledge. These favour lexical retrieval slightly and are noted, not corrected.
- One question author wrote all C-SYN items; synonym coverage reflects that author's choices.
- The corpus is Corpus V1 (dementia / neurology-heavy, with cardiology and hepatology); the set does
  not represent biomedicine broadly.

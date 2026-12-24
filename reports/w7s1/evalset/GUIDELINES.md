# W7-S1 evaluation set — annotation guidelines (v1.0.0)

Contract `MAO-P2-W7D1-S1`, resolution rule EVAL-SET / NER-GOLD. Written before any annotation.

## Independence

Annotators read ONLY the passage export (`passages.jsonl`: 18,581 section-aware passages of the
584 Corpus V1 documents) and `titles.tsv`, through a neutral text-search helper
(`search.py <regex>` / `show.py <chunk_id>`), plus — for linking only — the pinned PrimeKG
`nodes.tab` and MONDO `mondo.obo`. They must NOT open repository code, indexes, benchmark files,
reports, graphs or any retrieval output. They are told nothing about the systems to be compared.

## Questions (authors)

Each question is a JSON object:

```json
{"question_id": "DPD-A-01", "category": "C-DPD", "question": "...", "answer": "...",
 "hops": [{"hop": 1, "claim": "X acts on pathway Y",
           "gold": [{"chunk_id": "...", "doc_id": "PMC...", "quote": "verbatim sentence(s)"}]},
          {"hop": 2, "claim": "pathway Y is implicated in disease Z", "gold": [...]}],
 "bridge_entity": "Y", "question_entities": ["X", "Z"], "notes": ""}
```

Categories and targets (8 each unless the corpus cannot support it — then fewer, with a note):

| code | shape |
|---|---|
| C-DPD | drug → pathway/mechanism → disease |
| C-GPT | gene → phenotype/disease → therapy |
| C-BDI | biomarker → disease → intervention |
| C-MDC | mechanism → drug → contraindication/adverse effect/caution |
| C-SYN | the question uses a synonym or abbreviation; gold passages state the canonical concept (prefer passages that do not use the question's surface form) |
| C-MH | any genuine two-document chain through a bridge entity |
| C-AB | a single natural clinical/research question answered by one passage (gold = the answer-bearing passage(s)) |
| OOC | a biomedical question in the same broad fields whose answer the corpus does NOT contain; record the searches that establish absence (`absence_search`: regex → hit count, and why any hits do not answer it) |

Rules:
1. Write the question as a clinician or researcher would ask it. Never copy or paraphrase a document
   title; never put the answer in the question.
2. Every hop cites ≥ 1 gold passage with a **verbatim** quote (exact substring of the passage text).
   Cite every passage you find that states the hop's claim (up to 5).
3. Relation categories (C-DPD, C-GPT, C-BDI, C-MDC, C-MH) need ≥ 2 hops and ≥ 2 distinct documents
   across hops, so that no single document answers the question. If one document states the whole
   chain, pick another chain.
4. Claim only what the quoted text states. No outside medical knowledge, no inference beyond the
   quotes. If the quote says "associated with", the claim says "associated with".
5. question_id = `<CODE>-<author letter>-<nn>`.

## Verification (verifier)

For every question: each quote is an exact substring of its passage; the quote supports the hop's
claim; the chain genuinely needs ≥ 2 documents (search for a single passage stating the full chain);
the question does not leak the answer or copy a title; OOC answers are genuinely absent (re-run the
searches, add your own). Output `{"question_id", "verdict": "accept"|"reject", "reasons", "fixes"}`.
Minor fixes (a typo in a quote) may be corrected and recorded; anything else is rejected.

## NER / linking gold (annotators N1, N2)

For each assigned passage, list every mention of: DISEASE, CHEMICAL/DRUG, GENE/PROTEIN, PHENOTYPE
(signs, symptoms, clinical findings), PATHWAY/BIOLOGICAL_PROCESS. Record `{"chunk_id", "text" (exact
surface), "occurrence" (1-based count of that exact surface in the passage), "type", "link"}` where
`link` is a PrimeKG `node_type:node_id` or a `MONDO:nnnnnnn` id, `"NIL"` if no entry exists, or
`"AMBIGUOUS"` if several entries fit and the passage does not decide. Mark maximal meaningful spans
("amyloid beta", not "amyloid"; "Parkinson's disease", not "Parkinson's"). Do not annotate generic
words (disease, drug, patients, treatment).

## Limitations recorded up front

Authors, verifier and annotators are AI agents, not clinicians. The set is small (≈72 questions;
held-out ≈ half), so only large effects are distinguishable. Relevance beyond the cited gold comes
from blind pooled judgment. It measures evidence retrieval, not clinical correctness of answers.

# W9 evaluation set (w9-evalset@1.0.0) — annotation guidelines (v1.0.0)

Contract `MAO-P2-W9D3@1.0.0`, resolution `evaluation_set` (same protocol as W7-S1 EVAL-SET, larger and
aimed at the W9 residuals). Written and committed before any annotation.

## Independence

Authors and verifiers read ONLY the passage export (`passages.jsonl`: 18,581 section-aware passages of
the 584 Corpus V1 documents, sha256 `50bc3e4c406b744b61fd1f199b82df177fc74a8be951531177f81b6d384ceae0`)
and `titles.tsv` (sha256 `34895763...`), through the neutral helpers in the annotation sandbox:

- `python search.py "<regex>" [--max N] [--doc DOC_ID] [--count]` — case-insensitive regex search;
- `python show.py <chunk_id> ...` — full passage text; `show.py --doc <DOC_ID>` — passages of a document;
  `show.py --slice <k>` — documents of seed slice k (k = sha256(doc_id) mod 8);
- `python check.py out/<file>.jsonl` — mechanical self-check (quotes exact, documents distinct).

They must NOT open repository code, indexes, benchmarks, reports, graphs, earlier evaluation sets or
any retrieval output, and are told nothing about the systems to be compared. The sandbox lives in the
artifact cache, outside the repository. Independence is enforced by instruction and by the sandbox
location; this is recorded as a limitation (agents technically have a shell).

## Categories, targets and drafting quotas

| code | shape | target (accepted) | drafted |
|---|---|---|---|
| C-AB | single natural clinical/research question answered by one passage | 60 | 66 (3 authors × 22) |
| C-DPD | drug → pathway/mechanism → disease | 10 | 12 |
| C-MDC | mechanism → drug → contraindication / adverse effect / caution | 10 | 12 |
| C-GPT | gene → phenotype/disease → therapy | 10 | 12 |
| C-BDI | biomarker → disease → intervention | 10 | 12 |
| C-MH | any genuine two-document chain through a bridge entity | 20 | 24 (2 authors × 12) |
| C-SYN | question uses a synonym or abbreviation; gold passages state the canonical concept | 40 | 44 (2 authors × 22) |
| OOC | biomedical question in the same broad fields whose answer the corpus does NOT contain | 80 | 88 (4 authors × 22) |

Multi-hop total target 60 (C-DPD/C-MDC/C-GPT/C-BDI/C-MH). Overall target 240, drafted 270.

**Keep rule (declared now).** Every question the verifier accepts and that passes the mechanical checks
is kept, even above target; nobody selects among accepted questions.

**Replacement round (declared now, at most one).** After verification, a category whose accepted
count is below 80 % of its target gets ONE replacement round: a fresh author drafts at most
ceil(1.25 × shortfall) questions and a fresh verifier judges them; whatever survives is final. A
category still short is recorded as a shortfall, not topped up.

**Seed slices.** To spread questions across the corpus, each non-OOC author is assigned seed slices;
the hop-1 gold document (C-AB / C-SYN: the gold document) must come from an assigned slice. Other
hops may use any document.

## Question record

One JSON object per line (UTF-8) in `out/author_<TAG>.jsonl`:

```json
{"question_id": "DPD-M1-01", "category": "C-DPD", "question": "...", "answer": "...",
 "hops": [{"hop": 1, "claim": "X acts on pathway Y",
           "gold": [{"chunk_id": "c2_...", "doc_id": "PMC...", "quote": "verbatim sentence(s)"}]},
          {"hop": 2, "claim": "pathway Y is implicated in disease Z", "gold": [...]}],
 "bridge_entity": "Y", "question_entities": ["X", "Z"], "notes": ""}
```

- `question_id` = `<CODE>-<AUTHOR TAG>-<nn>`, CODE in AB, DPD, MDC, GPT, BDI, MH, SYN, OOC.
- C-SYN adds `"synonym_used": "<surface form in the question>", "canonical_concept": "<form the
  gold passages use>"`; it has >= 1 hop.
- OOC has `"hops": []`, no bridge, and `"absence_search": [{"regex": "...", "hits": n, "why_not_answering": "..."}]`
  (>= 3 searches, including synonyms/abbreviations).

## Rules for authors

1. Write the question as a clinician or researcher would ask it. Never copy or paraphrase a document
   title; never put the answer in the question.
2. Every hop cites >= 1 gold passage with a **verbatim** quote (exact substring of the passage text,
   whole sentence(s)). Cite every passage you find that states the hop's claim (up to 5 per hop).
3. Relation categories (C-DPD, C-MDC, C-GPT, C-BDI, C-MH) need >= 2 hops and >= 2 distinct documents
   across hops, so that no single document answers the question; search for a single passage or
   document stating the whole chain and, if one exists, pick another chain. `bridge_entity` is the
   entity that links hop 1 to hop 2 and must be named in both hops' quotes.
4. Claim only what the quoted text states. No outside medical knowledge, no inference beyond the quotes.
5. C-SYN: prefer gold passages that do NOT contain the question's surface form (`synonym_used`).
6. OOC: the question must be in the corpus's broad fields but not answered anywhere in it; hits that
   mention the topic without answering must be explained.
7. Do not write near-duplicates of your own questions. Run `check.py` on your file before finishing;
   fix every mechanical problem.

## Verification (a different agent)

For every question: each quote is an exact substring of its passage; the quote supports the hop's
claim; a relation chain genuinely needs >= 2 documents (search for a single passage/document stating
the whole chain); the bridge is real; the question does not leak the answer or copy a title; C-SYN uses a
genuine synonym/abbreviation; OOC answers are genuinely absent (re-run the searches, add at least two
of your own). Output one line per question in `out/verifier_<TAG>.jsonl`:

```json
{"question_id": "...", "verdict": "accept" | "reject", "reasons": "...",
 "quote_fixes": [{"chunk_id": "...", "old": "...", "new": "..."}],
 "drop_gold": [{"hop": 1, "chunk_id": "..."}]}
```

Only trivial quote fixes (a typo, a truncated sentence) and dropping a gold passage that does not
support its hop are allowed; anything else is a rejection.

## Mechanical checks at freeze (scripts/w9_evalset.py; declared now)

Quote exactness and document membership; relation categories span >= 2 documents with no document gold
for every hop; question/title content-token Jaccard <= 0.5; content-token Jaccard <= 0.5 with every
W7-S1 question (disjointness; the authors never see the W7-S1 set, the check is applied mechanically);
within the W9 set a pair with Jaccard > 0.5 rejects the lexicographically later question_id; OOC has an
absence search. Split: sha256(question_id) parity within category, even → tuning, odd → held_out.
Frozen: canonical sha256 over sort_keys compact JSON of the body, committed before any arm or signal
is computed.

## Limitations recorded up front

Authors and verifiers are AI agents, not clinicians. Gold states only what the quoted passages say; it
is evidence-retrieval gold, not clinical truth. Relevance beyond the cited gold comes from blind pooled
judgment (recorded separately). The corpus is Corpus V1 (dementia/neurology-heavy with cardiology and
hepatology).

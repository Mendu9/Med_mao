# Architecture

## The public demo

On the public demo (`mao.safety.public_notice.on_public_space()`), no model writes or reviews text; MedCPT only ranks the
PubMed studies. Both chat routes go
through the emergency check and the input boundary, then `mao/public_search/respond.py::answer`. Small talk gets
a fixed reply by rule, and everything else follows this path:

```mermaid
flowchart TD
    Q[Question] --> E{Emergency?}
    E -->|yes| EN[Emergency notice only]
    E -->|no| B[Input boundary: recognised personal details removed]
    B --> R{Asks about someone's dose<br/>or own medicine?}
    R -->|yes| DR[Fixed dosing reply]
    R -->|no| S{In the demo's area?}
    S -->|no| OS[Fixed scope reply]
    S -->|yes| PM[(PubMed: reviews, trials,<br/>guidelines; retracted dropped)]
    S -->|yes| LB[(Qdrant library: 584 articles,<br/>4 of them withheld)]
    PM --> H[Hide every dose amount]
    LB --> H
    H --> RR[MedCPT ranks the studies;<br/>at most 5 above the floors]
    RR --> FEW{Fewer than 3 shown,<br/>and time left?}
    FEW -->|yes| REL[Up to 3 related studies,<br/>under their own heading]
    FEW -->|no| D[Fixed text, record fields and<br/>the authors' own words only]
    REL --> D
```

| step | code |
|---|---|
| emergency check | `mao/safety/emergency.py` |
| dosing and scope rules | `mao/public_search/rules.py` |
| a question that introduces a person | `mao/public_search/introduced.py` |
| PubMed search, type filters, retraction checks | `mao/public_search/pubmed.py` |
| library passages and their closeness floor | `mao/public_search/library.py` |
| dose hiding | `mao/public_search/doses.py` |
| ranking, and the floors for studies and library passages | `mao/public_search/rerank.py`, model pinned in `mao/rag/reranker_registry.py` |
| related studies, when few are found | `mao/public_search/related.py` |
| the stage of an illness, and the groups of people | `mao/public_search/populations.py` |
| the conclusion, who was studied and a limit, picked word for word | `mao/public_search/excerpts.py` |
| the line on a visitor's own symptom | `mao/public_search/own_symptom.py` |
| the reply | `mao/public_search/display.py`, laid out by `app/streamlit_app.py` |
| the steps shown while a search runs | `mao/api/public_search_route.py` |
| the Evaluation & Reliability tab | `app/dashboard/ui.py` |
| saved example searches | `mao/public_search/saved.py`, `mao/data/saved_searches.json` |
| the Medical updates tab, kept apart from the search | `app/medical_updates.py`, `mao/medical_updates.py` |
| the kept file of older updates, written by a GitHub job | `scripts/keep_updates_history.py` |
| start of the page, with limits on what its server takes | `app/serve.py` |
| privacy notice and other fixed page text | `app/public_page.py`, `mao/safety/public_notice.py` |

## The full assistant (local only)

Everything below describes the full assistant. It runs locally, and is not on the public demo.

One Python process can run everything: a Streamlit UI calls a FastAPI service, which runs each question through a
LangGraph graph. Retrieval is a hosted Qdrant index. Language models are hosted on Groq; the embedding and
claim-checking models run locally.

```mermaid
flowchart TD
    Q[Question, history, optional report] --> G[Rate limit and input checks]
    G --> P[Remove personal details<br/>from the question and history]
    P --> GATE{Small talk?}
    GATE -->|no| RT[Recall memory, split, classify, route]
    GATE -->|yes| RISK[Set risk level]
    RT --> RISK
    RISK --> AG[One agent: evidence, clinical report,<br/>summary, critique, tools, small talk]
    AG <-->|evidence, clinical, summary| QD[(Qdrant: 584 articles)]
    QD -.->|unreachable| R2[Refuse: evidence unavailable]
    AG -->|uploaded report with an<br/>ambiguous patient header| R1[Refuse: ask for the fields]
    AG --> V[Check claims against the articles,<br/>then score safety]
    V --> C[Three reviewers]
    C -->|one objects or is unreachable| R3[Withhold the answer]
    C -->|all approve| O[Output checks and disclaimer]
    O -->|claims unsupported or<br/>safety score too low| R3
    O --> A[Answer and sources]
```

Low-risk small talk skips the claim checks and the reviewers. Two advisory steps, before and after the reviewers, record
whether the answer is grounded and complete. They cannot block it.

## Where each step lives

| step | code |
|---|---|
| API, rate limits, streaming | `mao/api/` |
| Removing personal details | `mao/core/deident/`, `mao/trust/inputs/` |
| What may leave the process | `mao/trust/egress/` |
| Graph and routing | `mao/graph.py`, `mao/agents/router.py` |
| Retrieval | `mao/rag/retrieval/`, `manifests/retrieval_package.manifest.json` |
| Claim checks, safety score, reviewers | `mao/safety/verification.py`, `mao/agents/llm_council.py` |
| Final output checks | `mao/guardrails/output_guardrails.py`, `mao/api/finalize.py` |
| Model choice, by role | `mao/providers/registry.py` |
| UI and evaluation dashboard | `app/` |

## Privacy: a list of what may leave

Each approved outside call declares a trust class for what it carries, such as "raw input" or "safe evidence query". A table maps each outside destination
and purpose to the classes it may receive. A pair that is not in the table is refused, and no row may admit raw input or
the protected case; the table is checked when it loads. The Wikipedia tool does not go through the table yet.

The text of an uploaded PDF report never goes to a model. Local code extracts typed fields, and those go out with the
user's question after personal details are removed. If the fields do not carry enough of the case to answer safely, the
request is refused. A report pasted into the chat is treated as ordinary text: personal details are removed, then it is
sent.

As a second wall, each call through the table is compared with the identifiers removed from that same request. A match stops the
call.

## Retrieval: one versioned package

The app loads one retrieval package, `mao-retrieval@1.0.0`, whose manifest fixes the embedding model, the fusion method,
the depth and the index. Each article is one document. Qdrant reads the top 100 of a dense search and a sparse search and
fuses them (distribution-based score fusion). Near-duplicates are dropped and up to ten articles are kept. A question with several parts is searched part by part. The package
has no re-ranker and no graph, because neither earned its place in evaluation.

An outage and "nothing found" are kept apart. Transient errors are retried within a time limit; after that the user is
told the evidence service is unavailable, and nothing is generated. One place decides which source serves a request
(`mao/rag/retrieval/serving.py`). It tries the cloud index first. When that fails, it tries a verified local copy of the
index (`mao/rag/retrieval/replica.py`), but only if one is set up with `MAO_RETRIEVAL_REPLICA_IMAGE_PATH`. A copy that
fails to stage or verify is switched off until the process restarts. When neither can serve, the evidence, clinical and
summary routes give a fixed refusal written by code (`mao/agents/evidence_refusal.py`). Nothing else is searched and no
model is called. The public demo has no local copy.

## Writing and review

For evidence questions, one evidence bundle is built per request (`mao/rag/evidence_bundle.py`). It holds short
passages picked from the retrieved articles: sentence-aligned windows, scored by word overlap with the question, with no
model call. It takes up to 3,000 characters from the articles, at most 1,500 from any one, plus up to 700 characters of
one PubMed and one web result, labelled external. The writer, the claim check and the reviewers are all sent this same
text. Other agents use less or none of the article set.

The answer then passes four checks:

| check | done by | blocks when |
|---|---|---|
| Do the articles support the claims? | a local natural-language-inference model: up to ten sentences of the answer against the evidence bundle | never in this release: the result is recorded only, a project decision, because in testing the check withheld most correct answers. Switched back on, it would block above 70% of claims unsupported |
| Safety score | a hosted model | the score is under 5 of 10, or the model cannot be reached or gives no readable score |
| Accuracy, unsupported claims, safety | the same hosted model, prompted three ways | any review does not say "pass", or cannot run |
| Disclaimer | code | never: it restores a missing disclaimer on high-risk answers |

The first check and two of the three reviews need retrieved articles. Summaries, critiques and tool answers get only the
safety score and the safety review.

A review that cannot run withholds the answer, and the answer says it could not be checked, not that it was unsafe
(`mao/agents/llm_council.py`). The thresholds are in `mao/safety/policy.py`.
By default every review runs on the safety-review model. `MAO_REVIEW_MODELS=public-demo` moves them to smaller models,
a project decision that is not a validation. It is refused anywhere but a hosted Space
(`mao/providers/registry.py`). The public demo calls no model, so it uses neither.

A streamed answer is sent after these checks, not while it is being written.

## Models

Code asks for a role, not a model name; `mao/providers/registry.py` maps one to the other.

| role | model |
|---|---|
| Routing, extraction | `qwen/qwen3.8-27b` |
| Writing | `openai/gpt-oss-120b` |
| Safety review | `openai/gpt-oss-safeguard-20b`, falling back to `openai/gpt-oss-120b`, then `qwen/qwen3.8-27b` |
| Embeddings (local) | `NeuML/pubmedbert-base-embeddings` |
| Claim checking (local) | `cross-encoder/nli-deberta-v3-small` |

## Evaluation

Ideas are compared with the current package on held-out questions, and the rule for accepting one is written down before
the result is seen. The dashboard in `app/dashboard/` shows a checked summary of the
results and never recomputes anything.

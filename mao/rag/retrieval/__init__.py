"""Retrieval package — the decomposition of the former `mao/rag/retriever.py`.

One module per retrieval leg so that a wave can own exactly one file:

``dense``     the vector-store leg and its client singletons
``sparse``    the BM25 leg, its on-disk corpus and its lock discipline
``fusion``    combining, ranking and dedupe
``graph``     the ontology + graph leg (query expansion, entity search)
``pipeline``  orchestration only — step sequencing and cache keys

`mao.rag.retriever` survives as a re-export facade for existing importers.
Submodules are NOT imported here: `mao.rag.contracts` is required to stay
cheap to import, and eagerly pulling `pipeline` in would drag the reranker
and the embedder behind any `mao.rag.retrieval` reference.
"""

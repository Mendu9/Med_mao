"""W9 GraphRAG rebuild (R_GRAPH, MAO-P2-W9D3@1.0.0): one bounded rebuild of the W7-S1 graph candidate.

Off the request path (tests/evallab/test_off_request_path.py): build-time and evaluation code only.
Changes against ``mao.rag.graph_w7s1`` (whose lexicon, dictionary matcher and expansion it REUSES):

* extraction: document-local abbreviation resolution; undefined short acronyms, generic surfaces and
  non-human-animal disease terms are refused; all-caps source surfaces match case-sensitively;
* linking: deterministic context disambiguation (an ambiguous surface resolves to the one candidate the
  same document links unambiguously elsewhere);
* relations: an edge needs a trigger word between two linked mentions of one body sentence (not methods,
  not a table row, not an abbreviation list), within a bounded token gap - relation-typed, not co-mention.
"""

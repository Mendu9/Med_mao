"""Corpus V1 construction: provenance-verified document artifacts.

This package owns the *document-level* corpus. Chunking, embedding and index
construction are downstream and deliberately not represented here — Phase 2
benchmarks chunking on Corpus V1 rather than inheriting the legacy layout.

:mod:`mao.corpus.source` reads that corpus through its pin — an immutable
revision plus a SHA-256 per file — and is the production consumer of
:mod:`mao.artifacts`. It is build-time only: R-18 keeps materialization on an
explicit build path, so no query path imports it.
"""

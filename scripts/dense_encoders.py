"""Dense encoders for the registered embedding specs (Wave 5 B1, candidate tooling).

Moved verbatim out of ``mao/rag/embedding_registry.py`` so that ``torch`` is not
named on the serving surface (``requirements-optional.txt``: naming torch under
``mao/`` would put it in ``requirements.txt`` and could change the deployed
wheel). The registry keeps the pins, specs and weight verification; this module
builds the encoders the benchmark and probe scripts use. Byte-identical
numerics: the code below is unchanged.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mao.rag.embedding_registry import (
    LOADER_SENTENCE_TRANSFORMERS,
    EmbeddingRegistryError,
    EmbeddingSpec,
    Encoder,
    FileResolver,
    get_spec,
    hub_cache_resolver,
    verified_snapshot,
)


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    rows = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise EmbeddingRegistryError("an encoder produced a zero or non-finite vector")
    return np.ascontiguousarray(rows / norms, dtype=np.float32)


class _SentenceTransformerEncoder:
    def __init__(self, spec: EmbeddingSpec, snapshot: Path) -> None:
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self._model = SentenceTransformer(str(snapshot), device="cpu")
        self._model.max_seq_length = spec.max_seq_length
        pooling = self._pooling_mode(snapshot)
        if pooling != spec.pooling:
            raise EmbeddingRegistryError(
                f"{spec.spec_id}: the snapshot pools by {pooling!r}, the registry declares {spec.pooling!r}"
            )

    @staticmethod
    def _pooling_mode(snapshot: Path) -> str:
        config = json.loads((snapshot / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
        if config.get("pooling_mode_cls_token"):
            return "cls"
        if config.get("pooling_mode_mean_tokens"):
            return "mean"
        return "other"

    def _encode(self, texts: Sequence[str], template: str, batch_size: int) -> np.ndarray:
        formatted = [template.format(text=text) for text in texts]
        return _unit_rows(self._model.encode(formatted, batch_size=batch_size, convert_to_numpy=True))

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return self._encode(texts, self.spec.document_format, batch_size)

    def encode_queries(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return self._encode(texts, self.spec.query_format, batch_size)

    def count_document_tokens(self, texts: Sequence[str]) -> list[int]:
        tokenizer = self._model.tokenizer
        return [len(tokenizer.tokenize(self.spec.document_format.format(text=t))) + 2 for t in texts]


class _ClsTransformersEncoder:
    """A BERT tower pooled by its [CLS] state (MedCPT's published usage)."""

    def __init__(self, spec: EmbeddingSpec, document_snapshot: Path, query_snapshot: Path) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.spec = spec
        self._towers = {
            "document": (AutoTokenizer.from_pretrained(str(document_snapshot)),
                         AutoModel.from_pretrained(str(document_snapshot)).eval()),
            "query": (AutoTokenizer.from_pretrained(str(query_snapshot)),
                      AutoModel.from_pretrained(str(query_snapshot)).eval()),
        }

    def _encode(self, texts: Sequence[str], tower: str, template: str, batch_size: int) -> np.ndarray:
        import torch

        tokenizer, model = self._towers[tower]
        formatted = [template.format(text=text) for text in texts]
        # Longest first, as sentence-transformers does, so a batch pads to similar lengths;
        # the order is a pure function of the inputs, so the output is deterministic.
        lengths = [len(tokenizer.tokenize(text)) for text in formatted]
        order = sorted(range(len(formatted)), key=lambda i: (-lengths[i], i))
        out = np.empty((len(formatted), self.spec.dimension), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                encoded = tokenizer(
                    [formatted[i] for i in batch],
                    truncation=True,
                    padding=True,
                    max_length=self.spec.max_seq_length,
                    return_tensors="pt",
                )
                cls = model(**encoded).last_hidden_state[:, 0, :]
                out[batch] = cls.float().numpy()
        return _unit_rows(out)

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return self._encode(texts, "document", self.spec.document_format, batch_size)

    def encode_queries(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return self._encode(texts, "query", self.spec.query_format, batch_size)

    def count_document_tokens(self, texts: Sequence[str]) -> list[int]:
        tokenizer = self._towers["document"][0]
        return [len(tokenizer.tokenize(self.spec.document_format.format(text=t))) + 2 for t in texts]


def load_encoder(spec_id: str, *, resolve: FileResolver = hub_cache_resolver) -> Encoder:
    """Load a registered encoder from its verified local snapshot(s)."""
    spec = get_spec(spec_id)
    document_snapshot = verified_snapshot(spec.document, resolve)
    if spec.loader == LOADER_SENTENCE_TRANSFORMERS:
        if not spec.symmetric:  # pragma: no cover - no such registry entry
            raise EmbeddingRegistryError(f"{spec_id}: the sentence-transformers loader is symmetric only")
        return _SentenceTransformerEncoder(spec, document_snapshot)
    query_snapshot = verified_snapshot(spec.query, resolve)
    return _ClsTransformersEncoder(spec, document_snapshot, query_snapshot)


__all__ = ["load_encoder"]

"""Rerankers for the registered specs (Wave 6 C2, candidate tooling).

Kept under ``scripts/`` so ``torch`` is never named on the serving surface
(``requirements-optional.txt``). Every loader first checks the weight file's bytes
against the registry pin (:func:`mao.rag.reranker_registry.verified_reranker_snapshot`)
and loads from that local snapshot - never by name, never by download.

Every reranker returns scores on the ``cross_encoder`` scale (0..1): FlagReranker
with ``normalize=True`` applies a sigmoid to its single logit, and the
sequence-classification loader does the same, so the transform is identical.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from mao.rag.embedding_registry import resolver_at
from mao.rag.reranker_registry import (
    LOADER_FLAG_RERANKER,
    LOADER_SEQUENCE_CLASSIFICATION,
    LOADER_ST_CROSS_ENCODER,
    RerankerSpec,
    get_spec,
    verified_reranker_snapshot,
)

DEFAULT_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


class Reranker(Protocol):
    spec: RerankerSpec

    def score(self, query: str, passages: Sequence[str], *, batch_size: int = 16) -> list[float]: ...


class _FlagReranker:
    def __init__(self, spec: RerankerSpec, snapshot: Path) -> None:
        from FlagEmbedding import FlagReranker

        self.spec = spec
        self._model = FlagReranker(str(snapshot), use_fp16=True, devices=["cpu"])

    def score(self, query: str, passages: Sequence[str], *, batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        raw = self._model.compute_score([[query, p] for p in passages], normalize=True, batch_size=batch_size,
                                        max_length=self.spec.max_length)
        return [float(raw)] if isinstance(raw, (int, float)) else [float(x) for x in raw]


class _SequenceClassificationReranker:
    """A BERT cross-encoder with one logit, sigmoid-normalised (the card's usage, bounded to 0..1)."""

    def __init__(self, spec: RerankerSpec, snapshot: Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.spec = spec
        self._tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
        self._model = AutoModelForSequenceClassification.from_pretrained(str(snapshot)).eval()
        if self._model.config.num_labels != 1:
            raise ValueError(f"{spec.spec_id}: expected one logit, the model has {self._model.config.num_labels}")

    def score(self, query: str, passages: Sequence[str], *, batch_size: int = 16) -> list[float]:
        import torch

        out: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(passages), batch_size):
                batch = list(passages[start:start + batch_size])
                encoded = self._tokenizer([query] * len(batch), batch, truncation="only_second", padding=True,
                                          max_length=self.spec.max_length, return_tensors="pt")
                logits = self._model(**encoded).logits[:, 0]
                # float64: a float32 sigmoid rounds logits above ~17 to exactly 1.0, and MedCPT's
                # logits reach that range, which would turn distinct scores into ties.
                out.extend(float(x) for x in torch.sigmoid(logits.double()))
        return out


class _StCrossEncoderReranker:
    """A sentence-transformers CrossEncoder pipeline with one raw logit, sigmoid-normalised in float64.

    The pinned snapshot's tokenizer_config names ``TokenizersBackend`` (transformers v5); the
    installed transformers cannot build it, so the SAME ``tokenizer.json`` is read through
    ``PreTrainedTokenizerFast`` with the special tokens and input names that config declares.
    """

    def __init__(self, spec: RerankerSpec, snapshot: Path) -> None:
        import sentence_transformers.base.modules.transformer as st_transformer
        from sentence_transformers import CrossEncoder
        from transformers import PreTrainedTokenizerFast

        def tokenizer(*_args: object, **_kwargs: object) -> PreTrainedTokenizerFast:
            return PreTrainedTokenizerFast(
                tokenizer_file=str(snapshot / "tokenizer.json"), cls_token="[CLS]", sep_token="[SEP]",
                pad_token="[PAD]", unk_token="[UNK]", mask_token="[MASK]", model_max_length=spec.max_length,
                model_input_names=["input_ids", "attention_mask"],
            )

        self.spec = spec
        original = st_transformer.AutoProcessor.from_pretrained
        st_transformer.AutoProcessor.from_pretrained = tokenizer  # type: ignore[method-assign]
        try:
            self._model = CrossEncoder(str(snapshot), device="cpu", local_files_only=True)
        finally:
            st_transformer.AutoProcessor.from_pretrained = original  # type: ignore[method-assign]
        self._model.max_length = spec.max_length

    def score(self, query: str, passages: Sequence[str], *, batch_size: int = 16) -> list[float]:
        import numpy as np

        if not passages:
            return []
        logits = np.asarray(self._model.predict([(query, p) for p in passages], batch_size=batch_size,
                                                show_progress_bar=False), dtype=np.float64)
        return [float(x) for x in 1.0 / (1.0 + np.exp(-logits))]


def load_reranker(spec_id: str, *, hf_cache: Path = DEFAULT_HF_CACHE) -> Reranker:
    """Load a registered reranker from its byte-verified local snapshot."""
    spec = get_spec(spec_id)
    snapshot = verified_reranker_snapshot(spec, resolver_at(hf_cache))
    if spec.loader == LOADER_FLAG_RERANKER:
        return _FlagReranker(spec, snapshot)
    if spec.loader == LOADER_SEQUENCE_CLASSIFICATION:
        return _SequenceClassificationReranker(spec, snapshot)
    if spec.loader == LOADER_ST_CROSS_ENCODER:
        return _StCrossEncoderReranker(spec, snapshot)
    raise ValueError(f"{spec_id}: no loader for {spec.loader!r}")  # pragma: no cover - registry validates


__all__ = ["Reranker", "load_reranker"]

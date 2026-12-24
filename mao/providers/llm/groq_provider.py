"""Groq implementation of the ChatProvider interface.

Wraps the existing `mao.core.llm` helpers so the retry, usage-tracking, and
tracing behaviour the system already relies on is preserved unchanged.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from mao.providers.llm.base import ProviderResponse
from mao.providers.serving import ServingMetadata


class GroqTextStream:
    """Answer deltas, plus who served them once the first chunk has arrived."""

    def __init__(self, *, model_id: str, messages: list[dict], temperature: float, max_tokens: int) -> None:
        from mao.core.llm import chat_stream

        self.serving: ServingMetadata | None = None
        self._model_id = model_id
        self._deltas = chat_stream(
            messages,
            model=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
            on_first_chunk=self._observe,
        )

    def _observe(self, chunk: Any) -> None:
        from mao.core.llm import serving_metadata

        self.serving = serving_metadata(chunk, requested_model=self._model_id)

    def __iter__(self) -> GroqTextStream:
        return self

    def __next__(self) -> str:
        return next(self._deltas)

    def close(self) -> None:
        self._deltas.close()


class GroqChatProvider:
    """ChatProvider backed by Groq."""

    name = "groq"

    def complete(
        self,
        *,
        model_id: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResponse:
        from mao.core.llm import chat_with_serving

        text, input_tokens, output_tokens, truncated, serving = chat_with_serving(
            messages=messages,
            model=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return ProviderResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            truncated=truncated,
            serving=serving,
        )

    def stream(
        self,
        *,
        model_id: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        return GroqTextStream(
            model_id=model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

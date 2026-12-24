"""Provider interface for chat completion.

Business logic depends on this Protocol, never on a vendor SDK. Provider
implementations must not own business policy — no routing, no risk decisions,
no prompt selection.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mao.providers.serving import ServingMetadata


class LocalEgressRefused(RuntimeError):
    """A local provider was asked to run where its traffic could leave this machine."""

    # Defined here so the request path can raise it without importing the torch-backed `local_hf`. It keeps that
    # module's qualified name, by which the W8 failure classes recognise it.
    __module__ = "mao.providers.llm.local_hf"


@dataclass(frozen=True)
class ProviderResponse:
    """A raw completion plus the usage a trace needs."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    # The provider stopped because the token ceiling was reached, not because
    # the model finished. On a reasoning model this is how an under-budgeted
    # call presents: a perfectly successful HTTP 200 carrying an empty string.
    truncated: bool = False
    # What the provider said about who served the call. `None`: it said nothing.
    serving: ServingMetadata | None = None


@runtime_checkable
class ChatProvider(Protocol):
    """Minimal chat-completion provider."""

    name: str

    def complete(
        self,
        *,
        model_id: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResponse: ...

    def stream(
        self,
        *,
        model_id: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        """Yield answer deltas as they arrive.

        The iterator may expose a `serving: ServingMetadata | None` attribute
        once it has been read; the gateway records it.

        Declared here so the API layer does not have to import `mao.core.llm`
        to stream. That import was one of three non-agent gateway bypasses the
        architecture review found, and it is the one on the request path.
        """
        ...

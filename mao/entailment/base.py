"""The ``entails`` interface: does an evidence span support a claim?

A verdict is one of exactly three. An entailer that cannot run RAISES :class:`EntailerUnavailable`; being unable to
check is never reported as a verdict. The harmful error is a false ``ENTAILED``.

The evidence span is the premise and the claim is the hypothesis. Both are plain data: there is no instruction channel.
"""
from __future__ import annotations

from enum import Enum
from typing import NamedTuple, Protocol

from mao.observability.run_event import is_ident1


class Verdict(str, Enum):
    ENTAILED = "entailed"
    NOT_ENTAILED = "not_entailed"
    CONTRADICTED = "contradicted"


class EntailmentResult(NamedTuple):
    """Gate on ``verdict`` only.

    ``score`` is in [0, 1] and is NOT a probability that the claim is supported: its meaning belongs to the method
    that produced it, scores of different methods do not compare, and none is calibrated. ``method`` is the IDENT-1
    identity of that method.
    """

    verdict: Verdict
    score: float
    method: str


class EntailerUnavailable(RuntimeError):
    """The entailer cannot run, or cannot judge this pair. Never a verdict."""


class TextTooLong(EntailerUnavailable, ValueError):
    """The claim or the span is longer than the entailer judges. Refused whole, never truncated."""


class Entailer(Protocol):
    @property
    def name(self) -> str:
        """The short selection name, as in ``entails(..., method=name)``."""

    @property
    def method(self) -> str:
        """The IDENT-1 identity reported in every result."""

    def ready(self) -> None:
        """Return if this entailer can run; raise :class:`EntailerUnavailable` if it cannot."""

    def check(self, claim: str, evidence_span: str) -> EntailmentResult: ...


#: The default method: it can be neither replaced nor removed.
BUILT_IN = "lexical"

_ENTAILERS: dict[str, Entailer] = {}


def _is_built_in(entailer: Entailer) -> bool:
    from mao.entailment.lexical import LexicalEntailer

    return type(entailer) is LexicalEntailer


def register(entailer: Entailer) -> None:
    """Make *entailer* selectable by its name. A name already taken is refused, not replaced."""
    if not is_ident1(entailer.method):
        raise ValueError(f"{entailer.name}: {entailer.method!r} is not an IDENT-1 identity")
    if entailer.name == BUILT_IN and not _is_built_in(entailer):
        raise ValueError(f"entailment method {BUILT_IN!r} is built in and cannot be replaced")
    if _ENTAILERS.get(entailer.name, entailer) is not entailer:
        raise ValueError(f"entailment method {entailer.name!r} is already registered")
    _ENTAILERS[entailer.name] = entailer


def unregister(name: str) -> None:
    """Remove a registered entailer; an unknown name is a ``KeyError``, the built-in one a ``ValueError``."""
    if name == BUILT_IN:
        raise ValueError(f"entailment method {BUILT_IN!r} is built in and cannot be removed")
    del _ENTAILERS[name]


def available_methods() -> tuple[str, ...]:
    return tuple(sorted(_ENTAILERS))


def ready(method: str = BUILT_IN) -> None:
    """Raise :class:`EntailerUnavailable` unless *method* can run now; ``KeyError`` if there is no such method."""
    _ENTAILERS[method].ready()


def entails(claim: str, evidence_span: str, *, method: str = BUILT_IN) -> EntailmentResult:
    """Judge whether *evidence_span* supports *claim*; ``KeyError`` if there is no such method.

    It does not judge context: see the package docstring.
    """
    return _ENTAILERS[method].check(claim, evidence_span)


__all__ = ["Entailer", "EntailerUnavailable", "EntailmentResult", "TextTooLong", "Verdict", "available_methods", "entails",
           "ready", "register", "unregister"]

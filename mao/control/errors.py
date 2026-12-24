"""The one exception the control layer raises.

Mirrors :class:`mao.eval.run_record.RunRecordError` and
:class:`mao.rag.contracts.ContractError`: a ``ValueError`` subclass, so a caller
that already treats a malformed contract as bad input keeps doing so, and a
caller that wants to tell a control-layer refusal apart from any other bad value
can.
"""
from __future__ import annotations


class ControlContractError(ValueError):
    """A control contract is malformed, or a caller tried to cross a boundary it may not."""


def require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ControlContractError(f"{name} must be a non-empty string, got {value!r}")
    return value


def require_token(value: object, name: str) -> str:
    """Non-empty text with no whitespace anywhere.

    For identities that are compared exactly (executor, verifier) and for note
    fields: ``" claude"`` and ``"claude"`` would otherwise be two identities that
    read as one, which is how a padded executor id slipped past the self-review
    discount (L3R-2).
    """
    text = require_text(value, name)
    if any(ch.isspace() for ch in text):
        raise ControlContractError(f"{name} must contain no whitespace, got {text!r}")
    return text


__all__ = ["ControlContractError", "require_text", "require_token"]

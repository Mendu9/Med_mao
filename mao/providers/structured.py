"""Schema validation of model replies: a bounded, recorded retry that fails closed.

A reply that does not fit its schema is never repaired, defaulted or half-used. It is asked for again, up to a
fixed bound, and then refused with `StructuredRefused`.

No prompt or reply text is ever carried by a record, a log or an exception from this module. Validation errors from
pydantic quote their input, so none of them is kept: every refusal is raised outside the `except` block that caught
the failure, which leaves `__cause__` and `__context__` empty.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel

from mao.observability.recorder import record_event
from mao.providers import gateway
from mao.providers.registry import ModelRole
from mao.trust.classes import TrustClass
from mao.trust.egress.policy import EgressPurpose

DEFAULT_MAX_ATTEMPTS = 2

# A language tag is read only when a newline follows it: "```stroke```" is the content "stroke", not a tag.
_FENCE = re.compile(r"\A```(?:[A-Za-z0-9_-]*[ \t]*\r?\n)?(.*?)\r?\n?```\Z", re.DOTALL)


class StructuredRefused(RuntimeError):
    """The model never produced a reply that fits the schema. Carries the schema name and counts, never the reply."""


def _unfence(text: str) -> str:
    text = text.strip()
    match = _FENCE.match(text)
    return match.group(1).strip() if match else text


def _payload(schema: type[BaseModel], text: str) -> dict[str, object] | None:
    """The mapping to validate, or None when the reply cannot be one. Never raises."""
    if not text:
        return None
    try:
        value: object = json.loads(text)
    except RecursionError:
        return None  # nesting past the parser's limit is not a reply, and is not a bare scalar either
    except ValueError:
        value = text
    if isinstance(value, dict):
        return value
    required = [name for name, field in schema.model_fields.items() if field.is_required()]
    if len(required) != 1 or isinstance(value, (list, type(None))):
        return None
    return {required[0]: value if isinstance(value, str) else text}


def _parse(schema: type[BaseModel], text: str) -> BaseModel | None:
    payload = _payload(schema, _unfence(text))
    if payload is None:
        return None
    try:
        return schema.model_validate(payload)
    except Exception:  # noqa: BLE001 - pydantic's message quotes the reply, so none of it is kept
        return None


def parse_validated(*, schema: type[BaseModel], text: str) -> BaseModel:
    """*text* as a *schema*, or `StructuredRefused`. Pure: no model call, no record.

    A fenced-code wrapper is stripped and the rest is read as JSON. A plain scalar reply is admitted when the
    schema has exactly one required field, so a one-word label does not need the model to emit JSON.
    """
    parsed = _parse(schema, text)
    if parsed is None:
        raise StructuredRefused(f"a reply did not fit {schema.__name__}") from None
    return parsed


def complete_validated(
    *,
    schema: type[BaseModel],
    role: ModelRole,
    messages: list[dict],
    purpose: EgressPurpose,
    trust_class: TrustClass | None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> BaseModel:
    """Ask the gateway for a *schema* reply, at most *max_attempts* times.

    Each failed attempt but the last is recorded as RE-1 `retry` (F12, the non-deterministic class), and every
    gateway call records `structured_ok`. Egress refusals and provider errors propagate unchanged and are never
    retried: only a reply that does not fit is.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    def fits(reply: str) -> bool:
        return _parse(schema, reply) is not None

    for attempt in range(1, max_attempts + 1):
        completion = gateway.complete(
            role=role, messages=messages, purpose=purpose, trust_class=trust_class,
            temperature=temperature, max_tokens=max_tokens, validate=fits, attempt=attempt,
        )
        parsed = _parse(schema, completion.text)
        if parsed is not None:
            return parsed
        if attempt < max_attempts:
            record_event("retry", {"failure_class": "F12", "attempt": attempt, "target": "structured_output"})
    raise StructuredRefused(f"no reply fit {schema.__name__} in {max_attempts} attempt(s)") from None

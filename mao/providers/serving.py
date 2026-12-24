"""Serving identity: which model actually answered a provider call, as a content-free record.

A role resolves to a model id, but the provider decides what serves it. Each provider attempt therefore
produces one sidecar record naming the requested model, the model the provider reported, its fingerprint and
request id, the timings and the token counts. The RE-1 ``model.called`` event carries the part RE-1 has keys
for; the rest lives here because RE-1 is frozen.

Content rule: :meth:`ServingIdentity.as_record` raises :class:`ServingRefused` unless every string is an RE-1
token or an IDENT-1 identity and looks like no credential. A bad value is refused, never escaped or truncated,
and a refusal message names the field and never the value. Response headers pass an explicit allowlist, and a
credential-style name is refused even if the allowlist is edited to admit it.
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from mao.observability.run_event import is_ident1, is_token

SCHEMA_ID = "mao.providers.serving_identity/0.1.0"

#: The only provider response headers a record may carry. None is secret.
ALLOWED_HEADERS: frozenset[str] = frozenset({
    "x-request-id", "x-groq-region",
    "x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
    "retry-after", "openai-processing-ms", "openai-version",
})
#: Checked after the allowlist, on whole words of the name, so an allowlist edit cannot admit a credential.
DENIED_HEADER_WORDS: frozenset[str] = frozenset({
    "auth", "authorization", "authentication", "authenticate", "key", "apikey", "token", "tokens", "secret",
    "cookie", "cookies", "bearer", "credential", "credentials", "signature", "password",
})
#: ``x-ratelimit-*-tokens`` counts model tokens.
_RATE_LIMIT_PREFIX = "x-ratelimit-"

#: ``closed`` is a stream its consumer stopped reading before the end.
OUTCOMES: frozenset[str] = frozenset({"ok", "error", "closed"})

#: Snapshot tokens for a call whose provider gave no fingerprint, and for one whose provider named no model.
LIVE_SNAPSHOT = "provider-live"
UNREPORTED_SNAPSHOT = "unreported"

_DATE = re.compile(r"\A\d{4}-\d{2}-\d{2}\Z")
_CREDENTIAL = re.compile(r"(?:\A|[^a-z0-9])(?:gsk_|sk-|hf_)|bearer", re.IGNORECASE)
#: A configured key at least this long is refused anywhere in a value; a shorter one only as the whole value.
_KEY_SUBSTRING_MIN = 8


class ServingRefused(ValueError):
    """A serving record would carry content, a credential or a malformed value."""


def _denied_header(name: str) -> bool:
    if name.startswith(_RATE_LIMIT_PREFIX):
        return False
    return not DENIED_HEADER_WORDS.isdisjoint(re.split(r"[-_]", name))


def _lowered(headers: Mapping[str, Any]) -> dict[str, Any]:
    return {str(name).lower(): value for name, value in headers.items()}


def keep_headers(headers: Mapping[str, Any]) -> dict[str, Any]:
    """The allowlisted, non-credential headers of a provider response, names lower-cased."""
    return {name: value for name, value in _lowered(headers).items()
            if name in ALLOWED_HEADERS and not _denied_header(name)}


def _is_configured_key(value: str) -> bool:
    config = sys.modules.get("mao.core.config")
    keys = {os.environ.get("GROQ_API_KEY"), getattr(getattr(config, "cfg", None), "groq_api_key", None)}
    return any(value == key or (len(key) >= _KEY_SUBSTRING_MIN and key in value) for key in keys if key)


def _check_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not (is_token(value) or is_ident1(value)):
        raise ServingRefused(f"{name} is neither a token nor an IDENT-1 identity")
    if _CREDENTIAL.search(value) or _is_configured_key(value):
        raise ServingRefused(f"{name} looks like a credential")


def _check_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ServingRefused(f"{name} is not a non-negative number")


def model_ident1(provider: str, model_id: str, *, fingerprint: str, observed_date: str) -> str:
    """The IDENT-1 identity of a served model. The date is what keeps an unfingerprinted model from floating.

    IDENT-1 has no ``:`` in a model id, so an id such as ``qwen3:8b`` is spelt ``qwen3-8b`` here. Only here: the
    record's ``requested_model`` and ``returned_model`` keep the real id.
    """
    identity = f"model:{provider}/{model_id.replace(':', '-')}@{fingerprint or LIVE_SNAPSHOT}:verified={observed_date}"
    if not is_ident1(identity):
        raise ServingRefused("the served model does not form an IDENT-1 identity")
    return identity


@dataclass(frozen=True)
class ServingMetadata:
    """What a provider can report about one call, unvalidated. ``""`` means it did not report it."""

    requested_model: str
    returned_model: str = ""
    system_fingerprint: str = ""
    request_id: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    created_at: str = ""
    #: False when the provider returned no token counts, so the response's zeros are not a measurement.
    usage_reported: bool = True


@dataclass(frozen=True)
class ServingIdentity:
    """One provider attempt. ``None`` or ``""`` means not known, and is omitted from the record."""

    role: str
    provider: str
    requested_model: str
    observed_date: str
    latency_ms: float
    attempt: int
    returned_model: str = ""
    system_fingerprint: str = ""
    request_id: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    created_at: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    truncated: bool | None = None
    outcome: str = "ok"
    error_type: str = ""
    call_id: str = ""
    started_at: str = ""
    metadata_refused: bool = False
    #: The model id cannot be written as an identity (or at all): the record carries no ``model``.
    model_refused: bool = False

    @classmethod
    def build(
        cls,
        *,
        role: str,
        provider: str,
        metadata: ServingMetadata,
        latency_ms: float,
        input_tokens: int | None,
        output_tokens: int | None,
        attempt: int,
        truncated: bool | None,
        observed_date: str,
        outcome: str = "ok",
        error_type: str = "",
        call_id: str = "",
        started_at: str = "",
        metadata_refused: bool = False,
        model_refused: bool = False,
    ) -> ServingIdentity:
        lowered = _lowered(metadata.headers)
        return cls(
            role=role,
            provider=provider,
            requested_model=metadata.requested_model,
            returned_model=metadata.returned_model,
            system_fingerprint=metadata.system_fingerprint,
            request_id=metadata.request_id,
            # Not `keep_headers`: a credential-style name that reached the allowlist must be refused loudly.
            headers={name: value for name, value in lowered.items() if name in ALLOWED_HEADERS and value != ""},
            created_at=metadata.created_at,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            attempt=attempt,
            truncated=truncated,
            observed_date=observed_date,
            outcome=outcome,
            error_type=error_type,
            call_id=call_id,
            started_at=started_at,
            metadata_refused=metadata_refused,
            model_refused=model_refused,
        )

    def as_record(self) -> dict[str, Any]:
        """The record as it is written. Raises :class:`ServingRefused` on any value it may not carry."""
        required = {"role": self.role, "provider": self.provider, "observed_date": self.observed_date,
                    "outcome": self.outcome}
        if self.requested_model or not self.model_refused:
            required["requested_model"] = self.requested_model
        optional = {"returned_model": self.returned_model, "system_fingerprint": self.system_fingerprint,
                    "request_id": self.request_id, "created_at": self.created_at, "error_type": self.error_type,
                    "call_id": self.call_id, "started_at": self.started_at}
        texts = {**required, **{name: value for name, value in optional.items() if value != ""}}
        for name, value in texts.items():
            _check_text(name, value)
        if not _DATE.match(self.observed_date):
            raise ServingRefused("observed_date is not a date")
        if self.outcome not in OUTCOMES:
            raise ServingRefused("outcome is not one of the declared outcomes")

        numbers = {"latency_ms": self.latency_ms, "attempt": self.attempt, "input_tokens": self.input_tokens,
                   "output_tokens": self.output_tokens}
        numbers = {name: value for name, value in numbers.items() if value is not None}
        for name, value in numbers.items():
            _check_number(name, value)
        if self.truncated is not None and not isinstance(self.truncated, bool):
            raise ServingRefused("truncated is not a boolean")

        for name, value in self.headers.items():
            if name not in ALLOWED_HEADERS or _denied_header(name):
                raise ServingRefused("a response header outside the allowlist reached the record")
            _check_text(name, value)

        record: dict[str, Any] = {"schema": SCHEMA_ID, **texts, **numbers, "headers": dict(self.headers)}
        if self.model_refused:
            record["model_refused"] = True
        else:
            record["model"] = model_ident1(
                self.provider, self.returned_model or self.requested_model,
                fingerprint=self.system_fingerprint if self.returned_model else UNREPORTED_SNAPSHOT,
                observed_date=self.observed_date,
            )
        if self.returned_model:
            record["model_substituted"] = self.returned_model != self.requested_model
        if self.truncated is not None:
            record["truncated"] = self.truncated
        if self.metadata_refused:
            record["metadata_refused"] = True
        return record


__all__ = ["ALLOWED_HEADERS", "DENIED_HEADER_WORDS", "OUTCOMES", "SCHEMA_ID", "ServingIdentity", "ServingMetadata",
           "ServingRefused", "keep_headers", "model_ident1"]

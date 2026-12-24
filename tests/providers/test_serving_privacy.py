"""P07 Task 1: a serving record cannot carry content or a credential, whatever the provider sent back."""
from __future__ import annotations

from typing import Any

import pytest

from mao.providers import serving
from mao.providers.serving import ALLOWED_HEADERS, ServingIdentity, ServingMetadata, ServingRefused, keep_headers


def _record(headers: dict[str, Any] | None = None, **metadata: Any) -> dict[str, Any]:
    fields = {"requested_model": "m", "returned_model": "m", **metadata}
    return ServingIdentity.build(
        role="EXTRACTION_FAST", provider="groq", metadata=ServingMetadata(**fields, headers=headers or {}),
        latency_ms=1.0, input_tokens=1, output_tokens=1, attempt=1, truncated=False, observed_date="2026-12-08",
    ).as_record()


class TestHeaders:
    def test_a_header_that_is_not_a_token_is_refused(self) -> None:
        with pytest.raises(ServingRefused) as info:
            _record({"x-groq-region": "patient Jane Doe, 74"})
        assert "Jane" not in str(info.value)

    @pytest.mark.parametrize("name", ["authorization", "proxy-authorization", "x-api-token", "api-key", "x-api-key",
                                      "x_api_key", "set-cookie", "x-amz-signature", "www-authenticate"])
    def test_a_credential_header_is_refused_even_if_it_were_allowlisted(self, name: str,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(serving, "ALLOWED_HEADERS", frozenset({name}))
        with pytest.raises(ServingRefused):
            _record({name: "value"})
        assert keep_headers({name: "value"}) == {}

    def test_a_header_outside_the_allowlist_is_dropped_silently(self) -> None:
        assert _record({"set-cookie": "a=b", "x-other": "free text here"})["headers"] == {}

    @pytest.mark.parametrize("name", sorted(ALLOWED_HEADERS))
    def test_every_allowlisted_header_is_kept_whatever_its_case(self, name: str) -> None:
        assert _record({name.title(): "7.66s"})["headers"] == {name: "7.66s"}
        assert keep_headers({name.upper(): "7.66s", "x-other": "v"}) == {name: "7.66s"}

    def test_the_rate_limit_token_headers_are_not_mistaken_for_credentials(self) -> None:
        assert sum(name.endswith("-tokens") for name in ALLOWED_HEADERS) == 3

    def test_an_identity_built_around_the_filter_is_still_refused(self) -> None:
        identity = ServingIdentity(role="R", provider="groq", requested_model="m", observed_date="2026-12-08",
                                   latency_ms=1.0, attempt=1, headers={"x-other": "v"})
        with pytest.raises(ServingRefused):
            identity.as_record()


class TestValues:
    @pytest.mark.parametrize("field", ["returned_model", "system_fingerprint", "request_id", "created_at"])
    @pytest.mark.parametrize("value", ["patient Jane Doe", "a\nb", "gsk_abc123", "sk-abc123", "hf_abc123",
                                       "Bearer", "x-Bearer:abc", "x" * 201])
    def test_content_or_a_credential_shape_is_refused(self, field: str, value: str) -> None:
        with pytest.raises(ServingRefused) as info:
            _record(**{field: value})
        assert value not in str(info.value)

    def test_a_non_string_is_refused(self) -> None:
        with pytest.raises(ServingRefused):
            _record(request_id=["req"])
        with pytest.raises(ServingRefused):
            _record({"x-groq-region": b"us"})

    @pytest.mark.parametrize("value", ["opaque-provider-key-1", "req-opaque-provider-key-1-x"])
    def test_the_configured_provider_key_is_refused_though_it_has_no_known_shape(
            self, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "opaque-provider-key-1")
        with pytest.raises(ServingRefused):
            _record(request_id=value)

    def test_words_that_merely_contain_a_credential_prefix_are_kept(self) -> None:
        assert _record(request_id="task-risk-01")["request_id"] == "task-risk-01"

"""ChatProvider over an OpenAI-compatible server on this machine (Ollama), pinned to one model digest.

Nothing leaves the host: the base URL must be loopback `http`, proxies and redirects are off, and the provider
refuses to be built on a hosted Space. Before every prompt it reads the server's own list of installed models
(Ollama's `/api/tags`; the OpenAI-style `/models` reports no digest) and refuses unless the pinned digest is there
and the model runs here: a loopback Ollama forwards the prompts of a cloud model to ollama.com.

Every failure is raised outside the `except` block that saw it: an httpx error carries the request, and so the
prompt, and an error body may echo it.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
from collections.abc import Generator
from typing import Any
from urllib.parse import urlsplit

import httpx

from mao.providers.llm.base import LocalEgressRefused, ProviderResponse
from mao.providers.registry import HOSTED_SPACE_ENV_VARS, LOCAL_PROVIDER_NAME, names_cloud_model
from mao.providers.serving import ServingMetadata

DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")

#: A local model may be slow to load, so the read limit is generous; every limit is finite.
_TIMEOUT = httpx.Timeout(300.0, connect=5.0)


class LocalCallFailed(RuntimeError):
    """The local server did not answer. The message carries an error type or a status, never a body."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address == ipaddress.IPv6Address("::1") or (address.version == 4 and address.is_loopback)


def _loopback_origin_and_path(base_url: str) -> tuple[str, str] | None:
    """`(http://host:port, /path)`, or None when *base_url* is anything but plain loopback http."""
    try:
        parts = urlsplit(base_url)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return None
    if parts.scheme != "http" or "@" in parts.netloc or parts.query or parts.fragment or not _is_loopback(host):
        return None
    # Rebuilt from the parts that were checked, so no other URL parser can read a different host out of it.
    origin = f"http://[{host}]" if ":" in host else f"http://{host}"
    return origin + (f":{port}" if port else ""), parts.path.rstrip("/")


class LocalTextStream:
    """Answer deltas, plus who served them once the server has accepted the call."""

    def __init__(self, provider: LocalOpenAICompatProvider, body: dict[str, Any]) -> None:
        self.serving: ServingMetadata | None = None
        self._provider = provider
        self._deltas = self._read(body)

    def _read(self, body: dict[str, Any]) -> Generator[str, None, None]:
        provider = self._provider
        provider.verify_digest()
        try:
            with provider._client.stream("POST", provider.chat_url, json=body) as response:
                failure = "" if response.status_code == 200 else f"HTTP {response.status_code}"
                if not failure:
                    self.serving = provider._serving(usage_reported=False)
                    for line in response.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            return
                        chunk = json.loads(data)
                        provider._check_model(chunk)
                        choices = chunk["choices"]            # absent from an error chunk
                        delta = choices[0]["delta"].get("content") if choices else None
                        if delta:
                            yield _text(delta)
                    failure = "the stream ended early"
        except LocalEgressRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - named by type only: it may quote the prompt
            failure = type(exc).__name__
        raise LocalCallFailed(f"the local model stream failed: {failure}")

    def __iter__(self) -> LocalTextStream:
        return self

    def __next__(self) -> str:
        return next(self._deltas)

    def close(self) -> None:
        self._deltas.close()


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("content is not text")
    return value


def _tokens(usage: object, name: str) -> int | None:
    value = usage.get(name) if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else None


class LocalOpenAICompatProvider:
    """One model, at one digest, on one loopback server. *transport* replaces the network in tests."""

    name = LOCAL_PROVIDER_NAME

    def __init__(self, *, base_url: str, model_id: str, digest: str,
                 transport: httpx.BaseTransport | None = None) -> None:
        if any(name in os.environ for name in HOSTED_SPACE_ENV_VARS):
            raise LocalEgressRefused("a local model provider never runs on a hosted Space")
        location = _loopback_origin_and_path(base_url)
        if location is None:
            raise LocalEgressRefused("the local model base URL is not a plain loopback http URL")
        if names_cloud_model(model_id):
            raise LocalEgressRefused("an Ollama cloud model does not run on this machine")
        if not DIGEST_PATTERN.fullmatch(digest):
            raise ValueError("a local model must be pinned by digest: sha256:<64 lower-case hex>")
        origin, path = location
        self.model_id = model_id
        self.digest = digest
        self.chat_url = f"{origin}{path}/chat/completions"
        self._tags_url = f"{origin}/api/tags"
        # trust_env=False: no proxy variable may carry a loopback prompt off this host.
        self._client = httpx.Client(transport=transport, trust_env=False, follow_redirects=False, timeout=_TIMEOUT)

    # -- the pin -------------------------------------------------------------

    def verify_digest(self) -> None:
        """Refuse unless the server itself runs this model, at the pinned digest. Called before every prompt."""
        served: set[str] = set()
        try:
            response = self._client.get(self._tags_url)
            if response.status_code == 200:
                for entry in response.json()["models"]:
                    if self.model_id in (entry.get("name"), entry.get("model")):
                        if entry.get("remote_host") or entry.get("remote_model"):
                            raise ValueError("the model runs on another host")
                        digest = _text(entry["digest"])
                        served.add(digest if digest.startswith("sha256:") else f"sha256:{digest}")
        except Exception:  # noqa: BLE001 - an unreadable or remote answer is no evidence of the pin
            served = set()
        if served != {self.digest}:
            raise LocalEgressRefused("the local server does not report this model, run locally, at its pinned digest")

    def _check_model(self, reply: dict[str, Any]) -> None:
        """The pin says nothing about a reply that names another model."""
        if reply.get("model", self.model_id) != self.model_id:
            raise LocalEgressRefused("the local server answered from another model")

    def _serving(self, *, usage_reported: bool) -> ServingMetadata:
        # Only what this module made or checked: one unrecordable reported value would cost the record its digest.
        return ServingMetadata(requested_model=self.model_id, returned_model=self.model_id,
                               system_fingerprint=self.digest.replace(":", "-"), usage_reported=usage_reported)

    # -- ChatProvider --------------------------------------------------------

    def _body(self, model_id: str, messages: list[dict], temperature: float, max_tokens: int,
              stream: bool) -> dict[str, Any]:
        if model_id != self.model_id:
            raise ValueError(f"this provider serves {self.model_id!r} only")
        return {"model": model_id, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "stream": stream}

    def complete(self, *, model_id: str, messages: list[dict], temperature: float,
                 max_tokens: int) -> ProviderResponse:
        body = self._body(model_id, messages, temperature, max_tokens, False)
        self.verify_digest()
        failure = ""
        try:
            response = self._client.post(self.chat_url, json=body)
            if response.status_code == 200:
                reply = response.json()
                self._check_model(reply)
                choice = reply["choices"][0]
                content = choice["message"].get("content")
                text = "" if content is None else _text(content)
                truncated = choice.get("finish_reason") == "length"
                usage = reply.get("usage")
            else:
                failure = f"HTTP {response.status_code}"
        except LocalEgressRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - named by type only: it may quote the prompt
            failure = type(exc).__name__
        if failure:
            raise LocalCallFailed(f"the local model call failed: {failure}")

        counts = _tokens(usage, "prompt_tokens"), _tokens(usage, "completion_tokens")
        reported = None not in counts
        return ProviderResponse(
            text=text,
            input_tokens=(counts[0] or 0) if reported else 0,
            output_tokens=(counts[1] or 0) if reported else 0,
            truncated=truncated,
            serving=self._serving(usage_reported=reported),
        )

    def stream(self, *, model_id: str, messages: list[dict], temperature: float,
               max_tokens: int) -> LocalTextStream:
        return LocalTextStream(self, self._body(model_id, messages, temperature, max_tokens, True))


__all__ = ["DIGEST_PATTERN", "LocalCallFailed", "LocalEgressRefused", "LocalOpenAICompatProvider", "LocalTextStream"]

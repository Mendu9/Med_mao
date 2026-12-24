"""P07 Task 4: the digest-pinned, loopback-only local provider. Every request goes to an httpx.MockTransport."""
from __future__ import annotations

import functools
import importlib
import json
import logging
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from mao.observability.recorder import RunRecorder, bind
from mao.observability.run_event import is_ident1
from mao.providers import gateway, serving_sink
from mao.providers.llm import local_hf, local_openai
from mao.providers.llm.base import ChatProvider, ProviderResponse
from mao.providers.llm.local_openai import LocalCallFailed, LocalEgressRefused, LocalOpenAICompatProvider
from mao.providers.registry import FencedBindingError, ModelRegistry, ModelRole
from mao.trust.classes import SafeSynthesisContext, TrustClass
from mao.trust.egress.gateway import EgressRefused
from mao.trust.egress.policy import EgressPurpose

R = importlib.import_module("mao.providers.registry")

MODEL = "qwen3:8b"
HEX = "a" * 64
PIN = f"sha256:{HEX}"
PROMPT = "SENTINEL_PATIENT_TEXT about Jane Doe"
REPLY = "SENTINEL_REPLY_TEXT"
MESSAGES = [{"role": "user", "content": PROMPT}]
ROLE = ModelRole.EXTRACTION_FAST
CLOUD_IDS = ["deepseek-v3.1:671b-cloud", "glm-4.6:cloud", "someone/Kimi-K2:1T-CLOUD", "glm-4.6:Cloud"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (*R.HOSTED_SPACE_ENV_VARS, R.LOCAL_BASE_URL_ENV, "MAO_MODEL_PROVIDER",
                 *(role.env_var for role in ModelRole), *(R.local_role_env(role) for role in ModelRole)):
        monkeypatch.delenv(name, raising=False)

    def no_socket(self: Any, request: Any) -> Any:
        raise AssertionError("a test reached a real HTTP transport")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_socket)
    gateway.reset_registry()
    gateway.reset_provider()
    yield
    gateway.reset_registry()
    gateway.reset_provider()


def _tags(digest: Any = HEX, name: str = MODEL) -> dict[str, Any]:
    return {"models": [{"name": "other:1b", "model": "other:1b", "digest": "b" * 64},
                       {"name": name, "model": name, "digest": digest}]}


def _reply(content: Any = REPLY, **fields: Any) -> dict[str, Any]:
    return {"id": "chatcmpl-1", "model": MODEL,
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}, **fields}


def _sse(*chunks: Any, done: bool = True) -> str:
    lines = [f"data: {c if isinstance(c, str) else json.dumps(c)}\n\n" for c in chunks]
    return ": comment\n\n" + "".join(lines) + ("data: [DONE]\n\n" if done else "")


def _delta(text: str | None, **fields: Any) -> dict[str, Any]:
    return {"model": MODEL, "choices": [{"delta": {"content": text}}], **fields}


class Server:
    """A scripted Ollama. `tags` and `chat` are a JSON body, text, an httpx.Response or an exception."""

    def __init__(self, chat: Any = None, tags: Any = None) -> None:
        self.chat = _reply() if chat is None else chat
        self.tags = _tags() if tags is None else tags
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.tags if request.url.path == "/api/tags" else self.chat
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, text=answer) if isinstance(answer, str) else httpx.Response(200, json=answer)

    @property
    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]

    def provider(self, **kwargs: Any) -> LocalOpenAICompatProvider:
        return LocalOpenAICompatProvider(**{"base_url": R.DEFAULT_LOCAL_BASE_URL, "model_id": MODEL, "digest": PIN,
                                            "transport": httpx.MockTransport(self), **kwargs})


def _ask(provider: ChatProvider) -> ProviderResponse:
    return provider.complete(model_id=MODEL, messages=MESSAGES, temperature=0.1, max_tokens=64)


def _read(provider: ChatProvider) -> list[str]:
    return list(provider.stream(model_id=MODEL, messages=MESSAGES, temperature=0.1, max_tokens=64))


class TestConstruction:
    @pytest.mark.parametrize("base_url", [
        "https://api.groq.com/v1", "http://api.groq.com/v1", "https://127.0.0.1/v1", "http://127.0.0.1.evil.com/v1",
        "http://localhost.evil.example.org/v1", "http://evil.example.org#127.0.0.1", "http://127.0.0.1@evil.example.org/v1",
        "http://user:pw@127.0.0.1/v1", "http://127.0.0.1\\@evil.com/v1", "http://0.0.0.0:11434/v1",
        "http://10.0.0.1/v1", "http://[::]/v1", "http://[2001:db8::1]/v1", "http://127.1/v1", "http://2130706433/v1",
        "http://localhost./v1", "http://127.0.0.1:99999/v1", "http://127.0.0.1:x/v1", "http://[::1/v1",
        "http://127.0.0.1/v1?x=1", "http://127.0.0.1/v1#x", "127.0.0.1:11434/v1", "file:///etc/passwd", "http:///v1",
        "",
    ])
    def test_a_non_loopback_base_url_is_refused_before_any_socket(self, base_url: str) -> None:
        server = Server()
        with pytest.raises(LocalEgressRefused) as info:
            server.provider(base_url=base_url)
        assert server.requests == []
        assert "evil" not in str(info.value) and "pw" not in str(info.value)   # the value is never quoted
        assert info.value.__cause__ is None and info.value.__context__ is None

    @pytest.mark.parametrize("base_url, chat_url", [
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1/chat/completions"),
        ("http://LOCALHOST:8080/v1/", "http://localhost:8080/v1/chat/completions"),
        ("http://127.9.8.7/v1", "http://127.9.8.7/v1/chat/completions"),
        ("http://[::1]:11434/v1", "http://[::1]:11434/v1/chat/completions"),
    ])
    def test_a_loopback_base_url_is_used(self, base_url: str, chat_url: str) -> None:
        server = Server()
        _ask(server.provider(base_url=base_url))
        assert [str(request.url) for request in server.requests][1] == chat_url
        assert str(server.requests[0].url) == chat_url.replace("/v1/chat/completions", "/api/tags")

    @pytest.mark.parametrize("name", R.HOSTED_SPACE_ENV_VARS)
    def test_construction_is_refused_on_a_hosted_space(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(name, "ArunMendu/Med_mao")
        with pytest.raises(LocalEgressRefused):
            Server().provider()

    def test_the_hosted_markers_are_the_declared_ones(self) -> None:
        assert R.HOSTED_SPACE_ENV_VARS == ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE")

    @pytest.mark.parametrize("digest", ["", HEX, "sha256:" + "A" * 64, f"{PIN}\n", f"sha256:{'a' * 63}"])
    def test_a_malformed_digest_is_refused(self, digest: str) -> None:
        with pytest.raises(ValueError):
            Server().provider(digest=digest)

    def test_the_refusal_is_the_existing_class(self) -> None:
        assert local_openai.LocalEgressRefused is local_hf.LocalEgressRefused
        # scripts/w8_repro/failures.py classifies it by this qualified name
        assert f"{LocalEgressRefused.__module__}.{LocalEgressRefused.__qualname__}" == \
            "mao.providers.llm.local_hf.LocalEgressRefused"

    def test_it_is_a_chat_provider_named_local(self) -> None:
        provider = Server().provider()
        assert isinstance(provider, ChatProvider) and provider.name == "local"

    def test_no_proxy_redirect_or_unbounded_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("HTTP_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, "http://proxy.evil.com:3128")
        # No transport: given one, httpx ignores the proxy variables whatever trust_env says.
        client = LocalOpenAICompatProvider(base_url=R.DEFAULT_LOCAL_BASE_URL, model_id=MODEL, digest=PIN)._client
        assert client.trust_env is False and client.follow_redirects is False
        assert all(v is not None for v in client.timeout.as_dict().values())
        assert client._mounts == {}


class TestDigest:
    @pytest.mark.parametrize("tags", [
        _tags("b" * 64), _tags(PIN.upper()), _tags(None), _tags(7), _tags(HEX[:12]), _tags(name="qwen3:8b-q4"),
        {"models": []}, {"models": None}, {"models": [None, "x"]}, {}, [], "not json", "[" * 100_000,
        httpx.Response(500, text=REPLY), httpx.Response(302, headers={"location": "http://evil.com/"}),
        httpx.ConnectError("refused"),
        {"models": [*_tags()["models"], {"name": MODEL, "digest": "c" * 64}]},   # two answers for one id
    ], ids=range(17))
    @pytest.mark.parametrize("call", [_ask, _read])
    def test_a_served_digest_that_is_not_the_pin_fails_closed(self, tags: Any, call: Callable[..., Any]) -> None:
        server = Server(tags=tags)
        with pytest.raises(LocalEgressRefused) as info:
            call(server.provider())
        assert server.paths == ["/api/tags"]          # no prompt was sent
        assert REPLY not in str(info.value)

    @pytest.mark.parametrize("tags", [_tags(HEX), _tags(PIN), {"models": [{"model": MODEL, "digest": HEX}]}])
    def test_the_pin_is_verified_before_every_prompt(self, tags: Any) -> None:
        server = Server(tags=tags)
        provider = server.provider()
        _ask(provider), _ask(provider)
        assert server.paths == ["/api/tags", "/v1/chat/completions"] * 2
        assert all("authorization" not in request.headers for request in server.requests)

    @pytest.mark.parametrize("call", [_ask, _read])
    def test_a_digest_that_changes_between_calls_stops_the_second_prompt(self, call: Callable[..., Any]) -> None:
        server = Server()
        provider = server.provider()
        _ask(provider)
        server.tags = _tags("b" * 64)
        with pytest.raises(LocalEgressRefused):
            call(provider)
        assert server.paths == ["/api/tags", "/v1/chat/completions", "/api/tags"]

    @pytest.mark.parametrize("remote", [{"remote_host": "https://ollama.com:443"}, {"remote_model": "qwen3"}])
    @pytest.mark.parametrize("call", [_ask, _read])
    def test_a_model_the_server_runs_elsewhere_is_refused(self, remote: dict[str, str],
                                                          call: Callable[..., Any]) -> None:
        """Ollama lists a cloud model with a digest and proxies its prompts to ollama.com."""
        server = Server(tags={"models": [{"name": MODEL, "digest": HEX},
                                         {"name": MODEL, "model": MODEL, "digest": HEX, **remote}]})
        with pytest.raises(LocalEgressRefused):
            call(server.provider())
        assert server.paths == ["/api/tags"]

    def test_empty_remote_fields_are_a_local_model(self) -> None:
        tags = {"models": [{"name": MODEL, "digest": HEX, "remote_host": "", "remote_model": ""}]}
        assert _ask(Server(tags=tags).provider()).text == REPLY

    @pytest.mark.parametrize("model_id", CLOUD_IDS)
    def test_a_cloud_id_is_refused_at_construction(self, model_id: str) -> None:
        server = Server()
        with pytest.raises(LocalEgressRefused):
            server.provider(model_id=model_id)
        assert server.requests == []

    def test_a_reply_from_another_model_is_refused(self) -> None:
        with pytest.raises(LocalEgressRefused):
            _ask(Server(_reply(model="other:1b")).provider())
        with pytest.raises(LocalEgressRefused):
            _read(Server(_sse(_delta("x", model="other:1b"))).provider())

    def test_only_the_pinned_model_is_served(self) -> None:
        server = Server()
        for call in (server.provider().complete, server.provider().stream):
            with pytest.raises(ValueError):
                call(model_id="other:1b", messages=MESSAGES, temperature=0, max_tokens=1)
        assert server.requests == []


class TestCall:
    def test_a_completion(self) -> None:
        server = Server()
        done = _ask(server.provider())
        assert (done.text, done.input_tokens, done.output_tokens, done.truncated) == (REPLY, 11, 7, False)
        assert done.serving is not None and done.serving.usage_reported
        assert (done.serving.returned_model, done.serving.system_fingerprint) == (MODEL, f"sha256-{HEX}")
        assert json.loads(server.requests[1].content) == {
            "model": MODEL, "messages": MESSAGES, "temperature": 0.1, "max_tokens": 64, "stream": False}

    def test_a_truncated_reply_with_no_content_is_truncated_and_empty(self) -> None:
        done = _ask(Server(_reply(choices=[{"message": {"content": None}, "finish_reason": "length"}])).provider())
        assert done.text == "" and done.truncated is True

    @pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 1}, {"prompt_tokens": "1", "completion_tokens": 2},
                                       {"prompt_tokens": True, "completion_tokens": 2}, "x"])
    def test_usage_the_server_did_not_report_is_not_measured(self, usage: Any) -> None:
        done = _ask(Server(_reply(usage=usage)).provider())
        assert (done.input_tokens, done.output_tokens) == (0, 0)
        assert done.serving is not None and done.serving.usage_reported is False

    def test_a_stream(self) -> None:
        server = Server(_sse(_delta("a"), _delta(None), _delta(""), _delta("b"), {"model": MODEL, "choices": []}))
        stream = server.provider().stream(model_id=MODEL, messages=MESSAGES, temperature=0, max_tokens=8)
        assert server.requests == []                  # nothing is sent until it is read
        assert list(stream) == ["a", "b"]
        assert stream.serving.system_fingerprint == f"sha256-{HEX}"
        assert json.loads(server.requests[1].content)["stream"] is True

    def test_an_abandoned_stream_can_be_closed(self) -> None:
        stream = Server(_sse(_delta("a"), _delta("b"))).provider().stream(
            model_id=MODEL, messages=MESSAGES, temperature=0, max_tokens=8)
        assert next(stream) == "a"
        stream.close()
        assert list(stream) == []

    _BAD = [httpx.Response(500, text=PROMPT), httpx.Response(302, headers={"location": "http://evil.com/"}),
            httpx.ConnectError(PROMPT), httpx.ReadTimeout(PROMPT), f"{PROMPT} not json",
            {"error": {"message": PROMPT}}]

    @pytest.mark.parametrize("chat", [*_BAD, [], {"choices": []}, {"choices": [{}]}, _reply({"x": PROMPT})],
                             ids=range(10))
    def test_a_failed_completion_quotes_nothing(self, chat: Any, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.DEBUG)
        with pytest.raises(LocalCallFailed) as info:
            _ask(Server(chat).provider())
        self._assert_quiet(info.value, caplog)

    @pytest.mark.parametrize("chat", [*_BAD, _sse(_delta("a"), {"error": PROMPT}), _sse(_delta("a"), f"{{{PROMPT}"),
                                      _sse(_delta("a"), done=False)], ids=range(9))
    def test_a_failed_stream_quotes_nothing(self, chat: Any, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.DEBUG)
        with pytest.raises(LocalCallFailed) as info:
            _read(Server(chat).provider())
        self._assert_quiet(info.value, caplog)

    @staticmethod
    def _assert_quiet(exc: BaseException, caplog: pytest.LogCaptureFixture) -> None:
        assert exc.__cause__ is None and exc.__context__ is None      # an httpx error carries the request
        assert PROMPT not in "".join(traceback.format_exception_only(type(exc), exc)) and PROMPT not in caplog.text


def _bind(monkeypatch: pytest.MonkeyPatch, role: ModelRole = ROLE, reference: str = f"{MODEL}@{PIN}") -> None:
    monkeypatch.setenv(R.local_role_env(role), reference)


class TestRegistry:
    def test_an_explicit_override_binds_the_role_and_leaves_the_others(self, monkeypatch: pytest.MonkeyPatch) -> None:
        before = {role: ModelRegistry.default().model_id_for(role) for role in ModelRole if role is not ROLE}
        _bind(monkeypatch)
        registry = ModelRegistry.default()
        record = registry.resolve(ROLE)
        assert (record.provider, record.model_id, record.revision) == ("local", MODEL, PIN)
        assert record.fallbacks == ()
        assert record.reasoning_overhead_tokens == R.UNMEASURED_REASONING_OVERHEAD_TOKENS
        assert {role: registry.model_id_for(role) for role in before} == before
        assert registry.model_id_for(ModelRole.SAFETY_JUDGE) == "openai/gpt-oss-safeguard-20b"

    def test_one_model_may_serve_several_roles(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch)
        _bind(monkeypatch, ModelRole.VISION)
        registry = ModelRegistry.default()
        assert registry.resolve(ROLE) is registry.resolve(ModelRole.VISION)

    def test_a_blank_override_is_no_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, reference="  ")
        assert R.local_role_overrides() == {}

    @pytest.mark.parametrize("name", R.HOSTED_SPACE_ENV_VARS)
    def test_a_local_override_is_refused_on_a_hosted_space(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(name, "x")
        ModelRegistry.default()                       # no override: the Space is unaffected
        _bind(monkeypatch)
        with pytest.raises(LocalEgressRefused):
            ModelRegistry.default()

    @pytest.mark.parametrize("reference", [
        MODEL, f"{MODEL}@", f"{MODEL}@{HEX}", f"{MODEL}@sha256:{'a' * 63}", f"{MODEL}@sha256:{'A' * 64}",
        f"@{PIN}", f"{MODEL} x@{PIN}", f"a//b@{PIN}", f"/a@{PIN}", f"a@b@{PIN}", f"{MODEL}@{PIN}@{PIN}",
    ])
    def test_an_unpinned_or_malformed_reference_is_refused(self, reference: str,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, reference=reference)
        with pytest.raises(ValueError, match="MAO_LOCAL_MODEL_EXTRACTION_FAST"):
            ModelRegistry.default()

    @pytest.mark.parametrize("model_id", [
        "openai/gpt-oss-20b", "OpenAI/GPT-OSS-20B", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "gpt-oss:20b",
        "gpt-oss:120b", "qwen3.8:27b", "GPT-OSS:20B", "Qwen3.8:27B", "gpt-oss/20b", "gpt_oss_20b", "gptoss20b",
        "library/gpt-oss:20b", "hf.co/unsloth/gpt-oss-20b-GGUF:Q4_K_M", "gpt-oss:20b-q4_K_M", "gpt-oss",
        "gpt-oss:latest", "qwen3.8", "qwen3.8:latest", "qwen3-8:27b", "qwen3.8-instruct:27b", "gpt-oss-20b-safeguard",
        "gpt-oss/foo", "gpt-oss:20b-cloud", "gpt-oss-safeguard/gpt-oss", "gpt-oss-safeguard/gpt-oss:latest",
        "safeguard/gpt-oss", "gpt-oss:safeguard/gpt-oss", "gpt-oss:latest-safeguard", "qwen3.8-safeguard/qwen3.8",
    ])
    def test_no_local_spelling_of_a_fenced_model_passes_the_fence(self, model_id: str,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, reference=f"{model_id}@{PIN}")
        with pytest.raises(FencedBindingError):
            ModelRegistry.default()

    @pytest.mark.parametrize("role", list(ModelRole))
    def test_a_fenced_model_is_refused_locally_for_every_role(self, role: ModelRole,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, role, f"gpt-oss:120b@{PIN}")
        with pytest.raises(FencedBindingError):
            ModelRegistry.default()

    @pytest.mark.parametrize("model_id", CLOUD_IDS)
    def test_a_cloud_id_is_refused(self, model_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, reference=f"{model_id}@{PIN}")
        with pytest.raises(LocalEgressRefused, match="MAO_LOCAL_MODEL_EXTRACTION_FAST"):
            ModelRegistry.default()

    @pytest.mark.parametrize("model_id", ["qwen3:8b", "qwen3:80b", "qwen3.8:9b", "gpt-oss-safeguard:20b", "gpt-oss-safeguard",
                                          "cloud/qwen3:8b",
                                          "llama3.1:8b", "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M", "qwen2.5:27b"])
    def test_the_fence_does_not_refuse_other_models(self, model_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, reference=f"{model_id}@{PIN}")
        assert ModelRegistry.default().model_id_for(ROLE) == model_id

    @pytest.mark.parametrize("model_id", ["openai/gpt-oss-safeguard-20b", "llama-3.1-8b-instant", "Qwen/Qwen3-0.6B"])
    def test_a_catalogue_id_is_refused(self, model_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch, reference=f"{model_id}@{PIN}")
        with pytest.raises(ValueError, match="catalogue"):
            ModelRegistry.default()

    def test_an_id_a_hosted_override_also_names_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch)
        monkeypatch.setenv(ModelRole.ROUTER_FAST.env_var, MODEL)
        with pytest.raises(ValueError, match="hosted"):
            ModelRegistry.default()

    def test_one_id_with_two_digests_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch)
        _bind(monkeypatch, ModelRole.ROUTER_FAST, f"{MODEL}@sha256:{'b' * 64}")
        with pytest.raises(ValueError, match="digest"):
            ModelRegistry.default()

    def test_a_local_and_a_hosted_override_of_one_role_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _bind(monkeypatch)
        monkeypatch.setenv(ROLE.env_var, "some/model")
        with pytest.raises(ValueError, match="ambiguous"):
            ModelRegistry.default()


class Hosted:
    name = "fake"

    def __init__(self) -> None:
        self.models: list[str] = []

    def complete(self, **kwargs: Any) -> ProviderResponse:
        self.models.append(kwargs["model_id"])
        return ProviderResponse(text="hosted", input_tokens=1, output_tokens=1)

    def stream(self, **kwargs: Any) -> Iterator[str]:
        self.models.append(kwargs["model_id"])
        yield "hosted"


@pytest.fixture
def hosted(monkeypatch: pytest.MonkeyPatch) -> Hosted:
    provider = Hosted()
    gateway.set_provider(provider)
    return provider


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, hosted: Hosted) -> Server:
    """A local server bound to EXTRACTION_FAST and CLINICAL_SYNTHESIS; every other role stays hosted."""
    scripted = Server()
    monkeypatch.setattr(local_openai, "LocalOpenAICompatProvider", functools.partial(
        LocalOpenAICompatProvider, transport=httpx.MockTransport(scripted)))
    _bind(monkeypatch)
    _bind(monkeypatch, ModelRole.CLINICAL_SYNTHESIS)
    return scripted


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[dict[str, Any]]]:
    monkeypatch.setenv("MAO_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("MAO_SERVING_RECORDS", raising=False)
    monkeypatch.setattr(serving_sink, "_default_sink", None)

    def read() -> list[dict[str, Any]]:
        serving_sink.default_sink().flush()
        return [json.loads(line) for path in sorted(tmp_path.glob("serving-*.jsonl"))
                for line in path.read_text(encoding="utf-8").splitlines()]

    return read


def _complete(role: ModelRole = ROLE, **kwargs: Any) -> gateway.Completion:
    return gateway.complete(**{"role": role, "messages": MESSAGES, "purpose": EgressPurpose.GENERAL_SYNTHESIS,
                               "trust_class": TrustClass.SAFE_DERIVED_TEXT, **kwargs})


def _stream(role: ModelRole = ROLE) -> Iterator[str]:
    return gateway.stream(role=role, messages=MESSAGES, purpose=EgressPurpose.GENERAL_SYNTHESIS,
                          trust_class=TrustClass.SAFE_DERIVED_TEXT)


class TestGateway:
    def test_a_completion_records_a_pinned_identity_and_no_price(self, server: Server, records) -> None:
        with bind(RunRecorder()) as recorder:
            done = _complete()
        assert (done.text, done.provider, done.model_id) == (REPLY, "local", MODEL)
        (event,), (record,) = recorder.events, records()
        assert is_ident1(record["model"]) and event.attrs["model"] == record["model"]
        assert record["model"] == f"model:local/qwen3-8b@sha256-{HEX}:verified={record['observed_date']}"
        assert record["requested_model"] == record["returned_model"] == MODEL
        assert record["model_substituted"] is False and "metadata_refused" not in record
        assert event.attrs["input_tokens"] == 11 and "cost_usd" not in event.attrs
        assert event.stage_id == "model.extraction_fast"
        assert PROMPT not in json.dumps(record) and REPLY not in json.dumps(record)

    def test_a_streamed_call_records_the_pinned_identity(self, server: Server, records) -> None:
        server.chat = _sse(_delta("a"), _delta("b"))
        assert list(_stream()) == ["a", "b"]
        (record,) = records()
        assert f"@sha256-{HEX}:verified=" in record["model"] and record["outcome"] == "ok"

    def test_a_clinical_synthesis_is_dispatched_locally(self, server: Server, hosted: Hosted, records) -> None:
        context = SafeSynthesisContext(context_id="c", clinical_question="Is it safe to continue donepezil?",
                                       age_group="older_adult_75_89")
        done = gateway.synthesise_clinical(system_prompt="Be brief.", context=context)
        assert done.provider == "local" and hosted.models == []

    def test_local_and_hosted_roles_mix(self, server: Server, hosted: Hosted) -> None:
        assert _complete().text == REPLY and _complete(ModelRole.ROUTER_FAST).text == "hosted"
        assert list(_stream(ModelRole.ROUTER_FAST)) == ["hosted"]
        assert hosted.models == ["qwen/qwen3.8-27b"] * 2 and server.paths.count("/v1/chat/completions") == 1

    @pytest.mark.parametrize("break_it", [{"tags": _tags("b" * 64)}, {"chat": httpx.Response(500)}])
    def test_a_local_failure_never_falls_back_to_hosted(self, break_it: dict[str, Any], server: Server,
                                                        hosted: Hosted, records) -> None:
        for name, value in break_it.items():
            setattr(server, name, value)
        with pytest.raises((LocalEgressRefused, LocalCallFailed)):
            _complete()
        assert hosted.models == []
        assert [r["outcome"] for r in records()] == ["error"]

    def test_the_egress_policy_still_runs_first(self, server: Server) -> None:
        with pytest.raises(EgressRefused):
            _complete(trust_class=None)
        assert server.requests == []

    def test_validate_and_the_truncation_retry_still_work(self, server: Server, records) -> None:
        server.chat = _reply(choices=[{"message": {"content": ""}, "finish_reason": "length"}])
        seen: list[str] = []
        with bind(RunRecorder()) as recorder:
            _complete(validate=lambda text: bool(seen.append(text)), attempt=3)
        assert [e.attrs["attempt"] for e in recorder.events] == [3, 4]
        assert [e.attrs["structured_ok"] for e in recorder.events] == [False, False] and seen == ["", ""]
        ceilings = [json.loads(r.content)["max_tokens"] for r in server.requests if r.url.path != "/api/tags"]
        assert ceilings == [1024 + 1536, 1024 + 1536 * 3]

    def test_the_provider_is_cached_until_reset(self, server: Server) -> None:
        record = gateway.resolve(ROLE)
        first = gateway.provider_for(record)
        assert gateway.provider_for(record) is first
        gateway.reset_provider()
        assert gateway.provider_for(record) is not first

    def test_the_configured_base_url_is_used_and_checked(self, server: Server,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(R.LOCAL_BASE_URL_ENV, "http://localhost:9999/v1")
        _complete()
        assert {request.url.port for request in server.requests} == {9999}
        monkeypatch.setenv(R.LOCAL_BASE_URL_ENV, "http://evil.com/v1")
        with pytest.raises(LocalEgressRefused):
            _complete()

    def test_an_unpinned_local_record_fails_closed(self, hosted: Hosted, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAO_MODEL_PROVIDER", "local")
        monkeypatch.setenv(ROLE.env_var, "some/model")
        with pytest.raises(LocalEgressRefused):
            _complete()
        with pytest.raises(LocalEgressRefused):
            _stream()
        assert hosted.models == []

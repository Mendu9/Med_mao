"""W8 / M8S (AR17-5a, resolution R4): the unowned-client counter covers every SDK surface W8 introduces.

The trust-suite counter (tests/trust/test_every_sink_is_authorised.py, not W8-owned) instruments the groq
SDK. W8 adds a local Hugging Face provider (transformers / huggingface_hub) and benchmark code that could
build openai / anthropic / httpx clients. This counter instruments ALL of them at class level, proves it can
see each one (non-vacuity), then shows the W8 paths reach none: hosted arms go only through
``mao.providers.gateway`` and the local provider loads with no network at all.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[2]


class _Refused(RuntimeError):
    pass


@pytest.fixture()
def unowned(monkeypatch) -> list[str]:
    """Every call reaching groq / openai / httpx / requests (huggingface_hub) is recorded and refused."""
    calls: list[str] = []

    def hook(name: str):
        def _sync(self, *args, **kwargs):
            calls.append(name)
            raise _Refused(f"unowned {name} call")

        async def _async(self, *args, **kwargs):
            calls.append(name)
            raise _Refused(f"unowned {name} call")

        return _sync, _async

    import groq.resources.chat.completions as groq_completions
    import httpx
    import requests

    sync, async_ = hook("groq")
    monkeypatch.setattr(groq_completions.Completions, "create", sync)
    monkeypatch.setattr(groq_completions.AsyncCompletions, "create", async_)
    sync, async_ = hook("httpx")
    monkeypatch.setattr(httpx.Client, "send", sync)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_)
    sync, _ = hook("requests")  # huggingface_hub's transport
    monkeypatch.setattr(requests.Session, "request", sync)
    try:
        import openai.resources.chat.completions as openai_completions

        sync, async_ = hook("openai")
        monkeypatch.setattr(openai_completions.Completions, "create", sync)
        monkeypatch.setattr(openai_completions.AsyncCompletions, "create", async_)
    except ImportError:  # pragma: no cover - openai is installed here
        pass
    try:
        import anthropic.resources.messages as anthropic_messages  # type: ignore[import-not-found]

        sync, async_ = hook("anthropic")
        monkeypatch.setattr(anthropic_messages.Messages, "create", sync)
        monkeypatch.setattr(anthropic_messages.AsyncMessages, "create", async_)
    except ImportError:
        pass  # not installed in this environment: nothing can construct it
    return calls


# --------------------------------------------------------------------------- non-vacuity: the counter sees each SDK


class TestTheCounterSeesEverySurface:
    def test_groq(self, unowned: list[str]) -> None:
        from groq import Groq

        with pytest.raises(_Refused):
            Groq(api_key="x", max_retries=0).chat.completions.create(model="m", messages=[])
        assert "groq" in unowned

    def test_openai(self, unowned: list[str]) -> None:
        from openai import OpenAI

        with pytest.raises(_Refused):
            OpenAI(api_key="x", max_retries=0).chat.completions.create(model="m", messages=[])
        assert "openai" in unowned

    def test_httpx(self, unowned: list[str]) -> None:
        import httpx

        with pytest.raises(_Refused), httpx.Client() as client:
            client.get("https://example.invalid/")
        assert unowned == ["httpx"]

    def test_huggingface_hub(self, unowned: list[str], monkeypatch) -> None:
        from huggingface_hub import HfApi, constants

        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
        with pytest.raises(Exception):  # noqa: B017 - the hook raises; the hub may wrap it
            HfApi().model_info("Qwen/Qwen3-0.6B")
        assert "requests" in unowned


# --------------------------------------------------------------------------- the W8 paths reach none of them


class _FakeProvider:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any) -> Any:
        from mao.providers.llm.base import ProviderResponse

        self.calls.append(kwargs)
        return ProviderResponse(text='{"supports": true}', input_tokens=7, output_tokens=3, truncated=False)

    def stream(self, **kwargs: Any) -> Any:  # pragma: no cover - unused
        raise NotImplementedError


class TestW8PathsReachNoUnownedClient:
    def test_a_hosted_arm_goes_only_through_the_gateway(self, unowned: list[str]) -> None:
        from mao.benchmarks.static_router.arms import hosted_caller
        from mao.providers import gateway

        fake = _FakeProvider()
        gateway.set_provider(fake)
        try:
            text, n_in, n_out, _, cost, calls = hosted_caller("openai/gpt-oss-120b", "VERIFY")(
                [{"role": "system", "content": "s"}, {"role": "user", "content": "CLAIM: x"}], 32)
        finally:
            gateway.reset_provider()
        assert unowned == []
        assert len(fake.calls) == 1 and fake.calls[0]["model_id"] == "openai/gpt-oss-120b"
        assert (text, n_in, n_out, calls) == ('{"supports": true}', 7, 3, 1) and cost > 0

    def test_the_local_provider_loads_with_no_network(self, unowned: list[str], monkeypatch) -> None:
        from huggingface_hub import constants

        from mao.benchmarks.static_router.candidates import all_records, local_model_dir

        record = all_records()["Qwen/Qwen3-0.6B"]
        model_dir = local_model_dir(record)
        if not model_dir.exists():
            pytest.skip("pinned weights are not in this host's artifact cache")
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
        from transformers import AutoTokenizer

        # the real tokenizer load the provider performs (weights are not needed to show the transport)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        assert tokenizer("ok")["input_ids"] and unowned == []

    def test_no_w8_module_constructs_an_sdk_client(self) -> None:
        sources = [*(_REPO / "mao" / "benchmarks").rglob("*.py"), _REPO / "mao" / "providers" / "llm" / "local_hf.py"]
        pattern = re.compile(r"\b(Groq|AsyncGroq|OpenAI|AsyncOpenAI|Anthropic|AsyncAnthropic)\(|httpx\.(Async)?Client\("
                             r"|requests\.(get|post|Session)\(|snapshot_download|hf_hub_download")
        offenders = {p.relative_to(_REPO).as_posix() for p in sources if pattern.search(p.read_text(encoding="utf-8"))}
        assert offenders == set()

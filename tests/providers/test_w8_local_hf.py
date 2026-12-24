"""W8 / M80: the local SLM provider is a ChatProvider and performs no network egress at inference."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mao.providers.llm import local_hf
from mao.providers.llm.base import ChatProvider
from mao.providers.llm.local_hf import (
    REVISION_MARKER,
    LocalEgressRefused,
    LocalHFChatProvider,
    strip_thinking,
)

REV = "c1899de289a04d12100db370d81485cdf75e47ca"


def _provider(tmp_path: Path, marker: str | None = REV) -> LocalHFChatProvider:
    if marker is not None:
        (tmp_path / REVISION_MARKER).write_text(marker + "\n", encoding="utf-8")
    return LocalHFChatProvider(model_id="Qwen/Qwen3-0.6B", revision=REV, model_dir=tmp_path)


def test_it_is_a_chat_provider(tmp_path: Path) -> None:
    assert isinstance(_provider(tmp_path), ChatProvider)


def test_the_revision_must_be_an_exact_commit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="40-hex"):
        LocalHFChatProvider(model_id="Qwen/Qwen3-0.6B", revision="main", model_dir=tmp_path)


def test_it_refuses_to_load_unless_the_hub_is_offline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(LocalEgressRefused, match="HF_HUB_OFFLINE"):
        _provider(tmp_path).load()


def test_it_refuses_an_env_flag_the_hub_library_did_not_honour(tmp_path: Path, monkeypatch) -> None:
    """HF_HUB_OFFLINE is read when huggingface_hub is imported; setting it later is not enough."""
    from huggingface_hub import constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    with pytest.raises(LocalEgressRefused):
        _provider(tmp_path).load()


def test_it_refuses_weights_without_the_pinned_marker(tmp_path: Path, monkeypatch) -> None:
    from huggingface_hub import constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(LocalEgressRefused, match="pinned revision"):
        _provider(tmp_path, marker=None).load()
    with pytest.raises(LocalEgressRefused, match="pinned revision"):
        _provider(tmp_path, marker="0" * 40).load()


def test_it_loads_local_files_only(tmp_path: Path, monkeypatch) -> None:
    from huggingface_hub import constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    seen: list[dict] = []

    class _Fake:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs):
            seen.append(kwargs)
            return cls()

        def eval(self) -> None:
            return None

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", _Fake)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", _Fake)
    _provider(tmp_path).load()
    assert len(seen) == 2 and all(kw.get("local_files_only") is True for kw in seen)


def test_it_serves_only_its_own_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _provider(tmp_path).complete(model_id="other/model", messages=[], temperature=0, max_tokens=1)


def test_thinking_blocks_are_removed() -> None:
    assert strip_thinking("<think>\nhmm\n</think>\n\ngraphrag") == "graphrag"
    assert strip_thinking("<think>never closed") == ""
    assert strip_thinking('{"supports": true}') == '{"supports": true}'


def test_the_module_imports_no_network_client() -> None:
    source = Path(local_hf.__file__).read_text(encoding="utf-8")
    for forbidden in ("snapshot_download", "hf_hub_download", "requests", "httpx", "urllib"):
        assert forbidden not in source


@pytest.mark.slow
def test_a_real_offline_inference_in_a_fresh_process() -> None:
    """Loads the pinned Qwen3-0.6B from the artifact cache with HF_HUB_OFFLINE=1 and answers one item."""
    repo = Path(__file__).resolve().parents[2]
    code = (
        "from dotenv import load_dotenv; load_dotenv('.env')\n"
        "from mao.benchmarks.static_router.candidates import all_records, local_model_dir\n"
        "from mao.providers.llm.local_hf import LocalHFChatProvider\n"
        "r = all_records()['Qwen/Qwen3-0.6B']\n"
        "d = local_model_dir(r)\n"
        "import sys\n"
        "if not d.exists(): sys.exit(3)\n"
        "p = LocalHFChatProvider(model_id=r.model_id, revision=r.weights_revision, model_dir=d, torch_threads=6)\n"
        "out = p.complete(model_id=r.model_id, messages=[{'role': 'user', 'content': 'Say OK.'}], "
        "temperature=0, max_tokens=8)\n"
        "assert out.output_tokens > 0 and out.input_tokens > 0\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(repo)}
    done = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=600)
    if done.returncode == 3:
        pytest.skip("pinned weights are not in this host's artifact cache")
    assert done.returncode == 0, done.stderr[-2000:]

"""Local CPU chat provider for pinned Hugging Face instruct models (W8 / P2-13).

Implements :class:`mao.providers.llm.base.ChatProvider`. It exists for the
static model/router benchmark's SLM_LOCAL arm and is bound to NO production
role (IDM-1): nothing on the request path constructs it.

No network egress at inference, by construction:

* weights are read from a directory in the artifact cache that was populated
  once, at an exact 40-hex commit, by ``scripts/w8_models.py``;
* :meth:`LocalHFChatProvider.load` refuses to run unless ``HF_HUB_OFFLINE`` is
  in force in ``huggingface_hub`` (it is read at import time, so the process
  must set it before importing transformers) and loads with
  ``local_files_only=True``;
* the directory must carry the pinned revision marker written at download.

Generation is greedy when ``temperature <= 0`` (the benchmark always uses 0).
Hybrid-thinking chat templates are rendered with ``enable_thinking=False`` and
any ``<think>...</think>`` block that still appears is removed from the answer.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mao.providers.llm.base import LocalEgressRefused, ProviderResponse

REVISION_MARKER = "W8_PINNED_REVISION"
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL)


def offline_in_force() -> bool:
    """True iff huggingface_hub will refuse network access in this process."""
    if os.environ.get("HF_HUB_OFFLINE", "") not in ("1", "true", "True", "YES", "yes"):
        return False
    try:
        from huggingface_hub import constants
    except ImportError:  # pragma: no cover - installed in this project
        return True
    return bool(getattr(constants, "HF_HUB_OFFLINE", False))


def strip_thinking(text: str) -> str:
    text = _THINK.sub("", text)
    return _OPEN_THINK.sub("", text).strip()


class LocalHFChatProvider:
    """ChatProvider over one pinned local causal LM, on CPU."""

    name = "hf-local"

    def __init__(self, *, model_id: str, revision: str, model_dir: Path | str,
                 torch_threads: int | None = None, dtype: str = "float32") -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"{model_id}: revision must be an exact 40-hex commit, got {revision!r}")
        self.model_id = model_id
        self.revision = revision
        self.model_dir = Path(model_dir)
        self.torch_threads = torch_threads
        self.dtype = dtype
        self._model: Any = None
        self._tokenizer: Any = None

    # -- loading -------------------------------------------------------------

    def load(self) -> None:
        if self._model is not None:
            return
        if not offline_in_force():
            raise LocalEgressRefused(
                "HF_HUB_OFFLINE is not in force in this process; set HF_HUB_OFFLINE=1 before "
                "importing transformers. Local inference performs no network egress."
            )
        marker = self.model_dir / REVISION_MARKER
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != self.revision:
            raise LocalEgressRefused(
                f"{self.model_dir} does not carry pinned revision {self.revision} (marker {REVISION_MARKER})"
            )
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.torch_threads:
            torch.set_num_threads(int(self.torch_threads))
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir), local_files_only=True, dtype=getattr(torch, self.dtype)
        )
        self._model.eval()

    # -- ChatProvider --------------------------------------------------------

    def _render(self, messages: list[dict]) -> str:
        try:
            return str(self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            ))
        except TypeError:  # pragma: no cover - templates without the switch
            return str(self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    def complete(self, *, model_id: str, messages: list[dict], temperature: float,
                 max_tokens: int) -> ProviderResponse:
        if model_id != self.model_id:
            raise ValueError(f"this provider serves {self.model_id!r} only, not {model_id!r}")
        self.load()
        import torch

        prompt = self._render(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        n_in = int(inputs["input_ids"].shape[1])
        kwargs: dict[str, Any] = {"max_new_tokens": int(max_tokens)}
        if temperature <= 0:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(do_sample=True, temperature=float(temperature))
        pad = self._tokenizer.pad_token_id
        if pad is None:
            pad = self._tokenizer.eos_token_id
        with torch.inference_mode():
            output = self._model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                          pad_token_id=pad, **kwargs)
        new = output[0][n_in:]
        n_out = int(new.shape[0])
        eos = self._model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
        finished = n_out > 0 and int(new[-1]) in eos_ids
        text = strip_thinking(self._tokenizer.decode(new, skip_special_tokens=True))
        return ProviderResponse(text=text, input_tokens=n_in, output_tokens=n_out,
                                truncated=(not finished) and n_out >= int(max_tokens))

    def stream(self, *, model_id: str, messages: list[dict], temperature: float,
               max_tokens: int) -> Iterator[str]:
        yield self.complete(model_id=model_id, messages=messages, temperature=temperature,
                            max_tokens=max_tokens).text


__all__ = ["REVISION_MARKER", "LocalEgressRefused", "LocalHFChatProvider", "offline_in_force", "strip_thinking"]

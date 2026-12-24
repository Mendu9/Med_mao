"""W8 candidate set: pinned IDENT-1 identities and the benchmark-only ModelRegistry.

Hosted candidates are reached ONLY through ``mao.providers.gateway.complete``
with a ``ModelRegistry(records=..., role_bindings=...)`` built here and swapped
in for the duration of one arm (:func:`benchmark_registry`). Production
``_DEFAULT_BINDINGS`` are never edited. Local candidates are served by
:class:`mao.providers.llm.local_hf.LocalHFChatProvider` from the artifact cache.
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mao.artifacts.resolve import artifact_cache_root
from mao.benchmarks.static_router.identity import IdentityError, format_model
from mao.providers.registry import (
    BENCHMARK_CANDIDATES,
    ModelRecord,
    ModelRegistry,
    ModelRole,
    ModelStatus,
    production_records,
)

#: Date of the live models.list probe (reports/w8/reachability.json) that
#: verified the hosted ids; hosted models have no immutable revision.
HOSTED_VERIFIED = "2026-09-27"
HOSTED_SNAPSHOT = f"groq-live:verified={HOSTED_VERIFIED}"

#: Declared hosted candidates (arm -> model id). The incumbent fast binding and
#: the strong LLM are the production records; gpt-oss-20b is IDM-1 non-bound.
HOSTED = {
    "SLM_HOSTED_QWEN": "qwen/qwen3.8-27b",
    "SLM_HOSTED_OSS20B": "openai/gpt-oss-20b",
    "LLM": "openai/gpt-oss-120b",
}
#: Declared local candidates (arm -> model id).
LOCAL = {
    "SLM_LOCAL_MINICPM": "openbmb/MiniCPM5-1B",
    "SLM_LOCAL_QWEN06": "Qwen/Qwen3-0.6B",
}

_HOSTED_META: dict[str, dict[str, Any]] = {
    "qwen/qwen3.8-27b": {
        "license": "provider-terms:groq (open weights upstream; hosted snapshot)",
        "capabilities": ("text", "vision", "json_output", "tools"),
        "source_url": "https://console.groq.com/docs/models",
    },
    "openai/gpt-oss-120b": {
        "license": "provider-terms:groq (open weights apache-2.0 upstream)",
        "capabilities": ("text", "json_output", "tools", "reasoning"),
        "source_url": "https://console.groq.com/docs/models",
    },
}


def all_records() -> dict[str, ModelRecord]:
    """Every record a W8 arm may name, production and non-bound, keyed by model id."""
    return {r.model_id: r for r in (*production_records(), *BENCHMARK_CANDIDATES)}


def candidate_record(model_id: str) -> ModelRecord:
    """The record with IDM-1 metadata filled for production hosted models (copy, not mutation)."""
    from dataclasses import replace

    record = all_records()[model_id]
    if record.status is not ModelStatus.ACTIVE:
        raise LookupError(f"{model_id} is not active")
    if record.provider == "groq" and not record.revision:
        meta = _HOSTED_META.get(model_id, {})
        record = replace(record, revision=HOSTED_SNAPSHOT, license=meta.get("license", ""),
                         capabilities=tuple(meta.get("capabilities", ())), source_url=meta.get("source_url", ""))
    return record


def identity(model_id: str) -> str:
    """IDENT-1 identity of a candidate; refuses a floating (unpinned) record."""
    record = candidate_record(model_id)
    return format_model(record.provider, record.model_id, record.revision)


def identity_of_record(record: ModelRecord) -> str:
    if not record.revision:
        raise IdentityError(f"floating model name refused: {record.provider}/{record.model_id}")
    return format_model(record.provider, record.model_id, record.revision)


def benchmark_registry(model_id: str, role: ModelRole) -> ModelRegistry:
    """A registry that binds *role* to *model_id* and nothing else (no fallback walk)."""
    record = all_records()[model_id]
    if record.provider != "groq":
        raise ValueError(f"{model_id} is not a hosted candidate")
    from dataclasses import replace

    return ModelRegistry(records={model_id: replace(record, fallbacks=())}, role_bindings={role: model_id})


@contextlib.contextmanager
def bound(model_id: str, role: ModelRole) -> Iterator[ModelRegistry]:
    """Swap the gateway's process registry for a benchmark-only one, restoring it after.

    The gateway exposes no setter (its file is a frozen interface); it reads the
    module global ``_registry`` through ``registry()``, which is exactly the
    seam ``reset_registry`` already uses.
    """
    from mao.providers import gateway

    previous = gateway._registry
    registry = benchmark_registry(model_id, role)
    gateway._registry = registry
    try:
        yield registry
    finally:
        gateway._registry = previous


def slug(record: ModelRecord) -> str:
    return record.model_id.replace("/", "--").lower()


def local_model_dir(record: ModelRecord) -> Path:
    if record.provider != "hf-local":
        raise ValueError(f"{record.model_id} is not a local candidate")
    return artifact_cache_root() / "w8" / "models" / record.model_id.replace("/", "--") / record.weights_revision


_LOCAL_JUSTIFICATION = {
    "openbmb/MiniCPM5-1B": (
        "Newest (2026-05) Apache-2.0 dense instruct model <= 2B on the Hub that the installed transformers "
        "4.57.1 runs natively (LlamaForCausalLM, no remote code); hybrid thinking switchable off; 1.08B params."
    ),
    "Qwen/Qwen3-0.6B": (
        "Apache-2.0 instruct model from a second, independent family (Qwen3, hybrid thinking switchable off), "
        "natively supported (Qwen3ForCausalLM, no remote code); 0.75B params. Chosen over ibm-granite/"
        "granite-4.0-1b (Apache-2.0, 1.63B), which was downloaded and smoke-tested at M80 and decoded several "
        "times slower than both chosen models in the same smoke test, making the declared local workload "
        "infeasible in the wave (feasibility observation on a contended CPU, not a latency measurement; "
        "latency is Join-owned). The newer Qwen3.5 small models need a "
        "transformers upgrade (model_type qwen3_5 unsupported by the installed 4.57.1); no new dependency."
    ),
}
_PARAMS = {"openbmb/MiniCPM5-1B": 1_080_632_832, "Qwen/Qwen3-0.6B": 751_632_384}


def candidate_manifest(record: ModelRecord, files: dict[str, Any]) -> dict[str, Any]:
    """The `manifests/candidates/model.*.json` body for one benchmark candidate."""
    body = asdict(record)
    body["modality"] = record.modality.value
    body["status"] = record.status.value
    body["capabilities"] = list(record.capabilities)
    body["fallbacks"] = list(record.fallbacks)
    manifest: dict[str, Any] = {
        "schema": "mao.w8.candidate/1.0.0",
        "identity": identity_of_record(record),
        "bound_to_production_role": False,
        "record": body,
    }
    if record.provider == "hf-local":
        params = _PARAMS[record.model_id]
        manifest["local"] = {
            "parameters": params,
            "justification": _LOCAL_JUSTIFICATION[record.model_id],
            "licence_source": f"model card YAML 'license: apache-2.0' at {record.weights_revision} (read 2026-09-27)",
            "ram_estimate_gb_fp32": round(params * 4 / 1e9 + 0.5, 1),
            "disk_bytes": sum(int(f["bytes"]) for f in files.values()),
            "cache_dir": "<artifact cache>/w8/models/" + record.model_id.replace("/", "--") + "/"
                         + record.weights_revision,
            "inference": "CPU, float32, greedy, HF_HUB_OFFLINE=1, local_files_only=True",
            "files": files,
            "new_pip_dependency": False,
        }
    return manifest


__all__ = [
    "HOSTED", "HOSTED_SNAPSHOT", "LOCAL", "all_records", "benchmark_registry", "bound", "candidate_manifest",
    "candidate_record", "identity", "identity_of_record", "local_model_dir", "slug",
]

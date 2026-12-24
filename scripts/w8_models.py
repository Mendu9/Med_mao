"""W8 / M80: download each pinned local SLM candidate ONCE into the artifact cache.

``python -m scripts.w8_models download`` fetches every ``hf-local`` record in
``mao.providers.registry.BENCHMARK_CANDIDATES`` at its exact 40-hex revision into
``<artifact cache>/w8/models/<repo>/<revision>/`` (never into Git), writes the
revision marker the local provider checks, and records file sizes and sha256
digests into ``manifests/candidates/model.<slug>.json``.

``python -m scripts.w8_models manifests`` rewrites the candidate manifests for
every benchmark candidate (hosted and local) from the registry and the cache.
Inference later runs with HF_HUB_OFFLINE=1; this is the only step that touches
the Hub for weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

MANIFESTS = _REPO_ROOT / "manifests" / "candidates"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("download", "manifests"))
    args = parser.parse_args(argv)

    from mao.benchmarks.static_router.candidates import candidate_manifest, local_model_dir, slug
    from mao.providers.llm.local_hf import REVISION_MARKER
    from mao.providers.registry import BENCHMARK_CANDIDATES

    if args.step == "download":
        from huggingface_hub import snapshot_download

        for record in BENCHMARK_CANDIDATES:
            if record.provider != "hf-local":
                continue
            target = local_model_dir(record)
            marker = target / REVISION_MARKER
            if marker.is_file() and marker.read_text(encoding="utf-8").strip() == record.weights_revision:
                print(f"{record.model_id}: already present at {target}")
                continue
            target.mkdir(parents=True, exist_ok=True)
            snapshot_download(record.model_id, revision=record.weights_revision, local_dir=str(target),
                              allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.md"])
            marker.write_text(record.weights_revision + "\n", encoding="utf-8")
            print(f"{record.model_id}: downloaded to {target}")

    from mao.benchmarks.static_router.candidates import candidate_record
    from mao.benchmarks.static_router.spec import ARM_MODEL

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for model_id in sorted(set(ARM_MODEL.values())):
        record = candidate_record(model_id)
        files: dict[str, Any] = {}
        if record.provider == "hf-local":
            target = local_model_dir(record)
            for path in sorted(target.rglob("*")):
                if path.is_file() and ".cache" not in path.parts and path.name != REVISION_MARKER:
                    files[path.relative_to(target).as_posix()] = {"bytes": path.stat().st_size, "sha256": _sha(path)}
        manifest = candidate_manifest(record, files)
        out = MANIFESTS / f"model.{slug(record)}.json"
        out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(_REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

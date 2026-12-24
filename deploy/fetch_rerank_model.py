"""Build step: put the public demo's pinned reranker in the image, so no request ever downloads it.

    python deploy/fetch_rerank_model.py DIRECTORY

The model, its commit and its weights' sha256 come from `mao.rag.reranker_registry` (the spec
`mao.public_search.rerank.SPEC_ID` names). At runtime `MAO_RERANK_MODEL_DIR` names the directory, and
the reranker reads the model from there only.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOKENIZER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "vocab.txt"]


def _spec():
    from mao.public_search import rerank
    from mao.rag import reranker_registry

    return reranker_registry.get_spec(rerank.SPEC_ID)


def _expected_sha256() -> str:
    return _spec().pin.weights_sha256


def main(directory: str) -> None:
    spec = _spec()
    files = [*TOKENIZER_FILES, spec.weights_file]
    snapshot_download(spec.pin.model_id, revision=spec.pin.revision, local_dir=directory, allow_patterns=files)
    missing = [name for name in files if not (Path(directory) / name).is_file()]
    if missing:
        raise SystemExit(f"the reranker is incomplete: {', '.join(missing)}")
    digest = hashlib.sha256((Path(directory) / spec.weights_file).read_bytes()).hexdigest()
    if digest != _expected_sha256():
        raise SystemExit(f"the reranker's weights do not match the pinned sha256 ({digest})")


if __name__ == "__main__":
    main(sys.argv[1])

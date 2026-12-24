"""Build step: put the pinned NLI model in the image, so the entailment check never depends on a download.

    python deploy/fetch_nli_model.py DIRECTORY

The check withholds every evidence answer while its model is missing, so the image ships it. The model
and its commit are read from ``mao.core.config``; at runtime ``MAO_NLI_MODEL_DIR`` names the directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

FILES = ["config.json", "model.safetensors", "spm.model", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "added_tokens.json"]


def main(directory: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from huggingface_hub import snapshot_download

    from mao.core.config import NLI_MODEL, NLI_MODEL_REVISION

    snapshot_download(NLI_MODEL, revision=NLI_MODEL_REVISION, local_dir=directory, allow_patterns=FILES)
    missing = [name for name in FILES if not (Path(directory) / name).is_file()]
    if missing:
        raise SystemExit(f"the NLI model is incomplete: {', '.join(missing)}")


if __name__ == "__main__":
    main(sys.argv[1])

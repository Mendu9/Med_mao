"""P11 M-5: store the public Space's saved example searches from the final search code.

Runs each question of ``scripts/p11_saved_questions.json`` through ``mao.public_search.respond.answer`` exactly as
the Space does (live NCBI, the library read from Qdrant Cloud with a read-only key, no model: any model call fails
the run), and writes ``mao/data/saved_searches.json`` with the date and the commit it ran at.

Refuses to run unless:

* ``QDRANT_API_KEY`` is a read-only key (its ``access`` claim is ``r``);
* the search code (``mao/``) has no uncommitted change, so the stored commit is the code that produced the store;
* every search reached PubMed (a search PubMed could not serve is not a fit example).

Usage: ``python scripts/store_saved_searches.py`` with QDRANT_API_KEY and QDRANT_CLUSTER_ENDPOINT set.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "scripts" / "p11_saved_questions.json"
STORE = ROOT / "mao" / "data" / "saved_searches.json"

SPACE_ENV = {
    "MAO_HOSTED_SPACE": "1", "DATABASE_URL": "", "REDIS_URL": "",
    "MAO_DISABLE_MEM0": "1", "LANGCHAIN_TRACING_V2": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
}


def key_access(key: str) -> object:
    """The ``access`` claim of a Qdrant JWT API key, or None when it is not one."""
    try:
        payload = key.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))).get("access")
    except (IndexError, ValueError, AttributeError):
        return None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _code_commit() -> str:
    changed = [line for line in _git("status", "--porcelain", "--", "mao").splitlines()
               if not line.endswith("mao/data/saved_searches.json")]
    if changed:
        sys.exit(f"uncommitted changes under mao/: {changed}")
    return _git("rev-parse", "HEAD")


class _RefusesModels:
    name = "refuses"

    def complete(self, **_: object) -> None:
        raise AssertionError("a model was called on the public search path")


def run(questions: list[str]) -> list[dict]:
    from mao.core.workspace import collection_suffix
    from mao.providers import gateway
    from mao.public_search import respond
    from mao.rag.retrieval import hybrid

    if collection_suffix():
        # A worktree qualifies collection names with its suffix; the Space reads the primary name.
        hybrid.qualify_collection = lambda base: base
    gateway.set_provider(_RefusesModels())
    out = []
    for question in questions:
        result = respond.answer(question)
        search = result["metadata"]["evidence_search"]
        print(f"{search['pubmed']:>11} {len(search['studies'])} | {search['library']:>11} "
              f"{len(search['passages'])} | {question}", flush=True)
        if search["pubmed"] != "shown" or search["library"] == "unavailable":
            sys.exit(f"not a fit example (PubMed {search['pubmed']}, library {search['library']}): {question}")
        out.append({"question": question, "response": result["response"], "evidence_search": search})
    return out


def main() -> None:
    if key_access(os.environ.get("QDRANT_API_KEY", "")) != "r":
        sys.exit("QDRANT_API_KEY must be a read-only key (access claim 'r')")
    os.environ.update(SPACE_ENV)
    commit = _code_commit()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    store = {
        "purpose": "P11 M-5: saved example searches, shown at once on the public Space as they were on this date.",
        "stored": date.today().isoformat(),
        "code": commit,
        "searches": run(questions),
    }
    STORE.write_text(json.dumps(store, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"stored {len(store['searches'])} searches at {commit[:7]}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()

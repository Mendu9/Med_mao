"""The shipped word list: what both retrieval tiers build the sparse query from, checked against the package's pin.

It is the corpus's vocabulary, not its text: the papers themselves are not in the repository.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from mao.rag.retrieval import hybrid, pipeline, replica, replica_identity, sparse

ROOT = Path(__file__).resolve().parents[2]
#: Package 1.0.0. The word list is checked against the package; it is not part of it.
PACKAGE_DIGEST = "b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25"


@pytest.fixture(autouse=True)
def fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """No vocabulary cached by an earlier test."""
    monkeypatch.setattr(sparse, "_verified_texts", None)
    monkeypatch.setattr(hybrid, "_vocabulary", None)
    monkeypatch.setattr(hybrid, "_vocabulary_for", None)


@pytest.fixture
def package() -> Any:
    return pipeline.promoted_package()


def _words() -> list[str]:
    return sparse.VOCABULARY_PATH.read_bytes().decode("utf-8").split("\n")[:-1]


def test_the_shipped_list_is_the_promoted_packages_vocabulary(package) -> None:
    vocab = hybrid._package_vocabulary(package)
    assert len(vocab) == len(_words()) == 166_365
    assert package.digest == PACKAGE_DIGEST


def test_it_is_a_sorted_list_of_single_words_and_not_documents() -> None:
    words = _words()
    assert words == sorted(set(words)) and not any(w.split() != [w] for w in words)


def test_the_repository_carries_the_list_and_not_the_papers() -> None:
    tracked = subprocess.run(["git", "ls-files", "mao/data"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    assert "mao/data/corpus_v1_vocabulary.txt" in tracked and "mao/data/corpus_v1_sparse.json" not in tracked


def test_a_windows_checkout_of_it_still_verifies(package, tmp_path, monkeypatch) -> None:
    copy = tmp_path / "v.txt"
    copy.write_bytes(sparse.VOCABULARY_PATH.read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(sparse, "VOCABULARY_PATH", copy)
    assert hybrid._package_vocabulary(package)


def test_it_does_not_follow_the_data_dir() -> None:
    assert sparse.VOCABULARY_PATH == ROOT / "mao" / "data" / "corpus_v1_vocabulary.txt"


CHANGES = {
    "a-word-removed": lambda w: w[:100] + w[101:],
    "a-word-added": lambda w: [*w, "zzzz-not-in-the-corpus"],
    "a-word-changed": lambda w: [*w[:100], w[100] + "x", *w[101:]],
    "emptied": lambda w: [],
    "not-utf-8": bytes([255, 254]),
    "absent": None,
}


@pytest.fixture(params=CHANGES, ids=list(CHANGES))
def changed(request, tmp_path, monkeypatch) -> None:
    path = tmp_path / "v.txt"
    if (change := CHANGES[request.param]) is not None:
        path.write_bytes(change if isinstance(change, bytes) else ("\n".join(change(_words())) + "\n").encode())
    monkeypatch.setattr(sparse, "VOCABULARY_PATH", path)


def test_a_changed_list_refuses_tier_one_before_the_cluster_is_touched(changed, package, monkeypatch) -> None:
    def no_client() -> Any:
        raise AssertionError("a client was built before the vocabulary was verified")

    monkeypatch.setattr(hybrid, "_read_client", no_client)
    with pytest.raises(hybrid.PackageServingError):
        hybrid.native_hybrid_search("amyloid", package, 10)


def test_a_changed_list_refuses_the_replica_at_verification_and_at_the_query(changed, package) -> None:
    with pytest.raises(hybrid.PackageServingError):
        replica_identity._check_this_process(package)
    with pytest.raises(hybrid.PackageServingError):
        replica._query_vectors("amyloid", package)

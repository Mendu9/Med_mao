"""Owner rulings on the dev benchmark (2026-12-18), point 7: the reranker on the public path is pinned, and its
model card's public-domain notice is recorded in the third-party notices.

The card at the pinned revision declares `license: other`, `license_name: public-domain`, `license_link: LICENSE`;
the LICENSE file it links is empty. The record says exactly that, so a reader can check it against the card.
"""
from __future__ import annotations

from pathlib import Path

from mao.public_search import rerank
from mao.rag import reranker_registry

REPO = Path(__file__).resolve().parents[2]
SPEC = reranker_registry.REGISTRY[rerank.SPEC_ID]
CARD_SHA256 = "8ab1ceed3beea346789e0b9cd7e04d6373dcf8b738fb63b996c7d97bb25df2ec"


def test_the_public_reranker_is_the_pinned_medcpt_revision() -> None:
    assert SPEC.pin.model_id == "ncbi/MedCPT-Cross-Encoder"
    assert SPEC.pin.revision == "71caf65d4927987813984f54c284405a13fcca49"
    assert SPEC.pin.weights_sha256 == "61d5ccd48869e03500544525fc231641d7daa9ba267b202c82724750038dc1e0"


def test_the_registry_records_the_cards_public_domain_notice() -> None:
    assert "UNVERIFIED" not in SPEC.license
    assert "public-domain" in SPEC.license
    assert CARD_SHA256 in SPEC.license_source


def test_the_third_party_notices_record_the_reranker() -> None:
    text = (REPO / "LICENSES.md").read_text(encoding="utf-8")
    for needed in (SPEC.pin.model_id, SPEC.pin.revision, SPEC.pin.weights_sha256, "public-domain", CARD_SHA256,
                   "National Library of Medicine"):
        assert needed in text, needed

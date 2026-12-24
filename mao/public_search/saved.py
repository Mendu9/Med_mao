"""P11 M-5: the saved example searches the public Space shows at once, from the committed store only.

`scripts/store_saved_searches.py` writes `mao/data/saved_searches.json` from the final search code: the question,
the text `respond.answer` gave and its `evidence_search` records, with the date and the commit. Nothing here sends a
request, so the examples still show when PubMed, the library or the API is down. A missing or broken store shows
nothing (and is logged); it never fails the page.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STORE = Path(__file__).resolve().parents[1] / "data" / "saved_searches.json"
LABEL = "Saved search"
INTRO = ("Example searches, saved on the date shown: each is the result this demo gave then, not a live search. "
         "PubMed and the library may give different results today.")


@dataclass(frozen=True)
class Store:
    stored: str
    searches: tuple[dict[str, Any], ...]


def load(path: Path = STORE) -> Store | None:
    """The saved searches, or None when the store is missing or not in the stored form."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stored = str(data["stored"])
        date.fromisoformat(stored)
        searches = tuple(data["searches"])
        if not searches or not all(isinstance(s.get("question"), str) and isinstance(s.get("response"), str)
                                   for s in searches):
            raise ValueError("no searches in the stored form")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.error("saved searches not shown: %s", type(exc).__name__)
        return None
    return Store(stored=stored, searches=searches)


def heading(store: Store, entry: dict[str, Any]) -> str:
    return f"{LABEL} ({store.stored}): {entry['question']}"

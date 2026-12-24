"""Strict output parsers for model arms (declared at M80, identical for every model arm).

JSON roles: after removing at most ONE enclosing markdown code fence, the answer
must be exactly one JSON object with the role's schema. Anything else (prose
around the object, a missing key, a wrong type, an unknown label, a
non-verbatim quote) is a structured-output failure with a named reason, and is
an escalation trigger.

ROUTE: the production router's rule (``mao.agents.router._classify``): the
first whitespace token that, stripped of punctuation, is an intent label.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from mao.benchmarks.static_router.spec import EXTRACT_TYPES, ROUTE_LABELS

_FENCE = re.compile(r"^```[A-Za-z]*\s*\n?(.*?)\n?```$", re.DOTALL)
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Parsed:
    ok: bool
    value: Any = None
    reason: str = "ok"            # failure taxonomy token
    notes: dict[str, int] = field(default_factory=dict)


def _json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    body = text.strip()
    if not body:
        return None, "empty"
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    if not (body.startswith("{") and body.endswith("}")):
        return None, "not_a_json_object"
    try:
        value = json.loads(body)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(value, dict):
        return None, "not_a_json_object"
    return value, "ok"


def parse_route(text: str) -> Parsed:
    raw = text.strip().lower()
    if not raw:
        return Parsed(False, None, "empty")
    for token in raw.split():
        clean = token.strip(".,!?:;\"'")
        if clean in ROUTE_LABELS:
            return Parsed(True, clean)
    return Parsed(False, None, "label_outside_set")


def parse_rewrite(text: str) -> Parsed:
    obj, reason = _json_object(text)
    if obj is None:
        return Parsed(False, None, reason)
    query = obj.get("query")
    if set(obj) != {"query"} or not isinstance(query, str):
        return Parsed(False, None, "schema_mismatch")
    query = _WS.sub(" ", query).strip()
    if not query or len(query) > 600:
        return Parsed(False, None, "empty_or_overlong_query")
    return Parsed(True, query)


def _occurrences(text: str, surface: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if not surface:
        return spans
    pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(surface) + r"(?![A-Za-z0-9])")
    for match in pattern.finditer(text):
        spans.append((match.start(), match.end()))
    return spans


def parse_extract(answer: str, source_text: str) -> Parsed:
    """Mentions as (start, end, type). A listed surface maps to all its whole-word occurrences.

    Item validity is the JSON/schema check. A listed entity that does not occur
    verbatim in the text, or has an unknown type, is dropped and counted
    (``notes``); it does not invalidate the item.
    """
    obj, reason = _json_object(answer)
    if obj is None:
        return Parsed(False, None, reason)
    entities = obj.get("entities")
    if set(obj) != {"entities"} or not isinstance(entities, list):
        return Parsed(False, None, "schema_mismatch")
    mentions: dict[tuple[int, int], str] = {}
    not_verbatim = bad_type = 0
    for entity in entities:
        if not (isinstance(entity, dict) and isinstance(entity.get("text"), str) and isinstance(entity.get("type"), str)):
            return Parsed(False, None, "schema_mismatch")
        etype = entity["type"].strip().upper()
        if etype not in EXTRACT_TYPES:
            bad_type += 1
            continue
        spans = _occurrences(source_text, entity["text"].strip())
        if not spans:
            not_verbatim += 1
            continue
        for span in spans:
            mentions.setdefault(span, etype)
    value = sorted((s, e, t) for (s, e), t in mentions.items())
    return Parsed(True, value, "ok", {"not_verbatim": not_verbatim, "unknown_type": bad_type,
                                     "listed": len(entities)})


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def parse_evidence(answer: str, passage: str, sentences: list[tuple[int, int]]) -> Parsed:
    """Selected sentence indices. A non-verbatim quote invalidates the item (contract)."""
    obj, reason = _json_object(answer)
    if obj is None:
        return Parsed(False, None, reason)
    quotes = obj.get("quotes")
    if set(obj) != {"quotes"} or not isinstance(quotes, list) or not all(isinstance(q, str) for q in quotes):
        return Parsed(False, None, "schema_mismatch")
    normalised = _norm(passage)
    offsets = _normalised_offsets(passage)
    chosen: set[int] = set()
    for quote in quotes:
        q = _norm(quote)
        if not q:
            continue
        at = normalised.find(q)
        if at < 0:
            return Parsed(False, None, "non_verbatim_quote")
        start, end = offsets[at], offsets[at + len(q) - 1] + 1
        for index, (left, right) in enumerate(sentences):
            if left < end and start < right:
                chosen.add(index)
    return Parsed(True, sorted(chosen))


def _normalised_offsets(text: str) -> list[int]:
    """For each char of ``_norm(text)``, its offset in *text*."""
    out: list[int] = []
    stripped_start = len(text) - len(text.lstrip())
    previous_space = False
    for i in range(stripped_start, len(text)):
        ch = text[i]
        if ch.isspace():
            if previous_space:
                continue
            previous_space = True
            out.append(i)
        else:
            previous_space = False
            out.append(i)
    # _norm also strips trailing whitespace
    normalised_length = len(_norm(text))
    return out[:normalised_length]


def parse_verify(answer: str) -> Parsed:
    obj, reason = _json_object(answer)
    if obj is None:
        return Parsed(False, None, reason)
    if set(obj) != {"supports"} or not isinstance(obj["supports"], bool):
        return Parsed(False, None, "schema_mismatch")
    return Parsed(True, "yes" if obj["supports"] else "no")


__all__ = ["Parsed", "parse_evidence", "parse_extract", "parse_rewrite", "parse_route", "parse_verify"]

"""Selectors: address a value in a JSON document by keys and unique list matches, yielding a pointer.

A selector is a list of steps. A string or int step is a key/index; a mapping step selects the ONE
element of a list whose fields equal the mapping (zero or several matches is an error, never a
guess). Resolution returns the value and the concrete RFC 6901 pointer, which is what records store.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class SelectorError(ValueError):
    """A selector does not resolve to exactly one value."""


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def resolve(doc: Any, selector: Sequence[Any]) -> tuple[Any, str]:
    node = doc
    pointer = ""
    for step in selector:
        if isinstance(step, Mapping):
            if not isinstance(node, list):
                raise SelectorError(f"match step {dict(step)} applied to a {type(node).__name__} at {pointer or '/'}")
            hits = [i for i, item in enumerate(node) if isinstance(item, Mapping)
                    and all(item.get(k) == v for k, v in step.items())]
            if len(hits) != 1:
                raise SelectorError(f"match {dict(step)} at {pointer or '/'} found {len(hits)} elements, need 1")
            node = node[hits[0]]
            pointer += f"/{hits[0]}"
        elif isinstance(step, int) and isinstance(node, list):
            if not 0 <= step < len(node):
                raise SelectorError(f"index {step} out of range at {pointer or '/'}")
            node = node[step]
            pointer += f"/{step}"
        elif isinstance(node, Mapping) and str(step) in node:
            node = node[str(step)]
            pointer += f"/{_escape(str(step))}"
        else:
            raise SelectorError(f"no key {step!r} at {pointer or '/'}")
    return node, pointer


__all__ = ["SelectorError", "resolve"]

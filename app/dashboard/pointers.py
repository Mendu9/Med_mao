"""JSON pointers (RFC 6901) with one extension: a ``[key=value&&key=value]`` segment selects the single list
element whose fields equal those values. Resolution returns the value and the concrete index pointer, so the bundle records an
exact RFC 6901 location that anyone can re-read from the pinned blob.
"""
from __future__ import annotations

from typing import Any


class PointerError(LookupError):
    """A pointer does not resolve to exactly one value."""


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _select(items: list[Any], selector: str, at: str) -> int:
    pairs = [part.split("=", 1) for part in selector.split("&&")]
    if any(len(p) != 2 for p in pairs):
        raise PointerError(f"{at}: selector [{selector}] is not key=value[&&key=value...]")
    wanted = dict(pairs)
    hits = [i for i, item in enumerate(items)
            if isinstance(item, dict) and all(str(item.get(k)) == v for k, v in wanted.items())]
    if len(hits) != 1:
        raise PointerError(f"{at}: selector [{selector}] matched {len(hits)} elements, need exactly 1")
    return hits[0]


def _segments(pointer: str) -> list[str]:
    """Split on '/', keeping a ``[...]`` selector whole (its values may contain '/')."""
    out, rest = [], pointer[1:]
    while True:
        if rest.startswith("["):
            end = rest.find("]")
            if end < 0:
                raise PointerError(f"unclosed selector in {pointer!r}")
            out.append(rest[:end + 1])
            rest = rest[end + 1:]
            if not rest:
                return out
            if not rest.startswith("/"):
                raise PointerError(f"selector must end a segment in {pointer!r}")
            rest = rest[1:]
            continue
        head, sep, rest = rest.partition("/")
        out.append(head)
        if not sep:
            return out


def resolve(document: Any, pointer: str) -> tuple[Any, str]:
    """Value at *pointer* and the concrete RFC 6901 pointer that reached it."""
    if pointer == "":
        return document, ""
    if not pointer.startswith("/"):
        raise PointerError(f"pointer {pointer!r} must start with '/'")
    node, concrete = document, []
    for raw in _segments(pointer):
        at = "/" + "/".join(concrete)
        if raw.startswith("[") and raw.endswith("]"):
            if not isinstance(node, list):
                raise PointerError(f"{at}: selector on a non-list")
            index = _select(node, raw[1:-1], at)
            node, concrete = node[index], [*concrete, str(index)]
            continue
        token = _unescape(raw)
        if isinstance(node, list):
            if not token.isdigit() or int(token) >= len(node):
                raise PointerError(f"{at}: no index {token}")
            node = node[int(token)]
        elif isinstance(node, dict):
            if token not in node:
                raise PointerError(f"{at}: no key {token!r}")
            node = node[token]
        else:
            raise PointerError(f"{at}: cannot descend into a scalar")
        concrete.append(_escape(token))
    return node, "/" + "/".join(concrete)


__all__ = ["PointerError", "resolve"]

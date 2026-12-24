"""EV-0 systems under test: the current boundary and the declared candidates C1, C2 (evaluation only).

Candidates are applied by monkeypatching for the duration of a measurement; no production module is edited.

* ``baseline``: ``mao.trust.inputs.boundary`` as shipped (p3/entry + E1/E2).
* ``c1``: the caller-named exact pass becomes word-bounded (P3E-F1 candidate fix); everything else unchanged.
* ``c2``: C1 plus a maintained local NER (spaCy ``en_core_web_sm``, offline) replacing PERSON entities in the
  de-identified output with ``[NAME]`` (G-12 candidate). Text-level only: it does not emit redaction events, which is a
  disclosed limitation of this candidate's integration.
"""
from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from typing import Any

from mao.trust.inputs import boundary as B

SYSTEMS = ("baseline", "c1", "c2")


def _c1_remove_known_identifiers(text: str, structured: dict[str, str], protection: Any) -> str:
    """`boundary.remove_known_identifiers` with a word-bounded exact pass (otherwise identical)."""
    if not structured:
        return text
    named = sorted(
        ((str(value).strip(), B._STRUCTURED_PLACEHOLDER[key])
         for key, value in ((k.strip().lower().replace(" ", "_").replace("-", "_"), v) for k, v in structured.items())
         if key in B._STRUCTURED_PLACEHOLDER and str(value).strip()),
        key=lambda pair: len(pair[0]), reverse=True)
    for index, (value, placeholder) in enumerate(named):
        text, exact = re.subn(r"(?<!\w)" + re.escape(value) + r"(?!\w)", B._sentinel(index), text)
        variants = 0
        if len(value.split()) > 1:
            text, variants = B._named_variant(value).subn(B._sentinel(index), text)
        if (exact or variants) and protection is not None:
            protection.record_identifier(placeholder.strip("[]"), value, B.InputChannel.STRUCTURED_FIELDS)
    return text


_NLP: Any = None


def _ner_redact(text: str) -> str:
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    out, last = [], 0
    for ent in _NLP(text).ents:
        if ent.label_ == "PERSON" and "[" not in ent.text:
            out.append(text[last:ent.start_char])
            out.append("[NAME]")
            last = ent.end_char
    out.append(text[last:])
    return "".join(out)


@contextlib.contextmanager
def applied(system: str) -> Iterator[None]:
    if system not in SYSTEMS:
        raise ValueError(system)
    saved = {name: getattr(B, name) for name in ("remove_known_identifiers", "protect_channel")}
    try:
        if system in ("c1", "c2"):
            B.remove_known_identifiers = _c1_remove_known_identifiers
        if system == "c2":
            inner = saved["protect_channel"]

            def protect_channel(text: str, channel: Any, **kwargs: Any) -> Any:
                result = inner(text, channel, **kwargs)
                return B.SafeDerivedText(text=_ner_redact(result.text), origin=result.origin, events=result.events)

            B.protect_channel = protect_channel
        yield
    finally:
        for name, fn in saved.items():
            setattr(B, name, fn)


def run(system: str, text: str, structured: dict[str, str]) -> tuple[str | None, bool]:
    """(output text, refused) through the upload boundary (refuse_ambiguity=True), with no request protection bound."""
    with applied(system):
        try:
            result = B.protect_channel(text, B.InputChannel.REPORT, refuse_ambiguity=True, structured=structured)
        except B.AmbiguousDocument:
            return None, True
    return result.text, False

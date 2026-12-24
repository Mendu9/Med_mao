"""Shared Phase-3/4 research bridge, schema ``mao.bridge.research/0.1.0`` (frozen minimum for the first cloud task).

What crosses the bridge is a :class:`PublicResearchRecord`: the canonical identity of one scholarly paper plus the
provenance and licence facts needed to cite and (where permitted) redistribute it. Nothing else. A 0.1.0 record is
for **identity and licence only**: it carries no retraction/correction status, so it must not be used as evidence
until a later version adds that.

Ownership (not implemented here, referenced so no lane re-creates it):

* **C1 document identity.** For a paper in the corpus, ``PaperIdentity.c1_doc_id`` is the PMCID, which is the C1
  ``doc_id`` join key (``mao.corpus``). The bridge adds DOI/PMID for papers outside the corpus; it does not redefine C1.
  DOIs are lower-cased by producers before they enter the bridge (JATS keeps publisher case).
* **C2 chunks / C3 retrieval results / C6 manifests** are unchanged and local; a research artifact refers to a corpus
  document only through ``c1_doc_id`` and to a manifest only by its checksum.
* **Claims and support** use C4 (``mao.schemas.evidence.VerificationStatus``: SUPPORTED, CONTRADICTED,
  INSUFFICIENT, UNVERIFIED). The bridge does not add a second relation vocabulary.
* **Applicability** (dimension-level reason codes) and everything patient-specific are owned by local Phase 3
  (``05_CASE_TO_EVIDENCE_SPEC.md``). A research component never receives protected context and never scores
  applicability to a patient.
* **Runs** use the RE-1 Run/Event contract (``mao.observability.run_event``: terminal states SUCCEEDED / FAILED /
  CANCELLED / NEEDS_HUMAN, failure classes F1–F12).
* **Licence policy** is ``mao.corpus.licensing`` (default REFUSE; UNKNOWN stays UNKNOWN); ``redistributable`` must
  agree with it.

Field meanings that are part of the contract:

* ``provenance.sha256`` is the SHA-256 of the **source content bytes** as retrieved from ``source`` at
  ``source_revision`` (the same digest the C1 source registry records), so a re-fetch can be verified. It is never a
  digest of the record or its metadata.
* ``trust_class`` is the ``mao.trust.classes.TrustClass`` member **name** ``PUBLIC_EVIDENCE``.
* The output of :meth:`PublicResearchRecord.to_dict` is the canonical form: ``from_dict(d).to_dict() == d`` for every
  emitted ``d``. A record keeps the schema label it was declared with.

Validation is exact: values are never coerced (``str()`` of an object is refused, not accepted), identifiers are
ASCII-only and bounded, and every constructor validates itself. :func:`assert_public` is **defense in depth**: it
accepts plain JSON-like values only and refuses protected keys and non-public trust classes; it is not the privacy
wall, which remains the local Safe Handoff boundary.

Compatibility: while the major version is 0, a reader accepts exactly the same name and ``major.minor``; patch
versions are compatible. Unknown fields are refused, never ignored.

This module imports nothing from the trust or patient layers, so it can be exported to a cloud workspace as is; the
deny-lists are checked against the local trust model by local contract tests.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mao.corpus.licensing import decide

BRIDGE_SCHEMA = "mao.bridge.research/0.1.0"
PUBLIC_TRUST_CLASS = "PUBLIC_EVIDENCE"
MAX_DEPTH = 32

_SCHEMA_RE = re.compile(r"\Amao\.bridge\.research/([0-9]+)\.([0-9]+)\.([0-9]+)\Z", re.ASCII)
# Registrant subdivisions such as `10.1000.10/x` are deliberately refused (rare); see the contract.
_DOI_RE = re.compile(r"\A10\.[0-9]{4,9}/[\x21-\x7e]+\Z", re.ASCII)
_DOI_MAX = 300
_PMID_RE = re.compile(r"\A[1-9][0-9]{0,8}\Z", re.ASCII)
_PMCID_RE = re.compile(r"\APMC[1-9][0-9]{0,11}\Z", re.ASCII)
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)
_LICENSE_RE = re.compile(r"\A(?:UNKNOWN|CC0-1\.0|CC-BY(?:-NC)?(?:-ND|-SA)?(?:-[0-9]+\.[0-9]+)?)\Z", re.ASCII)
_YEAR_RE = re.compile(r"\A(?:[0-9]{4})?\Z", re.ASCII)

#: Normalized keys that carry protected patient state (Case-to-Evidence trust classes and their fields).
PROTECTED_KEYS: frozenset[str] = frozenset({
    "patient_fields", "structured_fields", "case_id_internal", "demographics", "chat_history", "report_text",
    "transcript", "transcript_text", "raw_input", "protected_case", "safe_synthesis_context", "attachment_metadata",
    "private_identifiers", "identifiers", "medications", "labs", "vitals", "age_group", "allergies",
})
#: Type names of protected trust and handoff types (informational: any non-plain value is refused anyway).
PROTECTED_TYPE_NAMES: frozenset[str] = frozenset({
    "RawSensitiveInput", "ProtectedCaseContext", "SafeSynthesisContext", "SafeDerivedText", "PrivateIdentifier",
    "ProtectedInput", "RequestProtection", "ExtractedFacts", "SafeHandoff", "EffectiveProjection", "AdmittedFields",
})
_PLAIN_SCALARS = (str, int, float, bool, type(None))


class BridgeError(ValueError):
    """A record or payload does not satisfy the bridge contract (fail closed).

    ``code`` is a stable, reproducible validation code: the same input always yields the same code, so a producer
    can report a rejected paper by code and never treat it as nonexistent. The N-1 refusals carry ``N1_*`` codes;
    every other refusal ``BRIDGE_INVALID``.
    """

    def __init__(self, message: str, code: str = "BRIDGE_INVALID") -> None:
        super().__init__(message)
        self.code = code


def is_compatible(schema: object) -> bool:
    ours, theirs = _SCHEMA_RE.match(BRIDGE_SCHEMA), _SCHEMA_RE.match(schema) if type(schema) is str else None
    if theirs is None or ours is None:
        return False
    return theirs.group(1) == ours.group(1) and (ours.group(1) != "0" or theirs.group(2) == ours.group(2))


def _norm_key(key: str) -> str:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key.strip())
    return re.sub(r"[\s\-]+", "_", snake).lower()


def assert_public(payload: Any, _depth: int = 0) -> None:
    """Defense in depth: refuse anything but plain values, protected keys and non-public trust classes."""
    if _depth > MAX_DEPTH:
        raise BridgeError(f"payload nested deeper than {MAX_DEPTH} levels")
    kind = type(payload)
    if kind in _PLAIN_SCALARS:
        return
    if kind is dict:
        for key, value in payload.items():
            if type(key) is not str:
                raise BridgeError(f"non-string key {type(key).__name__} may not cross the research bridge")
            norm = _norm_key(key)
            if norm in PROTECTED_KEYS:
                raise BridgeError(f"protected key {key!r} may not cross the research bridge")
            if norm == "trust_class" and value != PUBLIC_TRUST_CLASS:
                raise BridgeError(f"trust_class {value!r} is not {PUBLIC_TRUST_CLASS}; protected data may not cross")
            assert_public(value, _depth + 1)
        return
    if kind in (list, tuple):
        for value in payload:
            assert_public(value, _depth + 1)
        return
    protected = [c.__name__ for c in kind.__mro__ if c.__name__ in PROTECTED_TYPE_NAMES]
    what = f"protected trust type {protected[0]!r}" if protected else f"non-plain value of type {kind.__name__!r}"
    raise BridgeError(f"{what} may not cross the research bridge")


def _str(value: object, where: str) -> str:
    if type(value) is not str:
        raise BridgeError(f"{where}: expected a string, got {type(value).__name__}")
    return value


#: N-1 (ratification ruling s.7). Free text that may be displayed refuses control, format, private-use, surrogate,
#: unassigned and line/paragraph-separator characters and is length-capped. Refusal only: accepted text is kept
#: byte-for-byte, so provenance is never silently rewritten.
_TEXT_FORBIDDEN = frozenset({"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"})
#: ZERO WIDTH NON-JOINER / JOINER: legitimate in Persian, Indic and emoji text, but unsupported by the initial pilot
#: (owner directive "Close critical Phase-3 boundaries" s.6) - refused with their own code, never stripped.
_UNSUPPORTED_JOINERS = frozenset("\u200c\u200d")
TEXT_CAPS = {"title": 1000, "journal": 500, "author": 300, "source": 200, "source_revision": 200}
MAX_AUTHORS = 1000
_URL_MAX = 2048
_URL_RE = re.compile(r"\Ahttps://[!-~]+\Z", re.ASCII)


def _free_text(value: object, where: str, cap: int, *, required: bool = False) -> str:
    text = _str(value, where)
    if required and not text.strip():
        raise BridgeError(f"{where}: is required", "N1_TEXT_REQUIRED")
    if len(text) > cap:
        raise BridgeError(f"{where}: {len(text)} characters exceeds the cap of {cap}", "N1_TEXT_TOO_LONG")
    if any(ch in _UNSUPPORTED_JOINERS for ch in text):
        raise BridgeError(f"{where}: contains a zero-width joiner, unsupported by this bridge version",
                          "N1_TEXT_UNSUPPORTED_JOINER")
    if any(unicodedata.category(ch) in _TEXT_FORBIDDEN for ch in text):
        raise BridgeError(f"{where}: contains a control, format or separator character", "N1_TEXT_FORBIDDEN_CHARACTER")
    return text


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise BridgeError(f"{where}: expected a mapping, got {type(value).__name__}")
    return value


def _exact_keys(raw: Mapping[str, Any], required: set[str], optional: set[str], where: str) -> None:
    keys = set(raw)
    unknown = keys - required - optional
    if unknown:
        raise BridgeError(f"{where}: unknown field(s) {sorted(map(str, unknown))}")
    missing = required - keys
    if missing:
        raise BridgeError(f"{where}: missing field(s) {sorted(missing)}")


@dataclass(frozen=True)
class PaperIdentity:
    """Canonical identifiers of one paper. Producers normalize; the bridge only accepts canonical forms."""

    doi: str = ""
    pmid: str = ""
    pmcid: str = ""

    def __post_init__(self) -> None:
        doi, pmid, pmcid = (_str(v, f"identity.{n}") for n, v in (("doi", self.doi), ("pmid", self.pmid),
                                                                   ("pmcid", self.pmcid)))
        if not (doi or pmid or pmcid):
            raise BridgeError("identity: at least one of doi, pmid, pmcid is required")
        if doi and (len(doi) > _DOI_MAX or not _DOI_RE.match(doi) or doi != doi.lower()):
            raise BridgeError(f"identity: doi {doi[:80]!r} is not canonical (lower-case ASCII '10.<registrant>/<suffix>'"
                              f", no control characters, at most {_DOI_MAX} characters)")
        if pmid and not _PMID_RE.match(pmid):
            raise BridgeError(f"identity: pmid {pmid[:40]!r} is not canonical (ASCII digits, no leading zero)")
        if pmcid and not _PMCID_RE.match(pmcid):
            raise BridgeError(f"identity: pmcid {pmcid[:40]!r} is not canonical ('PMC' + up to 12 ASCII digits)")

    @property
    def canonical_key(self) -> str:
        if self.pmcid:
            return f"pmcid:{self.pmcid}"
        if self.doi:
            return f"doi:{self.doi}"
        return f"pmid:{self.pmid}"

    @property
    def c1_doc_id(self) -> str:
        """The C1 corpus ``doc_id`` join key (the PMCID), or ``""`` for a paper with none."""
        return self.pmcid

    def to_dict(self) -> dict[str, str]:
        return {k: v for k, v in (("pmcid", self.pmcid), ("doi", self.doi), ("pmid", self.pmid)) if v}


@dataclass(frozen=True)
class Attribution:
    authors: tuple[str, ...]
    title: str
    journal: str = ""
    year: str = ""

    def __post_init__(self) -> None:
        if type(self.authors) is not tuple:
            raise BridgeError(f"attribution: authors must be a tuple of strings, got {type(self.authors).__name__}")
        if len(self.authors) > MAX_AUTHORS:
            raise BridgeError(f"attribution: {len(self.authors)} authors exceeds the cap of {MAX_AUTHORS}",
                              "N1_TOO_MANY_AUTHORS")
        for author in self.authors:
            _free_text(author, "attribution.authors[]", TEXT_CAPS["author"], required=True)
        _free_text(self.title, "attribution.title", TEXT_CAPS["title"], required=True)
        _free_text(self.journal, "attribution.journal", TEXT_CAPS["journal"])
        if not _YEAR_RE.match(_str(self.year, "attribution.year")):
            raise BridgeError(f"attribution: year {self.year!r} is not a 4-digit year")


@dataclass(frozen=True)
class SourceProvenance:
    source: str
    source_revision: str
    sha256: str
    license_id: str
    redistributable: bool
    attribution: Attribution
    license_url: str = ""

    def __post_init__(self) -> None:
        _free_text(self.source, "provenance.source", TEXT_CAPS["source"], required=True)
        _free_text(self.source_revision, "provenance.source_revision", TEXT_CAPS["source_revision"], required=True)
        if not _SHA256_RE.match(_str(self.sha256, "provenance.sha256")):
            raise BridgeError("provenance: sha256 (of the source content bytes) must be 64 lower-case hex characters")
        if not _LICENSE_RE.match(_str(self.license_id, "provenance.license_id")):
            raise BridgeError(f"provenance: license_id {self.license_id!r} is not a normalized licence identifier")
        url = _str(self.license_url, "provenance.license_url")
        if url and (len(url) > _URL_MAX or not _URL_RE.match(url)):
            raise BridgeError(f"provenance: license_url must be an https URL of printable ASCII, at most {_URL_MAX} "
                              "characters", "N1_LICENSE_URL_INVALID")
        if type(self.redistributable) is not bool:
            raise BridgeError("provenance: redistributable must be a boolean")
        if type(self.attribution) is not Attribution:
            raise BridgeError("provenance: attribution must be an Attribution")
        if decide(self.license_id).redistributable is not self.redistributable:
            raise BridgeError(f"provenance: redistributable={self.redistributable} contradicts the licence policy "
                              f"for {self.license_id} (mao.corpus.licensing)")


@dataclass(frozen=True)
class PublicResearchRecord:
    identity: PaperIdentity
    provenance: SourceProvenance
    schema: str = BRIDGE_SCHEMA
    trust_class: str = PUBLIC_TRUST_CLASS

    def __post_init__(self) -> None:
        if not is_compatible(self.schema):
            raise BridgeError(f"record: schema {self.schema!r} is not compatible with {BRIDGE_SCHEMA}")
        if self.trust_class != PUBLIC_TRUST_CLASS:
            raise BridgeError(f"record: trust_class must be {PUBLIC_TRUST_CLASS}")
        if type(self.identity) is not PaperIdentity or type(self.provenance) is not SourceProvenance:
            raise BridgeError("record: identity and provenance must be bridge types")

    @classmethod
    def from_dict(cls, raw: object) -> PublicResearchRecord:
        record = _mapping(raw, "record")
        assert_public(record)
        _exact_keys(record, {"schema", "trust_class", "identity", "provenance"}, set(), "record")
        if not is_compatible(record["schema"]):
            raise BridgeError(f"record: schema {record['schema']!r} is not compatible with {BRIDGE_SCHEMA}")
        if record["trust_class"] != PUBLIC_TRUST_CLASS:
            raise BridgeError(f"record: trust_class must be {PUBLIC_TRUST_CLASS}")
        ident = _mapping(record["identity"], "identity")
        _exact_keys(ident, set(), {"doi", "pmid", "pmcid"}, "identity")
        prov = _mapping(record["provenance"], "provenance")
        _exact_keys(prov, {"source", "source_revision", "sha256", "license_id", "redistributable", "attribution"},
                    {"license_url"}, "provenance")
        att = _mapping(prov["attribution"], "attribution")
        _exact_keys(att, {"authors", "title"}, {"journal", "year"}, "attribution")
        if type(att["authors"]) not in (list, tuple):
            raise BridgeError(f"attribution: authors must be a list of strings, got {type(att['authors']).__name__}")
        return cls(
            identity=PaperIdentity(**{k: ident[k] for k in ident}),
            provenance=SourceProvenance(
                source=prov["source"], source_revision=prov["source_revision"], sha256=prov["sha256"],
                license_id=prov["license_id"], redistributable=prov["redistributable"],
                license_url=prov.get("license_url", ""),
                attribution=Attribution(authors=tuple(att["authors"]), title=att["title"],
                                        journal=att.get("journal", ""), year=att.get("year", "")),
            ),
            schema=record["schema"],
        )

    def to_dict(self) -> dict[str, Any]:
        p, a = self.provenance, self.provenance.attribution
        return {
            "schema": self.schema,
            "trust_class": self.trust_class,
            "identity": self.identity.to_dict(),
            "provenance": {
                "source": p.source, "source_revision": p.source_revision, "sha256": p.sha256,
                "license_id": p.license_id, "license_url": p.license_url, "redistributable": p.redistributable,
                "attribution": {"authors": list(a.authors), "title": a.title, "journal": a.journal, "year": a.year},
            },
        }


__all__ = ["BRIDGE_SCHEMA", "MAX_DEPTH", "PROTECTED_KEYS", "PROTECTED_TYPE_NAMES", "PUBLIC_TRUST_CLASS", "Attribution",
           "BridgeError", "PaperIdentity", "PublicResearchRecord", "SourceProvenance", "assert_public", "is_compatible"]

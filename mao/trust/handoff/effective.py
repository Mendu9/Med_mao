r"""The EFFECTIVE fields of a compiled projection, and where each one came from.

## The defect this exists to remove

Three things used to describe the same projection and none of them was the same
object:

    the extractor        reported which source spans it turned into facts
    the compiler         built the shipped context from `_listed(key) or
                         facts.<field>` — a caller-supplied structured field
                         DISPLACING the extracted one, silently
    `SourceAccounting`   counted a segment `TYPED_FACT` from the FIRST of those
                         and never heard about the second

So a segment stayed in the numerator of `coverage()` after its represented value
had been displaced out of the payload. Measured through the real report boundary
at `ea46e7e`: `Complete heart block`, `Penicillin allergy - anaphylaxis` and
`Warfarin 5mg od` absent from the payload at coverage 1.0000, with the payload
affirmatively stating `Complete`, on a request asking whether donepezil — a
bradycardic drug — is safe.                                          ADV19-1

`00_RULES.md`: *"A transformation may not silently delete clinically material
content and then present the result as equivalent to the original."*

## Why a model and not a sixth predicate

This is the fifth defect in the absent-and-complete class and the first that is
not an exclusion predicate INSIDE the account. The four before it
(`_is_clinical_line`, `_carries_nothing_to_lose`, `_PLACEHOLDER`,
`_MARKDOWN_HEADING`) were each a rule deciding what to leave out, and each was
defeated by an input its author had not looked at. This one is a DISAGREEMENT
between two objects, so a rule in either object cannot reach it:

  - scrubbing or validating the structured fields is the LEAK direction
    (AR18-2, deferred) and does not touch this;
  - removing the override defeats the refusal pathway — `00_RULES` names
    structured fields as the remedy for ambiguity, and `HandoffRefused._WANTED`
    asks for `findings` and `medications (with dose)` by name;
  - merging caller and extracted values narrows the population without making
    the two objects agree, and presents a clinician's correction and the text it
    corrects as two coexisting facts about one patient.

What removes the disagreement is a single description of what the projection
EFFECTIVELY carries, which the resolution, the compiled projection and the
account all read. The override then becomes a fact the account OBSERVES rather
than one it cannot see, and `accounting.py`'s `TYPED_FACT` contract — *"this
segment became a field of the projection, and the projection can be asked to
show it"* — is true by construction.

## The two readings, and why neither is a second opinion

`resolve()` is the BUILD side: it performs the override arithmetic once, with
provenance, and `compiler.case_from_facts` assembles the `ProtectedCaseContext`
out of its values — for SIX of the eight fields.

ADV20-6 / ADV20-3, deferred from Phase 1 and corrected here in P2-1: `vitals`
and `labs` do NOT come from the resolution. `case_from_facts` builds them from
`facts` directly (`compiler.py:148-149`), and `resolve` hardcodes both to a bare
`stated=()` literal (see `resolve`). The control-document half of this was
corrected at Phase 1 close; this docstring was not, because no application code
was modified at that gate — so the file said "out of its values" without
qualification while two fields bypassed the model entirely.

That matters beyond accuracy: `HandoffRefused._WANTED` asks a refused caller for
`vitals` and `labs` BY NAME, and a caller who resupplies either has the key
silently dropped. Two of the seven fields in the refusal advice are INERT. That
is ADV20-5, it is NOT fixed here, and it belongs with the structured-field
schema work — the same place that decides which keys may be SENT is the place to
state which are HONOURED. Fixing the docstring does not fix the field.

ADV20-5 closed (Phase 3, `phase1-privacy-corpus@1.1.0`): `resolve` now reads a
caller's `vitals` and `labs` as named readings (`_stated_readings`) and they
displace the extracted ones through `_field` exactly as `medications` and
`findings` do, so every field of the projection comes from the resolution.

`of_case()` is the MEASURE side: it reads those same fields back off the
compiled context — the object `SafeSynthesisContext` is built from field by
field — and that is what the account is re-stated against.

They are not two detectors of one condition, which is the C2 anti-pattern this
project has recorded. They are one model written by one function and read back
off the object it produced, so the account is a function of the payload rather
than of anything upstream of it. Measuring the COMPILED context rather than the
resolution is deliberate: it is the reading that stays correct if a caller
assembles a context some other way.

## Provenance labels (Phase 2 U-3: AR20-2 / ADV20-4 / AR20-3)

The two sides used to disagree about the `FieldSource` label in 112 of 3,072
comparisons (AR20-2 / ADV20-4). The cause was not a bug in either reading but a
claim the MEASURE side cannot make: `of_case` INFERRED "extracted" vs "caller
structured" from the compiled object, and a caller who restates the extracted value
is indistinguishable from the extracted value there. So:

  - the BUILD side (`resolve`) keeps its label — it performs the override and
    therefore knows where every value came from;
  - the MEASURE side (`of_case`) now says `UNDETERMINED` for a field it carries and
    `ABSENT` for one it does not, instead of guessing;
  - `source_for()` and `displaced()`, which had ZERO readers in the application or
    its tests (AR20-3), are retired.

Nothing that carries attribution changed: each field's `values` (what the payload
shows) and `displaced` (the extracted values it does not show) are computed from
data on both sides, and the account's `represents()` reads `values` alone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from mao.trust.classes import ProtectedCaseContext
from mao.trust.handoff.extract import _LABS, _VITALS, ExtractedFacts, age_group_for
from mao.trust.handoff.readings import CONTRADICTORY, FORM, GLUCOSE, Reader, Unread, Value, is_own_unit, settled


class FieldSource(str, Enum):
    """Where the value a projection field carries actually came from."""

    #: The document's own content, carried by the deterministic extractor.
    EXTRACTED = "extracted"
    #: A structured field the caller stated. An APPROVED override: the caller
    #: stating a patient's age is better evidence than a regex finding a
    #: two-digit number near the word "aged", and this is the pathway the
    #: ambiguity refusal points at, so it has to be worth using.
    CALLER_STRUCTURED = "caller_structured"
    #: The field carries nothing.
    ABSENT = "absent"
    #: The field carries values whose origin cannot be determined from where they
    #: are read. What `of_case` reports: the compiled object does not record who
    #: supplied a value, and guessing was AR20-2.
    UNDETERMINED = "undetermined"


#: Projection fields the EXTRACTOR can carry a source segment into. These are
#: the field names `extract` records against a span, and the only names
#: `represents` can be asked about affirmatively.
#:
#: `vitals` and `labs` were here before anything could override them (ADV20-5):
#: a field that cannot be displaced still has to be ASKED, because the guarantee
#: is about the projection and not about the list of keys someone remembered.
EXTRACT_BACKED = ("age_group", "medications", "findings", "vitals", "labs")

#: Projection fields only a caller populates. Listed so the model describes the
#: whole projection rather than the half that happens to be contested: a reader
#: auditing "what can displace document content" should be able to see that
#: these cannot, rather than infer it from their absence.
CALLER_ONLY = ("conditions", "allergies", "uncertainties")


@dataclass(frozen=True)
class EffectiveField:
    """One field of the compiled projection: what it carries, and from where."""

    name: str
    values: tuple[str, ...] = ()
    source: FieldSource = FieldSource.ABSENT
    #: Extracted values this field does NOT carry. Non-empty only where a
    #: caller's structured field displaced the document's own content, which is
    #: exactly the population ADV19-1 is about.
    displaced: tuple[str, ...] = ()


@dataclass(frozen=True)
class EffectiveProjection:
    """Every field of one compiled projection, with its provenance."""

    fields: tuple[EffectiveField, ...] = ()

    @classmethod
    def resolve(
        cls, facts: ExtractedFacts, structured: dict[str, str] | None = None
    ) -> EffectiveProjection:
        """The BUILD side: perform the override once, and record what it cost.

        Structured fields WIN, unchanged from before — that is an approved
        control decision and the refusal pathway depends on it. What is new is
        that winning is now WRITTEN DOWN, so the account can read it.
        """
        stated = structured or {}
        resolved = [
            _field("age_group", _stated_band(stated, facts), (facts.age_group,)),
            _field("medications", _listed(stated, "medications"), facts.medications),
            _field("findings", _listed(stated, "findings"), facts.findings),
            # ADV20-5: overridable like the fields above, as named readings.
            _field("vitals", _stated_readings(stated, "vitals", _VITALS), _pairs(dict(facts.vitals))),
            _field("labs", _stated_readings(stated, "labs", _LABS), _pairs(dict(facts.labs))),
        ]
        resolved.extend(
            _field(name, _listed(stated, name), ()) for name in CALLER_ONLY
        )
        return cls(fields=tuple(resolved))

    @classmethod
    def of_case(
        cls, case: ProtectedCaseContext, facts: ExtractedFacts
    ) -> EffectiveProjection:
        """The MEASURE side: what the COMPILED projection effectively carries.

        Read off the `ProtectedCaseContext` that `SafeSynthesisContext` is built
        from field by field, so this describes the payload rather than anything
        upstream of it.

        `facts` is consulted for PROVENANCE only — to say which extracted values
        a field does not carry. `represents()`, the answer the account depends
        on, reads `values` alone, so the invariant does not depend on the
        extractor's view of itself.
        """
        carried = {
            "age_group": (case.demographics.get("age_group", ""),),
            "medications": case.medications,
            "findings": case.findings,
            "vitals": _pairs(case.vitals),
            "labs": _pairs(case.labs),
            "conditions": case.conditions,
            "allergies": case.allergies,
            "uncertainties": case.uncertainties,
        }
        extracted = {
            "age_group": (facts.age_group,),
            "medications": facts.medications,
            "findings": facts.findings,
            "vitals": _pairs(dict(facts.vitals)),
            "labs": _pairs(dict(facts.labs)),
        }
        return cls(
            fields=tuple(
                _observed(name, values, extracted.get(name, ()))
                for name, values in carried.items()
            )
        )

    def field(self, name: str) -> EffectiveField | None:
        for effective in self.fields:
            if effective.name == name:
                return effective
        return None

    def values_for(self, name: str) -> tuple[str, ...]:
        effective = self.field(name)
        return effective.values if effective is not None else ()

    def represents(self, field: str, value: str) -> bool:
        """Can this projection be asked to show `value` in `field`?

        The one question the account puts to the projection, and the whole of
        the ADV19-1 closure. It reads `values` and nothing else: not the
        extractor, not the structured dict, not whether an override happened.

        Fails CLOSED. An unnamed field, or a field this projection does not
        have, cannot show anything — so a future extractor that carries a span
        into a field nobody added here makes that span `UNRESOLVED` rather than
        silently trusted. Pessimism in the safe direction is the only direction
        this subsystem is allowed to be wrong in.
        """
        if not field or not value:
            return False
        effective = self.field(field)
        if effective is None:
            return False
        return value in effective.values



def _listed(structured: dict[str, str], key: str) -> tuple[str, ...]:
    """A structured field as the projection carries it: `;`-separated values.

    Deduplicated in order. A caller who repeats a value is stating it once, and
    a projection that showed it twice would present one fact as two.
    """
    raw = str(structured.get(key, "") or "")
    return tuple(
        dict.fromkeys(part.strip() for part in raw.split(";") if part.strip())
    )


def _stated_band(structured: dict[str, str], facts: ExtractedFacts) -> tuple[str, ...]:
    """The caller's age as a BAND, or nothing if it is not a number.

    An unparseable age is not an override: it establishes nothing, so the
    extracted band stands and the document's own age span is still carried.
    """
    raw = str(structured.get("age", "") or "").strip()
    if not raw:
        return ()
    try:
        return (age_group_for(int(raw)),)
    except ValueError:
        return ()


#: The units a caller-stated reading may carry. Closed on purpose: a "unit" that
#: is any word would let free text (a surname) ride along as one.
_UNITS = (
    "%", "bpm", "/min", "breaths/min", "mmHg", "kg", "g", "mg", "mcg", "ug", "ng", "pg", "mL", "L", "s", "cm",
    "C", "F", "mmol/L", "umol/L", "nmol/L", "pmol/L", "mol/L", "g/L", "g/dL", "mg/dL", "mg/L", "ug/L", "ng/mL",
    "ng/L", "U/L", "IU/L", "mU/L", "mIU/L", "fL", "mm/hr", "mm/h", "x10^9/L", "10^9/L", "x10^12/L", "mL/min",
    "mL/min/1.73m2", "/30", "/100", "mmol/mol",
)
#: The same vocabulary under a PUBLIC name: `mao.api.protected_input` decides with it what counts as a quantity
#: rather than an identifier, and a private cross-package import would let an edit here move the registration
#: boundary of the egress wall silently (review R2-7). One object, pinned by a test.
UNITS = _UNITS
_UNIT_NAMES = {unit.lower(): unit for unit in UNITS}

#: One caller-stated reading: up to three letter-led name tokens, a number of at
#: most four digits (a ratio such as `128/76` or `22/30` allowed), and at most one
#: known unit — `potassium 2.8 mmol/L`, `K=4.1`, `SpO2: 94%`. Long digit runs,
#: date shapes and numeric name tokens do not match, so a measurement field cannot
#: carry a telephone number, an NHS number or a date of birth.
_READING = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9-]{0,11}(?: [A-Za-z][A-Za-z0-9-]{0,11}){0,2})\s*[:=]?\s*"
    r"(?P<number>[<>]?\d{1,4}(?:\.\d{1,3}|,\d{1,2})?(?:/\d{1,4}(?:\.\d{1,3})?)?)"
    r"(?:\s*(?P<unit>" + "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True)) + r"))?",
    re.IGNORECASE,
)

#: The CLOSED vocabulary of reading names a caller may use (SR-09). Lower-case, matched exactly after whitespace
#: collapse; the vitals and labs vocabularies are unioned, so a known reading sent under the other key is still
#: carried rather than silently dropped, while the canonical-alias mapping below stays per key (MEDIUM-3).
#:
#: The grammar it replaces admitted up to three FREE alphabetic tokens and kept them verbatim, so
#: `labs: "Nkemdirim 5"` put a surname in the projection as a reading name, and `vitals: "Harold Nkemdirim 44"` put
#: two. The egress assertion then had to be the only wall for it, which is what the ADV20-5 review's HIGH-1 was
#: about and what ADV20-5-R1 (glued and digit-bearing forms, still an open owner question) still limits.
#:
#: A closed list is fail-closed in the opposite direction from a denylist: a name that is not a measurement
#: establishes nothing instead of being carried on the assumption that something downstream will catch it. It is
#: deliberately NOT folded (`fold_identifier_text`): folding would only widen what is admitted, and the point of
#: this list is that what is not on it is refused. It is also not a clinical ontology - it is the vocabulary this
#: channel accepts, and a measurement a caller cannot send here can still be sent as a `findings` line.
_VITAL_NAMES = frozenset({
    "hr", "heart rate", "pulse", "pulse rate", "pulse ox", "bp", "blood pressure", "sbp", "dbp", "systolic",
    "diastolic", "systolic bp", "diastolic bp", "map", "mean arterial pressure", "temp", "temperature",
    "sats", "sat", "spo2", "o2 sat", "o2 sats", "oxygen saturation", "fio2", "rr", "resp rate",
    "respiratory rate", "weight", "body weight", "height", "bmi", "waist", "waist circumference",
    "gcs", "news", "news2", "avpu", "pain score", "cbg", "capillary glucose", "bm", "urine output",
    "lying bp", "standing bp", "sitting bp", "grip strength", "peak flow", "fev1", "fvc",
})
_ANALYTE_NAMES = frozenset({
    # cognitive and functional scales
    "mmse", "moca", "ace-iii", "ace-3", "ace-r", "acer", "6cit", "amt", "amts", "gds", "phq-9", "gad-7",
    "adas-cog", "cdr", "iqcode", "barthel", "frail scale",
    # chemistry
    "na", "sodium", "k", "potassium", "cl", "chloride", "urea", "bun", "creatinine", "egfr", "crcl",
    "creatinine clearance", "acr", "pcr", "uacr", "upcr", "albumin", "protein", "total protein", "bilirubin",
    "alt", "ast", "alp", "ggt", "ldh", "amylase", "lipase", "ck", "troponin", "troponin t", "troponin i",
    "bnp", "nt-probnp", "ntprobnp", "ca", "calcium", "adjusted calcium", "corrected calcium", "mg", "magnesium",
    "phosphate", "po4", "urate", "uric acid", "lactate", "ammonia", "osmolality", "anion gap", "bicarbonate",
    "hco3", "co2", "ph", "pco2", "po2", "base excess", "glucose", "random glucose", "fasting glucose",
    "hba1c", "insulin", "c-peptide", "cortisol", "tsh", "ft4", "free t4", "t4", "ft3", "free t3", "t3",
    "prolactin", "lh", "fsh", "oestradiol", "testosterone", "pth", "vitamin d", "b12", "vitamin b12", "folate",
    # haematology and coagulation
    "ferritin", "iron", "transferrin", "transferrin saturation", "tsat", "hb", "haemoglobin", "hemoglobin",
    "hct", "haematocrit", "mcv", "mch", "mchc", "rdw", "wcc", "wbc", "white cell count", "neutrophils",
    "lymphocytes", "monocytes", "eosinophils", "basophils", "platelets", "plt", "esr", "crp", "inr", "aptt",
    "aptr", "pt", "fibrinogen", "d-dimer", "ddimer",
    # lipids, tumour markers, immunology
    "cholesterol", "total cholesterol", "hdl", "ldl", "non-hdl", "triglycerides", "tg", "psa", "ca-125",
    "ca125", "ca19-9", "cea", "afp", "hcg", "igg", "iga", "igm", "ana", "anca", "rf", "anti-ccp",
    "tpo antibodies",
    # therapeutic drug monitoring
    "digoxin", "lithium", "phenytoin", "valproate", "carbamazepine", "gentamicin", "vancomycin", "tacrolimus",
    "ciclosporin", "paracetamol", "salicylate", "ethanol", "ketones",
})
#: What `_stated_readings` admits, whichever of the two keys carried it.
READING_NAMES: frozenset[str] = _VITAL_NAMES | _ANALYTE_NAMES

#: Reading names the extractor knows, exactly as a caller may write them, and the
#: extractor's own name for each. Exact, not a pattern search: the extractor's
#: patterns are loose by design (`pulse ox 98` would read as a heart rate), which
#: is right over a document and wrong for a name a caller chose. Each alias is
#: checked against the extractor by test, so the table cannot drift from it.
CANONICAL_READINGS: dict[str, dict[str, str]] = {
    "vitals": {
        "hr": "heart_rate", "heart rate": "heart_rate", "pulse": "heart_rate",
        "bp": "blood_pressure", "blood pressure": "blood_pressure",
        "temp": "temperature", "temperature": "temperature",
        "sats": "oxygen_saturation", "sat": "oxygen_saturation", "spo2": "oxygen_saturation",
        "o2 sats": "oxygen_saturation", "o2 sat": "oxygen_saturation",
        "rr": "respiratory_rate", "resp rate": "respiratory_rate", "respiratory rate": "respiratory_rate",
        "weight": "weight",
    },
    "labs": {
        "mmse": "mmse", "moca": "moca", "ace-iii": "acer", "ace-3": "acer", "ace-r": "acer", "acer": "acer",
        "inr": "inr", "egfr": "egfr", "hba1c": "hba1c", "b12": "b12", "vitamin b12": "b12", "tsh": "tsh",
        "creatinine": "creatinine", "na": "sodium", "sodium": "sodium",
    },
}


def _stated_readings(
    structured: dict[str, str],
    key: str,
    known: tuple[Reader, ...],
) -> tuple[str, ...]:
    """A caller's vitals or labs as the projection carries them: `name=value` readings.

    `;`-separated, like every listed field. An entry is honoured only if it is a
    whole reading (`_READING`); anything else — `heart rate normal`, a bare
    number, a sentence, a long digit run — establishes nothing, exactly as an
    unparseable age does, so the extracted readings stand.

    A name in `CANONICAL_READINGS` takes the extractor's name and the value the
    extractor itself would read (`BP 128/76` -> `blood_pressure=128/76`), so a
    caller restating the document agrees with it instead of displacing it; a
    known name the extractor would not read establishes nothing. Any OTHER name
    must be in the closed vocabulary `READING_NAMES` (SR-09), and is then kept
    exactly as written, spaces and all: folding it (`harold_nkemdirim`) would
    hide a name from the egress assertion (review of 0e6baf1, HIGH-1). A name
    outside the vocabulary establishes nothing, exactly as a malformed entry
    does, so a surname can no longer ride into the projection as a measurement
    name. The first reading of a name wins, as in the extractor.
    """
    return _pairs(stated_readings(structured, key, known)[0])


def stated_readings(
    structured: dict[str, str], key: str, known: tuple[Reader, ...]
) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]:
    """The readings of `_stated_readings`, and (name, why) of every entry of a known name that is not used, never its value.

    A name with two different values is not used at all: the caller did not say which one is current.
    """
    readers = {reader.name: reader for reader in known}
    aliases = CANONICAL_READINGS[key]
    readings: dict[str, str] = {}
    unread: list[tuple[str, str]] = []
    places: dict[str, list[tuple[str, Value]]] = {}
    for entry in _listed(structured, key):
        whole = _READING.fullmatch(entry)
        if whole is None:
            unread.append(("", FORM))
            continue
        name, number, unit = " ".join(whole["name"].split()), whole["number"], whole["unit"]
        canonical = aliases.get(name.lower())
        if canonical is not None:
            line = f"{name} {number}{f' {unit}' if unit else ''}"
            found = next(iter(readers[canonical].all(line)), None)
            if not isinstance(found, Value):
                unread.append((canonical, found.why if isinstance(found, Unread) else FORM))
                continue
            places.setdefault(canonical, []).append((line, found))
            readings.setdefault(canonical, found.number)
        elif name.lower() in READING_NAMES:
            number = number.replace(",", ".")
            readings.setdefault(name, f"{number} {unit}" if unit else number)
        else:
            unread.append(("", FORM))
    for name, found in places.items():
        if settled(readers[name], found) is None:
            del readings[name]
            unread.append((name, CONTRADICTORY))
    return readings, tuple(sorted(unread))


def shown_readings(structured: dict[str, str]) -> tuple[tuple[tuple[str, str, str, str], ...], int]:
    """(field, name, number, unit) of the caller's readings with a known name, for the evidence brief, and how many entries are not among them.

    The unit is "" if none was written; it is never guessed. Two different values of one name are both left out.
    """
    shown: list[tuple[str, str, str, str]] = []
    entries = 0
    for key, readers in (("vitals", _VITALS), ("labs", (*_LABS, GLUCOSE))):
        places: dict[str, list[tuple[str, Value]]] = {}
        units: dict[str, str] = {}
        by_name = {reader.name: reader for reader in readers}
        for entry in _listed(structured, key):
            entries += 1
            whole = _READING.fullmatch(entry)
            name = " ".join(whole["name"].split()).lower() if whole else ""
            reader = by_name.get(CANONICAL_READINGS[key].get(name, name if name == GLUCOSE.name else ""))
            if whole is None or reader is None:
                continue
            stated = _UNIT_NAMES.get((whole["unit"] or "").lower(), "")
            line = f"{name} {whole['number']}{' ' + whole['unit'] if whole['unit'] else ''}"
            found = next(iter(reader.all(line)), None)
            if isinstance(found, Value) and is_own_unit(reader.name, stated) and ("/" in found.number or reader.is_possible(found.number)):
                places.setdefault(reader.name, []).append((line, found))
                units.setdefault(reader.name, found.unit or stated)
        for name, found in places.items():
            one = settled(by_name[name], found)
            if one is not None:
                shown.append((key, name, one.number, one.unit or units[name]))
    return tuple(shown), entries - len(shown)


def _pairs(mapping: dict[str, str]) -> tuple[str, ...]:
    """A vitals/labs mapping as the values a span can be matched against.

    `HR 36` is carried as `heart_rate=36`, not as its source text, so the
    account and the projection have to agree on one spelling of it. This is it.
    """
    return tuple(f"{name}={value}" for name, value in sorted(mapping.items()))


def _field(
    name: str, stated: tuple[str, ...], extracted: tuple[str, ...]
) -> EffectiveField:
    """One resolved field. The ONE place a structured value displaces content."""
    extracted = tuple(value for value in extracted if value)
    if stated:
        return EffectiveField(
            name=name,
            values=stated,
            source=FieldSource.CALLER_STRUCTURED,
            displaced=tuple(value for value in extracted if value not in stated),
        )
    if extracted:
        return EffectiveField(name=name, values=extracted, source=FieldSource.EXTRACTED)
    return EffectiveField(name=name)


def _observed(
    name: str, values: tuple[str, ...], extracted: tuple[str, ...]
) -> EffectiveField:
    """One field as COMPILED: what it carries and which extracted values it does not.

    Its origin is reported as UNDETERMINED, never inferred (AR20-2): the compiled
    object does not record who supplied a value.
    """
    values = tuple(value for value in values if value)
    extracted = tuple(value for value in extracted if value)
    missing = tuple(value for value in extracted if value not in values)
    if not values:
        return EffectiveField(name=name, displaced=missing)
    return EffectiveField(
        name=name, values=values, source=FieldSource.UNDETERMINED, displaced=missing
    )

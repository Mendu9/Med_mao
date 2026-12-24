"""Public and operator data policies for the dashboard, and the screen every public bundle must pass.

PUBLIC (the bundle in ``app/dashboard/data/``; the only thing a public deployment reads):
  * aggregate metrics, intervals, verdicts and decisions extracted by pointer from tracked records;
  * identities: component and dataset ids, contract ids, git blob/commit ids, run ids and event counts;
  * the evidence index for closed (historical) Phase-1/2 work; Phase-3/4 records are counted, not listed.
  Never: corpus or evaluation-set text, judgments, gold quotes, prompts, queries, run payloads, environment
  values, machine paths, e-mail addresses, credentials, control-plane documents.

OPERATOR (only behind ``MAO_OPERATOR_API_KEY`` in a private deployment; never exported):
  * the W9 Evaluation Lab store (``reports/w9``) through ``app.evallab.model.LabModel``;
  * RE-1 runs through ``app.run_explorer.render`` (request runs carry retrieved doc ids and ranks).
  Never set the key on a public deployment.

The primary control is the declared pointer allowlist (``spec.py``): nothing enters the bundle unless a record
names it. The screen is a second, independent check on the finished bundle: allowed keys and pointer names,
forbidden patterns, string length, and exact 8-word overlap with the text of every file the Phase-2
publication withheld as corpus or evaluation excerpts (``PHASE2_PUBLICATION_MANIFEST.json`` ``excluded``).
It does not detect paraphrase or a quote shorter than 8 words; ``bundle.load`` re-runs the pattern and key
checks (not the overlap check, which needs the withheld files) at every page load.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from app.dashboard.spec import COMPOSITION, METRICS

#: keys a public bundle may contain, per section; anything else fails the screen
ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "bundle": frozenset({"schema", "audience", "source", "families", "comparisons", "absolutes", "statements",
                         "composition", "decisions", "w8", "runs", "reports", "metrics", "release_tests"}),
    "source": frozenset({"commit", "tree", "date", "public_lineage", "public_repo_url", "builder"}),
    "pin": frozenset({"path", "blob", "pointers", "published"}),
    "family": frozenset({"id", "view", "title", "contract", "dataset", "split", "baseline", "caveat",
                         "dataset_id", "baseline_id", "n"}),
    "comparison": frozenset({"id", "family", "candidate", "metric", "component", "delta", "ci_low", "ci_high",
                             "verdict", "n", "dataset_id", "baseline_id", "decision", "decision_class",
                             "limitations", "superseded_by", "superseded_note", "final_class", "source"}),
    "absolute": frozenset({"id", "view", "label", "metric", "context", "value", "ci_low", "ci_high", "n",
                           "dataset_id", "note", "source"}),
    "statement": frozenset({"id", "view", "label", "literal", "line", "source"}),
    "composition": frozenset({"label", "value", "source"}),
    "decision": frozenset({"id", "label", "group", "decision", "decision_class", "experiment_id", "question",
                           "rationale", "destination", "selected", "proposal_only", "limitations", "counted",
                           "superseded_by", "superseded_note", "final_class", "disposition", "source"}),
    "disposition": frozenset({"text", "line", "source"}),
    "w8": frozenset({"qualifications", "fence", "recovery"}),
    "qualification": frozenset({"id", "subject", "kind", "qualification", "source"}),
    "fence": frozenset({"rule", "fenced", "legacy_bindings_unchanged", "source"}),
    "fenced": frozenset({"model", "composition", "scope"}),
    "recovery": frozenset({"id", "workstream", "integration_state", "statement", "source"}),
    "runs": frozenset({"rows", "not_imported", "source"}),
    "run": frozenset({"run_id", "wave", "kind", "workflow", "label", "n_events", "terminal_state", "sha256"}),
    "reports": frozenset({"entries", "withheld_counts", "source"}),
    "report": frozenset({"id", "phase", "workstream", "evidence_status", "contract", "integration_state",
                         "canonical_path", "blob", "published", "url"}),
    "release_test": frozenset({"id", "label", "outcome", "started", "code", "measures", "bars", "landmarks",
                               "statements", "source"}),
    "release_measure": frozenset({"id", "label", "count", "n", "ci_low", "ci_high", "source"}),
    "release_bar": frozenset({"label", "result", "passed", "line", "source"}),
    "landmarks": frozenset({"shown", "missing", "source"}),
    "release_statement": frozenset({"id", "literal", "line", "source"}),
}

MAX_STRING = 600
SHINGLE = 8

FORBIDDEN: tuple[tuple[str, re.Pattern[str]], ...] = (
    # an alphabetic top-level label, so version pins such as "mao-retrieval@1.0.0" are not addresses
    ("email", re.compile(r"[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("windows path", re.compile(r"\b[A-Za-z]:[\\/]")),
    ("unc path", re.compile(r"\\\\[\w.$-]+\\")),
    ("home path", re.compile(r"(?i)(/home/|/Users/|\\Users\\|AppData|/root/|/mnt/|/tmp/|(^|\s)~/)")),
    ("control-plane path", re.compile(r"(?i)docs/ai-control|PROJECT_STATE")),
    ("groq key", re.compile(r"gsk_[A-Za-z0-9]{8,}")),
    ("hf token", re.compile(r"\bhf_[A-Za-z0-9]{16,}")),
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("github token", re.compile(r"\b(ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}")),
    ("aws key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.")),
    ("slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("credential assignment", re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*\S{6,}")),
    ("env file", re.compile(r"(?i)(^|[\\/\s])\.env\b")),
    ("bearer", re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{12,}")),
)


@dataclass(frozen=True)
class Finding:
    where: str
    rule: str
    excerpt: str


def strings(node: Any, where: str = "") -> Iterator[tuple[str, str]]:
    """Every string in *node* (keys included), with its location."""
    if isinstance(node, str):
        yield where, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield f"{where}/{k}#key", str(k)
            yield from strings(v, f"{where}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from strings(v, f"{where}/{i}")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(texts: Iterable[str], k: int = SHINGLE) -> set[int]:
    out: set[int] = set()
    for text in texts:
        w = _words(text)
        out.update(hash(" ".join(w[i:i + k])) for i in range(len(w) - k + 1))
    return out


def text_leaves(raw: str) -> Iterator[str]:
    """String leaves of a JSON/JSONL document, or the lines of any other text."""
    try:
        yield from (s for _, s in strings(json.loads(raw)))
        return
    except ValueError:
        pass
    rows = []
    for line in raw.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            yield from raw.splitlines()
            return
    for row in rows:
        yield from (s for _, s in strings(row))


def _keys(section: str, node: dict[str, Any], where: str) -> list[Finding]:
    extra = set(node) - ALLOWED_KEYS[section]
    return [Finding(where, f"key not allowed in {section}", k) for k in sorted(extra)]


#: pointer names that are not record fields: whole-entry and whole-list pins, and the composition labels
_POINTER_NAMES = frozenset({"entry", "rows", "rule", "fenced", "legacy_bindings_unchanged"}) | frozenset(COMPOSITION)


def _pin(pin: Any, section: str, where: str) -> list[Finding]:
    if not isinstance(pin, dict):
        return []
    out = _keys("pin", pin, where)
    extra = set(pin.get("pointers") or {}) - ALLOWED_KEYS[section] - _POINTER_NAMES
    out += [Finding(f"{where}/pointers", "pointer name not allowed", k) for k in sorted(extra)]
    return out


def check_keys(bundle: dict[str, Any]) -> list[Finding]:
    out = _keys("bundle", bundle, "")
    out += _keys("source", bundle.get("source", {}), "/source")
    out += [Finding("/metrics", "metric not declared", k) for k in sorted(set(bundle.get("metrics", {})) - set(METRICS))]

    def pins(records: list[dict[str, Any]], section: str, where: str) -> None:
        for i, r in enumerate(records):
            out.extend(_keys(section, r, f"{where}/{i}"))
            out.extend(_pin(r.get("source"), section, f"{where}/{i}/source"))
            if isinstance(r.get("disposition"), dict):
                out.extend(_keys("disposition", r["disposition"], f"{where}/{i}/disposition"))
                out.extend(_pin(r["disposition"].get("source"), "disposition", f"{where}/{i}/disposition/source"))

    pins(bundle.get("families", []), "family", "/families")
    for name in ("comparisons", "absolutes", "statements", "composition", "decisions"):
        pins(bundle.get(name, []), name.rstrip("s") if name != "composition" else "composition", f"/{name}")
    w8 = bundle.get("w8", {})
    out += _keys("w8", w8, "/w8")
    pins(w8.get("qualifications", []), "qualification", "/w8/qualifications")
    for name in ("fence", "recovery"):
        if name in w8:
            out += _keys(name, w8[name], f"/w8/{name}")
            out += _pin(w8[name].get("source"), name, f"/w8/{name}/source")
    pins(w8.get("fence", {}).get("fenced", []), "fenced", "/w8/fence/fenced")
    runs = bundle.get("runs", {})
    out += _keys("runs", runs, "/runs")
    pins(runs.get("rows", []), "run", "/runs/rows")
    reports = bundle.get("reports", {})
    out += _keys("reports", reports, "/reports")
    pins(reports.get("entries", []), "report", "/reports/entries")
    tests = bundle.get("release_tests", [])
    pins(tests, "release_test", "/release_tests")
    for i, t in enumerate(tests):
        for name, section in (("measures", "release_measure"), ("bars", "release_bar"),
                              ("statements", "release_statement")):
            pins(t.get(name, []), section, f"/release_tests/{i}/{name}")
        pins([t.get("landmarks", {})], "landmarks", f"/release_tests/{i}/landmarks")
    return out


def screen(bundle: dict[str, Any], protected: set[int]) -> list[Finding]:
    """All findings for a public bundle; empty means it may be published."""
    findings = check_keys(bundle)
    for where, text in strings(bundle):
        for rule, pattern in FORBIDDEN:
            m = pattern.search(text)
            if m:
                findings.append(Finding(where, rule, text[max(0, m.start() - 20):m.end() + 20]))
        if len(text) > MAX_STRING:
            findings.append(Finding(where, f"string longer than {MAX_STRING}", text[:80]))
        if protected and shingles([text]) & protected:
            findings.append(Finding(where, f"{SHINGLE}-word overlap with withheld corpus/evaluation text", text[:80]))
    return findings


__all__ = ["ALLOWED_KEYS", "FORBIDDEN", "Finding", "check_keys", "screen", "shingles", "strings", "text_leaves"]

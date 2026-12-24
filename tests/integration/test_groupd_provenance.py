"""Group-D Join (MAO-P2-GD J1 / J4): the joined tree is exactly the three accepted waves plus Join-owned wiring.

The checks in scripts/groupd_join.py decide whether a W8 frozen-input delta can be attributed and whether the
registry diff is IDM-1-additive; each is shown here to refuse the mutation it exists to catch.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.groupd_join import BASELINE, WAVES, idm1_additive, retrieval_invariant

ROOT = Path(__file__).resolve().parents[2]
GROUPD = ROOT / "reports" / "groupd"
#: Join-owned request-path files (MAO-P2-GD ownership.join) plus the one Join-created module.
JOIN_OWNED = {"mao/api/main.py", "mao/api/tracing.py", "mao/control/context.py", "app/streamlit_app.py",
              "mao/api/operator_access.py"}
#: The one wave-owned file changed under owner ruling GD-R3: three import-untyped ignores, nothing else.
RULING_GD_R3 = {"mao/benchmarks/static_router/arms.py": "three narrow sklearn import-untyped ignores (mypy back to 60)"}


def test_the_gd_r3_delta_is_only_the_three_import_ignores() -> None:
    diff = _git("diff", "-U0", WAVES["W8"]["sha"], "HEAD", "--", "mao/benchmarks/static_router/arms.py")
    added = [ln for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    code_added = [ln for ln in added if not ln.lstrip("+").strip().startswith("#")]
    assert len(removed) == 3 and len(code_added) == 3
    for old, new in zip(removed, code_added, strict=True):
        assert new[1:] == old[1:] + "  # type: ignore[import-untyped]"


#: Wave-owned files the Join changed under owner ruling E-GD-1 (RE-1 compatibility 1.0.0), each with its reason.
RULING_E_GD_1 = {
    "mao/observability/compat.py": "new: the versioned non-request compatibility extension",
    "mao/observability/explorer.py": "a run.completed without latency_ms reads as None (NOT_MEASURED), never 0",
    "app/run_explorer/render.py": "opt-in Group-D runs read through the extension; history checkbox unchanged",
    "mao/evallab/identity.py": "run grammar accepts the canonical run:run_<32hex> (frozen RE-1/IDENT-1 form)",
    "mao/evallab/arenas/spec.py": "declared arena alias static_router -> router for the W8 records",
    "mao/evallab/arenas/build.py": "places aliased experiment arenas; reports the alias",
}


#: Post-Join request-path changes under the Phase-2 owner ruling "Final Exit Gate Completion" U-3 (carried Phase-1
#: items), each pinned to the commit that made it: HEAD must hold exactly that blob, so any later edit is still stray.
RULING_P2_U3 = {
    "mao/trust/egress/policy.py": ("70f5d8b", "U-3 C / P2-1 F7: fail-closed egress policy version registry"),
    "mao/trust/handoff/effective.py": ("a653828", "U-3 B / AR20-2, ADV20-4, AR20-3: measure side stops inferring provenance"),
    "mao/trust/handoff/compiler.py": ("9721cb6", "U-3 A leak direction / AR18-2: structured fields pass the schema"),
    "mao/trust/handoff/schema.py": ("df588e9", "U-3 A leak direction / AR18-2: the structured-field schema (new; Mapping annotation, AR-P2-10)"),
}


#: Request-path changes of the Phase-3 entry milestone (MAO-P3-ENTRY@0.1.0, owner directive "Phase-2 Finalization ->
#: Phase-3 Entry"), each pinned to the commit that made it, like RULING_P2_U3.
RULING_P3_ENTRY = {
    "mao/providers/registry.py": ("d4977c5", "E3 / FA-4-V10 + P3E-R-4: ModelRegistry.default() enforces the FA-4 fence on the resolved binding"),
    "mao/rag/vector_store.py": ("1076c56", "E4 / GD-R7: ensure_qdrant_collection admits only writable targets"),
    "mao/rag/retrieval/dense.py": ("1076c56", "E4 / GD-R7: the read client's index guard resolves aliases"),
    "mao/trust/inputs/boundary.py": ("d4977c5", "E1/E2 + P3E-R-1: multi-word case/spacing variants; identifier keys"),
    "mao/trust/egress/gateway.py": ("d4977c5", "E1 + P3E-R-1: the egress assertion matches multi-word case/spacing variants"),
}


#: The shared Phase-3/4 research bridge (owner directive "Phase-2 Publication, Phase-3 Execution and Parallel Cloud
#: Research Foundation" s.6): new public-only interface modules, pinned to the commit that created them.
RULING_P3_BRIDGE = {
    "mao/bridge/__init__.py": ("7bbe597", "research bridge package"),
    "mao/bridge/research.py": ("6e7b290", "mao.bridge.research/0.1.0: public paper identity, provenance, licence (BX-1..BX-7)"),
}


#: O3 option B (owner ruling "Phase-3 Entry Ratification, Safe Publication and Cloud Pilot" s.6), pinned like the others;
#: checked before RULING_P3_ENTRY, which pins the earlier E4 blob of the same file.
RULING_P3_O3 = {
    "mao/rag/vector_store.py": ("04496ac", "O3 option B: opt-in MAO_LEGACY_READ_ONLY guard for mao_knowledge (on top of E4)"),
}


#: N-1 bridge hardening CANDIDATE (ratification ruling s.7; owner ruling "Phase-3 foundation integration and next safety
#: gates" s.5: candidate only, no merge before review): bounded free text, no control/format/separator characters,
#: https licence URLs; checked before RULING_P3_BRIDGE, which pins the 0.1.0 blob.
RULING_P3_N1 = {
    "mao/bridge/research.py": ("dd866b3", "N-1: bridge free text bounded and clean, https licence URLs, N1_* validation codes"),
}


#: ADV20-5 (owner ruling "Phase-3 Entry Ratification, Safe Publication and Cloud Pilot" s.5): the inert direction of
#: the structured-field schema, with the phase1-privacy-corpus@1.1.0 successor gate; pinned like the others and checked
#: before RULING_P2_U3, which pins earlier blobs of the same handoff files.
RULING_P3_ADV20_5 = {
    "mao/trust/handoff/schema.py": ("4704754", "ADV20-5: vitals and labs honoured; ADVICE is the refusal vocabulary"),
    "mao/trust/handoff/effective.py": ("9608666", "ADV20-5: vitals and labs overridable as accounted, bounded named readings (+ review fixes)"),
    "mao/trust/handoff/compiler.py": ("4704754", "ADV20-5: _WANTED derived from the schema; hints beside names"),
    "mao/evallab/arenas/regression.py": ("dc7e87e", "phase1-{privacy,safety,injection}-corpus@1.1.0: per-corpus successor baseline"),
}


#: SR-04 (owner decision OD-5, 2026-12-07; Tier A, candidate): the outbound trust classes validate their field types
#: and the egress gateway accepts only the payload type declared per class, so the applicability engine's local-only
#: P05 egress residual repair R3 (prompt docs/ai-control/prompts/2026-12-07/P05_EGRESS_RESIDUAL_REPAIR.md, under the
#: owner rulings of 2026-12-07 whose binding additions 1 and 2 fix EM-1 and the shared fold): SR-06 to SR-09 and
#: SR-17. Checked FIRST, because every earlier ruling pins an older blob of the same files.
RULING_P3_EGRESS_R3 = {
    "mao/trust/identifier_text.py": ("b05a34b", "SR-06 / SR-07: the one identifier fold (slice arch s.1.3b), the "
                                                "EM-1 minimums (s.1.3c) and the positional hidden-character "
                                                "comparison, asked in the fold's own domain (review R-1, R-8, R3-1)"),
    "mao/trust/egress/gateway.py": ("b05a34b", "SR-06 / SR-07: the obfuscation scan and the record-id match fold; "
                                               "only EM-1-sized evidence masks, in the folded domain (review R-4), "
                                               "with masking by containment in one merged union, every occurrence tested (review R3-2, R4-1)"),
    "mao/api/protected_input.py": ("b05a34b", "SR-08: nested and list patient_fields leaves and the whole value a "
                                              "container spells are registered; an unknown key's value must be "
                                              "record-shaped and not a quantity (review R-2, R-5, R-9)"),
    "mao/trust/handoff/effective.py": ("b05a34b", "SR-09: a caller reading name must be in the closed vitals and "
                                                  "analyte vocabulary, published as UNITS so "
                                                  "both walls read one unit list (R2-7)"),
    "mao/providers/gateway.py": ("e7d61f3", "SR-17: every string field of an outgoing message, and the clinical "
                                            "system prompt, are asserted. There is NO exemption inside a string: "
                                            "owner ruling EGR3-R12 deleted EGR3-X2, so a data URI is asserted "
                                            "whole (reviews R-3, R2-1, R3-3, R3-6)"),
    # Added by the same ruling: the `_ALLOWED` comment block now carries the precondition for re-adding the vision
    # row (a typed non-`str` payload the text walk never sees), and a pre-existing stale claim about
    # `_outgoing_text` is corrected. This pin is reached BEFORE RULING_P2_U3, which pins 70f5d8b for this file.
    "mao/trust/egress/policy.py": ("221c240", "EGR3-R12: the vision row's re-enablement precondition is stated "
                                              "where a re-enabler works, and the stale 'reads only the text parts' "
                                              "claim (false since 13c1642) is corrected"),
}

#: objects are refused without trust importing the engine. Checked first: gateway.py's earlier pins name older blobs.
RULING_P3_SR04 = {
    "mao/trust/classes.py": ("69c3942", "SR-04: exact-type field validation and the per-class outbound payload allowlist"),
    "mao/trust/egress/gateway.py": ("69c3942", "SR-04: authorise refuses an undeclared payload, evidence or text type"),
}


#: Phase-3 foundation merge (owner directive "Close critical Phase-3 boundaries" s.8): the F4 and R2 v3 changes to the
#: same two files, each independently reviewed, combined without conflict at e3c0238 (the reviewer ran both suites on
#: this merged tree); checked first, because RULING_P3_F4 and RULING_P3_R2 pin each parent's blob.
RULING_P3_FOUNDATION_MERGE = {
    "mao/trust/egress/gateway.py": ("e3c0238", "F4 + R2 v3 merged"),
    "mao/api/protected_input.py": ("e3c0238", "F4 + R2 v3 merged"),
}


#: F4-3 (owner ruling "Phase-3 closeout and applicability re-gate" s.2): a streamed request is audited once, when the
#: stream ends, with its real outcome; the request run can record FAILED/CANCELLED (default SUCCEEDED, so every earlier
#: record is unchanged). Checked before RULING_P3_F4, which pins the earlier sse.py blob.
RULING_P3_F4_3 = {
    "mao/api/sse.py": ("28e576a", "F4-3/F4-4: each stream reports one outcome; a BaseException is a terminal error"),
    "mao/observability/adapters.py": ("28e576a", "F4-3: trace_to_run takes the request's terminal state"),
    "mao/observability/sink.py": ("28e576a", "F4-3: emit_trace_run passes the terminal state through"),
}


#: F4 (owner directive "Close critical Phase-3 boundaries" s.5): typed IdentifierAtEgress, the request refusal record,
#: the structured 422 from run_graph and the terminal stream-error event; checked first, because it pins the latest
#: blobs of files that RULING_P3_R1, RULING_P3_GLUED_F1 and the waves pin earlier.
RULING_P3_F4 = {
    "mao/trust/egress/gateway.py": ("df204a4", "F4: IdentifierAtEgress, refusals record, closed categories"),
    "mao/api/protected_input.py": ("df204a4", "F4: identifier_at_egress constructor"),
    "mao/api/invocation.py": ("df204a4", "F4: refusal check in run_graph"),
    "mao/api/sse.py": ("df204a4", "F4: terminal error frame, no success trailer"),
    "mao/api/finalize.py": ("9aaf7dd", "F4: refusal re-check after the memory write"),
}


#: P3-CTX-F1 (owner directive "Close critical Phase-3 boundaries" s.2): graphrag sub-query retrieval runs inside a copy
#: of the request context, through the new mao/core/context_pool.py; checked before the wave owners that pin the earlier
#: graphrag blob.
RULING_P3_CTX_F1 = {
    "mao/agents/graphrag_agent.py": ("ff56a8a", "P3-CTX-F1: sub-queries submitted in the request context"),
    "mao/core/context_pool.py": ("ff56a8a", "P3-CTX-F1: submit_in_context"),
}


#: P3-GLUED-F1-R2 v3 (design PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0 R2; owner directive "Close critical Phase-3
#: boundaries" s.4: v3, not integrated before independent integration review): one-word
#: names registered for obfuscation-only egress matching; checked before RULING_P3_GLUED_F1 and RULING_P3_ENTRY, which
#: pin earlier blobs of the same files.
RULING_P3_R2 = {
    "mao/trust/egress/gateway.py": ("bac8470", "P3-GLUED-F1-R2: obfuscation-only matching, v3: shared predicate, linear masking, explicit U+00AD"),
    "mao/api/protected_input.py": ("2765860", "P3-GLUED-F1-R2: one-word names registered as obfuscation-only"),
}


#: P3-GLUED-F1-R1 (design PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0 R1; integration authorized by the owner directive "Close
#: critical Phase-3 boundaries" s.3 after independent privacy review): the egress assertion drops extraction
#: substitution glyphs; pinned and checked before RULING_P3_ENTRY, which pins the earlier blob.
RULING_P3_R1 = {
    "mao/trust/egress/gateway.py": ("8ef6967", "P3-GLUED-F1-R1: substitution glyphs dropped in the visible form"),
}


#: P3-GLUED-F1 repair R-a (owner ruling reports/p3/glued/OWNER_RULING_P3_GLUED_F1.md): caller-named patient_fields
#: identifiers registered at the chat boundary so a removal miss fails closed at egress; pinned like the others and
#: checked before the wave owner, which pins the earlier blob.
RULING_P3_GLUED_F1 = {
    "mao/api/protected_input.py": ("487567a", "P3-GLUED-F1 R-a: register whole multi-word and identifier-shaped patient_fields (+ review F1-F3)"),
}


#: MAO-P3-APPLICABILITY@0.2.0 engine CANDIDATE (owner authorization of an isolated, test-first engine after the
#: ev3-applicability@0.2.0 freeze; contract s.18 item 2): a new, unwired package that no request-path module imports
#: (tests/applicability/test_production_path.py); each file pinned to the commit that created it, or last changed it
#: under OD-5 (SR-05, 2026-12-07: the related-term map ships as package data).
RULING_P3_APPLICABILITY_020 = {
    "mao/applicability/__init__.py": ("1cecc37", "applicability engine candidate package, unwired"),
    "mao/applicability/engine.py": ("b361a1f", "s.5-s.11 rules over the frozen related-terms@rule-0.2 map; rule codes; SR-05 package-data load"),
    "mao/applicability/related_terms_rule_0_2.json": ("b361a1f", "SR-05: byte-identical package-data copy of the frozen related-term map"),
    "mao/applicability/model.py": ("ab6c6d9", "s.2/s.3 types, closed lists, value-free coded typed errors, opaque repr"),
    "mao/applicability/normalise.py": ("1cecc37", "s.4 F0 normalisation and the NAME grammar"),
}


#: The dashboard / Evals-tab integration (OD-4, P04 step 1): the dashboard package, its committed evidence bundle
#: and the operator gate on the legacy /eval/* routes. Each path is pinned to the commit that made it, like
#: RULING_P2_U3, so a later edit is still stray. The bundle is pinned at its rebuild on the integration commit:
#: it carries a positional JSON pointer into reports/REPORT_INDEX.json, which every integration appends to.
RULING_P3_DASHBOARD = {
    "app/dashboard/.gitattributes": ("2eb3791", "byte-exact checkout of the committed bundle"),
    "app/dashboard/__init__.py": ("2eb3791", "dashboard package"),
    "app/dashboard/pointers.py": ("2eb3791", "independent RFC 6901 pointer reader"),
    "app/dashboard/build.py": ("65f97e5", "bundle builder: reads every source from git objects at one commit"),
    "app/dashboard/model.py": ("65f97e5", "presentation model (one family per chart, one metric)"),
    "app/dashboard/policy.py": ("65f97e5", "public-audience policy and the withheld-text screen"),
    "app/dashboard/spec.py": ("65f97e5", "the pinned source spec and the public lineage"),
    "app/dashboard/release_tests.py": ("65f97e5", "new: reads the release tests' table rows and landmark lists for the builder"),
    "app/graph_explorer.py": ("7d78818", "the graph tab says what is drawn and that its links are unchecked, with a shape per kind and a table"),
    "app/dashboard/bundle.py": ("06503b5", "bundle loader: allowlist, sha256, schema, audience, recorded screen"),
    "app/dashboard/public_check.py": ("65f97e5", "verify-public classification of every pin"),
    "app/dashboard/dashboard_app.py": ("da2ba69", "the standalone page"),
    "app/dashboard/ui.py": ("062ede9", "the Evals tab inside the existing app. A33: the public tab opens on the release tests, Phase 2 below and closed"),
    "app/dashboard/DATA_LICENSE.md": ("bad5cb2", "CC BY 4.0 for the evidence summaries (D-05)"),
    "app/dashboard/data/evidence.json": ("65f97e5", "the evidence bundle, rebuilt with the ninth and tenth release tests"),
    "app/dashboard/data/MANIFEST.json": ("65f97e5", "its manifest, rebuilt with it"),
    "mao/api/routes/evaluation.py": ("18f10a2", "the legacy /eval/* diagnostics are operator-only (owner ruling 2026-10-29)"),
}


#: P04 release preparation (owner decisions D-04, D-05, D-11 and SR-02/SR-12/SR-13), each pinned to its commit.
RULING_P3_P04_RELEASE = {
    "mao/core/rate_limiter.py": ("0b60e3d", "SR-02/D-04: per-IP and per-user buckets plus a global daily cap, counted on both the Redis and the in-process path (Tier B MEDIUM-1)"),
    "mao/api/client_address.py": ("bf99d3f", "SR-02/D-04: the address the limit counts by, read from the right of the browser-facing chain the UI forwards unchanged, with the hop rule applied once here (P04 round 3 HIGH-A) and the hop-count observation counting that chain (HIGH-B), across a trusted loopback hop and a size bound (Tier B HIGH-2)"),
    "mao/api/routes/records.py": ("3539dd5", "SR-13: the anonymous /feedback comment is bounded and the write is rated"),
    "mao/api/executor.py": ("a4f7a52", "P04-F1: get_executor hands out a pool that can accept work, and restart_executor shuts the one it replaces down (Tier B MEDIUM-5)"),
    "mao/api/chat_support.py": ("2bddd16", "P04 round 3: _may_cache_response, _protected_token_stream and _persist_session moved out of the Join-owned main.py unchanged, so main.py stays under its 800-line bound; main.py re-imports and calls them by name"),
}


#: D-03 v1 (SR-01; owner decision "release v1 ships D-03 as tier 1 + tier 3 only"): the one retrieval seam with
#: its bounded retry, and the structured "evidence service unavailable" refusal on the graphrag, clinical and
#: summarizer routes, passed through the supervision chain unjudged and carried to the UI. Each file pinned to the
#: commit that made it. Checked FIRST: graphrag_agent.py and sse.py have earlier pins (P3-CTX-F1, F4, F4-3) and
#: hybrid.py its W10 wave blob, all of which this ruling supersedes.
RULING_P3_D03_V1 = {
    "mao/rag/retrieval/hybrid.py": ("8ad0126", "SR-01 / D-03 v1: PackageUnavailable, package_failures seam, bounded retry; never []; deadline docstring (re-review LOW-4)"),
    "mao/rag/retrieval/pipeline.py": ("9ec5701", "SR-01 / D-03 v1: every package step of retrieve() runs inside the seam"),
    "mao/agents/evidence_refusal.py": ("9ec5701", "SR-01 / D-03 v1: the structured refusal (new)"),
    "mao/agents/graphrag_agent.py": ("9ec5701", "SR-01 / D-03 v1: refuse on a package failure in the query or ANY sub-query"),
    "mao/agents/clinical_agent.py": ("9ec5701", "SR-01 / D-03 v1: refuse before the web search and the synthesis"),
    "mao/agents/summarizer_agent.py": ("9ec5701", "SR-01 / D-03 v1: refuse instead of 'nothing to summarise'"),
    "mao/graph.py": ("9ec5701", "SR-01 / D-03 v1: a refusal passes the supervision chain unjudged; topology unchanged"),
    "mao/api/sse.py": ("9ec5701", "SR-01 / D-03 v1: the metadata frame carries the refusal marker when present"),
}


#: P07 model-layer foundations, Task 1 (serving identity on every provider call) and Task 3 (entailment): each file pinned to the commit that
#: made it. Checked FIRST: gateway.py has an earlier pin (P05 egress R3), whose authorise calls this leaves unchanged.
RULING_P3_MODEL_LAYER = {
    "mao/providers/serving.py": ("5d3f229", "P07 T1: new: the content-free serving-identity record, its header allowlist and refusals"),
    "mao/providers/serving_sink.py": ("76d8050", "P07 T1: new: the bounded, non-blocking, local-file sink for those records"),
    "mao/providers/llm/base.py": ("1c35c31", "P07 T4: LocalEgressRefused moves here, so the request path need not import local_hf"),
    "mao/providers/llm/groq_provider.py": ("91e274b", "P07 T1: complete and stream report who served the call"),
    "mao/providers/gateway.py": ("1c35c31", "P07 T4: every path dispatches through provider_for; authorise and SR-17 are unchanged"),
    "mao/providers/registry.py": ("1304545", "P07 T4: new top-level local-binding names, consulted by ModelRegistry.default; the fence is unchanged"),
    "mao/providers/llm/local_openai.py": ("1304545", "P07 T4: new: the digest-pinned, loopback-only local provider"),
    "mao/providers/llm/local_hf.py": ("1c35c31", "P07 T4: imports LocalEgressRefused, same class and qualified name, from base.py"),
    "mao/providers/structured.py": ("fb09318", "P07 T2: new: bounded schema validation with a recorded F12 retry that fails closed"),
    "mao/agents/domain_classifier.py": ("3413790", "P07 T2: the demonstration adoption: the label is validated through the structured helper, UNSCOPED on refusal"),
    "mao/core/llm.py": ("5d3f229", "P07 T1: chat_with_serving reads the served model and allowlisted headers; chat_with_usage delegates"),
    "mao/entailment/__init__.py": ("42c2c5a", "P07 T3: new: the standalone, unwired citation-entailment library"),
    "mao/entailment/base.py": ("42c2c5a", "P07 T3: new: the entails interface, its three verdicts and its registry"),
    "mao/entailment/lexical.py": ("42c2c5a", "P07 T3: new: the deterministic lexical baseline (standard library only)"),
    "mao/entailment/nli.py": ("42c2c5a", "P07 T3: new: the offline-only NLI adapter; no model is registered by default"),
}


#: NLI-F1 (owner decision 2026-12-10; Tier A, candidate): the entailment score is read by the model's own label
#: names, as a probability, and an unknown label set supports no claim. Thresholds unchanged.
RULING_P3_NLI_F1 = {
    "mao/eval/nli_checker.py": ("beaadcb", "NLI-F1: index 2 was read as entailment; on the shipped model it is neutral"),
}


#: P11 launch readiness (owner GO for sections 1 and 2, 2026-12-13; Tier A, candidate): the public demo's capacity
#: check (NCBI's rate and PubMed's reachability), the withheld articles, the source labels and the public page's
#: notices. Each file is pinned to the commit that last changed it. Checked FIRST.
RULING_P3_P11 = {
    "app/public_page.py": ("f98d5ef", "new: the privacy notice, the problem link, the graph tab's label, the Evals bundle's date. In-image ruling: the starting message. Owner 2026-12-23: the question hint. Page review 2026-12-23: the graph label and results dates corrected, the page's wording. Owner 2026-12-23: two privacy notices. A33: two public tabs, the report tab's switch, folded privacy box, plain refusals, examples, the selected tab's colour on the button, the chat panel's width by its id"),
    "mao/trust/handoff/schema.py": ("4c8ffd8", "In-image ruling (2026-12-19): the invented example address in a comment uses example.org"),
    "mao/core/deident/fields.py": ("8400522", "Privacy-stop ruling (2026-12-19): no label inside an email or URL (address_spans). Owner GO 2026-12-23: spellings() lists the labels of a type"),
    "mao/core/deident/pasted_tables.py": ("7fc03d4", "Owner 2026-12-23 (A27) new: the data row under a pasted header row is hidden whole"),
    "mao/core/deident/labelled_numbers.py": ("188c61b8", "Owner GO 2026-12-23 new: six or more digits after an identifier label, in any grouping"),
    "mao/core/deident/freetext.py": ("d8f76c03", "Privacy-stop ruling: DOB shapes, any-case postcode and NI, 0044 and 001 prefixes. Narrowing ruling (2026-12-20): valid dates only. Review of 2026-12-23: a number beside a date and a street after one"),
    "mao/core/deident/layout.py": ("657cdf1a", "Privacy-stop ruling: value-first cells bounded by the previous field; person labels judge both sides. Narrowing ruling: an isotope-prefixed tracer is not a name"),
    "mao/core/deident/values.py": ("1b84221", "Launch fix (2026-12-23): the token separator matches one way, so spaced text cannot stall the scrubber; same language. Owner GO 2026-12-23: a range of decimals is not a date of birth"),
    "mao/core/deident/glue.py": ("8516d26", "Privacy-stop ruling new: the narrow left glue at a known label"),
    "mao/core/deident/residual.py": ("9fa5c559", "Privacy-stop ruling new: the fail-closed residual check. Narrowing ruling: valid dates, 8+ digits or an identifier grouping. Owner GO 2026-12-23: labelled numbers, hyphenated or dotted NI, + country codes, 12th of March 1948"),
    "mao/core/pii_scrubber.py": ("f21a762", "Privacy-stop ruling: glued view, unstaged shape pass, residual edits. Narrowing ruling: a grouping a removal took part of is removed whole"),
    "mao/trust/inputs/limits.py": ("8516d26", "Privacy-stop ruling: upload text capped at 40,000 characters; the refusal names its unit"),
    "mao/trust/inputs/boundary.py": ("8516d26", "Privacy-stop ruling: the extracted-text refusal names its unit"),
    "mao/agents/clinical_agent.py": ("8516d26", "Privacy-stop ruling: the extracted-text refusal names its unit"),
    "mao/evallab/arenas/regression.py": ("4191035", "Owner rulings 2026-12-20: phase1-privacy-corpus@1.3.0 successor baseline at 4ab71d7"),
    "mao/api/report_uploads.py": ("4898a95", "Uploads-off ruling (2026-12-20) new: PDF reports refused with one fixed message"),
    "app/evallab/lab_app.py": ("e948c4a", "Container-L4 ruling (2026-12-19): the dataframe width through _stretch for Streamlit 1.40"),
    "mao/api/capacity_release.py": ("3a4e067", "new: releases an admitted question's reservation when its response is over"),
    "mao/api/chat_support.py": ("b98a452", "no turn is saved and no answer cached on a public Space"),
    "mao/core/capacity.py": ("062ede9", "new: PubMed's reachability, the pause and the per-client bound; no refusal for PubMed (OD-P11-3). A33: the busy message names the network, the limit unchanged"),
    "mao/core/rate_limiter.py": ("3a4e067", "daily_cap_reached, read only, so a refusal names the day's limit"),
    "mao/data/source_labels.json": ("8042aad", "new: year, article type and PMID of the 584 served articles"),
    "mao/data/withheld_articles.json": ("f44c54c", "PMC9022811 (Expression of Concern); PMC13111897 (names a child by initials; ruling A17)"),
    "mao/rag/retrieval/serving.py": ("38ef6a8", "withheld articles dropped after retrieval on either tier"),
    "mao/rag/source_labels.py": ("19d2750", "new: a source's year and kind; a guideline; mixed types by precedence"),
    "mao/rag/retrieval/graph.py": ("748d008", "review M-b: the synonym log line names no term of the question"),
    "mao/rag/retrieval/pipeline.py": ("748d008", "review LOW-1: no retrieval cache on a public Space"),
    "mao/rag/withheld.py": ("65d963e", "new: the withheld list, by PMCID or PMID, on any id a result carries"),
    # P11 M-1/M-2 in P04J's public search (supersedes RULING_P3_P04J for these four)
    "mao/public_search/pubmed.py": ("ebd4cfb", "M-1: nothing sent while PubMed is known down; each request reported. Third run K05: no joining words sent. Fifth-run ruling 1: the term built from the question's concepts (medicines in the title, other content words untagged; only question, comparison and filler words dropped). Sixth-run ruling 1: medicines in the title AND whole concepts of the frozen concept vocabulary; no other word sent. Seventh-run ruling 1: medicines in the title, every other content word OR'ed (none dropped), about forty Best Match candidates, the question authorised before sending"),
    "mao/public_search/library.py": ("062ede9", "M-2: no withheld passage; the year and kind label from any PMCID form. A33: an unknown kind is left out of the line"),
    "mao/public_search/respond.py": ("062ede9", "M-2: no withheld PubMed record; each study's label. A14/A15: dosing and scope rules first. A14 layer 2: doses hidden. Third run K05: only what concerns a medicine named. Fourth-run rulings 2 and 3: by title or major topic, every medicine named. Sixth-run ruling 2: a personal reference with a medicine or a dose gets the refusal with the general-terms line. Seventh-run ruling 1: candidates reranked on the text shown, doses hidden first; nothing shown if the reranker is unavailable Eighth-run ruling 2: the population gate before ranking. Ruling 4: a busy ranking shows the busy message.. A33: a greeting or a question about the demo gets what it does, after the dosing rules; titles linked"),
    "mao/public_search/medicines.py": ("af21bfc", "Third run K05 new: the medicines a question names, and whether a record or passage concerns them. Fourth-run ruling 3: every medicine named. Fifth-run rulings 2 and 3: the frozen MeSH vocabulary (classes, members, lookalikes); a study's title must name every asked medicine. Review HIGH-1: medicines outside the vocabulary required in the title"),
    "mao/data/medicine_vocabulary.json": ("dc4f474", "Fifth-run ruling 2 new: the frozen medicine vocabulary, built from MeSH by scripts/build_medicine_vocabulary.py, source recorded. Review HIGH-1/LOW-2: Lixiana, Sinemet, Madopar, ACE-I, Xa inhibitors. Sixth-run ruling 1: antipsychotics and proton pump inhibitors"),
    "mao/public_search/concepts.py": ("970123d", "Sixth-run ruling 1 new: the conditions, non-drug interventions and populations a question names, read whole from the frozen concept vocabulary. Review MEDIUM-5, LOW-12: short abbreviations only in capitals, a-fib whole. Seventh-run ruling 1: leftover content words and the recognised phrases a concept does not carry whole"),
    "mao/public_search/rerank.py": ("bd5bd31", "Seventh-run ruling 1 new: the pinned MedCPT cross-encoder chooses which candidates are shown, failing closed. Dev-benchmark rulings 3 and 7: read only from the directory the image ships it in. Dev-benchmark ruling 2 and the ruling on the tuning: all forty candidates at 192 tokens in fp32, the top study above 1.5 and further ones above 12.0; one rerank at a time, one question waiting, a further one refused as busy. Review LOW-1: a score that is not a finite number shows nothing Eighth-run ruling 4: a busy ranking is RerankBusy; warm() loads and scores once at start-up."),
    "mao/public_search/display.py": ("062ede9", "M-2: the year and kind label on each study's line. A14 layer 2: the dose note. Third run: the treatment line at the top. Ruling on the tuning: the searching line the chat shows while it works Eighth-run ruling 4: the busy message and state.. A33: linked titles and the few-matches line, behind a flag earlier runs are checked without"),
    "mao/rag/reranker_registry.py": ("da28399", "Dev-benchmark ruling 7: the MedCPT entry records its model card's public-domain notice (card sha256) and that it ranks the public search"),
    "mao/public_search/populations.py": ("beb56f0", "Eighth-run ruling 2 new: the population gate; every condition or population a question names is named by what is shown, and no conflicting subtype is Review HIGH-1/2: a negated population is not named; a sibling subtype named without the one asked is dropped. Ninth-round stop (a, b, c) and its review: age groups met without an age restriction, outcomes to prevent ungated, siblings read in the population; a population never an outcome. Ninth-run ruling a/b/c and its review: qualifier categories, conflict pairs and negation, read by pattern; an unknown medicine fails closed."),
    "mao/data/population_gate.json": ("beb56f0", "Eighth-run ruling 2 new: the gate's frozen subtypes, extra names, narrower concepts and conflicts, curated by hand and tuned on the stored dev benchmark only Review HIGH-2: sibling subtypes; bipolar disorder against depression. Ninth-round stop: age conflicts, more age names, middle-aged adults. Ninth-run ruling: qualifiers by category, their patterns and conflict pairs."),
    "mao/data/concept_vocabulary.json": ("a0503bf", "Sixth-run ruling 1 new: the frozen concept vocabulary, built from MeSH and curated phrases by scripts/build_concept_vocabulary.py, source recorded. Review MEDIUM-5: no everyday word as a name"),
    "mao/api/emergency.py": ("4898a95", "Third run P12 and sixth-run ruling 2: on the public demo the dosing or personal refusal under an emergency message (the check unchanged). Uploads-off ruling: the validation handler answers the fixed refusal after the emergency check"),
    "mao/public_search/doses.py": ("48a1992", "A14 layer 2 new: every dose amount shown on the public demo is replaced by a visible marker (after its review). Third-run rulings 4 and 5: more units and strengths closed, over-masking reduced. Review round 8: per-cent forms closed, exceptions narrowed. Round 9: intervals, wider per-cent forms, P powers, frequencies, brackets, ratios; w/v, concentrations, inhaled and nasal strengths. Fourth-run ruling 6: linear time on long texts, output unchanged. Fifth-run ruling 6: counts before study nouns and names glued to digits kept, a record's title judged by itself; TNK shorthand hidden. Review MEDIUM-3/4: counts after dose words and glued shorthand. Sixth-run ruling 3: years, dates, registration dates and links kept visible. Review MEDIUM-2/3/4: no date, year range or link kept beside a dose; a journal citation kept whole. Dev-benchmark ruling 5: a 5-HT receptor subtype list is a name. Eighth-run ruling 1: a range with any part hidden is hidden whole Review MEDIUM-1/2: ranges joined by up to, through, until or a tilde, and comparator strengths, hidden whole."),
    # P11 M-5: the saved example searches
    "mao/public_search/saved.py": ("9adc90b", "M-5 new: the saved example searches, read from the committed store only"),
    "mao/public_search/rules.py": ("7b04632", "A14/A15 new: the personal-dosing refusal and the scope check, by rule (after their review; run 2 misses D01, D06 fixed and reviewed). Fourth-run ruling 4: changing, skipping, extra and most-per-day forms refused. Fifth-run ruling 7: changes of how often refused, general questions about patients not, stains not read as statins. Review MEDIUM-1/2, LOW-1: frequency forms, someone, stokes. Sixth-run ruling 2: personal_medicine and PERSONAL_REFUSAL. Review MEDIUM-7: pronouns without apostrophes, a close person named alone. Seventh-run ruling 5: a bare they/them/their is not personal. A33: the emergency line and the follow-up advice in the out-of-scope reply; the about-demo reply with the emergency line"),
    "mao/data/saved_searches.json": ("35ae84e", "M-5: nine saved searches, written by the search code at 789bbde (seventh-run, dev-benchmark and tuning rulings: forty candidates reranked, two floors, one waiting; their review) Re-stored at 1cd1322 (eighth-run rulings: whole ranges, the population gate, the busy state). Re-stored at 8df0745 (ninth-round stop: the gate fixes and their review). Re-stored at dcb7524 (ninth-run ruling: the qualifier gate and its review)."),
    "mao/safety/emergency.py": ("ced1100d", "Senior reviewer 2026-12-24: only the word stroke and a call for help earns the notice; heart attack signs, asked only when nothing else gave a message, earn the message"),
}


#: P04J (owner, 2026-12-13, Tier A): the public demo is evidence search: live PubMed (the authors' own conclusions,
#: verbatim, from systematic reviews, meta-analyses, RCTs and guidelines only) and library passages above a closeness
#: floor, with no model call. Checked FIRST, after the Join and E-GD rulings: it supersedes the pins of the files it
#: changes.
RULING_P3_P04J = {
    "mao/public_search/__init__.py": ("1996fed", "P04J: the public search package (new)"),
    "mao/public_search/pubmed.py": ("d5a5da3", "P04J (review fixes): esearch and efetch over httpx, defusedxml, the publication-type filter (new)"),
    "mao/public_search/library.py": ("1996fed", "P04J: library passages above the closeness floor (new)"),
    "mao/public_search/display.py": ("4a7970c", "P04J (review fixes, search disclaimer): the fixed text and the one layout (new)"),
    "mao/public_search/respond.py": ("bd48df2", "P04J (submit_in_context): the one entry both routes call; refusals as run_graph answers them (new)"),
    "mao/api/public_search_route.py": ("d5a5da3", "P04J (review fixes): both chat routes on the public demo; nothing cached or stored (new)"),
    "mao/api/main.py": ("1996fed", "P04J: on the public demo both routes call the search instead of the graph"),
    "mao/api/sse.py": ("1996fed", "P04J: the whole text in one frame; the search on the metadata frame"),
    "app/streamlit_app.py": ("d5a5da3", "P04J (review fixes): an abstract with no labelled conclusion is shown collapsed"),
}


#: P04H with P10 (senior reviewer and owner, 2026-12-12): the merge of p3/public-safety a4d2e4a into the quote-only
#: writer. Each file below was changed by both sides and is pinned at the merge. Checked FIRST.
RULING_P3_P04H_P10 = {
    "mao/rag/retrieval/pipeline.py": ("357675d", "D-03 HA's seam and P10's unlogged query, both kept"),
    "mao/safety/verification.py": ("8446b80", "P04I: the judge reads the chosen quotes, not the lines code writes"),
    "mao/agents/router.py": ("fa1634e", "on the public demo every intent but chitchat goes to the quote-only path"),
    "mao/agents/chitchat_agent.py": ("fa1634e", "the fixed replies can be recognised"),
    "mao/agents/llm_council.py": ("8446b80", "P04I: the council reads the chosen quotes, not the lines code writes"),
    "mao/safety/policy.py": ("f4bf26d", "review_may_be_skipped: the one rule for skipping a review; version 2026.12-2"),
    "mao/agents/answer_correction.py": ("f4bf26d", "a council that did not review is never corrected"),
    "mao/agents/graphrag_agent.py": ("60f7421", "library only on the public demo: no live PubMed or web search"),
    "mao/agents/clinical_agent.py": ("60f7421", "library only on the public demo: no clinical web search"),
    "mao/core/web_search.py": ("60f7421", "library only on the public demo: the web search sends nothing"),
    "mao/data/ingest_pubmed.py": ("60f7421", "library only on the public demo: the PubMed search sends nothing"),
    "mao/tools/builtin.py": ("60f7421", "library only on the public demo: the Wikipedia tool sends nothing"),
    "mao/agents/quoted_answer.py": ("8446b80", "P04I: review_input, the chosen quotes and caveats under their labels"),
    "mao/api/streaming.py": ("fa1634e", "no raw provider tokens on the public demo"),
}


#: D-03 HA (OB-1; design MAO-D03-HA@0.1.0 r2.1 and C-1..C-9, ratified by the owner 2026-12-10): retrieval is served
#: from a verified in-image replica when the cloud package cannot be queried. Checked FIRST: it supersedes the
#: D-03 v1, dashboard, P04, P04C, F4 and P3-GLUED-F1 pins of the files it changes.
RULING_P3_D03_HA = {
    "mao/rag/retrieval/serving.py": ("5148416", "D-03 HA: the one seam that decides the tier (new)"),
    "mao/rag/retrieval/replica.py": ("5148416", "D-03 HA: tier 2: staging, verification, the latch and the query (new)"),
    "mao/rag/retrieval/replica_identity.py": ("5148416", "D-03 HA: the content digest and the identity checks; the pin ships None (new)"),
    "mao/rag/payload_fields.py": ("5148416", "D-03 HA: the payload tuple, a leaf both sides import (new)"),
    "mao/rag/local_qdrant.py": ("5148416", "D-03 HA: the one local-mode constructor, a leaf (new)"),
    "mao/rag/vector_topology.py": ("5148416", "D-03 HA: imports both leaves"),
    "mao/rag/retrieval/hybrid.py": ("5148416", "D-03 HA: package_failures moved to serving.py; nothing else"),
    "mao/rag/retrieval/pipeline.py": ("5148416", "D-03 HA: candidates come from the seam; only a cloud list is cached"),
    "mao/agents/graphrag_agent.py": ("2e641d7", "D-03 HA: no handler reads a retrieval failure as no documents; the tier is noted"),
    "mao/agents/clinical_agent.py": ("2e641d7", "D-03 HA: likewise"),
    "mao/agents/summarizer_agent.py": ("2e641d7", "D-03 HA: likewise"),
    "mao/core/state.py": ("2e641d7", "D-03 HA: evidence_tier is declared"),
    "mao/api/finalize.py": ("5148416", "D-03 HA: the tier label, in metadata only"),
    "mao/api/sse.py": ("5148416", "D-03 HA: the frame carries the label when present"),
    "mao/api/chat_support.py": ("5148416", "D-03 HA: a tier-2 answer is not cached"),
    "mao/api/protected_input.py": ("5148416", "D-03 HA: our own notices are not replayed into a prompt"),
    "mao/memory/interface.py": ("5148416", "D-03 HA: a tier-2 answer is not remembered"),
    "mao/eval/retrieval_metrics.py": ("5148416", "D-03 HA: an outage ends an evaluation"),
    "mao/api/routes/evaluation.py": ("5148416", "D-03 HA: an evaluation outage is a 503"),
    "mao/rag/retrieval/sparse.py": ("e5c4331", "D-03 HA: the sparse query's words come from the shipped word list"),
    "mao/data/corpus_v1_vocabulary.txt": ("5f8daeb", "D-03 HA: that word list, checked against the package's pin (new)"),
}


#: P10 public safety (owner GO 2026-12-11; Tier A, candidate): the emergency check, the public notices and the
#: attachment refusal, the reworded disclaimer, and no visitor's words in a log. Checked FIRST: verification.py has
#: an earlier pin (P04C), which this ruling supersedes.
RULING_P3_P10 = {
    "mao/safety/emergency.py": ("eef377d", "P10: the plain emergency rule (new). Tenth-run ruling and its safety-text review: the stroke message names no medicine and says the emergency service; a seizure gets the other message unless a stroke sign of its own is named"),
    "mao/safety/public_notice.py": ("99d896c", "P10: the public notices and the public-Space predicate (new)"),
    "mao/api/emergency.py": ("99d896c", "P10: the emergency check and attachment refusal at both chat routes (new)"),
    "mao/safety/verification.py": ("709b42b", "P10: the disclaimer's wording only"),
    "mao/report/report_card.py": ("709b42b", "P10: the disclaimer's wording and the card's title"),
    "mao/guardrails/input_guardrails.py": ("709b42b", "P10: the off-topic message's wording only"),
    "mao/agents/router.py": ("709b42b", "P10: the question and the raw label are not logged"),
    "mao/agents/query_decomposer.py": ("709b42b", "P10: the model's reply to the question is not logged"),
    "mao/core/web_search.py": ("709b42b", "P10: queries, and errors that carry them, are not logged"),
    "mao/core/logging_config.py": ("709b42b", "P10: HTTP clients do not log URLs, which carry queries"),
    "mao/data/ingest_pubmed.py": ("709b42b", "P10: queries are not logged"),
    "mao/agents/chitchat_agent.py": ("709b42b", "P10: the greeting is not logged"),
    "mao/rag/retrieval/pipeline.py": ("709b42b", "P10: the query is not logged"),
    "mao/rag/retrieval/graph.py": ("709b42b", "P10: the query is not logged"),
}


#: P04C evidence path (owner decision 2026-12-10; Tier A, candidate): one evidence bundle per request. Checked FIRST:
#: four of these files have earlier pins, which this ruling supersedes.
#: P04F to P04H grounded writer (owner decisions 2026-12-10 and 2026-12-11; Tier A, candidate): answers made
#: only of checked quotes. Checked FIRST: several of these files have earlier pins, which this ruling supersedes.
RULING_P3_P04H = {
    "mao/agents/quoted_answer.py": ("41603e8", "P04H: the answer is only checked quotes with their sources (new)"),
    "mao/agents/answer_correction.py": ("41603e8", "P04H: one correction of a grounding failure, as a new selection (new)"),
    "mao/agents/graphrag_agent.py": ("41603e8", "P04H: the writer selects quotes; a cut-off reply is a failure; on D-03 HA's tier note"),
    "mao/agents/llm_council.py": ("41603e8", "P04H: every member is told the question; accuracy gets the owner's rule"),
    "mao/safety/verification.py": ("41603e8", "P04H: the judge is told the question"),
    "mao/agents/tool_agent.py": ("41603e8", "P04H: no tool input in the debug log"),
    "mao/tools/registry.py": ("41603e8", "P04H: a failing tool reports its exception type only"),
    "mao/tools/builtin.py": ("41603e8", "P04H: Wikipedia is authorised before the request"),
    "mao/core/web_search.py": ("41603e8", "P04H: trusted sites only, by parsed IDNA host; no query or URL in the log"),
    "mao/core/state.py": ("41603e8", "P04H: the correction flag is declared; on D-03 HA's evidence_tier"),
    "mao/graph.py": ("41603e8", "P04H: the correction node; a withheld answer says why, honestly"),
    "mao/api/tracing.py": ("41603e8", "P04H: correction flags, content-free"),
    "mao/prompts/evidence_qa.py": ("41603e8", "P04H: graphrag.synthesis 4.0.0 and graphrag.correction 3.0.0: select quotes"),
    "mao/prompts/verification.py": ("41603e8", "P04H: verifier.question and council.accuracy.question"),
    "mao/rag/evidence_bundle.py": ("41603e8", "P04H: labels shared with the quote check; external snippets as whole runs"),
}


RULING_P3_P04C = {
    "mao/rag/evidence_bundle.py": ("3a8cceb", "P04C: the one evidence bundle: passage selection and its rendering (new)"),
    "mao/eval/nli_checker.py": ("3a8cceb", "P04C: claims matched to sentence windows; a check that cannot be made raises; pinned model, retried load"),
    "mao/safety/verification.py": ("3a8cceb", "P04C: NLI and judge read the bundle; decimal-safe claims; nli_status"),
    "mao/guardrails/output_guardrails.py": ("3a8cceb", "P04C: an unchecked answer is withheld with its own message"),
    "mao/core/state.py": ("3a8cceb", "P04C: nli_status declared, so LangGraph keeps it"),
    "mao/core/config.py": ("3a8cceb", "P04C: NLI_MODEL_REVISION"),
    "mao/agents/graphrag_agent.py": ("3a8cceb", "P04C: writes from the bundle and publishes it"),
    "mao/agents/clinical_agent.py": ("3a8cceb", "P04C: writes from the bundle, registers only what is sent, publishes it"),
    "mao/agents/summarizer_agent.py": ("3a8cceb", "P04C: knowledge-base mode writes from the bundle and publishes it"),
    "mao/agents/llm_council.py": ("3a8cceb", "P04C: the council reads the bundle, not four whole papers"),
    "mao/agents/domain_supervisor.py": ("3a8cceb", "P04C: reads the bundle"),
    "mao/safety/policy.py": ("3a8cceb", "P04C: nli_enforced, off for this release (P04D)"),
    "mao/api/tracing.py": ("3a8cceb", "P04C: a judge outage is a flag, not a score (P04D)"),
    "mao/core/llm.py": ("3a8cceb", "P04C: no SDK retries underneath ours (P04D); on P07's serving metadata"),
    "mao/core/retry.py": ("3a8cceb", "P04C: a dropped call is repeated here, not in the SDK (P04D)"),
    "mao/providers/gateway.py": ("3a8cceb", "P04C: complete may name a review (P04E); on P07's dispatch"),
    "mao/providers/registry.py": ("3a8cceb", "P04C: the public demo's review models, the owner's dated FA-4 exception (P04E); on P07's local bindings"),
}


def _git(*args: str) -> str:
    """Porcelain and name lists, decoded explicitly as UTF-8 with no newline translation.

    Not `text=True`: that decodes with the host locale (cp1252 on Windows), which raises on bytes
    cp1252 leaves undefined and folds CRLF into LF. Worse, a decode error raised inside
    subprocess's reader THREAD is not re-raised by `subprocess.run`: the call returned 0 with empty
    stdout, so `_blob(pin) != _blob("HEAD")` compared "" with "" and reported no stray - a blob pin
    that could not fail (found while adding RULING_P3_EGRESS_R3, whose six files are all non-ASCII;
    `test_a_blob_pin_reads_a_non_ascii_file_rather_than_nothing` is the non-vacuity assertion). Here
    git's stdout is taken as bytes and decoded in this thread, so a decode error raises; pins compare
    raw bytes through `_blob` / `_same_blob` and never decode at all.
    """
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def _blob(rev: str, rel: str) -> bytes:
    """A file's exact stored bytes at *rev*, never decoded."""
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def _blob_text(rev: str, rel: str) -> str:
    """The same blob, for checks that parse source text: decoded explicitly as UTF-8."""
    return _blob(rev, rel).decode("utf-8")


def _same_blob(rev: str, rel: str) -> bool:
    """Whether *rel* at HEAD is byte-for-byte the blob pinned at *rev*. A line-ending edit differs."""
    return _blob(rev, rel) == _blob("HEAD", rel)


def test_every_request_path_change_is_an_accepted_wave_blob_or_join_owned() -> None:
    changed = _git("diff", "--name-only", BASELINE, "HEAD", "--", "mao", "app").split()
    by_wave = {name: set(_git("diff", "--name-only", BASELINE, w["sha"]).split()) for name, w in WAVES.items()}
    stray = []
    for path in changed:
        owners = [name for name, files in by_wave.items() if path in files]
        if path in JOIN_OWNED:
            assert not owners, f"{path} is Join-owned but a wave changed it"
            continue
        if path in RULING_E_GD_1 or path in RULING_GD_R3:
            continue
        if path in RULING_P3_P11:
            if not _same_blob(RULING_P3_P11[path][0], path):
                stray.append(f"{path} (edited after its P11 commit)")
            continue
        if path in RULING_P3_P04J:
            if not _same_blob(RULING_P3_P04J[path][0], path):
                stray.append(f"{path} (edited after its P04J commit)")
            continue
        if path in RULING_P3_P04H_P10:
            if not _same_blob(RULING_P3_P04H_P10[path][0], path):
                stray.append(f"{path} (edited after the P04H and P10 merge)")
            continue
        if path in RULING_P3_P04H:
            if not _same_blob(RULING_P3_P04H[path][0], path):
                stray.append(f"{path} (edited after its P04H commit)")
            continue
        if path in RULING_P3_P10:
            if not _same_blob(RULING_P3_P10[path][0], path):
                stray.append(f"{path} (edited after its P10 commit)")
            continue
        if path in RULING_P3_D03_HA:
            if not _same_blob(RULING_P3_D03_HA[path][0], path):
                stray.append(f"{path} (edited after its D-03 HA commit)")
            continue
        if path in RULING_P3_P04C:
            if not _same_blob(RULING_P3_P04C[path][0], path):
                stray.append(f"{path} (edited after its P04C commit)")
            continue
        if path in RULING_P3_MODEL_LAYER:
            if not _same_blob(RULING_P3_MODEL_LAYER[path][0], path):
                stray.append(f"{path} (edited after its model-layer commit)")
            continue
        if path in RULING_P3_D03_V1:
            if not _same_blob(RULING_P3_D03_V1[path][0], path):
                stray.append(f"{path} (edited after its D-03 v1 commit)")
            continue
        if path in RULING_P3_EGRESS_R3:
            if not _same_blob(RULING_P3_EGRESS_R3[path][0], path):
                stray.append(f"{path} (edited after its egress-R3 commit)")
            continue
        if path in RULING_P3_SR04:
            if not _same_blob(RULING_P3_SR04[path][0], path):
                stray.append(f"{path} (edited after its SR-04 commit)")
            continue
        if path in RULING_P3_F4_3:
            if not _same_blob(RULING_P3_F4_3[path][0], path):
                stray.append(f"{path} (edited after its F4-3 commit)")
            continue
        if path in RULING_P3_FOUNDATION_MERGE:
            if not _same_blob(RULING_P3_FOUNDATION_MERGE[path][0], path):
                stray.append(f"{path} (edited after the foundation merge)")
            continue
        if path in RULING_P3_F4:
            if not _same_blob(RULING_P3_F4[path][0], path):
                stray.append(f"{path} (edited after its F4 commit)")
            continue
        if path in RULING_P3_CTX_F1:
            if not _same_blob(RULING_P3_CTX_F1[path][0], path):
                stray.append(f"{path} (edited after its P3-CTX-F1 commit)")
            continue
        if path in RULING_P3_R2:
            if not _same_blob(RULING_P3_R2[path][0], path):
                stray.append(f"{path} (edited after its P3-GLUED-F1-R2 commit)")
            continue
        if path in RULING_P3_R1:
            if not _same_blob(RULING_P3_R1[path][0], path):
                stray.append(f"{path} (edited after its P3-GLUED-F1-R1 commit)")
            continue
        if path in RULING_P3_GLUED_F1:
            if not _same_blob(RULING_P3_GLUED_F1[path][0], path):
                stray.append(f"{path} (edited after its P3-GLUED-F1 commit)")
            continue
        if path in RULING_P3_ADV20_5:
            if not _same_blob(RULING_P3_ADV20_5[path][0], path):
                stray.append(f"{path} (edited after its ADV20-5 commit)")
            continue
        if path in RULING_P2_U3:
            if not _same_blob(RULING_P2_U3[path][0], path):
                stray.append(f"{path} (edited after its U-3 commit)")
            continue
        if path in RULING_P3_O3:
            if not _same_blob(RULING_P3_O3[path][0], path):
                stray.append(f"{path} (edited after its O3 commit)")
            continue
        if path in RULING_P3_N1:
            if not _same_blob(RULING_P3_N1[path][0], path):
                stray.append(f"{path} (edited after its N-1 commit)")
            continue
        if path in RULING_P3_BRIDGE:
            if not _same_blob(RULING_P3_BRIDGE[path][0], path):
                stray.append(f"{path} (edited after its bridge commit)")
            continue
        if path in RULING_P3_ENTRY:
            if not _same_blob(RULING_P3_ENTRY[path][0], path):
                stray.append(f"{path} (edited after its Phase-3 entry commit)")
            continue
        if path in RULING_P3_APPLICABILITY_020:
            if not _same_blob(RULING_P3_APPLICABILITY_020[path][0], path):
                stray.append(f"{path} (edited after its applicability-engine commit)")
            continue
        if path in RULING_P3_DASHBOARD:
            if not _same_blob(RULING_P3_DASHBOARD[path][0], path):
                stray.append(f"{path} (edited after its dashboard commit)")
            continue
        if path in RULING_P3_P04_RELEASE:
            if not _same_blob(RULING_P3_P04_RELEASE[path][0], path):
                stray.append(f"{path} (edited after its P04 commit)")
            continue
        if path in RULING_P3_NLI_F1:
            if not _same_blob(RULING_P3_NLI_F1[path][0], path):
                stray.append(f"{path} (edited after its NLI-F1 commit)")
            continue
        if len(owners) != 1:
            stray.append(path)
            continue
        if not _same_blob(WAVES[owners[0]]["sha"], path):
            stray.append(f"{path} (edited after the {owners[0]} merge)")
    assert stray == []


def test_a_blob_pin_reads_a_non_ascii_file_rather_than_nothing() -> None:
    """Every blob pin above is only as good as `_blob`: an empty read compares equal to an empty read."""
    for path in sorted(RULING_P3_EGRESS_R3):
        head = _blob("HEAD", path)
        assert head.strip(), path
        assert any(byte > 127 for byte in head), f"{path} is ASCII; pick another non-vacuity case"


def test_the_committed_join_records_pass() -> None:
    provenance = json.loads((GROUPD / "merge_provenance.json").read_text(encoding="utf-8"))
    assert provenance["ok"] and provenance["merge_order"] == ["W10", "W9", "W8"]
    attestation = json.loads((GROUPD / "jc3_delta_attestation.json").read_text(encoding="utf-8"))
    assert attestation["outcome"] == "ATTESTED" and attestation["unattributed"] == []
    assert [d["path"] for d in attestation["deltas"]] == ["mao/rag/retrieval/hybrid.py"]
    jc1 = json.loads((GROUPD / "jc1_record.json").read_text(encoding="utf-8"))
    assert jc1["ok"] and jc1["served_control_lists_equal_w7s1_frozen_A"]["different"] == []


class TestBlobPinsCompareBytes:
    """A pin compares the exact stored bytes: no locale decoding, no newline translation.

    `_git` used `text=True`, which decodes with the host locale (cp1252 here) and folds CRLF into LF,
    so a line-ending-only edit to a pinned file compared EQUAL, and a blob holding a byte cp1252
    leaves undefined (0x81, 0x8D, 0x8F, 0x90, 0x9D) raised instead of comparing.
    """

    REL = "mao/api/client_address.py"

    def test_a_crlf_variant_of_a_blob_compares_unequal(self, monkeypatch) -> None:
        lf = _blob("HEAD", self.REL)
        assert isinstance(lf, bytes) and b"\r\n" not in lf and b"\n" in lf
        crlf = lf.replace(b"\n", b"\r\n")
        real = _blob

        def edited_at_head(rev: str, rel: str) -> bytes:
            return crlf if rev == "HEAD" else real(rev, rel)

        monkeypatch.setitem(globals(), "_blob", edited_at_head)
        assert not _same_blob("HEAD~0", self.REL), "a line-ending-only edit must break the pin"
        monkeypatch.setitem(globals(), "_blob", real)
        assert _same_blob("HEAD~0", self.REL)

    def test_the_old_text_mode_read_was_blind_to_that_edit(self) -> None:
        """Why the fix is needed: what `text=True` did to the same two byte strings."""
        import io

        lf = _blob("HEAD", self.REL)
        crlf = lf.replace(b"\n", b"\r\n")

        def as_text_mode(data: bytes) -> str:
            return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()

        assert as_text_mode(crlf) == as_text_mode(lf)

    @pytest.mark.parametrize("byte", [0x81, 0x8D, 0x8F, 0x90, 0x9D])
    def test_a_byte_cp1252_leaves_undefined_is_compared_not_decoded(self, byte: int, monkeypatch) -> None:
        with pytest.raises(UnicodeDecodeError):
            bytes([byte]).decode("cp1252")
        payload = b"x = '" + bytes([0xC2, byte]) + b"'\n"         # valid UTF-8 for U+0081 etc.
        real = _blob
        monkeypatch.setitem(globals(), "_blob", lambda rev, rel: payload if rev == "HEAD" else real(rev, rel))
        assert not _same_blob("HEAD~0", self.REL)


class TestIdm1Additive:
    BASE = _blob_text(BASELINE, "mao/providers/registry.py")

    def test_the_joined_registry_is_additive(self) -> None:
        result = idm1_additive(self.BASE, _blob_text("HEAD", "mao/providers/registry.py"))
        assert result["default_bindings_identical"]
        # the one declared non-additive change: E3 (RULING_P3_ENTRY) makes ModelRegistry.default() enforce the fence;
        # its exact blob is pinned by test_every_request_path_change_is_an_accepted_wave_blob_or_join_owned
        assert [p for p in result["problems"] if p != "changed top-level definitions: ['ModelRegistry']"] == []

    def test_a_rebound_role_is_refused(self) -> None:
        mutated = self.BASE.replace("_DEFAULT_BINDINGS: dict[ModelRole, str] = {",
                                    "_DEFAULT_BINDINGS: dict[ModelRole, str] = {ModelRole.VISION: 'x',", 1)
        assert mutated != self.BASE
        result = idm1_additive(self.BASE, mutated)
        assert not result["ok"] and not result["default_bindings_identical"]

    def test_a_new_field_without_a_default_is_refused(self) -> None:
        mutated = self.BASE.replace("    last_verified_at: str = \"\"\n",
                                    "    last_verified_at: str = \"\"\n    licence_text: str\n", 1)
        assert mutated != self.BASE
        assert idm1_additive(self.BASE, mutated)["problems"]


class TestRetrievalInvariant:
    REL = "mao/rag/retrieval/hybrid.py"
    BASE = _blob_text(BASELINE, REL)

    def test_the_w10_delta_leaves_the_success_path_unchanged(self) -> None:
        assert retrieval_invariant(self.REL, self.BASE, _blob_text("HEAD", self.REL))["ok"]

    @pytest.mark.parametrize("old, new", [
        ("limit=2 * depth", "limit=depth"),
        ("key=lambda h: (-float(h.score),", "key=lambda h: (float(h.score),"),
    ])
    def test_a_success_path_change_is_refused(self, old: str, new: str) -> None:
        mutated = _blob_text("HEAD", self.REL).replace(old, new, 1)
        assert mutated != _blob_text("HEAD", self.REL)
        assert not retrieval_invariant(self.REL, self.BASE, mutated)["ok"]


class TestRenamedDeployGuardKeepsItsAssertion:
    """`test_a_build_time_extra_is_named_by_exactly_one_module` became `..._named_by_exactly_its_owners` (one id).

    The original asserted, for pyarrow, that the served surface imports it from exactly ["mao.corpus.source"]. The
    renamed guard asserts importers == sorted(owners) with owners == ("mao.corpus.source",) - the same assertion -
    and still fails when a second module starts importing the exempt extra.
    """

    def test_the_pyarrow_owner_is_unchanged(self) -> None:
        from tests.deploy import test_deployment_manifests as deploy

        assert deploy.BUILD_TIME_ONLY["pyarrow"] == ("mao.corpus.source",)
        deploy.test_a_build_time_extra_is_named_by_exactly_its_owners("pyarrow", ("mao.corpus.source",))

    @pytest.mark.parametrize("extra, owners", [("pyarrow", ("mao.corpus.source",)),
                                               ("torch", ("mao.benchmarks.static_router.records", "mao.entailment.nli",
                                                          "mao.evallab.runs", "mao.providers.llm.local_hf"))])
    def test_a_second_importer_still_fails_the_guard(self, monkeypatch: pytest.MonkeyPatch, extra: str,
                                                     owners: tuple[str, ...]) -> None:
        from tests.deploy import test_deployment_manifests as deploy

        real = deploy._third_party_imports_of
        intruder = ROOT / "mao" / "api" / "main.py"
        monkeypatch.setattr(deploy, "_third_party_imports_of",
                            lambda path: real(path) | ({extra} if path == intruder else set()))
        with pytest.raises(AssertionError, match="served surface imports it"):
            deploy.test_a_build_time_extra_is_named_by_exactly_its_owners(extra, owners)

    def test_the_unreachability_ids_kept_their_original_spelling(self) -> None:
        from tests.deploy import test_deployment_manifests as deploy

        pairs = sorted((e, o) for e, owners in deploy.BUILD_TIME_ONLY.items() for o in owners)
        assert ("pyarrow", "mao.corpus.source") in pairs

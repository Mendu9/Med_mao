# RE-1 compatibility extension 1.0.0 — `mao.observability.run_event_compat/1.0.0`

Authority: owner ruling **E-GD-1** at the Group-D Join (narrow, versioned, non-request only). Implementation:
`mao/observability/compat.py`; tests: `tests/integration/test_groupd_re1_compat.py`; validation record:
`reports/groupd/re1_compat_validation.json`; id mapping: `reports/groupd/run_id_map.json`.

## What is unchanged

- W10's RE-1 validator (`mao/observability/validate.py`, `run_event.check_attrs`): not edited. It still refuses the
  legacy W8/W9 files and accepts every strict run; request runs are validated by it alone.
- Request runs, their privacy/content rule, egress controls, the operator-only runs API (404 without an operator key)
  and the operator-only Streamlit pages.
- Every original W8/W9 run file: read only; its bytes, sha256, path and original run id are recorded.

## What the extension admits (and nothing else)

| scope | rule |
|---|---|
| run kinds | `benchmark`, `evaluation`, `experiment`, `replay`; `request` is refused |
| header | W10's `validate_header`, unchanged, on the canonical run id |
| dataset | the header's dataset must be a frozen public benchmark: W8 gold sets (digests per `reports/w8/gold/DIGESTS.json`), `w7s1-evalset`, `w9-evalset`, the three Phase-1 corpora (registered in `reports/w9/lab/datasets`); digests recomputed at load |
| RE-1 attributes | W10's `check_attrs` (strict, `request=False`) |
| extra attributes | only the keys enumerated per event type in `ALLOWED_EXTRAS`, each with a typed check; `item_id` / `question_id` must be an item of the run's own frozen benchmark; free text, clinical identifiers and unknown keys are refused |
| legacy omissions | `run.completed.latency_ms` missing on a **benchmark** run, or present as a placeholder flagged `timing_valid: false` → `latency_status = NOT_MEASURED` with the reason (never 0, never estimated); `expansion.applied.kind` and `evidence.selected.n_items` missing (W9) → recorded `NOT_RECORDED` |
| run ids | canonical RE-1 ids kept; a legacy bare 32-hex id → `run_<hex>`; one-to-one, collisions refused, original kept |

## Related changes under the same ruling

- `mao/evallab/identity.py`: the run grammar also accepts `run:run_<32hex>` — the frozen RE-1/IDENT-1 form W8 writes;
  the legacy `run:<32hex>` stays readable and resolves through the mapping.
- `mao/observability/explorer.py`: `latency()` returns `None` for a run that completed without a total latency.
- `app/run_explorer/render.py`: an opt-in checkbox shows the W8/W9/Join runs read through the extension.
- The Join's own scoring run was regenerated as a **strict** RE-1 run with its observed elapsed time.

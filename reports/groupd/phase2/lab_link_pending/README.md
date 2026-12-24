# Evaluation Lab link records: prepared, not imported (owner decision needed)

The two records in this directory link the historical W8 decisions to their current dispositions:

* `phase2/P2-FA.W8-ROUTE-HOLD`: ROUTE `RETAIN_INCUMBENT` → HOLD (FA3 Q-12);
* `phase2/P2-FA.W8-REWRITE-MARGINAL`: REWRITE retention marginal (FA3 Q-11).

The owner ruling "Final Exit Gate Completion" §4 authorized them. Each is pointer-bound to `FA3_QUALIFICATIONS.json`.

They are **not** in the Lab store (`reports/w9/lab/imported/`), because importing them requires regenerating the shared
derived index `reports/w9/lab/arenas.json`, and adding one exact-heading rule to `mao/evallab/arenas/spec.py` to place
them. Two rules forbid that:

* `arenas.json` is accepted W9/Join evidence frozen at `92ee54d`;
* the W8 protocol's read-only boundary states: "if the import would require changing an existing Lab file, such as a
  shared index, it is not done and is escalated" (enforced by `tests/w8_reproduction/test_runner.py::test_boundary_is_clean_in_this_repository`).

Commit `213f668` did the import and regenerated the index. The commit that adds this file reverts both.

**Owner decision requested (one of):**

1. **Authorize the additive regeneration of the derived index.** Move both files into
   `reports/w9/lab/imported/w8_reproduction/`, add the rule `(r"^W8 static-router qualification$", "router")`, and
   rebuild `arenas.json` with `scripts/w9_lab.py arenas`. The diff adds the two ids to `arenas.router.decisions` and the
   one rule to `heading_rules`, and changes no existing entry. The W8 boundary check then needs a declared exception for
   that one file.
2. **Accept the link as recorded here, outside the Lab store.** The Lab surface keeps showing the historical
   `RETAIN_INCUMBENT`; the qualification is in `FA3_QUALIFICATIONS.json` and `reports/PHASE_2_REVIEW.md`.

---

## Owner decision (append-only, 2026-10-21)

`reports/groupd/phase2/OWNER_RULING_FINAL_PHASE2_EXIT_DECISIONS.md` §5 chooses **option 2**: the external, append-only
qualification-link option.

* The two records stay here, outside the Lab store.
* The historical `RETAIN_INCUMBENT` record and the frozen Lab index `reports/w9/lab/arenas.json` are preserved unchanged.
* The qualified interpretation (ROUTE = HOLD) is discoverable through `reports/PHASE_2_REVIEW.md` and `FA3_QUALIFICATIONS.json`.
* The protected index is not regenerated for presentation.

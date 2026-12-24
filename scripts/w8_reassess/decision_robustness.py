"""Read-only: would any W8 selection change if each re-executed hosted arm's FRESH outputs replaced its historical ones?
Uses W8's own loader, comparator (paired bootstrap, declared seeds) and eligibility measures. No inference, no writes."""
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import scripts.w8_select as S  # noqa: E402
from mao.benchmarks.static_router import gold as G  # noqa: E402
from mao.benchmarks.static_router import harness  # noqa: E402
from scripts.w8_repro import ledger as L  # noqa: E402
from scripts.w8_repro import runner as R  # noqa: E402

HOSTED = ("SLM_HOSTED_QWEN", "SLM_HOSTED_OSS20B", "LLM")
paths = R.default_paths()
entries = L.Ledger(paths.ledger).entries()


def fresh_records(role: str, arm: str) -> list | None:
    name = f"cell:{role}:{arm}:held_out"
    ends = [e for e in entries if e["kind"] == "END" and e.get("unit") == name and e.get("outcome") == "completed"
            and not e.get("failures")]
    if not ends:
        return None
    body = json.loads(paths.result(R.Unit.parse(name), int(ends[-1]["attempt"])).read_text(encoding="utf-8"))
    return body["items"]


def fresh_rewrite(arm: str) -> dict | None:
    ends = [e for e in entries if e["kind"] == "END" and e.get("unit") == f"scoring:{arm}" and e.get("per_question")]
    return ends[-1]["per_question"] if ends else None


out = {}
for role in ("ROUTE", "EXTRACT", "VERIFY", "REWRITE"):
    arms, results, payloads = S.load_role(role)
    fresh_payloads = dict(payloads)
    swapped, validity = [], {}
    if role == "REWRITE":
        qids = sorted(q["item_id"] for q in G.load("REWRITE")[0] if q["split"] == "held_out")
        for arm in HOSTED:
            pq = fresh_rewrite(arm)
            if pq:
                fresh_payloads[arm] = [pq[q] for q in qids]
                swapped.append(arm)
    else:
        items, _ = G.load(role)
        gold = {i["item_id"]: i.get("gold") for i in items}
        held = sorted(i["item_id"] for i in items if i["split"] == "held_out")
        for arm in HOSTED:
            recs = fresh_records(role, arm)
            if recs:
                by = {r["item_id"]: r for r in recs}
                ordered = [by[i] for i in held]
                fresh_payloads[arm] = harness.payloads(role, gold, ordered)
                swapped.append(arm)
                validity[arm] = {"structured_validity": sum(1 for r in ordered if r.get("valid", True)) / len(ordered),
                                 "provider_failure_rate": sum(1 for r in ordered if not r.get("provider_ok", True))
                                 / len(ordered)}
    metric = {"ROUTE": "macro_f1", "EXTRACT": "mention_f1_exact", "VERIFY": "macro_f1",
              "REWRITE": "hop_recall_at_10"}[role]
    stat = (lambda m: (lambda rows: sum(r[m] for r in rows) / len(rows))) if role == "REWRITE" else \
        (lambda m, role=role: harness.stat_for(role, m))
    hist_cmp, fresh_cmp = S.comparator(role, payloads), S.comparator(role, fresh_payloads)
    primary = {a: (round(stat(metric)(payloads[a]), 4), round(stat(metric)(fresh_payloads[a]), 4))
               for a in payloads if a in HOSTED or a in ("RULE", "CLF")}
    pairs = []
    sel = {"ROUTE": "SLM_HOSTED_QWEN", "EXTRACT": "RULE", "VERIFY": "RULE", "REWRITE": "RULE"}[role]
    for cand in payloads:
        if cand == sel or cand in ("CONST", "RANDOM"):
            continue
        h, f = hist_cmp(cand, sel, metric), fresh_cmp(cand, sel, metric)
        if cand in swapped or h != f:
            pairs.append({"candidate": cand, "vs": sel, "historical": h, "fresh": f})
    if role in ("EXTRACT", "VERIFY"):  # RULE selected as cheapest arm not WORSE than best (SLM_HOSTED_QWEN)
        pairs.append({"candidate": "RULE", "vs": "SLM_HOSTED_QWEN (best)", "historical": hist_cmp("RULE", "SLM_HOSTED_QWEN", metric),
                      "fresh": fresh_cmp("RULE", "SLM_HOSTED_QWEN", metric)})
    out[role] = {"selected": sel, "fresh_arms_swapped": swapped, "primary_hist_vs_fresh": primary,
                 "fresh_eligibility": validity, "selection_relevant_comparisons": pairs}
print(json.dumps(out, indent=1, sort_keys=True))

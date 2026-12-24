"""W8 / M80: one live reachability probe per hosted provider, recorded with a timestamp.

Groq is the only configured hosted provider. The probe is ONE ``models.list()``
through the official SDK (00_RULES Testing: "live provider tests must verify
environment assumptions with the real authenticated SDK"). It sends no request
data. The Hugging Face Hub is probed the same way (one ``model_info`` per pinned
local candidate) because M80 downloads pinned weights from it once.

Output: ``reports/w8/reachability.json`` (content-free: status, error class,
the live ids of the benchmark's hosted candidates, the time).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

OUT = _REPO_ROOT / "reports" / "w8" / "reachability.json"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def probe_groq(wanted: list[str]) -> dict[str, Any]:
    from groq import Groq

    from mao.core.config import cfg

    started = _now()
    try:
        listed = Groq(api_key=cfg.groq_api_key, max_retries=0).models.list()
        ids = sorted(m.id for m in listed.data)
        return {"provider": "groq", "probe": "sdk models.list (groq python SDK, max_retries=0)", "at": started,
                "reachable": True, "n_models": len(ids),
                "benchmark_candidates_live": {w: (w in ids) for w in wanted}}
    except Exception as exc:  # recorded, never retried here (0 blind retries)
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return {"provider": "groq", "probe": "sdk models.list (groq python SDK, max_retries=0)", "at": started,
                "reachable": False, "error_class": type(exc).__name__, "http_status": status,
                "failure_class": "F4"}


def probe_hf(pins: list[tuple[str, str]]) -> dict[str, Any]:
    from huggingface_hub import HfApi

    started = _now()
    out: dict[str, Any] = {"provider": "huggingface_hub", "probe": "HfApi.model_info at pinned revision",
                           "at": started, "models": {}}
    api = HfApi()
    for repo, rev in pins:
        try:
            info = api.model_info(repo, revision=rev)
            out["models"][repo] = {"reachable": True, "sha": info.sha, "pinned": rev, "matches_pin": info.sha == rev}
        except Exception as exc:
            out["models"][repo] = {"reachable": False, "error_class": type(exc).__name__}
    out["reachable"] = all(m.get("reachable") for m in out["models"].values())
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    from mao.providers.registry import BENCHMARK_CANDIDATES, production_records

    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-only", action="store_true",
                        help="re-probe only the Hub pins, keeping the recorded Groq probe (one Groq probe at M80)")
    parser.add_argument("--groq-only", action="store_true",
                        help="re-probe only Groq (before the hosted arms), keeping the recorded Hub probe; the "
                             "previous Groq probe moves to history")
    args = parser.parse_args(argv)

    hosted = sorted({r.model_id for r in (*production_records(), *BENCHMARK_CANDIDATES)
                     if r.provider == "groq" and r.status.value == "active"})
    local = [(r.model_id, r.weights_revision) for r in BENCHMARK_CANDIDATES if r.provider == "hf-local"]
    previous = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"probes": [], "history": []}
    recorded = {p["provider"]: p for p in previous["probes"]}
    groq = recorded["groq"] if args.hf_only and "groq" in recorded else probe_groq(hosted)
    hf = recorded["huggingface_hub"] if args.groq_only and "huggingface_hub" in recorded else probe_hf(local)
    earlier = [p for p in previous["probes"] if p["provider"] == "groq" and p is not groq]
    record = {
        "schema": "mao.w8.reachability/1.0.0",
        "probes": [groq, hf],
        "earlier_probes": [*previous.get("earlier_probes", []), *earlier],
        "history": [
            {"at": "2026-09-27 (materialization)", "provider": "groq", "reachable": False, "http_status": 403,
             "note": "api.groq.com answered 403 'Access denied. Please check your network settings.' with and "
                     "without credentials; escalated as MC-W8-1 (W8_RESOLVED_EXECUTION)."},
            {"at": "2026-09-27T10:18Z", "provider": "groq", "reachable": True,
             "note": "control plane: VPN disconnected by the user; groq.Groq().models.list() succeeded."},
        ],
        "MC_W8_1": "RESOLVED_BY_RESTORED_ACCESS" if groq["reachable"] else "OPEN",
        "hosted_arms": "MEASURABLE" if groq["reachable"] else "NOT_MEASURABLE (F4 infrastructure)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

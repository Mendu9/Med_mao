"""Resource accounting against the declared ceilings (protocol 1.2.8: Usage capture, Cap definition, W-3/W-4).

* Observed usage comes only from captured successful responses.
* Unknown usage is never zero. Output is charged at the attempt's captured request ``max_tokens`` (a hard cap),
  or - when not captured - at the truncation-retry ceiling of its role and model, the largest request the pinned
  gateway can send. Input is an evidence-based bound (not a guarantee): the item's historical per-call input or
  its largest observed fresh prompt, times the model's drift factor R = max(1.10, largest observed ratio), and every
  unknown attempt is re-charged whenever R rises. No evidence -> NoDefensibleBound (the run stops).
* Before every attempt the check adds that attempt's own bound and refuses (F10) if any ceiling would be exceeded.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from scripts.w8_repro.failures import CeilingRefused, NoDefensibleBound

DRIFT_FLOOR = 1.10

#: Declared absolute ceilings (2 x the E_GD_2 estimate), aggregate across all units, per dimension.
CEILINGS = {"local_cpu_wall_hours": 15.42, "hosted_tokens": 1_484_398, "usd": 0.3462}


@dataclass(frozen=True)
class Caps:
    first_call: int
    truncation_retry: int


def request_caps(role: str, model_id: str) -> Caps:
    """The pinned gateway's request ceilings for a role and model (gateway.py 224-245)."""
    from mao.benchmarks.static_router.candidates import all_records
    from mao.benchmarks.static_router.spec import ROLES
    from mao.providers.gateway import _TRUNCATION_RETRY_FACTOR

    answer = ROLES[role].max_tokens
    overhead = all_records()[model_id].reasoning_overhead_tokens
    return Caps(answer + overhead, answer + _TRUNCATION_RETRY_FACTOR * overhead)


def price(model_id: str) -> tuple[float, float]:
    from mao.benchmarks.static_router.candidates import all_records

    record = all_records()[model_id]
    return record.cost_per_1m_input_usd, record.cost_per_1m_output_usd


def historical_per_call_input(arm_record: Mapping[str, Any], split: str = "held_out") -> dict[str, float]:
    """Item -> historical per-call input tokens, from provider-successful items of the W8 arm record."""
    out: dict[str, float] = {}
    for rec in arm_record["splits"][split]["items"]:
        if rec.get("floor") is None and rec.get("provider_ok", True) and rec.get("input_tokens"):
            out[rec["item_id"]] = rec["input_tokens"] / max(int(rec.get("calls") or 1), 1)
    return out


@dataclass
class UnknownAttempt:
    model_id: str
    role: str
    item_id: str
    request_max_tokens: int | None


@dataclass
class Accountant:
    """Aggregate observed + bounded-unknown usage, per dimension, for the whole reproduction."""

    historical_input: dict[tuple[str, str, str], float] = field(default_factory=dict)  # (model, role, item)
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    caps: dict[tuple[str, str], Caps] = field(default_factory=dict)
    ceilings: dict[str, float] = field(default_factory=lambda: dict(CEILINGS))
    observed_tokens: int = 0
    observed_usd: float = 0.0
    local_cpu_wall_hours: float = 0.0
    fresh_prompt: dict[tuple[str, str, str], int] = field(default_factory=dict)
    drift: dict[str, float] = field(default_factory=dict)
    unknown: list[UnknownAttempt] = field(default_factory=list)
    model_successes: dict[str, int] = field(default_factory=dict)

    # ---- evidence and drift

    def drift_factor(self, model_id: str) -> float:
        return max(DRIFT_FLOOR, self.drift.get(model_id, 0.0))

    def _input_evidence(self, model_id: str, role: str, item_id: str) -> float:
        key = (model_id, role, item_id)
        candidates = [v for v in (self.historical_input.get(key), self.fresh_prompt.get(key)) if v]
        if not candidates:
            raise NoDefensibleBound(f"no input evidence for {role}/{model_id}/{item_id}")
        return float(max(candidates))

    def input_bound(self, model_id: str, role: str, item_id: str) -> float:
        return self._input_evidence(model_id, role, item_id) * self.drift_factor(model_id)

    def output_bound(self, model_id: str, role: str, request_max_tokens: int | None) -> int:
        if request_max_tokens is not None:
            return request_max_tokens
        return self.caps[(role, model_id)].truncation_retry

    # ---- recording

    def record_success(self, model_id: str, role: str, item_id: str, prompt_tokens: int,
                       completion_tokens: int) -> None:
        cin, cout = self.prices[model_id]
        self.observed_tokens += prompt_tokens + completion_tokens
        self.observed_usd += (prompt_tokens * cin + completion_tokens * cout) / 1_000_000
        key = (model_id, role, item_id)
        self.fresh_prompt[key] = max(self.fresh_prompt.get(key, 0), prompt_tokens)
        self.model_successes[model_id] = self.model_successes.get(model_id, 0) + 1
        historical = self.historical_input.get(key)
        if historical:
            self.drift[model_id] = max(self.drift.get(model_id, 0.0), prompt_tokens / historical)

    def record_unknown(self, attempt: UnknownAttempt) -> None:
        self._input_evidence(attempt.model_id, attempt.role, attempt.item_id)  # NoDefensibleBound -> run stops
        self.unknown.append(attempt)

    def add_local_cpu_hours(self, hours: float) -> None:
        self.local_cpu_wall_hours += hours

    # ---- totals (unknown attempts are re-charged at the CURRENT drift factor every time)

    def bounded_unknown(self) -> tuple[float, float]:
        tokens = usd = 0.0
        for a in self.unknown:
            tin = self.input_bound(a.model_id, a.role, a.item_id)
            tout = self.output_bound(a.model_id, a.role, a.request_max_tokens)
            cin, cout = self.prices[a.model_id]
            tokens += tin + tout
            usd += (tin * cin + tout * cout) / 1_000_000
        return tokens, usd

    def totals(self) -> dict[str, float]:
        bt, busd = self.bounded_unknown()
        return {"observed_tokens": self.observed_tokens, "bounded_unknown_tokens": bt,
                "observed_usd": self.observed_usd, "bounded_unknown_usd": busd,
                "local_cpu_wall_hours": self.local_cpu_wall_hours}

    def unverified_models(self) -> list[str]:
        """Models with unknown-usage attempts but no successful fresh attempt: their bound is unverified."""
        return sorted({a.model_id for a in self.unknown if not self.model_successes.get(a.model_id)})

    # ---- the forward-looking ceiling check (before an attempt)

    def check_before_attempt(self, model_id: str, role: str, item_id: str, request_max_tokens: int | None) -> None:
        tin = self.input_bound(model_id, role, item_id)
        tout = self.output_bound(model_id, role, request_max_tokens)
        cin, cout = self.prices[model_id]
        t = self.totals()
        tokens = t["observed_tokens"] + t["bounded_unknown_tokens"] + tin + tout
        usd = t["observed_usd"] + t["bounded_unknown_usd"] + (tin * cin + tout * cout) / 1_000_000
        if tokens > self.ceilings["hosted_tokens"] or usd > self.ceilings["usd"]:
            raise CeilingRefused("an attempt would exceed a ceiling")

    def check_local(self, extra_hours: float = 0.0) -> None:
        if self.local_cpu_wall_hours + extra_hours > self.ceilings["local_cpu_wall_hours"]:
            raise CeilingRefused("the local CPU wall-hour ceiling would be exceeded")

    def check_after_item(self) -> None:
        t = self.totals()
        if (t["observed_tokens"] + t["bounded_unknown_tokens"] > self.ceilings["hosted_tokens"]
                or t["observed_usd"] + t["bounded_unknown_usd"] > self.ceilings["usd"]
                or t["local_cpu_wall_hours"] > self.ceilings["local_cpu_wall_hours"]):
            raise CeilingRefused("a ceiling was exceeded")


def cpu_hours_for_interrupted(start_time: float, detected_time: float, heartbeats: list[float],
                              interval_s: float = 60.0) -> float:
    """Wall time charged to an interrupted local process (W-4 / Y-1): up to the earlier of detection and the last
    heartbeat plus one interval; heartbeats before the attempt's START are ignored; without one, up to detection."""
    valid = [h for h in heartbeats if h >= start_time]
    end = detected_time if not valid else min(detected_time, max(valid) + interval_s)
    return max(0.0, end - start_time) / 3600.0


__all__ = ["CEILINGS", "DRIFT_FLOOR", "Accountant", "Caps", "NoDefensibleBound", "UnknownAttempt",
           "cpu_hours_for_interrupted", "historical_per_call_input", "price", "request_caps"]

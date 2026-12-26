"""P08-A3: paid replies. Exact ids, a price ceiling, no data collection, costs recorded, a hard stop on money."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest

from mao.corpus import judge_client as jc
from mao.corpus.judge_client import (
    PAID_MODELS, BudgetStop, JudgeError, JudgeRefused, JudgeSpec, Ledger, PairText, QuotaExhausted, complete,
)

KEY = "sk-or-test-NOT-A-REAL-KEY-1234567890"
QWEN, DEEPSEEK = "qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash"
MISTRAL, GLM = "mistralai/mistral-5-nano", "z-ai/glm-5.3-flash"


def body(text: str | None = "{}", model: str = QWEN, cost: Any = 0.0001, finish: str = "stop", **usage: Any) -> bytes:
    used = {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost,
            "completion_tokens_details": {"reasoning_tokens": 5}, **usage}
    return json.dumps({"model": model, "provider": "Venice", "usage": used,
                       "choices": [{"finish_reason": finish, "message": {"content": text}}]}).encode()


class Fake:
    def __init__(self, reply: bytes | Exception = b"", status: int = 200) -> None:
        self.reply, self.status, self.calls = reply, status, []

    def __call__(self, url: str, data: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
        self.calls.append((url, json.loads(data), headers))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.status, self.reply


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "ledger.jsonl"


def ask(path: Path, transport: Fake, *, model: str = QWEN, text: str = "hello", cap: float = 1.0, key: str = KEY,
        max_tokens: int = 500) -> jc.Reply:
    with Ledger(path, cap) as ledger:
        return complete(model, text, key=key, ledger=ledger, max_tokens=max_tokens, transport=transport)


def spent(path: Path) -> float:
    with Ledger(path, 1.0) as ledger:
        return ledger.spent


# --- what is sent ---

def test_the_paid_models_are_exactly_these_five_with_their_ceilings() -> None:
    assert {m: (p.prompt_usd, p.completion_usd, p.reasoning) for m, p in PAID_MODELS.items()} == {
        QWEN: (0.06, 0.36, "none"), DEEPSEEK: (0.30, 1.20, "none"),
        DEEPSEEK + "-1214": (0.15, 0.60, "none"),
        MISTRAL: (0.0525, 0.15, "low"), GLM: (0.15, 0.50, "low")}


@pytest.mark.parametrize("model", [QWEN + ":free", QWEN + ":batch", QWEN + " ", QWEN.upper(), "qwen/qwen4-max",
                                   "openrouter/auto", DEEPSEEK + "-1017", "", None])
def test_any_other_id_is_refused_before_anything_is_reserved_or_sent(path: Path, model: Any) -> None:
    transport = Fake(body())
    with pytest.raises(JudgeRefused):
        ask(path, transport, model=model)
    assert transport.calls == [] and spent(path) == 0


@pytest.mark.parametrize("model", sorted(PAID_MODELS))
def test_each_request_states_ceiling_privacy_reasoning_and_length(path: Path, model: str) -> None:
    transport = Fake(body(model=model))
    ask(path, transport, model=model)
    (url, sent, headers), = transport.calls
    paid = PAID_MODELS[model]
    assert url == "https://openrouter.ai/api/v1/chat/completions" and sent["model"] == model
    assert sent["provider"] == {"max_price": {"prompt": paid.prompt_usd, "completion": paid.completion_usd},
                                "data_collection": "deny", "require_parameters": True}
    assert sent["reasoning"] == {"effort": paid.reasoning} and sent["max_tokens"] == 500
    assert ("temperature" in sent) is (model != MISTRAL)            # Mistral 5 Nano does not take one
    assert sent["messages"] == [{"role": "user", "content": "hello"}]
    assert KEY not in json.dumps(sent) and headers["Authorization"] == f"Bearer {KEY}" and KEY not in url


def test_the_text_is_authorised_as_public_evidence_before_it_is_sent(path: Path, monkeypatch) -> None:
    seen: list[Any] = []

    def refuse(**kwargs: Any) -> None:
        seen.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(jc, "authorise", refuse)
    transport = Fake(body())
    with pytest.raises(RuntimeError):
        ask(path, transport)
    assert seen[0]["texts"] == ("hello",) and seen[0]["trust_class"] is jc.TrustClass.PUBLIC_EVIDENCE
    assert transport.calls == [] and spent(path) == 0


# --- the reply ---

def test_a_reply_carries_its_tokens_and_cost_and_the_ledger_keeps_them(path: Path) -> None:
    reply = ask(path, Fake(body("text")))
    assert (reply.text, reply.cost_usd, reply.prompt_tokens, reply.completion_tokens, reply.reasoning_tokens,
            reply.provider) == ("text", 0.0001, 100, 20, 5, "Venice")
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["cost_usd"] == 0.0001 and row["prompt_tokens"] == 100 and row["cost_known"] is True
    assert "hello" not in path.read_text(encoding="utf-8")
    assert spent(path) == pytest.approx(0.0001)


def test_the_pinned_build_may_answer_and_no_other_model(path: Path) -> None:
    assert ask(path, Fake(body("x", model=PAID_MODELS[QWEN].build))).text == "x"
    with pytest.raises(JudgeRefused, match="another model"):
        ask(path, Fake(body("x", model="qwen/qwen4-max", cost=0.0002)))
    assert spent(path) == pytest.approx(0.0003)                     # refused, and still paid for


@pytest.mark.parametrize("reply", [body(None), body(""), body("{\"a\":", finish="length"), b"not json", b"[]"])
def test_an_empty_cut_or_unreadable_reply_has_no_text(path: Path, reply: bytes) -> None:
    assert ask(path, Fake(reply)).text is None


# --- the money ---

def worst(model: str, text: str, max_tokens: int) -> float:
    paid = PAID_MODELS[model]
    return ((len(text.encode()) + jc.PROMPT_OVERHEAD_TOKENS) * paid.prompt_usd + max_tokens * paid.completion_usd) / 1e6


def test_a_request_that_could_pass_the_cap_is_not_sent(path: Path) -> None:
    need, transport = worst(QWEN, "hello", 500), Fake(body())
    with pytest.raises(BudgetStop):
        ask(path, transport, cap=need * 0.99)
    assert transport.calls == []
    ask(path, transport, cap=need * 1.01)
    assert len(transport.calls) == 1


def test_the_cap_holds_over_restarts(path: Path) -> None:
    ask(path, Fake(body(cost=0.0002)), cap=0.001)
    transport = Fake(body())
    with pytest.raises(BudgetStop):
        ask(path, transport, cap=0.0002 + worst(QWEN, "hello", 500) * 0.99)
    assert transport.calls == []


@pytest.mark.parametrize("cost", [None, "0.1", True, -1, 0, float("nan"), float("inf")])
def test_a_cost_that_is_missing_or_not_credible_counts_as_the_worst_case(path: Path, cost: Any) -> None:
    reply = ask(path, Fake(body(cost=cost)))
    assert reply.cost_usd == pytest.approx(worst(QWEN, "hello", 500)) == pytest.approx(spent(path))
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["cost_known"] is False


def test_a_cost_above_the_ceiling_is_recorded_and_stops_the_run(path: Path) -> None:
    with pytest.raises(JudgeRefused, match="ceiling"):
        ask(path, Fake(body(cost=0.5)))
    assert spent(path) == pytest.approx(0.5)


def test_a_call_whose_outcome_is_not_known_counts_as_the_worst_case(path: Path) -> None:
    for transport in (Fake(TimeoutError("late")), Fake(status=502), Fake(b"not json")):
        before = spent(path)
        try:
            ask(path, transport)
        except JudgeError:
            pass
        assert spent(path) - before == pytest.approx(worst(QWEN, "hello", 500))


@pytest.mark.parametrize("status, error", [(400, JudgeError), (402, JudgeError), (429, QuotaExhausted)])
def test_a_refused_request_costs_nothing(path: Path, status: int, error: type) -> None:
    with pytest.raises(error):
        ask(path, Fake(status=status))
    assert spent(path) == 0


def test_an_error_object_in_a_200_reply_raises_and_counts_as_the_worst_case(path: Path) -> None:
    with pytest.raises(JudgeError):
        ask(path, Fake(json.dumps({"error": {"code": 500, "message": "secret text"}}).encode()))
    assert spent(path) == pytest.approx(worst(QWEN, "hello", 500))


def test_many_threads_together_stay_under_the_cap(path: Path) -> None:
    need, transport, stopped = worst(QWEN, "hello", 500), Fake(TimeoutError()), []
    with Ledger(path, need * 3.5) as ledger:
        def one() -> None:
            try:
                complete(QWEN, "hello", key=KEY, ledger=ledger, max_tokens=500, transport=transport)
            except BudgetStop:
                stopped.append(1)
            except JudgeError:
                pass
        threads = [threading.Thread(target=one) for _ in range(12)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert len(transport.calls) == 3 and len(stopped) == 9


def test_two_runs_cannot_use_one_ledger_at_once(path: Path) -> None:
    with Ledger(path, 1.0):
        with pytest.raises(JudgeRefused, match="in use"):
            Ledger(path, 1.0).__enter__()
    with Ledger(path, 1.0):
        pass


def test_a_ledger_must_be_open_and_have_a_sane_cap(path: Path) -> None:
    with pytest.raises(JudgeRefused, match="not open"):
        complete(QWEN, "x", key=KEY, ledger=Ledger(path, 1.0), max_tokens=10, transport=Fake(body()))
    for cap in (0, -1, jc.MAX_RUN_USD + 0.01, float("nan"), float("inf"), True, "1"):
        with pytest.raises(JudgeRefused):
            Ledger(path, cap)                                       # type: ignore[arg-type]


def test_a_cut_last_line_is_dropped_and_damage_elsewhere_stops(path: Path) -> None:
    ask(path, Fake(body(cost=0.0002)))
    whole = path.read_text(encoding="utf-8")
    path.write_text(whole + '{"id": 9, "wor', encoding="utf-8")
    assert spent(path) == pytest.approx(0.0002) and path.read_text(encoding="utf-8") == whole
    path.write_text(whole.splitlines()[0] + "\n", encoding="utf-8")          # the settlement was lost
    assert spent(path) == pytest.approx(worst(QWEN, "hello", 500))
    for damaged in ("nonsense\n" + whole, whole + '{"id": 1}\n', whole + '{"id": 1, "cost_usd": -5}\n', "[]\n"):
        path.write_text(damaged, encoding="utf-8")
        with pytest.raises(JudgeRefused, match="damaged"):
            spent(path)


# --- the key ---

@pytest.mark.parametrize("failure", [ValueError(f"Invalid header value {KEY!r}"), OSError(KEY), JudgeError("x")])
def test_no_error_carries_the_key(path: Path, failure: Exception) -> None:
    with pytest.raises(JudgeError) as caught:
        ask(path, Fake(failure))
    chain, exc = "", caught.value
    while exc is not None:
        chain, exc = chain + repr(exc), exc.__context__ or exc.__cause__
    assert KEY not in chain and KEY not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("key", ["", " ", KEY + "\n", KEY + "\r\nX: 1", "kéy", None])
def test_a_key_that_cannot_be_a_header_is_refused_without_an_echo(path: Path, key: Any) -> None:
    transport = Fake(body())
    with pytest.raises(JudgeRefused) as caught:
        ask(path, transport, key=key)
    assert transport.calls == [] and spent(path) == 0 and not (key and key.strip() and key in str(caught.value))


# --- the corpus judging uses the same client ---

def test_a_paid_judge_needs_the_ledger_and_grades_through_it(path: Path) -> None:
    pairs = [PairText(1, "q", "s", "t", "a", "p")]
    spec = JudgeSpec("openrouter", QWEN)
    transport = Fake(body(json.dumps({"grades": [{"pair": 1, "grade": 2, "reason": "r"}]})))
    with pytest.raises(JudgeRefused, match="ledger"):
        jc.judge(spec, pairs, key=KEY, pinned=QWEN, transport=transport)
    assert transport.calls == []
    with Ledger(path, 1.0) as ledger:
        grade, = jc.judge(spec, pairs, key=KEY, pinned=QWEN, transport=transport, ledger=ledger)
        assert grade is not None and grade.grade == 2 and ledger.spent == pytest.approx(0.0001)
    assert re.search("PAIR 1", transport.calls[0][1]["messages"][0]["content"])
    with pytest.raises(JudgeRefused):
        jc.check_spec(spec, pinned=DEEPSEEK)


# --- findings of the review of 2026-12-24

@pytest.mark.parametrize("status, free", [(400, True), (402, True), (404, True), (429, True), (408, False), (499, False), (409, False), (502, False)])
def test_only_a_clear_refusal_is_free(path: Path, status: int, free: bool) -> None:
    with pytest.raises(JudgeError):
        ask(path, Fake(b"", status))
    assert (spent(path) == 0) is free


@pytest.mark.parametrize("cost", [10 ** 400, True, -1, "1"])
def test_an_odd_cost_counts_as_the_worst_case_and_never_crashes(path: Path, cost: Any) -> None:
    reply = ask(path, Fake(body("x", cost=cost)))
    assert reply.text == "x" and spent(path) == pytest.approx(reply.cost_usd) and reply.cost_usd > 0.0001


def test_a_whole_last_line_without_its_newline_still_counts(path: Path) -> None:
    path.write_text('{"id": 1, "model": "m", "worst_usd": 0.09}', encoding="utf-8")
    assert spent(path) == 0.09
    ask(path, Fake(body()))
    assert spent(path) == pytest.approx(0.0901) and len(path.read_text(encoding="utf-8").splitlines()) == 3


@pytest.mark.parametrize("tokens", [0, -5, 1.5, True, None])
def test_the_length_of_a_reply_is_a_whole_number_above_zero(path: Path, tokens: Any) -> None:
    transport = Fake(body())
    with pytest.raises(JudgeRefused, match="max_tokens"):
        ask(path, transport, max_tokens=tokens)
    assert transport.calls == [] and spent(path) == 0


def test_the_worst_case_counts_bytes_not_characters(path: Path) -> None:
    with Ledger(path, 1.0) as ledger:
        with pytest.raises(JudgeError):
            complete(QWEN, "\u20ac" * 1000, key=KEY, ledger=ledger, max_tokens=1, transport=Fake(b"", 500))
        assert ledger.spent >= 3000 * 0.06 / 1e6


def test_a_choice_with_an_error_has_no_text(path: Path) -> None:
    reply = json.loads(body("half an ans"))
    reply["choices"][0]["error"] = {"code": 502}
    assert ask(path, Fake(json.dumps(reply).encode())).text is None


def test_the_repair_of_the_last_line_never_empties_the_ledger(path: Path, monkeypatch) -> None:
    path.write_text('{"id": 1, "model": "m", "worst_usd": 0.09}', encoding="utf-8")
    monkeypatch.setattr(Path, "write_bytes", lambda *a: pytest.fail("the ledger was written anew"))
    assert spent(path) == 0.09

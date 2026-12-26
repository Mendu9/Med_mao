"""P08-A2 judge client: two pinned hosts, pinned model ids, public payload only, strict all-or-nothing grades."""
from __future__ import annotations

import json

import pytest

from mao.corpus import judge_client as jc
from mao.corpus.judge_client import Grade, JudgeError, JudgeRefused, JudgeSpec, PairText, QuotaExhausted

KEY = "sk-test-NOT-A-REAL-KEY-1234567890"
OR_MODEL = "openvendor/big-open-model:free"
GEM_MODEL = "gemini-4-hydrogen"


def pair(n: int = 1) -> PairText:
    return PairText(pair_no=n, question=f"Does metformin lower HbA1c in older adults? {n}",
                    query="metformin hba1c older adults", title="Metformin in older adults",
                    abstract="An abstract.", passage="A passage about metformin.")


def or_body(text: str, model: str = OR_MODEL) -> bytes:
    return json.dumps({"model": model, "choices": [{"message": {"content": text}}]}).encode()


def gem_body(text: str | None, model: str = GEM_MODEL) -> bytes:
    if text is None:
        return json.dumps({"promptFeedback": {"blockReason": "SAFETY"}, "modelVersion": model}).encode()
    return json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}], "modelVersion": model}).encode()


def grades_json(*rows: tuple[int, int, str]) -> str:
    return json.dumps({"grades": [{"pair": p, "grade": g, "reason": r} for p, g, r in rows]})


class Recorder:
    def __init__(self, status: int = 200, body: bytes = b"") -> None:
        self.status, self.body, self.calls = status, body, []

    def __call__(self, url: str, data: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
        self.calls.append((url, data, headers))
        return self.status, self.body


# ------------------------------------------------------------------ specs: pinned models


@pytest.mark.parametrize("model", ["openvendor/big-open-model", "openvendor/big:free:extra", "big:free",
                                   "openvendor/big-open-model:FREE", "openvendor/big-open-model:free "])
def test_openrouter_refuses_an_id_that_is_not_a_free_variant(model: str) -> None:
    with pytest.raises(JudgeRefused):
        jc.check_spec(JudgeSpec("openrouter", model), pinned=model)


def test_refuses_an_id_other_than_the_pinned_one() -> None:
    with pytest.raises(JudgeRefused):
        jc.check_spec(JudgeSpec("openrouter", OR_MODEL), pinned="openvendor/other:free")
    with pytest.raises(JudgeRefused):
        jc.check_spec(JudgeSpec("gemini", "gemini-3.8-flash"), pinned=GEM_MODEL)


def test_refuses_an_unknown_provider() -> None:
    with pytest.raises(JudgeRefused):
        jc.check_spec(JudgeSpec("groq", "llama"), pinned="llama")  # type: ignore[arg-type]


def test_accepts_the_pinned_free_and_gemini_ids() -> None:
    assert jc.check_spec(JudgeSpec("openrouter", OR_MODEL), pinned=OR_MODEL).model == OR_MODEL
    assert jc.check_spec(JudgeSpec("gemini", GEM_MODEL), pinned=GEM_MODEL).model == GEM_MODEL


# ------------------------------------------------------------------ hosts


def test_the_allow_list_is_exactly_two_hosts() -> None:
    assert jc.JUDGE_HOSTS == frozenset({"generativelanguage.googleapis.com", "openrouter.ai"})


@pytest.mark.parametrize("url", ["http://openrouter.ai/api/v1/chat/completions",
                                 "https://evil.openrouter.ai.example/api",
                                 "https://user@openrouter.ai/api/v1/chat/completions",
                                 "https://openrouter.ai:8443/api/v1/chat/completions",
                                 "https://openrouter.ai/api/v1/chat/completions?key=x",
                                 "https://api.groq.com/openai/v1/chat/completions"])
def test_only_the_two_hosts_over_plain_https(url: str) -> None:
    with pytest.raises(JudgeRefused):
        jc.check_url(url)


def test_the_endpoint_urls_pass_the_check() -> None:
    jc.check_url(jc.endpoint(JudgeSpec("openrouter", OR_MODEL)))
    jc.check_url(jc.endpoint(JudgeSpec("gemini", GEM_MODEL)))


# ------------------------------------------------------------------ the call


def test_a_redirect_is_refused() -> None:
    with pytest.raises(JudgeRefused):
        jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair()], key=KEY, pinned=OR_MODEL,
                 transport=Recorder(302, b""))


def test_quota_refusal_raises_quota_exhausted() -> None:
    with pytest.raises(QuotaExhausted):
        jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair()], key=KEY, pinned=GEM_MODEL, transport=Recorder(429, b"{}"))


def test_an_error_never_carries_the_key_or_the_body() -> None:
    with pytest.raises(JudgeError) as info:
        jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair()], key=KEY, pinned=OR_MODEL,
                 transport=Recorder(500, f"bad key {KEY}".encode()))
    assert KEY not in str(info.value) and "bad key" not in str(info.value)


def test_response_from_another_model_is_refused() -> None:
    body = or_body(grades_json((1, 2, "ok")), model="openvendor/other-model")
    with pytest.raises(JudgeRefused):
        jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair()], key=KEY, pinned=OR_MODEL, transport=Recorder(200, body))


def test_openrouter_may_echo_the_id_without_the_free_suffix() -> None:
    body = or_body(grades_json((1, 2, "ok")), model="openvendor/big-open-model")
    out = jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair()], key=KEY, pinned=OR_MODEL, transport=Recorder(200, body))
    assert out == [Grade(1, 2, "ok")]


def test_every_outgoing_text_is_authorised_before_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    monkeypatch.setattr(jc, "authorise", lambda **kw: order.append(f"authorise:{kw['purpose'].value}"))

    def transport(url: str, data: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
        order.append("send")
        return 200, gem_body(grades_json((1, 1, "partly")))

    jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair()], key=KEY, pinned=GEM_MODEL, transport=transport)
    assert order == ["authorise:benchmark_judging", "send"]


def test_the_authorised_text_is_the_prompt_that_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(jc, "authorise", lambda **kw: seen.update(kw))
    rec = Recorder(200, or_body(grades_json((1, 0, "no"))))
    jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair()], key=KEY, pinned=OR_MODEL, transport=rec)
    sent = json.loads(rec.calls[0][1])["messages"][0]["content"]
    assert seen["texts"] == (sent,)
    assert seen["trust_class"].value == "public_evidence"


def test_payload_holds_only_pair_fields_and_the_fixed_instructions() -> None:
    p = pair(7)
    rec = Recorder(200, or_body(grades_json((7, 2, "yes"))))
    jc.judge(JudgeSpec("openrouter", OR_MODEL), [p], key=KEY, pinned=OR_MODEL, transport=rec)
    url, data, headers = rec.calls[0]
    body = json.loads(data)
    assert set(body) == {"model", "messages", "temperature"}
    assert body["model"] == OR_MODEL
    assert body["messages"][0]["content"] == jc.prompt([p])
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in data.decode()


def test_the_prompt_is_the_instructions_plus_the_pair_fields_only() -> None:
    p = pair(3)
    text = jc.prompt([p])
    rest = text.replace(jc.INSTRUCTIONS, "")
    for value in (p.question, p.query, p.title, p.abstract, p.passage):
        assert value in rest
        rest = rest.replace(value, "")
    assert set(rest.split()) <= {"PAIR", "3", "QUESTION:", "QUERY:", "TITLE:", "ABSTRACT:", "PASSAGE:"}


def test_gemini_sends_the_key_in_a_header_not_the_url() -> None:
    rec = Recorder(200, gem_body(grades_json((1, 2, "yes"))))
    jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair()], key=KEY, pinned=GEM_MODEL, transport=rec)
    url, data, headers = rec.calls[0]
    assert headers["x-goog-api-key"] == KEY and KEY not in url and KEY not in data.decode()
    assert url == f"https://generativelanguage.googleapis.com/v1beta/models/{GEM_MODEL}:generateContent"


def test_an_empty_pair_list_is_refused() -> None:
    with pytest.raises(JudgeRefused):
        jc.judge(JudgeSpec("gemini", GEM_MODEL), [], key=KEY, pinned=GEM_MODEL, transport=Recorder())


@pytest.mark.parametrize("n", [11, 20])
def test_no_more_than_ten_pairs_per_request(n: int) -> None:
    with pytest.raises(JudgeRefused):
        jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair(i) for i in range(1, n + 1)], key=KEY, pinned=GEM_MODEL,
                 transport=Recorder())


# ------------------------------------------------------------------ parsing (Task 3)


def test_parses_a_single_grade() -> None:
    assert jc.parse_grades(grades_json((4, 2, "directly answers")), [4]) == [Grade(4, 2, "directly answers")]


def test_parses_a_fenced_json_reply() -> None:
    assert jc.parse_grades("```json\n" + grades_json((4, 1, "r")) + "\n```", [4]) == [Grade(4, 1, "r")]


@pytest.mark.parametrize("rows", [
    [(1, 2, "a")],                              # missing pair 2
    [(1, 2, "a"), (2, 1, "b"), (3, 0, "c")],    # extra
    [(1, 2, "a"), (1, 1, "b")],                 # duplicate
    [(2, 1, "b"), (1, 2, "a")],                 # reordered
])
def test_packed_grades_must_match_pair_numbers_exactly(rows: list) -> None:
    assert jc.parse_grades(grades_json(*rows), [1, 2]) is None


@pytest.mark.parametrize("grade", [3, -1, "2", 1.5, True, None])
def test_grade_outside_0_2_is_none(grade: object) -> None:
    text = json.dumps({"grades": [{"pair": 1, "grade": grade, "reason": "r"}]})
    assert jc.parse_grades(text, [1]) is None


@pytest.mark.parametrize("text", ["not json", "{}", '{"grades": {}}', '{"grades": [1]}',
                                  '{"grades": [{"pair": 1, "grade": 1}]}'])
def test_malformed_replies_are_none(text: str) -> None:
    assert jc.parse_grades(text, [1]) is None


def test_reason_is_cut_to_200_chars() -> None:
    out = jc.parse_grades(grades_json((1, 1, "x" * 500)), [1])
    assert out is not None and len(out[0].reason) == 200


def test_gemini_safety_block_or_empty_candidate_gives_missing_grades() -> None:
    spec = JudgeSpec("gemini", GEM_MODEL)
    assert jc.judge(spec, [pair(1), pair(2)], key=KEY, pinned=GEM_MODEL,
                    transport=Recorder(200, gem_body(None))) == [None, None]
    empty = json.dumps({"candidates": [{"finishReason": "SAFETY"}], "modelVersion": GEM_MODEL}).encode()
    assert jc.judge(spec, [pair(1)], key=KEY, pinned=GEM_MODEL, transport=Recorder(200, empty)) == [None]


def test_an_unparseable_packed_reply_makes_every_pair_missing() -> None:
    rec = Recorder(200, or_body(grades_json((1, 2, "a"))))
    out = jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair(1), pair(2)], key=KEY, pinned=OR_MODEL, transport=rec)
    assert out == [None, None]


# ------------------------------------------------------------------ review round 1


@pytest.mark.parametrize("version", [GEM_MODEL, GEM_MODEL + "-001", GEM_MODEL + "-05-20"])
def test_gemini_accepts_the_pin_or_a_dated_build_of_it(version: str) -> None:
    rec = Recorder(200, gem_body(grades_json((1, 2, "a")), model=version))
    out = jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair(1)], key=KEY, pinned=GEM_MODEL, transport=rec)
    assert out == [Grade(1, 2, "a")]


@pytest.mark.parametrize("version", [GEM_MODEL + "-lite", GEM_MODEL + "-pro", GEM_MODEL + "-preview", "gemini-3.8-flash"])
def test_gemini_refuses_a_sibling_model(version: str) -> None:
    """Security review MEDIUM-2: a prefix match let gemini-4-hydrogen-lite pass as gemini-4-hydrogen."""
    rec = Recorder(200, gem_body(grades_json((1, 2, "a")), model=version))
    with pytest.raises(JudgeRefused):
        jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair(1)], key=KEY, pinned=GEM_MODEL, transport=rec)


def test_a_gemini_block_without_a_model_version_is_missing_not_refused() -> None:
    body = json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode()
    out = jc.judge(JudgeSpec("gemini", GEM_MODEL), [pair(1)], key=KEY, pinned=GEM_MODEL, transport=Recorder(200, body))
    assert out == [None]


@pytest.mark.parametrize("error", [{"code": 429}, {"code": "429"}, {"code": 400, "status": "RESOURCE_EXHAUSTED"}])
def test_a_quota_error_object_in_a_200_reply_is_quota_exhausted(error: dict) -> None:
    """Code review round 2 MEDIUM-A: a quota refusal must not become a missing grade."""
    body = json.dumps({"error": {**error, "message": "limit"}}).encode()
    with pytest.raises(QuotaExhausted):
        jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair(1)], key=KEY, pinned=OR_MODEL, transport=Recorder(200, body))


@pytest.mark.parametrize("provider,model", [("openrouter", OR_MODEL), ("gemini", GEM_MODEL)])
def test_another_error_object_in_a_200_reply_stops_the_run(provider: str, model: str) -> None:
    body = json.dumps({"error": {"code": 502, "message": "upstream " + KEY}}).encode()
    with pytest.raises(JudgeError) as info:
        jc.judge(JudgeSpec(provider, model), [pair(1)], key=KEY, pinned=model, transport=Recorder(200, body))
    assert not isinstance(info.value, (JudgeRefused, QuotaExhausted))
    assert KEY not in str(info.value) and "upstream" not in str(info.value)


@pytest.mark.parametrize("body", [b"[" * 200_000, json.dumps({"model": OR_MODEL, "choices": ["x"]}).encode(),
                                  json.dumps({"model": OR_MODEL, "choices": [{"message": "x"}]}).encode()],
                         ids=["deep-nesting", "choice-not-object", "message-not-object"])
def test_a_malformed_reply_shape_is_missing_not_a_crash(body: bytes) -> None:
    """Security review LOW-5: RecursionError and AttributeError escaped."""
    out = jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair(1)], key=KEY, pinned=OR_MODEL,
                   transport=Recorder(200, body))
    assert out == [None]


def test_a_deeply_nested_grade_text_is_none() -> None:
    assert jc.parse_grades("[" * 200_000, [1]) is None


# ------------------------------------------------------------------ the keyless GET (security review MEDIUM-1)


class _Response:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body, self.status = body, status

    def read(self, n: int) -> bytes:
        return self.body[:n]

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_http_get_refuses_a_host_off_the_list() -> None:
    with pytest.raises(JudgeRefused):
        jc.http_get("https://example.org/api/v1/models", {})


def test_http_get_uses_the_no_redirect_opener(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []

    def fake_open(request, timeout):  # noqa: ANN001, ANN202
        seen.append((request.get_method(), request.data, request.full_url))
        return _Response(b'{"data": []}')

    monkeypatch.setattr(jc._OPENER, "open", fake_open)
    assert jc.http_get("https://openrouter.ai/api/v1/models", {"User-Agent": "x"}) == (200, b'{"data": []}')
    assert seen == [("GET", None, "https://openrouter.ai/api/v1/models")]


def test_http_get_caps_the_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jc._OPENER, "open", lambda request, timeout: _Response(b"x" * (jc.MAX_CATALOGUE_BYTES + 1)))
    with pytest.raises(JudgeRefused):
        jc.http_get("https://openrouter.ai/api/v1/models", {})


# ------------------------------------------------------------------ review round 2


def test_the_user_agent_names_no_project() -> None:
    """Privacy review round 2 LOW-1."""
    assert jc.USER_AGENT == "judge-client/1.0"
    rec = Recorder(200, or_body(grades_json((1, 2, "a"))))
    jc.judge(JudgeSpec("openrouter", OR_MODEL), [pair(1)], key=KEY, pinned=OR_MODEL, transport=rec)
    assert "mao" not in json.dumps(rec.calls[0][2]).lower()


def test_the_opener_ignores_proxy_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Security review round 2 LOW-3: no HTTPS_PROXY from the environment."""
    import urllib.request

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    for opener in (jc._build_opener(), jc._OPENER):
        assert not any(isinstance(h, urllib.request.ProxyHandler) and h.proxies for h in opener.handlers)
        assert not any(hasattr(h, "https_open") and isinstance(h, urllib.request.ProxyHandler) for h in opener.handlers)
    assert any(isinstance(h, urllib.request.ProxyHandler) and h.proxies
               for h in urllib.request.build_opener().handlers)  # the default would have used it


@pytest.mark.parametrize("url", ["https://openrouter.ai:abc/x", "https://openrouter.ai:99999/x", "https://openrouter.ai:/x"])
def test_a_malformed_port_is_refused(url: str) -> None:
    with pytest.raises(JudgeRefused):
        jc.check_url(url)

"""Corpus-v2 B3 bulk judge client: contract amendment P08-A2 (owner ratification 2026-12-13).

BUILD path only, like :mod:`mao.corpus.pmc_cloud`; nothing on the request path imports it, and it binds no
production model. It sends one thing: the fixed grading instructions plus, for each (need, document) pair, the
need's question and rendered query, the document's title and abstract, and one matched passage (A2.1). All of it
is public evidence (owner ruling 2026-12-13, condition 5). The whole prompt is handed to the egress layer under
``(MODEL_PROVIDER, BENCHMARK_JUDGING)`` before anything is sent; outside a request that checks the flow and the trust
class only (the identifier assertion needs a request's protection context), so what may enter the prompt is fixed by
the run script's provenance checks, not by the gateway.

Pinned here, not in the egress table, because the table records kinds of destination, not hostnames:

* exactly two hosts, over HTTPS on the default port, no userinfo, query or fragment, no redirects;
* the model id the run record pins; on OpenRouter only a ``:free`` variant;
* a reply from any other model is refused, not graded.

Paid replies (P08-A3, 2026-12-24) go through :func:`complete` only: five exact ids, each with a price ceiling; no
provider that may keep the data; reasoning off, or at its lowest level where it cannot be off. A :class:`Ledger`
reserves the most a request can cost before it is sent, and refuses it when the run's cap could be passed.

The key is passed in by the caller and goes only into a request header. No error raised here carries a key or a
response body: an error names the provider and the HTTP status, nothing else.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mao.trust.classes import TrustClass
from mao.trust.egress.gateway import authorise
from mao.trust.egress.policy import Destination, EgressPurpose

JUDGE_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com", "openrouter.ai"})
USER_AGENT = "judge-client/1.0"  # names no project (privacy review round 2 LOW-1)
MAX_REPLY_BYTES = 1_000_000
MAX_CATALOGUE_BYTES = 8_000_000
MAX_PAIRS_PER_REQUEST = 10
REASON_MAX = 200

_GEMINI_ID = re.compile(r"\Agemini-[a-z0-9.\-]+\Z")
_FREE_ID = re.compile(r"\A[a-z0-9][a-z0-9._\-]*/[a-z0-9][a-z0-9._\-]*:free\Z")
_DATED_BUILD = re.compile(r"-(?:\d{3}|\d{2}-\d{2})")
_FENCE = re.compile(r"\A\s*```(?:json)?\s*(.*?)\s*```\s*\Z", re.DOTALL)

INSTRUCTIONS = (
    "You grade how well a document answers a clinical information need about type 2 diabetes in older adults. "
    "For each PAIR, read the need (QUESTION and QUERY) and the document (TITLE, ABSTRACT and one PASSAGE). "
    "Grade 2: the document directly addresses the need. Grade 1: it is related and partly useful. "
    "Grade 0: it does not address the need. Judge only from the text given. "
    'Reply with JSON only, in this form: {"grades": [{"pair": <PAIR number>, "grade": <0, 1 or 2>, '
    '"reason": "<one line>"}]}, one entry per PAIR, in the order given.'
)

Provider = Literal["gemini", "openrouter"]
Transport = Callable[[str, bytes, dict[str, str]], tuple[int, bytes]]


class JudgeError(RuntimeError):
    """A failed judge call. The message names the provider and the status only."""


class JudgeRefused(JudgeError):
    """A call that must not be made, or a reply that must not be used."""


class QuotaExhausted(JudgeError):
    """The provider refused for quota (HTTP 429): stop for the day, record nothing."""


class BudgetStop(JudgeError):
    """The next request could pass the cap on the money of this run, so it was not sent."""


@dataclass(frozen=True)
class PaidModel:
    """One paid id: the build it names, the price ceiling in dollars per million tokens, and how little it may reason."""

    model: str
    build: str
    prompt_usd: float
    completion_usd: float
    reasoning: Literal["none", "low"]
    temperature: bool = True


#: Read from the public model list on 2026-12-24. The ceilings are the prices of P08-A3 (Mistral: its dearer endpoint).
PAID_MODELS: dict[str, PaidModel] = {p.model: p for p in (
    PaidModel("qwen/qwen4-35b-a3b", "qwen/qwen4-35b-a3b-20261203", 0.06, 0.36, "none"),
    PaidModel("deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash-20260910", 0.30, 1.20, "none"),
    # A trial candidate only (reviewer, 2026-12-24). Most of its providers ask less than this.
    PaidModel("deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-20261214", 0.15, 0.60, "none"),
    PaidModel("mistralai/mistral-5-nano", "mistralai/mistral-5-nano-20261217", 0.0525, 0.15, "low", temperature=False),
    PaidModel("z-ai/glm-5.3-flash", "z-ai/glm-5.3-flash-20260826", 0.15, 0.50, "low"),
)}
MAX_RUN_USD = 5.0  # the largest hard stop in P08-A3
PROMPT_OVERHEAD_TOKENS = 500  # the provider's own wrapping of a prompt
_KEY = re.compile(r"[\x21-\x7e]+")


@dataclass(frozen=True)
class Reply:
    """One paid reply. ``text`` is None when it was empty, cut at the length limit, or not readable."""

    text: str | None
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    seconds: float
    provider: str


@dataclass(frozen=True)
class JudgeSpec:
    provider: Provider
    model: str


@dataclass(frozen=True)
class PairText:
    pair_no: int
    question: str
    query: str
    title: str
    abstract: str
    passage: str


@dataclass(frozen=True)
class Grade:
    pair_no: int
    grade: int
    reason: str


def check_spec(spec: JudgeSpec, *, pinned: str) -> JudgeSpec:
    """The provider is one of the two, the model is the pinned id, and on OpenRouter a ``:free`` variant."""
    if spec.provider == "openrouter":
        if spec.model not in PAID_MODELS and not _FREE_ID.match(spec.model):
            raise JudgeRefused("openrouter: only a pinned ':free' id or one of the paid ids may be used")
    elif spec.provider == "gemini":
        if not _GEMINI_ID.match(spec.model):
            raise JudgeRefused("gemini: not a Gemini model id")
    else:
        raise JudgeRefused("unknown judge provider")
    if spec.model != pinned:
        raise JudgeRefused(f"{spec.provider}: the model is not the one the run record pins")
    return spec


def endpoint(spec: JudgeSpec) -> str:
    if spec.provider == "gemini":
        return f"https://generativelanguage.googleapis.com/v1beta/models/{spec.model}:generateContent"
    return "https://openrouter.ai/api/v1/chat/completions"


def check_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = -1
    if (parts.scheme != "https" or parts.hostname not in JUDGE_HOSTS or "@" in parts.netloc or ":" in parts.netloc
            or port is not None or parts.query or parts.fragment):
        raise JudgeRefused("judge URL is not on the two-host allow-list")
    return url


def prompt(pairs: Sequence[PairText]) -> str:
    blocks = [INSTRUCTIONS]
    for p in pairs:
        blocks.append(f"PAIR {p.pair_no}\nQUESTION: {p.question}\nQUERY: {p.query}\nTITLE: {p.title}\n"
                      f"ABSTRACT: {p.abstract}\nPASSAGE: {p.passage}")
    return "\n\n".join(blocks)


def _request(spec: JudgeSpec, text: str, key: str) -> tuple[bytes, dict[str, str]]:
    headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    if spec.provider == "gemini":
        body = {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": {"temperature": 0}}
        headers["x-goog-api-key"] = key
    else:
        body = {"model": spec.model, "messages": [{"role": "user", "content": text}], "temperature": 0}
        headers["Authorization"] = f"Bearer {key}"
    return json.dumps(body).encode("utf-8"), headers


def _first(value: object, *path: str | int) -> object:
    """``value[path[0]][path[1]]...`` through dicts and lists, or None at the first step that does not fit."""
    for step in path:
        if isinstance(step, int):
            value = value[step] if isinstance(value, list) and len(value) > step else None
        else:
            value = value.get(step) if isinstance(value, dict) else None
    return value


def _is_pinned_build(version: str, model: str) -> bool:
    """The pinned Gemini id itself, or a dated build of it (``-001``, ``-05-20``); never a sibling such as ``-lite``."""
    return version == model or (version.startswith(model) and _DATED_BUILD.fullmatch(version[len(model):]) is not None)


def _raise_error_object(spec: JudgeSpec, error: object) -> None:
    """An error object inside an HTTP 200 reply (OpenRouter sends upstream refusals this way). A quota refusal stops
    for the day; anything else stops the run. Neither becomes a missing grade (code review round 2 MEDIUM-A). The
    message names the provider and the code only, never the provider's text."""
    code = str(_first(error, "code") or "")
    status = str(_first(error, "status") or "")
    if code == "429" or status == "RESOURCE_EXHAUSTED":
        raise QuotaExhausted(f"{spec.provider}: quota refused (error object, code 429)")
    raise JudgeError(f"{spec.provider}: error object (code {code[:8] or 'none'})")


def _reply_text(spec: JudgeSpec, reply: dict) -> str | None:
    """The model's text, after checking the reply came from the pinned model.

    None for a safety block or an empty reply: those carry no grade, so nothing from them is used and the pair is
    retried once, then recorded missing. An error object raises (see :func:`_raise_error_object`). A reply that carries text is used only if it names the
    pinned model; any other model is refused.
    """
    if "error" in reply:
        _raise_error_object(spec, reply["error"])
    if spec.provider == "gemini":
        parts = _first(reply, "candidates", 0, "content", "parts")
        text = "".join(p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)) \
            if isinstance(parts, list) else ""
        if not text:
            return None
        if not _is_pinned_build(str(reply.get("modelVersion") or ""), spec.model):
            raise JudgeRefused("gemini: the reply came from another model")
        return text
    content = _first(reply, "choices", 0, "message", "content")
    if not isinstance(content, str) or not content:
        return None
    if str(reply.get("model") or "") not in (spec.model, spec.model.removesuffix(":free")):
        raise JudgeRefused("openrouter: the reply came from another model")
    return content


def parse_grades(text: str, pair_nos: Sequence[int]) -> list[Grade] | None:
    """All or nothing: one well-formed grade per pair, in the order sent, or None."""
    fenced = _FENCE.match(text)
    try:
        data = json.loads(fenced.group(1) if fenced else text)
    except (ValueError, TypeError, RecursionError):
        return None
    rows = data.get("grades") if isinstance(data, dict) else None
    if not isinstance(rows, list) or len(rows) != len(pair_nos):
        return None
    out: list[Grade] = []
    for row, expected in zip(rows, pair_nos):
        if not isinstance(row, dict):
            return None
        number, grade, reason = row.get("pair"), row.get("grade"), row.get("reason")
        if type(number) is not int or number != expected:
            return None
        if type(grade) is not int or grade not in (0, 1, 2) or not isinstance(reason, str):
            return None
        out.append(Grade(expected, grade, " ".join(reason.split())[:REASON_MAX]))
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201 - urllib signature
        raise JudgeRefused(f"refused redirect {code}")


def _build_opener() -> urllib.request.OpenerDirector:
    """No redirects, and no proxy from the environment: an empty ProxyHandler takes the default one's place."""
    return urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))


_OPENER = _build_opener()


def http_post(url: str, data: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
    """POST with no redirects and a size cap. Returns the status and body; never raises with a body."""
    request = urllib.request.Request(check_url(url), data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=120) as response:
            body = response.read(MAX_REPLY_BYTES + 1)
            status = response.status
    except urllib.error.HTTPError as exc:
        exc.close()
        return exc.code, b""
    if len(body) > MAX_REPLY_BYTES:
        raise JudgeRefused("reply exceeds the size cap")
    return status, bytes(body)


def http_get(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    """A keyless GET on the same terms as :func:`http_post`: allow-listed URL, no redirects, a size cap."""
    request = urllib.request.Request(check_url(url), headers=headers, method="GET")
    try:
        with _OPENER.open(request, timeout=60) as response:
            body = response.read(MAX_CATALOGUE_BYTES + 1)
            status = response.status
    except urllib.error.HTTPError as exc:
        exc.close()
        return exc.code, b""
    if len(body) > MAX_CATALOGUE_BYTES:
        raise JudgeRefused("reply exceeds the size cap")
    return status, bytes(body)


# ------------------------------------------------------------------ paid replies (P08-A3)


def _amount(value: object) -> float | None:
    """*value* as a finite number from 0, or None. A boolean is not a number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        amount = float(value)
    except OverflowError:
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def _count(value: object) -> int:
    return value if type(value) is int and value >= 0 else 0


class Ledger:
    """The money of one run, in an append-only file, with a hard cap. Use it as a context manager.

    The most a request can cost is written before it is sent. Its real cost replaces that amount when the reply says
    it; without a credible cost the full amount stays counted, also after a crash.

    "The most" rests on `max_tokens` bounding the reasoning too, which OpenRouter promises for most providers only. A
    dearer reply is counted in full and stops the run, but after the fact. The hard stop outside this code is a credit
    limit on the key itself.
    """

    def __init__(self, path: Path, cap_usd: float) -> None:
        cap = _amount(cap_usd)
        if not cap or cap > MAX_RUN_USD:
            raise JudgeRefused(f"the cap of a run is above 0 and at most ${MAX_RUN_USD}")
        self.path, self.cap = Path(path), cap
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._lock, self._open, self._counted = threading.Lock(), False, {}

    def __enter__(self) -> Ledger:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise JudgeRefused(f"{self.path.name} is in use; after a crash, delete its .lock file by hand") from None
        try:
            self._counted = self._read()
        except BaseException:
            self._lock_path.unlink()
            raise
        self._open = True
        return self

    def __exit__(self, *_: object) -> None:
        self._open = False
        self._lock_path.unlink(missing_ok=True)

    def _read(self) -> dict[int, float]:
        raw = self.path.read_bytes() if self.path.exists() else b""
        if raw and not raw.endswith(b"\n") and self._whole(raw[raw.rfind(b"\n") + 1:]):
            with self.path.open("ab") as file:      # only added to: a full disk must not empty the ledger
                file.write(b"\n")
        elif raw and not raw.endswith(b"\n"):      # cut by a crash: a reservation not yet sent, or a lost settlement
            raw = raw[: raw.rfind(b"\n") + 1]
            with self.path.open("r+b") as file:
                file.truncate(len(raw))
        counted: dict[int, float] = {}
        for line in raw.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            number = _first(row, "id")
            settles = type(number) is int and number in counted
            amount = _amount(_first(row, "cost_usd" if settles else "worst_usd"))
            if type(number) is not int or amount is None:
                raise JudgeRefused(f"{self.path.name} is damaged: check it by hand before any request is sent")
            counted[number] = amount
        return counted

    @staticmethod
    def _whole(line: bytes) -> bool:
        try:
            return isinstance(json.loads(line), dict)
        except ValueError:
            return False

    def _append(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, sort_keys=True) + "\n")
            file.flush()
            os.fsync(file.fileno())

    @property
    def spent(self) -> float:
        """Settled costs, plus the full reservation of every request that was not settled."""
        with self._lock:
            return sum(self._counted.values())

    def reserve(self, model: str, worst_usd: float) -> int:
        with self._lock:
            if not self._open:
                raise JudgeRefused("the ledger is not open")
            if sum(self._counted.values()) + worst_usd > self.cap:
                raise BudgetStop(f"the next request could pass the cap of ${self.cap}")
            number = max(self._counted, default=0) + 1
            self._append({"id": number, "model": model, "worst_usd": worst_usd})
            self._counted[number] = worst_usd
            return number

    def settle(self, number: int, cost_usd: float, **details: Any) -> None:
        with self._lock:
            self._append({**details, "id": number, "cost_usd": cost_usd})
            self._counted[number] = cost_usd


#: Refusals before any work. Another status, a timeout for one, may come after it, and keeps its full amount.
NOT_BILLED = frozenset({400, 401, 402, 403, 404, 422, 429})


def _paid_request(paid: PaidModel, text: str, key: str, max_tokens: int) -> tuple[bytes, dict[str, str]]:
    body: dict[str, Any] = {
        "model": paid.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
        "reasoning": {"effort": paid.reasoning}, "response_format": {"type": "json_object"},
        "provider": {"max_price": {"prompt": paid.prompt_usd, "completion": paid.completion_usd},
                     "data_collection": "deny", "require_parameters": True}}
    if paid.temperature:
        body["temperature"] = 0
    headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    return json.dumps(body).encode("utf-8"), headers


def _send(transport: Transport, url: str, data: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
    """The transport's answer. Its own error may quote a header, so only the type is kept, with no context."""
    try:
        return transport(url, data, headers)
    except JudgeRefused as exc:
        failure: JudgeError = JudgeRefused(str(exc))
    except Exception as exc:  # noqa: BLE001 - see the docstring
        failure = JudgeError(f"openrouter: {type(exc).__name__}")
    raise failure


def complete(model: str, text: str, *, key: str, ledger: Ledger, max_tokens: int,
             transport: Transport = http_post) -> Reply:
    """One paid reply to *text*, which must be public evidence. The only way to a paid model.

    The cost is recorded before the reply is judged: a reply that is refused here was still paid for.
    """
    paid = PAID_MODELS.get(model) if isinstance(model, str) else None
    if paid is None:
        raise JudgeRefused("openrouter: not one of the pinned paid ids")
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise JudgeRefused("openrouter: the key is empty or not printable ASCII")
    if type(max_tokens) is not int or max_tokens < 1:
        raise JudgeRefused("openrouter: max_tokens is a whole number above 0")
    url = check_url(endpoint(JudgeSpec("openrouter", model)))
    authorise(destination=Destination.MODEL_PROVIDER, purpose=EgressPurpose.BENCHMARK_JUDGING,
              trust_class=TrustClass.PUBLIC_EVIDENCE, texts=(text,))
    data, headers = _paid_request(paid, text, key, max_tokens)
    # A token is at least one byte, so the bytes of the prompt bound its tokens.
    worst = ((len(text.encode("utf-8")) + PROMPT_OVERHEAD_TOKENS) * paid.prompt_usd
             + max_tokens * paid.completion_usd) / 1e6
    number, started = ledger.reserve(model, worst), time.monotonic()
    status, body = _send(transport, url, data, headers)
    seconds = round(time.monotonic() - started, 3)
    if status in NOT_BILLED:
        ledger.settle(number, 0.0, status=status)
        if status == 429:
            raise QuotaExhausted("openrouter: quota refused (HTTP 429)")
    if status != 200:
        raise JudgeError(f"openrouter: HTTP {status}")
    try:
        reply = json.loads(body)
    except (ValueError, RecursionError):
        reply = None
    if not isinstance(reply, dict):
        return Reply(None, worst, 0, 0, 0, seconds, "")
    if "error" in reply:
        _raise_error_object(JudgeSpec("openrouter", model), reply["error"])
    known = _amount(_first(reply, "usage", "cost"))         # 0 is not a price: the full amount stays counted
    cost = known or worst
    out = Reply(_paid_text(reply), cost, _count(_first(reply, "usage", "prompt_tokens")),
                _count(_first(reply, "usage", "completion_tokens")),
                _count(_first(reply, "usage", "completion_tokens_details", "reasoning_tokens")),
                seconds, str(reply.get("provider") or "")[:40])
    ledger.settle(number, cost, cost_known=bool(known), prompt_tokens=out.prompt_tokens, provider=out.provider,
                  completion_tokens=out.completion_tokens, reasoning_tokens=out.reasoning_tokens, seconds=seconds)
    if cost > worst:
        raise JudgeRefused("openrouter: a reply cost more than its ceiling allows")
    if out.text is not None and reply.get("model") not in (paid.model, paid.build):
        raise JudgeRefused("openrouter: the reply came from another model")
    return out


def _paid_text(reply: dict) -> str | None:
    content = _first(reply, "choices", 0, "message", "content")
    if not isinstance(content, str) or not content or _first(reply, "choices", 0, "finish_reason") == "length" \
            or _first(reply, "choices", 0, "error"):
        return None
    return content


def judge(spec: JudgeSpec, pairs: Sequence[PairText], *, key: str, pinned: str,
          transport: Transport = http_post, ledger: Ledger | None = None) -> list[Grade | None]:
    """Grade up to ten pairs in one request. A reply that does not parse gives ``None`` for every pair.

    A paid model needs *ledger*, the money of the run.
    """
    check_spec(spec, pinned=pinned)
    if not pairs or len(pairs) > MAX_PAIRS_PER_REQUEST:
        raise JudgeRefused(f"one request carries 1 to {MAX_PAIRS_PER_REQUEST} pairs")
    url = check_url(endpoint(spec))
    text = prompt(pairs)
    if spec.model in PAID_MODELS:
        if ledger is None:
            raise JudgeRefused("openrouter: a paid model needs the run's ledger")
        limit = 100 * len(pairs) + (2000 if PAID_MODELS[spec.model].reasoning == "low" else 100)
        paid_text = complete(spec.model, text, key=key, ledger=ledger, max_tokens=limit, transport=transport).text
        paid_grades = parse_grades(paid_text, [p.pair_no for p in pairs]) if paid_text else None
        return list(paid_grades) if paid_grades else [None] * len(pairs)
    authorise(destination=Destination.MODEL_PROVIDER, purpose=EgressPurpose.BENCHMARK_JUDGING,
              trust_class=TrustClass.PUBLIC_EVIDENCE, texts=(text,))
    data, headers = _request(spec, text, key)
    status, body = transport(url, data, headers)
    if status == 429:
        raise QuotaExhausted(f"{spec.provider}: quota refused (HTTP 429)")
    if 300 <= status < 400:
        raise JudgeRefused(f"{spec.provider}: refused redirect (HTTP {status})")
    if status != 200:
        raise JudgeError(f"{spec.provider}: HTTP {status}")
    try:
        reply = json.loads(body)
    except (ValueError, RecursionError):
        return [None] * len(pairs)
    if not isinstance(reply, dict):
        return [None] * len(pairs)
    reply_text = _reply_text(spec, reply)
    grades = parse_grades(reply_text, [p.pair_no for p in pairs]) if reply_text else None
    return list(grades) if grades else [None] * len(pairs)


__all__ = ["INSTRUCTIONS", "JUDGE_HOSTS", "MAX_PAIRS_PER_REQUEST", "MAX_RUN_USD", "PAID_MODELS", "BudgetStop", "Grade",
           "JudgeError", "JudgeRefused", "JudgeSpec", "Ledger", "PaidModel", "PairText", "QuotaExhausted", "Reply",
           "check_spec", "check_url", "complete", "endpoint", "http_get", "http_post", "judge", "parse_grades", "prompt"]

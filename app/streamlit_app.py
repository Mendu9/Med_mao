"""Med MAO — Streamlit web interface."""
from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import time
import uuid
from typing import Any, Generator

# Ensure the project root is on sys.path so `mao.*` imports work when
# Streamlit launches the app from a different working directory.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import requests
import streamlit as st
from app.dashboard.ui import render_evals, render_public_evals
from mao.api.client_address import FORWARDED_FOR_HEADER as _FORWARDED_FOR_HEADER
from mao.api.client_address import forwarded_chain_within_bounds as _forwarded_chain_within_bounds
from app.graph_explorer import render_graph_explorer
from app import public_page
from mao.safety.emergency import NOTICE as _EMERGENCY
from mao.safety.emergency import check as _emergency_check
from mao.safety.emergency_german import EMERGENCY_NOTICE as GERMAN_NOTICE
from mao.safety.emergency import without_stopped as _without_stopped
from mao.safety.public_notice import (
    BUILT_IN_REPORT_NAME,
    EMERGENCY_NOTICE,
    NO_REAL_PATIENT_DATA,
    RESEARCH_DISCLAIMER,
    on_public_space,
)

#: The report tab's heading on the public demo, where it shows library quotes, not a summary (owner, 2026-12-13).
PUBLIC_REPORT_HEADING = "Related research from the library (not about this patient)"

def page_icon() -> str:
    """The tab icon, drawn here: a white magnifier on a blue disc. An emoji icon made every visitor's browser fetch an
    image from a third-party CDN (cdn.jsdelivr.net), which the privacy notice does not name (A33). Drawn in code, not
    shipped as a file, because the Space repository takes no binary file (review R4). It is an SVG data URL, which
    Streamlit passes to the page as it is: the browser draws it and fetches nothing, and no library is needed."""
    import base64

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
           '<circle cx="32" cy="32" r="30" fill="#1f5e96"/>'
           '<circle cx="27" cy="25" r="11" fill="none" stroke="#fff" stroke-width="5"/>'
           '<line x1="36" y1="35" x2="50" y2="50" stroke="#fff" stroke-width="7" stroke-linecap="round"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("ascii")).decode("ascii")


PAGE_ICON = page_icon()

# ---------------------------------------------------------------------------
# Page config — must be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Med MAO",
    layout="wide",
    page_icon=PAGE_ICON,
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
API_URL: str = os.getenv("MAO_API_URL", "http://localhost:8080")

# Intent badge colours are derived from the backend's canonical intent list —
# see app/intent_badges.py. The UI does not keep its own copy.
from app.intent_badges import colour_for as _intent_colour
from app import medical_updates
from app import report_upload

# Node-type color palette is owned by graph_explorer.py (_NODE_TYPE_PALETTE).
# streamlit_app.py no longer duplicates it.


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = f"st-{uuid.uuid4().hex[:8]}"
    if "last_metadata" not in st.session_state:
        st.session_state["last_metadata"] = {}
    if "session_start" not in st.session_state:
        st.session_state["session_start"] = time.time()
    if "request_count" not in st.session_state:
        st.session_state["request_count"] = 0
    if "session_tokens" not in st.session_state:
        st.session_state["session_tokens"] = {"input": 0, "output": 0}
    if "session_cost" not in st.session_state:
        st.session_state["session_cost"] = 0.0


_init_session_state()


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

#: SR-02/D-04: the API counts the per-IP limit on an address taken from the chain this UI
#: forwards. Streamlit talks to the browser and the API call goes over loopback, so without this
#: every caller on the Space shares one bucket. The API believes the header only from a trusted
#: loopback hop, and it alone picks the entry (mao/api/client_address.py).
def _request_headers() -> dict[str, str]:
    """The current request's headers, or {} where the runtime does not expose them."""
    try:
        return dict(st.context.headers or {})
    except Exception:  # noqa: BLE001 - older Streamlit, or no request context
        return {}


def _browser_chain() -> str | None:
    """The browser-facing `X-Forwarded-For` value, unchanged, or None.

    This UI applies no hop rule and parses nothing: the API applies `MAO_TRUSTED_PROXY_HOPS` once,
    to this exact chain (`mao/api/client_address.py::effective_client_ip`). Applying it here as
    well made a 2-hop deployment hand the API a one-entry chain, which it then refused, so every
    caller fell back to the loopback bucket (HIGH-A), and made the API's hop-count observation
    count that one entry instead of the chain HF delivered (HIGH-B).

    A value over the shared bound (`forwarded_chain_within_bounds`) is not forwarded at all rather
    than truncated, because cutting either end would change which entry the API takes.
    """
    headers = _request_headers()
    raw = headers.get("X-Forwarded-For") or headers.get("x-forwarded-for")
    if not raw:
        return None
    raw = str(raw)
    return raw if _forwarded_chain_within_bounds(raw) else None


def _chat_headers() -> dict[str, str]:
    """Headers for every `/chat` call: the browser's chain, verbatim, when there is one."""
    chain = _browser_chain()
    return {_FORWARDED_FOR_HEADER: chain} if chain else {}


RATE_LIMITED_MESSAGE = (
    "You have reached the rate limit for this demo. Please wait a minute and try again."
)


def _rate_limit_message(resp) -> str:
    try:
        detail = str((resp.json() or {}).get("detail") or "")
    except Exception:  # noqa: BLE001
        detail = ""
    return detail or RATE_LIMITED_MESSAGE


ANSWER_FAILED = "The answer failed part-way and has been discarded. Please try again."


def _stream_response(
    query: str,
    user_id: str,
    history: list[dict[str, str]],
    metadata: dict[str, Any] | None = None,
) -> Generator[str, None, None]:
    """Generator that yields tokens from /chat/stream SSE endpoint.

    Handles 400 domain guardrail rejections by yielding the detail message directly.
    Falls back to /chat (non-streaming) if the stream read times out.

    Timeout tuple (connect=10s, read=300s): the read timeout must be generous because
    graph traversal + cross-encoder reranking + Groq LLM can take 60-180 s on CPU.
    """
    # The API makes the same check first. Made here too, so that the answer does not depend on reaching the API.
    emergency = _emergency_check(query)
    if emergency.message:
        yield emergency.message
        return
    if _api_starting():
        # Search 1.2: what is answered by rule needs no search model, so a visitor need not wait for it.
        from mao.public_search import respond

        fixed = respond.fixed_reply(query)
        if fixed:
            yield fixed["response"]
            return
    payload = {
        "query": query,
        "user_id": user_id,
        "chat_history": history,
        "metadata": metadata or {},
    }
    public = on_public_space()
    try:
        with requests.post(
            f"{API_URL}/chat/stream",
            json=payload,
            headers={**_chat_headers(), **({"X-MAO-Steps": "1"} if public else {})},
            stream=True,
            timeout=(10, public_page.WAIT_SECONDS if public else 300),  # (connect_timeout_s, read_timeout_s)
        ) as resp:
            if resp.status_code == 429:
                yield _rate_limit_message(resp)
                return
            if resp.status_code in (400, 422):
                yield _refusal_text(resp)
                return
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if line.startswith("data: "):
                    token = line[6:]
                    if token == "[DONE]":
                        break
                    if token.startswith(("__meta__:", "__step__:")):
                        yield token  # pass through raw for caller to handle
                        continue
                    if token.startswith("__refused__:"):  # a refusal after the first step (S9)
                        yield _late_refusal(token)
                        return
                    try:
                        import json as _json
                        token = _json.loads(token)
                    except Exception:
                        pass  # not JSON-encoded, use as-is
                    yield token
    except requests.exceptions.ConnectionError as exc:
        if public and "ReadTimeoutError" in type(next(iter(exc.args), None)).__name__:  # requests names a late timeout so
            yield public_page.TIMED_OUT
            return
        logger.warning("chat stream: cannot connect to the API at %s", API_URL)
        yield _unreachable_message() if public else f"\n\n_[{_unreachable_message()}]_"
    except requests.exceptions.ReadTimeout:
        if public:  # S9: no second long wait; the page offers another try
            yield public_page.TIMED_OUT
            return
        # Stream read timed out — fall back to blocking /chat with a longer timeout
        yield "\n\n_[Stream timed out — retrying via direct endpoint...]_\n\n"
        text, data = _chat_fallback(query, user_id, history, metadata)
        yield text
        if data:
            # As the stream's trailing frame: without it a refusal or a notice on this path is lost.
            import json as _json
            yield f"__meta__:{_json.dumps(data)}"
    except Exception as exc:
        logger.warning("chat stream failed: %s", type(exc).__name__)
        yield public_page.SERVICE_ERROR if public else f"\n\n_[{public_page.SERVICE_ERROR}]_"


#: The input guard's prompt-injection refusal (mao/guardrails/input_guardrails.py).
_INVALID_REQUEST = "Invalid request"


def _detail(resp) -> Any:
    try:
        return (resp.json() or {}).get("detail")
    except Exception:  # noqa: BLE001
        return None


class _Late:
    """A refusal that came as a frame: the status and the detail the route would have answered."""

    def __init__(self, status: int, detail: Any) -> None:
        self.status_code, self._detail = status, detail

    def json(self) -> dict[str, Any]:
        return {"detail": self._detail}


def _late_refusal(token: str) -> str:
    import json as _json

    try:
        said = _json.loads(token.removeprefix("__refused__:"))
        late = _Late(int(said["status"]), said["detail"])
    except (KeyError, TypeError, ValueError):
        return public_page.SERVICE_ERROR
    if late.status_code == 429:
        return _rate_limit_message(late)
    return _refusal_text(late) if late.status_code in (400, 422) else public_page.SERVICE_ERROR


def _too_long(detail: Any) -> bool:
    """FastAPI's validation error for a question over ChatRequest.query's max_length."""
    return isinstance(detail, list) and any(
        isinstance(e, dict) and e.get("type") == "string_too_long" and list(e.get("loc") or [])[-1:] == ["query"]
        for e in detail)


def _refusal_text(resp) -> str:
    """What a 400 or 422 from /chat shows (A33, review R2). It used to fall through to the service error, which reads as
    a fault on our side. A 422 is told by its body: the length limit; an identifier the boundary could not remove; any
    other refusal, whose own text the full app shows and the public page replaces with a general line. An emergency
    notice the API put before a refusal (mao/api/emergency.py) is kept. On the public page the input guard's bare
    "Invalid request" is said in plain words; every other 400 detail is already written for a reader."""
    detail = _detail(resp)
    if resp.status_code == 422:
        if _too_long(detail):
            return public_page.TOO_LONG
        if isinstance(detail, dict) and detail.get("code") == "IDENTIFIER_AT_EGRESS":
            return public_page.PERSONAL_DETAILS
        if not on_public_space() and isinstance(detail, str) and detail:
            return detail
        notice = next((n for n in (EMERGENCY_NOTICE, GERMAN_NOTICE) if isinstance(detail, str) and detail.startswith(n)), "")
        return f"{notice}\n\n{public_page.NOT_SEARCHED_GENERAL}" if notice else public_page.NOT_SEARCHED_GENERAL
    detail = str(detail or "This query is outside my clinical scope.")
    return public_page.NOT_SEARCHED if detail == _INVALID_REQUEST and on_public_space() else detail


def _api_starting() -> bool:
    """Whether the Space's in-process API is still loading (deploy/huggingface/space_entrypoint.py). Off a Space, or
    when that module is not loaded, never."""
    if not on_public_space():
        return False
    try:
        from deploy.huggingface import space_entrypoint
    except ImportError:
        return False
    return space_entrypoint.api_starting()


def _unreachable_message() -> str:
    """What a refused connection shows: the starting message while the API loads, otherwise the service error."""
    return public_page.STARTING if _api_starting() else public_page.SERVICE_ERROR


def _chat_fallback(
    query: str,
    user_id: str,
    history: list[dict[str, str]],
    metadata: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Fallback to non-streaming /chat endpoint. Handles 400 guardrail rejections."""
    payload = {
        "query": query,
        "user_id": user_id,
        "chat_history": history,
        "metadata": metadata or {},
    }
    try:
        resp = requests.post(f"{API_URL}/chat", json=payload, headers=_chat_headers(),
                             timeout=(10, 300))
        if resp.status_code == 429:
            return _rate_limit_message(resp), {}
        if resp.status_code in (400, 422):
            return _refusal_text(resp), {}
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", ""), data
    except requests.exceptions.ConnectionError:
        logger.warning("chat: cannot connect to the API at %s", API_URL)
        return _unreachable_message(), {}
    except Exception as exc:
        logger.warning("chat failed: %s", type(exc).__name__)
        return public_page.SERVICE_ERROR, {}


def _post_report_analysis(payload: dict[str, Any]) -> tuple[str, Any]:
    """POST the Report Analysis query to `/chat`. The third caller of that route.

    Returns ``("ok", data)``, ``("rate_limited", message)`` or ``("rejected", detail)``.

    It is a function, not inline in the tab, so it can be tested like the other two callers. It
    used to post without `_chat_headers()` and go straight to `raise_for_status()`, so the
    browser's address never reached the API - every report analysis was charged to the loopback
    bucket - and a rate-limited user read "Analysis failed: 429 Client Error", which reads like a
    fault in the app (Tier B review HIGH-5).
    """
    resp = requests.post(f"{API_URL}/chat", json=payload, headers=_chat_headers(),
                         timeout=(10, 300))
    if resp.status_code == 429:
        return "rate_limited", _rate_limit_message(resp)
    if resp.status_code == 400:
        return "rejected", resp.json().get("detail", "Request rejected by guardrails.")
    resp.raise_for_status()
    return "ok", resp.json()


def _fetch_eval_dashboard() -> dict[str, Any]:
    try:
        resp = requests.get(f"{API_URL}/eval/dashboard", headers=_legacy_eval_headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def _fetch_health() -> dict[str, Any]:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def _fetch_usage() -> dict[str, Any]:
    """Fetch Groq token usage from /usage endpoint. Returns {} if unavailable."""
    try:
        resp = requests.get(f"{API_URL}/usage", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def _fetch_graph_topology() -> dict[str, Any]:
    try:
        resp = requests.get(f"{API_URL}/graph", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Tab 1: Chat
# ---------------------------------------------------------------------------

#: D-03 v1 (SR-01): the token `mao.agents.evidence_refusal.EVIDENCE_REFUSAL` puts on a refusal.
EVIDENCE_REFUSAL = "evidence_service_unavailable"
EVIDENCE_REFUSAL_NOTICE = (
    "Evidence service unavailable: no answer was generated for this question. This is a temporary "
    "system condition, not a clinical finding. Please try again later."
)


def _is_evidence_refusal(meta: dict[str, Any]) -> bool:
    """Whether a /chat response, or a /chat/stream metadata frame, is the evidence refusal."""
    nested = meta.get("metadata") or {}
    return EVIDENCE_REFUSAL in (meta.get("refusal"), nested.get("refusal") if isinstance(nested, dict) else None)


def _evidence_tier_notice(meta: dict[str, Any]) -> str:
    """D-03 HA: the code-set notice on an answer served from the in-image evidence copy, or ""."""
    nested = meta.get("metadata") or {}
    nested_notice = nested.get("evidence_tier_notice") if isinstance(nested, dict) else None
    return str(meta.get("evidence_tier_notice") or nested_notice or "")


def _collapsed_abstracts(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """P04J: the public demo's studies that have no labelled conclusion, numbered as the answer numbers them; and each
    related study (search 1.3), whose conclusions the answer leaves out."""
    nested = meta.get("metadata") or {}
    search = meta.get("evidence_search") or (nested.get("evidence_search") if isinstance(nested, dict) else None)
    studies = (search or {}).get("studies") or []
    related = (search or {}).get("related") or []
    return [{"n": n, "title": study.get("title", ""), "abstract": study.get("abstract")}
            for n, study in enumerate(studies, 1) if study.get("abstract")] + [
        {"n": n, "title": study.get("title", ""), "abstract": study.get("conclusions") or study.get("abstract"),
         "of": "Conclusions" if study.get("conclusions") else "Whole abstract"}
        for n, study in enumerate(related, len(studies) + 1) if study.get("conclusions") or study.get("abstract")]


def _render_collapsed_abstracts(kept: list[dict[str, Any]], *, in_expander: bool = False) -> None:
    """Each whole abstract in an expander, every section quoted whole under its own label. Inside an expander (a saved
    search) each is shown under a bold label instead: Streamlit 1.40, the Space's locked version, refuses an expander
    inside an expander and stops the page there (in-image test, 2026-12-19)."""
    from mao.public_search.display import escape, quote

    for item in kept:
        title = f"{item.get('of', 'Whole abstract')}: {item['n']}. {escape(str(item['title']))}"
        sections = []
        for section in item["abstract"]:
            quoted = quote(str(section.get("text", "")))
            label = section.get("label")
            sections.append(f"*{escape(str(label))}*\n{quoted}" if label else quoted)
        if in_expander:
            st.markdown(f"**{title}**")
            for text in sections:
                st.markdown(text)
            continue
        with st.expander(title):
            for text in sections:
                st.markdown(text)


def _render_response_meta(meta: dict[str, Any]) -> None:
    """Render response metadata inline below an assistant message."""
    nested_meta = meta.get("metadata") or {}

    # A refusal is shown as a refusal: a notice, and none of the answer furniture below (no
    # sources, no scores, no confidence warning), because there is no answer for them to describe.
    if _is_evidence_refusal(meta):
        st.info(EVIDENCE_REFUSAL_NOTICE)
        return

    if _evidence_tier_notice(meta):
        st.info(_evidence_tier_notice(meta))

    # Uncertainty warning
    uncertainty = meta.get("uncertainty_flag", False)
    try:
        nli_val: float | None = float(nested_meta.get("nli_score", 1.0))
    except (TypeError, ValueError):
        nli_val = None

    if uncertainty or (nli_val is not None and nli_val < 0.7):
        st.warning(
            "⚠️ Low confidence — verify with a qualified clinician.",
            icon="⚠️",
        )

    # Compact one-line summary: intent · agent · latency. Internal names, no use to a visitor (A33).
    parts: list[str] = []
    intent = meta.get("intent", "")
    if intent:
        parts.append(f":{_intent_colour(intent)}[{intent}]")
    agent = meta.get("agent_used", "")
    if agent:
        parts.append(f"`{agent}`")
    latency = meta.get("latency_ms")
    if latency is not None:
        parts.append(f"{latency:.0f} ms")
    if parts and not on_public_space():
        st.caption("  ·  ".join(parts))

    # Sources (collapsed to keep chat clean)
    sources = meta.get("sources", []) or nested_meta.get("sources", [])
    web_sources = meta.get("web_sources", []) or nested_meta.get("web_sources", [])
    if sources or web_sources:
        with st.expander("Sources", expanded=False):
            for src in sources[:5]:
                title = src.get("title") or src.get("source", "Unknown")
                score = src.get("score")
                score_str = f" `{score:.3f}`" if score else ""
                st.markdown(f"- {title}{score_str}")
            for ws in web_sources[:3]:
                url = ws.get("url", "")
                title = ws.get("title", url)
                if url:
                    st.markdown(f"- [{title}]({url})")

    # Eval scores (collapsed)
    faithfulness     = nested_meta.get("faithfulness")
    nli_score        = nested_meta.get("nli_score")
    answer_relevancy = nested_meta.get("answer_relevancy")
    if any(v is not None for v in [faithfulness, answer_relevancy, nli_score]):
        with st.expander("Eval scores", expanded=False):
            if faithfulness is not None:
                try:
                    val = float(faithfulness)
                    st.markdown(f"Faithfulness: {int(val * 100)}%")
                    st.progress(min(1.0, val))
                except (TypeError, ValueError):
                    pass
            if answer_relevancy is not None:
                try:
                    val = float(answer_relevancy)
                    st.markdown(f"Answer relevancy: {int(val * 100)}%")
                    st.progress(min(1.0, val))
                except (TypeError, ValueError):
                    pass
            if nli_score is not None:
                try:
                    val = float(nli_score)
                    st.markdown(f"NLI score: {int(val * 100)}%")
                    st.progress(min(1.0, val))
                except (TypeError, ValueError):
                    pass

    memory_ctx = nested_meta.get("memory_context", [])
    if memory_ctx:
        with st.expander("Memory context", expanded=False):
            for item in memory_ctx[:3]:
                st.markdown(f"- _{str(item)[:80]}_")


#: A bare address of our two sources in a stored result (S9: links have names).
_ADDRESS = re.compile(r"(?<!\]\()https://(?:pubmed|www)\.ncbi\.nlm\.nih\.gov/[\w./-]*[\w/]")


def _as_saved(response: str) -> str:
    """A stored result as it is shown (A33): its PubMed heading said "Live", and an unknown kind was written out. The
    store itself is the record of what the demo gave that day, and is not changed."""
    from mao.public_search.display import PUBMED_HEADING
    from mao.rag.source_labels import UNKNOWN_KIND

    named = _ADDRESS.sub(lambda m: f"[{'PubMed' if 'pubmed.' in m.group(0) else 'Open the article'}]({m.group(0)})", response)
    return (named.replace(f"**{PUBMED_HEADING}**", f"**{public_page.SAVED_PUBMED_HEADING}**")
            .replace(f" · {UNKNOWN_KIND}", "")
            # In a saved search the abstract is written out, not folded.
            .replace("in the app it is also below the answer, collapsed.", "it is also shown below."))


def _render_saved_searches() -> None:
    """P11 M-5: the saved example searches, from the committed store only (no request), on the public Space."""
    from mao.public_search import saved

    store = saved.load()
    if store is None:
        return
    with st.expander(public_page.SAVED_SEARCHES):
        st.caption(saved.INTRO)
        entries = {entry["question"]: entry for entry in store.searches}  # (the question alone: a phone cuts a longer label)
        chosen = st.selectbox(public_page.SAVED_PICKER, list(entries), index=None, placeholder="Choose one", key="saved_search")
        if chosen in entries:
            st.markdown(f"**{saved.heading(store, entries[chosen])}**")
            st.markdown(_as_saved(entries[chosen]["response"]))
            _render_collapsed_abstracts(_collapsed_abstracts(entries[chosen]), in_expander=True)


#: The API's limit on a question (mao/api/main.py, ChatRequest.query). The box stops there (A33).
QUESTION_MAX_CHARS = 8000


def _exchanges(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The messages as exchanges: each question with what follows it."""
    groups: list[list[dict[str, Any]]] = []
    for msg in messages:
        if msg["role"] == "user" or not groups:
            groups.append([])
        groups[-1].append(msg)
    return groups


def _without_repeats(text: str) -> str:
    """The reply without the sentences that the same view shows already, word for word (S9, owner 2026-12-26): the
    emergency notice at the top of the tab, and the disclaimer under the question box. Nothing else is touched: the German
    notice, the emergency messages and every refusal stay whole."""
    from mao.public_search.display import DISCLAIMER

    kept = text.replace(EMERGENCY_NOTICE, "").replace(DISCLAIMER, "").strip()
    return kept or text


def _render_study_head(n: int, study: dict[str, Any]) -> None:
    """The title of a study with its link, and its year, kind and journal."""
    from types import SimpleNamespace

    from mao.public_search import display

    record = SimpleNamespace(pmid=str(study.get("pmid") or ""), title=str(study.get("title") or ""))
    details = [display.escape(str(part)) for part in (study.get("label"), study.get("journal"), "; ".join(study.get("types") or [])) if part]
    st.markdown(f"{display.study_title(n, record, linked=True)}  \n{' · '.join(details)}")


def _render_study(n: int, study: dict[str, Any], *, flat: bool) -> None:
    """One study: its head and the authors' words."""
    _render_study_head(n, study)
    _render_study_words(n, study, flat=flat)


def _render_study_words(n: int, study: dict[str, Any], *, flat: bool) -> None:
    """The authors' conclusion, who was studied, a limit; the whole abstract folded, or written out where a fold is not
    allowed (*flat*)."""
    from mao.public_search import display

    shown = study.get("shown") or {}
    fits = shown.get("fits")
    conclusions = study.get("conclusions") or []
    if fits:
        label = public_page.FIT if fits["concluded"] else public_page.FIT_ABSTRACT
        st.markdown(f"{label}\n\n{display.quote(str(fits['text']))}")
    elif not fits and not conclusions and not study.get("abstract"):
        st.markdown(display.NO_ABSTRACT)
    elif not conclusions:
        st.markdown(public_page.NO_CONCLUSION)
    if shown:
        who = f"**{public_page.WHO}** {display.escape(str(shown['who']))}" if shown.get("who") else public_page.NO_WHO
        limit = (f"**{public_page.LIMIT}** {display.escape(str(shown['limit']))}" if shown.get("limit")
                 else public_page.LIMIT_ABOVE if shown.get("limit_in_text") else public_page.NO_LIMIT)
        st.markdown(f"{who}\n\n{limit}")
    whole = "\n\n".join((f"*{display.escape(str(c['label']))}*\n{display.quote(str(c['text']))}" if c.get("label")
                         else display.quote(str(c["text"]))) for c in conclusions)
    if whole and not fits:
        st.markdown(f"{display.CONCLUSIONS_HEADING}\n\n{whole}")
    if study.get("abstract"):
        with contextlib.nullcontext() if flat else st.expander(f"{public_page.WHOLE_ABSTRACT}: study {n}"):
            if flat:
                st.markdown(f"*{public_page.WHOLE_ABSTRACT}*")
            for part in study["abstract"]:
                label = f"*{display.escape(str(part['label']))}*\n" if part.get("label") else ""
                st.markdown(f"{label}{display.quote(str(part['text']))}")


#: How many studies an answer shows before the rest is folded (S9), and how many related ones it shows (search 1.3).
STUDIES_AT_ONCE = 3
RELATED_AT_MOST = 3


def _render_public_answer(text: str, search: dict[str, Any] | None, *, flat: bool = False) -> None:
    """A reply on the public page. A search result is laid out from its records; its opening lines, warnings and notes are
    the reply's own. Anything else is shown as it is."""
    from mao.public_search import display

    text = _without_repeats(text)
    studies, passages = (search or {}).get("studies") or [], (search or {}).get("passages") or []
    related = ((search or {}).get("related") or [])[:RELATED_AT_MOST]
    if not studies and not passages and not related:
        st.markdown(text)
        return
    heads = [f"**{display.PUBMED_HEADING}**", f"**{display.LIBRARY_HEADING}**", f"**{display.RELATED_HEADING}**"]
    st.markdown(text[:min((at for h in heads if (at := text.find(h)) >= 0), default=0)])
    if studies:
        st.markdown(heads[0])
        for n, study in enumerate(studies[:STUDIES_AT_ONCE], 1):
            _render_study(n, study, flat=flat)
        if display.FEW_STUDIES in text:
            st.markdown(display.FEW_STUDIES)
        if more := studies[STUDIES_AT_ONCE:]:
            title = "1 more study" if len(more) == 1 else f"{len(more)} more studies"
            with contextlib.nullcontext() if flat else st.expander(title):
                for n, study in enumerate(more, STUDIES_AT_ONCE + 1):
                    _render_study(n, study, flat=True)
    if related:
        st.markdown(heads[2])
        for n, study in enumerate(related, len(studies) + 1):
            _render_study_head(n, study)
            with contextlib.nullcontext() if flat else st.expander(f"{public_page.RELATED_FOLD}: study {n}"):
                _render_study_words(n, study, flat=True)
    if passages:
        folded = bool(studies) and not flat
        with st.expander(display.LIBRARY_HEADING) if folded else contextlib.nullcontext():
            if not folded:
                st.markdown(heads[1])
            for passage in passages:
                st.markdown(f"{_named_link(passage['source_line'])}\n\n{display.quote(passage['text'])}")


def _named_link(line: str) -> str:
    """A library source line with its address behind words (S9)."""
    head, found, address = line.rpartition(" https://")
    return f"{head} [Open the article](https://{address})" if found and " " not in address and ")" not in address else line


def _can_be_tried_again(text: str) -> bool:
    from mao.public_search import display

    return any(said in text for said in (public_page.TIMED_OUT, public_page.SERVICE_ERROR, public_page.STARTING, ANSWER_FAILED,
                                         display.BUSY, display.PUBMED_DOWN))


def _render_public_history() -> str | None:
    """The newest exchange, open; the earlier ones folded, newest first (S9). An emergency message is never folded.
    Returns the question to ask again, when its button was pressed."""
    from mao.public_search.display import escape

    groups = _exchanges(st.session_state["messages"])[::-1]
    again = None
    for at, group in enumerate(groups):
        question = next((str(m["content"]) for m in group if m["role"] == "user"), "")
        flat = at > 0 and not any(m.get("emergency") for m in group)
        if at == 1:
            st.caption(public_page.EARLIER_SEARCHES)
        label = escape(" ".join(question.split())[:90]) or "Earlier search"
        with st.expander(label) if flat else contextlib.nullcontext():
            for msg in group:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "user":
                        st.markdown(msg["content"])
                        continue
                    _render_public_answer(msg["content"], msg.get("search"), flat=flat)
                    if msg.get("notice"):
                        st.info(msg["notice"])
                    if at == 0 and _can_be_tried_again(msg["content"]) and st.button(public_page.TRY_AGAIN, key="try_again"):
                        again = question
            if all(m["role"] == "user" for m in group):  # a new question, or a reload, ended the search
                st.caption(public_page.INTERRUPTED)
    return again


def _render_chat_history() -> None:
    """The conversation in the full app, oldest first, above its box."""
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            _render_collapsed_abstracts(msg.get("abstracts") or [])
            if msg.get("notice"):
                st.info(msg["notice"])


def _public_chat_top() -> tuple[str | None, Any]:
    """The public chat, A33: the two warnings, then the box, so that it is on the first screen of a phone and is
    never a long scroll down after an answer. Under the box: the slot where a new question and its answer are drawn,
    then the earlier exchanges, newest first (R3); what the demo does comes below them."""
    st.caption(f"**{NO_REAL_PATIENT_DATA}**")
    user_input = st.chat_input("Type a research question", max_chars=QUESTION_MAX_CHARS)
    st.caption(f"{public_page.NO_NAMES} {public_page.QUESTION_HINT}")
    user_input = report_upload.render() or user_input  # nothing while uploads are off (A27)
    if _api_starting():
        st.info(public_page.STARTING)
    slot = st.container()
    user_input = _render_public_history() or user_input
    if not st.session_state["messages"]:  # hidden once there is a conversation (design point A)
        st.caption(public_page.EXAMPLES_LABEL)
        for n, example in enumerate(public_page.EXAMPLES):
            if st.button(example, key=f"example_{n}"):
                user_input = example  # the same path as a typed question: route, limits and checks
    st.markdown(public_page.ASK)
    st.caption(_disclaimer())
    return user_input, slot


def _full_chat_top() -> tuple[str | None, Any]:
    st.markdown("## Chat with Med MAO")
    st.markdown("_Ask about Alzheimer's disease, stroke, brain health, or request clinical summaries._")
    if _api_starting():
        st.info(public_page.STARTING)
    _render_chat_history()
    st.caption(f"**{NO_REAL_PATIENT_DATA}** {_disclaimer()}")
    st.caption(EMERGENCY_NOTICE)  # the public page shows it once, at the top (A33)
    return st.chat_input("Type a research question", max_chars=QUESTION_MAX_CHARS), None


def _render_chat_tab() -> None:
    """Render the Chat tab with streaming responses and inline metadata."""
    if on_public_space():
        # Streamlit 1.40 forgets a widget that the page's own rerun after an answer stops short of: its choice is kept.
        if "saved_search" in st.session_state:
            st.session_state["saved_search"] = st.session_state["saved_search"]
        st.markdown(f"## {public_page.CHAT_HEADING}")  # one heading under the page title (A33, design point C)
    st.warning(EMERGENCY_NOTICE)
    user_input, slot = _public_chat_top() if on_public_space() else _full_chat_top()
    if user_input is not None and not user_input.strip():
        user_input = None  # a question of only spaces is not searched (A33)

    if user_input:
        st.session_state["request_count"] += 1

        st.session_state["messages"].append(
            {"role": "user", "content": user_input}
        )
        # On the public page the new exchange is drawn in the slot under the box, where it stays after the rerun (R3).
        with (slot if slot is not None else contextlib.nullcontext()):
            with st.chat_message("user"):
                st.markdown(user_input)

            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["messages"][:-1]
            ]

            full_response = ""
            resp_data: dict[str, Any] = {}

            with st.chat_message("assistant"):
                outcome = _emergency_check(user_input)
                notice = outcome.notice
                if not outcome.message and not notice and _without_stopped(history)[1]:
                    notice = _EMERGENCY.notice
                early = st.empty()
                if notice and not (on_public_space() and notice == EMERGENCY_NOTICE):  # (there the tab opens with it)
                    early.warning(notice)  # at once: the answer can take minutes
                placeholder = st.empty()
                public, steps = on_public_space(), []
                if public:
                    from mao.public_search.display import SEARCHING

                    placeholder.markdown(SEARCHING)  # the steps, then the answer, replace it
                failed = False

                for token in _stream_response(
                    user_input, st.session_state["user_id"], history
                ):
                    if not isinstance(token, str):
                        # An error frame: what was shown is void, so the partial answer goes.
                        failed = True
                        continue
                    if token.startswith("__meta__:"):
                        try:
                            import json as _json
                            meta_parsed = _json.loads(token[9:].strip())
                            resp_data = meta_parsed
                        except Exception:
                            pass
                        continue
                    if token.startswith("__step__:"):
                        steps.append(public_page.STEPS.get(token.removeprefix("__step__:"), ""))
                        lines = [f"- {line}: finished" for line in steps[:-1] if line] + [f"- **{steps[-1]} …**"]
                        placeholder.markdown("\n".join(lines))
                        continue
                    full_response += token
                    if not public:  # there the whole reply comes at once, and is laid out from its records
                        placeholder.markdown(full_response + " ▌")
                from mao.public_search.emergency_numbers import leads, with_notice

                early.empty()  # only now: a retry can take minutes
                if failed:
                    full_response = ANSWER_FAILED
                # The API puts the notice above an answer. A refusal or an outage carries none, so it is added here.
                if notice and notice not in full_response:
                    full_response = with_notice(full_response, notice) if leads(full_response) else f"{notice}\n\n{full_response}"
                search = None if failed else resp_data.get("evidence_search") or (resp_data.get("metadata") or {}).get("evidence_search")
                abstracts = [] if failed or public else _collapsed_abstracts(resp_data)
                if public:
                    placeholder.empty()
                    _render_public_answer(full_response, search)
                else:
                    placeholder.markdown(full_response)
                    _render_collapsed_abstracts(abstracts)

                # Render metadata inline below the response
                if resp_data:
                    _render_response_meta(resp_data)

        st.session_state["messages"].append(
            # `notice` and `abstracts` are for display only: `history` above sends role and content.
            {"role": "assistant", "content": full_response, "notice": _evidence_tier_notice(resp_data),
             "abstracts": abstracts, "search": search, "emergency": bool(outcome.message or resp_data.get("intent") in ("emergency", "emergency_numbers") or leads(full_response) or GERMAN_NOTICE in full_response)}
        )
        if resp_data:
            st.session_state["last_metadata"] = resp_data
        st.rerun()

    if (not on_public_space() or st.session_state["messages"]) and st.button("Clear conversation"):
        st.session_state["messages"] = []
        st.session_state["last_metadata"] = {}
        st.rerun()

    if on_public_space():
        _render_saved_searches()  # below the box, which nine of them pushed two screens down on a phone
        with st.expander(public_page.HOW_IT_WORKS):
            st.markdown(public_page.HOW_IT_WORKS_TEXT)


# ---------------------------------------------------------------------------
# Tab 2: Graph Explorer
# ---------------------------------------------------------------------------

def _render_graph_tab() -> None:
    """Render the Graph Explorer tab — delegates to the Streamlit-native module."""
    _public_notices()
    render_graph_explorer()


# ---------------------------------------------------------------------------
# The MRI Scan tab was here. It is retired with the prediction workflow it
# drove (M-3): it uploaded a scan as `image_b64` and posted it to /chat,
# which routed to `clinical_node`'s image branch. That branch no longer
# predicts anything, so the tab could only ever have rendered a refusal.
# Written reports are still analysed — see the Patient Report tab below.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tab 4: Patient Report
# ---------------------------------------------------------------------------

def _render_report_result(data: dict[str, Any]) -> None:
    """The Report Analysis result: the summary, or - D-03 v1 - the evidence refusal, shown as one."""
    if _is_evidence_refusal(data):
        st.info(EVIDENCE_REFUSAL_NOTICE)
        return
    response_text = data.get("response", "No response received.")

    # On the public demo the report is answered with library quotes, which are not about this patient (owner, 2026-12-13).
    st.markdown(f"### {PUBLIC_REPORT_HEADING if on_public_space() else 'Clinical Summary'}")
    st.markdown(response_text)
    if _evidence_tier_notice(data):
        st.info(_evidence_tier_notice(data))

    # Show structured extraction if present in metadata
    nested_meta = data.get("metadata") or {}
    structured = nested_meta.get("structured_fields") or {}
    if structured:
        st.divider()
        st.markdown("#### Extracted Fields")
        for key, val in structured.items():
            if val:
                st.markdown(f"**{key.title()}:** {val}")

    # Show agent/latency caption
    agent = data.get("agent_used", "")
    intent = data.get("intent", "")
    latency = data.get("latency_ms", 0)
    mode = nested_meta.get("mode", "")
    if (agent or intent) and not on_public_space():  # internal names, no use to a visitor
        st.caption(
            f"Agent: `{agent}` | Intent: `{intent}` | "
            f"Mode: `{mode}` | Latency: {latency:.0f} ms"
        )


def _disclaimer() -> str:
    """The search disclaimer on a public Space, where no model writes (owner, 2026-12-13); the research one elsewhere."""
    from mao.public_search.display import SEARCH_DISCLAIMER

    return SEARCH_DISCLAIMER if on_public_space() else RESEARCH_DISCLAIMER


def _public_notices() -> None:
    """The emergency notice and the disclaimer on a public tab that asks no question, as on those that do."""
    if on_public_space():
        st.warning(EMERGENCY_NOTICE)
        st.caption(_disclaimer())


def _without_doses(report: str) -> str:
    """The invented report with the doses in its medicine list hidden: the public demo shows no dose."""
    from mao.public_search import doses

    return "\n".join(doses.hide(line, whole_field=False) if line.startswith("- ") else line
                     for line in report.split("\n"))


def _render_report_tab() -> None:
    """Render the Patient Report tab: the built-in invented report and its summary. PDF uploads are off in release 1."""
    st.warning(EMERGENCY_NOTICE)
    public = on_public_space()
    st.markdown("## Research related to an invented patient report" if public else "## Patient Report Analysis")
    if public:
        st.info("Try the built-in report below. It is invented: it describes no real person. The demo looks in its "
                "library for research related to it, and does not interpret it. "
                "This public demo does not accept uploads.")
    else:
        st.info("PDF uploads are switched off in this release. Try the built-in invented report.")

    st.warning(f"**{NO_REAL_PATIENT_DATA}** {_disclaimer()}")

    # --- The built-in invented report. Owner, 2026-12-20: PDF uploads are off in release 1 (A26). ---
    use_demo = st.checkbox(
        "Use the built-in report (invented, not a real patient)",
        value=False,
        key="report_use_demo",
    )
    _DEMO_REPORT = """NEUROLOGY OUTPATIENT CLINIC — DISCHARGE SUMMARY (invented example, not a real patient)
Patient: invented  |  Age: 72  |  Sex: M  |  Date: 2025-11-14

PRESENTING COMPLAINT
Progressive memory loss over 18 months. Difficulty with word-finding, getting lost in familiar areas, and managing finances.

HISTORY
MMSE score: 18/30. Mild-to-moderate cognitive impairment. Family history of Alzheimer's disease (mother). Non-smoker.

INVESTIGATIONS
MRI Brain: Hippocampal atrophy bilaterally, more prominent on the left. White matter changes (Fazekas grade 1).
CSF Biomarkers: Abeta42 reduced (450 pg/mL), total-tau elevated (640 pg/mL), phospho-tau elevated (88 pg/mL). Consistent with AD pathology.
ApoE Genotype: APOE ε4/ε3 heterozygous.
FDG-PET: Hypometabolism in bilateral parietal and temporal regions.

DIAGNOSIS
Mild-to-moderate Alzheimer's disease (ICD-10: G30.9). APOE ε4 carrier.

MEDICATIONS
- Donepezil 10 mg once daily (escalated from 5 mg after 4 weeks)
- Memantine 20 mg once daily
- Atorvastatin 20 mg once daily (cardiovascular risk management)
- Vitamin D3 1000 IU once daily

PLAN
1. Reassess in 6 months with repeat MMSE and ADL questionnaire.
2. Refer to occupational therapy for home-safety assessment.
3. Memory clinic support group referral.
4. Family counselling regarding prognosis and advance care planning.
5. Review driving capacity — refer to DVLA if MMSE falls below 16.

CLINICIAN: Dr. A. Patel, Consultant Neurologist
"""

    with st.expander("Read the invented report"):
        st.code(_without_doses(_DEMO_REPORT) if public else _DEMO_REPORT, language=None, wrap_lines=True)

    example = "memory loss and driving" if public else "explain the test results in plain words"
    clinical_notes = st.text_area(
        "Words to add to the search (optional)" if public else "Additional clinical context (optional)",
        placeholder=f"{NO_REAL_PATIENT_DATA} For example: {example}.",
        height=90,
        key="report_clinical_notes",
    )

    if use_demo:
        if st.button("Find related research" if public else "Analyse Report", type="primary"):
            with st.spinner("Searching the library..." if public else "Analysing the report... (30-90 s)"):
                # The report goes as typed text, through the scrubber and its residual check.
                query = (
                    "Analyse this medical report and provide a structured clinical summary "
                    "with key findings, diagnosis, medications, and recommended next steps.\n\n"
                    f"REPORT:\n{_DEMO_REPORT}"
                )
                meta_payload: dict[str, Any] = {"filename": BUILT_IN_REPORT_NAME}

                if clinical_notes.strip():
                    query += f"\n\nAdditional clinical context: {clinical_notes.strip()}"

                # As in the chat: the answer must not depend on reaching the API.
                emergency = _emergency_check(clinical_notes)
                if emergency.message:
                    st.error(emergency.message)
                    return
                if emergency.notice:
                    st.warning(emergency.notice)

                payload = {
                    "query": query,
                    "user_id": st.session_state["user_id"],
                    "chat_history": [],
                    "metadata": meta_payload,
                }

                try:
                    kind, value = _post_report_analysis(payload)
                    if kind in {"rate_limited", "rejected"}:
                        st.warning(value)
                    else:
                        _render_report_result(value)

                except requests.exceptions.ConnectionError:
                    logger.warning("report: cannot connect to the API at %s", API_URL)
                    st.error(_unreachable_message())
                except Exception as exc:
                    logger.warning("report failed: %s", type(exc).__name__)
                    st.error(public_page.SERVICE_ERROR)

    if public:
        return
    st.divider()
    st.markdown(
        "**PDF uploads are switched off in this release.**\n\n"
        "**Output includes:** Diagnosis summary, key findings, medication list, next steps\n\n"
        "Tick **'Use the built-in report'** above to run the demo."
    )


# ---------------------------------------------------------------------------
# Tab 5: System Health
# ---------------------------------------------------------------------------

# (response field, display label) for every dependency /health reports.
#
# This is data, not four hand-written `health.get("...")` calls, because those
# had drifted: the panel read `chromadb` and `redis` while the API returned
# `vector_store` and no Redis field at all, so two tiles rendered "unknown"
# permanently and nothing failed. `tests/app/test_health_panel_matches_the_api.py`
# binds these names to `HealthResponse.model_fields`, which only works if the
# renderer reads them from here.
#: Fields whose value is a PROBE RESULT: "ok" or an error string, badged green/red.
HEALTH_PANELS: tuple[tuple[str, str], ...] = (
    ("groq", "Groq LLM"),
    ("vector_store", "Vector store"),
    ("postgres", "PostgreSQL"),
    ("redis", "Redis"),
)

#: Fields whose value DESCRIBES this process rather than grading a dependency
#: (audit §7.1). They must be surfaced — "ok" says a store answered, never which
#: collection it answered for, and under concurrent worktrees that is the
#: question — but badging them green/red would render every one of them red,
#: because their value is never the literal "ok".
#:
#: WHICH TUPLE A NEW ``/health`` FIELD BELONGS IN, and exactly how far the guards
#: reach:
#:
#: * A field whose value is a PROBE RESULT — "ok" when the dependency answered,
#:   an error string when it did not — belongs in ``HEALTH_PANELS``. That is what
#:   earns it a green/red badge.
#: * A field whose value is a DESCRIPTOR — a collection name, a workspace id, an
#:   endpoint — belongs here. It is rendered as text.
#:
#: The split CANNOT be used to hide a field.
#: ``tests/app/test_health_panel_matches_the_api.py::test_every_probed_dependency_is_surfaced``
#: asserts declared == displayed over the UNION of both tuples, and the renderer
#: iterates both, so a field in either tuple is shown and a field in neither is a
#: red build.
#:
#: The split CAN, however, silence GRADING, and nothing in the suite stops it:
#: a genuine probe result parked here renders as plain text and quietly loses its
#: red badge, so a real outage would show as grey prose instead of a red tile.
#: Nothing distinguishes a probe result from a descriptor automatically — this
#: paragraph is documentation, NOT a guard, and it will not stop anyone. Hardening
#: it (assert no HEALTH_IDENTITY field's live value is the literal "ok") is
#: recorded as a deferred item, not done here.
HEALTH_IDENTITY: tuple[tuple[str, str], ...] = (
    ("vector_target", "Corpus target"),
    ("workspace", "Workspace"),
)


def _status_badge(status: str) -> str:
    """Return a Streamlit colored-text badge for a service status string."""
    if status == "ok":
        return ":green[ok]"
    return f":red[{status}]"


def _render_health_tab() -> None:
    """Render the System Health dashboard."""
    st.markdown("## System Health")

    col_btn1, col_btn2 = st.columns([2, 8])
    with col_btn1:
        refresh_clicked = st.button("Refresh now", type="primary")
    with col_btn2:
        auto_refresh = st.toggle("Auto-refresh every 30 s", value=False)

    if refresh_clicked or auto_refresh:
        with st.spinner("Checking services..."):
            health = _fetch_health()

        overall = health.get("status", "unknown")
        st.markdown(f"**Overall status:** {_status_badge(overall)}")
        st.divider()

        for column, (field, label) in zip(st.columns(len(HEALTH_PANELS)), HEALTH_PANELS, strict=False):
            with column:
                st.markdown(f"**{label}**\n\n{_status_badge(health.get(field, 'unknown'))}")

        for field, label in HEALTH_IDENTITY:
            st.markdown(f"**{label}:** `{health.get(field, 'unknown')}`")

        # LangSmith status row
        ls_key = os.getenv("LANGSMITH_API_KEY", "")
        ls_badge = ":green[enabled]" if ls_key else ":gray[disabled]"
        st.markdown(f"**LangSmith:** {ls_badge}")

        with st.expander("Raw health response"):
            st.json(health)

        if auto_refresh:
            time.sleep(30)
            st.rerun()
    else:
        st.info("Click 'Refresh now' to check service status.")

    # Session metrics (always shown)
    st.divider()
    st.markdown("### Session Info")
    uptime_s = time.time() - st.session_state.get("session_start", time.time())
    uptime_min = uptime_s / 60

    mcol1, mcol2, mcol3 = st.columns(3)
    mcol1.metric("API URL", API_URL)
    mcol2.metric("Uptime", f"{uptime_min:.1f} min")
    mcol3.metric("Requests this session", st.session_state.get("request_count", 0))

    st.caption(f"Session ID: `{st.session_state.get('user_id', 'unknown')}`")

    # ------------------------------------------------------------------
    # Groq API Usage section
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### Groq API Usage")

    usage_col1, usage_col2 = st.columns([1, 9])
    with usage_col1:
        refresh_usage = st.button("Refresh", key="usage_refresh")

    usage_data: dict[str, Any] = {}
    if refresh_usage:
        usage_data = _fetch_usage()

    if usage_data:
        total_in   = usage_data.get("total_input_tokens", 0)
        total_out  = usage_data.get("total_output_tokens", 0)
        total_tok  = usage_data.get("total_tokens", 0)
        cost_usd   = usage_data.get("estimated_cost_usd", 0.0)
        per_model  = usage_data.get("per_model", {})
        rl_info    = usage_data.get("rate_limit_info", {})

        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Input tokens",  f"{total_in:,}")
        u2.metric("Output tokens", f"{total_out:,}")
        u3.metric("Total tokens",  f"{total_tok:,}")
        u4.metric("Est. cost",     f"${cost_usd:.4f}")

        if per_model:
            st.markdown("**Per-model breakdown:**")
            for mdl, stats in per_model.items():
                st.caption(
                    f"`{mdl}` — {stats.get('requests', 0)} requests | "
                    f"in: {stats.get('input_tokens', 0):,} | "
                    f"out: {stats.get('output_tokens', 0):,} | "
                    f"cost: ${stats.get('cost_usd', 0):.4f}"
                )

        # Rate-limit progress bars
        if rl_info:
            st.markdown("**Rate-limit status (last observed):**")
            limit_req = rl_info.get("limit_requests")
            rem_req   = rl_info.get("remaining_requests")
            limit_tok = rl_info.get("limit_tokens")
            rem_tok   = rl_info.get("remaining_tokens")

            if limit_req and limit_req > 0 and rem_req is not None:
                used_req_frac = 1.0 - (rem_req / limit_req)
                used_pct      = int(used_req_frac * 100)
                color         = "green" if used_pct < 50 else ("orange" if used_pct < 80 else "red")
                st.markdown(
                    f"Requests/min: {limit_req - rem_req}/{limit_req} used "
                    f"(:{color}[{used_pct}%])"
                )
                st.progress(min(1.0, used_req_frac))
                if used_pct >= 80:
                    st.warning(
                        f"Approaching Groq RPM limit — {used_pct}% used. "
                        "Slow down or wait for reset.",
                        icon="⚠️",
                    )

            if limit_tok and limit_tok > 0 and rem_tok is not None:
                used_tok_frac = 1.0 - (rem_tok / limit_tok)
                used_pct      = int(used_tok_frac * 100)
                color         = "green" if used_pct < 50 else ("orange" if used_pct < 80 else "red")
                st.markdown(
                    f"Tokens/min: {limit_tok - rem_tok:,}/{limit_tok:,} used "
                    f"(:{color}[{used_pct}%])"
                )
                st.progress(min(1.0, used_tok_frac))
                if used_pct >= 80:
                    st.warning(
                        f"Approaching Groq TPM limit — {used_pct}% used.",
                        icon="⚠️",
                    )
    else:
        st.caption("Click 'Refresh' to load usage data (requires API to be running).")


# ---------------------------------------------------------------------------
# Tab 6: Eval Dashboard
# ---------------------------------------------------------------------------

LEGACY_EVAL_NOTE = (
    "Not Phase-2 evidence. These panels query the running API for live RAGAS scores, feedback counts and an "
    "ad-hoc retrieval check on an auto-generated golden set. They are unvalidated measurements, separate from "
    "the accepted Phase-2 results above, and are not to be cited as evidence. RAGAS retirement is proposed "
    "(W9 decisions) and awaits a governed decision; until then the panels are operator-only, and nothing in "
    "them runs until its button is pressed."
)


def _legacy_diagnostics_unlocked() -> bool:
    """Operator-only (owner ruling): an operator key is configured and was entered in this session. The API
    enforces the same key on /eval/* (mao/api/routes/evaluation.py); this only decides what the page offers."""
    return operator_pages_enabled() and bool(st.session_state.get("_operator_unlocked"))


def _legacy_eval_headers() -> dict[str, str]:
    """The operator key for /eval/*, sent only from a session the operator has unlocked."""
    if not _legacy_diagnostics_unlocked():
        return {}
    from mao.api.operator_access import OPERATOR_KEY_HEADER

    return {OPERATOR_KEY_HEADER: os.getenv(OPERATOR_KEY_ENV, "").strip()}


def _render_eval_tab() -> None:
    """Render the Eval & Observability tab: the accepted Phase-2 evaluation sections, read only from the
    verified bundle (no API, model or database call), then the legacy live diagnostics, operator-only."""
    if on_public_space():
        st.markdown(f"## {public_page.RESULTS_TAB_LABEL}")
        st.warning(EMERGENCY_NOTICE)
        render_public_evals(public_page.VERSION, public_page.EVALS_SCOPE)  # one screen, the rest folded (S9)
        st.caption(_disclaimer())
    else:
        st.markdown("## Evaluation & Observability")
        st.caption(public_page.EVALS_SCOPE)
        render_evals()

    if on_public_space() and not _legacy_diagnostics_unlocked():
        return  # nothing here for a visitor
    st.divider()
    st.markdown("## Legacy live diagnostics")
    st.caption(LEGACY_EVAL_NOTE)
    if not _legacy_diagnostics_unlocked():
        st.caption("Operator-only. They are not available to public users.")
        return
    if st.toggle("Show legacy live diagnostics", value=False, key="_legacy_live_diagnostics"):
        st.warning("Legacy, unvalidated live diagnostics: not Phase-2 evidence. Any judgement a panel prints "
                   "below (for example \"good retrieval quality\") is the legacy panel's own heuristic.")
        _render_legacy_ragas()
        _render_retrieval_metrics_section()


def _render_legacy_ragas() -> None:
    """Live RAGAS/feedback read-out from the API (legacy; see LEGACY_EVAL_NOTE)."""
    if st.button("🔄 Refresh RAGAS scores", type="secondary"):
        data = _fetch_eval_dashboard()
        if "error" in data:
            st.error(f"Dashboard unavailable: {data['error']}")
        else:
            metrics = data.get("metrics", [])
            feedback = data.get("feedback", {})

            # Feedback summary
            thumbs_up = int(feedback.get("True", 0))
            thumbs_down = int(feedback.get("False", 0))
            total = thumbs_up + thumbs_down
            satisfaction = f"{thumbs_up / total * 100:.0f}%" if total else "—"

            fcol1, fcol2, fcol3 = st.columns(3)
            fcol1.metric("👍 Helpful", thumbs_up)
            fcol2.metric("👎 Not helpful", thumbs_down)
            fcol3.metric("Satisfaction", satisfaction)

            st.divider()

            if not metrics:
                st.info("No RAGAS metrics yet. Send some queries to populate.")
            else:
                import pandas as pd
                df = pd.DataFrame(metrics)
                cols = [c for c in [
                    "faithfulness", "answer_relevancy", "context_precision", "context_recall",
                    "coherence", "fluency", "helpfulness", "perplexity_proxy", "judge_safety",
                ] if c in df.columns]

                # Score averages
                if cols:
                    st.markdown("**Score averages (all time):**")
                    avg_cols = st.columns(len(cols))
                    for i, col in enumerate(cols):
                        avg = df[col].dropna().mean()
                        delta = "⚠️ hallucination risk" if col == "faithfulness" and avg < 0.7 else None
                        avg_cols[i].metric(col, f"{avg:.3f}", delta=delta, delta_color="inverse")

                st.markdown("**Last 20 turns:**")
                st.dataframe(df[cols].tail(20), use_container_width=True)


# ---------------------------------------------------------------------------
# Retrieval metrics helpers
# ---------------------------------------------------------------------------

def _fetch_retrieval_metrics(k: int = 5, regenerate: bool = False, samples: int = 50) -> dict:
    params = {"k": k, "regenerate": str(regenerate).lower(), "samples": samples}
    try:
        resp = requests.get(f"{API_URL}/eval/retrieval", params=params, headers=_legacy_eval_headers(),
                            timeout=300)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def _render_retrieval_metrics_section() -> None:
    """Retrieval quality section inside the Eval tab: MRR, P@K, R@K, F1@K."""
    st.divider()
    st.markdown("### Retrieval Quality Metrics")
    st.caption(
        "MRR and P/R/F1@K measure how well the retriever ranks relevant chunks. "
        "Requires a golden dataset (auto-generated via Groq on first run, ~2 min)."
    )

    col_k, col_s, col_btn, col_regen = st.columns([1, 1, 1, 1])
    with col_k:
        k_val = st.selectbox("K cutoff", [3, 5, 10], index=1, key="retrieval_k")
    with col_s:
        samples_val = st.number_input("Golden samples", min_value=10, max_value=200, value=50, step=10, key="retrieval_samples")
    with col_btn:
        st.write("")
        run_eval = st.button("Run Retrieval Eval", type="secondary")
    with col_regen:
        st.write("")
        regen = st.checkbox("Regenerate golden dataset", value=False, key="retrieval_regen")

    if run_eval:
        with st.spinner("Running retrieval evaluation... (may take 1-3 min)"):
            data = _fetch_retrieval_metrics(k=k_val, regenerate=regen, samples=int(samples_val))

        if "error" in data:
            st.error(f"Retrieval eval failed: {data['error']}")
            return

        if data.get("status") == "no_golden_dataset":
            st.warning(data.get("message", "No golden dataset. Check 'Regenerate' and re-run."))
            return

        current = data.get("current", {})
        if current:
            st.markdown(f"**Results — K={current.get('k', k_val)}, {current.get('samples', 0)} queries**")
            m1, m2, m3, m4 = st.columns(4)
            mrr = current.get("mrr", 0)
            m1.metric("MRR", f"{mrr:.3f}", help="Mean Reciprocal Rank — higher is better (max 1.0)")
            m2.metric(f"Precision@{k_val}", f"{current.get('mean_precision_at_k', 0):.3f}",
                      help="Fraction of top-K results that are relevant")
            m3.metric(f"Recall@{k_val}", f"{current.get('mean_recall_at_k', 0):.3f}",
                      help="Fraction of relevant chunks found in top-K")
            m4.metric(f"F1@{k_val}", f"{current.get('mean_f1_at_k', 0):.3f}",
                      help="Harmonic mean of P@K and R@K")

            if mrr < 0.3:
                st.warning("MRR < 0.3 — retriever is not ranking relevant chunks highly. "
                           "Consider rerunning ingestion or tuning the reranker.")
            elif mrr >= 0.7:
                st.success("MRR >= 0.7 — good retrieval quality.")

            st.caption(f"Golden dataset size: {data.get('golden_dataset_size', '?')} samples")

        details = data.get("details", [])
        if details:
            with st.expander(f"Per-query breakdown (first {len(details)})"):
                import pandas as pd
                df = pd.DataFrame(details)[["question", "precision_at_k", "recall_at_k", "f1_at_k", "reciprocal_rank"]]
                df.columns = ["Question", f"P@{k_val}", f"R@{k_val}", f"F1@{k_val}", "RR"]
                st.dataframe(df, use_container_width=True)

        history = data.get("history", [])
        if len(history) > 1:
            with st.expander("Historical eval runs"):
                import pandas as pd
                hdf = pd.DataFrame(history)
                hdf = hdf.rename(columns={
                    "mrr": "MRR",
                    "mean_precision_at_k": "P@K",
                    "mean_recall_at_k": "R@K",
                    "mean_f1_at_k": "F1@K",
                    "n_samples": "Samples",
                    "created_at": "Run at",
                })
                st.dataframe(hdf[["Run at", "k", "Samples", "MRR", "P@K", "R@K", "F1@K"]],
                             use_container_width=True)


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

def _render_clinical_app() -> None:
    st.title("Med MAO")
    st.markdown(public_page.READABLE_CAPTIONS, unsafe_allow_html=True)
    st.caption(public_page.ABOUT if on_public_space() else
               "Multi-Agent Orchestrator — Biomedical AI for Alzheimer's & Stroke Research")

    if on_public_space():
        # Folded, so that the question box is on a phone's first screen; the warnings that must be seen are above the
        # box itself (A33).
        with st.expander(public_page.ABOUT_THIS_DEMO):
            st.caption(public_page.PRIVACY_NOTICE)
            st.caption(public_page.REPORT_PROBLEM)
    else:
        st.caption(public_page.LOCAL_PRIVACY_NOTICE)
        st.caption(public_page.REPORT_PROBLEM)

    tabs = [("Chat", _render_chat_tab), ("Graph Explorer", _render_graph_tab),
            ("Patient Report", _render_report_tab), ("System Health", _render_health_tab),
            ("Eval Dashboard", _render_eval_tab)]
    if on_public_space():
        # A33: a visitor gets the chat and the test results. System Health shows internals and usage figures; graph
        # search was rejected (its result is in Evaluation & Reliability); the report tab waits for PDF uploads (one switch).
        public = {"Chat", "Eval Dashboard"} | ({"Patient Report"} if public_page.REPORT_TAB_ON_PUBLIC_PAGE else set())
        tabs = [(public_page.RESULTS_TAB_LABEL if label == "Eval Dashboard" else label, render)
                for label, render in tabs if label in public]
    tabs += medical_updates.tabs()  # none while it is off (owner, 2026-12-26)
    for tab, (_, render) in zip(st.tabs([label for label, _ in tabs]), tabs, strict=True):
        with tab:
            render()


# ---------------------------------------------------------------------------
# Navigation: the clinical app for everyone; the Evaluation Lab and the Run
# Explorer for operators only (Group-D Join). Request runs carry the doc_ids and
# ranks a clinical question retrieved, which the runs API already keeps behind
# the operator key; this UI must not be the way around it. So the operator pages
# exist only when MAO_OPERATOR_API_KEY is configured, and render only after the
# operator has entered that key in this session.
# ---------------------------------------------------------------------------

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
OPERATOR_KEY_ENV = "MAO_OPERATOR_API_KEY"
OPERATOR_PAGES: tuple[tuple[str, str, str], ...] = (
    ("Evaluation Lab", "evallab/lab_app.py", "evaluation-lab"),
    ("Run Explorer", "run_explorer/run_list.py", "runs"),
    ("Run detail", "run_explorer/run_detail.py", "run-detail"),
)


def operator_pages_enabled() -> bool:
    return bool(os.getenv(OPERATOR_KEY_ENV, "").strip())


def _operator_unlocked() -> bool:
    import hmac

    configured = os.getenv(OPERATOR_KEY_ENV, "").strip()
    if not configured:
        return False
    if st.session_state.get("_operator_unlocked"):
        return True
    presented = st.sidebar.text_input("Operator key", type="password", key="_operator_key")
    if presented and hmac.compare_digest(presented.encode("utf-8"), configured.encode("utf-8")):
        st.session_state["_operator_unlocked"] = True
        return True
    st.info("Operator pages need the operator key.")
    return False


def _operator_page(relative_path: str):
    def page() -> None:
        import runpy

        if _operator_unlocked():
            runpy.run_path(os.path.join(_APP_DIR, relative_path), run_name="__main__")

    page.__name__ = "operator_" + relative_path.replace("/", "_").removesuffix(".py")
    return page


def navigation_spec() -> list[tuple[str, str | None, str | None]]:
    """(title, operator page path, url slug) per page; the clinical app first, operator pages only when enabled."""
    spec: list[tuple[str, str | None, str | None]] = [("Med MAO", None, None)]
    if operator_pages_enabled():
        spec += list(OPERATOR_PAGES)
    return spec


def main() -> None:
    pages = [st.Page(_render_clinical_app, title=title, default=True) if path is None
             else st.Page(_operator_page(path), title=title, url_path=slug)
             for title, path, slug in navigation_spec()]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()

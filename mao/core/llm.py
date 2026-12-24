"""LLM chat helper shared by all agents."""
from __future__ import annotations
import json
import logging
import os
from collections.abc import Callable, Generator
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel
from groq import Groq
from groq.resources.chat.completions import CompletionsWithRawResponse
from mao.core.config import cfg, TOKEN_BUDGET
from mao.core.groq_usage import tracker as _usage_tracker

if TYPE_CHECKING:
    from mao.providers.serving import ServingMetadata

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LangSmith tracing — enabled when LANGSMITH_API_KEY is present in env
# ---------------------------------------------------------------------------

def _configure_langsmith() -> bool:
    api_key = os.getenv("LANGSMITH_API_KEY", "")
    if not api_key:
        return False
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
    os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT", "MAO"))
    os.environ.setdefault("LANGCHAIN_ENDPOINT", os.getenv("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com"))
    return True

_LANGSMITH_ENABLED = _configure_langsmith()

def _traceable(name: str = "", run_type: str = "llm"):
    """Decorator factory: wraps with LangSmith tracing when available, no-op otherwise."""
    def decorator(fn):
        if not _LANGSMITH_ENABLED:
            return fn
        try:
            from langsmith import traceable
            return traceable(name=name or fn.__name__, run_type=run_type)(fn)
        except ImportError:
            return fn
    return decorator

if _LANGSMITH_ENABLED:
    logger.info("LangSmith tracing enabled — project=%s", os.getenv("LANGCHAIN_PROJECT"))


# ---------------------------------------------------------------------------
# Groq singleton — lazy, initialised on first use
# ---------------------------------------------------------------------------

_groq_client: Groq | None = None
_async_groq_client = None   # type: ignore[assignment]  # AsyncGroq | None


def _get_groq_client() -> Groq:
    """Return the shared sync Groq client, initialising it on first call.

    `max_retries=0`: the SDK retries twice by default, underneath `with_groq_retry`, so one call could
    become twelve requests and wait where the request deadline could not see it.
    """
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=cfg.groq_api_key, max_retries=0)
    return _groq_client


def _get_async_groq_client():
    """Return the shared async Groq client, initialising it on first call."""
    global _async_groq_client
    if _async_groq_client is None:
        from groq import AsyncGroq
        _async_groq_client = AsyncGroq(api_key=cfg.groq_api_key, max_retries=0)
    return _async_groq_client


def serving_metadata(source: object, *, requested_model: str, headers: Any = None,
                     usage_reported: bool = True) -> ServingMetadata:
    """Who served a completion or a stream chunk, from the fields the SDK object carries. Never raises.

    A field that is absent or not a `str` counts as unreported, and only allowlisted headers are kept: the
    result is part of a traced return value.
    """
    from mao.providers.serving import ServingMetadata, keep_headers

    def text(holder: object, name: str) -> str:
        value = getattr(holder, name, None)
        return value if isinstance(value, str) else ""

    try:
        created = getattr(source, "created", None)
        return ServingMetadata(
            requested_model=requested_model,
            returned_model=text(source, "model"),
            system_fingerprint=text(source, "system_fingerprint"),
            request_id=text(getattr(source, "x_groq", None), "id") or text(source, "id"),
            headers=keep_headers(headers) if headers is not None else {},
            created_at=datetime.fromtimestamp(created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if type(created) is int else "",
            usage_reported=usage_reported,
        )
    except Exception as exc:  # noqa: BLE001 - describing a call must never fail it
        logger.warning("serving metadata could not be read (non-fatal): %s", type(exc).__name__)
        return ServingMetadata(requested_model=requested_model, usage_reported=usage_reported)


def _create_with_headers(client: Any, **kwargs: Any) -> tuple[Any, Any]:
    """One chat completion and its response headers, or None for the headers when the client has no raw API."""
    completions = client.chat.completions
    raw_api = getattr(completions, "with_raw_response", None)
    if raw_api is None:
        return completions.create(**kwargs), None
    if isinstance(raw_api, CompletionsWithRawResponse):
        # The SDK caches this wrapper on the shared client, bound to the `create` of its first use, so a `create`
        # replaced later (the SDK-seam privacy probes do that) would be silently bypassed. Wrap it afresh.
        raw_api = CompletionsWithRawResponse(completions)
    raw = raw_api.create(**kwargs)
    if not hasattr(raw, "parse"):  # `create` is intercepted below the raw wrapper and returned a completion
        return raw, None
    return raw.parse(), raw.headers


def chat_with_usage(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    model: str | None = None,
) -> tuple[str, int, int, bool]:
    """Call Groq chat. Returns (content, input_tokens, output_tokens, truncated).

    `chat_with_serving` without the serving metadata, and with no trace span of
    its own: the span is made there.
    """
    return chat_with_serving(
        messages, temperature=temperature, max_tokens=max_tokens, model=model
    )[:4]


@_traceable(name="groq_chat", run_type="llm")
def chat_with_serving(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    model: str | None = None,
) -> tuple[str, int, int, bool, ServingMetadata]:
    """Call Groq chat. Returns (content, input_tokens, output_tokens, truncated, serving).

    `chat()` discarded the usage the API already returns, so every
    `Completion` the gateway built reported zero tokens and zero cost, and the
    trace fields that exist to record what a request cost were structurally
    empty. The counts are free — they arrive on the same response.

    `truncated` is `finish_reason == "length"`. Only `message.content` is read,
    and on a reasoning model the analysis channel is billed to the same ceiling,
    so an under-budgeted call returns HTTP 200 with an empty string. Without
    this flag that is indistinguishable from a model that chose to say nothing —
    which is exactly how Wave 6 blocker 3 stayed invisible.
    """
    from mao.core.retry import with_groq_retry
    try:
        client = _get_groq_client()
        resp, headers = with_groq_retry(lambda: _create_with_headers(
            client,
            model=model or cfg.groq_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        ))
        usage = resp.usage
        input_tokens = output_tokens = 0
        if usage:
            input_tokens = usage.prompt_tokens or 0
            output_tokens = usage.completion_tokens or 0
            _usage_tracker.record(
                model=model or cfg.groq_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        choice = resp.choices[0]
        return (
            choice.message.content or "",
            input_tokens,
            output_tokens,
            choice.finish_reason == "length",
            serving_metadata(
                resp, requested_model=model or cfg.groq_model, headers=headers,
                # The zeros above stay the caller's answer; a record must not present them as measured.
                usage_reported=bool(usage) and None not in (usage.prompt_tokens, usage.completion_tokens),
            ),
        )
        # OLLAMA: resp = ollama.chat(
        # OLLAMA:     model=model or cfg.groq_model,
        # OLLAMA:     messages=messages,
        # OLLAMA:     options={"temperature": temperature, "num_predict": max_tokens},
        # OLLAMA: )
        # OLLAMA: return resp["message"]["content"] or ""
    except Exception as exc:
        logger.error("Groq LLM call failed: %s", exc)
        raise


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """Call Groq chat. Returns content string.

    Kept for the non-agent callers (health probe, ingestion helpers). Agents go
    through `mao.providers.gateway`, which needs the usage counts.
    """
    text, _, _, _ = chat_with_usage(
        messages, temperature=temperature, max_tokens=max_tokens, model=model
    )
    return text


async def achat(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """Async Groq chat — reuses a shared AsyncGroq client (connection pooling via httpx)."""
    _model = model or cfg.groq_model
    try:
        client = _get_async_groq_client()
        resp = await client.chat.completions.create(
            model=_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage = resp.usage
        if usage:
            _usage_tracker.record(
                model=_model,
                input_tokens=usage.prompt_tokens or 0,
                output_tokens=usage.completion_tokens or 0,
            )
        return resp.choices[0].message.content or ""
    except Exception as exc:
        logger.error("Async Groq LLM call failed: %s", exc)
        raise


def chat_stream(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    on_first_chunk: Callable[[Any], None] | None = None,
) -> Generator[str, None, None]:
    """Streaming version — yields token strings one at a time.

    Uses Groq's stream=True API. Each yielded value is a non-empty delta
    string. Callers should iterate and buffer as needed. `on_first_chunk` is
    called once, with the SDK's first chunk, before anything is yielded.
    """
    client = _get_groq_client()
    stream = client.chat.completions.create(
        model=model or cfg.groq_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if on_first_chunk is not None:
            on_first_chunk(chunk)
            on_first_chunk = None
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def chat_structured(
    messages: list[dict],
    schema: type[T],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> T:
    """Call Groq with JSON mode and validate response against a Pydantic model.

    Uses response_format={"type": "json_object"} — Groq enforces valid JSON output.
    Parses and validates against the provided Pydantic schema.
    Falls back to schema.model_validate({}) on parse failure.
    """
    from mao.core.retry import with_groq_retry

    try:
        client = _get_groq_client()
        resp = with_groq_retry(lambda: client.chat.completions.create(
            model=model or cfg.groq_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        ))
        usage = resp.usage
        if usage:
            _usage_tracker.record(
                model=model or cfg.groq_model,
                input_tokens=usage.prompt_tokens or 0,
                output_tokens=usage.completion_tokens or 0,
            )
        raw = resp.choices[0].message.content or "{}"
        return schema.model_validate(json.loads(raw))
    except Exception as exc:
        logger.warning("chat_structured parse/validate failed (%s); returning empty model", exc)
        try:
            return schema.model_validate({})
        except Exception:
            raise exc from None


def chat_with_budget(
    model: str,
    system: str,
    user_message: str,
    chunks: list[str],
    web: list[str],
    history: list[str],
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> str:
    """Call LLM after truncating context to stay within TOKEN_BUDGET."""
    from mao.core.token_counter import truncate_to_budget

    budgeted = truncate_to_budget(chunks=chunks, web=web, history=history, budget=TOKEN_BUDGET)

    context_parts = ["RETRIEVED CONTEXT:"] + budgeted["chunks"]
    if budgeted["web"]:
        context_parts += ["WEB RESULTS:"] + budgeted["web"]
    if budgeted["history"]:
        context_parts += ["CONVERSATION HISTORY:"] + budgeted["history"]

    full_user = "\n".join(context_parts) + "\n\nQUESTION: " + user_message

    from mao.core.retry import with_groq_retry
    client = _get_groq_client()
    resp = with_groq_retry(lambda: client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": full_user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,  # OLLAMA: was num_predict inside options={}
    ))
    usage = resp.usage
    if usage:
        _usage_tracker.record(
            model=model,
            input_tokens=usage.prompt_tokens or 0,
            output_tokens=usage.completion_tokens or 0,
        )
    return (resp.choices[0].message.content or "").strip()
    # OLLAMA: resp = ollama.chat(
    # OLLAMA:     model=model,
    # OLLAMA:     messages=[
    # OLLAMA:         {"role": "system", "content": system},
    # OLLAMA:         {"role": "user", "content": full_user},
    # OLLAMA:     ],
    # OLLAMA:     options={"temperature": temperature, "num_predict": max_tokens},
    # OLLAMA: )
    # OLLAMA: return resp["message"]["content"].strip()

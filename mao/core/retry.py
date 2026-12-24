"""Provider retry policy.

The rate-limit path is the interesting one. The safety chain makes several
SAFETY_JUDGE calls per clinical request, so 429s are an ordinary operating
condition here rather than an exotic failure — and every one that is not
recovered becomes a withheld clinical answer, because the council fails closed
on a member that cannot reply.

The provider raises two different things under one status code, and they need
opposite handling:

  - a BURST limit (tokens per minute) clears in seconds. The previous policy
    backed off 1s, 2s, 4s, 8s and gave up; honouring the provider's stated wait
    instead turns a spurious refusal into a slower, correct answer, which for
    clinical decision support is the right trade.

  - a QUOTA exhaustion (tokens per day) does not clear in any useful time.
    Observed live: "tokens per day (TPD): Limit 200000, Used 199967 ... try
    again in 11m5.712s". Holding a clinical request open for eleven minutes
    helps nobody.

The provider states the wait in a `retry-after` header and again in the error
text, so the two are told apart by how long it asks for. Waits within the cap
are honoured; waits beyond it fail fast and surface as unavailability — which
the pipeline now reports honestly rather than as a patient-safety finding.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Callable, TypeVar

import groq

from mao.core.deadline import remaining_seconds

T = TypeVar("T")
logger = logging.getLogger(__name__)

# Longest we will hold a request open waiting for a rate-limit window. Must
# exceed the provider's per-minute bucket, or a burst limit can never be cleared
# — which was the whole defect.
MAX_RATE_LIMIT_WAIT_SECONDS = 75.0

# "Please try again in 12m22.176s", "try again in 8.5s"
_WAIT_RE = re.compile(
    r"try again in\s+(?:(?P<minutes>\d+)m)?(?P<seconds>[\d.]+)s", re.IGNORECASE
)


def _is_rate_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return "rate_limit" in text or "rate limit" in text or "429" in text


def _retry_after_seconds(exc: Exception) -> float | None:
    """How long the provider asked us to wait, or None if it did not say.

    The header is authoritative; the message is the fallback, because not every
    error path populates headers and the wait is stated in both.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass

    match = _WAIT_RE.search(str(exc))
    if match:
        minutes = float(match.group("minutes") or 0)
        return minutes * 60 + float(match.group("seconds"))
    return None


class DeadlineExceeded(Exception):
    """The request's time budget cannot absorb another rate-limit wait."""


# Waits before repeating a call the provider dropped (connection error, 408, 5xx). The SDK used to
# repeat these itself; its own retries are off (`mao.core.llm`), so they are repeated here instead.
TRANSIENT_WAITS: tuple[float, ...] = (0.5, 1.0)


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, groq.APITimeoutError):
        return False  # it has already cost the client's whole timeout
    if isinstance(exc, groq.APIConnectionError):
        return True
    return isinstance(exc, groq.APIStatusError) and (exc.status_code == 408 or exc.status_code >= 500)


def _through_blips(fn: Callable[[], T]) -> T:
    """Call `fn`, repeating a dropped call after each of `TRANSIENT_WAITS`, within the request's budget."""
    for wait in TRANSIENT_WAITS:
        try:
            return fn()
        except Exception as exc:
            left = remaining_seconds()
            if not _is_transient(exc) or (left is not None and wait >= left):
                raise
            logger.warning("Provider call dropped (%s), repeating in %.1fs", type(exc).__name__, wait)
            time.sleep(wait)
    return fn()


def with_groq_retry(fn: Callable[[], T], max_retries: int = 4, base_delay: float = 1.0) -> T:
    """Call `fn`, waiting out transient rate limits within the request's budget.

    Only rate limits, and dropped calls (`_through_blips`), are retried. Everything
    else raises immediately: a wrong model id or a malformed request will not
    become correct by being repeated.

    Two bounds, both added in Wave 9:

    - no wait after the FINAL attempt. This used to sleep on every failure and
      then raise, so up to `MAX_RATE_LIMIT_WAIT_SECONDS` was spent buying an
      attempt that never happened.
    - no wait past the request deadline, when one is set. See
      `mao/core/deadline.py`; without it a single clinical request could hold an
      executor thread for roughly half an hour across its seven sequential
      gateway calls.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return _through_blips(fn)
        except Exception as e:
            last_exc = e
            if not _is_rate_limit(e):
                raise

            stated = _retry_after_seconds(e)
            if stated is not None and stated > MAX_RATE_LIMIT_WAIT_SECONDS:
                # A quota exhaustion, not a burst. Waiting will not help within
                # any reasonable request lifetime.
                logger.error(
                    "Provider asked for %.0fs, beyond the %.0fs cap — not waiting",
                    stated, MAX_RATE_LIMIT_WAIT_SECONDS,
                )
                raise

            # The last attempt has already been made; sleeping now waits for a
            # retry that will not happen.
            if attempt == max_retries - 1:
                break

            # Honour the stated wait; fall back to exponential backoff when the
            # provider did not say. Add a small margin so we return just after
            # the window opens rather than just before it.
            delay = (
                min(stated + 1.0, MAX_RATE_LIMIT_WAIT_SECONDS)
                if stated is not None
                else base_delay * (2 ** attempt)
            )

            left = remaining_seconds()
            if left is not None and delay >= left:
                # Sleeping would run the request past its own budget, and the
                # attempt after it could not complete anyway. Surface it as
                # unavailability, which the pipeline reports honestly.
                logger.warning(
                    "Rate-limit wait of %.1fs exceeds the %.1fs left in the "
                    "request budget — not waiting",
                    delay, left,
                )
                raise DeadlineExceeded(
                    f"rate-limit wait of {delay:.1f}s exceeds the {left:.1f}s "
                    "remaining in the request budget"
                ) from e

            logger.warning(
                "Provider rate limit, waiting %.1fs (attempt %d/%d, stated=%s)",
                delay, attempt + 1, max_retries, stated,
            )
            time.sleep(delay)
    raise last_exc  # type: ignore[misc]

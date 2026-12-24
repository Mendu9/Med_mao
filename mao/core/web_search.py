"""
mao/core/web_search.py
----------------------
Resilient web search with provider fallback chain.

Priority order:
  1. Brave Search API  (if BRAVE_API_KEY env var set — free tier: 2000 queries/month)
  2. SerpAPI           (if SERPAPI_KEY env var set — free tier: 100 queries/month)
  3. DuckDuckGo        via duckduckgo-search library (rate-limited, but free fallback)
  4. Empty results     (graceful degradation)

The caller never sees an exception — failures log a warning and return [].

Return format (all providers normalised to this):
    [{"title": str, "href": str, "body": str}, ...]

Integration points:
  - mao/agents/clinical_agent.py  _web_search_clinical()
  - mao/agents/tool_agent.py      _web_search()
"""

from __future__ import annotations

import logging
import os
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _brave_search(query: str, num_results: int) -> list[dict[str, str]]:
    """Brave Search API — https://api.search.brave.com"""
    api_key = os.environ.get("BRAVE_API_KEY", "")
    if not api_key:
        raise ValueError("BRAVE_API_KEY not set")

    import httpx

    resp = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": min(num_results, 10)},
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    results: list[dict[str, str]] = []
    for item in data.get("web", {}).get("results", []):
        results.append({
            "title": item.get("title", ""),
            "href":  item.get("url", ""),
            "body":  item.get("description", ""),
        })
    return results


def _serpapi_search(query: str, num_results: int) -> list[dict[str, str]]:
    """SerpAPI (Google backend) — https://serpapi.com"""
    api_key = os.environ.get("SERPAPI_KEY", "")
    if not api_key:
        raise ValueError("SERPAPI_KEY not set")

    import httpx

    resp = httpx.get(
        "https://serpapi.com/search",
        params={
            "q":       query,
            "num":     min(num_results, 10),
            "api_key": api_key,
            "engine":  "google",
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    results: list[dict[str, str]] = []
    for item in data.get("organic_results", []):
        results.append({
            "title": item.get("title", ""),
            "href":  item.get("link", ""),
            "body":  item.get("snippet", ""),
        })
    return results


def _ddg_search(query: str, num_results: int) -> list[dict[str, str]]:
    """DuckDuckGo — tries the new 'ddgs' package first, falls back to 'duckduckgo_search'."""
    DDGS = None
    for module_name in ("ddgs", "duckduckgo_search"):
        try:
            import importlib
            mod = importlib.import_module(module_name)
            DDGS = mod.DDGS
            break
        except (ImportError, AttributeError):
            continue
    if DDGS is None:
        raise ImportError(
            "Neither 'ddgs' nor 'duckduckgo-search' is installed. "
            "Run: pip install ddgs"
        )
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=num_results))
    return results  # already has title/href/body keys


#: The only sites a web result may come from (owner, P04G): public-health bodies and journals. A domain
#: covers its subdomains. Short on purpose; add to it by review.
TRUSTED_SITES = (
    "nih.gov", "cdc.gov", "fda.gov", "ahrq.gov", "who.int", "nhs.uk", "nice.org.uk", "ema.europa.eu",
    "cochrane.org", "cochranelibrary.com", "uspreventiveservicestaskforce.org",
    "nejm.org", "thelancet.com", "bmj.com", "jamanetwork.com", "acpjournals.org", "ahajournals.org",
    "neurology.org", "nature.com", "plos.org", "biomedcentral.com",
)


def _is_trusted(href: object) -> bool:
    """Whether a result is an https page of a trusted site. Whole domain labels, never a substring.

    No user name, backslash or port but https's own: with any of them a browser may open another site than the
    one parsed here. The host is compared IDNA-encoded, so a look-alike Unicode name is its xn-- form.
    """
    if not isinstance(href, str):
        return False
    if any(ch.isspace() or not ch.isprintable() or ch == "\\" for ch in href):
        return False
    try:
        parts = urlsplit(href)
        port = parts.port
        host = (parts.hostname or "").encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError):
        return False
    if parts.scheme.lower() != "https" or parts.username is not None or "@" in parts.netloc or port not in (None, 443):
        return False
    return bool(host) and any(host == site or host.endswith(f".{site}") for site in TRUSTED_SITES)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def web_search(query: str, num_results: int = 5) -> list[dict[str, str]]:
    """
    Search the web using the best available provider.

    Tries providers in order: Brave -> SerpAPI -> DuckDuckGo.
    Skips providers whose API key is not configured (ValueError).
    Logs a warning for providers that fail due to network/rate errors.

    Args:
        query:       The search query string.
        num_results: Maximum number of results to return (provider caps may apply).

    Returns:
        List of dicts with keys ``title``, ``href``, ``body``.
        Returns ``[]`` if all providers fail -- never raises.
    """
    # A-4. Authorised at the SINK, not at `_web_search_clinical`: that agent
    # is one caller of this function, and an authorise() there would leave the
    # next caller unguarded - the "missing call site on a second channel" shape
    # this phase exists to end, and the shape history, audio and the ragas
    # client each took in turn.
    #
    # This is also where the run-scoped identifier assertion runs. Without it a
    # de-identification defect that put a patient's name into a retrieval query
    # was refused on its way to the synthesis model and sent to the web-search
    # provider without comment.
    from mao.safety.public_notice import on_public_space

    if on_public_space():
        # The public demo answers from the library only, so a visitor's question never leaves (owner, 2026-12-13).
        return []
    from mao.trust.egress.sinks import authorise_web_search

    authorise_web_search(query)

    import mao.core.web_search as _self
    _providers = [
        ("brave",      _self._brave_search),
        ("serpapi",    _self._serpapi_search),
        ("duckduckgo", _self._ddg_search),
    ]
    for name, fn in _providers:
        try:
            # Ask for more than are wanted: most results are not from a trusted site.
            found = fn(query, max(num_results, 10)) or []
            results = [r for r in found if _is_trusted(r.get("href"))][:num_results]
            if results:
                logger.debug(
                    "web_search: provider=%s results=%d",
                    name,
                    len(results),
                )
                return results
        except ValueError:
            # API key not configured -- skip silently (expected path)
            pass
        except Exception as exc:
            # Not the exception's text: it quotes the URL, which holds the query and the key.
            logger.warning("web_search provider %s failed: %s", name, type(exc).__name__)

    logger.warning("web_search: no provider returned a trusted page")
    return []


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level=_logging.DEBUG)

    hits = web_search("Alzheimer treatment latest research", num_results=3)
    for hit in hits:
        print(f"[{hit['title']}] {hit['href']}")
        print(f"  {hit['body'][:120]}")
        print()

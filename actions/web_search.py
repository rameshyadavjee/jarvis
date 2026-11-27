from ddgs import DDGS
import json
import sys
import threading
import time
from pathlib import Path

# ── DuckDuckGo search / news backend ──────────────────────────────────────────
# DuckDuckGo is now the primary provider for both search and news fetching,
# replacing SerpAPI/Gemini grounding fallbacks.

def _ddg_search(query: str, max_results: int = 6) -> list[dict]:
    """Search using the ddgs library."""
    results = []
    try:
        with DDGS() as ddgs:
            # Using text() for web search
            ddg_results = ddgs.text(query, max_results=max_results)
            for r in ddg_results:
                results.append({
                    "title":   r.get("title", ""),
                    "snippet": r.get("body", ""),
                    "url":     r.get("href", ""),
                })
    except Exception as e:
        print(f"[WebSearch] ⚠️ DDGS web search failed: {e}")
    return results


def _ddg_news(query: str, max_results: int = 8) -> list[dict]:
    """News search using the ddgs library."""
    results = []
    try:
        with DDGS() as ddgs:
            ddg_results = ddgs.news(query, max_results=max_results)
            for r in ddg_results:
                results.append({
                    "title":   r.get("title", ""),
                    "snippet": r.get("body", ""),
                    "url":     r.get("url", ""),
                    "source":  r.get("source", ""),
                })
    except Exception as e:
        print(f"[WebSearch] ⚠️ DDGS news search failed: {e}")
    return results


# ── Formatting helpers ─────────────────────────────────────────────────────────

def _format_search(query: str, results: list[dict]) -> str:
    if not results:
        return f"No results found for: {query}"

    lines = [f"Search results for: {query}\n"]
    for i, r in enumerate(results, 1):
        if r.get("title"):   lines.append(f"{i}. {r['title']}")
        if r.get("snippet"): lines.append(f"   {r['snippet']}")
        if r.get("url"):     lines.append(f"   Source: {r['url']}")
        lines.append("")
    return "\n".join(lines).strip()


def _format_news(query: str, results: list[dict]) -> str:
    if not results:
        return f"No news found for: {query}"

    lines = [f"Latest news: {query}\n"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        if not title:
            continue
        src = f"  [{r['source']}]" if r.get("source") else ""
        lines.append(f"{i}. {title}{src}")
        if r.get("snippet"):
            lines.append(f"   {r['snippet'][:140]}")
        if r.get("url"):
            lines.append(f"   {r['url']}")
        lines.append("")
    return "\n".join(lines).strip()


# ── Modes ──────────────────────────────────────────────────────────────────────

def _search(query: str) -> str:
    """Default search — DuckDuckGo."""
    results = _ddg_search(query)
    return _format_search(query, results)


def _news(query: str) -> str:
    """News fetching — DuckDuckGo."""
    results = _ddg_news(query, max_results=8)
    return _format_news(query, results)


def _research(query: str) -> str:
    """Research mode — provides broad search results from DDG."""
    results = _ddg_search(query, max_results=10)
    return _format_search(query, results)


def _price(query: str) -> str:
    """Price lookup — simple search."""
    results = _ddg_search(f"{query} price", max_results=6)
    return _format_search(query, results)


def _compare(items: list[str], aspect: str) -> str:
    """Side-by-side search."""
    all_results: dict[str, list] = {}
    for item in items:
        all_results[item] = _ddg_search(f"{item} {aspect}", max_results=3)

    lines = [f"Comparison — {aspect.upper()}", "─" * 40]
    for item in items:
        lines.append(f"\n▸ {item}")
        for r in all_results.get(item, [])[:2]:
            if r.get("snippet"):
                lines.append(f"  • {r['snippet']}")
            if r.get("url"):
                lines.append(f"    {r['url']}")
    return "\n".join(lines)


# ── Public entry point ─────────────────────────────────────────────────────────

from core import outcome


def web_search(
    parameters:     dict,
    response=None,
    player=None,
    session_memory=None,
) -> str:
    params = parameters or {}
    query  = params.get("query", "").strip()
    mode   = params.get("mode",  "search").lower().strip()
    items  = params.get("items", [])
    aspect = params.get("aspect", "general").strip() or "general"

    if not query and not items:
        return "Please provide a search query."

    if items and mode not in ("compare",):
        mode = "compare"

    print(f"[WebSearch] 🔍 mode={mode!r}  query={query!r}")

    try:
        if mode == "compare" and items:
            found = _compare(items, aspect)
        elif mode == "news":
            found = _news(query)
        elif mode == "research":
            found = _research(query)
        elif mode == "price":
            found = _price(query)
        else:
            found = _search(query)
    except Exception as e:
        print(f"[WebSearch] ❌ DuckDuckGo search failed: {e}")
        return outcome.failed("web_search", f"the search failed: {e}",
                              query=query or ", ".join(items))

    return outcome.untrusted("web", found)


TOOL = {
    "name": "web_search",
    "description": "Searches the web via DuckDuckGo. Use for ANY question about current facts, events, prices, or topics. Modes: 'search' (default), 'news' (latest headlines on a topic), 'research' (detailed look), 'price' (product cost lookup), 'compare' (side-by-side comparison of items).",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": "Search query or topic"
            },
            "mode": {
                "type": "STRING",
                "description": "search | news | research | price | compare"
            },
            "items": {
                "type": "ARRAY",
                "items": {
                    "type": "STRING"
                },
                "description": "Items to compare (compare mode)"
            },
            "aspect": {
                "type": "STRING",
                "description": "Comparison aspect: price | specs | reviews | features"
            }
        },
        "required": [
            "query"
        ]
    },
    "handler": web_search,
}

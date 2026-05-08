"""
Synchronous MCP client for the Finance MCP server.

Architecture
------------
The MCP server (server.py) runs as a subprocess communicating over stdio.
langchain-mcp-adapters wraps the MCP tools as LangChain BaseTool instances
so agents can call them with the same `.invoke()` / `.ainvoke()` interface
they already use for regular LangChain tools.

Because langchain-mcp-adapters uses async I/O internally, this module
maintains a persistent background event loop in a daemon thread.  All
agent code remains fully synchronous — they call the helper functions
below (e.g. `mcp_get_live_price`) which schedule the async work on the
background loop and block until the result arrives.

Fallback
--------
If the MCP server fails to start (package not installed, subprocess error),
`_init_failed` is set and every helper silently returns `{}`.  Agents then
fall back to their direct yfinance tool calls, so the app keeps working.
"""
import asyncio
import logging
import sys
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_SERVER_PATH = str(Path(__file__).parent / "server.py")

# ---------------------------------------------------------------------------
# Persistent background event loop
# ---------------------------------------------------------------------------

_bg_loop: asyncio.AbstractEventLoop | None = None
_bg_loop_lock = threading.Lock()


def _get_bg_loop() -> asyncio.AbstractEventLoop:
    """Returns (and lazily starts) the shared background event loop."""
    global _bg_loop
    if _bg_loop is None:
        with _bg_loop_lock:
            if _bg_loop is None:
                loop = asyncio.new_event_loop()
                t = threading.Thread(
                    target=loop.run_forever,
                    daemon=True,
                    name="mcp-event-loop",
                )
                t.start()
                _bg_loop = loop
    return _bg_loop


def _run_async(coro, timeout: float = 20.0) -> Any:
    """Submits *coro* to the background loop and blocks until done."""
    future = asyncio.run_coroutine_threadsafe(coro, _get_bg_loop())
    return future.result(timeout=timeout)


# ---------------------------------------------------------------------------
# MCP client singleton
# ---------------------------------------------------------------------------

_client = None
_tools: dict[str, Any] = {}
_client_lock = threading.Lock()
_init_failed = False   # permanently skip retry after first failure


async def _build_tools_async() -> list:
    """
    Connects to the MCP server subprocess and returns LangChain tool objects.
    Uses langchain-mcp-adapters >= 0.1.0 API: client.get_tools() is async,
    no context manager required.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient({
        "finance": {
            "command": sys.executable,
            "args":    [_SERVER_PATH],
            "transport": "stdio",
        }
    })
    return await client.get_tools()


def _ensure_client() -> dict[str, Any]:
    """
    Lazily initialises the MCP tool registry on first call.
    Returns a dict mapping tool_name → LangChain BaseTool.
    Returns {} if initialisation fails (agents fall back to direct tools).
    """
    global _client, _tools, _init_failed
    if _init_failed:
        return {}
    if _client is not None:
        return _tools

    with _client_lock:
        if _client is not None:
            return _tools
        try:
            tool_list = _run_async(_build_tools_async(), timeout=25)
            _tools = {t.name: t for t in tool_list}
            _client = True   # sentinel — marks successful init
            log.info(
                "MCP Finance server ready — tools: %s",
                list(_tools.keys()),
            )
        except Exception as exc:
            log.error(
                "MCP client init failed (%s) — agents will use direct tools",
                exc,
            )
            _init_failed = True

    return _tools


# ---------------------------------------------------------------------------
# Internal dispatcher
# ---------------------------------------------------------------------------

import json as _json


async def _ainvoke(tool, args: dict) -> dict:
    """
    Calls a LangChain MCP-wrapped tool and normalises its return value to dict.

    langchain-mcp-adapters >= 0.1.0 returns a list of content blocks:
        [{"type": "text", "text": "<JSON string>", "id": "..."}]

    We extract the first text block and parse it as JSON.
    """
    raw = await tool.ainvoke(args)
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list) and raw:
        block = raw[0]
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                return _json.loads(block["text"])
            except Exception:
                return {"raw": block["text"]}
    return {}


def _call(tool_name: str, args: dict) -> dict:
    """Looks up *tool_name* in the MCP registry and calls it synchronously."""
    tools = _ensure_client()
    t = tools.get(tool_name)
    if t is None:
        return {}   # tool not found or MCP unavailable — caller falls back
    try:
        return _run_async(_ainvoke(t, args)) or {}
    except Exception as exc:
        log.warning("MCP tool '%s' call failed: %s", tool_name, exc)
        return {}


# ---------------------------------------------------------------------------
# Public sync helpers used by agents
# ---------------------------------------------------------------------------

def mcp_get_live_price(ticker: str) -> dict:
    """
    Returns the latest traded price and daily change via MCP.
    Keys: ticker, name, price, prev_close, change, change_pct, volume, currency.
    Returns {} if MCP is unavailable (agent should fall back to direct tool).
    """
    return _call("get_live_price", {"ticker": ticker})


def mcp_get_stock_quote_extended(ticker: str) -> dict:
    """
    Returns full quote data (52-week range, PE, beta, sector) via MCP.
    Keys: ticker, name, price, change_pct, week_52_high, week_52_low,
          market_cap, volume, pe_ratio, beta, dividend_yield, sector.
    Returns {} if MCP is unavailable.
    """
    return _call("get_stock_quote_extended", {"ticker": ticker})


def mcp_get_exchange_rate(from_currency: str, to_currency: str) -> dict:
    """
    Returns the live exchange rate between two currencies via MCP.
    Keys: from_code, to_code, pair, rate, label, note.
    Returns {} if MCP is unavailable.
    """
    return _call("get_exchange_rate", {
        "from_currency": from_currency,
        "to_currency":   to_currency,
    })


def mcp_convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str,
) -> dict:
    """
    Converts *amount* from one currency to another via MCP.
    Keys: from_code, to_code, pair, rate, amount, converted_amount, label.
    Returns {} if MCP is unavailable.
    """
    return _call("convert_currency", {
        "amount":        amount,
        "from_currency": from_currency,
        "to_currency":   to_currency,
    })


def mcp_get_multiple_prices(tickers: list[str]) -> list[dict]:
    """
    Fetches live prices for a list of tickers via MCP.
    Returns a list of dicts in the same order as *tickers*.
    Entries are {} for any ticker where MCP is unavailable.
    """
    return [mcp_get_live_price(t) for t in tickers]

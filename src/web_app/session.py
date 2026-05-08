"""
Streamlit session state management for the AI Finance Assistant.

All mutable state lives in st.session_state so it persists across reruns
within the same browser session. This module provides typed helpers to
initialise and access that state cleanly.

Portfolio data is also persisted to disk (src/data/portfolio.json) so it
survives browser refreshes and app restarts.
"""
import json
import uuid
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Portfolio persistence
# ---------------------------------------------------------------------------

_PORTFOLIO_FILE = Path(__file__).parents[2] / "src" / "data" / "portfolio.json"


def load_portfolio() -> dict | None:
    """
    Loads saved portfolio from disk.
    Returns a dict with keys 'tickers' and 'holdings', or None if no file exists.
    """
    try:
        if _PORTFOLIO_FILE.exists():
            data = json.loads(_PORTFOLIO_FILE.read_text())
            if data.get("tickers"):
                return data
    except Exception:
        pass
    return None


def save_portfolio(tickers: list[str], holdings: list[dict]) -> None:
    """Persists portfolio tickers and full holdings to disk."""
    try:
        _PORTFOLIO_FILE.write_text(
            json.dumps({"tickers": tickers, "holdings": holdings}, indent=2)
        )
    except Exception:
        pass  # non-fatal — session state still has the data


def clear_portfolio_file() -> None:
    """Removes the persisted portfolio file."""
    try:
        if _PORTFOLIO_FILE.exists():
            _PORTFOLIO_FILE.unlink()
    except Exception:
        pass


# Each message in chat history is stored as a dict with these keys:
#   role       : "user" | "assistant"
#   content    : str — the text of the message
#   agent      : str — which agent produced this response (empty for user)
#   metadata   : dict — structured extras (articles, yearly_breakdown, etc.)

def init_session() -> None:
    """
    Initialises all session state keys on the first page load.
    Safe to call on every rerun — only sets keys that don't exist yet.
    """
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "app" not in st.session_state:
        # Graph is built once and cached in session state so agents
        # share a single LLM instance and MemorySaver across turns.
        st.session_state.app = None   # built lazily on first query

    if "goal_profile" not in st.session_state:
        # Set when the user fills in the retirement form (sidebar)
        st.session_state.goal_profile = None

    if "portfolio_tickers" not in st.session_state:
        # Load from disk on cold start so portfolio survives refreshes/restarts
        saved = load_portfolio()
        st.session_state.portfolio_tickers = saved["tickers"] if saved else None
        st.session_state.portfolio_holdings = saved["holdings"] if saved else None
    elif "portfolio_holdings" not in st.session_state:
        # portfolio_tickers exists (set in this session) but holdings key missing
        st.session_state.portfolio_holdings = None

    if "show_goal_form" not in st.session_state:
        st.session_state.show_goal_form = False

    if "last_agent" not in st.session_state:
        st.session_state.last_agent = None

    if "chat_started" not in st.session_state:
        # Flipped to True the moment the user submits any question (typed or
        # clicked). Controls whether the starter-prompt buttons are shown.
        st.session_state.chat_started = False


def get_app():
    """Returns the compiled LangGraph app, building it on first call."""
    if st.session_state.app is None:
        from src.workflow.graph import build_graph
        app, _ = build_graph()
        st.session_state.app = app
    return st.session_state.app


def add_message(role: str, content: str, agent: str = "", metadata: dict = None) -> None:
    st.session_state.messages.append({
        "role": role,
        "content": content,
        "agent": agent,
        "metadata": metadata or {},
    })


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.last_agent = None
    st.session_state.chat_started = False   # restore starter prompts after clearing


def clear_portfolio() -> None:
    """Clears portfolio from session state and removes the persisted file."""
    st.session_state.portfolio_tickers = None
    st.session_state.portfolio_holdings = None
    clear_portfolio_file()

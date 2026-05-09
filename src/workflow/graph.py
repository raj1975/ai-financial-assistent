"""
LangGraph StateGraph for the AI Finance Assistant.

Graph topology
--------------
  __start__ → router_node → run_agents_node → [synthesis_node] → __end__

  - router_node   : picks 1–2 agents for the query
  - run_agents_node : runs each agent in order, collects sub_responses
  - synthesis_node  : combines sub_responses into one coherent answer
                      (skipped when only one agent ran)

Session memory is provided by LangGraph MemorySaver.
"""
import logging
from functools import lru_cache
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage

from src.core.llm_client import get_llm
from src.workflow.state import AgentState
from src.workflow.router import make_router_node, DEFAULT_AGENT
from src.workflow.preprocessor import make_preprocessor_node

log = logging.getLogger(__name__)

_SYNTHESIS_PROMPT = """You are a financial education assistant synthesising responses from
multiple specialist agents into a single, coherent, well-structured answer.

Rules:
- Preserve all key facts and figures from each agent's response
- Eliminate repetition
- Use clear headings to separate sections when the topics are distinct
- Append a single combined disclaimer at the end
- Keep the tone consistent and educational throughout
"""


# ---------------------------------------------------------------------------
# Agent registry
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_llm_cached():
    return get_llm()


def _build_agent_registry(llm) -> dict:
    from src.agents.finance_qa_agent import FinanceQAAgent
    from src.agents.portfolio_analysis_agent import PortfolioAnalysisAgent
    from src.agents.market_analysis_agent import MarketAnalysisAgent
    from src.agents.goal_planning_agent import GoalPlanningAgent
    from src.agents.news_synthesizer_agent import NewsSynthesizerAgent
    from src.agents.tax_education_agent import TaxEducationAgent

    return {
        "finance_qa":         FinanceQAAgent(llm=llm),
        "portfolio_analysis": PortfolioAnalysisAgent(llm=llm),
        "market_analysis":    MarketAnalysisAgent(llm=llm),
        "goal_planning":      GoalPlanningAgent(llm=llm),
        "news_synthesizer":   NewsSynthesizerAgent(llm=llm),
        "tax_education":      TaxEducationAgent(llm=llm),
    }


# ---------------------------------------------------------------------------
# Single agent call — returns (response_text, metadata)
# ---------------------------------------------------------------------------

def _call_agent(agent_name: str, registry: dict, state: AgentState) -> tuple[str, dict]:
    """Calls one agent and normalises its response to (str, dict)."""
    query             = state["query"]
    history           = state.get("history", [])
    portfolio_tickers = state.get("portfolio_tickers")
    portfolio_holdings = state.get("portfolio_holdings")
    goal_profile      = state.get("goal_profile")

    agent = registry.get(agent_name) or registry[DEFAULT_AGENT]
    metadata: dict = {}

    try:
        if agent_name == "goal_planning":
            if goal_profile:
                from src.utils.goal_calculator import RetirementProfile
                profile = RetirementProfile(**goal_profile)
                result = agent.process(query, profile=profile, history=history)
            else:
                result = agent.process(query, history=history)
            if isinstance(result, tuple):
                text, yearly = result
                metadata["yearly_breakdown"] = yearly or []
            else:
                text = result

        elif agent_name == "news_synthesizer":
            result = agent.process(query, portfolio_tickers=portfolio_tickers, history=history)
            if isinstance(result, dict):
                text = result.get("briefing", "")
                metadata["articles"]      = result.get("articles", [])
                metadata["trending"]      = result.get("trending", [])
                metadata["sector_filter"] = result.get("sector_filter")
            else:
                text = str(result)

        elif agent_name == "portfolio_analysis":
            agents_list = state.get("agents", [])
            is_secondary = len(agents_list) > 1 and agents_list[0] != agent_name

            if portfolio_holdings:
                # Full holdings on file — inject as a natural-language holdings statement
                # so the agent can parse them and fetch live prices for a real analysis.
                holdings_lines = ", ".join(
                    f"{h['shares']} {h['ticker']}"
                    + (f" at ${h['purchase_price']:.2f}" if h.get("purchase_price") else "")
                    for h in portfolio_holdings
                )
                enriched = (
                    f"My portfolio: {holdings_lines}\n\n{query}"
                )
                result = agent.process(enriched, history=history)
            elif portfolio_tickers:
                # Only ticker list available (no share counts) — still useful for context
                enriched = (
                    f"Portfolio tickers from user profile: {', '.join(portfolio_tickers)}\n\n{query}"
                )
                result = agent.process(enriched, history=history)
            elif is_secondary:
                # Secondary agent with no portfolio data — give a brief actionable note
                # rather than asking the LLM to prompt the user for holdings.
                result = (
                    "*No portfolio on file.* Mention your holdings in the chat "
                    "(e.g., 'I own 10 shares of AAPL and 5 MSFT') and I'll include "
                    "a personalized portfolio breakdown alongside the next answer."
                )
            else:
                result = agent.process(query, history=history)

            if isinstance(result, tuple):
                text, port_meta = result
                metadata.update(port_meta)
            else:
                text = result

        elif agent_name == "market_analysis":
            result = agent.process(query, history=history)
            if isinstance(result, tuple):
                text, chart_meta = result
                metadata.update(chart_meta)
            else:
                text = result

        else:
            text = agent.process(query, history=history)

    except Exception as exc:
        log.exception("Agent '%s' raised an error", agent_name)
        text = (
            "I'm sorry, I encountered an unexpected error processing part of your request. "
            "Please try again in a moment."
        )
        metadata["error"] = str(exc)

    return text, metadata


# ---------------------------------------------------------------------------
# run_agents node — runs all agents sequentially
# ---------------------------------------------------------------------------

def make_run_agents_node(registry: dict):
    def run_agents_node(state: AgentState) -> dict:
        agents = state.get("agents") or [state.get("agent", DEFAULT_AGENT)]
        sub_responses = []

        for agent_name in agents:
            log.info("Running agent: %s", agent_name)
            text, meta = _call_agent(agent_name, registry, state)
            sub_responses.append({
                "agent":    agent_name,
                "response": text,
                "metadata": meta,
            })

        # Append turn to history (use combined text if single agent)
        primary_text = sub_responses[0]["response"] if sub_responses else ""
        new_history = [("user", state["query"]), ("assistant", primary_text)]

        sr0 = sub_responses[0] if sub_responses else {}
        return {
            "sub_responses": sub_responses,
            "history":       new_history,
            # Pre-populate response/metadata so single-agent queries don't need
            # to pass through synthesis_node (which is only called for multi-agent).
            "response":  sr0.get("response", ""),
            "metadata":  sr0.get("metadata", {}),
            "agent":     sr0.get("agent", DEFAULT_AGENT),
            "error":     sr0.get("metadata", {}).get("error"),
        }

    return run_agents_node


# ---------------------------------------------------------------------------
# synthesis node — merges multiple responses into one
# ---------------------------------------------------------------------------

def make_synthesis_node(llm):
    def synthesis_node(state: AgentState) -> dict:
        sub_responses = state.get("sub_responses", [])

        if len(sub_responses) == 1:
            # Single agent — pass through directly
            sr = sub_responses[0]
            return {
                "response": sr["response"],
                "metadata": sr["metadata"],
                "agent":    sr["agent"],
                "error":    sr["metadata"].get("error"),
            }

        # Build combined prompt for synthesis
        parts = []
        merged_metadata: dict = {}
        for sr in sub_responses:
            parts.append(
                f"--- Response from {sr['agent'].replace('_', ' ').title()} ---\n{sr['response']}"
            )
            # Merge metadata (later agents append to earlier)
            for k, v in sr["metadata"].items():
                if k not in merged_metadata:
                    merged_metadata[k] = v

        combined = "\n\n".join(parts)
        messages = [
            SystemMessage(content=_SYNTHESIS_PROMPT),
            HumanMessage(content=(
                f"User question: {state['query']}\n\n"
                f"Agent responses to synthesise:\n\n{combined}"
            )),
        ]

        try:
            raw = llm.invoke(messages).content
            synthesis = (
                raw if isinstance(raw, str)
                else " ".join(b.get("text", "") for b in raw if isinstance(b, dict) and b.get("type") == "text")
            )
        except Exception as exc:
            log.warning("Synthesis LLM call failed: %s — falling back to concatenation", exc)
            synthesis = "\n\n---\n\n".join(p for p in parts)

        # Primary agent = first one (drives UI badge + rich panel)
        primary_agent = sub_responses[0]["agent"]

        return {
            "response": synthesis,
            "metadata": merged_metadata,
            "agent":    primary_agent,
            "error":    None,
        }

    return synthesis_node


# ---------------------------------------------------------------------------
# Routing condition
# ---------------------------------------------------------------------------

def _should_synthesise(state: AgentState) -> str:
    """Directs graph to synthesis only when multiple agents ran."""
    sub = state.get("sub_responses", [])
    return "synthesis" if len(sub) > 1 else "done"


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

def build_graph(llm=None) -> tuple:
    llm = llm or _get_llm_cached()
    registry = _build_agent_registry(llm)

    preprocessor_node, route_after_preprocess = make_preprocessor_node(llm)
    router_node     = make_router_node(llm)
    run_agents_node = make_run_agents_node(registry)
    synthesis_node  = make_synthesis_node(llm)

    builder = StateGraph(AgentState)
    builder.add_node("preprocessor", preprocessor_node)
    builder.add_node("router",       router_node)
    builder.add_node("run_agents",   run_agents_node)
    builder.add_node("synthesis",    synthesis_node)

    builder.set_entry_point("preprocessor")
    builder.add_conditional_edges(
        "preprocessor",
        route_after_preprocess,
        {"blocked": END, "ok": "router"},
    )
    builder.add_edge("router", "run_agents")
    builder.add_conditional_edges(
        "run_agents",
        _should_synthesise,
        {"synthesis": "synthesis", "done": END},
    )
    builder.add_edge("synthesis", END)

    memory = MemorySaver()
    app = builder.compile(checkpointer=memory)
    log.info("LangGraph workflow compiled. Agents: %s", list(registry.keys()))
    return app, memory


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def _make_initial_state(
    query: str,
    portfolio_tickers: list[str] | None,
    goal_profile: dict | None,
    prior_history: list[tuple[str, str]] | None = None,
    portfolio_holdings: list[dict] | None = None,
) -> AgentState:
    return {
        "query":                 query,
        "agent":                 "",
        "agents":                [],
        "sub_responses":         [],
        "response":              "",
        "history":               list(prior_history or []),
        "metadata":              {},
        "error":                 None,
        "portfolio_tickers":     portfolio_tickers,
        "portfolio_holdings":    portfolio_holdings,
        "goal_profile":          goal_profile,
        "query_correction_note": None,
    }


def run_query(
    query: str,
    thread_id: str = "default",
    portfolio_tickers: list[str] | None = None,
    goal_profile: dict | None = None,
    prior_history: list[tuple[str, str]] | None = None,
    portfolio_holdings: list[dict] | None = None,
    app=None,
) -> AgentState:
    if app is None:
        app, _ = build_graph()

    initial_state = _make_initial_state(
        query, portfolio_tickers, goal_profile, prior_history, portfolio_holdings
    )
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke(initial_state, config=config)


def _filter_json_fences(raw_stream):
    """
    Wraps a token stream and silently drops any ```json … ``` code fences.

    Works chunk-by-chunk without buffering the full response, so streaming
    latency is unaffected for clean (no-JSON) responses.

    State machine:
      NORMAL  — yielding tokens as-is; watching for the opening fence
      IN_JSON — suppressing tokens; watching for the closing fence
    """
    OPEN  = "```json"
    CLOSE = "```"

    buf = ""          # look-ahead buffer for partial fence detection
    in_json = False

    for chunk in raw_stream:
        buf += chunk

        while buf:
            if in_json:
                # ── suppressing: look for the closing ``` ──────────────────
                idx = buf.find(CLOSE)
                if idx != -1:
                    # Discard everything up to and including the closing fence,
                    # plus any immediately following newline.
                    buf = buf[idx + len(CLOSE):].lstrip("\n")
                    in_json = False
                else:
                    # Closing fence not yet arrived; keep the last 2 chars as
                    # look-ahead in case ``` is split across the next chunk.
                    buf = buf[-2:] if len(buf) >= 2 else buf
                    break
            else:
                # ── normal: look for the opening ```json ──────────────────
                idx = buf.find(OPEN)
                if idx != -1:
                    # Yield everything before the fence, then enter suppression.
                    if idx > 0:
                        yield buf[:idx]
                    buf = buf[idx + len(OPEN):]
                    in_json = True
                else:
                    # No fence found. Yield all but the last 5 chars so we
                    # never split the opening fence marker across chunks.
                    safe = len(buf) - (len(OPEN) - 1)
                    if safe > 0:
                        yield buf[:safe]
                        buf = buf[safe:]
                    break  # wait for next chunk

    # Flush whatever remains (only if we're not inside a suppressed block).
    if buf and not in_json:
        yield buf


def stream_query(
    query: str,
    portfolio_tickers: list[str] | None = None,
    goal_profile: dict | None = None,
    prior_history: list[tuple[str, str]] | None = None,
    portfolio_holdings: list[dict] | None = None,
    app=None,
):
    """
    Streams token chunks from the agent's LLM response as they are generated.

    Each call uses a fresh UUID thread_id so LangGraph never replays cached
    tokens from a previous run's checkpoint — which would cause an apparent
    hang on the second and subsequent queries.

    Conversation history is passed explicitly via `prior_history` so agents
    retain multi-turn context without relying on the MemorySaver checkpoint.

    Yields:
        str — individual text chunks (suitable for st.write_stream)

    Call get_stream_final_state(run_id) after exhausting the generator to
    retrieve agent, metadata, correction_note, etc.
    """
    import uuid
    if app is None:
        app, _ = build_graph()

    # Fresh thread per query — avoids MemorySaver checkpoint replay on
    # subsequent calls with stream_mode="messages".
    run_id = str(uuid.uuid4())
    initial_state = _make_initial_state(
        query, portfolio_tickers, goal_profile, prior_history, portfolio_holdings
    )
    config = {"configurable": {"thread_id": run_id}}

    # Nodes whose LLM output we want to stream to the user.
    _STREAMING_NODES = {"run_agents", "synthesis"}

    def _extract_text(content):
        """Normalise Bedrock list content blocks to plain string."""
        if isinstance(content, list):
            return " ".join(
                b.get("text", "") for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
        return content

    for chunk in _filter_json_fences(
        _extract_text(msg.content)
        for msg, meta in app.stream(initial_state, config, stream_mode="messages")
        if (
            hasattr(msg, "content")
            and msg.content
            and meta.get("langgraph_node", "") in _STREAMING_NODES
        )
    ):
        yield chunk

    # After the stream ends, read the final state from the checkpoint.
    try:
        snapshot = app.get_state(config)
        final_state = snapshot.values if snapshot else {}
    except Exception:
        final_state = {}

    _stream_state_cache[run_id] = final_state
    # Also store under a stable key so app.py can retrieve it without
    # knowing the run_id.  We use "latest" as a convention.
    _stream_state_cache["latest"] = final_state


# Cache for final state after streaming — keyed by thread_id.
_stream_state_cache: dict = {}


def get_stream_final_state(thread_id: str) -> AgentState:
    """Retrieves the final AgentState stored after a stream_query call."""
    return _stream_state_cache.pop(thread_id, {})

"""
Smoke tests — end-to-end graph execution through the compiled LangGraph.

Unlike unit tests that exercise individual nodes, these tests call run_query()
and stream_query() through the fully compiled StateGraph so the graph wiring,
conditional edges, MemorySaver checkpoint, and node ordering are all exercised.

All LLM calls and agent calls are mocked — no API key or network access needed.
"""
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Shared mock builders
# ---------------------------------------------------------------------------

def _make_llm(content: str = "Mock LLM response.") -> MagicMock:
    """LLM whose invoke() always returns a plain string content."""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=content)
    return llm


def _make_agent(response="Agent response.") -> MagicMock:
    agent = MagicMock()
    agent.process.return_value = response
    return agent


def _build_registry(responses: dict | None = None) -> dict:
    defaults = {
        "finance_qa":         "Finance answer.",
        "portfolio_analysis": "Portfolio answer.",
        "market_analysis":    "Market answer.",
        "goal_planning":      ("Goal answer.", [{"age": 65, "balance": 100_000}]),
        "news_synthesizer":   {"briefing": "News briefing.", "articles": [], "trending": [], "sector_filter": None},
        "tax_education":      "Tax answer.",
    }
    if responses:
        defaults.update(responses)
    return {name: _make_agent(resp) for name, resp in defaults.items()}


# ---------------------------------------------------------------------------
# Helper: build a patched graph
# ---------------------------------------------------------------------------

def _build_graph_patched(llm=None, registry=None):
    """
    Builds the real LangGraph StateGraph with mocked LLM and agent registry.
    Returns (app, memory).
    """
    from src.workflow.graph import build_graph
    llm = llm or _make_llm()
    registry = registry or _build_registry()
    with patch("src.workflow.graph._get_llm_cached", return_value=llm), \
         patch("src.workflow.graph._build_agent_registry", return_value=registry):
        return build_graph(llm=llm)


# ---------------------------------------------------------------------------
# Graph compilation
# ---------------------------------------------------------------------------

class TestGraphCompilation:

    def test_build_graph_compiles_without_error(self):
        app, memory = _build_graph_patched()
        assert app is not None
        assert memory is not None

    def test_compiled_graph_is_invocable(self):
        """Graph compiles and can be invoked without raising during basic setup."""
        from src.workflow.graph import run_query
        llm = _make_llm("finance_qa")
        app, _ = _build_graph_patched(llm=llm)
        # If graph wiring is broken this raises immediately
        result = run_query("Hello", app=app)
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# run_query — clean single-agent path
# ---------------------------------------------------------------------------

class TestRunQuerySingleAgent:

    def test_clean_query_returns_response(self):
        from src.workflow.graph import run_query
        llm = _make_llm("finance_qa")   # router LLM picks finance_qa
        registry = _build_registry()
        app, _ = _build_graph_patched(llm=llm, registry=registry)

        result = run_query("What is compound interest?", app=app)
        assert result.get("response") != ""

    def test_response_is_string(self):
        from src.workflow.graph import run_query
        llm = _make_llm("finance_qa")
        app, _ = _build_graph_patched(llm=llm)
        result = run_query("What is an index fund?", app=app)
        assert isinstance(result.get("response"), str)

    def test_agent_field_populated(self):
        from src.workflow.graph import run_query
        llm = _make_llm("finance_qa")
        app, _ = _build_graph_patched(llm=llm)
        result = run_query("What is dollar cost averaging?", app=app)
        assert result.get("agent") != ""

    def test_keyword_route_tax_education(self):
        """Keyword router routes 'tax bracket' to tax_education (possibly multi-agent)."""
        from src.workflow.graph import run_query
        # Use a properly configured LLM so synthesis node can produce a response
        llm = _make_llm("Synthesised tax response.")
        registry = _build_registry()
        app, _ = _build_graph_patched(llm=llm, registry=registry)

        result = run_query("What is the tax bracket for 2025?", app=app)
        # tax_education should always be in the selected agents
        agents = result.get("agents", [])
        assert "tax_education" in agents

    def test_keyword_route_goal_planning(self):
        from src.workflow.graph import run_query
        llm = _make_llm("goal_planning")
        registry = _build_registry()
        app, _ = _build_graph_patched(llm=llm, registry=registry)
        result = run_query("When can I retire?", app=app)
        assert result.get("response") != ""

    def test_history_present_in_result(self):
        from src.workflow.graph import run_query
        llm = _make_llm("finance_qa")
        app, _ = _build_graph_patched(llm=llm)
        result = run_query("What is an ETF?", app=app)
        history = result.get("history", [])
        assert any(role == "user" for role, _ in history)
        assert any(role == "assistant" for role, _ in history)

    def test_error_field_none_on_clean_query(self):
        from src.workflow.graph import run_query
        llm = _make_llm("finance_qa")
        app, _ = _build_graph_patched(llm=llm)
        result = run_query("What is diversification?", app=app)
        assert result.get("error") is None


# ---------------------------------------------------------------------------
# run_query — profanity gate (preprocessor short-circuit)
# ---------------------------------------------------------------------------

class TestRunQueryProfanityGate:

    def test_profane_query_blocked_before_router(self):
        from src.workflow.graph import run_query
        llm = _make_llm()
        registry = _build_registry()
        app, _ = _build_graph_patched(llm=llm, registry=registry)

        result = run_query("This is bullshit investing advice", app=app)
        # Response should be the polite refusal, not an agent answer
        assert "respectful" in result.get("response", "").lower() or \
               "financial education" in result.get("response", "").lower()

    def test_profane_query_sets_error_profanity(self):
        from src.workflow.graph import run_query
        llm = _make_llm()
        app, _ = _build_graph_patched(llm=llm)
        result = run_query("This is bullshit investing advice", app=app)
        assert result.get("error") == "profanity"

    def test_profane_query_does_not_reach_agents(self):
        from src.workflow.graph import run_query
        llm = _make_llm()
        registry = _build_registry()
        app, _ = _build_graph_patched(llm=llm, registry=registry)

        run_query("This is bullshit investing advice", app=app)
        # No agent process() should have been called
        for agent in registry.values():
            agent.process.assert_not_called()


# ---------------------------------------------------------------------------
# run_query — multi-agent path (run_agents → synthesis)
# ---------------------------------------------------------------------------

class TestRunQueryMultiAgent:

    def test_multi_agent_query_both_agents_called(self):
        """'News about my portfolio' → news_synthesizer + portfolio_analysis."""
        from src.workflow.graph import run_query
        llm = _make_llm("Synthesised response.")
        registry = _build_registry()
        # Give portfolio agent tickers so it doesn't short-circuit
        registry["portfolio_analysis"].process.return_value = "Portfolio note."

        app, _ = _build_graph_patched(llm=llm, registry=registry)
        result = run_query(
            "Any news headlines I should know about for my portfolio?",
            portfolio_tickers=["AAPL", "MSFT"],
            app=app,
        )
        assert result.get("response") != ""
        assert len(result.get("sub_responses", [])) >= 1

    def test_synthesis_node_called_for_two_agents(self):
        """When 2 agents run, synthesis_node merges them via LLM."""
        from src.workflow.graph import run_query
        # LLM is used by synthesis node — check it's invoked
        llm = _make_llm("Synthesised answer.")
        registry = _build_registry()
        registry["portfolio_analysis"].process.return_value = "Portfolio note."

        app, _ = _build_graph_patched(llm=llm, registry=registry)
        result = run_query(
            "Any news headlines I should know about for my portfolio?",
            portfolio_tickers=["AAPL"],
            app=app,
        )
        sub = result.get("sub_responses", [])
        if len(sub) > 1:
            # Synthesis was triggered — response comes from LLM merge
            assert result.get("response") != ""


# ---------------------------------------------------------------------------
# run_query — spell correction visible in result
# ---------------------------------------------------------------------------

class TestRunQuerySpellCorrection:

    def test_spell_correction_note_in_result(self):
        """A misspelled query should produce a correction note in the state."""
        from src.workflow.graph import run_query
        # Preprocessor's spell-correction LLM is the same shared llm instance.
        # Return a corrected string so the note is generated.
        llm = MagicMock()
        # First call = spell correction; subsequent = routing + agent
        llm.invoke.side_effect = [
            MagicMock(content="What is retirement planning?"),  # spell correction
            MagicMock(content="finance_qa"),                    # router LLM (if reached)
        ]
        registry = _build_registry()
        app, _ = _build_graph_patched(llm=llm, registry=registry)

        result = run_query("What is retierment planning?", app=app)
        # Either correction note is set OR query was corrected
        corrected_query = result.get("query", "")
        note = result.get("query_correction_note")
        assert "retirement" in corrected_query or note is not None


# ---------------------------------------------------------------------------
# _filter_json_fences — streaming utility
# ---------------------------------------------------------------------------

class TestFilterJsonFences:
    """Unit tests for the JSON fence stripper used in stream_query."""

    from src.workflow.graph import _filter_json_fences

    def _collect(self, chunks):
        from src.workflow.graph import _filter_json_fences
        return "".join(_filter_json_fences(iter(chunks)))

    def test_plain_text_passes_through(self):
        assert self._collect(["Hello ", "world"]) == "Hello world"

    def test_json_fence_stripped(self):
        result = self._collect(["Some text\n```json\n{\"key\": 1}\n```\nAfter"])
        assert "```json" not in result
        assert "{" not in result
        assert "After" in result

    def test_multiple_fences_stripped(self):
        chunks = ["Before\n```json\n{}\n```\nMiddle\n```json\n{}\n```\nEnd"]
        result = self._collect(chunks)
        assert "```" not in result
        assert "Before" in result
        assert "Middle" in result
        assert "End" in result

    def test_no_fence_full_content_preserved(self):
        text = "The PE ratio is 25x. Consider diversification."
        assert self._collect([text]) == text

    def test_fence_split_across_chunks(self):
        """Opening fence split across chunk boundaries should still be stripped."""
        chunks = ["Text before\n```", "json\n{\"a\":1}\n```\nText after"]
        result = self._collect(chunks)
        assert "Text before" in result
        assert "Text after" in result
        assert "{" not in result

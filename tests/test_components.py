"""
Tests for src/web_app/components.py — render_agent_badge.

st.caption is patched so no Streamlit runtime is needed.
"""
import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# render_agent_badge
# ---------------------------------------------------------------------------

class TestRenderAgentBadge:

    def _call(self, agents):
        with patch("src.web_app.components.st") as mock_st:
            from src.web_app.components import render_agent_badge
            render_agent_badge(agents)
            return mock_st

    def test_single_agent_string_shows_one_badge(self):
        mock_st = self._call("finance_qa")
        mock_st.caption.assert_called_once()
        call_text = mock_st.caption.call_args[0][0]
        assert "Finance Q&A" in call_text
        assert "🎓" in call_text

    def test_single_agent_list_shows_one_badge(self):
        mock_st = self._call(["market_analysis"])
        mock_st.caption.assert_called_once()
        call_text = mock_st.caption.call_args[0][0]
        assert "Market Analysis" in call_text
        assert "📈" in call_text

    def test_two_agents_shows_both_badges(self):
        mock_st = self._call(["market_analysis", "tax_education"])
        mock_st.caption.assert_called_once()
        call_text = mock_st.caption.call_args[0][0]
        assert "Market Analysis" in call_text
        assert "📈" in call_text
        assert "Tax Education" in call_text
        assert "🧾" in call_text

    def test_two_agents_separated_by_dot(self):
        mock_st = self._call(["news_synthesizer", "portfolio_analysis"])
        call_text = mock_st.caption.call_args[0][0]
        assert "·" in call_text

    def test_all_six_agents_have_labels(self):
        agents = [
            "finance_qa", "portfolio_analysis", "market_analysis",
            "goal_planning", "news_synthesizer", "tax_education",
        ]
        for agent in agents:
            mock_st = self._call(agent)
            mock_st.caption.assert_called_once()

    def test_unknown_agent_renders_nothing(self):
        mock_st = self._call("unknown_agent")
        mock_st.caption.assert_not_called()

    def test_empty_string_renders_nothing(self):
        mock_st = self._call("")
        mock_st.caption.assert_not_called()

    def test_empty_list_renders_nothing(self):
        mock_st = self._call([])
        mock_st.caption.assert_not_called()

    def test_list_with_unknown_agent_skipped(self):
        mock_st = self._call(["finance_qa", "unknown_agent"])
        call_text = mock_st.caption.call_args[0][0]
        assert "Finance Q&A" in call_text
        assert "unknown_agent" not in call_text

    def test_correct_icons_per_agent(self):
        expected = {
            "finance_qa":         "🎓",
            "portfolio_analysis": "📂",
            "market_analysis":    "📈",
            "goal_planning":      "🏦",
            "news_synthesizer":   "📰",
            "tax_education":      "🧾",
        }
        for agent, icon in expected.items():
            mock_st = self._call(agent)
            call_text = mock_st.caption.call_args[0][0]
            assert icon in call_text, f"Expected icon {icon} for {agent}"

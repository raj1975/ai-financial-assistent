"""
Tests for fetch_irs_tax_data tool and TaxEducationAgent year-detection.
"""
import pytest
from unittest.mock import MagicMock, patch
from src.utils.tax_tools import (
    fetch_irs_tax_data,
    _static_tax_data_payload,
    _build_live_payload,
)
from src.utils.tax_calculator import TAX_YEAR, CONTRIBUTION_LIMITS


class TestStaticPayload:

    def test_returns_correct_year(self):
        data = _static_tax_data_payload(2025)
        assert data["tax_year"] == 2025

    def test_source_is_static(self):
        data = _static_tax_data_payload(2025)
        assert data["source"] == "static"

    def test_has_all_filing_statuses(self):
        data = _static_tax_data_payload(2025)
        assert "single" in data["brackets"]
        assert "married_filing_jointly" in data["brackets"]
        assert "head_of_household" in data["brackets"]

    def test_standard_deductions_present(self):
        data = _static_tax_data_payload(2025)
        assert data["standard_deductions"]["single"] == 15_000
        assert data["standard_deductions"]["married_filing_jointly"] == 30_000

    def test_contribution_limits_match(self):
        data = _static_tax_data_payload(2025)
        assert data["contribution_limits"]["401k"] == CONTRIBUTION_LIMITS["401k"]
        assert data["contribution_limits"]["ira"] == CONTRIBUTION_LIMITS["ira"]

    def test_disclaimer_present(self):
        data = _static_tax_data_payload(2025)
        assert "disclaimer" in data
        assert len(data["disclaimer"]) > 10


class TestFetchIrsTaxDataTool:

    def test_past_year_returns_static(self):
        result = fetch_irs_tax_data.invoke({"year": 2024})
        assert result["source"] == "static"
        assert result["tax_year"] == 2024

    def test_current_year_returns_static(self):
        result = fetch_irs_tax_data.invoke({"year": TAX_YEAR})
        assert result["source"] == "static"

    @patch("src.utils.tax_tools._fetch_irs_page")
    def test_future_year_attempts_fetch(self, mock_fetch):
        mock_fetch.return_value = None  # simulate failed fetch
        result = fetch_irs_tax_data.invoke({"year": 2026})
        mock_fetch.assert_called_once_with(2026)
        assert result["source"] == "static_fallback"
        assert result["tax_year"] == 2026

    @patch("src.utils.tax_tools._fetch_irs_page")
    def test_future_year_uses_parsed_data(self, mock_fetch):
        # Simulate IRS page with parseable standard deduction
        mock_fetch.return_value = (
            "For tax year 2026, the standard deduction for single filers is $16,000. "
            "For married filing jointly it is $32,000. "
            "The 401(k) contribution limit is $24,000. "
            "The IRA contribution limit is $7,500."
        )
        result = fetch_irs_tax_data.invoke({"year": 2026})
        assert result["tax_year"] == 2026
        assert result["source"] == "irs.gov"
        assert result["standard_deductions"]["single"] == 16_000
        assert result["standard_deductions"]["married_filing_jointly"] == 32_000
        assert result["contribution_limits"]["401k"] == 24_000
        assert result["contribution_limits"]["ira"] == 7_500

    @patch("src.utils.tax_tools._fetch_irs_page")
    def test_fallback_disclaimer_mentions_year(self, mock_fetch):
        mock_fetch.return_value = None
        result = fetch_irs_tax_data.invoke({"year": 2027})
        assert "2027" in result["disclaimer"]

    def test_result_has_required_keys(self):
        result = fetch_irs_tax_data.invoke({"year": 2025})
        for key in ("tax_year", "source", "brackets", "standard_deductions",
                    "contribution_limits", "ltcg_brackets", "disclaimer"):
            assert key in result, f"Missing key: {key}"


class TestBuildLivePayload:

    def test_parses_standard_deductions(self):
        page = (
            "For tax year 2026, the standard deduction for single filers is $16,000 "
            "and for married filing jointly is $32,000."
        )
        result = _build_live_payload(2026, page)
        assert result["standard_deductions"]["single"] == 16_000

    def test_unparseable_page_gives_fallback_source(self):
        page = "This page has no useful numbers."
        result = _build_live_payload(2026, page)
        assert result["source"] == "static_fallback"
        assert "Could not parse" in result["parse_notes"]

    def test_irs_url_in_result(self):
        page = "standard deduction for single filers is $16,000"
        result = _build_live_payload(2026, page)
        assert "irs.gov" in result["irs_url"]
        assert "2026" in result["irs_url"]


class TestTaxEducationAgentYearDetection:

    @pytest.fixture
    def mock_llm(self):
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content="Educational response about 2026 taxes.")
        return llm

    @pytest.fixture
    def agent(self, mock_llm):
        from src.agents.tax_education_agent import TaxEducationAgent
        return TaxEducationAgent(llm=mock_llm)

    @patch("src.agents.tax_education_agent.fetch_irs_tax_data")
    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_future_year_triggers_fetch(self, mock_fmt, mock_retrieve, mock_tool, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        mock_tool.invoke.return_value = {
            "tax_year": 2026,
            "source": "static_fallback",
            "standard_deductions": {"single": 15_000, "married_filing_jointly": 30_000},
            "contribution_limits": {"401k": 23_500, "ira": 7_000},
            "disclaimer": "Fallback data",
            "parse_notes": "Could not parse 2026 figures.",
        }
        agent.process("What are the tax brackets for 2026?")
        mock_tool.invoke.assert_called_once_with({"year": 2026})

    @patch("src.agents.tax_education_agent.fetch_irs_tax_data")
    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_current_year_does_not_trigger_fetch(self, mock_fmt, mock_retrieve, mock_tool, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        agent.process(f"What is the tax bracket for {TAX_YEAR}?")
        mock_tool.invoke.assert_not_called()

    @patch("src.agents.tax_education_agent.fetch_irs_tax_data")
    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_fetch_failure_handled_gracefully(self, mock_fmt, mock_retrieve, mock_tool, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        mock_tool.invoke.side_effect = Exception("Network error")
        result = agent.process("What are the 2026 contribution limits?")
        # Should still return a response, not raise
        assert isinstance(result, str)
        assert len(result) > 0

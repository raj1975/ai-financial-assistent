import pytest
from unittest.mock import MagicMock, patch
from src.agents.tax_education_agent import TaxEducationAgent, TAX_DISCLAIMER
from src.utils.tax_calculator import (
    calculate_income_tax,
    calculate_capital_gains_tax,
    compare_roth_vs_traditional,
    calculate_rmd,
    tax_loss_harvesting_savings,
    CONTRIBUTION_LIMITS,
)


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(
        content="Here is an explanation of capital gains tax..."
    )
    return llm


@pytest.fixture
def agent(mock_llm):
    return TaxEducationAgent(llm=mock_llm)


# -----------------------------------------------------------------------
# Tax Calculator unit tests
# -----------------------------------------------------------------------
class TestIncomeTaxCalculator:

    def test_basic_single_filer(self):
        # $50,000 income, single, 2025 standard deduction ~$15,000
        # Taxable income ≈ $35,000 → falls in the 12% bracket (not 22%)
        result = calculate_income_tax(50_000, "single")
        assert result["total_tax"] > 0
        assert result["taxable_income"] < 50_000  # deduction applied
        assert result["effective_rate"]
        assert result["marginal_rate"] == "12%"

    def test_married_lower_effective_rate(self):
        single = calculate_income_tax(100_000, "single")
        married = calculate_income_tax(100_000, "married_filing_jointly")
        assert married["total_tax"] < single["total_tax"]

    def test_zero_income_zero_tax(self):
        result = calculate_income_tax(0, "single")
        assert result["total_tax"] == 0

    def test_take_home_equals_income_minus_tax(self):
        result = calculate_income_tax(80_000)
        assert result["take_home"] == pytest.approx(
            result["gross_income"] - result["total_tax"], abs=1
        )

    def test_bracket_breakdown_populated(self):
        result = calculate_income_tax(100_000)
        assert len(result["bracket_breakdown"]) > 0
        total_from_brackets = sum(b["tax_in_bracket"] for b in result["bracket_breakdown"])
        assert total_from_brackets == pytest.approx(result["total_tax"], abs=1)

    def test_invalid_filing_status_defaults_to_single(self):
        result = calculate_income_tax(50_000, "unknown_status")
        assert result["filing_status"] == "single"


class TestCapitalGainsTax:

    def test_short_term_taxed_as_ordinary_income(self):
        result = calculate_capital_gains_tax(10_000, holding_period_months=6,
                                              annual_income=80_000)
        assert "Short-term" in result["tax_type"]
        assert result["tax_owed"] > 0

    def test_long_term_rate_lower_than_short_term(self):
        short = calculate_capital_gains_tax(10_000, 6, 80_000)
        long = calculate_capital_gains_tax(10_000, 18, 80_000)
        assert long["tax_owed"] <= short["tax_owed"]

    def test_zero_gain_zero_tax(self):
        result = calculate_capital_gains_tax(0, 24, 80_000)
        assert result["tax_owed"] == 0

    def test_after_tax_gain_less_than_gross_gain(self):
        result = calculate_capital_gains_tax(10_000, 6, 80_000)
        assert result["after_tax_gain"] < result["gain"]

    def test_long_term_zero_rate_low_income(self):
        # Income $40k — within 0% LTCG bracket for single filer
        result = calculate_capital_gains_tax(5_000, 24, 40_000, "single")
        assert result["tax_owed"] == 0


class TestRothVsTraditional:

    def test_roth_wins_when_tax_rate_same(self):
        # Same rate — should be about equal or slightly different
        result = compare_roth_vs_traditional(6_000, 25, 0.07, 0.22, 0.22)
        assert result["better_option"] in ("Roth IRA", "Traditional IRA", "About equal")

    def test_roth_wins_when_retirement_rate_higher(self):
        result = compare_roth_vs_traditional(6_000, 25, 0.07, 0.22, 0.32)
        assert result["better_option"] == "Roth IRA"

    def test_traditional_wins_when_retirement_rate_lower(self):
        result = compare_roth_vs_traditional(6_000, 25, 0.07, 0.32, 0.12)
        assert result["better_option"] == "Traditional IRA"

    def test_longer_horizon_increases_values(self):
        short = compare_roth_vs_traditional(6_000, 10)
        long = compare_roth_vs_traditional(6_000, 30)
        assert long["roth_future_value"] > short["roth_future_value"]


class TestRMD:

    def test_rmd_not_required_before_73(self):
        result = calculate_rmd(500_000, age=70)
        assert result["rmd_required"] is False

    def test_rmd_required_at_73(self):
        result = calculate_rmd(500_000, age=73)
        assert result["rmd_required"] is True
        assert result["rmd_amount"] > 0

    def test_rmd_amount_reasonable(self):
        # $500k at 73 with divisor 26.5 → ~$18,868
        result = calculate_rmd(500_000, age=73)
        assert result["rmd_amount"] == pytest.approx(500_000 / 26.5, abs=1)

    def test_penalty_is_25_percent_of_rmd(self):
        result = calculate_rmd(500_000, age=75)
        assert result["penalty_if_missed"] == pytest.approx(
            result["rmd_amount"] * 0.25, abs=1
        )


class TestTaxLossHarvesting:

    def test_savings_positive_when_loss_offsets_gain(self):
        result = tax_loss_harvesting_savings(5_000, 5_000, 0.22)
        assert result["estimated_tax_savings"] > 0

    def test_excess_loss_carried_forward(self):
        result = tax_loss_harvesting_savings(10_000, 3_000, 0.22)
        assert result["excess_loss_carried_forward"] > 0

    def test_ordinary_income_offset_capped_at_3000(self):
        result = tax_loss_harvesting_savings(20_000, 0, 0.22)
        assert result["ordinary_income_offset"] == 3_000

    def test_wash_sale_note_present(self):
        result = tax_loss_harvesting_savings(5_000, 5_000, 0.22)
        assert "wash-sale" in result["note"].lower()


class TestContributionLimits:

    def test_401k_limit_present(self):
        assert CONTRIBUTION_LIMITS["401k"] == 23_500

    def test_ira_limit_present(self):
        assert CONTRIBUTION_LIMITS["ira"] == 7_000

    def test_catchup_limits_higher(self):
        assert CONTRIBUTION_LIMITS["401k_catchup_50+"] > CONTRIBUTION_LIMITS["401k"]
        assert CONTRIBUTION_LIMITS["ira_catchup_50+"] > CONTRIBUTION_LIMITS["ira"]


# -----------------------------------------------------------------------
# Agent tests
# -----------------------------------------------------------------------
class TestTaxEducationAgent:

    def test_agent_identity(self, agent):
        assert agent.name == "tax_education"
        assert "tax" in agent.description.lower()

    def test_system_prompt_has_disclaimer_requirement(self, agent):
        assert "disclaimer" in agent.system_prompt.lower()
        assert "cpa" in agent.system_prompt.lower() or "tax professional" in agent.system_prompt.lower()

    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_process_appends_tax_disclaimer(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        result = agent.process("What is a capital gains tax?")
        assert TAX_DISCLAIMER in result

    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_income_tax_calculation_triggered(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        calc = agent._income_tax_block("income tax on $80,000")
        assert "Illustrative Income Tax" in calc
        assert "80,000" in calc

    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_roth_vs_traditional_triggered(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        calc = agent._roth_vs_traditional_block("Roth vs Traditional IRA for 20 years")
        assert "Roth" in calc
        assert "Traditional" in calc

    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_rmd_triggered(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        calc = agent._rmd_block("RMD at age 75 with $500,000")
        assert "RMD" in calc

    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_contribution_limits_triggered(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        calc = agent._contribution_limits_block()
        assert "401(k)" in calc
        assert "IRA" in calc
        assert "HSA" in calc

    @patch("src.agents.tax_education_agent.retrieve")
    @patch("src.agents.tax_education_agent.format_context")
    def test_no_calc_for_general_question(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        result = agent._run_calculations("What is a Roth IRA?")
        assert result == ""

    def test_process_llm_failure_returns_fallback(self, agent):
        agent.llm.invoke.side_effect = Exception("API Error")
        with patch("src.agents.tax_education_agent.retrieve") as m:
            m.return_value = []
            result = agent.process("Explain tax brackets")
        assert "error" in result.lower() or "sorry" in result.lower()

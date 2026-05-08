import pytest
from unittest.mock import MagicMock, patch
from src.agents.goal_planning_agent import GoalPlanningAgent
from src.utils.goal_calculator import (
    RetirementProfile, run_projection, project_savings,
    calculate_monthly_withdrawal, years_until_depletion,
    lookup_state_from_zip, get_col_index,
)
from src.utils.social_security import (
    estimate_monthly_benefit, calculate_pia, estimate_aime,
    adjust_for_claiming_age, get_full_retirement_age,
)
from src.core.base_agent import DISCLAIMER


@pytest.fixture
def sample_profile():
    return RetirementProfile(
        name="John Doe",
        current_age=40,
        retirement_age=65,
        state="CA",
        zip_code="90210",
        annual_income=120_000,
        income_growth_rate=0.03,
        balance_401k=150_000,
        balance_roth_ira=50_000,
        balance_traditional_ira=0,
        balance_other_savings=20_000,
        monthly_contrib_401k=1_500,
        monthly_contrib_roth_ira=500,
        monthly_contrib_other=0,
        monthly_expenses_today=5_000,
        monthly_income_needed_retirement=6_000,
        ss_claiming_age=67,
        monthly_pension=0,
        monthly_rental_income=0,
        monthly_parttime_income=0,
        risk_appetite="moderate",
        inflation_rate=0.03,
    )


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="You are on track for retirement.")
    return llm


@pytest.fixture
def agent(mock_llm):
    return GoalPlanningAgent(llm=mock_llm)


# -----------------------------------------------------------------------
# Social Security tests
# -----------------------------------------------------------------------
class TestSocialSecurity:

    def test_fra_for_1960_or_later(self):
        assert get_full_retirement_age(1970) == 67

    def test_fra_for_1955(self):
        assert get_full_retirement_age(1955) == pytest.approx(66.17, abs=0.01)

    def test_aime_from_annual_income(self):
        assert estimate_aime(120_000) == pytest.approx(10_000)

    def test_pia_low_income(self):
        # $24,000 annual → $2,000/mo AIME.
        # With 2025 bend points (~$1,226 first bend), $2,000 AIME straddles
        # the 90%/32% brackets — PIA is NOT simply 0.90 × AIME.
        # Expected: 90%×$1,226 + 32%×($2,000-$1,226) ≈ $1,351, rounded to ~$1,321.
        aime = estimate_aime(24_000)
        pia = calculate_pia(aime)
        assert 1_000 < pia < 2_000   # between first bend-point benefit and raw AIME

    def test_pia_mid_income(self):
        aime = estimate_aime(72_000)   # $6,000/mo — between bend points
        pia = calculate_pia(aime)
        assert pia > 0

    def test_early_claiming_reduces_benefit(self):
        pia = 2_000
        reduced = adjust_for_claiming_age(pia, claiming_age=62, birth_year=1970)
        assert reduced < pia

    def test_delayed_claiming_increases_benefit(self):
        pia = 2_000
        increased = adjust_for_claiming_age(pia, claiming_age=70, birth_year=1970)
        assert increased > pia

    def test_claiming_at_fra_equals_pia(self):
        pia = 2_000
        at_fra = adjust_for_claiming_age(pia, claiming_age=67, birth_year=1970)
        assert at_fra == pytest.approx(pia, abs=1)

    def test_full_estimate_returns_dict(self):
        result = estimate_monthly_benefit(
            annual_income=100_000,
            current_age=45,
            claiming_age=67,
        )
        assert "monthly_benefit" in result
        assert "adjustment_note" in result
        assert result["monthly_benefit"] > 0

    def test_claiming_age_clamped_to_62_70(self):
        result = estimate_monthly_benefit(100_000, 45, claiming_age=55)
        assert result["claiming_age"] == 62

        result = estimate_monthly_benefit(100_000, 45, claiming_age=75)
        assert result["claiming_age"] == 70


# -----------------------------------------------------------------------
# Goal calculator tests
# -----------------------------------------------------------------------
class TestGoalCalculator:

    def test_total_current_savings(self, sample_profile):
        assert sample_profile.total_current_savings == pytest.approx(220_000)

    def test_total_monthly_contribution(self, sample_profile):
        assert sample_profile.total_monthly_contribution == pytest.approx(2_000)

    def test_project_savings_grows_over_time(self, sample_profile):
        projected = project_savings(sample_profile)
        assert projected > sample_profile.total_current_savings

    def test_project_savings_zero_contributions(self, sample_profile):
        sample_profile.monthly_contrib_401k = 0
        sample_profile.monthly_contrib_roth_ira = 0
        projected = project_savings(sample_profile)
        # Still grows from existing savings
        assert projected > sample_profile.total_current_savings

    def test_col_index_california(self, sample_profile):
        assert sample_profile.col_index == pytest.approx(138.5)

    def test_col_adjusted_monthly_need_higher_in_california(self, sample_profile):
        assert sample_profile.col_adjusted_monthly_need > sample_profile.monthly_income_needed_retirement

    def test_col_index_unknown_state_defaults_to_100(self):
        assert get_col_index("ZZ") == pytest.approx(100.0)

    def test_calculate_monthly_withdrawal_positive(self):
        result = calculate_monthly_withdrawal(500_000, years_in_retirement=25, annual_return=0.06)
        assert result > 0

    def test_years_until_depletion_infinite_when_no_withdrawal(self):
        result = years_until_depletion(500_000, 0, 0.06)
        assert result == float("inf")

    def test_years_until_depletion_finite_when_overspending(self):
        result = years_until_depletion(100_000, 5_000, 0.04)
        assert result < 100

    def test_run_projection_returns_projection(self, sample_profile):
        ss = estimate_monthly_benefit(
            sample_profile.annual_income,
            sample_profile.current_age,
            sample_profile.ss_claiming_age,
        )
        projection = run_projection(sample_profile, ss["monthly_benefit"])
        assert projection.projected_savings_at_retirement > 0
        assert len(projection.yearly_breakdown) > 0
        assert projection.yearly_breakdown[0]["age"] == sample_profile.retirement_age

    def test_run_projection_yearly_breakdown_complete(self, sample_profile):
        ss = estimate_monthly_benefit(
            sample_profile.annual_income,
            sample_profile.current_age,
            sample_profile.ss_claiming_age,
        )
        projection = run_projection(sample_profile, ss["monthly_benefit"])
        ages = [row["age"] for row in projection.yearly_breakdown]
        assert sample_profile.retirement_age in ages

    def test_aggressive_profile_higher_savings_than_conservative(self, sample_profile):
        import copy
        aggressive = copy.copy(sample_profile)
        conservative = copy.copy(sample_profile)
        aggressive.risk_appetite = "aggressive"
        conservative.risk_appetite = "conservative"
        assert project_savings(aggressive) > project_savings(conservative)


# -----------------------------------------------------------------------
# Agent tests
# -----------------------------------------------------------------------
class TestGoalPlanningAgent:

    def test_agent_identity(self, agent):
        assert agent.name == "goal_planning"
        assert "retirement" in agent.description.lower()

    @patch("src.agents.goal_planning_agent.retrieve")
    @patch("src.agents.goal_planning_agent.format_context")
    def test_process_without_profile_uses_rag(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        result, breakdown = agent.process("How does compound interest help retirement?")
        mock_retrieve.assert_called_once()
        assert breakdown is None
        assert DISCLAIMER in result

    def test_process_with_profile_returns_breakdown(self, agent, sample_profile):
        with patch("src.agents.goal_planning_agent.lookup_state_from_zip") as mock_zip, \
             patch("src.agents.goal_planning_agent.retrieve") as mock_ret, \
             patch("src.agents.goal_planning_agent.format_context") as mock_fmt:
            mock_zip.return_value = ("CA", "Beverly Hills")
            mock_ret.return_value = []
            mock_fmt.return_value = ""
            result, breakdown = agent.process("Analyse my retirement", profile=sample_profile)
            assert isinstance(result, str)
            assert DISCLAIMER in result
            assert breakdown is not None
            assert isinstance(breakdown, list)

    def test_whatif_retirement_age(self, agent, sample_profile):
        modified = agent._apply_whatif("what if I retire at 60", sample_profile)
        assert modified.retirement_age == 60

    def test_whatif_contribution_increase(self, agent, sample_profile):
        original_contrib = sample_profile.total_monthly_contribution
        modified = agent._apply_whatif("what if I contribute $500 more per month", sample_profile)
        assert modified.total_monthly_contribution > original_contrib

    def test_whatif_claiming_age(self, agent, sample_profile):
        modified = agent._apply_whatif("what if I claim social security at 70", sample_profile)
        assert modified.ss_claiming_age == 70

    def test_whatif_risk_appetite(self, agent, sample_profile):
        modified = agent._apply_whatif("what if I switch to aggressive", sample_profile)
        assert modified.risk_appetite == "aggressive"

    def test_whatif_no_change_returns_original_values(self, agent, sample_profile):
        modified = agent._apply_whatif("tell me more about my retirement", sample_profile)
        assert modified.retirement_age == sample_profile.retirement_age

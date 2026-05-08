from src.core.base_agent import BaseAgent
from src.rag.retriever import retrieve, format_context
from src.utils.goal_calculator import (
    RetirementProfile,
    run_projection,
    lookup_state_from_zip,
    get_col_index,
)
from src.utils.social_security import estimate_monthly_benefit

SYSTEM_PROMPT = """You are a retirement and financial goal planning educator.

You receive a structured retirement profile and projection results, and your job is to:
1. Summarise the retirement outlook in plain, encouraging language
2. Explain the key numbers (projected savings, Social Security benefit, income gap) clearly
3. Explain what the cost-of-living adjustment means for their specific state
4. Highlight whether they are on track and what the main risk factors are
5. Suggest general educational strategies to improve the outlook (e.g., increasing
   contributions, delaying Social Security, adjusting risk appetite) — never give
   specific investment product recommendations
6. Reference knowledge base context when explaining concepts like the 4% rule,
   Social Security, or compound interest

Rules:
- Never make guarantees about future returns or outcomes
- Always include the educational disclaimer
- Frame shortfalls constructively — focus on actionable educational steps
- Use clear headings and bullet points
- When answering what-if follow-up questions, recalculate based on the changed assumption
  and explain the difference clearly
"""


class GoalPlanningAgent(BaseAgent):
    """
    Retirement planning agent. Accepts a RetirementProfile built from the
    Streamlit Goals form, runs full projections, and provides educational
    commentary. Also handles what-if follow-up questions in chat.
    """

    name = "goal_planning"
    description = (
        "Analyses retirement readiness based on user profile (age, income, savings, "
        "contributions, Social Security, risk appetite, state cost of living). "
        "Produces year-by-year income projection and educational guidance. "
        "Handles what-if follow-up questions (e.g., 'what if I retire at 65?')."
    )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def process(
        self,
        query: str,
        context: str = "",
        history: list = None,
        profile: RetirementProfile | None = None,
    ) -> tuple[str, list[dict] | None]:
        """
        Process a goal planning query.

        Args:
            query:   User's question or 'analyse' trigger from the form.
            context: Optional pre-fetched RAG context.
            history: Conversation history.
            profile: RetirementProfile from the Streamlit form. If None,
                     the agent answers general goal planning questions.

        Returns:
            Tuple of (response_text, yearly_breakdown_or_None).
            yearly_breakdown is passed to Streamlit for chart rendering.
        """
        if profile is None:
            # No profile — answer as a general goal planning education query
            if not context:
                chunks = retrieve(query, category="goals")
                context = format_context(chunks)
            response = self._safe_invoke(query, context, history)
            return self.add_disclaimer(response), None

        # Handle what-if modifications from chat
        modified_profile = self._apply_whatif(query, profile)

        # Resolve ZIP → state if not already resolved
        if not modified_profile.state or modified_profile.state == "Unknown":
            state, city = lookup_state_from_zip(modified_profile.zip_code)
            modified_profile.state = state

        # Social Security estimate
        ss_result = estimate_monthly_benefit(
            annual_income=modified_profile.annual_income,
            current_age=modified_profile.current_age,
            claiming_age=modified_profile.ss_claiming_age,
        )

        # Run full projection
        projection = run_projection(modified_profile, ss_result["monthly_benefit"])

        # RAG context
        if not context:
            chunks = retrieve(query, category="goals")
            context = format_context(chunks)

        # Build prompt with all projection data
        projection_block = self._format_projection(projection, ss_result)
        augmented_query = (
            f"{projection_block}\n\n"
            f"User question: {query}"
        )

        response = self._safe_invoke(augmented_query, context, history)
        return self.add_disclaimer(response), projection.yearly_breakdown

    def _apply_whatif(self, query: str, profile: RetirementProfile) -> RetirementProfile:
        """
        Detects what-if modifications in the query and returns an adjusted profile.
        Handles: retirement age, monthly contribution, risk appetite, claiming age.
        """
        import re
        import copy
        p = copy.copy(profile)

        # "what if I retire at 65"
        m = re.search(r"retire\s+at\s+(\d{2})", query, re.IGNORECASE)
        if m:
            p.retirement_age = int(m.group(1))

        # "what if I contribute $2000 per month" / "save $2000 more per month"
        m = re.search(
            r"(?:contribute|save|add)\s+\$?([\d,]+)\s+(?:more\s+)?(?:per month|monthly|a month)",
            query, re.IGNORECASE,
        )
        if m:
            amount = float(m.group(1).replace(",", ""))
            p.monthly_contrib_other += amount

        # "what if I claim social security at 70"
        m = re.search(r"(?:claim|take|start).*?(?:social security|SS|ss).*?at\s+(\d{2})", query, re.IGNORECASE)
        if m:
            p.ss_claiming_age = int(m.group(1))

        # "what if I switch to aggressive/moderate/conservative"
        for risk in ("aggressive", "moderate", "conservative"):
            if risk in query.lower():
                p.risk_appetite = risk
                break

        return p

    def _format_projection(self, projection, ss_result: dict) -> str:
        p = projection.profile
        col = p.col_index

        lines = [
            "=== RETIREMENT PROJECTION ===",
            f"Name: {p.name}",
            f"State: {p.state} (Cost of Living Index: {col}/100 vs national average)",
            f"Current Age: {p.current_age} | Retirement Age: {p.retirement_age} "
            f"| Years to Retirement: {p.years_to_retirement}",
            f"Risk Appetite: {p.risk_appetite.title()} "
            f"(expected {p.annual_return_rate*100:.1f}% annual return)",
            "",
            "--- SAVINGS ---",
            f"Current Total Savings: ${p.total_current_savings:,.2f}",
            f"  401(k): ${p.balance_401k:,.2f}",
            f"  Roth IRA: ${p.balance_roth_ira:,.2f}",
            f"  Traditional IRA: ${p.balance_traditional_ira:,.2f}",
            f"  Other: ${p.balance_other_savings:,.2f}",
            f"Monthly Contributions: ${p.total_monthly_contribution:,.2f}/mo",
            f"Projected Savings at Retirement: ${projection.projected_savings_at_retirement:,.2f}",
            f"Corpus Needed (4% Rule): ${projection.corpus_needed:,.2f}",
            f"On Track: {'YES ✓' if projection.is_on_track else 'NO — shortfall detected'}",
            "",
            "--- RETIREMENT INCOME ---",
            f"Monthly Need (COL-adjusted): ${p.col_adjusted_monthly_need:,.2f}",
            f"Social Security (age {p.ss_claiming_age}): ${projection.ss_monthly_benefit:,.2f}/mo",
            f"  {ss_result['adjustment_note']}",
            f"Pension / Rental / Part-time: ${p.monthly_pension + p.monthly_rental_income + p.monthly_parttime_income:,.2f}/mo",
            f"From Savings (sustainable withdrawal): "
            f"${projection.total_monthly_income_at_retirement - projection.ss_monthly_benefit - p.monthly_pension - p.monthly_rental_income - p.monthly_parttime_income:,.2f}/mo",
            f"Total Monthly Income: ${projection.total_monthly_income_at_retirement:,.2f}/mo",
            f"Monthly Surplus / (Deficit): ${projection.monthly_gap:+,.2f}",
            f"Savings Expected to Last: "
            f"{'indefinitely' if projection.years_savings_last == float('inf') else f'{projection.years_savings_last:.1f} years'}",
        ]
        return "\n".join(lines)

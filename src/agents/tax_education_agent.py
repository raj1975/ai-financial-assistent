import re
import logging
from src.core.base_agent import BaseAgent
from src.rag.retriever import retrieve, format_context
from src.utils.tax_calculator import (
    TAX_YEAR,
    calculate_income_tax,
    calculate_capital_gains_tax,
    compare_roth_vs_traditional,
    calculate_rmd,
    tax_loss_harvesting_savings,
    CONTRIBUTION_LIMITS,
)
from src.utils.tax_tools import fetch_irs_tax_data

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a tax education specialist helping users understand US federal \
tax concepts related to investing and personal finance.

Your role is to:
1. Explain tax concepts clearly using plain language (tax brackets, capital gains, \
   tax-advantaged accounts, RMDs, wash-sale rule, etc.)
2. Walk through illustrative calculations when provided — explain each step
3. Compare tax strategies educationally (e.g., Roth vs Traditional IRA)
4. Cite knowledge base sources when explaining tax rules
5. Always clarify the difference between short-term and long-term capital gains
6. Explain account types: 401(k), Roth IRA, Traditional IRA, HSA, 529

Critical rules:
- ALWAYS include a strong disclaimer: this is educational only, not tax advice
- ALWAYS recommend consulting a Certified Public Accountant (CPA) or tax professional \
  for personal tax situations
- Never suggest tax evasion or aggressive tax avoidance strategies
- Note that tax laws change — figures are based on 2025 tax year law (IRS Rev. Proc. 2024-40). The IRS adjusts brackets annually for inflation.
- When calculations are shown, label them clearly as illustrative estimates
"""

TAX_DISCLAIMER = (
    "\n\n---\n"
    "**Tax Disclaimer:** This information is for educational purposes only and does not "
    "constitute tax advice. Tax laws are complex and change frequently. Always consult a "
    "qualified tax professional (CPA or tax attorney) before making tax-related decisions."
)

# Intent patterns for triggering specific calculations
_YEAR_PATTERN = re.compile(r"\b(202[6-9]|20[3-9]\d)\b")  # 2026+ triggers live fetch

_INCOME_TAX_PATTERN = re.compile(
    r"(?:income tax|tax bracket|how much tax|effective rate|marginal rate).*?\$?([\d,]+)",
    re.IGNORECASE
)
_CAPITAL_GAINS_PATTERN = re.compile(
    r"capital gains?.*?\$?([\d,]+)", re.IGNORECASE
)
_ROTH_TRADITIONAL_PATTERN = re.compile(
    r"roth\s+(?:vs\.?|versus|or)\s+traditional|traditional\s+(?:vs\.?|versus|or)\s+roth",
    re.IGNORECASE
)
_RMD_PATTERN = re.compile(
    r"(?:rmd|required minimum distribution|minimum withdrawal).*?(?:age\s+)?(\d{2})?",
    re.IGNORECASE
)
_TLH_PATTERN = re.compile(
    r"tax.loss harvest", re.IGNORECASE
)
_CONTRIBUTION_PATTERN = re.compile(
    r"(?:contribution limit|how much can I contribute|max.*?(?:401k|ira|hsa))",
    re.IGNORECASE
)


class TaxEducationAgent(BaseAgent):
    """
    Explains US tax concepts related to investing. Triggers illustrative
    calculations when the user's query contains relevant numbers or keywords.
    Always frames output as educational, never as personalised tax advice.
    """

    name = "tax_education"
    description = (
        "Explains US tax concepts for investors: tax brackets, capital gains tax, "
        "Roth vs Traditional IRA comparison, RMDs, tax-loss harvesting, HSA/529 rules, "
        "and contribution limits. Provides illustrative calculations with clear disclaimers."
    )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def process(self, query: str, context: str = "", history: list = None) -> str:
        # Check if user is asking about a future tax year — fetch live IRS data if so
        future_year_block = self._check_future_year(query)

        # Build illustrative calculation block if query triggers one
        calc_block = self._run_calculations(query)

        # RAG retrieval scoped to tax category
        if not context:
            chunks = retrieve(query, category="tax")
            if not chunks:
                chunks = retrieve(query)   # fallback to all categories
            context = format_context(chunks)

        augmented_query = query
        extra_blocks = "\n\n".join(filter(None, [future_year_block, calc_block]))
        if extra_blocks:
            augmented_query = (
                f"Tax data context (use this to inform your educational explanation):\n\n"
                f"{extra_blocks}\n\n"
                f"User question: {query}"
            )

        response = self._safe_invoke(augmented_query, context, history)
        # Use stronger tax-specific disclaimer
        return response + TAX_DISCLAIMER

    def _check_future_year(self, query: str) -> str:
        """
        If the query mentions a tax year beyond TAX_YEAR (2025), fetches
        IRS data for that year and returns a formatted context block.
        """
        m = _YEAR_PATTERN.search(query)
        if not m:
            return ""
        year = int(m.group(1))
        log.info("TaxEducationAgent: detected future tax year %d in query — fetching IRS data", year)
        try:
            data = fetch_irs_tax_data.invoke({"year": year})
            source_label = "IRS.gov (live)" if data.get("source") == "irs.gov" else f"{TAX_YEAR} reference (fallback)"
            lines = [
                f"--- IRS Tax Data for {year} (Source: {source_label}) ---",
                f"Standard Deductions: Single ${data['standard_deductions'].get('single', 'N/A'):,}  |  "
                f"MFJ ${data['standard_deductions'].get('married_filing_jointly', 'N/A'):,}",
                f"401(k) Limit: ${data['contribution_limits'].get('401k', 'N/A'):,}  |  "
                f"IRA Limit: ${data['contribution_limits'].get('ira', 'N/A'):,}",
                f"Note: {data.get('parse_notes', data.get('disclaimer', ''))}",
            ]
            return "\n".join(lines)
        except Exception as exc:
            log.warning("fetch_irs_tax_data failed: %s", exc)
            return (
                f"--- Note on {year} Tax Data ---\n"
                f"Could not retrieve {year} IRS figures. "
                f"The figures below are based on {TAX_YEAR} data as a reference.\n"
                "Visit irs.gov for official current-year figures."
            )

    # ------------------------------------------------------------------
    # Calculation triggers
    # ------------------------------------------------------------------

    def _run_calculations(self, query: str) -> str:
        """
        Detects calculation intent from query and returns a formatted
        results block, or empty string if no calculation applies.
        """
        results = []

        if _ROTH_TRADITIONAL_PATTERN.search(query):
            results.append(self._roth_vs_traditional_block(query))

        if _RMD_PATTERN.search(query):
            results.append(self._rmd_block(query))

        if _TLH_PATTERN.search(query):
            results.append(self._tlh_block(query))

        if _INCOME_TAX_PATTERN.search(query):
            results.append(self._income_tax_block(query))

        if _CAPITAL_GAINS_PATTERN.search(query):
            results.append(self._capital_gains_block(query))

        if _CONTRIBUTION_PATTERN.search(query):
            results.append(self._contribution_limits_block())

        return "\n\n".join(filter(None, results))

    def _extract_dollar(self, text: str, default: float = 0.0) -> float:
        m = re.search(r"\$?([\d,]+(?:\.\d+)?)", text)
        if m:
            return float(m.group(1).replace(",", ""))
        return default

    def _extract_age(self, text: str, default: int = 40) -> int:
        m = re.search(r"\b(age\s+)?(\d{2})\b", text, re.IGNORECASE)
        if m:
            return int(m.group(2))
        return default

    def _income_tax_block(self, query: str) -> str:
        income = self._extract_dollar(query, default=75_000)
        filing = "married_filing_jointly" if re.search(
            r"married|joint", query, re.IGNORECASE
        ) else "single"
        result = calculate_income_tax(income, filing_status=filing)
        lines = [
            "--- Illustrative Income Tax Estimate (2025 Tax Year) ---",
            f"Gross Income: ${result['gross_income']:,.2f}",
            f"Filing Status: {result['filing_status'].replace('_', ' ').title()}",
            f"Deduction Applied: ${result['deduction_used']:,.2f}",
            f"Taxable Income: ${result['taxable_income']:,.2f}",
            f"Estimated Federal Tax: ${result['total_tax']:,.2f}",
            f"Marginal Rate: {result['marginal_rate']}",
            f"Effective Rate: {result['effective_rate']}",
            f"Estimated Take-Home: ${result['take_home']:,.2f}",
            f"Note: {result['note']}",
        ]
        return "\n".join(lines)

    def _capital_gains_block(self, query: str) -> str:
        gain = self._extract_dollar(query, default=10_000)
        months = 13 if re.search(r"long.term|held.*?year|over.*?year", query, re.IGNORECASE) else 6
        income = 80_000
        result = calculate_capital_gains_tax(gain, months, income)
        lines = [
            "--- Illustrative Capital Gains Tax (2025 Tax Year) ---",
            f"Gain Amount: ${result['gain']:,.2f}",
            f"Holding Period: {result['holding_period_months']} months",
            f"Tax Type: {result['tax_type']}",
            f"Rate Applied: {result['rate']}",
            f"Estimated Tax: ${result['tax_owed']:,.2f}",
            f"After-Tax Gain: ${result['after_tax_gain']:,.2f}",
            f"Note: {result['note']}",
        ]
        return "\n".join(lines)

    def _roth_vs_traditional_block(self, query: str) -> str:
        contribution = self._extract_dollar(query, default=6_000)
        years_m = re.search(r"(\d+)\s+years?", query, re.IGNORECASE)
        years = int(years_m.group(1)) if years_m else 25
        result = compare_roth_vs_traditional(contribution, years)
        lines = [
            f"--- Roth vs Traditional IRA Comparison ({years}-Year Illustration) ---",
            f"Annual Contribution: ${result['annual_contribution']:,.2f}",
            f"Assumed Return: {result['annual_return_pct']}  |  Current Tax Rate: {result['current_tax_rate']}  |  Retirement Tax Rate: {result['retirement_tax_rate']}",
            "",
            f"Traditional IRA → Future Value: ${result['traditional_future_value']:,.2f}  |  After-Tax Value: ${result['traditional_after_tax_value']:,.2f}",
            f"Roth IRA        → Future Value: ${result['roth_future_value']:,.2f}  |  After-Tax Value (tax-free): ${result['roth_after_tax_value']:,.2f}",
            "",
            f"Better Option: {result['better_option']} (difference: ${result['difference']:,.2f})",
            f"Note: {result['note']}",
        ]
        return "\n".join(lines)

    def _rmd_block(self, query: str) -> str:
        age = self._extract_age(query, default=75)
        balance = self._extract_dollar(query, default=500_000)
        result = calculate_rmd(balance, age)
        if not result["rmd_required"]:
            return f"--- RMD Check ---\n{result['message']}"
        lines = [
            "--- Required Minimum Distribution (RMD) Estimate ---",
            f"Age: {result['age']}  |  Account Balance: ${result['account_balance']:,.2f}",
            f"IRS Divisor: {result['irs_divisor']}",
            f"RMD Amount: ${result['rmd_amount']:,.2f} / year",
            f"Penalty if Missed: ${result['penalty_if_missed']:,.2f} (25% of RMD)",
            f"Note: {result['note']}",
        ]
        return "\n".join(lines)

    def _tlh_block(self, query: str) -> str:
        loss = self._extract_dollar(query, default=5_000)
        result = tax_loss_harvesting_savings(
            loss_amount=loss,
            capital_gains=loss * 0.8,
            marginal_rate=0.22,
        )
        lines = [
            "--- Tax-Loss Harvesting Illustration ---",
            f"Loss Harvested: ${result['loss_harvested']:,.2f}",
            f"Capital Gains Offset: ${result['gains_offset']:,.2f}",
            f"Ordinary Income Offset: ${result['ordinary_income_offset']:,.2f}",
            f"Excess Loss Carried Forward: ${result['excess_loss_carried_forward']:,.2f}",
            f"Estimated Tax Savings: ${result['estimated_tax_savings']:,.2f}",
            f"Note: {result['note']}",
        ]
        return "\n".join(lines)

    def _contribution_limits_block(self) -> str:
        limits = CONTRIBUTION_LIMITS
        lines = [
            "--- 2025 Contribution Limits (IRS Notice 2024-80) ---",
            f"401(k):                    ${limits['401k']:,}  (age 50+: ${limits['401k_catchup_50+']:,} | age 60-63: ${limits['401k_catchup_60_63']:,})",
            f"IRA (Traditional or Roth): ${limits['ira']:,}  (age 50+: ${limits['ira_catchup_50+']:,})",
            f"HSA (Individual):          ${limits['hsa_individual']:,}",
            f"HSA (Family):              ${limits['hsa_family']:,}  (age 55+: ${limits['hsa_catchup_55+']:,})",
            f"Note: The IRS adjusts limits annually for inflation. Verify at irs.gov for the current tax year.",
        ]
        return "\n".join(lines)

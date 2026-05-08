"""
Illustrative tax calculations for educational purposes only.
Figures based on 2025 US federal tax law (IRS Rev. Proc. 2024-40).
The IRS adjusts brackets annually for inflation — verify current-year figures
at irs.gov before making any financial decisions.
These are approximations — always consult a qualified tax professional.
"""

# Tax year used across all calculations and labels
TAX_YEAR = 2025

# 2025 Federal Income Tax Brackets (IRS Rev. Proc. 2024-40)
_BRACKETS = {
    "single": [
        (11_925,   0.10),
        (48_475,   0.12),
        (103_350,  0.22),
        (197_300,  0.24),
        (250_525,  0.32),
        (626_350,  0.35),
        (float("inf"), 0.37),
    ],
    "married_filing_jointly": [
        (23_850,   0.10),
        (96_950,   0.12),
        (206_700,  0.22),
        (394_600,  0.24),
        (501_050,  0.32),
        (751_600,  0.35),
        (float("inf"), 0.37),
    ],
    "head_of_household": [
        (17_000,   0.10),
        (64_850,   0.12),
        (103_350,  0.22),
        (197_300,  0.24),
        (250_500,  0.32),
        (626_350,  0.35),
        (float("inf"), 0.37),
    ],
}

# 2025 Standard Deductions
_STANDARD_DEDUCTIONS = {
    "single":                   15_000,
    "married_filing_jointly":   30_000,
    "head_of_household":        22_500,
}

# 2025 Long-Term Capital Gains Rates
_LTCG_BRACKETS = {
    "single": [
        (48_350,   0.00),
        (533_400,  0.15),
        (float("inf"), 0.20),
    ],
    "married_filing_jointly": [
        (96_700,   0.00),
        (600_050,  0.15),
        (float("inf"), 0.20),
    ],
}

# 2025 Contribution Limits (IRS Notice 2024-80)
CONTRIBUTION_LIMITS = {
    "401k":               23_500,
    "401k_catchup_50+":   31_000,
    "401k_catchup_60_63": 34_750,  # SECURE 2.0: enhanced catch-up ages 60-63
    "ira":                 7_000,
    "ira_catchup_50+":     8_000,
    "hsa_individual":      4_300,
    "hsa_family":          8_550,
    "hsa_catchup_55+":     5_300,
}

# RMD Uniform Lifetime Table (age → divisor) — simplified excerpt
_RMD_DIVISORS = {
    73: 26.5, 74: 25.5, 75: 24.6, 76: 23.7, 77: 22.9,
    78: 22.0, 79: 21.1, 80: 20.2, 81: 19.4, 82: 18.5,
    83: 17.7, 84: 16.8, 85: 16.0, 86: 15.2, 87: 14.4,
    88: 13.7, 89: 12.9, 90: 12.2,
}


def calculate_income_tax(
    gross_income: float,
    filing_status: str = "single",
    use_standard_deduction: bool = True,
    itemized_deductions: float = 0.0,
) -> dict:
    """
    Calculates illustrative 2024 federal income tax.

    Returns marginal rate, effective rate, tax owed, and bracket breakdown.
    """
    filing_status = filing_status.lower().replace(" ", "_")
    if filing_status not in _BRACKETS:
        filing_status = "single"

    deduction = max(
        _STANDARD_DEDUCTIONS.get(filing_status, 14_600) if use_standard_deduction else 0,
        itemized_deductions,
    )
    taxable_income = max(0, gross_income - deduction)

    brackets = _BRACKETS[filing_status]
    total_tax = 0.0
    bracket_breakdown = []
    prev_limit = 0.0

    for limit, rate in brackets:
        if taxable_income <= prev_limit:
            break
        taxable_in_bracket = min(taxable_income, limit) - prev_limit
        tax_in_bracket = taxable_in_bracket * rate
        total_tax += tax_in_bracket
        bracket_breakdown.append({
            "bracket": f"${prev_limit:,.0f} – {'∞' if limit == float('inf') else f'${limit:,.0f}'}",
            "rate": f"{rate*100:.0f}%",
            "income_in_bracket": round(taxable_in_bracket, 2),
            "tax_in_bracket": round(tax_in_bracket, 2),
        })
        prev_limit = limit

    marginal_rate = next(
        rate for limit, rate in brackets if taxable_income <= limit
    )
    effective_rate = total_tax / gross_income if gross_income > 0 else 0

    return {
        "gross_income": gross_income,
        "deduction_used": deduction,
        "taxable_income": round(taxable_income, 2),
        "total_tax": round(total_tax, 2),
        "marginal_rate": f"{marginal_rate*100:.0f}%",
        "effective_rate": f"{effective_rate*100:.1f}%",
        "take_home": round(gross_income - total_tax, 2),
        "bracket_breakdown": bracket_breakdown,
        "filing_status": filing_status,
        "note": "Federal income tax only. Does not include state taxes, FICA, or AMT.",
    }


def calculate_capital_gains_tax(
    gain: float,
    holding_period_months: int,
    annual_income: float,
    filing_status: str = "single",
) -> dict:
    """
    Calculates illustrative capital gains tax (short-term vs long-term).
    """
    is_long_term = holding_period_months > 12
    filing_status = filing_status.lower().replace(" ", "_")

    if not is_long_term:
        # Short-term: taxed as ordinary income — use marginal bracket
        income_tax = calculate_income_tax(annual_income + gain, filing_status)
        base_tax = calculate_income_tax(annual_income, filing_status)
        tax_owed = income_tax["total_tax"] - base_tax["total_tax"]
        rate_label = income_tax["marginal_rate"]
        tax_type = "Short-term (ordinary income rate)"
    else:
        # Long-term: preferential rates
        ltcg_brackets = _LTCG_BRACKETS.get(filing_status, _LTCG_BRACKETS["single"])
        ltcg_rate = next(
            rate for limit, rate in ltcg_brackets if annual_income <= limit
        )
        tax_owed = gain * ltcg_rate
        rate_label = f"{ltcg_rate*100:.0f}%"
        tax_type = "Long-term (preferential rate)"

    return {
        "gain": gain,
        "holding_period_months": holding_period_months,
        "tax_type": tax_type,
        "rate": rate_label,
        "tax_owed": round(tax_owed, 2),
        "after_tax_gain": round(gain - tax_owed, 2),
        "savings_vs_short_term": None,  # populated below for long-term
        "note": "Federal only. State capital gains taxes vary.",
    }


def compare_roth_vs_traditional(
    annual_contribution: float,
    years: int,
    annual_return: float = 0.07,
    current_tax_rate: float = 0.22,
    retirement_tax_rate: float = 0.22,
) -> dict:
    """
    Illustrates the after-tax value difference between Roth IRA and Traditional IRA.
    """
    # Traditional: contribute pre-tax, withdraw taxed
    fv_traditional = annual_contribution * (((1 + annual_return) ** years - 1) / annual_return)
    after_tax_traditional = fv_traditional * (1 - retirement_tax_rate)
    tax_saved_now = annual_contribution * current_tax_rate * years

    # Roth: contribute after-tax, withdraw tax-free
    after_tax_contribution = annual_contribution * (1 - current_tax_rate)
    fv_roth = after_tax_contribution * (((1 + annual_return) ** years - 1) / annual_return)
    after_tax_roth = fv_roth  # no tax on withdrawal

    better = "Roth IRA" if after_tax_roth > after_tax_traditional else "Traditional IRA"
    if abs(after_tax_roth - after_tax_traditional) < 100:
        better = "About equal"

    return {
        "annual_contribution": annual_contribution,
        "years": years,
        "annual_return_pct": f"{annual_return*100:.1f}%",
        "current_tax_rate": f"{current_tax_rate*100:.0f}%",
        "retirement_tax_rate": f"{retirement_tax_rate*100:.0f}%",
        "traditional_future_value": round(fv_traditional, 2),
        "traditional_after_tax_value": round(after_tax_traditional, 2),
        "roth_future_value": round(fv_roth, 2),
        "roth_after_tax_value": round(after_tax_roth, 2),
        "better_option": better,
        "difference": round(abs(after_tax_roth - after_tax_traditional), 2),
        "note": (
            "Roth wins if retirement tax rate >= current rate. "
            "Traditional wins if retirement tax rate is lower."
        ),
    }


def calculate_rmd(account_balance: float, age: int) -> dict:
    """
    Calculates Required Minimum Distribution for a given age and balance.
    RMDs must begin at age 73 (SECURE 2.0 Act).
    """
    if age < 73:
        return {
            "age": age,
            "rmd_required": False,
            "message": f"RMDs begin at age 73. You have {73 - age} years before RMDs are required.",
        }

    divisor = _RMD_DIVISORS.get(age, _RMD_DIVISORS.get(90, 12.2))
    rmd_amount = account_balance / divisor

    return {
        "age": age,
        "account_balance": account_balance,
        "irs_divisor": divisor,
        "rmd_amount": round(rmd_amount, 2),
        "rmd_required": True,
        "penalty_if_missed": round(rmd_amount * 0.25, 2),   # 25% penalty (SECURE 2.0)
        "note": "Based on IRS Uniform Lifetime Table. Consult a tax advisor for accuracy.",
    }


def tax_loss_harvesting_savings(
    loss_amount: float,
    capital_gains: float,
    marginal_rate: float,
    is_long_term_gains: bool = True,
) -> dict:
    """
    Illustrates potential tax savings from harvesting a capital loss.
    """
    offset = min(loss_amount, capital_gains)
    excess_loss = max(0, loss_amount - capital_gains)
    ordinary_income_offset = min(excess_loss, 3_000)  # max $3k/year against ordinary income

    rate = 0.15 if is_long_term_gains else marginal_rate
    gains_savings = offset * rate
    income_savings = ordinary_income_offset * marginal_rate
    total_savings = gains_savings + income_savings

    return {
        "loss_harvested": loss_amount,
        "gains_offset": offset,
        "excess_loss_carried_forward": max(0, excess_loss - 3_000),
        "ordinary_income_offset": ordinary_income_offset,
        "estimated_tax_savings": round(total_savings, 2),
        "note": (
            "Wash-sale rule: do not repurchase substantially identical securities "
            "within 30 days before or after the sale."
        ),
    }

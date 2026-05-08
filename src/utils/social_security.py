"""
Social Security benefit estimator.

Uses the SSA's bend-point formula to approximate monthly benefits based on
career earnings. This is educational — actual benefits depend on full
35-year earnings history from ssa.gov.

Reference: https://www.ssa.gov/oact/cola/bendpoints.html
"""

# 2024 SSA bend points (updated annually by SSA)
_BEND_POINT_1 = 1_174   # monthly AIME
_BEND_POINT_2 = 7_078   # monthly AIME

# Multipliers
_RATE_BELOW_BP1  = 0.90
_RATE_BP1_TO_BP2 = 0.32
_RATE_ABOVE_BP2  = 0.15

# Full Retirement Age (FRA) by birth year
_FRA_TABLE = {
    1954: 66,
    1955: 66.17,
    1956: 66.33,
    1957: 66.50,
    1958: 66.67,
    1959: 66.83,
}
_FRA_DEFAULT = 67  # for birth year 1960+


def get_full_retirement_age(birth_year: int) -> float:
    return _FRA_TABLE.get(birth_year, _FRA_DEFAULT)


def estimate_aime(annual_income: float) -> float:
    """
    Estimates Average Indexed Monthly Earnings (AIME) from current annual income.
    Assumes income has been roughly consistent over the career.
    """
    return annual_income / 12


def calculate_pia(aime: float) -> float:
    """
    Calculates Primary Insurance Amount (PIA) using SSA bend-point formula.
    PIA is the monthly benefit at Full Retirement Age.
    """
    if aime <= _BEND_POINT_1:
        return aime * _RATE_BELOW_BP1
    elif aime <= _BEND_POINT_2:
        return (
            _BEND_POINT_1 * _RATE_BELOW_BP1
            + (aime - _BEND_POINT_1) * _RATE_BP1_TO_BP2
        )
    else:
        return (
            _BEND_POINT_1 * _RATE_BELOW_BP1
            + (_BEND_POINT_2 - _BEND_POINT_1) * _RATE_BP1_TO_BP2
            + (aime - _BEND_POINT_2) * _RATE_ABOVE_BP2
        )


def adjust_for_claiming_age(pia: float, claiming_age: int, birth_year: int) -> float:
    """
    Adjusts PIA based on when the user claims Social Security:
    - Before FRA: benefit reduced (up to 30% reduction at age 62)
    - After FRA:  benefit increased 8% per year up to age 70
    """
    fra = get_full_retirement_age(birth_year)
    diff = claiming_age - fra  # negative = early, positive = delayed

    if diff == 0:
        return pia
    elif diff < 0:
        # Early claiming: reduce by ~6.67%/year for first 3 years, 5%/year beyond
        years_early = abs(diff)
        reduction = min(years_early, 3) * 0.0667 + max(0, years_early - 3) * 0.05
        return pia * (1 - reduction)
    else:
        # Delayed claiming: 8% per year past FRA up to age 70
        years_delayed = min(diff, 70 - fra)
        return pia * (1 + years_delayed * 0.08)


def estimate_monthly_benefit(
    annual_income: float,
    current_age: int,
    claiming_age: int,
    birth_year: int | None = None,
) -> dict:
    """
    Full Social Security benefit estimate.

    Args:
        annual_income: Current gross annual income (used to estimate AIME)
        current_age:   User's current age
        claiming_age:  Age at which they plan to claim SS (62–70)
        birth_year:    Birth year for FRA lookup (derived from current_age if None)

    Returns:
        dict with monthly_benefit, pia, aime, fra, claiming_age, adjustment_note
    """
    import datetime
    if birth_year is None:
        birth_year = datetime.date.today().year - current_age

    claiming_age = max(62, min(70, claiming_age))
    fra = get_full_retirement_age(birth_year)
    aime = estimate_aime(annual_income)
    pia = calculate_pia(aime)
    monthly_benefit = adjust_for_claiming_age(pia, claiming_age, birth_year)

    if claiming_age < fra:
        note = f"Claiming {fra - claiming_age:.1f} years early reduces benefit vs FRA."
    elif claiming_age > fra:
        note = f"Delaying {claiming_age - fra:.1f} years past FRA increases benefit by ~{(claiming_age - fra) * 8:.0f}%."
    else:
        note = "Claiming at Full Retirement Age — full PIA benefit."

    return {
        "monthly_benefit": round(monthly_benefit, 2),
        "annual_benefit": round(monthly_benefit * 12, 2),
        "pia": round(pia, 2),
        "aime": round(aime, 2),
        "fra": fra,
        "claiming_age": claiming_age,
        "adjustment_note": note,
    }

"""
Retirement goal projection calculations.
All functions are pure — no I/O, no API calls — for easy testing.
"""
from dataclasses import dataclass, field
from typing import Optional


# Expected annual real returns by risk profile
_RETURN_RATES = {
    "conservative": 0.04,
    "moderate":     0.06,
    "aggressive":   0.08,
}

# State cost-of-living index relative to national average (100 = average)
# Source: Missouri Economic Research and Information Center (MERIC)
_STATE_COL_INDEX = {
    "AL": 88.0,  "AK": 127.1, "AZ": 103.0, "AR": 87.0,  "CA": 138.5,
    "CO": 105.7, "CT": 118.9, "DE": 103.8, "FL": 100.9, "GA": 91.4,
    "HI": 179.6, "ID": 97.4,  "IL": 97.5,  "IN": 91.4,  "IA": 91.1,
    "KS": 90.3,  "KY": 88.7,  "LA": 93.3,  "ME": 111.5, "MD": 120.8,
    "MA": 135.3, "MI": 93.8,  "MN": 99.4,  "MS": 84.8,  "MO": 89.4,
    "MT": 104.0, "NE": 91.7,  "NV": 102.0, "NH": 117.6, "NJ": 125.1,
    "NM": 94.1,  "NY": 139.1, "NC": 96.2,  "ND": 96.2,  "OH": 92.2,
    "OK": 88.8,  "OR": 113.7, "PA": 100.5, "RI": 118.9, "SC": 96.4,
    "SD": 94.0,  "TN": 91.5,  "TX": 95.1,  "UT": 103.0, "VT": 117.7,
    "VA": 103.7, "WA": 116.3, "WV": 88.4,  "WI": 96.3,  "WY": 99.1,
    "DC": 158.8,
}


@dataclass
class RetirementProfile:
    # Personal
    name: str
    current_age: int
    retirement_age: int
    state: str
    zip_code: str

    # Income
    annual_income: float
    income_growth_rate: float = 0.03

    # Current savings
    balance_401k: float = 0.0
    balance_roth_ira: float = 0.0
    balance_traditional_ira: float = 0.0
    balance_other_savings: float = 0.0

    # Monthly contributions
    monthly_contrib_401k: float = 0.0
    monthly_contrib_roth_ira: float = 0.0
    monthly_contrib_other: float = 0.0

    # Retirement income needs
    monthly_expenses_today: float = 0.0
    monthly_income_needed_retirement: float = 0.0

    # Social Security
    ss_claiming_age: int = 67

    # Other retirement income
    monthly_pension: float = 0.0
    monthly_rental_income: float = 0.0
    monthly_parttime_income: float = 0.0

    # Investment
    risk_appetite: str = "moderate"   # conservative | moderate | aggressive
    inflation_rate: float = 0.03

    @property
    def years_to_retirement(self) -> int:
        return max(0, self.retirement_age - self.current_age)

    @property
    def total_current_savings(self) -> float:
        return (
            self.balance_401k
            + self.balance_roth_ira
            + self.balance_traditional_ira
            + self.balance_other_savings
        )

    @property
    def total_monthly_contribution(self) -> float:
        return (
            self.monthly_contrib_401k
            + self.monthly_contrib_roth_ira
            + self.monthly_contrib_other
        )

    @property
    def col_index(self) -> float:
        return _STATE_COL_INDEX.get(self.state.upper(), 100.0)

    @property
    def col_adjusted_monthly_need(self) -> float:
        """Monthly income needed adjusted for state cost of living."""
        return self.monthly_income_needed_retirement * (self.col_index / 100)

    @property
    def annual_return_rate(self) -> float:
        return _RETURN_RATES.get(self.risk_appetite.lower(), 0.06)


@dataclass
class RetirementProjection:
    profile: RetirementProfile
    projected_savings_at_retirement: float
    ss_monthly_benefit: float
    ss_annual_benefit: float
    total_monthly_income_at_retirement: float
    monthly_gap: float                       # positive = surplus, negative = shortfall
    years_savings_last: float                # how many years savings will last
    yearly_breakdown: list[dict]             # year-by-year projection for chart
    is_on_track: bool
    corpus_needed: float                     # total corpus needed using 4% rule


def project_savings(profile: RetirementProfile) -> float:
    """
    Projects total savings at retirement using future value of:
    - Current lump-sum savings (compound growth)
    - Regular monthly contributions (annuity formula)
    """
    r = profile.annual_return_rate
    n = profile.years_to_retirement
    monthly_r = r / 12
    months = n * 12

    # Future value of current savings
    fv_lump = profile.total_current_savings * ((1 + r) ** n)

    # Future value of monthly contributions
    if monthly_r > 0:
        fv_contrib = profile.total_monthly_contribution * (
            ((1 + monthly_r) ** months - 1) / monthly_r
        )
    else:
        fv_contrib = profile.total_monthly_contribution * months

    return round(fv_lump + fv_contrib, 2)


def calculate_monthly_withdrawal(
    savings: float, years_in_retirement: int, annual_return: float
) -> float:
    """
    Calculates sustainable monthly withdrawal from a savings corpus
    using the present value of annuity formula.
    """
    monthly_r = annual_return / 12
    months = years_in_retirement * 12
    if monthly_r == 0:
        return savings / months if months > 0 else 0
    withdrawal = savings * monthly_r / (1 - (1 + monthly_r) ** -months)
    return round(withdrawal, 2)


def years_until_depletion(
    savings: float, monthly_withdrawal: float, annual_return: float
) -> float:
    """
    Estimates how many years the savings corpus will last given
    a monthly withdrawal amount and annual return rate.
    Returns float('inf') if corpus never depletes.
    """
    if monthly_withdrawal <= 0:
        return float("inf")
    monthly_r = annual_return / 12
    if monthly_r == 0:
        return savings / (monthly_withdrawal * 12)
    try:
        import math
        ratio = monthly_withdrawal / (monthly_r * savings)
        if ratio >= 1:
            return 0.0
        years = -math.log(1 - ratio) / math.log(1 + monthly_r) / 12
        return round(years, 1)
    except (ValueError, ZeroDivisionError):
        return float("inf")


def build_yearly_breakdown(
    profile: RetirementProfile,
    projected_savings: float,
    ss_monthly: float,
) -> list[dict]:
    """
    Builds a year-by-year income vs expense projection table
    for the chart, from retirement age to age 90.
    """
    MAX_AGE = 90
    rows = []
    savings = projected_savings
    monthly_r = profile.annual_return_rate / 12
    inflation = profile.inflation_rate

    monthly_need = profile.col_adjusted_monthly_need
    monthly_other = (
        profile.monthly_pension
        + profile.monthly_rental_income
        + profile.monthly_parttime_income
    )

    for age in range(profile.retirement_age, MAX_AGE + 1):
        year = age - profile.retirement_age

        # SS kicks in at claiming age
        ss = ss_monthly if age >= profile.ss_claiming_age else 0.0

        # Inflation-adjusted monthly need
        inflated_need = monthly_need * ((1 + inflation) ** year)

        # Income gap to cover from savings
        covered_by_other = ss + monthly_other
        gap = max(0, inflated_need - covered_by_other)

        # Monthly return on remaining savings
        monthly_return = savings * monthly_r
        savings_withdrawal = min(gap, savings / 12 + monthly_return)
        savings = max(0, savings - gap + monthly_return)

        rows.append({
            "age": age,
            "year": year,
            "savings_balance": round(savings, 2),
            "monthly_need": round(inflated_need, 2),
            "monthly_ss": round(ss, 2),
            "monthly_other_income": round(monthly_other, 2),
            "monthly_from_savings": round(savings_withdrawal, 2),
            "monthly_total_income": round(covered_by_other + savings_withdrawal, 2),
            "monthly_surplus_deficit": round(
                covered_by_other + savings_withdrawal - inflated_need, 2
            ),
        })

        if savings <= 0 and gap > 0:
            # Savings depleted — fill rest with zeros
            for remaining_age in range(age + 1, MAX_AGE + 1):
                r_year = remaining_age - profile.retirement_age
                r_need = monthly_need * ((1 + inflation) ** r_year)
                r_ss = ss_monthly if remaining_age >= profile.ss_claiming_age else 0.0
                rows.append({
                    "age": remaining_age,
                    "year": r_year,
                    "savings_balance": 0.0,
                    "monthly_need": round(r_need, 2),
                    "monthly_ss": round(r_ss, 2),
                    "monthly_other_income": round(monthly_other, 2),
                    "monthly_from_savings": 0.0,
                    "monthly_total_income": round(r_ss + monthly_other, 2),
                    "monthly_surplus_deficit": round(r_ss + monthly_other - r_need, 2),
                })
            break

    return rows


def run_projection(
    profile: RetirementProfile, ss_monthly_benefit: float
) -> RetirementProjection:
    """Entry point — runs all calculations and returns a RetirementProjection."""
    projected_savings = project_savings(profile)

    # Corpus needed using 4% rule
    annual_need = profile.col_adjusted_monthly_need * 12
    annual_guaranteed = (ss_monthly_benefit + profile.monthly_pension) * 12
    annual_gap = max(0, annual_need - annual_guaranteed)
    corpus_needed = annual_gap / 0.04 if annual_gap > 0 else 0

    # Monthly income breakdown at retirement
    monthly_from_savings = calculate_monthly_withdrawal(
        projected_savings,
        years_in_retirement=max(1, 90 - profile.retirement_age),
        annual_return=profile.annual_return_rate,
    )
    total_monthly = (
        ss_monthly_benefit
        + profile.monthly_pension
        + profile.monthly_rental_income
        + profile.monthly_parttime_income
        + monthly_from_savings
    )
    monthly_gap = total_monthly - profile.col_adjusted_monthly_need

    savings_last = years_until_depletion(
        projected_savings,
        max(0, profile.col_adjusted_monthly_need - ss_monthly_benefit
            - profile.monthly_pension - profile.monthly_rental_income
            - profile.monthly_parttime_income),
        profile.annual_return_rate,
    )

    yearly_breakdown = build_yearly_breakdown(profile, projected_savings, ss_monthly_benefit)
    is_on_track = projected_savings >= corpus_needed

    return RetirementProjection(
        profile=profile,
        projected_savings_at_retirement=projected_savings,
        ss_monthly_benefit=round(ss_monthly_benefit, 2),
        ss_annual_benefit=round(ss_monthly_benefit * 12, 2),
        total_monthly_income_at_retirement=round(total_monthly, 2),
        monthly_gap=round(monthly_gap, 2),
        years_savings_last=savings_last,
        yearly_breakdown=yearly_breakdown,
        is_on_track=is_on_track,
        corpus_needed=round(corpus_needed, 2),
    )


def get_col_index(state: str) -> float:
    return _STATE_COL_INDEX.get(state.upper(), 100.0)


# ZIP prefix → state abbreviation mapping (USPS ZIP allocation)
# Each entry covers a range of 3-digit prefixes inclusive.
_ZIP_PREFIX_STATE: list[tuple[range, str]] = [
    (range(  0,   3), "CT"),  # 00x–02x shared CT/MA/RI; 006 PR handled below
    (range(  3,   5), "NH"),
    (range(  5,   6), "VT"),
    (range(  6,  10), "MA"),
    (range( 10,  12), "RI"),
    (range( 12,  15), "NY"),  # corrected below — 100–149 NY
    # Expanded NY block
    (range(100, 150), "NY"),
    (range( 15,  20), "PA"),
    (range(150, 200), "PA"),
    (range( 20,  21), "DC"),
    (range(200, 205), "DC"),
    (range(205, 206), "DC"),
    (range(206, 213), "MD"),
    (range(213, 220), "VA"),
    (range(220, 246), "VA"),
    (range(246, 248), "WV"),
    (range(248, 268), "WV"),
    (range(268, 270), "NC"),
    (range(270, 290), "NC"),
    (range(290, 300), "SC"),
    (range(300, 320), "GA"),
    (range(320, 340), "FL"),
    (range(340, 342), "FL"),
    (range(342, 350), "AL"),
    (range(350, 370), "AL"),
    (range(370, 380), "TN"),
    (range(380, 385), "TN"),
    (range(385, 390), "MS"),
    (range(390, 400), "MS"),
    (range(400, 420), "KY"),
    (range(420, 430), "OH"),
    (range(430, 460), "OH"),
    (range(460, 480), "IN"),
    (range(480, 500), "MI"),
    (range(500, 528), "IA"),
    (range(528, 530), "IA"),
    (range(530, 532), "WI"),
    (range(532, 535), "WI"),
    (range(535, 537), "WI"),
    (range(537, 540), "WI"),
    (range(540, 550), "MN"),
    (range(550, 568), "MN"),
    (range(570, 578), "SD"),
    (range(580, 589), "ND"),
    (range(590, 600), "MT"),
    (range(600, 630), "IL"),
    (range(630, 658), "MO"),
    (range(660, 680), "KS"),
    (range(680, 694), "NE"),
    (range(700, 715), "LA"),
    (range(716, 718), "AR"),
    (range(718, 730), "AR"),
    (range(730, 750), "OK"),
    (range(750, 800), "TX"),
    (range(800, 816), "CO"),
    (range(820, 832), "WY"),
    (range(832, 839), "ID"),
    (range(840, 848), "UT"),
    (range(850, 866), "AZ"),
    (range(870, 885), "NM"),
    (range(889, 899), "NV"),
    (range(900, 962), "CA"),
    (range(970, 980), "OR"),
    (range(980, 995), "WA"),
    (range(995, 999), "AK"),
    (range(967, 968), "HI"),
    (range(968, 970), "HI"),
    (range(  0,   1), "CT"),   # 000–009
]

# Sparse overrides for specific 3-digit prefixes that break the range patterns
_ZIP_PREFIX_OVERRIDE: dict[int, str] = {
    6: "PR",   # 006xx Puerto Rico
    9: "MA",   # 009xx APO/FPO — treat as MA fallback
    20: "DC",
    21: "MD",
    22: "VA",
    23: "VA",
    24: "VA",
    25: "WV",
    26: "WV",
    27: "NC",
    28: "NC",
    29: "SC",
    56: "MN",
    57: "SD",
    58: "ND",
    59: "MT",
    63: "MO",
    64: "MO",
    65: "MO",
    66: "KS",
    67: "KS",
    68: "NE",
    69: "NE",
    71: "LA",
    72: "AR",
    73: "OK",
    74: "OK",
    75: "TX",
    76: "TX",
    77: "TX",
    78: "TX",
    79: "TX",
    80: "CO",
    81: "CO",
    82: "WY",
    83: "ID",
    84: "UT",
    85: "AZ",
    86: "AZ",
    87: "NM",
    88: "NM",
    89: "NV",
    90: "CA",
    91: "CA",
    92: "CA",
    93: "CA",
    94: "CA",
    95: "CA",
    96: "CA",
    97: "OR",
    98: "WA",
    99: "WA",
}

# Authoritative 3-digit prefix → state table (covers all 50 states + DC)
_ZIP3_STATE: dict[int, str] = {
    # Connecticut
    **{p: "CT" for p in [  0,  1,  2,  6]},
    # Massachusetts
    **{p: "MA" for p in list(range(10, 28)) + [  3]},
    # Rhode Island
    **{p: "RI" for p in [28, 29]},
    # New Hampshire
    **{p: "NH" for p in list(range(30, 40))},
    # Maine
    **{p: "ME" for p in list(range(39, 50))},
    # Vermont
    **{p: "VT" for p in list(range(50, 60))},
    # New York (100–149)
    **{p: "NY" for p in list(range(100, 150))},
    # New Jersey
    **{p: "NJ" for p in list(range(70, 90))},
    # Pennsylvania
    **{p: "PA" for p in list(range(150, 200))},
    # Delaware
    197: "DE", 198: "DE", 199: "DE",
    # Maryland
    **{p: "MD" for p in list(range(206, 213))},
    # DC
    200: "DC", 201: "DC", 202: "DC", 203: "DC", 204: "DC", 205: "DC",
    # Virginia
    **{p: "VA" for p in list(range(220, 246))},
    # West Virginia
    **{p: "WV" for p in list(range(246, 270))},
    # North Carolina
    **{p: "NC" for p in list(range(270, 290))},
    # South Carolina
    **{p: "SC" for p in list(range(290, 300))},
    # Georgia
    **{p: "GA" for p in list(range(300, 320))},
    # Florida
    **{p: "FL" for p in list(range(320, 350))},
    # Alabama
    **{p: "AL" for p in list(range(350, 370))},
    # Tennessee
    **{p: "TN" for p in list(range(370, 385))},
    # Mississippi
    **{p: "MS" for p in list(range(385, 400))},
    # Kentucky
    **{p: "KY" for p in list(range(400, 428))},
    # Ohio
    **{p: "OH" for p in list(range(430, 460))},
    # Indiana
    **{p: "IN" for p in list(range(460, 480))},
    # Michigan
    **{p: "MI" for p in list(range(480, 500))},
    # Iowa
    **{p: "IA" for p in list(range(500, 530))},
    # Wisconsin
    **{p: "WI" for p in list(range(530, 550))},
    # Minnesota
    **{p: "MN" for p in list(range(550, 570))},
    # South Dakota
    **{p: "SD" for p in list(range(570, 580))},
    # North Dakota
    **{p: "ND" for p in list(range(580, 590))},
    # Montana
    **{p: "MT" for p in list(range(590, 600))},
    # Illinois
    **{p: "IL" for p in list(range(600, 630))},
    # Missouri
    **{p: "MO" for p in list(range(630, 660))},
    # Kansas
    **{p: "KS" for p in list(range(660, 680))},
    # Nebraska
    **{p: "NE" for p in list(range(680, 700))},
    # Louisiana
    **{p: "LA" for p in list(range(700, 720))},
    # Arkansas
    **{p: "AR" for p in list(range(716, 730))},
    # Oklahoma
    **{p: "OK" for p in list(range(730, 750))},
    # Texas
    **{p: "TX" for p in list(range(750, 800))},
    # Colorado
    **{p: "CO" for p in list(range(800, 820))},
    # Wyoming
    **{p: "WY" for p in list(range(820, 832))},
    # Idaho
    **{p: "ID" for p in list(range(832, 840))},
    # Utah
    **{p: "UT" for p in list(range(840, 850))},
    # Arizona
    **{p: "AZ" for p in list(range(850, 870))},
    # New Mexico
    **{p: "NM" for p in list(range(870, 890))},
    # Nevada
    **{p: "NV" for p in list(range(889, 900))},
    # California
    **{p: "CA" for p in list(range(900, 967))},
    # Hawaii
    **{p: "HI" for p in list(range(967, 970))},
    # Oregon
    **{p: "OR" for p in list(range(970, 980))},
    # Washington
    **{p: "WA" for p in list(range(980, 995))},
    # Alaska
    **{p: "AK" for p in list(range(995, 1000))},
}


def lookup_state_from_zip(zip_code: str) -> tuple[str, str]:
    """
    Returns (state_abbr, 'Unknown') for a US ZIP code using a built-in
    3-digit prefix table — no external library required.
    Falls back to ('Unknown', 'Unknown') for invalid or unrecognised codes.
    """
    try:
        digits = zip_code.strip().split("-")[0]  # handle ZIP+4 like 60601-1234
        if len(digits) < 3 or not digits.isdigit():
            return "Unknown", "Unknown"
        prefix = int(digits[:3])
        state = _ZIP3_STATE.get(prefix)
        if state:
            return state, "Unknown"
    except Exception:
        pass
    return "Unknown", "Unknown"

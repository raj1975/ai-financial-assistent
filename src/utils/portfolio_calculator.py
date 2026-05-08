"""
Portfolio calculation utilities.
All functions are pure (no LLM, API, or network calls) for easy testing.
"""
from dataclasses import dataclass, field


@dataclass
class Holding:
    ticker: str
    shares: float
    current_price: float
    purchase_price: float = 0.0
    sector: str = "Unknown"        # Populated from S&P 500 loader or yfinance

    @property
    def current_value(self) -> float:
        return self.shares * self.current_price

    @property
    def gain_loss(self) -> float:
        if self.purchase_price <= 0:
            return 0.0
        return (self.current_price - self.purchase_price) * self.shares

    @property
    def gain_loss_pct(self) -> float:
        if self.purchase_price <= 0:
            return 0.0
        return ((self.current_price - self.purchase_price) / self.purchase_price) * 100


@dataclass
class PortfolioMetrics:
    total_value: float
    holdings: list[Holding]
    allocations: dict[str, float]           # ticker → % of portfolio
    sector_allocations: dict[str, float]    # sector → % of portfolio
    total_gain_loss: float
    total_gain_loss_pct: float
    diversification_score: float            # 0–100
    risk_level: str                         # Conservative / Moderate / Aggressive
    risk_score: float                       # 0–100


def calculate_metrics(holdings: list[Holding]) -> PortfolioMetrics:
    """Computes all portfolio metrics from a list of Holding objects."""
    if not holdings:
        return PortfolioMetrics(
            total_value=0, holdings=[], allocations={}, sector_allocations={},
            total_gain_loss=0, total_gain_loss_pct=0,
            diversification_score=0, risk_level="Unknown", risk_score=0,
        )

    total_value = sum(h.current_value for h in holdings)

    # Per-ticker allocation (%)
    allocations = {
        h.ticker: round((h.current_value / total_value) * 100, 2)
        for h in holdings
    }

    # Sector allocation using real sector data from S&P 500 / yfinance
    sector_values: dict[str, float] = {}
    for h in holdings:
        sector_values[h.sector] = sector_values.get(h.sector, 0) + h.current_value
    sector_allocations = {
        k: round((v / total_value) * 100, 2)
        for k, v in sector_values.items()
    }

    # Gain / loss
    total_cost = sum(h.shares * h.purchase_price for h in holdings if h.purchase_price > 0)
    total_gain_loss = sum(h.gain_loss for h in holdings)
    total_gain_loss_pct = (total_gain_loss / total_cost * 100) if total_cost > 0 else 0.0

    diversification_score = _diversification_score(holdings, sector_allocations)
    risk_score = _risk_score(holdings, sector_allocations)
    risk_level = _risk_level(risk_score)

    return PortfolioMetrics(
        total_value=round(total_value, 2),
        holdings=holdings,
        allocations=allocations,
        sector_allocations=sector_allocations,
        total_gain_loss=round(total_gain_loss, 2),
        total_gain_loss_pct=round(total_gain_loss_pct, 2),
        diversification_score=round(diversification_score, 1),
        risk_level=risk_level,
        risk_score=round(risk_score, 1),
    )


def _diversification_score(
    holdings: list[Holding], sector_allocations: dict[str, float]
) -> float:
    """
    Scores diversification 0–100:
      - Number of holdings  → up to 40 pts  (10+ holdings = full score)
      - Number of sectors   → up to 40 pts  (5+ sectors = full score)
      - Concentration penalty: largest single holding > 40% deducts up to 20 pts
    """
    holdings_score = min(len(holdings) / 10 * 40, 40)
    sector_score = min(len(sector_allocations) / 5 * 40, 40)

    total_val = sum(h.current_value for h in holdings)
    max_alloc_pct = max(h.current_value / total_val * 100 for h in holdings)
    concentration_penalty = max(0, (max_alloc_pct - 40) / 60 * 20)

    return max(0.0, holdings_score + sector_score - concentration_penalty)


def _risk_score(holdings: list[Holding], sector_allocations: dict[str, float]) -> float:
    """
    Risk score 0–100 based on sector composition.
    Bond/fixed-income sectors are low risk; equity sectors are higher risk.
    """
    LOW_RISK_SECTORS = {"Bond ETF", "Utilities", "Consumer Staples"}
    MED_RISK_SECTORS = {"Health Care", "Real Estate ETF", "Financials",
                        "Real Estate", "Industrials", "Commodity ETF"}

    score = 0.0
    for sector, pct in sector_allocations.items():
        if sector in LOW_RISK_SECTORS:
            score += pct * 0.2
        elif sector in MED_RISK_SECTORS:
            score += pct * 0.6
        else:
            score += pct * 1.0   # Equity, tech, etc.

    return min(score, 100.0)


def _risk_level(risk_score: float) -> str:
    if risk_score < 35:
        return "Conservative"
    if risk_score < 65:
        return "Moderate"
    return "Aggressive"


def format_metrics_summary(metrics: PortfolioMetrics) -> str:
    """Formats PortfolioMetrics into a readable text block for the LLM prompt."""
    lines = [
        f"Total Portfolio Value: ${metrics.total_value:,.2f}",
        f"Total Gain/Loss: ${metrics.total_gain_loss:,.2f} ({metrics.total_gain_loss_pct:+.2f}%)",
        f"Risk Level: {metrics.risk_level} (score: {metrics.risk_score}/100)",
        f"Diversification Score: {metrics.diversification_score}/100",
        "",
        "Holdings:",
    ]
    for h in metrics.holdings:
        gl = f" | P&L: {h.gain_loss_pct:+.1f}%" if h.purchase_price > 0 else ""
        lines.append(
            f"  {h.ticker} ({h.sector}): {metrics.allocations[h.ticker]:.1f}% | "
            f"${h.current_value:,.2f} | {h.shares} shares @ ${h.current_price:.2f}{gl}"
        )

    lines += ["", "Sector Breakdown:"]
    for sector, pct in sorted(metrics.sector_allocations.items(), key=lambda x: -x[1]):
        lines.append(f"  {sector}: {pct:.1f}%")

    return "\n".join(lines)

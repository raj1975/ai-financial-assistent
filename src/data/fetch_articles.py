"""
Fetches financial education articles from free public sources and appends
them to articles.json.

Usage:
    python -m src.data.fetch_articles --max 500

Sources:
    - Investopedia (via sitemap)
    - Bogleheads Wiki
    - SEC investor.gov
"""
import json
import time
import argparse
import logging
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import urljoin

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ARTICLES_PATH = Path(__file__).parent / "articles.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; FinanceAssistantBot/1.0; "
        "+https://github.com/yourusername/ai-finance-assistant)"
    )
}

# ---------------------------------------------------------------------------
# Source definitions
# Each source is a dict with:
#   urls      – list of article URLs to fetch directly
#   category  – RAG category tag
#   extractor – function(soup) -> str to extract body text
# ---------------------------------------------------------------------------

def _extract_investopedia(soup: BeautifulSoup) -> str:
    article = soup.find("div", {"id": "article-body_1-0"}) or soup.find("article")
    if not article:
        return ""
    for tag in article(["script", "style", "aside", "figure"]):
        tag.decompose()
    return " ".join(article.get_text(separator=" ").split())


def _extract_bogleheads(soup: BeautifulSoup) -> str:
    content = soup.find("div", {"id": "mw-content-text"})
    if not content:
        return ""
    for tag in content(["script", "style", "table", "sup"]):
        tag.decompose()
    return " ".join(content.get_text(separator=" ").split())


def _extract_investor_gov(soup: BeautifulSoup) -> str:
    content = (
        soup.find("div", class_="field-items")
        or soup.find("main")
        or soup.find("article")
    )
    if not content:
        return ""
    for tag in content(["script", "style", "nav", "footer"]):
        tag.decompose()
    return " ".join(content.get_text(separator=" ").split())


SOURCES = [
    # ---- Investopedia articles ----
    {
        "category": "stocks",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/s/stock.asp",
            "https://www.investopedia.com/terms/e/equity.asp",
            "https://www.investopedia.com/terms/d/dividend.asp",
            "https://www.investopedia.com/terms/p/price-earningsratio.asp",
            "https://www.investopedia.com/terms/m/marketcapitalization.asp",
            "https://www.investopedia.com/terms/b/bluechip.asp",
            "https://www.investopedia.com/terms/g/growthstock.asp",
            "https://www.investopedia.com/terms/v/valuestock.asp",
            "https://www.investopedia.com/terms/i/ipo.asp",
            "https://www.investopedia.com/terms/s/stocksplit.asp",
            "https://www.investopedia.com/terms/s/shortselling.asp",
            "https://www.investopedia.com/terms/e/eps.asp",
            "https://www.investopedia.com/terms/b/bookvalue.asp",
            "https://www.investopedia.com/terms/r/returnonequity.asp",
            "https://www.investopedia.com/terms/f/freecashflow.asp",
        ],
    },
    {
        "category": "bonds",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/b/bond.asp",
            "https://www.investopedia.com/terms/y/yield.asp",
            "https://www.investopedia.com/terms/d/duration.asp",
            "https://www.investopedia.com/terms/c/coupon.asp",
            "https://www.investopedia.com/terms/c/creditrating.asp",
            "https://www.investopedia.com/terms/t/treasurybond.asp",
            "https://www.investopedia.com/terms/m/municipalbond.asp",
            "https://www.investopedia.com/terms/j/junkbond.asp",
            "https://www.investopedia.com/terms/t/tips.asp",
            "https://www.investopedia.com/terms/y/yieldcurve.asp",
            "https://www.investopedia.com/terms/z/zero-couponbond.asp",
            "https://www.investopedia.com/terms/c/callable-bond.asp",
        ],
    },
    {
        "category": "etfs",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/e/etf.asp",
            "https://www.investopedia.com/terms/i/indexfund.asp",
            "https://www.investopedia.com/terms/e/expenseratio.asp",
            "https://www.investopedia.com/terms/s/sector-etf.asp",
            "https://www.investopedia.com/terms/l/leveraged-etf.asp",
            "https://www.investopedia.com/terms/b/bond-etf.asp",
            "https://www.investopedia.com/terms/c/commodity-etf.asp",
            "https://www.investopedia.com/terms/t/total-market-index.asp",
        ],
    },
    {
        "category": "mutual_funds",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/m/mutualfund.asp",
            "https://www.investopedia.com/terms/n/nav.asp",
            "https://www.investopedia.com/terms/t/target-date_fund.asp",
            "https://www.investopedia.com/terms/l/load.asp",
            "https://www.investopedia.com/terms/p/prospectus.asp",
            "https://www.investopedia.com/terms/a/activemanagement.asp",
            "https://www.investopedia.com/terms/p/passivemanagement.asp",
        ],
    },
    {
        "category": "portfolio",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/d/diversification.asp",
            "https://www.investopedia.com/terms/a/assetallocation.asp",
            "https://www.investopedia.com/terms/r/rebalancing.asp",
            "https://www.investopedia.com/terms/m/modernportfoliotheory.asp",
            "https://www.investopedia.com/terms/s/sharperatio.asp",
            "https://www.investopedia.com/terms/b/beta.asp",
            "https://www.investopedia.com/terms/a/alpha.asp",
            "https://www.investopedia.com/terms/s/standarddeviation.asp",
            "https://www.investopedia.com/terms/c/correlation.asp",
            "https://www.investopedia.com/terms/r/reit.asp",
            "https://www.investopedia.com/terms/e/efficientfrontier.asp",
            "https://www.investopedia.com/terms/r/risk-adjustedreturn.asp",
        ],
    },
    {
        "category": "tax",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/t/tax-advantaged.asp",
            "https://www.investopedia.com/terms/c/capital_gains_tax.asp",
            "https://www.investopedia.com/terms/1/401kplan.asp",
            "https://www.investopedia.com/terms/i/ira.asp",
            "https://www.investopedia.com/terms/r/rothira.asp",
            "https://www.investopedia.com/terms/h/hsa.asp",
            "https://www.investopedia.com/terms/t/taxgainlossharvesting.asp",
            "https://www.investopedia.com/terms/w/washsale.asp",
            "https://www.investopedia.com/terms/t/taxbracket.asp",
            "https://www.investopedia.com/terms/1/1031_exchange.asp",
            "https://www.investopedia.com/terms/d/depreciation.asp",
            "https://www.investopedia.com/terms/r/requiredminimumdistribution.asp",
            "https://www.investopedia.com/terms/b/backdoor-roth-ira.asp",
            "https://www.investopedia.com/terms/s/sep.asp",
        ],
    },
    {
        "category": "goals",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/r/risktolerance.asp",
            "https://www.investopedia.com/terms/f/four-percent-rule.asp",
            "https://www.investopedia.com/terms/n/networth.asp",
            "https://www.investopedia.com/terms/e/emergency_fund.asp",
            "https://www.investopedia.com/terms/r/retirement-planning.asp",
            "https://www.investopedia.com/terms/s/social-security-benefits.asp",
            "https://www.investopedia.com/terms/1/529plan.asp",
            "https://www.investopedia.com/terms/d/debt-avalanche.asp",
            "https://www.investopedia.com/terms/d/debt-snowball.asp",
            "https://www.investopedia.com/terms/f/financial-plan.asp",
            "https://www.investopedia.com/terms/l/lifeinsurance.asp",
            "https://www.investopedia.com/terms/w/will.asp",
        ],
    },
    {
        "category": "market",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/m/marketindex.asp",
            "https://www.investopedia.com/terms/b/bullmarket.asp",
            "https://www.investopedia.com/terms/b/bearmarket.asp",
            "https://www.investopedia.com/terms/m/marketcorrection.asp",
            "https://www.investopedia.com/terms/v/volatility.asp",
            "https://www.investopedia.com/terms/f/federalreservebank.asp",
            "https://www.investopedia.com/terms/i/inflation.asp",
            "https://www.investopedia.com/terms/g/gdp.asp",
            "https://www.investopedia.com/terms/r/recession.asp",
            "https://www.investopedia.com/terms/s/sector-rotation.asp",
            "https://www.investopedia.com/terms/m/momentum_investing.asp",
            "https://www.investopedia.com/terms/t/technicalanalysis.asp",
            "https://www.investopedia.com/terms/f/fundamentalanalysis.asp",
            "https://www.investopedia.com/terms/m/marketsentiment.asp",
            "https://www.investopedia.com/terms/v/vix.asp",
        ],
    },
    {
        "category": "fundamentals",
        "extractor": _extract_investopedia,
        "urls": [
            "https://www.investopedia.com/terms/c/compoundinterest.asp",
            "https://www.investopedia.com/terms/t/timevalueofmoney.asp",
            "https://www.investopedia.com/terms/d/dollarcostaveraging.asp",
            "https://www.investopedia.com/terms/r/ruleof72.asp",
            "https://www.investopedia.com/terms/l/liquidity.asp",
            "https://www.investopedia.com/terms/o/opportunitycost.asp",
            "https://www.investopedia.com/terms/b/behavioralfinance.asp",
            "https://www.investopedia.com/terms/r/roboadvisor-roboadviser.asp",
            "https://www.investopedia.com/terms/f/financialliteracy.asp",
            "https://www.investopedia.com/terms/b/budget.asp",
            "https://www.investopedia.com/terms/n/net-income.asp",
            "https://www.investopedia.com/terms/a/asset.asp",
            "https://www.investopedia.com/terms/l/liability.asp",
        ],
    },
    # ---- Bogleheads Wiki ----
    {
        "category": "portfolio",
        "extractor": _extract_bogleheads,
        "urls": [
            "https://www.bogleheads.org/wiki/Three-fund_portfolio",
            "https://www.bogleheads.org/wiki/Bogleheads_investment_philosophy",
            "https://www.bogleheads.org/wiki/Asset_allocation",
            "https://www.bogleheads.org/wiki/Rebalancing",
            "https://www.bogleheads.org/wiki/Diversification",
            "https://www.bogleheads.org/wiki/Risk_tolerance",
            "https://www.bogleheads.org/wiki/Investment_policy_statement",
            "https://www.bogleheads.org/wiki/Tax-efficient_fund_placement",
            "https://www.bogleheads.org/wiki/Lazy_portfolios",
            "https://www.bogleheads.org/wiki/Asset_location",
        ],
    },
    # ---- SEC investor.gov ----
    {
        "category": "fundamentals",
        "extractor": _extract_investor_gov,
        "urls": [
            "https://www.investor.gov/introduction-investing/getting-started/financial-fitness",
            "https://www.investor.gov/introduction-investing/investing-basics/investment-products/mutual-funds-and-exchange-traded-funds-etfs",
            "https://www.investor.gov/introduction-investing/investing-basics/investment-products/bonds-or-fixed-income-products",
            "https://www.investor.gov/introduction-investing/investing-basics/investment-products/stocks",
            "https://www.investor.gov/introduction-investing/investing-basics/save-invest",
            "https://www.investor.gov/additional-resources/general-resources/publications-research/info-sheets/compound-interest",
        ],
    },
]


def _fetch_article(url: str, extractor, category: str, delay: float = 1.5) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        title_tag = soup.find("h1") or soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else url

        text = extractor(soup)
        if len(text.split()) < 100:
            log.warning(f"Skipping {url} — too short ({len(text.split())} words)")
            return None

        time.sleep(delay)
        return {"title": title, "category": category, "source": url, "text": text}

    except Exception as e:
        log.warning(f"Failed to fetch {url}: {e}")
        return None


def fetch_all(max_articles: int = 500, delay: float = 1.5) -> None:
    # Load existing articles to avoid duplicates
    existing = []
    if ARTICLES_PATH.exists():
        with open(ARTICLES_PATH) as f:
            existing = json.load(f)

    existing_urls = {a["source"] for a in existing}
    new_articles = []

    for source in SOURCES:
        for url in source["urls"]:
            if len(existing) + len(new_articles) >= max_articles:
                break
            if url in existing_urls:
                log.info(f"Skipping (already exists): {url}")
                continue
            log.info(f"Fetching: {url}")
            article = _fetch_article(url, source["extractor"], source["category"], delay)
            if article:
                new_articles.append(article)
                log.info(f"  + Added: {article['title'][:60]}")

    all_articles = existing + new_articles
    with open(ARTICLES_PATH, "w") as f:
        json.dump(all_articles, f, indent=2)

    log.info(
        f"\nDone. Fetched {len(new_articles)} new articles. "
        f"Total: {len(all_articles)} articles."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch financial education articles")
    parser.add_argument("--max", type=int, default=500, help="Maximum total articles")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between requests")
    args = parser.parse_args()
    fetch_all(max_articles=args.max, delay=args.delay)

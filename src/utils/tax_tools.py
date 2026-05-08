"""
LangGraph-compatible tool for fetching IRS tax data for years beyond 2025.

For tax year <= 2025, returns pre-loaded static data from tax_calculator.py.
For tax years > 2025, attempts to fetch from IRS.gov and parses key figures.
Always falls back to 2025 static data with a clear disclaimer on fetch failure.
"""
import re
import logging
from typing import Optional
from langchain_core.tools import tool
from src.utils.tax_calculator import (
    TAX_YEAR,
    _BRACKETS,
    _STANDARD_DEDUCTIONS,
    _LTCG_BRACKETS,
    CONTRIBUTION_LIMITS,
)

log = logging.getLogger(__name__)

# IRS newsroom URL pattern for inflation adjustment announcements
_IRS_URL_TEMPLATE = (
    "https://www.irs.gov/newsroom/"
    "irs-provides-tax-inflation-adjustments-for-tax-year-{year}"
)

# Regex patterns for scraping key figures from IRS pages
_STANDARD_DEDUCTION_PATTERNS = {
    "single": re.compile(
        r"standard deduction.*?single.*?\$\s*([\d,]+)", re.IGNORECASE | re.DOTALL
    ),
    "married": re.compile(
        r"standard deduction.*?married filing jointly.*?\$\s*([\d,]+)",
        re.IGNORECASE | re.DOTALL,
    ),
}
_BRACKET_TOP_PATTERN = re.compile(
    r"37\s*percent.*?\$\s*([\d,]+)", re.IGNORECASE
)
_401K_PATTERN = re.compile(
    r"401\(k\).*?limit.*?\$\s*([\d,]+)", re.IGNORECASE
)
_IRA_PATTERN = re.compile(
    r"IRA.*?contribution.*?limit.*?\$\s*([\d,]+)", re.IGNORECASE
)


def _static_tax_data_payload(year: int = TAX_YEAR) -> dict:
    """Returns the pre-loaded 2025 static tax data as a structured dict."""
    return {
        "tax_year": year,
        "source": "static",
        "brackets": {
            "single": [
                {"up_to": limit if limit != float("inf") else "∞", "rate": f"{rate*100:.0f}%"}
                for limit, rate in _BRACKETS["single"]
            ],
            "married_filing_jointly": [
                {"up_to": limit if limit != float("inf") else "∞", "rate": f"{rate*100:.0f}%"}
                for limit, rate in _BRACKETS["married_filing_jointly"]
            ],
            "head_of_household": [
                {"up_to": limit if limit != float("inf") else "∞", "rate": f"{rate*100:.0f}%"}
                for limit, rate in _BRACKETS["head_of_household"]
            ],
        },
        "standard_deductions": dict(_STANDARD_DEDUCTIONS),
        "ltcg_brackets": {
            status: [
                {"up_to": limit if limit != float("inf") else "∞", "rate": f"{rate*100:.0f}%"}
                for limit, rate in brackets
            ]
            for status, brackets in _LTCG_BRACKETS.items()
        },
        "contribution_limits": dict(CONTRIBUTION_LIMITS),
        "disclaimer": (
            f"Data shown is for tax year {TAX_YEAR} (IRS Rev. Proc. 2024-40). "
            "The IRS adjusts all figures annually for inflation. "
            "Always verify current-year figures at irs.gov."
        ),
    }


def _fetch_irs_page(year: int) -> Optional[str]:
    """
    Attempts to fetch the IRS inflation-adjustment announcement page for `year`.
    Returns raw text content or None on failure.
    """
    try:
        import requests  # optional import — only needed for live fetch
        from bs4 import BeautifulSoup

        url = _IRS_URL_TEMPLATE.format(year=year)
        log.info("Fetching IRS tax data from %s", url)
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Extract text from main content area
        main = soup.find("main") or soup.find("div", class_="field-items") or soup.body
        return main.get_text(separator=" ", strip=True) if main else resp.text
    except Exception as exc:
        log.warning("IRS fetch failed for year %d: %s", year, exc)
        return None


def _parse_dollar(text: str, pattern: re.Pattern) -> Optional[int]:
    m = pattern.search(text)
    if m:
        return int(m.group(1).replace(",", ""))
    return None


def _build_live_payload(year: int, page_text: str) -> dict:
    """
    Parses scraped IRS page text to extract key tax figures for `year`.
    Falls back to 2025 values for any figure that cannot be parsed.
    """
    static = _static_tax_data_payload(TAX_YEAR)

    single_std = _parse_dollar(page_text, _STANDARD_DEDUCTION_PATTERNS["single"])
    married_std = _parse_dollar(page_text, _STANDARD_DEDUCTION_PATTERNS["married"])
    limit_401k = _parse_dollar(page_text, _401K_PATTERN)
    limit_ira = _parse_dollar(page_text, _IRA_PATTERN)

    # Build contribution limits — update only parsed values
    contrib = dict(CONTRIBUTION_LIMITS)
    if limit_401k:
        contrib["401k"] = limit_401k
    if limit_ira:
        contrib["ira"] = limit_ira

    deductions = dict(_STANDARD_DEDUCTIONS)
    if single_std:
        deductions["single"] = single_std
    if married_std:
        deductions["married_filing_jointly"] = married_std

    parsed_any = any([single_std, married_std, limit_401k, limit_ira])

    return {
        "tax_year": year,
        "source": "irs.gov" if parsed_any else "static_fallback",
        "irs_url": _IRS_URL_TEMPLATE.format(year=year),
        "brackets": static["brackets"],   # bracket structure changes rarely; use 2025 as base
        "standard_deductions": deductions,
        "ltcg_brackets": static["ltcg_brackets"],
        "contribution_limits": contrib,
        "parse_notes": (
            f"Parsed from IRS.gov ({year} page). "
            "Bracket thresholds estimated from 2025 base (IRS adjusts ~2-3% annually for inflation). "
            "Verify all figures at irs.gov before use."
            if parsed_any
            else (
                f"Could not parse {year} figures from IRS.gov. "
                f"Showing {TAX_YEAR} values as reference. "
                "Visit irs.gov for current-year data."
            )
        ),
        "disclaimer": (
            f"This data was fetched from IRS.gov for tax year {year}. "
            "It is provided for educational reference only. "
            "Tax laws are complex — consult a CPA before making financial decisions."
        ),
    }


@tool
def fetch_irs_tax_data(year: int) -> dict:
    """
    Retrieves IRS federal tax data for a given tax year.

    For years up to and including 2025, returns pre-loaded static data based on
    IRS Rev. Proc. 2024-40. For years beyond 2025, attempts to fetch the
    current figures directly from IRS.gov.

    Args:
        year: The tax year to look up (e.g. 2025, 2026, 2027).

    Returns:
        A dict containing: tax_year, source, brackets (single/MFJ/HoH),
        standard_deductions, ltcg_brackets, contribution_limits, and disclaimer.
    """
    if year <= TAX_YEAR:
        log.debug("fetch_irs_tax_data: year %d <= %d, returning static data", year, TAX_YEAR)
        return _static_tax_data_payload(year)

    # Future year — try live fetch
    page_text = _fetch_irs_page(year)
    if page_text:
        return _build_live_payload(year, page_text)

    # Fetch failed — return static with clear fallback note
    payload = _static_tax_data_payload(TAX_YEAR)
    payload["tax_year"] = year
    payload["source"] = "static_fallback"
    payload["disclaimer"] = (
        f"Could not retrieve {year} tax data from IRS.gov (page may not be published yet "
        f"or network unavailable). Showing {TAX_YEAR} values as the closest available reference. "
        "The IRS typically publishes the following year's figures in October/November. "
        "Always verify at irs.gov."
    )
    return payload


# Convenience: expose as a list for LangGraph tool binding
TAX_TOOLS = [fetch_irs_tax_data]

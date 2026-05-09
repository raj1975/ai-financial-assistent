"""
Supervisor / Router for the AI Finance Assistant.

Two-tier classification strategy:
  1. Fast keyword/regex pre-classifier — catches obvious intent without an LLM call.
  2. LLM classifier — resolves ambiguous queries using the configured LLM.

Single-agent queries return one agent name.
Multi-domain queries return an ordered list of up to 3 agent names so the
graph can run them sequentially and synthesise the responses.
"""
import re
import logging
from langchain_core.messages import HumanMessage, SystemMessage

from src.workflow.state import AgentState

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Valid agent names (must match BaseAgent.name values)
# ---------------------------------------------------------------------------
AGENTS = [
    "finance_qa",
    "portfolio_analysis",
    "market_analysis",
    "goal_planning",
    "news_synthesizer",
    "tax_education",
]

DEFAULT_AGENT = "finance_qa"

# ---------------------------------------------------------------------------
# Tier-1: single-agent keyword rules (first match wins)
# ---------------------------------------------------------------------------
_RULES: list[tuple[str, re.Pattern]] = [
    # Tax education — check before finance_qa to avoid overlap
    ("tax_education", re.compile(
        r"tax\s+bracket|capital\s+gain|roth\s+(ira|vs)|traditional\s+ira|"
        r"rmd|required\s+minimum|tax.loss\s+harvest|401\s*\(k\)|"
        r"contribution\s+limit|hsa|529\s+plan|wash.sale|"
        r"tax\s+year|irs|tax\s+rate|effective\s+rate|marginal\s+rate|"
        r"standard\s+deduction|itemized\s+deduction|tax\s+advantaged",
        re.IGNORECASE,
    )),

    # Forex / currency exchange — check before market_analysis
    ("market_analysis", re.compile(
        r"\b(?:usd|eur|gbp|jpy|inr|cad|aud|cny|chf|krw|sgd|hkd|aed|brl|mxn)\b|"
        r"(?:dollar|euro|pound|yen|rupee|franc|yuan|renminbi|peso|real|won|dirham)"
        r"\s+(?:to|vs|in|per|exchange|rate|conversion)|"
        r"exchange\s+rate|forex|currency\s+(?:rate|conversion|exchange)|"
        r"(?:to|vs)\s+(?:dollar|euro|pound|yen|rupee|franc|yuan|peso)",
        re.IGNORECASE,
    )),

    # News / market updates
    ("news_synthesizer", re.compile(
        r"news|headline|what.s\s+happening|market\s+update|"
        r"today.s\s+market|earnings\s+season|analyst\s+rating|"
        r"press\s+release|announcement|report.*quarter|"
        r"bullish|bearish|sentiment|trending",
        re.IGNORECASE,
    )),

    # Portfolio — user mentions their own holdings
    ("portfolio_analysis", re.compile(
        r"my\s+portfolio|my\s+stocks?|my\s+holdings?|i\s+(own|have|hold|bought|purchased)"
        r"|\d+\s+shares?\s+of|\bportfolio\s+(performance|return|diversif|risk|rebalanc)",
        re.IGNORECASE,
    )),

    # Goal / retirement planning
    ("goal_planning", re.compile(
        r"retire(ment)?|when\s+can\s+i\s+retire|how\s+much\s+(do\s+i\s+need|should\s+i\s+save)|"
        r"savings?\s+goal|financial\s+goal|social\s+security|"
        r"fire\s+number|4\s*%\s+rule|withdrawal\s+rate|"
        r"nest\s+egg|corpus|annuity|pension",
        re.IGNORECASE,
    )),

    # Market analysis — specific tickers or company names
    ("market_analysis", re.compile(
        r"\b[A-Z]{1,5}\b.*\b(stock|price|share|quote|pe\s+ratio|eps|"
        r"moving\s+average|52.week|volume|market\s+cap)\b|"
        r"\b(stock|share)\s+price\s+(of|for)\b|"
        r"\bhow\s+is\s+\w+\s+(doing|performing|trading)\b|"
        r"\b(apple|microsoft|google|amazon|tesla|nvidia|meta)\b.*\b(stock|share|price)\b",
        re.IGNORECASE,
    )),
]

# ---------------------------------------------------------------------------
# Multi-agent detection — regex pairs (domain_A_pattern, domain_B_pattern, agents)
# ---------------------------------------------------------------------------
_MULTI_AGENT_RULES: list[tuple[re.Pattern, re.Pattern, list[str]]] = [
    # Tax + portfolio: "capital gains on my AAPL", "tax impact on my holdings"
    (
        re.compile(r"capital\s+gain|tax\s+(impact|effect|implication)|wash.sale", re.IGNORECASE),
        re.compile(r"my\s+(portfolio|stocks?|holdings?)|i\s+(own|have|hold)|\d+\s+shares?", re.IGNORECASE),
        ["tax_education", "portfolio_analysis"],
    ),
    # Market + tax: "AAPL gains tax", "how are dividends taxed"
    # Note: ticker pattern uses (?-i:...) to require ALL-CAPS so generic words
    # like "is" or "the" don't accidentally match the ticker portion.
    (
        re.compile(r"(?-i:\b[A-Z]{2,5}\b)|dividend|stock\s+gain", re.IGNORECASE),
        re.compile(r"tax(ed|able)?|capital\s+gain|irs", re.IGNORECASE),
        ["market_analysis", "tax_education"],
    ),
    # News + portfolio: "news about my stocks", "earnings affecting my holdings"
    (
        re.compile(r"news|earnings|announcement|headline", re.IGNORECASE),
        re.compile(r"my\s+(portfolio|stocks?|holdings?)|i\s+(own|hold)", re.IGNORECASE),
        ["news_synthesizer", "portfolio_analysis"],
    ),
    # Goal + tax: "retirement tax strategy", "IRA vs 401k for retirement"
    (
        re.compile(r"retire(ment)?|nest\s+egg|withdrawal", re.IGNORECASE),
        re.compile(r"tax|ira|401\s*\(k\)|roth|traditional", re.IGNORECASE),
        ["goal_planning", "tax_education"],
    ),
    # Market + portfolio: "how is my AAPL doing", stock analysis + own holdings
    (
        re.compile(r"\b[A-Z]{2,5}\b.*(stock|price|perform)|how\s+is\s+\w+\s+(doing|trading)", re.IGNORECASE),
        re.compile(r"my\s+(portfolio|holdings?)|i\s+(own|have|hold)", re.IGNORECASE),
        ["market_analysis", "portfolio_analysis"],
    ),
]


def _multi_agent_route(query: str) -> list[str] | None:
    """
    Checks if the query spans multiple domains.
    Returns an ordered agent list if multi-domain, else None.
    """
    for pattern_a, pattern_b, agents in _MULTI_AGENT_RULES:
        if pattern_a.search(query) and pattern_b.search(query):
            log.info("Multi-agent route detected: %s", agents)
            return agents
    return None


def _keyword_route(query: str) -> str | None:
    """
    Returns a single agent name if a keyword rule matches, else None.
    Evaluated in order — first match wins.
    """
    for agent_name, pattern in _RULES:
        if pattern.search(query):
            log.debug("Keyword router → %s", agent_name)
            return agent_name
    return None


# ---------------------------------------------------------------------------
# Tier-2: LLM classifier
# ---------------------------------------------------------------------------
_ROUTER_SYSTEM_PROMPT = """You are a query router for an AI financial education assistant.
Your ONLY job is to read the user's query and output agent name(s) from this list:

  finance_qa          — general investing concepts, ETFs, diversification, bonds,
                        compound interest, dollar-cost averaging, index funds, risk tolerance
  portfolio_analysis  — user's own portfolio: holdings, allocation, returns, rebalancing
  market_analysis     — specific stock/ETF/forex analysis, price quotes, exchange rates
  goal_planning       — retirement planning, savings goals, Social Security, FIRE number
  news_synthesizer    — market news, headlines, earnings updates, analyst ratings, sentiment
  tax_education       — tax brackets, capital gains, Roth vs Traditional, RMDs, HSA, 401(k)

Rules:
- If the query clearly spans TWO domains, output both names separated by a comma (e.g. "market_analysis,tax_education")
- If the query is single-domain or ambiguous, output exactly ONE agent name
- Maximum two agents — never output three or more
- No punctuation other than the comma separator, no explanation, no quotes
- If ambiguous or general, output: finance_qa
"""


def _llm_route(query: str, llm) -> list[str]:
    """
    Calls the LLM to classify the query.
    Returns a list of 1 or 2 agent names.
    Falls back to [DEFAULT_AGENT] on any error.
    """
    try:
        messages = [
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=f"Route this query: {query}"),
        ]
        response = llm.invoke(messages)
        content = response.content
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        raw = content.strip().lower().replace("-", "_")

        # Parse comma-separated response
        parts = [p.strip() for p in raw.split(",")]
        valid = [p for p in parts if p in AGENTS]

        if valid:
            log.debug("LLM router → %s", valid)
            return valid[:2]  # cap at 2

        # Partial match fallback
        for name in AGENTS:
            if name in raw:
                return [name]

        log.warning("LLM router returned unrecognised '%s', defaulting", raw)
        return [DEFAULT_AGENT]

    except Exception as exc:
        log.warning("LLM router failed (%s), defaulting to %s", exc, DEFAULT_AGENT)
        return [DEFAULT_AGENT]


# ---------------------------------------------------------------------------
# Public router node
# ---------------------------------------------------------------------------

def make_router_node(llm):
    """
    Returns a LangGraph-compatible router node.
    Sets state["agents"] — a list of 1 or more agent names to run in order.
    Also sets state["agent"] to the primary agent (first in list).
    """

    def router_node(state: AgentState) -> dict:
        query = state["query"]
        log.info("Router received query: %.80s", query)

        # Check multi-agent first (keyword-based, no LLM cost)
        agents = _multi_agent_route(query)

        if agents is None:
            # Single-agent keyword match
            single = _keyword_route(query)
            if single:
                agents = [single]
            else:
                # LLM fallback — may return 1 or 2 agents
                agents = _llm_route(query, llm)

        log.info("Router selected agents: %s", agents)
        return {
            "agents": agents,
            "agent": agents[0],   # primary agent for UI badge
        }

    return router_node

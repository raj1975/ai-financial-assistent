"""
Preprocessor node — runs before the router on every user query.

Two responsibilities:
  1. Profanity guard  — flags inappropriate language and short-circuits the graph.
  2. Spell correction — fixes obvious typos while preserving financial tickers,
                        acronyms, and domain-specific terms.

Spell-correction strategy (two-stage, avoids unnecessary LLM calls):
  Stage 1 — offline pre-check via pyspellchecker.
             Skips words that are ALL-CAPS (tickers), numbers, or known
             financial/proper-noun terms. If no misspellings are found,
             the LLM is never called — zero extra latency for clean queries.
  Stage 2 — LLM correction, called only when Stage 1 finds at least one
             suspect word. Uses a 8-second timeout so a slow/hanging API
             call cannot freeze the UI.

Graph wiring
------------
  __start__ → preprocessor_node
                 ├─ "blocked"  → END   (profanity; response already set)
                 └─ "ok"       → router_node
"""
import re
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from spellchecker import SpellChecker
from better_profanity import profanity as _profanity_filter
from langchain_core.messages import SystemMessage, HumanMessage

from src.workflow.state import AgentState

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Profanity setup
# ---------------------------------------------------------------------------

# Mild words common in everyday financial conversation — don't block these.
_WHITELIST = {"hell", "damn", "crap", "ass", "bloody", "sucks", "stupid", "dumb"}
_profanity_filter.load_censor_words(whitelist_words=list(_WHITELIST))

_PROFANITY_RESPONSE = (
    "I'm here to help with financial education and market questions. "
    "Please keep your queries respectful so I can assist you effectively. "
    "Feel free to ask me anything about investing, markets, retirement planning, or taxes!"
)

# ---------------------------------------------------------------------------
# Spell-check pre-filter (offline, no API call)
# ---------------------------------------------------------------------------

_spell = SpellChecker()

# Words the generic dictionary won't know but are valid in this domain.
_DOMAIN_WORDS = {
    "aapl", "tsla", "msft", "amzn", "nvda", "googl", "meta", "goog",
    "etf", "etfs", "ira", "roth", "401k", "403b", "rmd", "hsa", "529",
    "nasdaq", "djia", "vix", "s&p", "sp500",
    "dca", "pe", "eps", "ebitda", "faang", "maga",
    "forex", "crypto", "bitcoin", "ethereum", "btc", "eth",
    "finnie", "aapl", "ticker", "tickers",
    # common financial verbs / adjectives the dictionary may flag
    "rebalance", "rebalancing", "diversify", "diversified", "compounding",
    "bullish", "bearish", "volatility", "hedging",
}
_spell.word_frequency.load_words(list(_DOMAIN_WORDS))

# Pattern for words we always skip: ALL-CAPS, pure numbers, currency amounts
_SKIP_WORD = re.compile(r"^[A-Z0-9$%&()/.,:-]+$")


def _has_misspellings(query: str) -> bool:
    """
    Quick offline check. Returns True only if at least one word looks misspelled.
    Skips ALL-CAPS words (tickers), numbers, and domain terms.
    """
    words = re.findall(r"[a-zA-Z']+", query)
    candidates = [
        w for w in words
        if not _SKIP_WORD.match(w) and w.lower() not in _DOMAIN_WORDS
    ]
    unknown = _spell.unknown(candidates)
    return len(unknown) > 0


# ---------------------------------------------------------------------------
# Spell-correction via LLM (called only when pre-filter says there's an issue)
# ---------------------------------------------------------------------------

_SPELL_SYSTEM = """\
You are a spell-checker for a financial education chatbot. Your only job is to
fix obvious spelling mistakes in the user's query.

Rules (follow strictly):
- Preserve ALL-CAPS words — they are stock tickers (AAPL, TSLA, ETF, IRA, GDP…)
- Preserve numbers, percentages, dollar amounts, and dates unchanged
- Preserve financial jargon: Roth, 401(k), FAANG, DCA, PE ratio, NASDAQ, etc.
- Preserve proper nouns: company names, index names, currency names
- Do NOT rephrase, summarise, or answer the query — only fix spelling
- If the query has no errors, return it exactly as given
- Return ONLY the corrected query — no explanation, no quotes, no prefix
"""

_SPELL_TIMEOUT_SECONDS = 8   # give up and return original if LLM is slow


def _spell_correct(query: str, llm) -> str:
    """
    Asks the LLM to fix typos in `query` with an 8-second timeout.
    Returns the corrected query, or the original if correction fails/times out.
    """
    messages = [
        SystemMessage(content=_SPELL_SYSTEM),
        HumanMessage(content=query),
    ]

    def _invoke():
        content = llm.invoke(messages).content
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        return content.strip()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_invoke)
            corrected = future.result(timeout=_SPELL_TIMEOUT_SECONDS)

        # Sanity guard: LLM should not return something much longer than the query
        if not corrected or len(corrected) > len(query) * 3:
            return query
        return corrected

    except FuturesTimeout:
        log.warning("Spell-correction timed out after %ds — using original query", _SPELL_TIMEOUT_SECONDS)
        return query
    except Exception as exc:
        log.warning("Spell-correction failed: %s", exc)
        return query


# ---------------------------------------------------------------------------
# Correction-note builder
# ---------------------------------------------------------------------------

def _build_correction_note(original: str, corrected: str) -> str | None:
    """
    Compares original and corrected queries word-by-word.
    Returns a human-readable note like "Spell-checked: 'retierment' → 'retirement'",
    or None if nothing changed.
    """
    orig_words = re.findall(r"\S+", original)
    corr_words = re.findall(r"\S+", corrected)

    changes = []
    for o, c in zip(orig_words, corr_words):
        o_clean = o.rstrip(".,!?;:")
        c_clean = c.rstrip(".,!?;:")
        if o_clean.lower() != c_clean.lower():
            changes.append(f"'{o_clean}' → '{c_clean}'")

    return ("Spell-checked: " + ", ".join(changes)) if changes else None


# ---------------------------------------------------------------------------
# Public node factory
# ---------------------------------------------------------------------------

def make_preprocessor_node(llm):
    """
    Returns (preprocessor_node, route_after_preprocess) for LangGraph wiring.

    route_after_preprocess returns:
      "blocked" — query contained profanity (response already set in state)
      "ok"      — query is clean (possibly spell-corrected)
    """

    def preprocessor_node(state: AgentState) -> dict:
        query = state["query"]

        # --- 1. Profanity guard ---
        if _profanity_filter.contains_profanity(query):
            log.warning("Profanity detected in query (%.40s…)", query)
            return {
                "response":              _PROFANITY_RESPONSE,
                "error":                 "profanity",
                "query_correction_note": None,
            }

        # --- 2. Spell correction (LLM only when offline pre-check finds issues) ---
        note = None
        corrected = query

        if _has_misspellings(query):
            corrected = _spell_correct(query, llm)
            if corrected != query:
                note = _build_correction_note(query, corrected)
                log.info("Spell-corrected: %r → %r", query, corrected)
        else:
            log.debug("Spell pre-check: no issues in query — skipping LLM correction")

        return {
            "query":                 corrected,
            "query_correction_note": note,
            "error":                 None,
        }

    def route_after_preprocess(state: AgentState) -> str:
        return "blocked" if state.get("error") == "profanity" else "ok"

    return preprocessor_node, route_after_preprocess

"""
Preprocessor node — runs before the router on every user query.

Four responsibilities:
  1. Sensitive data guard — detects PII / PHI / secrets and short-circuits.
  2. Profanity guard      — flags inappropriate language and short-circuits.
  3. Out-of-scope guard   — blocks queries unrelated to finance/investing.
  4. Spell correction     — fixes obvious typos while preserving financial
                            tickers, acronyms, and domain-specific terms.

Sensitive-data detection (offline regex, no LLM call):
  Catches: SSN, credit/debit card numbers, phone numbers, email addresses,
           API keys & secrets (Anthropic, AWS, Google), private key blocks,
           and explicit password patterns. If any pattern matches, the query
           is blocked with a warning that asks the user to remove the data.

Spell-correction strategy (two-stage, avoids unnecessary LLM calls):
  Stage 1 — offline pre-check via pyspellchecker.
             Skips words that are ALL-CAPS (tickers), numbers, or known
             financial/proper-noun terms. If no misspellings are found,
             the LLM is never called — zero extra latency for clean queries.
  Stage 2 — LLM correction, called only when Stage 1 finds at least one
             suspect word. Uses a 8-second timeout so a slow/hanging API
             call cannot freeze the UI.

Out-of-scope detection (two-tier, offline):
  Tier 1 — Finance signal check. If the query contains ANY finance-related
            keyword the query passes through immediately (avoids false positives
            like "how does Java's compound interest work").
  Tier 2 — Off-topic pattern match. Only checked when no finance signal is
            found. Blocks queries that clearly belong to an unrelated domain
            (acting, cooking, sports, programming languages, etc.).

Graph wiring
------------
  __start__ → preprocessor_node
                 ├─ "blocked"  → END   (sensitive data / profanity / out-of-scope)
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
# Sensitive data guard (PII / PHI / secrets)
# ---------------------------------------------------------------------------

# Each entry: (label, compiled pattern)
_SENSITIVE_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Social Security Numbers: 123-45-6789 or 123 45 6789 or 123456789
    ("SSN", re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b|\b\d{9}\b")),

    # Credit / debit card numbers (Visa, MC, Amex, Discover — 13-16 digits with optional separators)
    ("credit/debit card number", re.compile(
        r"\b(?:4[0-9]{12}(?:[0-9]{3})?|"        # Visa
        r"5[1-5][0-9]{14}|"                      # Mastercard
        r"3[47][0-9]{13}|"                       # Amex
        r"6(?:011|5[0-9]{2})[0-9]{12}|"         # Discover
        r"\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4})" # Generic 16-digit
        r"\b"
    )),

    # Phone numbers (US-centric: various formats)
    ("phone number", re.compile(
        r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"
    )),

    # Email addresses
    ("email address", re.compile(
        r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
    )),

    # API keys — Anthropic, OpenAI, Google, AWS access key ID
    ("API key or secret", re.compile(
        r"\b(sk-ant-[a-zA-Z0-9\-_]{10,}|"       # Anthropic
        r"sk-[a-zA-Z0-9]{20,}|"                  # OpenAI-style
        r"AIza[0-9A-Za-z_\-]{35}|"               # Google API key
        r"AKIA[0-9A-Z]{16})\b"                   # AWS access key ID
    )),

    # Private key / certificate blocks
    ("private key", re.compile(
        r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY", re.IGNORECASE
    )),

    # JWT tokens (three base64url segments separated by dots)
    ("JWT token", re.compile(
        r"\beyJ[a-zA-Z0-9_\-]+\.[a-zA-Z0-9_\-]+\.[a-zA-Z0-9_\-]+\b"
    )),

    # Explicit password mentions: "password is X", "my password: X"
    ("password", re.compile(
        r"\b(?:my\s+)?password\s*(?:is|:|=)\s*\S+", re.IGNORECASE
    )),
]

_SENSITIVE_RESPONSE = (
    "You have shared sensitive information. "
    "Please re-frame your question by removing any personal or confidential details "
    "(such as {detected}) before I can assist you."
)


def _detect_sensitive(query: str) -> str | None:
    """
    Scans the query for PII, PHI, or secrets.
    Returns a human-readable label of what was found (e.g. 'SSN, email address'),
    or None if the query is clean.
    """
    found = []
    for label, pattern in _SENSITIVE_PATTERNS:
        if pattern.search(query):
            if label not in found:
                found.append(label)
    return ", ".join(found) if found else None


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
# Out-of-scope guard
# ---------------------------------------------------------------------------

# Tier 1 — if ANY of these signals appear, the query is considered finance-related
# and passes through without further out-of-scope checks.
_FINANCE_SIGNALS = re.compile(
    r"invest|stock|share|equity|bond|etf|fund|portfolio|market|trading|"
    r"retire|pension|401k|403b|ira|roth|rmd|hsa|529|annuity|"
    r"tax|capital\s+gain|dividend|interest|compound|inflation|"
    r"budget|saving|wealth|asset|allocation|diversif|rebalanc|"
    r"crypto|bitcoin|ethereum|forex|currency|exchange\s+rate|"
    r"earning|revenue|profit|loss|pe\s+ratio|eps|ebitda|"
    r"nasdaq|dow|s&p|vix|index|hedge|option|future|derivative|"
    r"mortgage|loan|credit|debt|insurance|premium|"
    r"financial|money|cash|dollar|price|cost|fee|rate|yield|return|"
    r"bank|broker|advisor|financi",
    re.IGNORECASE,
)

# Tier 2 — off-topic topic patterns (only evaluated when no finance signal found)
_OUT_OF_SCOPE_TOPICS = re.compile(
    r"\b("
    # Entertainment / arts
    r"acting|screenplay|audition|film\s+role|movie\s+role|cast\s+in|"
    r"music\s+lesson|guitar|piano\s+lesson|singing|dance\s+class|"
    # Food & cooking
    r"recipe|cooking|baking|cuisine|ingredient|chef|restaurant\s+review|"
    # Home & garden
    r"landscaping|gardening|lawn\s+care|planting|pruning|mulching|"
    r"home\s+repair|plumbing|electrician|carpentry|"
    # Sports & fitness (as hobby/recreation, not investment)
    r"football\s+play|basketball\s+move|soccer\s+drill|yoga\s+pose|"
    r"workout\s+routine|gym\s+exercise|"
    # Programming languages (standalone — not in a finance context)
    r"java\s+program|python\s+program|javascript\s+tutorial|"
    r"html\s+code|css\s+style|sql\s+query|machine\s+learning\s+model|"
    r"neural\s+network|deep\s+learning|"
    # Travel
    r"flight\s+ticket|hotel\s+booking|visa\s+application|travel\s+itinerary|"
    r"tourist\s+attraction|"
    # Health & medical (beyond HSA/FSA context)
    r"medical\s+diagnosis|symptoms\s+of|prescription\s+drug|dosage|"
    r"surgery|therapy\s+session|mental\s+health\s+tip|"
    # Relationships & lifestyle
    r"dating\s+advice|relationship\s+tip|parenting\s+tip|"
    # Academic / science (non-finance)
    r"physics\s+problem|chemistry\s+equation|biology\s+lesson|"
    r"history\s+of\s+(?!finance|wall\s+street|economy)|"
    r"geography\s+of|"
    # Fashion
    r"fashion\s+trend|clothing\s+style|outfit\s+idea"
    r")\b",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_RESPONSE = (
    "Sorry, I am not qualified to answer this. "
    "Please keep your questions to the list on the left in Finnie's Corner."
)


def _is_out_of_scope(query: str) -> bool:
    """
    Returns True if the query is clearly outside the finance domain.

    Two-tier check:
      1. If any finance signal is present → in scope (return False immediately).
      2. If an off-topic pattern matches with no finance signals → out of scope.
    """
    if _FINANCE_SIGNALS.search(query):
        return False
    return bool(_OUT_OF_SCOPE_TOPICS.search(query))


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
      "blocked" — sensitive data / profanity / out-of-scope (response already set in state)
      "ok"      — query is clean (possibly spell-corrected)
    """

    def preprocessor_node(state: AgentState) -> dict:
        query = state["query"]

        # --- 1. Sensitive data guard (PII / PHI / secrets) ---
        detected = _detect_sensitive(query)
        if detected:
            log.warning("Sensitive data detected in query: %s", detected)
            return {
                "response":              _SENSITIVE_RESPONSE.format(detected=detected),
                "error":                 "sensitive_data",
                "query_correction_note": None,
            }

        # --- 2. Profanity guard ---
        if _profanity_filter.contains_profanity(query):
            log.warning("Profanity detected in query (%.40s…)", query)
            return {
                "response":              _PROFANITY_RESPONSE,
                "error":                 "profanity",
                "query_correction_note": None,
            }

        # --- 3. Out-of-scope guard ---
        if _is_out_of_scope(query):
            log.info("Out-of-scope query blocked (%.60s…)", query)
            return {
                "response":              _OUT_OF_SCOPE_RESPONSE,
                "error":                 "out_of_scope",
                "query_correction_note": None,
            }

        # --- 4. Spell correction (LLM only when offline pre-check finds issues) ---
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
        return "blocked" if state.get("error") in ("profanity", "sensitive_data", "out_of_scope") else "ok"

    return preprocessor_node, route_after_preprocess

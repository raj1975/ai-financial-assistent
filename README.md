# AI Finance Assistant — Finnie

A multi-agent conversational system for financial education. Ask any question in plain English — the system routes it to the right specialist agent behind the scenes and responds with rich inline charts, news cards, and tables where relevant.

> **Disclaimer:** All responses are for educational purposes only and do not constitute financial or tax advice. Always consult a qualified professional before making financial decisions.

---

## What it does

| You ask... | Agent used | What you get |
|---|---|---|
| "What is dollar-cost averaging?" | Finance Q&A | Educational explanation with cited sources |
| "How is AAPL performing?" | Market Analysis | Live quote via MCP, fundamentals, 3-month price chart |
| "What is USD to EUR?" | Market Analysis | Live exchange rate via MCP currency conversion tool |
| "Convert 500 GBP to USD" | Market Analysis | Live forex conversion with rate detail |
| "I own 50 shares of Apple and 30 of MSFT" | Portfolio Analysis | Live prices via MCP, allocation pie chart, diversification score |
| "When can I retire?" | Retirement Planning | Year-by-year projection chart, income gap analysis |
| "What's driving markets today?" | News Synthesizer | Top 10 articles with sentiment scores (Bullish/Bearish/Neutral) |
| "What are the 2025 401(k) limits?" | Tax Education | Illustrated figures, account comparison, IRS source |
| "What are the tax brackets for 2026?" | Tax Education | Live fetch from IRS.gov with graceful fallback |

---

## LangGraph Architecture

```mermaid
flowchart TD
    A([User Query\nStreamlit chat input]) --> B[preprocessor_node]

    B -->|profanity detected| END1([END — blocked response])
    B -->|spell-corrected / clean| C[router_node]

    C -->|Tier 1: keyword regex\nzero LLM cost| D{Agent selection}
    C -->|Tier 2: LLM classifier\nambiguous queries| D

    D --> E[run_agents_node]

    E --> F1[FinanceQAAgent\nRAG + LLM]
    E --> F2[MarketAnalysisAgent\nMCP live price + forex\nyfinance fundamentals]
    E --> F3[PortfolioAnalysisAgent\nMCP live prices\nholdings parser]
    E --> F4[GoalPlanningAgent\nSSA bend-point formula\nCOL index projection]
    E --> F5[NewsSynthesizerAgent\nYahoo Finance news\nsentiment tagging]
    E --> F6[TaxEducationAgent\n2025 IRS data\nlive IRS.gov for 2026+]

    F1 & F2 & F3 & F4 & F5 & F6 --> G{Single or\nmulti-agent?}

    G -->|1 agent| END2([END — response + metadata])
    G -->|2+ agents| H[synthesis_node\nLLM merges responses]
    H --> END2

    END2 --> I[Streamlit renders\ninline rich panel]
    I --> J1[📈 Price chart + fundamentals]
    I --> J2[📂 Portfolio pie + holdings table]
    I --> J3[🏦 Retirement projection chart]
    I --> J4[📰 News cards + sentiment]

    subgraph MCP["MCP Server (stdio transport)"]
        M1[get_live_price]
        M2[get_stock_quote_extended]
        M3[get_exchange_rate]
        M4[convert_currency]
    end

    F2 -.->|MCP client| MCP
    F3 -.->|MCP client| MCP

    style MCP fill:#e8f4f8,stroke:#2196F3,stroke-width:2px
    style END1 fill:#ffebee,stroke:#e53935
    style END2 fill:#e8f5e9,stroke:#43a047
```

### Graph Nodes

| Node | Role |
|---|---|
| `preprocessor_node` | Four sequential guardrails: (1) PII/PHI/secrets detection, (2) profanity filter, (3) out-of-scope block, (4) spell-check + LLM correction |
| `router_node` | Tier 1: keyword/regex (zero cost). Tier 2: LLM classifier for ambiguous queries. Supports 1–2 agents per query. |
| `run_agents_node` | Calls each selected agent in sequence; normalises all return shapes to `AgentState` |
| `synthesis_node` | LLM-merges responses when 2 agents ran; passthrough for single-agent queries |

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Claude Sonnet (`claude-sonnet-4-6`) via Anthropic API, Amazon Bedrock, or Google Gemini |
| Orchestration | LangGraph `StateGraph` + `MemorySaver` |
| **MCP Server** | **`mcp` (FastMCP) — live prices + forex via stdio transport** |
| **MCP Client** | **`langchain-mcp-adapters` — sync wrapper with background event loop** |
| Vector DB | FAISS + `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Market data | `yfinance` with TTL cache; live prices also exposed via MCP |
| Input safety | `pyspellchecker` (offline) + `better-profanity` filter |
| UI | Streamlit + Plotly |
| AWS integration | `langchain-aws` (`ChatBedrockConverse`) for Amazon Bedrock provider |
| Deployment | Docker + AWS ECS Express Mode (ALB + SSL auto-provisioned) |

---

## MCP Server

The project includes a **Model Context Protocol server** (`src/mcp_server/server.py`) that exposes four live-data tools 
over stdio transport. The `MarketAnalysisAgent` and `PortfolioAnalysisAgent` call these tools 
via `src/mcp_server/client.py`, which maintains a persistent background subprocess with a daemon event loop so agent 
code stays fully synchronous.

### Exposed Tools

| MCP Tool | Description | Cache TTL |
|---|---|---|
| `get_live_price(ticker)` | Latest price, daily change, volume | 1 min |
| `get_stock_quote_extended(ticker)` | Full quote: 52-week range, PE ratio, beta, sector | 1 min |
| `get_exchange_rate(from, to)` | Live forex rate between any two currencies | 5 min |
| `convert_currency(amount, from, to)` | Converts an amount using the live rate | 5 min |

### Running the MCP server standalone

```bash
python src/mcp_server/server.py
```

The server communicates via stdin/stdout (stdio transport). In normal app usage it is started automatically as a subprocess by `src/mcp_server/client.py`.

### Fallback Behaviour

If the MCP server fails to start (package not installed, subprocess error), every helper in `client.py` returns `{}` silently. Agents detect the empty result and fall back to their direct `yfinance` tool calls — the app keeps working without any MCP dependency at runtime.

---

## Project Structure

```
ai-finance-assistant/
├── config.yaml                  # Central config (LLM provider, RAG, cache TTL)
├── requirements.txt
├── .env.example                 # Copy to .env and fill in API keys
├── init_data.py                 # One-time data initialisation script
│
├── src/
│   ├── core/
│   │   ├── config.py            # Singleton config loader
│   │   ├── llm_client.py        # LLM factory (Anthropic / Amazon Bedrock / Google)
│   │   └── base_agent.py        # Abstract BaseAgent — RAG, history, length guideline
│   │
│   ├── mcp_server/              # ← NEW: Model Context Protocol integration
│   │   ├── server.py            # FastMCP server (4 tools: price, quote, forex, convert)
│   │   └── client.py            # Sync MCP client with background event loop + fallback
│   │
│   ├── rag/
│   │   ├── embeddings.py        # sentence-transformers wrapper
│   │   ├── indexer.py           # Chunk + embed + save FAISS index
│   │   ├── retriever.py         # Semantic search with category filtering
│   │   └── build_index.py       # CLI: python -m src.rag.build_index
│   │
│   ├── data/
│   │   ├── fetch_indexes.py     # Downloads S&P 500 / Dow 30 / NASDAQ-100 CSVs
│   │   ├── fetch_articles.py    # Scrapes Investopedia, Bogleheads, SEC
│   │   ├── ticker_universe.py   # Unified ticker lookup + fuzzy name resolution
│   │   ├── sp500_tickers.csv    # Checked in — 500+ companies
│   │   ├── dow30_tickers.csv    # Checked in — 30 DJIA components
│   │   └── nasdaq100_tickers.csv# Checked in — NASDAQ-100 components
│   │
│   ├── utils/
│   │   ├── market_tools.py      # LangChain @tool wrappers for yfinance (direct fallback)
│   │   ├── forex_tools.py       # get_forex_rate @tool (direct fallback for MCP)
│   │   ├── portfolio_calculator.py  # Holdings → metrics, diversification, risk score
│   │   ├── social_security.py   # SSA bend-point formula, FRA table, claiming age
│   │   ├── goal_calculator.py   # RetirementProfile dataclass, ZIP→state lookup (built-in)
│   │   ├── news_fetcher.py      # Yahoo Finance news, sentiment tagging, TTL cache
│   │   ├── tax_calculator.py    # 2025 IRS brackets, LTCG rates, contribution limits
│   │   └── tax_tools.py         # fetch_irs_tax_data @tool (IRS.gov live fetch for 2026+)
│   │
│   ├── agents/
│   │   ├── finance_qa_agent.py          # RAG + LLM, investing concepts
│   │   ├── portfolio_analysis_agent.py  # Holdings parser, MCP prices, metrics
│   │   ├── market_analysis_agent.py     # MCP quotes + forex, returns (text, metadata) tuple
│   │   ├── goal_planning_agent.py       # Projection calculator, what-if scenarios
│   │   ├── news_synthesizer_agent.py    # Sentiment tagging, impact scoring
│   │   └── tax_education_agent.py       # Tax brackets, live IRS fetch
│   │
│   ├── workflow/
│   │   ├── state.py             # AgentState TypedDict
│   │   ├── preprocessor.py      # Spell-check + profanity gate node
│   │   ├── router.py            # Two-tier router (keyword → LLM, multi-agent support)
│   │   └── graph.py             # LangGraph StateGraph, streaming, token filter
│   │
│   └── web_app/
│       ├── app.py               # Streamlit single-page chat UI + streaming
│       ├── components.py        # Inline rich panels (charts, news cards, forms)
│       └── session.py           # st.session_state management
│
└── tests/
    ├── test_finance_qa_agent.py
    ├── test_portfolio_analysis_agent.py
    ├── test_ticker_universe.py
    ├── test_market_analysis_agent.py
    ├── test_goal_planning_agent.py
    ├── test_news_synthesizer_agent.py
    ├── test_tax_education_agent.py
    ├── test_tax_tools.py
    ├── test_workflow.py
    ├── test_mcp_server.py       # MCP tool unit tests (yfinance mocked)
    ├── test_mcp_client.py       # MCP client helper tests (no subprocess)
    ├── test_preprocessor.py     # Profanity gate, spell-check, Bedrock content normalisation
    ├── test_base_agent.py       # _invoke Bedrock list normalisation, _safe_invoke, disclaimer
    ├── test_session.py          # Portfolio persistence: load/save/clear (file I/O, no Streamlit)
    ├── test_smoke.py            # End-to-end run_query() through compiled LangGraph + fence filter
    ├── test_llm_client.py       # LLM factory: correct class per provider, region config, bad provider
    └── test_components.py       # render_agent_badge: single/multi-agent, icons, unknown agents
```

---

## Setup

### 1. Clone and create virtual environment

```bash
git clone <repo-url>
cd ai-finance-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...     # Required for Claude via Anthropic API
GOOGLE_API_KEY=...               # Required only if switching to Gemini

# Required only if using Amazon Bedrock provider
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
```

### 3. Initialise Data (one-time)

```bash
python init_data.py
```

This runs three steps automatically:

| Step | What it does | Time |
|---|---|---|
| 1 — Ticker CSVs | Downloads S&P 500, Dow 30, NASDAQ-100 from Wikipedia | ~10 sec |
| 2 — Articles | Fetches up to 500 financial education articles | ~15–20 min |
| 3 — FAISS index | Embeds articles into a searchable vector index | ~2–5 min |

**Faster option** (skip article fetch):

```bash
python init_data.py --skip-articles --max-articles 50
```

**Options:**

```
--skip-indexes      Skip ticker CSV refresh (use existing)
--skip-articles     Skip article fetch (use existing articles.json)
--skip-faiss        Skip FAISS rebuild
--max-articles N    Maximum articles to fetch (default: 500)
--delay SEC         Seconds between HTTP requests (default: 1.5)
--force             Force all steps even if files already exist
```

### 4. Run the app

```bash
streamlit run src/web_app/app.py
```

Open `http://localhost:8501` in your browser.

---

## Configuration

All settings live in `config.yaml`:

```yaml
llm:
  provider: anthropic            # Switch to 'google' for HuggingFace deployment
  max_tokens: 1024               # Hard cap on response length

rag:
  top_k: 5                       # RAG chunks retrieved per query
  chunk_size: 500                # Words per chunk

market_data:
  cache_ttl_minutes: 30          # Live price cache TTL
```

### Switching LLM providers

Change `llm.provider` in `config.yaml` — no other code changes needed:

| Provider | `config.yaml` value | Credential required |
|---|---|---|
| Anthropic (default) | `anthropic` | `ANTHROPIC_API_KEY` |
| Amazon Bedrock | `bedrock` | AWS IAM credentials |
| Google Gemini | `google` | `GOOGLE_API_KEY` |

**Bedrock model ID must use the cross-region inference profile prefix:**
```yaml
llm:
  provider: bedrock
  bedrock:
    model: us.anthropic.claude-sonnet-4-6   # note the "us." prefix
    region: us-east-1
```

**Google Gemini** (free tier, suitable for HuggingFace deployment):
```yaml
llm:
  provider: google
```

---

## Docker / AWS ECS Deployment

### Build and push image

```bash
# Build for linux/amd64 (required for ECS Fargate)
docker buildx build --platform linux/amd64 -t ai-finance-assistant .

# Tag and push to ECR
docker tag ai-finance-assistant:latest <account>.dkr.ecr.us-east-1.amazonaws.com/ai-finance-assistant:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/ai-finance-assistant:latest
```

**Important:** Build the FAISS index locally before building the Docker image. The `entrypoint.sh` checks for `src/data/faiss_index/index.faiss` at container startup; if missing it runs a limited article fetch — but article scraping sites block AWS IP ranges. Bake the index into the image instead:

```bash
python init_data.py          # build index locally first
docker buildx build ...      # then build the image
```

### ECS Express Mode

AWS ECS Express Mode auto-provisions an ALB, SSL certificate, and security groups. The app is accessible at `https://<id>.ecs.us-east-1.on.aws`. Pass AWS credentials as ECS task environment variables (not `.env` file).

The app runs on port `8501` (Streamlit default). The ALB listener forwards HTTPS:443 traffic to this port.

---

## Running Tests

```bash
pytest tests/ -v
```

Coverage report:

```bash
pytest tests/ --cov=src --cov-report=term-missing
```

**Test suite:** 386 tests across all agents, MCP server/client, utilities, workflow graph, multi-agent router, preprocessor, base agent, LLM client factory, portfolio persistence, UI components, and full end-to-end smoke tests. All tests use mocks — no API keys, network access, or MCP subprocess required.

---

## Key features added since initial build

### Preprocessor node (input safety — four sequential guardrails)
Every query passes through a preprocessor node before the router. Guardrails run in order; the first match short-circuits to END with no LLM cost:

1. **Sensitive data (PII/PHI/secrets):** Regex-based offline detection of SSNs, credit/debit card numbers, phone numbers, email addresses, API keys (Anthropic, OpenAI, AWS, Google), private key blocks, JWT tokens, and password patterns. Returns: *"You have shared sensitive information. Please re-frame your question by removing any personal or confidential details (such as {detected})."*

2. **Profanity filter:** `better-profanity` with a curated whitelist of mild financial-context words (`hell`, `damn`, `crap`, etc.). Returns a polite refusal directing the user back to financial topics.

3. **Out-of-scope block:** Two-tier offline check — if the query contains any finance signal (invest, stock, tax, retire, crypto, etc.) it passes immediately. If no finance signal is found, a blocklist of off-topic patterns (acting, landscaping, Java programming, recipes, travel, medical advice, etc.) is checked. Returns: *"Sorry, I am not qualified to answer this. Please keep your questions to the list on the left in Finnie's Corner."*

4. **Spell-check:** `pyspellchecker` runs offline to detect misspellings. If found, an LLM call (8-second timeout) corrects the query and shows a correction hint to the user. Skipped entirely for clean queries — zero extra latency.

### MCP server (Milestone 11)
A FastMCP server exposes `get_live_price`, `get_stock_quote_extended`, `get_exchange_rate`, and `convert_currency` over stdio transport. The `MarketAnalysisAgent` and `PortfolioAnalysisAgent` call these tools via a sync client wrapper. If MCP is unavailable, agents fall back to direct `yfinance` calls transparently.

### Portfolio persistence across sessions
When you tell the app about your holdings ("I own 50 shares of AAPL and 30 MSFT"), the parsed holdings are saved to `src/data/portfolio.json`. On the next app startup, the portfolio is automatically loaded into session state — no need to re-enter holdings every time. Use the "Clear portfolio" button in the sidebar to reset.

### Token streaming with "Thinking…" indicator
Responses stream token-by-token using LangGraph's `stream_mode="messages"` and Streamlit's `st.write_stream()`. A "Thinking…" placeholder appears immediately on submission and is replaced by the first token. The running-athlete spinner shows in the browser header during processing.

### Market analysis chart panel
`MarketAnalysisAgent.process()` now returns `(text, metadata)` when a specific ticker is found. The metadata feeds `render_market_panel()` in the sidebar — a 3-month price chart and a fundamentals row (market cap, PE ratio, 52-week range) render inline below the response.

### Retirement profile: correct ZIP → state resolution
The broken `uszipcode` library (SQLAlchemy version conflict) was replaced with a self-contained 3-digit ZIP prefix → state lookup table covering all 50 US states + DC. No external library or database needed.

### Response length control
Two-layer cap: `max_tokens: 1024` in `config.yaml` (hard LLM limit) + a length guideline injected into every agent's system prompt (targets 150–250 words with bullets). Prevents the 600–1200 word walls from earlier builds.

### Multi-turn conversation context
Conversation history (last 10 turns) is passed explicitly to agents via `prior_history` in `AgentState`. Each query uses a fresh `thread_id` UUID to avoid LangGraph `MemorySaver` replaying checkpointed tokens from previous runs (which caused the second-question hang).

---

## Data Notes

| File | Git status | Rebuilt by |
|---|---|---|
| `src/data/sp500_tickers.csv` | Checked in | `python init_data.py` |
| `src/data/dow30_tickers.csv` | Checked in | `python init_data.py` |
| `src/data/nasdaq100_tickers.csv` | Checked in | `python init_data.py` |
| `src/data/articles.json` | **Gitignored** | `python init_data.py` |
| `src/data/faiss_index/` | **Gitignored** | `python init_data.py` |
| `src/data/metadata.json` | **Gitignored** | `python init_data.py` |
| `src/data/portfolio.json` | **Gitignored** | Written by app on first portfolio query |

The FAISS index and articles are excluded from git (large binary + content licensing). Run `init_data.py` once after cloning. `portfolio.json` is user-specific and not checked in.

---

## Key Design Decisions

**Two-tier router:** Keyword/regex patterns handle obvious queries at zero LLM cost. The LLM classifier is only called for ambiguous queries — keeping latency low and reducing API costs.

**MCP with graceful fallback:** The MCP server adds a proper tool-calling layer for live prices and forex. Agents always have a direct `yfinance` fallback, so the app runs even if `mcp` or `langchain-mcp-adapters` is not installed.

**Inline rich panels:** Structured data (charts, news cards, tables) renders inline below the relevant chat response rather than in separate tabs. The UI adapts to context automatically. For multi-agent responses, all agent badges are shown separated by a `·` (e.g. `📈 Market Analysis · 🧾 Tax Education`).

**Market agent tuple return:** `MarketAnalysisAgent.process()` returns a `(text, dict)` tuple when a ticker is found. The dict carries `price_history` and `fundamentals` for the Plotly chart panel — no separate data-fetch step in the graph.

**Static tax data + live IRS fallback:** 2025 tax figures are hardcoded (IRS Rev. Proc. 2024-40) for reliability. For future years (2026+), `fetch_irs_tax_data` fetches live from IRS.gov.

**Shared LLM instance:** All six agents share one LLM instance via `_get_llm_cached()`. The `max_tokens` cap and system-prompt length guideline work together to keep responses concise across all agents.

**ZIP → state without external library:** `lookup_state_from_zip()` in `goal_calculator.py` uses a built-in 3-digit ZIP prefix table — no `uszipcode` dependency (which was broken due to a `sqlalchemy_mate` version conflict).

---

## Evaluation criteria mapping

| Criterion | Implementation |
|---|---|
| Multi-agent routing | LangGraph StateGraph + two-tier router + preprocessor gate |
| RAG integration | FAISS + sentence-transformers, category-filtered retrieval |
| Session memory | LangGraph MemorySaver, explicit `prior_history` per turn |
| Live market data | yfinance tools; primary path via MCP server |
| **MCP server (bonus)** | **FastMCP server: 4 tools over stdio; langchain-mcp-adapters client** |
| Goal planning | RetirementProfile dataclass, SSA bend-point formula, COL index |
| Tax education | 2025 IRS brackets, live IRS.gov fetch for future years |
| News sentiment | LLM-classified Bullish/Bearish/Neutral + impact score 1–5 |
| Input safety | Spell-check (offline + LLM) + profanity filter with whitelist |
| Disclaimer compliance | Every agent appends educational disclaimer |
| Test coverage | 386 tests — agents, MCP, workflow, router, preprocessor, guardrails, UI components, smoke |
| Deployability | Provider-switchable LLM (Anthropic / Bedrock / Gemini) via single config change |

---

## License

Educational project — not for commercial use. Financial data sourced from yfinance (Yahoo Finance), Wikipedia, Investopedia, Bogleheads, and SEC investor.gov.

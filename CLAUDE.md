# AI Finance Assistant — Claude Code Project Instructions

## What this project is
A multi-agent financial education chatbot built with LangGraph, Claude Sonnet, FAISS, and Streamlit. Six specialist agents handle different domains (investing Q&A, portfolio analysis, market data, retirement planning, news sentiment, tax education). A two-tier router (keyword → LLM) dispatches queries transparently — the user just types in a chat box.

## Commands

### Run the app
```bash
streamlit run src/web_app/app.py
```

### Initialise data (one-time, after cloning)
```bash
python init_data.py                        # full pipeline
python init_data.py --skip-articles        # skip article fetch (faster)
python init_data.py --max-articles 100     # limit article count
```

### Run tests
```bash
pytest tests/ -v
pytest tests/ --cov=src --cov-report=term-missing
```

### Rebuild FAISS index only
```bash
python -m src.rag.build_index
```

### Refresh ticker CSVs only
```bash
python -m src.data.fetch_indexes
```

## Architecture

```
User query → LangGraph StateGraph (MemorySaver)
               ├── router_node  (keyword regex → LLM fallback)
               └── run_agent_node → one of 6 BaseAgent subclasses
                                  → AgentState with response + metadata
                                  → Streamlit renders inline rich panel
```

Key files:
- `src/workflow/graph.py` — LangGraph graph, `build_graph()`, `run_query()`
- `src/workflow/router.py` — `_keyword_route()` + `_llm_route()` + `make_router_node()`
- `src/workflow/state.py` — `AgentState` TypedDict
- `src/core/base_agent.py` — abstract `BaseAgent` with `_safe_invoke()`, `_build_messages()`
- `src/web_app/app.py` — single-page Streamlit chat UI (no tabs)
- `src/web_app/components.py` — inline rich panels per agent (charts, news cards, forms)
- `config.yaml` — LLM provider, RAG settings, cache TTL

## Agent response shapes
- Most agents: `str`
- `GoalPlanningAgent.process()`: `tuple[str, list[dict] | None]` — text + yearly_breakdown
- `NewsSynthesizerAgent.process()`: `dict` with keys `articles`, `briefing`, `trending`, `sector_filter`
- `run_agent_node` in `graph.py` normalises all three shapes into `AgentState`

## LLM provider switching
Change `llm.provider` in `config.yaml` between `anthropic` and `google`. No other code changes needed. Use `google` (Gemini Flash) for HuggingFace deployment (free tier).

## Tax data
- Static 2025 figures live in `src/utils/tax_calculator.py` (IRS Rev. Proc. 2024-40)
- For years > 2025, `fetch_irs_tax_data` `@tool` in `src/utils/tax_tools.py` fetches from IRS.gov
- `TaxEducationAgent` detects year mentions via `_YEAR_PATTERN` regex and calls the tool automatically

## Data files — what is/isn't in git
- **Checked in:** `src/data/sp500_tickers.csv`, `dow30_tickers.csv`, `nasdaq100_tickers.csv`
- **Gitignored:** `src/data/articles.json`, `src/data/faiss_index/`, `src/data/metadata.json`
- Rebuild gitignored files with `python init_data.py`

## Testing conventions
- All tests use mocks — no API keys or network access needed
- Agent tests patch `retrieve`, `format_context`, and the LLM `invoke` method
- Ticker universe tests monkeypatch `_load_universe()` with a fake DataFrame
- Tax tool tests patch `_fetch_irs_page()` to avoid real HTTP requests
- `GoalPlanningAgent` tests build a minimal `RetirementProfile` directly

## Things to keep in mind
- All agent responses must include an educational disclaimer — `BaseAgent.add_disclaimer()` or agent-specific `TAX_DISCLAIMER`
- Never recommend specific investment products or give personalised tax advice
- `history` in `AgentState` uses `operator.add` (append-only) — do not overwrite the full list
- The shared LLM instance is cached via `_get_llm_cached()` — agents do not each call `get_llm()`
- `GoalPlanningAgent.process()` signature differs from other agents — it accepts an optional `profile: RetirementProfile` kwarg

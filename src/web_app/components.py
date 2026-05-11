"""
Rich inline components rendered below assistant responses.

Each function is called only when the matching agent produced the response.
All Streamlit rendering happens here — app.py stays clean.
"""
import streamlit as st


# ---------------------------------------------------------------------------
# Agent badge  (shown in every assistant message)
# ---------------------------------------------------------------------------

_AGENT_LABELS = {
    "finance_qa":         ("Finance Q&A",        "🎓"),
    "portfolio_analysis": ("Portfolio Analysis",  "📂"),
    "market_analysis":    ("Market Analysis",     "📈"),
    "goal_planning":      ("Retirement Planning", "🏦"),
    "news_synthesizer":   ("Market News",         "📰"),
    "tax_education":      ("Tax Education",       "🧾"),
}


def render_agent_badge(agents: list[str] | str) -> None:
    """
    Renders one badge per agent. Accepts either a list of agent names
    (multi-agent queries) or a single agent name string (backward-compat).
    """
    if isinstance(agents, str):
        agents = [agents]
    parts = []
    for agent in agents:
        if agent in _AGENT_LABELS:
            label, icon = _AGENT_LABELS[agent]
            parts.append(f"{icon} **{label}**")
    if parts:
        st.caption("  ·  ".join(parts))


# ---------------------------------------------------------------------------
# Market Analysis — price chart + fundamentals table
# ---------------------------------------------------------------------------

def render_market_panel(metadata: dict) -> None:
    """
    Renders a price history chart and fundamentals table when the
    MarketAnalysisAgent returns structured data.
    """
    history_data = metadata.get("price_history")
    fundamentals = metadata.get("fundamentals")
    ticker = metadata.get("ticker", "")

    if not history_data and not fundamentals:
        return

    with st.expander(f"{'📈 ' + ticker + ' ' if ticker else ''}Price Chart & Fundamentals", expanded=True):
        if history_data:
            try:
                import pandas as pd
                import plotly.graph_objects as go

                df = pd.DataFrame(history_data)
                if "date" in df.columns and "close" in df.columns:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df["date"], y=df["close"],
                        mode="lines",
                        name="Close Price",
                        line=dict(color="#1f77b4", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(31,119,180,0.08)",
                    ))
                    fig.update_layout(
                        margin=dict(l=0, r=0, t=24, b=0),
                        height=260,
                        xaxis_title=None,
                        yaxis_title="Price (USD)",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass  # chart is best-effort

        if fundamentals:
            cols = st.columns(4)
            field_map = [
                ("Market Cap", "market_cap"),
                ("P/E Ratio",  "pe_ratio"),
                ("52W High",   "52w_high"),
                ("52W Low",    "52w_low"),
            ]
            for col, (label, key) in zip(cols, field_map):
                val = fundamentals.get(key, "—")
                col.metric(label, val)


# ---------------------------------------------------------------------------
# Portfolio Analysis — allocation pie chart + holdings table
# ---------------------------------------------------------------------------

def render_portfolio_panel(metadata: dict) -> None:
    sector_alloc  = metadata.get("sector_allocations")
    holdings_data = metadata.get("holdings")

    if not sector_alloc and not holdings_data:
        return

    with st.expander("📂 Portfolio Breakdown", expanded=True):
        col_chart, col_stats = st.columns([1, 1])

        if sector_alloc:
            try:
                import plotly.express as px
                labels = list(sector_alloc.keys())
                values = [round(v * 100, 1) for v in sector_alloc.values()]
                fig = px.pie(
                    names=labels, values=values,
                    title="Sector Allocation",
                    hole=0.4,
                )
                fig.update_layout(margin=dict(l=0, r=0, t=32, b=0), height=280)
                col_chart.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

        if holdings_data:
            try:
                import pandas as pd
                df = pd.DataFrame(holdings_data)
                display_cols = [c for c in ["ticker", "shares", "current_price",
                                            "market_value", "gain_loss_pct"] if c in df.columns]
                if display_cols:
                    col_stats.dataframe(df[display_cols], use_container_width=True, hide_index=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Goal Planning — retirement projection chart + summary metrics
# ---------------------------------------------------------------------------

def render_goal_panel(metadata: dict) -> None:
    yearly = metadata.get("yearly_breakdown")
    if not yearly:
        return

    with st.expander("🏦 Retirement Projection", expanded=True):
        try:
            import pandas as pd
            import plotly.graph_objects as go

            df = pd.DataFrame(yearly)
            if df.empty or "age" not in df.columns:
                return

            fig = go.Figure()

            if "savings_balance" in df.columns:
                fig.add_trace(go.Scatter(
                    x=df["age"], y=df["savings_balance"],
                    name="Savings Balance",
                    mode="lines",
                    line=dict(color="#2ca02c", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(44,160,44,0.08)",
                ))

            if "annual_income_needed" in df.columns:
                fig.add_trace(go.Scatter(
                    x=df["age"], y=df["annual_income_needed"],
                    name="Annual Income Needed",
                    mode="lines",
                    line=dict(color="#d62728", width=2, dash="dot"),
                ))

            if "annual_income_available" in df.columns:
                fig.add_trace(go.Scatter(
                    x=df["age"], y=df["annual_income_available"],
                    name="Income Available",
                    mode="lines",
                    line=dict(color="#1f77b4", width=2, dash="dash"),
                ))

            fig.update_layout(
                title="Year-by-Year Retirement Projection (Age 65–90)",
                xaxis_title="Age",
                yaxis_title="USD",
                hovermode="x unified",
                margin=dict(l=0, r=0, t=40, b=0),
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Summary metrics row
            if len(df) > 0:
                last = df.iloc[-1]
                first_retire = df[df["age"] == df["age"].min()].iloc[0] if not df.empty else None
                m_cols = st.columns(3)
                if first_retire is not None and "savings_balance" in df.columns:
                    m_cols[0].metric(
                        "Savings at Retirement",
                        f"${first_retire.get('savings_balance', 0):,.0f}"
                    )
                if "savings_balance" in last:
                    m_cols[1].metric(
                        "Balance at Age 90",
                        f"${last['savings_balance']:,.0f}"
                    )
                if "annual_income_needed" in last and "annual_income_available" in last:
                    gap = last["annual_income_available"] - last["annual_income_needed"]
                    m_cols[2].metric(
                        "Income Gap at 90",
                        f"${abs(gap):,.0f}",
                        delta=f"{'surplus' if gap >= 0 else 'shortfall'}",
                        delta_color="normal" if gap >= 0 else "inverse",
                    )
        except Exception:
            pass  # chart is best-effort


# ---------------------------------------------------------------------------
# News Synthesizer — article cards + trending tickers
# ---------------------------------------------------------------------------

_SENTIMENT_COLOR = {
    "Bullish":  "#2ca02c",
    "Bearish":  "#d62728",
    "Neutral":  "#7f7f7f",
}


def render_news_panel(metadata: dict) -> None:
    articles = metadata.get("articles", [])
    trending = metadata.get("trending", [])

    if not articles and not trending:
        return

    with st.expander("📰 Market News", expanded=True):
        if trending:
            st.markdown("**Trending tickers:**  " +
                "  ".join(f"`{t}`" for t, _ in trending[:8]))
            st.divider()

        for art in articles[:10]:
            sentiment = art.get("sentiment", "Neutral")
            color     = _SENTIMENT_COLOR.get(sentiment, "#7f7f7f")
            score     = art.get("impact_score", "—")
            topics    = ", ".join(art.get("topics", [])) or "General"
            publisher = art.get("publisher", "")
            link      = art.get("link", "")
            title     = art.get("title", "Untitled")
            summary   = art.get("summary", "")

            st.markdown(
                f"<span style='color:{color};font-weight:600'>{sentiment}</span> "
                f"&nbsp;·&nbsp; Impact: **{score}/5** &nbsp;·&nbsp; {topics}",
                unsafe_allow_html=True,
            )
            if link:
                st.markdown(f"[{title}]({link}) — *{publisher}*")
            else:
                st.markdown(f"**{title}** — *{publisher}*")
            if summary:
                st.caption(summary[:200] + ("…" if len(summary) > 200 else ""))
            st.divider()


# ---------------------------------------------------------------------------
# Retirement profile form  (shown in sidebar when goal_planning is triggered)
# ---------------------------------------------------------------------------

def render_goal_form_sidebar() -> dict | None:
    """
    Renders a retirement data collection form in the sidebar.
    Returns the form data as a dict if submitted, else None.
    """
    st.sidebar.markdown("### Retirement Profile")
    st.sidebar.caption(
        "Fill this in for a personalised projection. "
        "All fields are used for educational estimates only."
    )

    with st.sidebar.form("goal_form"):
        name = st.text_input("Your name", value="Alex")
        col1, col2 = st.columns(2)
        current_age    = col1.number_input("Current age",    min_value=18, max_value=80,  value=35)
        retirement_age = col2.number_input("Retirement age", min_value=50, max_value=80,  value=65)

        annual_income  = st.number_input("Annual income ($)",    min_value=0, value=75_000, step=1_000)
        zip_code       = st.text_input("ZIP code (for cost-of-living)", value="90210")

        st.markdown("**Current savings**")
        c1, c2 = st.columns(2)
        balance_401k  = c1.number_input("401(k) balance ($)",       min_value=0, value=50_000, step=1_000)
        balance_ira   = c2.number_input("IRA balance ($)",          min_value=0, value=10_000, step=1_000)

        st.markdown("**Monthly contributions**")
        d1, d2 = st.columns(2)
        contrib_401k  = d1.number_input("401(k) / month ($)",       min_value=0, value=500,    step=50)
        contrib_ira   = d2.number_input("Roth IRA / month ($)",     min_value=0, value=200,    step=50)

        monthly_expenses = st.number_input(
            "Monthly expenses today ($)", min_value=0, value=4_000, step=100
        )
        ss_age = st.slider("Social Security claiming age", 62, 70, 67)
        risk   = st.selectbox("Risk appetite", ["conservative", "moderate", "aggressive"], index=1)

        submitted = st.form_submit_button("Run Projection")

    if submitted:
        from src.utils.goal_calculator import lookup_state_from_zip
        state_code, _ = lookup_state_from_zip(zip_code)
        if not state_code or state_code == "Unknown":
            state_code = "CA"
        return {
            "name":                          name,
            "current_age":                   int(current_age),
            "retirement_age":                int(retirement_age),
            "state":                         state_code,
            "zip_code":                      zip_code,
            "annual_income":                 float(annual_income),
            "balance_401k":                  float(balance_401k),
            "balance_roth_ira":              float(balance_ira),
            "balance_traditional_ira":       0.0,
            "balance_other_savings":         0.0,
            "monthly_contrib_401k":          float(contrib_401k),
            "monthly_contrib_roth_ira":      float(contrib_ira),
            "monthly_contrib_other":         0.0,
            "monthly_expenses_today":        float(monthly_expenses),
            "monthly_income_needed_retirement": float(monthly_expenses),
            "ss_claiming_age":               int(ss_age),
            "monthly_pension":               0.0,
            "monthly_rental_income":         0.0,
            "monthly_parttime_income":       0.0,
            "risk_appetite":                 risk,
            "inflation_rate":                0.03,
            "income_growth_rate":            0.03,
        }
    return None

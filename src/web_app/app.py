"""
AI Finance Assistant — Streamlit chat application.

Single chat interface. The router picks the right agent behind the scenes;
rich panels (charts, tables, news cards) render inline below each response
based on which agent was used. No tabs shown upfront.
"""
import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of how Streamlit is launched
sys.path.insert(0, str(Path(__file__).parents[2]))

import streamlit as st

from src.web_app.session import (
    init_session, get_app, add_message, clear_chat,
    save_portfolio, clear_portfolio,
)
from src.web_app.components import (
    render_agent_badge,
    render_market_panel,
    render_portfolio_panel,
    render_goal_panel,
    render_news_panel,
    render_goal_form_sidebar,
)

# ---------------------------------------------------------------------------
# Page config — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Your Finance Assistant",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""                                                                                                   
    <style>                                                                                                       
    .stApp { background-color: #FFFDF5; }                                                                         

    /* Remove Deploy button */
    [data-testid="stToolbar"] { display: none !important; }                                                       

    /* Kill the gap — Streamlit reserves space to pin chat input to bottom */                                   
    [data-testid="stBottom"] {                                                                                    
        position: relative !important;                                                                            
        bottom: auto !important;                                                                                
        padding-bottom: 0 !important;                                                                             
    }                                                                                                             

    /* Fix chat input margins and size */                                                                         
    .stChatInput {                                                                                              
        margin: 0 !important;                                                                                   
        padding: 0 !important;                                                                                    
    }
    .stChatInput textarea {                                                                                       
        min-height: 100px !important;                                                                           
        border: 2px solid #1a1a1a !important;                                                                   
        border-radius: 8px !important;                                                                            
        font-size: 15px !important;
    }                                                                                                             

    /* Hide send arrow */                                                                                       
    .stChatInput button { display: none !important; }                                                             
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state bootstrap
# ---------------------------------------------------------------------------
init_session()

# ---------------------------------------------------------------------------
# Sidebar — branding + controls + contextual goal form
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💰 Finnie's Corner")
    st.caption(
        "Ask me anything about investing, your portfolio, market news, "
        "retirement planning, or US tax concepts."
    )
    st.divider()

    st.markdown("**What I can help with:**")
    st.markdown(
        "- 🎓 Investing concepts & FAQs\n"
        "- 📂 Portfolio analysis\n"
        "- 📈 Stock & market analysis\n"
        "- 🏦 Retirement planning\n"
        "- 📰 Market news & sentiment\n"
        "- 🧾 Tax education"
    )
    st.divider()

    # Show the retirement profile form when goal_planning was last used
    # OR the user explicitly requests it
    show_goal_form = (
        st.session_state.last_agent == "goal_planning"
        or st.session_state.show_goal_form
    )
    if show_goal_form:
        submitted_profile = render_goal_form_sidebar()
        if submitted_profile:
            st.session_state.goal_profile = submitted_profile
            # Clear existing chat and auto-run a fresh projection query.
            clear_chat()
            st.session_state.chat_started = True
            st.session_state._pending_query = "Analyse my retirement profile and show my projection."
            st.rerun()
    else:
        if st.button("📋 Add retirement profile", use_container_width=True):
            st.session_state.show_goal_form = True
            st.rerun()

    # Portfolio status — show loaded tickers with a clear button
    if st.session_state.portfolio_tickers:
        st.markdown("**Portfolio on file:**")
        st.caption(", ".join(st.session_state.portfolio_tickers))
        if st.button("🗑️ Clear portfolio", use_container_width=True):
            clear_portfolio()
            st.rerun()
        st.divider()

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        clear_chat()
        st.rerun()

# ---------------------------------------------------------------------------
# Main area — title + chat history
# ---------------------------------------------------------------------------
st.markdown("# Finnie - Your Finance Assistant")
st.caption(
    "Ask a question to get started — I'll route it to the right specialist automatically."
)

# Suggested starter prompts — hidden once the user has asked anything,
# and restored after a chat clear.
if not st.session_state.chat_started:
    st.markdown("**Try asking:**")
    cols = st.columns(3)
    prompts = [
        "What is dollar-cost averaging?",
        "How is AAPL stock performing?",
        "What are the 2025 401(k) contribution limits?",
        "Summarise today's market news",
        "I own 50 shares of Apple and 30 of Microsoft",
        "When can I retire if I save $500/month?",
    ]
    buttons_clicked = []
    for i, col in enumerate(cols):
        with col:
            for prompt in prompts[i * 2 : i * 2 + 2]:
                if st.button(prompt, use_container_width=True, key=f"starter_{i}_{prompt[:10]}"):
                    buttons_clicked.append(prompt)

    # Mark chat as started immediately so the buttons don't reappear
    # on the rerun triggered by st.rerun() below.
    if buttons_clicked:
        st.session_state.chat_started = True
        st.session_state._pending_query = buttons_clicked[0]
        st.rerun()

# ---------------------------------------------------------------------------
# Render existing chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Render inline rich panel for assistant messages
        if msg["role"] == "assistant":
            meta = msg.get("metadata", {})
            agents_in_msg = meta.get("_agents") or [msg.get("agent", "")]
            render_agent_badge(agents_in_msg)
            agent = msg.get("agent", "")

            if agent == "market_analysis":
                render_market_panel(meta)
            elif agent == "portfolio_analysis":
                render_portfolio_panel(meta)
            elif agent == "goal_planning":
                render_goal_panel(meta)
            elif agent == "news_synthesizer":
                render_news_panel(meta)

# ---------------------------------------------------------------------------
# Chat input + query processing
# ---------------------------------------------------------------------------

# Check for a pending query injected by a starter button
pending = st.session_state.pop("_pending_query", None)
# st.markdown("### Ask Finnie anything about your finances")
user_input = st.chat_input("Ask Finnie anything about your finances....") or pending

if user_input:
    st.session_state.chat_started = True   # hide starter prompts from now on

    # Mask any profanity in the displayed text (the raw query is still sent
    # to the graph so the preprocessor can detect and block it properly).
    from src.workflow.preprocessor import _profanity_filter
    display_input = _profanity_filter.censor(user_input)

    # Display user message immediately (censored version)
    add_message("user", display_input)
    with st.chat_message("user"):
        st.markdown(display_input)

    # Run the workflow — stream tokens as they arrive so the user sees text
    # immediately instead of waiting for the full response.
    with st.chat_message("assistant"):
        try:
            from src.workflow.graph import stream_query, get_stream_final_state

            # Build conversation history from session messages so agents
            # retain multi-turn context (last 10 turns = 5 exchanges).
            prior_history = [
                (msg["role"], msg["content"])
                for msg in st.session_state.messages[-10:]
                if msg["role"] in ("user", "assistant")
            ]

            # "Retrieving..." shown in the chat bubble until the first token arrives.
            retrieving_slot = st.empty()
            retrieving_slot.markdown("Retrieving...")

            token_stream = stream_query(
                query=user_input,
                portfolio_tickers=st.session_state.portfolio_tickers,
                portfolio_holdings=st.session_state.portfolio_holdings,
                goal_profile=st.session_state.goal_profile,
                prior_history=prior_history,
                app=get_app(),
            )

            # Wrap the raw stream: clear the "Retrieving..." slot on the first token,
            # then yield all chunks normally.
            # Use a list (mutable) so the inner function can flip the flag —
            # nonlocal doesn't work at Streamlit's module-level scope.
            _seen = [False]

            def _stream_with_indicator():
                for chunk in token_stream:
                    if not _seen[0]:
                        retrieving_slot.empty()   # replace "Retrieving..." with nothing
                        _seen[0] = True
                    yield chunk

            # st.spinner restores the running-athlete animation in the header.
            # st.write_stream renders tokens into the chat bubble as they arrive.
            with st.spinner(""):
                response = st.write_stream(_stream_with_indicator())
            response = response or ""

            # Retrieve the rest of the state (agent, metadata, correction note).
            final_state = get_stream_final_state("latest")

            agent           = final_state.get("agent", "finance_qa")
            agents          = final_state.get("agents") or [agent]
            metadata        = final_state.get("metadata", {})
            correction_note = final_state.get("query_correction_note")
            # Store agents list in metadata so chat history can re-render badges
            metadata["_agents"] = agents

            # If the preprocessor blocked the query (profanity), the stream
            # yielded nothing — clear the "Retrieving..." slot and show the
            # blocked response stored in state.
            if not response:
                retrieving_slot.empty()
                response = final_state.get("response", "")
                if response:
                    st.markdown(response)

            # Show spell-correction hint below the response
            if correction_note:
                st.caption(f"✏️ {correction_note}")

            render_agent_badge(agents)

            # Persist selected agent for sidebar context
            st.session_state.last_agent = agent

            # If the portfolio agent parsed holdings, persist to session + disk
            # so future queries and app restarts already know the portfolio.
            if metadata.get("portfolio_tickers"):
                st.session_state.portfolio_tickers = metadata["portfolio_tickers"]
                holdings = metadata.get("portfolio_holdings", [])
                st.session_state.portfolio_holdings = holdings
                save_portfolio(metadata["portfolio_tickers"], holdings)

            # Render inline rich panel
            if agent == "market_analysis":
                render_market_panel(metadata)
            elif agent == "portfolio_analysis":
                render_portfolio_panel(metadata)
            elif agent == "goal_planning":
                render_goal_panel(metadata)
                # Auto-show goal form sidebar if no profile yet
                if not st.session_state.goal_profile:
                    st.session_state.show_goal_form = True
            elif agent == "news_synthesizer":
                render_news_panel(metadata)

            # Persist to session history
            add_message("assistant", response, agent=agent, metadata=metadata)

            # Rerun so the page re-renders cleanly:
            # - hides the starter-prompt buttons (chat_started is now True)
            # - redraws the full chat history from session state
            st.rerun()

        except Exception as exc:
            error_msg = (
                "I'm sorry, I ran into an unexpected error. "
                "Please try again in a moment."
            )
            st.error(f"Error: {exc}")
            st.markdown(error_msg)
            add_message("assistant", error_msg)

"""
LangGraph state schema for the AI Finance Assistant workflow.

AgentState is the single shared object that flows through every node
in the graph. Nodes read from it, write to it, and return partial
updates — LangGraph merges those updates automatically.
"""
from typing import Optional
from typing_extensions import TypedDict, Annotated
import operator


class AgentState(TypedDict):
    """
    Shared state passed between all nodes in the workflow graph.

    Fields
    ------
    query       : The raw user query string for the current turn.
    agent       : Name of the selected specialist agent (set by router).
    response    : Final text response returned to the user.
    history     : Running (role, content) conversation history for BaseAgent.
                  Uses `operator.add` so each node can append without
                  overwriting the full list.
    metadata    : Structured extras keyed by agent name — e.g.:
                    - "yearly_breakdown": list[dict]  (GoalPlanningAgent)
                    - "articles": list[dict]           (NewsSynthesizerAgent)
                    - "trending": list[tuple]          (NewsSynthesizerAgent)
                  Streamlit reads these for charts and tables.
    error       : Non-None when a node fails gracefully.
    portfolio_tickers : Optional ticker list passed in from the Portfolio tab.
    goal_profile : Optional RetirementProfile dict passed in from the Goals tab.
    """

    query: str
    agent: str                    # primary agent (first in agents list) — used by UI for badge/panel
    agents: list[str]             # full ordered list of agents to run (1-3)
    sub_responses: list[dict]     # each agent's {agent, response, metadata} — used by synthesis
    response: str                 # final response shown to user
    history: Annotated[list[tuple[str, str]], operator.add]
    metadata: dict
    error: Optional[str]
    portfolio_tickers: Optional[list[str]]
    portfolio_holdings: Optional[list[dict]]   # full holdings: [{ticker, shares, purchase_price, sector}, ...]
    goal_profile: Optional[dict]
    query_correction_note: Optional[str]  # e.g. "Fixed: 'retierment' → 'retirement'"

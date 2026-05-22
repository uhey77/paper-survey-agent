from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from survey_agent.nodes import save_to_kb, search_papers, should_continue, summarize
from survey_agent.state import AgentState


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("search_papers", search_papers)
    workflow.add_node("summarize", summarize)
    workflow.add_node("save_to_kb", save_to_kb)

    workflow.add_edge(START, "search_papers")
    workflow.add_edge("search_papers", "summarize")
    workflow.add_conditional_edges(
        "summarize",
        should_continue,
        {
            "continue": "summarize",
            "save": "save_to_kb",
        },
    )
    workflow.add_edge("save_to_kb", END)

    return workflow.compile()

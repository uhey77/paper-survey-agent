from __future__ import annotations

from survey_agent.llm import GeminiProvider, WORKER_MODEL
from survey_agent.models import PaperSummary
from survey_agent.state import AgentState
from survey_agent.tools.arxiv_tool import search_arxiv_papers
from survey_agent.tools.knowledge_base import KnowledgeBase


def search_papers(state: AgentState) -> AgentState:
    query = state["query"]
    max_results = state.get("max_results", 5)
    papers = search_arxiv_papers(query=query, max_results=max_results)
    return {
        "papers": papers,
        "current_index": 0,
        "summaries": [],
        "errors": [],
    }


def summarize(state: AgentState) -> AgentState:
    papers = state.get("papers", [])
    current_index = state.get("current_index", 0)
    if current_index >= len(papers):
        return {}

    paper = papers[current_index]
    summaries = list(state.get("summaries", []))
    errors = list(state.get("errors", []))

    try:
        provider = GeminiProvider()
        summary_text = provider.summarize_paper(paper, query=state["query"])
        summaries.append(
            PaperSummary(
                paper=paper,
                summary=summary_text,
                model=WORKER_MODEL,
            )
        )
    except Exception as exc:
        errors.append(f"{paper.arxiv_id}: {exc}")

    return {
        "summaries": summaries,
        "current_index": current_index + 1,
        "errors": errors,
    }


def should_continue(state: AgentState) -> str:
    if state.get("current_index", 0) < len(state.get("papers", [])):
        return "continue"
    return "save"


def save_to_kb(state: AgentState) -> AgentState:
    summaries = state.get("summaries", [])
    if not summaries:
        return {"saved_count": 0}

    kb = KnowledgeBase(state.get("kb_dir", "data"))
    try:
        saved_count = kb.save_many(summaries, query=state["query"])
    finally:
        kb.close()

    return {"saved_count": saved_count}

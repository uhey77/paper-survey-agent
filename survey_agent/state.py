from __future__ import annotations

from typing import TypedDict

from survey_agent.models import Paper, PaperSummary


class AgentState(TypedDict, total=False):
    query: str
    max_results: int
    kb_dir: str
    papers: list[Paper]
    current_index: int
    summaries: list[PaperSummary]
    saved_count: int
    errors: list[str]

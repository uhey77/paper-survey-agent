from __future__ import annotations

import arxiv

from survey_agent.models import Paper


def search_arxiv_papers(query: str, max_results: int) -> list[Paper]:
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    papers: list[Paper] = []
    for result in client.results(search):
        papers.append(
            Paper(
                arxiv_id=result.get_short_id(),
                title=_normalize_space(result.title),
                authors=[author.name for author in result.authors],
                abstract=_normalize_space(result.summary),
                pdf_url=result.pdf_url,
                entry_url=result.entry_id,
                published=result.published,
                categories=list(result.categories),
            )
        )

    return papers


def _normalize_space(value: str) -> str:
    return " ".join(value.split())

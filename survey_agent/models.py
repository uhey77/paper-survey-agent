from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class Paper(BaseModel):
    model_config = ConfigDict(frozen=True)

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    pdf_url: str
    entry_url: str
    published: datetime | None
    categories: list[str]

    @property
    def authors_text(self) -> str:
        return ", ".join(self.authors)


class PaperSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    paper: Paper
    summary: str
    model: str

    def as_document(self) -> str:
        return "\n\n".join(
            [
                f"Title: {self.paper.title}",
                f"Authors: {self.paper.authors_text}",
                f"arXiv: {self.paper.arxiv_id}",
                "Summary:",
                self.summary,
            ]
        )

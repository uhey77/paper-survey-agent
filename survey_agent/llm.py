from __future__ import annotations

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from survey_agent.models import Paper


ROUTING_MODEL = "gemini-2.5-flash"
WORKER_MODEL = "gemini-2.5-flash-lite"


class SummaryPrompt:
    def __init__(self, paper: Paper, query: str) -> None:
        self.paper = paper
        self.query = query

    @property
    def categories_text(self) -> str:
        return ", ".join(self.paper.categories)

    @property
    def output_format(self) -> str:
        return (
            "## 何を解いた論文か\n"
            "## 主な貢献\n"
            "## 手法の要点\n"
            "## 実験・結果\n"
            "## 限界・注意点\n"
            "## このクエリとの関連度\n"
        )

    @property
    def system_prompt(self) -> str:
        return (
            "あなたは論文サーベイ用の研究アシスタントです。\n"
            "検索クエリとの関係を意識して、arXiv 論文を日本語で簡潔に要約してください。\n"
            "\n"
            "出力形式:\n"
            f"{self.output_format}"
        )

    @property
    def user_prompt(self) -> str:
        return (
            "検索クエリ:\n"
            f"{self.query}\n"
            "\n"
            "論文:\n"
            f"- Title: {self.paper.title}\n"
            f"- Authors: {self.paper.authors_text}\n"
            f"- arXiv ID: {self.paper.arxiv_id}\n"
            f"- Categories: {self.categories_text}\n"
            "- Abstract:\n"
            f"{self.paper.abstract}\n"
        )


class GeminiProvider:
    def __init__(self, worker_model: str = WORKER_MODEL) -> None:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY が未設定です。`.env` に GOOGLE_API_KEY=... を設定してください。"
            )

        self.worker_model = worker_model
        self._client = genai.Client(api_key=api_key)

    def summarize_paper(self, paper: Paper, query: str) -> str:
        prompt = SummaryPrompt(paper=paper, query=query)
        response = self._client.models.generate_content(
            model=self.worker_model,
            contents=prompt.user_prompt,
            config=types.GenerateContentConfig(system_instruction=prompt.system_prompt),
        )

        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError(f"Gemini から要約テキストが返りませんでした: {paper.arxiv_id}")

        return text.strip()

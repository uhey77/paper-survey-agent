from __future__ import annotations

import os

from dotenv import load_dotenv
from google import genai

from survey_agent.models import Paper


ROUTING_MODEL = "gemini-2.5-flash"
WORKER_MODEL = "gemini-2.5-flash-lite"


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
        prompt = build_summary_prompt(paper, query)
        response = self._client.models.generate_content(
            model=self.worker_model,
            contents=prompt,
        )

        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError(f"Gemini から要約テキストが返りませんでした: {paper.arxiv_id}")

        return text.strip()


def build_summary_prompt(paper: Paper, query: str) -> str:
    return f"""あなたは論文サーベイ用の研究アシスタントです。
検索クエリとの関係を意識して、次の arXiv 論文を日本語で簡潔に要約してください。

検索クエリ:
{query}

論文:
- Title: {paper.title}
- Authors: {paper.authors_text}
- arXiv ID: {paper.arxiv_id}
- Categories: {", ".join(paper.categories)}
- Abstract:
{paper.abstract}

出力形式:
## 何を解いた論文か
## 主な貢献
## 手法の要点
## 実験・結果
## 限界・注意点
## このクエリとの関連度
"""

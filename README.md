# 論文サーベイ知識ベースエージェント

LangGraph を使った、arXiv 論文サーベイ用のマルチエージェントシステム。
学習しながら段階的に育てる前提で構成している。

## 第1段階(このリポジトリの現状)

単一エージェントで、LangGraph のコアである **StateGraph・条件分岐エッジ・ループ**
を体得する。

```
START → search_papers → summarize → [should_continue?]
                            ↑___________| (未要約あり: ループ)
                                        ↓ (全完了)
                                      save_to_kb → END
```

- `search_papers` : arXiv から論文を収集
- `summarize`     : Gemini で 1 件ずつ要約(ループで全件処理)
- `should_continue` : 条件分岐エッジ。残りがあれば summarize に戻る
- `save_to_kb`    : ローカル知識ベース(SQLite + ChromaDB)に保存

## セットアップ

```bash
uv sync
cp .env.example .env
# .env に GOOGLE_API_KEY=... を設定
```

## 実行

```bash
uv run python main.py "multilingual sentence embeddings"
uv run python main.py "domain adaptation for LLM" --max 3
```

## Gemini モデル構成(ティアード)

| 用途 | モデル | 理由 |
|------|--------|------|
| 判断・ルーティング | `gemini-2.5-flash` | 推論力が要る |
| 要約(worker) | `gemini-2.5-flash-lite` | 量が出るので最速・最安に。高ボリュームな分類・要約向け |

> 注: `gemini-2.0-flash` / `2.0-flash-lite` は 2026-06-01 にシャットダウン予定のため、
> worker は後継の `2.5-flash-lite` を採用。

`survey_agent/llm.py` の定数を変えれば全ノードのモデルを一括変更できる。

## ディレクトリ構成

```
survey_agent/
├── state.py          State 定義(グラフが受け渡す TypedDict)
├── models.py         ドメインモデル(Pydantic: Paper / PaperSummary)
├── llm.py            Gemini プロバイダ(ティアード構成)
├── nodes.py          各ノードと条件分岐ロジック ← 学習の中心
├── graph.py          StateGraph の組み立て     ← 学習の中心
└── tools/
    ├── arxiv_tool.py      arXiv 検索(認証不要)
    └── knowledge_base.py  ローカル保存(後で Notion に差し替え可能)
```

## 今後のロードマップ

### 第2段階: マルチエージェント化
`search_papers` を Supervisor + 複数 Researcher に拡張。
`Command` / handoff によるエージェント間制御を学ぶ。
Supervisor に `gemini-2.5-flash`、Researcher に `gemini-2.5-flash-lite`。

### 第3段階: 並列化とサブグラフ
`Send` API で複数論文の要約を動的並列化。
各 Researcher を RAG ノードを持つサブグラフに昇格。
`knowledge_base.search()` を使った RAG で既存知識を参照。

### 第4段階: 永続化と human-in-the-loop
`graph.compile(checkpointer=...)` で状態を永続化し、中断・再開を可能に。
`interrupt()` で「この論文を保存してよいか」をユーザーに確認するステップを挿入。
保存先を Notion に切り替え(`KnowledgeBase` のインターフェースは維持)。

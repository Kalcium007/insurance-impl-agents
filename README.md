# insurance-impl-agents

Production-style LangGraph agents for insurance implementation work: RAG over
policy/claims documents, tool calls into product configuration (SQLite), and
guardrails that force citations and refuse unsupported answers.

Built as a portfolio project for Associate Agentic AI Engineer work
(plan → retrieve → grade → generate → critique → human review).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# ingest sample docs + seed SQLite
python scripts/ingest_demo.py

# ask a question (mock LLM if no provider configured)
python scripts/ask.py "What is the waiting period for Aegis Motor Comprehensive own-damage claims?"

# run evaluation
python scripts/run_eval.py

# optional REST API
python scripts/serve.py
```

## LLM providers

Set in `.env` (any one):

```
LLM_PROVIDER=mock            # default; extractive, offline
LLM_PROVIDER=ollama          # OLLAMA_MODEL=gemma3, OLLAMA_URL=http://localhost:11434
LLM_PROVIDER=openai_compat   # OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL
```

`mock` still runs the full graph (plan/retrieve/grade/critique) using
extractive answers from retrieved chunks. Tests never require a network.

## Layout

| Path | Role |
|---|---|
| `src/impl_agents/ingest.py` | Load markdown, heading-aware chunking |
| `src/impl_agents/store.py` | TF-IDF vectors + SQLite chunk/product tables |
| `src/impl_agents/llm.py` | mock / ollama / openai-compatible clients |
| `src/impl_agents/tools.py` | JSON-schema tools (search_docs, get_product, calc_premium) |
| `src/impl_agents/guardrails.py` | citation check, refusal, overconfidence, retry budget |
| `src/impl_agents/graph.py` | LangGraph workflow |
| `src/impl_agents/api.py` | Flask `/ask`, `/review`, `/health` |
| `eval/questions.jsonl` | eval set with expected keywords / sources |
| `tests/` | pytest unit + graph tests (mock LLM) |

## Graph

```mermaid
flowchart LR
    A[plan] --> B[retrieve]
    B --> C[grade]
    C -- low similarity + retries left --> D[rewrite]
    D --> B
    C -- ok --> E[generate]
    C -- no docs / retries exhausted --> H[human_review]
    E --> F[critique]
    F -- fail + retries left --> E
    F -- fail + no retries --> H
    F -- pass --> OUT[end]
    H --> OUT
```

## Design choices

- **TF-IDF embeddings** (scikit-learn): runs offline, no model download.
  Swap `store.py::embed` for a sentence-transformer without changing the graph.
- **SQLite** for product config and chunk metadata (JD: basic SQL).
- **Citations required**: every claim must name a source file; uncited drafts fail critique.
- **No invented LangGraph/RAG experience** in the resume until this repo runs.

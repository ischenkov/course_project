# Multi-agent systems — Research supervisor & Market Analyst

This repository contains two orchestration paths:

1. **Research supervisor** (`main.py`) — LangChain supervisor with HITL `save_report`, delegating to **ACP** subagents (planner / researcher / critic) and Langfuse tracing.
2. **Market Analyst** (`market_main.py`) — **LangGraph** `StateGraph` with an **Evaluator–Optimizer** loop (**Analyst ↔ Critic**, up to five revision rounds) and **Command**-based routing from the critic, then a **Compiler** that emits `FinalReport` and writes the deliverable `.md` via the same disk helper as ReportMCP ([project_market_analyst.md](project_market_analyst.md)).

## Market Analyst architecture

```mermaid
flowchart LR
  subgraph graph [LangGraph StateGraph]
    START([START]) --> Analyst[Analyst DraftReport]
    Analyst --> Critic[Critic CriticFeedback]
    Critic -->|Command goto analyst| Analyst
    Critic -->|Command goto compiler| Compiler[Compiler FinalReport]
    Compiler --> END([END])
  end
  SearchMCP[SearchMCP tools]
  KB[(FAISS index from data/)]
  Analyst --> SearchMCP
  Analyst --> KB
  Critic --> SearchMCP
  Compiler --> FS[write_report_to_disk]
```

- **Structured outputs:** `DraftReport`, `CriticFeedback`, `FinalReport` — see [market_schemas.py](market_schemas.py).
- **Tracing:** each LLM sub-call receives LangChain `RunnableConfig` metadata `agent` (`analyst` / `critic` / `compiler`) and `analyst_critic_iteration` (draft pass index). Parent span `market_pipeline_turn` is created in [market_main.py](market_main.py).
- **RAG corpus:** curated notes under [data/](data/) (current bundle: **crude oil prices / OPEC / benchmarks**). Run `python ingest.py` after adding or changing files.

## Requirements

- Python **3.11+**
- `OPENAI_API_KEY` in `.env`
- **Langfuse** (optional for supervisor prompt hosting; market prompts fall back to [tests/fixtures/prompts.json](tests/fixtures/prompts.json) if a prompt is missing in Langfuse)

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill OPENAI_API_KEY and optionally LANGFUSE_*
```

### Langfuse prompts

```bash
.venv/bin/python scripts/seed_langfuse_prompts.py
```

Seeds seven text prompts (`supervisor`, `planner`, `researcher`, `critic`, `market_analyst`, `market_critic`, `market_compiler`).

### Knowledge index (RAG)

```bash
.venv/bin/python ingest.py
```

## Running the Market Analyst pipeline

**Terminal 1 — SearchMCP** (DuckDuckGo + `knowledge_search` over the local index):

```bash
.venv/bin/python mcp_servers/search_mcp.py
```

**Terminal 2 — run the graph**

```bash
.venv/bin/python market_main.py
# or with explicit topic + scope words:
.venv/bin/python market_main.py "European passenger EV market" policy charging competition 2025
# optional focus list:
.venv/bin/python market_main.py "Global crude oil prices" --focus Brent,OPEC+,geopolitics
```

Final markdown is written under `output/` (see `write_report_to_disk` in [tool_impl.py](tool_impl.py)). JSON state (draft, feedback, `final_report`, `saved_report_path`) is printed to stdout.

## Running the original supervisor chat

In **three** extra terminals start ReportMCP and ACP, then:

```bash
.venv/bin/python mcp_servers/report_mcp.py
.venv/bin/python acp_server.py
.venv/bin/python main.py
```

Or use `./run.sh` after those backends are up.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

Use `python -m pytest` so the interpreter matches `.venv` (avoids picking up another global `pytest`).

**Market LLM-as-a-Judge** (needs live SearchMCP, real OpenAI key, index built with `ingest.py`):

```bash
RUN_MARKET_JUDGE=1 .venv/bin/pytest tests/test_market_judge.py -v
```

Document results under [tests/results/](tests/results/) (see [tests/results/market_judge_baseline.json](tests/results/market_judge_baseline.json)).

## Course submission checklist

| Artifact | Where |
|----------|--------|
| Source code | This repo |
| Demo (video/GIF) | Record `market_main.py` run; link or file noted in [screenshots/DELIVERABLES.md](screenshots/DELIVERABLES.md) |
| Langfuse screenshots | Same folder + README reference |
| Test results | `pytest` log + `tests/results/market_judge_*.json` / tee output |

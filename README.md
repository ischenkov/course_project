# Мультиагентні системи — Research supervisor і Market Analyst

У репозиторії є **два** сценарії оркестрації:

1. **Research supervisor** (`main.py`) — супервізор LangChain із HITL `save_report`, делегування в підагентів **ACP** (planner / researcher / critic) і трасування Langfuse.
2. **Market Analyst** (`market_main.py`) — **LangGraph** `StateGraph` із циклом **Evaluator–Optimizer** (**Analyst ↔ Critic**, до п’яти раундів доопрацювання), маршрутизація **Command** від критика, далі **Compiler**, який формує `FinalReport` і записує підсумковий **`.md`** тим самим дисковим хелпером, що й ReportMCP (детальний опис курсового: [project_market_analyst.md](project_market_analyst.md)).

## Схема: Research supervisor

```mermaid
flowchart TB
  subgraph sup [LangChain супервізор + HITL]
    U([Користувач]) --> S[Супервізор]
    S --> P[Planner MCP/ACP]
    S --> R[Researcher MCP/ACP]
    S --> C[Critic MCP/ACP]
    S --> H[save_report — пауза на схвалення]
    H --> OUT[Звіт у файл через ReportMCP]
  end
```

## Схема: Market Analyst (LangGraph)

```mermaid
flowchart LR
  subgraph graph [LangGraph StateGraph]
    START([ПОЧАТОК]) --> Analyst[Аналітик DraftReport]
    Analyst --> Critic[Критик CriticFeedback]
    Critic -->|Command → analyst| Analyst
    Critic -->|Command → compiler| Compiler[Компілятор FinalReport]
    Compiler --> END([КІНЕЦЬ])
  end
  SearchMCP[SearchMCP]
  KB[(FAISS з data/)]
  Analyst --> SearchMCP
  Analyst --> KB
  Critic --> SearchMCP
  Compiler --> FS[Запис .md на диск]
```

- **Структуровані відповіді:** `DraftReport`, `CriticFeedback`, `FinalReport` — див. [market_schemas.py](market_schemas.py).
- **Трасування:** кожен підвиклик LLM отримує у `RunnableConfig` метадані `agent` (`analyst` / `critic` / `compiler`) та `analyst_critic_iteration` (номер проходу черновика). Батьківський спан `market_pipeline_turn` створюється в [market_main.py](market_main.py).
- **Корпус RAG:** підготовлені тексти в [data/](data/) (зараз тематика **нафта / ціни / OPEC / бенчмарки**). Після змін у файлах запускай `ingest.py`.

## Вимоги

- Python **3.11+**
- `OPENAI_API_KEY` у `.env`
- **Langfuse** (необов’язково для супервізора та хостингу промптів; для market-промптів є fallback на [tests/fixtures/prompts.json](tests/fixtures/prompts.json), якщо в Langfuse немає відповідного промпту)

## Встановлення

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # додай OPENAI_API_KEY і за потреби LANGFUSE_*
```

### Промпти в Langfuse

```bash
.venv/bin/python scripts/seed_langfuse_prompts.py
```

Створює сім текстових промптів: `supervisor`, `planner`, `researcher`, `critic`, `market_analyst`, `market_critic`, `market_compiler`.

### Індекс знань (RAG)

```bash
.venv/bin/python ingest.py
```

## Запуск пайплайну Market Analyst

**Термінал 1 — SearchMCP** (DuckDuckGo + `knowledge_search` по локальному індексу):

```bash
.venv/bin/python mcp_servers/search_mcp.py
```

**Термінал 2 — граф**

```bash
.venv/bin/python market_main.py
# або явно тема + слова скоупу:
.venv/bin/python market_main.py "Global crude oil prices" Brent supply OPEC 2026
# опційно список фокусів:
.venv/bin/python market_main.py "Global crude oil prices" --focus Brent,OPEC+,geopolitics
```

Фінальний markdown зберігається в `output/` (див. `write_report_to_disk` у [tool_impl.py](tool_impl.py)). У stdout друкується JSON стану (чернетка, feedback, `final_report`, `saved_report_path`).

## Запуск оригінального чату супервізора

У **трьох** додаткових терміналах підніми ReportMCP і ACP, потім:

```bash
.venv/bin/python mcp_servers/report_mcp.py
.venv/bin/python acp_server.py
.venv/bin/python main.py
```

Або `./run.sh`, коли ці бекенди вже запущені.

## Тести

```bash
.venv/bin/python -m pytest tests/ -q
```

Краще саме `python -m pytest`, щоб використовувався інтерпретатор з `.venv` (інакше може підхопитися глобальний `pytest`).

**Market LLM-as-a-Judge** (потрібні живий SearchMCP, справжній ключ OpenAI, зібраний індекс після `ingest.py`):

```bash
RUN_MARKET_JUDGE=1 .venv/bin/pytest tests/test_market_judge.py -v
```

**Golden e2e** (`tests/test_e2e.py`): за замовчуванням — **3** перші записи з `golden_dataset.json` (`E2E_MAX_EXAMPLES`). Усі **15** — змінна `E2E_FULL=1`. Еталонні метрики — [tests/results/e2e_baseline.json](tests/results/e2e_baseline.json); щоб оновити файл на повний набір (потрібні SearchMCP, ReportMCP, ACP і `OPENAI_API_KEY`):

```bash
.venv/bin/python scripts/regenerate_e2e_baseline.py
```

або `E2E_FULL=1 REGEN_E2E_BASELINE=1 .venv/bin/pytest tests/test_e2e.py -q`.
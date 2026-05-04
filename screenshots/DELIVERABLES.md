# Course deliverables (screenshots & demo)

## Langfuse

1. Run the market pipeline with Langfuse keys in `.env` (see root `README.md`).
2. Open your Langfuse project → Traces.
3. Filter by tag `market_pipeline` or look for span names `market_analyst`, `market_critic`, `market_compiler`.
4. Capture **1–2 screenshots** showing nested LLM calls, latency/tokens, and metadata (`agent`, `analyst_critic_iteration`).
5. Save PNG files in this folder (e.g. `langfuse_trace_market.png`) and reference them from the root README.

## Demo video or GIF

1. Start SearchMCP (`python mcp_servers/search_mcp.py`).
2. Run `.venv/bin/python market_main.py "Global crude oil prices" Brent OPEC geopolitics` (or your topic).
3. Record the terminal (or IDE) showing the JSON result and the saved report path under `output/`.
4. Attach the video/GIF link or file path in the root README.

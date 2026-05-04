"""Market LangGraph compiles (no live LLM)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")


def test_market_graph_compiles():
    from config import Settings
    from market_graph import build_market_analyst_graph

    g = build_market_analyst_graph(Settings())
    assert g is not None
    assert hasattr(g, "ainvoke")

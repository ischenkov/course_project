"""LangGraph StateGraph: Evaluator-Optimizer (Analyst ↔ Critic) + Compiler; Critic routes via Command."""

from __future__ import annotations

import json
import os
import re
import sys
import uuid
from typing import Any, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langchain_openai import ChatOpenAI

from agent_factory import create_agent
from agents._llm import chat_model
from config import Settings
from market_schemas import CriticFeedback, DraftReport, FinalReport
from mcp_utils import mcp_tools_to_langchain
from text_sanitize import strip_surrogates_deep
from tool_impl import write_report_to_disk

# One initial draft plus up to five revision rounds after NEEDS_REVISION (course spec).
MAX_ANALYST_PASSES = 6


def _pipeline_progress(msg: str) -> None:
    """Short CLI/demo lines on stderr; disable with MARKET_PIPELINE_PROGRESS=0."""
    if os.environ.get("MARKET_PIPELINE_PROGRESS", "1").strip() == "0":
        return
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


class MarketAnalystState(TypedDict, total=False):
    topic: str
    scope: str
    focus_areas: list[str]
    draft: dict[str, Any]
    feedback: dict[str, Any]
    analyst_pass: int
    changes_made: list[str]
    final_report: dict[str, Any]
    saved_report_path: str
    revision_forced: bool
    error: str


def _load_market_prompt(slug: str) -> str:
    """Langfuse production label, test overrides, or bundled tests/fixtures/prompts.json."""
    import json
    from pathlib import Path

    from prompts_langfuse import _TEST_OVERRIDES, get_system_prompt

    if _TEST_OVERRIDES is not None and slug in _TEST_OVERRIDES:
        return _TEST_OVERRIDES[slug]
    fixture = Path(__file__).resolve().parent / "tests" / "fixtures" / "prompts.json"
    if fixture.is_file():
        blob = json.loads(fixture.read_text(encoding="utf-8"))
        if slug in blob:
            return blob[slug]
    return get_system_prompt(slug)


def _child_config(
    parent: RunnableConfig | None, *, agent: str, analyst_critic_iteration: int
) -> RunnableConfig:
    meta: dict[str, Any] = {"agent": agent, "analyst_critic_iteration": analyst_critic_iteration}
    if parent and parent.get("metadata"):
        meta = {**dict(parent["metadata"]), **meta}
    out: RunnableConfig = {"metadata": meta}
    if parent and parent.get("callbacks"):
        out["callbacks"] = parent["callbacks"]
    if parent and parent.get("configurable"):
        out["configurable"] = dict(parent["configurable"])
    return out


def _topic_slug(topic: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", topic.strip().lower()).strip("_")
    return (s[:40] or "report") + f"_{uuid.uuid4().hex[:8]}"


def build_analyst_user_message(state: MarketAnalystState) -> str:
    parts = [
        f"Topic: {state['topic']}",
        f"Scope: {state['scope']}",
        f"Focus areas: {', '.join(state.get('focus_areas') or [])}",
        "",
        "Produce a DraftReport. Every finding must be supportable from tools (knowledge_search and/or web_search/read_url).",
        "List concrete sources (URLs or filenames from the KB) in `sources`. Avoid generic marketing language.",
    ]
    draft = state.get("draft")
    fb = state.get("feedback")
    if draft and fb:
        parts += [
            "",
            "## Revision request",
            "Previous draft (JSON):",
            json.dumps(draft, ensure_ascii=False, indent=2),
            "",
            "Critic verdict and feedback (JSON):",
            json.dumps(fb, ensure_ascii=False, indent=2),
            "",
            "Address `issues` and `missing_perspectives`. Summarize what you changed as bullet lines in your reasoning; the structured output field `data_points` should include any new quantitative facts you add.",
        ]
    return "\n".join(parts)


def build_compiler_user_message(state: MarketAnalystState) -> str:
    draft = state.get("draft") or {}
    fb = state.get("feedback") or {}
    forced = state.get("revision_forced", False)
    return (
        "You are the Report Compiler. Given the APPROVED (or best-effort) draft below, "
        "produce a FinalReport Pydantic object. Do not invent new facts; only reorganize and clarify. "
        f"Revision loop exhausted after max passes: {forced}\n\n"
        f"DRAFT_JSON:\n{json.dumps(draft, ensure_ascii=False, indent=2)}\n\n"
        f"LAST_CRITIC_FEEDBACK_JSON:\n{json.dumps(fb, ensure_ascii=False, indent=2)}"
    )


def final_report_to_markdown(topic: str, report: FinalReport) -> str:
    lines = [
        f"# Market report: {topic}",
        "",
        "## Executive summary",
        report.executive_summary,
        "",
        "## Key findings",
        *[f"- {x}" for x in report.key_findings],
        "",
        "## Recommendations",
        *[f"- {x}" for x in report.recommendations],
        "",
        "## Sources",
        *[f"- {x}" for x in report.sources],
        "",
        "## Methodology",
        report.methodology,
    ]
    return "\n".join(lines)


def build_market_analyst_graph(settings: Settings):
    async def analyst(
        state: MarketAnalystState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        if state.get("error"):
            return {}
        next_pass = state.get("analyst_pass", 0) + 1
        _pipeline_progress(
            f"[market] Analyst: черновик (прохід {next_pass}/{MAX_ANALYST_PASSES}, LLM + інструменти)…"
        )
        try:
            tools = await mcp_tools_to_langchain(settings.search_mcp_url)
        except Exception as e:
            return {"error": f"Analyst tools unavailable: {e}"}
        graph = create_agent(
            chat_model(),
            tools,
            system_prompt=_load_market_prompt("market_analyst"),
            response_format=DraftReport,
            checkpointer=None,
            name="market_analyst",
        )
        cfg = _child_config(config, agent="analyst", analyst_critic_iteration=next_pass)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=build_analyst_user_message(state))]},
            config={**cfg, "recursion_limit": settings.subagent_recursion_limit},
        )
        structured = result.get("structured_response")
        if not isinstance(structured, DraftReport):
            return {"error": "Analyst did not return a valid DraftReport"}
        changes = list(state.get("changes_made") or [])
        if state.get("feedback"):
            changes.append(f"Pass {next_pass}: revised draft after critic feedback")
        else:
            changes.append(f"Pass {next_pass}: initial draft")
        return {
            "draft": strip_surrogates_deep(structured.model_dump(mode="json")),
            "analyst_pass": next_pass,
            "changes_made": changes,
        }

    async def critic(
        state: MarketAnalystState, config: Optional[RunnableConfig] = None
    ) -> Command[
        Literal["analyst", "compiler"]
    ]:
        draft = state.get("draft")
        ap = int(state.get("analyst_pass") or 0)
        if not draft:
            fb = CriticFeedback(
                verdict="NEEDS_REVISION",
                issues=["Missing draft"],
                missing_perspectives=[],
                fact_check_results=[],
                score=0.0,
            )
            _pipeline_progress("[market] Critic: немає чернетки → compiler")
            return Command(
                update={
                    "feedback": fb.model_dump(mode="json"),
                    "revision_forced": True,
                },
                goto="compiler",
            )
        _pipeline_progress(f"[market] Critic: перевірка чернетки (analyst_pass={ap})…")
        try:
            tools = await mcp_tools_to_langchain(settings.search_mcp_url)
        except Exception as e:
            fb = CriticFeedback(
                verdict="NEEDS_REVISION",
                issues=[f"Critic could not load tools: {e}"],
                missing_perspectives=["Independent verification"],
                fact_check_results=[],
                score=3.0,
            )
            _pipeline_progress("[market] Critic: інструменти недоступні → compiler")
            return Command(update={"feedback": fb.model_dump(mode="json")}, goto="compiler")

        graph = create_agent(
            chat_model(),
            tools,
            system_prompt=_load_market_prompt("market_critic"),
            response_format=CriticFeedback,
            checkpointer=None,
            name="market_critic",
        )
        body = (
            "Critique this draft like a devil's advocate. Verify a few strong claims with tools.\n"
            "Return structured CriticFeedback.\n\n"
            f"DRAFT_JSON:\n{json.dumps(draft, ensure_ascii=False, indent=2)}"
        )
        cfg = _child_config(config, agent="critic", analyst_critic_iteration=ap)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=body)]},
            config={**cfg, "recursion_limit": settings.subagent_recursion_limit},
        )
        structured = result.get("structured_response")
        if not isinstance(structured, CriticFeedback):
            fb = CriticFeedback(
                verdict="NEEDS_REVISION",
                issues=["Critic did not return structured output"],
                missing_perspectives=[],
                fact_check_results=[],
                score=4.0,
            )
        else:
            fb = structured
        fb_dict = strip_surrogates_deep(fb.model_dump(mode="json"))
        if fb.verdict == "APPROVED":
            _pipeline_progress("[market] Critic: APPROVED → compiler")
            return Command(update={"feedback": fb_dict, "revision_forced": False}, goto="compiler")
        if fb.verdict == "NEEDS_REVISION" and ap < MAX_ANALYST_PASSES:
            _pipeline_progress("[market] Critic: NEEDS_REVISION → analyst (наступний черновик)")
            return Command(update={"feedback": fb_dict}, goto="analyst")
        _pipeline_progress("[market] Critic: NEEDS_REVISION, ліміт проходів → compiler")
        return Command(
            update={"feedback": fb_dict, "revision_forced": True},
            goto="compiler",
        )

    async def compiler(
        state: MarketAnalystState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        if state.get("error"):
            return {}
        _pipeline_progress("[market] Compiler: FinalReport + запис .md…")
        compiler_llm = ChatOpenAI(
            model=settings.model_name,
            temperature=0.2,
            api_key=settings.api_key.get_secret_value(),
        )
        graph = create_agent(
            compiler_llm,
            [],
            system_prompt=_load_market_prompt("market_compiler"),
            response_format=FinalReport,
            checkpointer=None,
            name="market_compiler",
        )
        ap = int(state.get("analyst_pass") or 0)
        cfg = _child_config(config, agent="compiler", analyst_critic_iteration=ap)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=build_compiler_user_message(state))]},
            config={**cfg, "recursion_limit": 40},
        )
        structured = result.get("structured_response")
        if not isinstance(structured, FinalReport):
            return {"error": "Compiler did not return FinalReport"}
        fr = structured
        md = final_report_to_markdown(state["topic"], fr)
        fname = f"{_topic_slug(state['topic'])}.md"
        disk_msg = write_report_to_disk(fname, md, settings)
        _pipeline_progress(f"[market] Готово: {disk_msg}")
        return {
            "final_report": strip_surrogates_deep(fr.model_dump(mode="json")),
            "saved_report_path": disk_msg,
        }

    g = StateGraph(MarketAnalystState)
    g.add_node("analyst", analyst)
    g.add_node("critic", critic)
    g.add_node("compiler", compiler)
    g.add_edge(START, "analyst")
    g.add_edge("analyst", "critic")
    g.add_edge("compiler", END)
    return g.compile()


async def run_market_pipeline(
    *,
    topic: str,
    scope: str,
    focus_areas: list[str] | None = None,
    settings: Settings | None = None,
    config: RunnableConfig | None = None,
) -> MarketAnalystState:
    s = settings or Settings()
    graph = build_market_analyst_graph(s)
    init: MarketAnalystState = {
        "topic": topic.strip(),
        "scope": scope.strip(),
        "focus_areas": list(focus_areas or []),
        "analyst_pass": 0,
        "changes_made": [],
    }
    return await graph.ainvoke(init, config=config or {})


async def run_market_analyst_once(
    *,
    topic: str,
    scope: str,
    focus_areas: list[str] | None = None,
    draft: dict[str, Any] | None = None,
    feedback: dict[str, Any] | None = None,
    settings: Settings | None = None,
    config: RunnableConfig | None = None,
) -> tuple[DraftReport, list]:
    """Single analyst pass (for LLM-judge tests). Uses SearchMCP tools."""
    s = settings or Settings()
    st: MarketAnalystState = {
        "topic": topic.strip(),
        "scope": scope.strip(),
        "focus_areas": list(focus_areas or []),
        "analyst_pass": 0,
        "changes_made": [],
    }
    if draft is not None:
        st["draft"] = draft
    if feedback is not None:
        st["feedback"] = feedback
    next_pass = st.get("analyst_pass", 0) + 1
    tools = await mcp_tools_to_langchain(s.search_mcp_url)
    graph = create_agent(
        chat_model(),
        tools,
        system_prompt=_load_market_prompt("market_analyst"),
        response_format=DraftReport,
        checkpointer=None,
        name="market_analyst",
    )
    cfg = _child_config(config, agent="analyst", analyst_critic_iteration=next_pass)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=build_analyst_user_message(st))]},
        config={**cfg, "recursion_limit": s.subagent_recursion_limit},
    )
    structured = result.get("structured_response")
    if not isinstance(structured, DraftReport):
        raise RuntimeError("Analyst did not return DraftReport")
    return structured, list(result.get("messages") or [])


async def run_market_critic_once(
    draft: dict[str, Any],
    *,
    settings: Settings | None = None,
    config: RunnableConfig | None = None,
) -> tuple[CriticFeedback, list]:
    """Single critic pass on a draft JSON (for LLM-judge tests)."""
    s = settings or Settings()
    tools = await mcp_tools_to_langchain(s.search_mcp_url)
    graph = create_agent(
        chat_model(),
        tools,
        system_prompt=_load_market_prompt("market_critic"),
        response_format=CriticFeedback,
        checkpointer=None,
        name="market_critic",
    )
    body = (
        "Critique this draft like a devil's advocate.\n\n"
        f"DRAFT_JSON:\n{json.dumps(draft, ensure_ascii=False, indent=2)}"
    )
    cfg = _child_config(config, agent="critic", analyst_critic_iteration=1)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=body)]},
        config={**cfg, "recursion_limit": s.subagent_recursion_limit},
    )
    structured = result.get("structured_response")
    if not isinstance(structured, CriticFeedback):
        raise RuntimeError("Critic did not return CriticFeedback")
    return structured, list(result.get("messages") or [])


async def run_market_compiler_once(
    *,
    topic: str,
    draft: dict[str, Any],
    feedback: dict[str, Any] | None = None,
    revision_forced: bool = False,
    analyst_pass: int = 1,
    settings: Settings | None = None,
    config: RunnableConfig | None = None,
    write_disk: bool = True,
) -> tuple[FinalReport, str, str | None]:
    """Generate FinalReport (+ optional markdown file). Compiler has no search tools."""
    s = settings or Settings()
    st: MarketAnalystState = {
        "topic": topic.strip(),
        "scope": "",
        "focus_areas": [],
        "draft": draft,
        "feedback": feedback or {},
        "analyst_pass": analyst_pass,
        "revision_forced": revision_forced,
    }
    compiler_llm = ChatOpenAI(
        model=s.model_name,
        temperature=0.2,
        api_key=s.api_key.get_secret_value(),
    )
    graph = create_agent(
        compiler_llm,
        [],
        system_prompt=_load_market_prompt("market_compiler"),
        response_format=FinalReport,
        checkpointer=None,
        name="market_compiler",
    )
    cfg = _child_config(config, agent="compiler", analyst_critic_iteration=int(analyst_pass or 1))
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=build_compiler_user_message(st))]},
        config={**cfg, "recursion_limit": 40},
    )
    structured = result.get("structured_response")
    if not isinstance(structured, FinalReport):
        raise RuntimeError("Compiler did not return FinalReport")
    md = final_report_to_markdown(st["topic"], structured)
    path_msg: str | None = None
    if write_disk:
        fname = f"{_topic_slug(st['topic'])}.md"
        path_msg = write_report_to_disk(fname, md, s)
    return structured, md, path_msg

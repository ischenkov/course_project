"""CLI entrypoint for the Market Analyst LangGraph pipeline (course spec)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from contextlib import ExitStack

from langfuse import get_client, propagate_attributes
from langfuse.types import TraceContext

from config import PROJECT_ROOT, Settings
from langfuse_env import langfuse_configured, sync_langfuse_env
from langfuse_tracing import build_graph_config_for_turn, make_langfuse_callback_handler, new_turn_trace_id
from lf_request_context import session_id_var, trace_id_var, user_id_var
from market_graph import run_market_pipeline

settings = Settings()


def _print_startup():
    from service_checks import format_startup_service_report

    print("Market Analyst pipeline (LangGraph Analyst ↔ Critic → Compiler)")
    print("Requires SearchMCP for tools:", format_startup_service_report(settings))
    out = PROJECT_ROOT / settings.output_dir
    print(f"Reports directory: {out.resolve()}/")
    print()


async def _run(
    topic: str,
    scope: str,
    focus: list[str],
    *,
    session_id: str,
    user_id: str,
    use_langfuse: bool,
) -> None:
    thread_id = str(uuid.uuid4())
    trace_id = new_turn_trace_id(seed=thread_id)

    tid_tok = trace_id_var.set(trace_id) if use_langfuse else None
    sid_tok = session_id_var.set(session_id) if use_langfuse else None
    uid_tok = user_id_var.set(user_id) if use_langfuse else None

    try:
        with ExitStack() as stack:
            if use_langfuse:
                lf = get_client()
                trace_ctx = TraceContext(trace_id=trace_id)
                stack.enter_context(
                    lf.start_as_current_observation(
                        name="market_pipeline_turn",
                        as_type="span",
                        trace_context=trace_ctx,
                        input=json.dumps({"topic": topic, "scope": scope, "focus_areas": focus}, ensure_ascii=False),
                        metadata={
                            "agent": "market_pipeline",
                            "pipeline": "market_analyst",
                            "analyst_critic_iteration": 0,
                        },
                    )
                )
                stack.enter_context(
                    propagate_attributes(session_id=session_id, user_id=user_id, tags=["mas", "market_pipeline"])
                )
            handler = make_langfuse_callback_handler() if use_langfuse else None
            if use_langfuse and handler is not None:
                cfg = build_graph_config_for_turn(
                    settings,
                    thread_id=thread_id,
                    session_id=session_id,
                    user_id=user_id,
                    trace_id=trace_id,
                    callbacks=[handler],
                )
                cfg.setdefault("metadata", {})
                if isinstance(cfg["metadata"], dict):
                    cfg["metadata"]["pipeline"] = "market_analyst"
            else:
                cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.agent_recursion_limit}

            result = await run_market_pipeline(
                topic=topic,
                scope=scope,
                focus_areas=focus,
                settings=settings,
                config=cfg,
            )

        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if result.get("error"):
            sys.exit(1)
    finally:
        if uid_tok is not None:
            user_id_var.reset(uid_tok)
        if sid_tok is not None:
            session_id_var.reset(sid_tok)
        if tid_tok is not None:
            trace_id_var.reset(tid_tok)


def main() -> None:
    sync_langfuse_env(settings)
    use_langfuse = langfuse_configured(settings)
    if not use_langfuse:
        print(
            "Warning: Langfuse not fully configured; traces disabled. "
            "Market prompts load from tests/fixtures/prompts.json when Langfuse is unavailable.\n"
        )

    default_scope = (
        "Drivers of benchmark crude prices (Brent/WTI), OPEC+ supply, and geopolitical risk; "
        "concise executive view with cited sources."
    )
    parser = argparse.ArgumentParser(description="Run Market Analyst LangGraph pipeline")
    parser.add_argument(
        "parts",
        nargs="*",
        help="Optional: TOPIC [scope words …]. Defaults used when omitted.",
    )
    parser.add_argument(
        "--focus",
        type=str,
        default="Brent,OPEC+,geopolitics",
        help="Comma-separated focus areas",
    )
    args = parser.parse_args()
    parts = list(args.parts or [])
    topic = parts[0] if parts else "Global crude oil prices"
    scope = " ".join(parts[1:]).strip() if len(parts) > 1 else default_scope
    focus = [x.strip() for x in str(args.focus).split(",") if x.strip()]

    _print_startup()
    print("Запуск графа (без додаткових запитань у терміналі — тема з аргументів або дефолти).")
    print(f"  topic: {topic}\n  scope: {scope[:200]}{'…' if len(scope) > 200 else ''}\n  focus: {', '.join(focus)}")
    print("Це може зайняти кілька хвилин: Analyst → Critic (можливі повтори) → Compiler. Очікуй JSON у кінці.\n")
    sys.stdout.flush()
    sid = str(uuid.uuid4())
    asyncio.run(
        _run(
            topic,
            scope,
            focus,
            session_id=sid,
            user_id=settings.langfuse_user_id,
            use_langfuse=use_langfuse,
        )
    )


if __name__ == "__main__":
    main()

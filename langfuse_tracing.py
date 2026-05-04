"""Langfuse tracing helpers for supervisor + LangGraph."""

from __future__ import annotations

from typing import Any

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.types import TraceContext

from config import Settings


def build_graph_config_for_turn(
    settings: Settings,
    *,
    thread_id: str,
    session_id: str,
    user_id: str,
    trace_id: str,
    callbacks: list[Any],
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "langfuse_session_id": session_id,
        "langfuse_user_id": user_id,
        "langfuse_tags": ["mas", "supervisor"],
        "langfuse_trace_id": trace_id,
    }
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.agent_recursion_limit,
        "callbacks": callbacks,
        "metadata": meta,
    }


def trace_context_for_acp_subagent(trace_id: str) -> TraceContext:
    return TraceContext(trace_id=trace_id)


def new_turn_trace_id(seed: str) -> str:
    return Langfuse.create_trace_id(seed=seed)


def make_langfuse_callback_handler() -> CallbackHandler:
    return CallbackHandler()


def acp_subagent_graph_metadata(
    session_id: str | None, user_id: str | None, agent_name: str
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "langfuse_tags": ["mas", agent_name],
    }
    if session_id:
        meta["langfuse_session_id"] = session_id
    if user_id:
        meta["langfuse_user_id"] = user_id
    return meta


def langfuse_headers_for_acp() -> dict[str, str]:
    """Headers read by acp_server from Starlette Request (see acp_server)."""
    from lf_request_context import session_id_var, trace_id_var, user_id_var

    h: dict[str, str] = {}
    tid = trace_id_var.get()
    if tid:
        h["X-Langfuse-Trace-Id"] = tid
    sid = session_id_var.get()
    if sid:
        h["X-Langfuse-Session-Id"] = sid
    uid = user_id_var.get()
    if uid:
        h["X-Langfuse-User-Id"] = uid
    return h

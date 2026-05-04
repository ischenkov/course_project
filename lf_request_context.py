"""Per-request Langfuse IDs for ACP HTTP client (async context propagation)."""

from __future__ import annotations

import contextvars

trace_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "langfuse_trace_id", default=None
)
session_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "langfuse_session_id", default=None
)
user_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "langfuse_user_id", default=None
)

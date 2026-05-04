"""Pytest fixtures: project path, live-backend gate, eval judge model."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Settings() is imported by many modules and requires OPENAI_API_KEY at import time.
if not os.getenv("OPENAI_API_KEY", "").strip():
    os.environ["OPENAI_API_KEY"] = "sk-placeholder-for-pytest-collection-only"

# Langfuse SDK reads os.environ; sync before imports that pull langfuse (e.g. supervisor).
from config import Settings as _SettingsForLf  # noqa: E402
from langfuse_env import sync_langfuse_env as _sync_langfuse_env  # noqa: E402

_sync_langfuse_env(_SettingsForLf())


def pytest_configure(config):
    os.environ.setdefault("DEEPEVAL_EVAL_MODEL", os.getenv("DEEPEVAL_EVAL_MODEL", "gpt-4o-mini"))


@pytest.fixture(scope="session", autouse=True)
def _prompt_overrides_and_supervisor():
    """Use local fixture prompts and build supervisor graph (no Langfuse for unit tests)."""
    from prompts_langfuse import (
        PROMPT_SUPERVISOR,
        clear_test_prompt_overrides,
        get_system_prompt,
        install_test_prompt_overrides,
    )
    from supervisor import build_supervisor

    path = _ROOT / "tests" / "fixtures" / "prompts.json"
    install_test_prompt_overrides(json.loads(path.read_text(encoding="utf-8")))
    build_supervisor(get_system_prompt(PROMPT_SUPERVISOR))
    yield
    clear_test_prompt_overrides()


@pytest.fixture(scope="session")
def project_root() -> Path:
    return _ROOT


@pytest.fixture(scope="session")
def live_backends_ok() -> bool:
    """True when SearchMCP, ReportMCP, and ACP ports respond (TCP)."""
    try:
        from config import Settings
        from service_checks import check_backend_services

        return all(ok for _label, ok, _cmd in check_backend_services(Settings()))
    except Exception:
        return False


def _real_openai_key() -> bool:
    k = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(k) and "placeholder" not in k.lower()


@pytest.fixture
def require_live_backends(live_backends_ok):
    if not _real_openai_key():
        pytest.skip(
            "Set a real OPENAI_API_KEY for live MCP/agent tests and DeepEval judge calls"
        )
    if not live_backends_ok:
        pytest.skip(
            "MCP/ACP backends not reachable. Start: python mcp_servers/search_mcp.py, "
            "python mcp_servers/report_mcp.py, python acp_server.py"
        )

#!/usr/bin/env python3
"""Create MAS + Market Analyst prompts in Langfuse (text type, label production).

Reads text from tests/fixtures/prompts.json (same strings as the original homework agents).
Requires LANGFUSE_* in .env (same as main.py). Safe to re-run: skips prompts that already exist.

Usage (from repository root):
  python scripts/seed_langfuse_prompts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import PROJECT_ROOT, Settings
from langfuse_env import langfuse_configured, sync_langfuse_env
from prompts_langfuse import (
    PROMPT_CRITIC,
    PROMPT_MARKET_ANALYST,
    PROMPT_MARKET_COMPILER,
    PROMPT_MARKET_CRITIC,
    PROMPT_PLANNER,
    PROMPT_RESEARCHER,
    PROMPT_SUPERVISOR,
    langfuse_client_for_prompts,
)


def _exists(client, name: str) -> bool:
    try:
        client.get_prompt(name, label="production", type="text")
        return True
    except Exception as e:
        err = str(e).lower()
        if "not found" in err or "404" in err:
            return False
        raise


def main() -> int:
    settings = Settings()
    sync_langfuse_env(settings)
    if not langfuse_configured(settings):
        print(
            "Missing LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL in .env",
            file=sys.stderr,
        )
        return 1

    fixture = PROJECT_ROOT / "tests" / "fixtures" / "prompts.json"
    if not fixture.is_file():
        print(f"Missing {fixture}", file=sys.stderr)
        return 1

    data = json.loads(fixture.read_text(encoding="utf-8"))
    client = langfuse_client_for_prompts()

    order = [
        PROMPT_SUPERVISOR,
        PROMPT_PLANNER,
        PROMPT_RESEARCHER,
        PROMPT_CRITIC,
        PROMPT_MARKET_ANALYST,
        PROMPT_MARKET_CRITIC,
        PROMPT_MARKET_COMPILER,
    ]
    for name in order:
        if name not in data:
            print(f"Missing key {name!r} in {fixture}", file=sys.stderr)
            return 1
        if _exists(client, name):
            print(f"skip (already exists): {name}")
            continue
        text = data[name]
        client.create_prompt(
            name=name,
            prompt=text,
            labels=["production"],
            type="text",
            commit_message="seed from homework-12 fixtures",
        )
        print(f"created: {name}")
    print("Done. You can start main.py / acp_server.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

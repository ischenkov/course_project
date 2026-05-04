#!/usr/bin/env python3
"""Regenerate tests/results/e2e_baseline.json for the full golden_dataset (15 rows).

Requires live SearchMCP, ReportMCP, ACP and OPENAI_API_KEY (same as tests/test_e2e.py).

Usage (from repository root):
  .venv/bin/python scripts/regenerate_e2e_baseline.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _init_supervisor() -> None:
    """Match tests/conftest.py: fixture prompts + build supervisor graph."""
    import json

    from prompts_langfuse import (
        PROMPT_SUPERVISOR,
        get_system_prompt,
        install_test_prompt_overrides,
    )
    from supervisor import build_supervisor

    path = _ROOT / "tests" / "fixtures" / "prompts.json"
    install_test_prompt_overrides(json.loads(path.read_text(encoding="utf-8")))
    build_supervisor(get_system_prompt(PROMPT_SUPERVISOR))


async def _main() -> None:
    from tests.e2e_golden_utils import eval_golden_rows_async, write_e2e_payload
    from tests.helpers import load_golden_dataset

    if not os.getenv("OPENAI_API_KEY", "").strip():
        print("Set OPENAI_API_KEY in the environment.", file=sys.stderr)
        sys.exit(1)

    _init_supervisor()

    rows = load_golden_dataset()
    print(f"Evaluating {len(rows)} golden rows (this may take a long time)...")
    payload = await eval_golden_rows_async(rows)
    write_e2e_payload(payload, _ROOT, also_baseline=True)
    print(f"Wrote tests/results/e2e_baseline.json and e2e_latest.json ({payload['example_count']} rows).")


if __name__ == "__main__":
    asyncio.run(_main())

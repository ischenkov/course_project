"""End-to-end supervisor run on golden inputs; DeepEval metrics + persisted scores.

Requires SearchMCP, ReportMCP, ACP, and a real OPENAI_API_KEY (see tests/conftest.py).
Start backends from repo root, e.g. ./start_backends.sh or the three python commands in README.

By default the first E2E_MAX_EXAMPLES golden rows are evaluated (default 3).
Set E2E_FULL=1 to run all 15 rows.

To overwrite the committed baseline with a fresh full-dataset run (all 15 rows):
  E2E_FULL=1 REGEN_E2E_BASELINE=1 .venv/bin/pytest tests/test_e2e.py -q
Or: .venv/bin/python scripts/regenerate_e2e_baseline.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from tests.e2e_golden_utils import eval_golden_rows_async, golden_rows_for_run, write_e2e_payload

_ROOT = Path(__file__).resolve().parents[1]


def test_golden_dataset_e2e(require_live_backends):
    """Runs golden e2e slice (trim with E2E_MAX_EXAMPLES unless E2E_FULL=1)."""
    rows = golden_rows_for_run()
    payload = asyncio.run(eval_golden_rows_async(rows))
    write_e2e_payload(
        payload,
        _ROOT,
        also_baseline=os.getenv("REGEN_E2E_BASELINE", "").strip() == "1",
    )

    assert len(payload.get("rows") or []) == len(rows), "expected one evaluation row per golden input"

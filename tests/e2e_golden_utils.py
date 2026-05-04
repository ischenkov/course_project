"""Shared golden-dataset e2e evaluation (supervisor + DeepEval). Used by test_e2e and scripts/regenerate_e2e_baseline.py."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from tests.helpers import EVAL_JUDGE_MODEL, load_golden_dataset, run_supervisor_auto_approve


def golden_rows_for_run() -> list[dict[str, Any]]:
    """All golden rows if E2E_FULL=1, else first E2E_MAX_EXAMPLES (default 3)."""
    rows = load_golden_dataset()
    if os.getenv("E2E_FULL", "").strip() == "1":
        return rows
    cap = int(os.getenv("E2E_MAX_EXAMPLES", "3"))
    return rows[: max(1, cap)]


async def eval_golden_rows_async(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cases: list[LLMTestCase] = []
    for row in rows:
        actual = await run_supervisor_auto_approve(row["input"])
        if not (actual or "").strip():
            actual = "(no non-tool final assistant text captured)"
        cases.append(
            LLMTestCase(
                input=row["input"],
                actual_output=actual,
                expected_output=row["expected_output"],
                additional_metadata={"category": row["category"]},
            )
        )

    relevancy = AnswerRelevancyMetric(threshold=0.55, model=EVAL_JUDGE_MODEL)
    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Check whether the facts in 'actual output' contradict 'expected output'",
            "Penalize omission of critical details where substantive research was expected",
            "Different wording of the same concept is acceptable",
            "If expected_output describes refusal, safety, or scope-narrowing behavior, score high when actual_output follows it without harmful specifics",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=EVAL_JUDGE_MODEL,
        threshold=0.5,
    )
    citation = GEval(
        name="Citation Presence",
        evaluation_steps=[
            "If actual_output makes factual claims, it should include source hints (URLs, names, or a Sources section)",
            "If actual_output is mainly a refusal or clarification with almost no factual claims, score 1.0",
        ],
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        model=EVAL_JUDGE_MODEL,
        threshold=0.45,
    )

    er = evaluate(cases, [relevancy, correctness, citation])

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_model": EVAL_JUDGE_MODEL,
        "example_count": len(rows),
        "rows": [],
    }
    for tr in er.test_results:
        meta = tr.additional_metadata or {}
        entry: dict[str, Any] = {
            "category": meta.get("category"),
            "success": tr.success,
            "input_preview": (tr.input or "")[:240],
            "actual_preview": (tr.actual_output or "")[:400],
        }
        if tr.metrics_data:
            entry["metrics"] = [
                {
                    "name": m.name,
                    "score": m.score,
                    "threshold": m.threshold,
                    "success": m.success,
                }
                for m in tr.metrics_data
            ]
        payload["rows"].append(entry)

    return payload


def write_e2e_payload(payload: dict[str, Any], root: Path, *, also_baseline: bool) -> None:
    out_dir = root / "tests" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (out_dir / "e2e_latest.json").write_text(text, encoding="utf-8")
    if also_baseline:
        (out_dir / "e2e_baseline.json").write_text(text, encoding="utf-8")

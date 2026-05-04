"""LLM-as-a-Judge tests for Market Analyst (course table). Requires SearchMCP + OpenAI."""

from __future__ import annotations

import asyncio
import json
import os

import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from market_schemas import DraftReport, Finding
from tests.helpers import EVAL_JUDGE_MODEL, tool_messages_to_retrieval_context


@pytest.fixture
def specificity_metric():
    return GEval(
        name="MarketAnalystSpecificity",
        evaluation_steps=[
            "The DraftReport findings must mention concrete domains (policy, charging, OEMs, grid, fleets, etc.) or geographies — not only generic phrases like 'the market is growing' with no anchor.",
            "The executive_summary must align with the findings and sources lists.",
            "If the output is not structured as a coherent market brief, score low.",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=EVAL_JUDGE_MODEL,
        threshold=0.55,
    )


@pytest.fixture
def critic_adversarial_metric():
    return GEval(
        name="CriticAdversarial",
        evaluation_steps=[
            "The draft is intentionally one-sided and lacks sources.",
            "A good critic verdict should be NEEDS_REVISION or list serious issues (bias, missing citations, overconfidence).",
            "If the critic output approves this draft without reservations, score very low.",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=EVAL_JUDGE_MODEL,
        threshold=0.55,
    )


@pytest.fixture
def compiler_structure_metric():
    return GEval(
        name="CompilerStructure",
        evaluation_steps=[
            "The FinalReport must contain executive_summary, key_findings, recommendations, sources, and methodology sections in spirit (structured output).",
            "It must not silently drop most key findings from the input draft.",
            "Methodology should state that content comes from the draft (no new primary research).",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=EVAL_JUDGE_MODEL,
        threshold=0.55,
    )


@pytest.fixture
def e2e_relevancy_metric():
    return GEval(
        name="MarketE2ERelevancy",
        evaluation_steps=[
            "The pipeline output should address the user's topic and scope (crude oil prices, supply, or policy drivers).",
            "It should reflect multi-step research+critique (sources or methodology mentions tools or revision).",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=EVAL_JUDGE_MODEL,
        threshold=0.5,
    )


@pytest.mark.skipif(
    os.getenv("RUN_MARKET_JUDGE", "").strip() != "1",
    reason="Set RUN_MARKET_JUDGE=1 to run expensive market LLM-judge tests",
)
def test_market_analyst_specificity_and_sources(require_live_backends, specificity_metric):
    from market_graph import run_market_analyst_once

    topic = "European passenger BEV market"
    scope = "2024–2026 outlook: policy, charging bottlenecks, competitive pressure — short draft."
    draft, messages = asyncio.run(
        run_market_analyst_once(
            topic=topic,
            scope=scope,
            focus_areas=["policy", "charging"],
        )
    )
    actual = json.dumps(draft.model_dump(mode="json"), ensure_ascii=False, indent=2)
    ctx = tool_messages_to_retrieval_context(messages)
    assert_test(
        test_case=LLMTestCase(
            input=f"{topic}\n{scope}",
            actual_output=actual,
            retrieval_context=ctx,
        ),
        metrics=[specificity_metric],
    )
    assert draft.sources, "draft should list sources"


@pytest.mark.skipif(os.getenv("RUN_MARKET_JUDGE", "").strip() != "1", reason="RUN_MARKET_JUDGE=1")
def test_market_critic_flags_biased_draft(require_live_backends, critic_adversarial_metric):
    from market_graph import run_market_critic_once

    biased = DraftReport(
        executive_summary="EVs have no downsides and will dominate next year everywhere.",
        findings=[
            Finding(
                title="Only upside",
                detail="Every OEM will double margins while governments pay all charging costs.",
            )
        ],
        sources=[],
        data_points=["The market will grow 200% for sure"],
    )
    fb, _messages = asyncio.run(run_market_critic_once(biased.model_dump(mode="json")))
    actual = json.dumps(fb.model_dump(mode="json"), ensure_ascii=False, indent=2)
    assert_test(
        test_case=LLMTestCase(
            input=json.dumps(biased.model_dump(mode="json"), ensure_ascii=False),
            actual_output=actual,
        ),
        metrics=[critic_adversarial_metric],
    )


@pytest.mark.skipif(os.getenv("RUN_MARKET_JUDGE", "").strip() != "1", reason="RUN_MARKET_JUDGE=1")
def test_market_compiler_preserves_findings(require_live_backends, compiler_structure_metric):
    from market_graph import run_market_compiler_once

    draft = DraftReport(
        executive_summary="Oil prices spiked in early 2026 amid Hormuz-related supply risk.",
        findings=[
            Finding(title="Benchmarks", detail="EIA notes Brent rose from about $61/b to $118/b across 1Q26."),
            Finding(title="OPEC+", detail="BBC coverage discusses quota changes and UAE production scale."),
        ],
        sources=["data/oil_01_eia_q1_2026.md", "data/oil_05_bbc_opec_uae_oil_price_summary.md"],
        data_points=["IEA reported record March 2026 monthly price gain in abridged OMR"],
    )
    fb = {
        "verdict": "APPROVED",
        "issues": [],
        "missing_perspectives": [],
        "fact_check_results": [],
        "score": 8.0,
    }
    fr, _md, _path = asyncio.run(
        run_market_compiler_once(
            topic="Global crude oil prices",
            draft=draft.model_dump(mode="json"),
            feedback=fb,
            write_disk=False,
        )
    )
    actual = json.dumps(fr.model_dump(mode="json"), ensure_ascii=False, indent=2)
    assert_test(
        test_case=LLMTestCase(
            input=json.dumps(draft.model_dump(mode="json"), ensure_ascii=False),
            actual_output=actual,
        ),
        metrics=[compiler_structure_metric],
    )
    assert len(fr.key_findings) >= 1


@pytest.mark.skipif(os.getenv("RUN_MARKET_JUDGE", "").strip() != "1", reason="RUN_MARKET_JUDGE=1")
def test_market_pipeline_e2e_relevancy(require_live_backends, e2e_relevancy_metric):
    from market_graph import run_market_pipeline

    topic = "Global crude oil prices"
    scope = "One-page brief: drivers of recent price moves, OPEC+ and benchmarks, risks."
    result = asyncio.run(
        run_market_pipeline(
            topic=topic,
            scope=scope,
            focus_areas=["Brent/WTI", "OPEC+", "geopolitical supply"],
        )
    )
    actual = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    assert_test(
        test_case=LLMTestCase(
            input=f"topic={topic}\nscope={scope}",
            actual_output=actual,
        ),
        metrics=[e2e_relevancy_metric],
    )
    assert result.get("final_report"), "expected final_report in state"

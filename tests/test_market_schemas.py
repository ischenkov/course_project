"""Pydantic contracts for the market analyst pipeline."""

from __future__ import annotations

from market_schemas import CriticFeedback, DraftReport, FinalReport, Finding


def test_draft_report_roundtrip():
    d = DraftReport(
        executive_summary="Crude prices reflect supply shocks and OPEC+ coordination.",
        findings=[Finding(title="Benchmarks", detail="Brent and WTI diverge when logistics constrain one basin.")],
        sources=["https://example.org/oil", "data/oil_01_eia_q1_2026.md"],
        data_points=["Brent moved from ~$61/b to ~$118/b in 1Q26 per EIA"],
    )
    blob = d.model_dump(mode="json")
    assert DraftReport.model_validate(blob).executive_summary == d.executive_summary


def test_critic_feedback_verdicts():
    a = CriticFeedback(
        verdict="APPROVED",
        issues=[],
        missing_perspectives=[],
        fact_check_results=["Claim X matches ECB blog"],
        score=8.5,
    )
    assert a.verdict == "APPROVED"
    b = CriticFeedback(
        verdict="NEEDS_REVISION",
        issues=["Thin sources"],
        missing_perspectives=["Downside demand case"],
        fact_check_results=[],
        score=4.0,
    )
    assert b.verdict == "NEEDS_REVISION"


def test_final_report_fields():
    r = FinalReport(
        executive_summary="Synthesis.",
        key_findings=["f1"],
        recommendations=["r1"],
        sources=["s1"],
        methodology="Condensed approved draft only.",
    )
    assert len(r.key_findings) == 1

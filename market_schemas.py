"""Pydantic contracts for the Market Analyst course pipeline (project_market_analyst.md)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Finding(BaseModel):
    """One structured finding in a draft market report."""

    title: str = Field(description="Short headline for the finding")
    detail: str = Field(description="Concrete claim with numbers, regions, or time horizon where possible")


class DraftReport(BaseModel):
    executive_summary: str = Field(description="2–5 sentences; must align with cited findings")
    findings: list[Finding] = Field(description="Specific, falsifiable findings (not generic filler)")
    sources: list[str] = Field(description="URLs, report titles, or KB file names actually used")
    data_points: list[str] = Field(description="Quantitative or dated facts as short bullet strings")


class CriticFeedback(BaseModel):
    verdict: Literal["APPROVED", "NEEDS_REVISION"] = Field(
        description="APPROVED only if sources and balance are adequate"
    )
    issues: list[str] = Field(description="Weak claims, missing citations, bias, or logical gaps")
    missing_perspectives: list[str] = Field(
        description="Angles a devil's advocate would still want (risks, limits, contrarian view)"
    )
    fact_check_results: list[str] = Field(
        description="Short notes on what was checked via search/KB and whether claims held"
    )
    score: float = Field(ge=0.0, le=10.0, description="Overall quality 0–10")


class FinalReport(BaseModel):
    executive_summary: str
    key_findings: list[str]
    recommendations: list[str]
    sources: list[str]
    methodology: str = Field(
        description="How the draft was synthesized; no new factual claims beyond the approved draft"
    )

"""Pydantic v2 schemas for the AI Resume Screener."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class ScreeningResult(BaseModel):
    """Structured evaluation result for a candidate resume against a job description."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall candidate fit score from 0 to 100.",
    )
    top_matching_skills: list[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly 3 top skills from the resume matching the job description.",
    )
    top_missing_skills: list[str] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Exactly 2 key skills required by the job description that are missing.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        description="Concise 2-line candidate fit summary.",
    )
    engine_used: Literal["gemini", "tfidf_fallback"] = Field(
        ...,
        description="Scoring engine that produced this result.",
    )


class ScreenTextRequest(BaseModel):
    """JSON request body for screening a plain-text resume against a job description."""

    model_config = ConfigDict(extra="forbid")

    job_description: str = Field(..., description="Job description text.")
    resume_text: str = Field(..., description="Candidate resume text.")
    force_fallback: bool = Field(
        default=False,
        description="If true, bypass Gemini and use the local TF-IDF fallback engine.",
    )

"""Pydantic v2 request and response schemas for the collector API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class JobClipRequest(BaseModel):
    """Payload sent by the browser extension when clipping a job description."""

    job_key: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    title: str = ""
    company: str = ""
    location: str = ""
    description_text: str

    @field_validator("job_key", "source", "url", "title", "company", "location")
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        """Strip leading and trailing whitespace from metadata strings."""
        return value.strip()

    @field_validator("description_text")
    @classmethod
    def validate_description_text(cls, value: str) -> str:
        """Ensure description_text is non-empty and at least 20 characters after stripping."""
        cleaned = value.strip()
        if len(cleaned) < 20:
            raise ValueError("description_text must be at least 20 non-whitespace characters")
        return cleaned


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    total_jobs: int


class JobClipResponse(BaseModel):
    """Response returned after upserting a clipped job."""

    saved: bool
    job_key: str
    word_count: int


class JobSummary(BaseModel):
    """Job metadata summary without the full description text."""

    job_key: str
    source: str
    url: str
    title: str
    company: str
    location: str
    word_count: int
    captured_at: datetime


class JobDetail(JobSummary):
    """Full stored job record including description_text."""

    description_text: str


class JobListResponse(BaseModel):
    """Paginated/limited list of recent captured jobs."""

    jobs: list[JobSummary]

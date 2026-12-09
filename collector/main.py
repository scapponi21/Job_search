"""FastAPI application factory and HTTP endpoints for JOB_Search."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request

from collector.config import get_settings
from collector.repository import JobRepository
from collector.schemas import (
    HealthResponse,
    JobClipRequest,
    JobClipResponse,
    JobDetail,
    JobListResponse,
)


def create_app(data_dir: Path | None = None) -> FastAPI:
    """Create a configured FastAPI instance with an isolated JobRepository."""
    settings = get_settings(data_dir=data_dir)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        repo = JobRepository(
            db_path=settings.db_path,
            parquet_path=settings.parquet_path,
        )
        application.state.repo = repo
        try:
            yield
        finally:
            repo.close()

    application = FastAPI(
        title="JOB_Search Local Collector",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        repo: JobRepository = request.app.state.repo
        return HealthResponse(status="ok", total_jobs=repo.count_jobs())

    @application.post("/clip", response_model=JobClipResponse)
    def clip_job(payload: JobClipRequest, request: Request) -> JobClipResponse:
        repo: JobRepository = request.app.state.repo
        return repo.upsert_job(payload)

    @application.get("/jobs", response_model=JobListResponse)
    def list_jobs(
        request: Request,
        limit: int = Query(default=20, ge=1, le=500),
    ) -> JobListResponse:
        repo: JobRepository = request.app.state.repo
        return JobListResponse(jobs=repo.list_recent(limit=limit))

    @application.get("/jobs/{job_key:path}", response_model=JobDetail)
    def get_job(job_key: str, request: Request) -> JobDetail:
        repo: JobRepository = request.app.state.repo
        job = repo.get_by_key(job_key)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_key}")
        return job

    return application


app = create_app()

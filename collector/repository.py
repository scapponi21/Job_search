"""DuckDB persistence and atomic Parquet export for captured jobs."""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from collector.schemas import JobClipRequest, JobClipResponse, JobDetail, JobSummary

CREATE_JOBS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_key VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    url VARCHAR NOT NULL,
    title VARCHAR,
    company VARCHAR,
    location VARCHAR,
    description_text VARCHAR NOT NULL,
    word_count INTEGER NOT NULL,
    captured_at TIMESTAMP NOT NULL
)
"""


class JobRepository:
    """Thread-safe DuckDB repository with atomic Parquet snapshot exports."""

    def __init__(self, db_path: Path, parquet_path: Path) -> None:
        self._db_path = db_path
        self._parquet_path = parquet_path
        self._lock = threading.Lock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self._db_path))
        self._conn.execute(CREATE_JOBS_TABLE_SQL)

    def count_jobs(self) -> int:
        """Return total number of stored jobs."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()
            return int(row[0]) if row else 0

    def upsert_job(self, clip: JobClipRequest) -> JobClipResponse:
        """Insert or replace a job record and atomically refresh the Parquet export."""
        word_count = len(clip.description_text.split())
        captured_at = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO jobs (
                    job_key, source, url, title, company, location,
                    description_text, word_count, captured_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    clip.job_key,
                    clip.source,
                    clip.url,
                    clip.title,
                    clip.company,
                    clip.location,
                    clip.description_text,
                    word_count,
                    captured_at,
                ],
            )
            self._export_parquet_locked()

        return JobClipResponse(saved=True, job_key=clip.job_key, word_count=word_count)

    def _export_parquet_locked(self) -> None:
        """Write full jobs table to a temporary Parquet file and atomically replace target."""
        tmp_path = self._parquet_path.with_name(f"{self._parquet_path.name}.tmp")
        escaped_tmp = str(tmp_path).replace("'", "''")
        self._conn.execute(
            f"COPY (SELECT * FROM jobs ORDER BY captured_at DESC) TO '{escaped_tmp}' (FORMAT PARQUET)"
        )
        os.replace(tmp_path, self._parquet_path)

    def list_recent(self, limit: int = 20) -> list[JobSummary]:
        """Return recent job metadata ordered by captured_at descending."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT job_key, source, url, title, company, location, word_count, captured_at
                FROM jobs
                ORDER BY captured_at DESC
                LIMIT ?
                """,
                [limit],
            ).fetchall()

        return [
            JobSummary(
                job_key=row[0],
                source=row[1],
                url=row[2],
                title=row[3] or "",
                company=row[4] or "",
                location=row[5] or "",
                word_count=int(row[6]),
                captured_at=row[7],
            )
            for row in rows
        ]

    def get_by_key(self, job_key: str) -> JobDetail | None:
        """Fetch a full job record by canonical job_key, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT job_key, source, url, title, company, location,
                       description_text, word_count, captured_at
                FROM jobs
                WHERE job_key = ?
                """,
                [job_key],
            ).fetchone()

        if row is None:
            return None

        return JobDetail(
            job_key=row[0],
            source=row[1],
            url=row[2],
            title=row[3] or "",
            company=row[4] or "",
            location=row[5] or "",
            description_text=row[6],
            word_count=int(row[7]),
            captured_at=row[8],
        )

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        with self._lock:
            self._conn.close()

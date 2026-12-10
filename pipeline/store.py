"""DuckDB persistence for Stages 2–4 pipeline outputs (separate from collector DB)."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from pipeline.schemas import (
    JobAnalysisResult,
    JobRow,
    MappedRequirementOutput,
    RequirementItem,
    Stage2Score,
    Stage4MappingResult,
)

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS job_scores (
    job_key VARCHAR PRIMARY KEY,
    jd_hash VARCHAR NOT NULL,
    title VARCHAR,
    company VARCHAR,
    gate_status VARCHAR NOT NULL,
    gate_reasons_json VARCHAR NOT NULL,
    bge_max_score DOUBLE NOT NULL,
    bge_topk_score DOUBLE NOT NULL,
    skill_coverage_ratio DOUBLE NOT NULL,
    mismatch_penalty DOUBLE NOT NULL,
    final_score DOUBLE NOT NULL,
    matched_skills_json VARCHAR NOT NULL,
    unmatched_skills_json VARCHAR NOT NULL,
    top_capabilities_json VARCHAR NOT NULL,
    scored_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS job_analyses (
    job_key VARCHAR PRIMARY KEY,
    jd_hash VARCHAR NOT NULL,
    model_name VARCHAR NOT NULL,
    target_sector VARCHAR NOT NULL,
    role_summary VARCHAR NOT NULL,
    parts_markdown VARCHAR NOT NULL,
    requirements_json VARCHAR NOT NULL,
    analyzed_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_mappings (
    job_key VARCHAR PRIMARY KEY,
    jd_hash VARCHAR NOT NULL,
    model_name VARCHAR NOT NULL,
    target_sector VARCHAR NOT NULL,
    selected_projects_json VARCHAR NOT NULL,
    overall_fit_summary VARCHAR NOT NULL,
    mappings_json VARCHAR NOT NULL,
    do_not_claim_json VARCHAR NOT NULL,
    audit_passed BOOLEAN NOT NULL,
    audit_violations_json VARCHAR NOT NULL,
    markdown_report VARCHAR NOT NULL,
    mapped_at TIMESTAMP NOT NULL
);
"""


def compute_jd_hash(title: str, description_text: str) -> str:
    """Compute a deterministic SHA-256 hash of normalized title and JD text."""
    normalized = f"{title.strip()}\n{description_text.strip()}".encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def load_jobs_from_parquet(parquet_path: Path) -> list[JobRow]:
    """Read captured jobs from the collector's Parquet snapshot (read-only)."""
    if not parquet_path.exists():
        return []
    escaped = str(parquet_path).replace("'", "''")
    rows = duckdb.sql(
        f"""
        SELECT job_key, source, url, title, company, location,
               description_text, word_count, captured_at
        FROM read_parquet('{escaped}')
        ORDER BY captured_at DESC
        """
    ).fetchall()
    result: list[JobRow] = []
    for row in rows:
        title = row[3] or ""
        desc = row[6] or ""
        result.append(
            JobRow(
                job_key=row[0],
                source=row[1],
                url=row[2],
                title=title,
                company=row[4] or "",
                location=row[5] or "",
                description_text=desc,
                word_count=int(row[7]),
                captured_at=row[8],
                jd_hash=compute_jd_hash(title, desc),
            )
        )
    return result


class PipelineStore:
    """Thread-safe DuckDB repository for Stages 2–4 results."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self._db_path))
        self._conn.execute(CREATE_TABLES_SQL)

    def get_scored_hashes(self) -> dict[str, str]:
        """Return {job_key: jd_hash} for already-scored jobs."""
        with self._lock:
            rows = self._conn.execute("SELECT job_key, jd_hash FROM job_scores").fetchall()
        return {r[0]: r[1] for r in rows}

    def save_score(self, score: Stage2Score) -> None:
        """Upsert a Stage 2 score row."""
        scored_at = score.scored_at.replace(tzinfo=None)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO job_scores (
                    job_key, jd_hash, title, company, gate_status, gate_reasons_json,
                    bge_max_score, bge_topk_score, skill_coverage_ratio, mismatch_penalty,
                    final_score, matched_skills_json, unmatched_skills_json,
                    top_capabilities_json, scored_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    score.job_key,
                    score.jd_hash,
                    score.title,
                    score.company,
                    score.gate_status,
                    json.dumps(score.gate_reasons),
                    score.bge_max_score,
                    score.bge_topk_score,
                    score.skill_coverage_ratio,
                    score.mismatch_penalty,
                    score.final_score,
                    json.dumps(score.matched_skills),
                    json.dumps(score.unmatched_skills),
                    json.dumps(score.top_capabilities),
                    scored_at,
                ],
            )

    def list_scores(self, gate_status: str | None = None, limit: int = 100) -> list[Stage2Score]:
        """List Stage 2 scores ordered by final_score descending."""
        query = """
            SELECT job_key, jd_hash, title, company, gate_status, gate_reasons_json,
                   bge_max_score, bge_topk_score, skill_coverage_ratio, mismatch_penalty,
                   final_score, matched_skills_json, unmatched_skills_json,
                   top_capabilities_json, scored_at
            FROM job_scores
        """
        params: list[object] = []
        if gate_status is not None:
            query += " WHERE gate_status = ?"
            params.append(gate_status)
        query += " ORDER BY final_score DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        return [
            Stage2Score(
                job_key=r[0],
                jd_hash=r[1],
                title=r[2] or "",
                company=r[3] or "",
                gate_status=r[4],  # type: ignore[arg-type]
                gate_reasons=json.loads(r[5]),
                bge_max_score=float(r[6]),
                bge_topk_score=float(r[7]),
                skill_coverage_ratio=float(r[8]),
                mismatch_penalty=float(r[9]),
                final_score=float(r[10]),
                matched_skills=json.loads(r[11]),
                unmatched_skills=json.loads(r[12]),
                top_capabilities=json.loads(r[13]),
                scored_at=r[14],
            )
            for r in rows
        ]

    def get_analysis(self, job_key: str, jd_hash: str) -> JobAnalysisResult | None:
        """Fetch cached Stage 3 analysis matching exact (job_key, jd_hash)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT job_key, jd_hash, target_sector, role_summary,
                       parts_markdown, requirements_json
                FROM job_analyses
                WHERE job_key = ? AND jd_hash = ?
                """,
                [job_key, jd_hash],
            ).fetchone()
        if row is None:
            return None
        reqs = [RequirementItem.model_validate(item) for item in json.loads(row[5])]
        return JobAnalysisResult(
            job_key=row[0],
            jd_hash=row[1],
            target_sector=row[2],
            role_summary=row[3],
            parts_a_to_e_markdown=row[4],
            requirements=reqs,
        )

    def save_analysis(self, analysis: JobAnalysisResult, model_name: str) -> None:
        """Persist Stage 3 analysis."""
        analyzed_at = datetime.now(timezone.utc).replace(tzinfo=None)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO job_analyses (
                    job_key, jd_hash, model_name, target_sector, role_summary,
                    parts_markdown, requirements_json, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    analysis.job_key,
                    analysis.jd_hash,
                    model_name,
                    analysis.target_sector,
                    analysis.role_summary,
                    analysis.parts_a_to_e_markdown,
                    json.dumps([r.model_dump() for r in analysis.requirements]),
                    analyzed_at,
                ],
            )

    def get_mapping(self, job_key: str, jd_hash: str) -> Stage4MappingResult | None:
        """Fetch cached Stage 4 mapping matching exact (job_key, jd_hash)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT job_key, jd_hash, model_name, target_sector,
                       selected_projects_json, overall_fit_summary,
                       mappings_json, do_not_claim_json, audit_passed,
                       audit_violations_json, markdown_report, mapped_at
                FROM evidence_mappings
                WHERE job_key = ? AND jd_hash = ?
                """,
                [job_key, jd_hash],
            ).fetchone()
        if row is None:
            return None
        return Stage4MappingResult(
            job_key=row[0],
            jd_hash=row[1],
            model_name=row[2],
            target_sector=row[3],
            selected_projects=json.loads(row[4]),
            overall_fit_summary=row[5],
            mappings=[MappedRequirementOutput.model_validate(m) for m in json.loads(row[6])],
            global_do_not_claim=json.loads(row[7]),
            audit_passed=bool(row[8]),
            audit_violations=json.loads(row[9]),
            markdown_report=row[10],
            mapped_at=row[11],
        )

    def save_mapping(self, mapping: Stage4MappingResult) -> None:
        """Persist Stage 4 mapping result."""
        mapped_at = mapping.mapped_at.replace(tzinfo=None)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO evidence_mappings (
                    job_key, jd_hash, model_name, target_sector,
                    selected_projects_json, overall_fit_summary,
                    mappings_json, do_not_claim_json, audit_passed,
                    audit_violations_json, markdown_report, mapped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    mapping.job_key,
                    mapping.jd_hash,
                    mapping.model_name,
                    mapping.target_sector,
                    json.dumps(mapping.selected_projects),
                    mapping.overall_fit_summary,
                    json.dumps([m.model_dump() for m in mapping.mappings]),
                    json.dumps(mapping.global_do_not_claim),
                    mapping.audit_passed,
                    json.dumps(mapping.audit_violations),
                    mapping.markdown_report,
                    mapped_at,
                ],
            )

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        with self._lock:
            self._conn.close()

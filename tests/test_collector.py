"""Integration tests for the JOB_Search FastAPI + DuckDB collector."""

from __future__ import annotations

from pathlib import Path

import duckdb
from fastapi.testclient import TestClient

from collector.main import create_app


def _sample_linkedin_payload(
    job_key: str = "linkedin:4123456789",
    title: str = "Senior Data Engineer",
    description_text: str = (
        "We are looking for a Senior Data Engineer to build reliable Python and DuckDB "
        "data pipelines across cloud and local analytics workflows."
    ),
) -> dict[str, str]:
    return {
        "job_key": job_key,
        "source": "linkedin",
        "url": "https://www.linkedin.com/jobs/view/4123456789/",
        "title": title,
        "company": "Acme Analytics",
        "location": "London, UK",
        "description_text": description_text,
    }


def test_health_initially_empty(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "total_jobs": 0}


def test_clip_saves_job_and_exports_parquet(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    payload = _sample_linkedin_payload()
    expected_word_count = len(payload["description_text"].split())

    with TestClient(app) as client:
        response = client.post("/clip", json=payload)
        assert response.status_code == 200
        assert response.json() == {
            "saved": True,
            "job_key": payload["job_key"],
            "word_count": expected_word_count,
        }

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["total_jobs"] == 1

    parquet_path = tmp_path / "jobs.parquet"
    assert parquet_path.exists()
    assert not (tmp_path / "jobs.parquet.tmp").exists()

    rows = duckdb.sql(
        f"SELECT job_key, source, title, word_count FROM read_parquet('{parquet_path}')"
    ).fetchall()
    assert rows == [("linkedin:4123456789", "linkedin", "Senior Data Engineer", expected_word_count)]


def test_clip_upsert_avoids_duplicates(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    first = _sample_linkedin_payload(title="Data Engineer")
    updated = _sample_linkedin_payload(
        title="Staff Data Engineer",
        description_text=(
            "Updated role description for a Staff Data Engineer leading Python, SQL, "
            "and Parquet lakehouse architecture with strong testing practices."
        ),
    )

    with TestClient(app) as client:
        r1 = client.post("/clip", json=first)
        assert r1.status_code == 200

        r2 = client.post("/clip", json=updated)
        assert r2.status_code == 200
        assert r2.json()["word_count"] == len(updated["description_text"].split())

        health = client.get("/health")
        assert health.json()["total_jobs"] == 1

        detail = client.get(f"/jobs/{first['job_key']}")
        assert detail.status_code == 200
        assert detail.json()["title"] == "Staff Data Engineer"

    parquet_path = tmp_path / "jobs.parquet"
    count_rows = duckdb.sql(
        f"SELECT COUNT(*), MAX(title) FROM read_parquet('{parquet_path}')"
    ).fetchone()
    assert count_rows == (1, "Staff Data Engineer")


def test_list_recent_ordering_and_get_by_key(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    older = _sample_linkedin_payload(
        job_key="linkedin:1001",
        title="First Job",
    )
    newer = {
        "job_key": "indeed:abc123def",
        "source": "indeed",
        "url": "https://uk.indeed.com/viewjob?jk=abc123def",
        "title": "Second Job",
        "company": "Beta Ltd",
        "location": "Remote",
        "description_text": (
            "Full-stack Python and TypeScript engineering position building internal "
            "data tooling and analytics dashboards."
        ),
    }

    with TestClient(app) as client:
        assert client.post("/clip", json=older).status_code == 200
        assert client.post("/clip", json=newer).status_code == 200

        list_resp = client.get("/jobs?limit=10")
        assert list_resp.status_code == 200
        jobs = list_resp.json()["jobs"]
        assert [j["job_key"] for j in jobs] == ["indeed:abc123def", "linkedin:1001"]
        assert "description_text" not in jobs[0]

        detail_resp = client.get("/jobs/indeed:abc123def")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["title"] == "Second Job"
        assert detail["description_text"] == newer["description_text"]

        missing_resp = client.get("/jobs/linkedin:does-not-exist")
        assert missing_resp.status_code == 404


def test_clip_rejects_empty_or_whitespace_description(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        for bad_desc in ["", "   \n\t  ", "too short"]:
            payload = _sample_linkedin_payload(description_text=bad_desc)
            resp = client.post("/clip", json=payload)
            assert resp.status_code == 422

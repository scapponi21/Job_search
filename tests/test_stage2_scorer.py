"""Offline tests for Stage 2 structural gate, skill mismatch scoring, and chunked BGE."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.reference_loader import load_reference_bundle
from pipeline.schemas import JobRow
from pipeline.stage2_scorer import Stage2Scorer, analyze_skill_coverage, chunk_text

REPO_ROOT = Path(__file__).resolve().parents[1]
XLSX_PATH = REPO_ROOT / "reference_data" / "Professional_Evidence_Database_Initial.xlsx"
MD_PATH = REPO_ROOT / "reference_data" / "CV Ground-Truth.md"


class _KeywordBagEmbedder:
    """Fast deterministic fake embedder projecting texts onto domain concept axes."""

    AXES = [
        ("python", "sql", "duckdb", "polars", "parquet", "etl", "pipeline", "out-of-core"),
        ("causal", "dowhy", "econml", "uplift", "experiment", "ab test", "bayesian"),
        ("nlp", "embedding", "bge", "vlm", "llm", "transformer", "ner", "gliner"),
        ("time-series", "forecast", "lag", "point-in-time", "energy", "finance"),
        ("dashboard", "power bi", "tableau", "dax", "ssrs", "excel", "alteryx"),
    ]

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), len(self.AXES)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lower = text.lower()
            for col_idx, terms in enumerate(self.AXES):
                vecs[row_idx, col_idx] = sum(1.0 for t in terms if t in lower)
            norm = np.linalg.norm(vecs[row_idx])
            if norm > 0:
                vecs[row_idx] /= norm
            else:
                vecs[row_idx, 0] = 0.01
        return vecs


def _make_job(
    job_key: str,
    title: str,
    description_text: str,
    url: str = "https://www.linkedin.com/jobs/view/123456/",
) -> JobRow:
    return JobRow(
        job_key=job_key,
        source="linkedin",
        url=url,
        title=title,
        company="TestCo",
        location="London",
        description_text=description_text,
        word_count=len(description_text.split()),
        captured_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
        jd_hash=f"hash-{job_key}",
    )


def test_chunk_text_splits_long_jd() -> None:
    words = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_text(words, chunk_words=100, overlap=25)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 100 for c in chunks)


def test_skill_coverage_surfaces_unmatched_without_hard_blocking() -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)

    # Strong Python/ML role that mentions "Python or R"
    m1, u1, cov1, pen1 = analyze_skill_coverage(
        "We use Python or R, SQL, DuckDB, Polars, PyTorch, XGBoost, and FastAPI.",
        bundle.all_claimable_skill_aliases,
    )
    assert "Python" in m1
    assert "DuckDB" in m1
    assert u1 == ["R"]
    assert cov1 > 0.8
    assert pen1 == 0.0  # single unmatched alternative does not trigger mismatch penalty

    # Pure BI/data-warehouse role heavy on unverified tools
    m2, u2, cov2, pen2 = analyze_skill_coverage(
        "Requires Power BI, DAX, SSRS, Tableau, Snowflake, dbt, Looker, and Alteryx.",
        bundle.all_claimable_skill_aliases,
    )
    assert m2 == []
    assert {"Power BI", "DAX", "SSRS", "Tableau", "Snowflake", "dbt", "Looker", "Alteryx"} <= set(u2)
    assert cov2 == 0.0
    assert pen2 == 1.0


def test_stage2_gates_and_ranks_correctly() -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)
    scorer = Stage2Scorer(reference=bundle, embedder=_KeywordBagEmbedder(), min_word_count=20)

    portal_noise = _make_job(
        "noise-1",
        "Search & Apply",
        "Browse all careers and vacancies across our NHS trust locations. " * 20,
        url="https://mft.nhs.uk/careers/search-apply/",
    )
    truncated = _make_job("short-1", "Data Scientist", "Short snippet...")

    strong_match = _make_job(
        "strong-1",
        "Senior Data Scientist",
        (
            "Build causal inference pipelines with DoWhy and EconML, out-of-core DuckDB and "
            "Polars Parquet ETL, XGBoost and SHAP explainability, plus NLP embeddings with BGE "
            "and Python FastAPI services. Experience with Python or R welcome. "
        )
        * 3,
    )
    mismatch_bi = _make_job(
        "bi-1",
        "Senior BI Analyst",
        (
            "Deliver executive dashboards in Power BI, DAX, Tableau, Looker, Qlik, SSRS, "
            "Snowflake, dbt, and Alteryx across commercial finance teams. "
        )
        * 3,
    )

    scores = {s.job_key: s for s in scorer.score_batch([portal_noise, truncated, strong_match, mismatch_bi])}

    assert scores["noise-1"].gate_status == "REJECT_NOISE"
    assert scores["short-1"].gate_status == "NEEDS_HYDRATION"

    # Neither tool-mismatched nor "Python or R" roles are hard-blocked
    assert scores["strong-1"].gate_status == "PASS"
    assert scores["bi-1"].gate_status == "PASS"
    assert scores["strong-1"].final_score > scores["bi-1"].final_score
    assert len(scores["bi-1"].unmatched_skills) >= 6

"""Offline tests for the pure Bi-Encoder Stage 2 scorer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.reference_loader import load_reference_bundle
from pipeline.schemas import JobRow
from pipeline.stage2_biencoder import (
    BiEncoderStage2Scorer,
    _format_anchor_label,
    split_semantic_segments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
XLSX_PATH = REPO_ROOT / "reference_data" / "Professional_Evidence_Database_Initial.xlsx"
MD_PATH = REPO_ROOT / "reference_data" / "CV Ground-Truth.md"


class _SemanticAxesEmbedder:
    """Deterministic fake embedder capturing positive capabilities vs. portal/BI prototypes."""

    AXES = [
        ("python", "duckdb", "polars", "parquet", "etl", "pipeline", "out-of-core"),
        ("causal", "dowhy", "econml", "uplift", "treatment", "xgboost", "shap"),
        ("nlp", "embedding", "bge", "vlm", "transformer", "ner", "gliner"),
        ("vacancies", "browse", "cookie", "sign in", "filter jobs", "alerts", "portal"),
        ("power bi", "tableau", "dax", "ssrs", "looker", "executive dashboards", "excel"),
    ]

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), len(self.AXES)), dtype=np.float32)
        for idx, text in enumerate(texts):
            lower = text.lower()
            for col, terms in enumerate(self.AXES):
                vecs[idx, col] = sum(1.0 for t in terms if t in lower)
            norm = np.linalg.norm(vecs[idx])
            if norm > 0:
                vecs[idx] /= norm
            else:
                vecs[idx, 0] = 0.01
        return vecs


def _make_job(job_key: str, title: str, text: str) -> JobRow:
    return JobRow(
        job_key=job_key,
        source="linkedin",
        url=f"https://example.com/{job_key}",
        title=title,
        company="TestCo",
        location="UK",
        description_text=text,
        word_count=len(text.split()),
        captured_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
        jd_hash=f"h-{job_key}",
    )


def test_split_semantic_segments_preserves_sentences() -> None:
    text = (
        "Build out-of-core DuckDB and Polars pipelines.\n\n"
        "Apply DoWhy and EconML causal inference across customer cohorts. "
        "Collaborate with engineering teams."
    )
    segs = split_semantic_segments(text, max_words=20, min_words=4)
    assert len(segs) >= 2
    assert any("DuckDB" in s for s in segs)


def test_biencoder_scorer_separates_portal_noise_off_profile_and_match() -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)
    scorer = BiEncoderStage2Scorer(
        reference=bundle,
        embedder=_SemanticAxesEmbedder(),
        min_word_count=10,
        use_bge_query_prefix=False,
        skill_match_threshold=0.55,
    )

    short_job = _make_job("short", "DS", "Too short")
    portal_page = _make_job(
        "portal",
        "Careers Portal",
        (
            "Browse all vacancies across departments. Filter jobs by location, "
            "sign in to your candidate portal, register for job alerts, and read "
            "our cookie policy before applying."
        ),
    )
    off_profile = _make_job(
        "bi",
        "BI Reporting Analyst",
        (
            "Build executive dashboards in Power BI, DAX, Tableau, Looker, SSRS, "
            "and Excel spreadsheets for weekly commercial reporting."
        ),
    )
    strong_fit = _make_job(
        "ds",
        "Senior Data Scientist",
        (
            "Design causal uplift experiments with DoWhy and EconML, train XGBoost "
            "with SHAP explainability, and process large Parquet tables in Python using "
            "DuckDB and Polars."
        ),
    )

    results = {
        s.job_key: s
        for s in scorer.score_batch([short_job, portal_page, off_profile, strong_fit])
    }

    assert results["short"].gate_status == "NEEDS_HYDRATION"
    assert results["portal"].gate_status == "REJECT_NOISE"
    assert results["ds"].gate_status == "PASS"
    assert results["bi"].gate_status == "PASS"
    assert results["ds"].final_score > results["bi"].final_score
    assert results["bi"].mismatch_penalty > results["ds"].mismatch_penalty
    assert all("(" in label and not label.endswith("...") for label in results["ds"].matched_skills)


def test_format_anchor_label_avoids_midword_and_unclosed_parens() -> None:
    raw = "Scikit-learn (Pipeline, ColumnTransformer, cross_val_score, calibration)"
    formatted = _format_anchor_label(raw, max_len=40)
    assert len(formatted) <= 40
    assert formatted.endswith("...)")
    assert "ColumnTransforme" not in formatted

    short = "Python"
    assert _format_anchor_label(short, max_len=40) == "Python"

"""Stage 2: Structural/portal gate, skill-coverage mismatch analysis, and chunked CPU BGE scoring."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np

from pipeline.embedder import Embedder
from pipeline.schemas import JobRow, ReferenceBundle, Stage2Score

# Generic portal/search URLs and titles that are not individual job adverts
_NOISE_TITLE_PATTERNS = (
    re.compile(r"^\s*search\s*&\s*apply\s*$", re.IGNORECASE),
    re.compile(r"^\s*job\s+search\s*$", re.IGNORECASE),
    re.compile(r"^\s*careers?\s*$", re.IGNORECASE),
    re.compile(r"^\s*sign\s+in\b", re.IGNORECASE),
)

_NOISE_PATH_PATTERNS = (
    re.compile(r"/careers/search-apply/?$", re.IGNORECASE),
    re.compile(r"/jobs/search/?$", re.IGNORECASE),
)

_TRUNCATION_TAIL_RE = re.compile(
    r"(?:\.\.\.|…|read more|see full job description|view full description)\s*$",
    re.IGNORECASE,
)

# Broad, extensible industry tech lexicon for transparent matched vs. unmatched skill visibility.
# No skill is hard-blocked; anything outside ReferenceBundle.all_claimable_skill_aliases is counted
# as an unmatched skill so heavy tool mismatches sink naturally in ranking.
TECH_SKILL_PATTERNS: dict[str, re.Pattern[str]] = {
    # Verified / Ground-Truth & closely related Python/ML/Data stack
    "Python": re.compile(r"\bpython\b", re.IGNORECASE),
    "SQL": re.compile(r"\b(?:sql|postgresql|postgres|mysql|t-sql|tsql|pl/sql)\b", re.IGNORECASE),
    "DuckDB": re.compile(r"\bduckdb\b", re.IGNORECASE),
    "Polars": re.compile(r"\bpolars\b", re.IGNORECASE),
    "Pandas": re.compile(r"\bpandas\b", re.IGNORECASE),
    "Parquet": re.compile(r"\bparquet\b", re.IGNORECASE),
    "SQLite": re.compile(r"\bsqlite\b", re.IGNORECASE),
    "SQLAlchemy": re.compile(r"\bsqlalchemy\b", re.IGNORECASE),
    "Pydantic": re.compile(r"\bpydantic\b", re.IGNORECASE),
    "httpx": re.compile(r"\bhttpx\b", re.IGNORECASE),
    "Prefect": re.compile(r"\bprefect\b", re.IGNORECASE),
    "Airflow": re.compile(r"\bairflow\b", re.IGNORECASE),
    "Scikit-learn": re.compile(r"\b(?:scikit-learn|sklearn)\b", re.IGNORECASE),
    "XGBoost": re.compile(r"\bxgboost\b", re.IGNORECASE),
    "LightGBM": re.compile(r"\blightgbm\b", re.IGNORECASE),
    "DoWhy": re.compile(r"\bdowhy\b", re.IGNORECASE),
    "EconML": re.compile(r"\beconml\b", re.IGNORECASE),
    "SHAP": re.compile(r"\bshap\b", re.IGNORECASE),
    "Optuna": re.compile(r"\boptuna\b", re.IGNORECASE),
    "Statsmodels": re.compile(r"\bstatsmodels\b", re.IGNORECASE),
    "PyMC": re.compile(r"\bpymc\b", re.IGNORECASE),
    "PyTorch": re.compile(r"\bpytorch\b", re.IGNORECASE),
    "TensorFlow": re.compile(r"\btensorflow\b", re.IGNORECASE),
    "Hugging Face": re.compile(r"\bhugging\s*face\b", re.IGNORECASE),
    "Transformers": re.compile(r"\btransformers\b", re.IGNORECASE),
    "UMAP": re.compile(r"\bumap\b", re.IGNORECASE),
    "HDBSCAN": re.compile(r"\bhdbscan\b", re.IGNORECASE),
    "MLflow": re.compile(r"\bmlflow\b", re.IGNORECASE),
    "FastAPI": re.compile(r"\bfastapi\b", re.IGNORECASE),
    "Pytest": re.compile(r"\bpytest\b", re.IGNORECASE),
    "Git": re.compile(r"\b(?:git|github|gitlab)\b", re.IGNORECASE),
    "Streamlit": re.compile(r"\bstreamlit\b", re.IGNORECASE),
    "React": re.compile(r"\breact(?:\.js)?\b", re.IGNORECASE),
    "Plotly": re.compile(r"\bplotly\b", re.IGNORECASE),
    "Matplotlib": re.compile(r"\bmatplotlib\b", re.IGNORECASE),
    "Seaborn": re.compile(r"\bseaborn\b", re.IGNORECASE),
    "GLiNER": re.compile(r"\bgliner\b", re.IGNORECASE),
    # Common external/industry tools not in Ground-Truth (counted as mismatches if absent)
    "R": re.compile(r"(?:\bpython\s*(?:/|or|and)\s*r\b|\br\s*(?:/|or|and)\s*python\b|\brstudio\b|\b(?:using|in|with)\s+r\b(?!\s*&))", re.IGNORECASE),
    "MATLAB": re.compile(r"\bmatlab\b", re.IGNORECASE),
    "Tableau": re.compile(r"\btableau\b", re.IGNORECASE),
    "Power BI": re.compile(r"\bpower\s*bi\b", re.IGNORECASE),
    "Hadoop": re.compile(r"\bhadoop\b", re.IGNORECASE),
    "Spark": re.compile(r"\b(?:pyspark|apache\s+spark|spark)\b", re.IGNORECASE),
    "Databricks": re.compile(r"\bdatabricks\b", re.IGNORECASE),
    "Snowflake": re.compile(r"\bsnowflake\b", re.IGNORECASE),
    "BigQuery": re.compile(r"\bbigquery\b", re.IGNORECASE),
    "Redshift": re.compile(r"\bredshift\b", re.IGNORECASE),
    "dbt": re.compile(r"\bdbt\b", re.IGNORECASE),
    "Looker": re.compile(r"\blooker\b", re.IGNORECASE),
    "Qlik": re.compile(r"\bqlik(?:view|sense)?\b", re.IGNORECASE),
    "Kafka": re.compile(r"\bkafka\b", re.IGNORECASE),
    "Kubernetes": re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE),
    "Docker": re.compile(r"\bdocker\b", re.IGNORECASE),
    "Terraform": re.compile(r"\bterraform\b", re.IGNORECASE),
    "AWS": re.compile(r"\b(?:aws|amazon\s+web\s+services|sagemaker)\b", re.IGNORECASE),
    "Azure": re.compile(r"\b(?:azure|synapse|azure\s+ml)\b", re.IGNORECASE),
    "GCP": re.compile(r"\b(?:gcp|google\s+cloud|vertex\s+ai)\b", re.IGNORECASE),
    "Scala": re.compile(r"\bscala\b", re.IGNORECASE),
    "Java": re.compile(r"\bjava\b", re.IGNORECASE),
    "C++": re.compile(r"(?<!\w)c\+\+(?!\w)", re.IGNORECASE),
    "C#": re.compile(r"(?<!\w)c#(?!\w)", re.IGNORECASE),
    "SAS": re.compile(r"\bsas\b", re.IGNORECASE),
    "SPSS": re.compile(r"\bspss\b", re.IGNORECASE),
    "VBA": re.compile(r"\bvba\b", re.IGNORECASE),
    "DAX": re.compile(r"\bdax\b", re.IGNORECASE),
    "SSRS": re.compile(r"\bssrs\b", re.IGNORECASE),
    "SSIS": re.compile(r"\bssis\b", re.IGNORECASE),
    "Alteryx": re.compile(r"\balteryx\b", re.IGNORECASE),
    "Dagster": re.compile(r"\bdagster\b", re.IGNORECASE),
    "LangChain": re.compile(r"\blangchain\b", re.IGNORECASE),
    "LlamaIndex": re.compile(r"\bllamaindex\b", re.IGNORECASE),
}

# Map canonical display label -> normalized alias used in ReferenceBundle.all_claimable_skill_aliases
_DISPLAY_TO_ALIAS: dict[str, str] = {
    "Python": "python",
    "SQL": "sql",
    "DuckDB": "duckdb",
    "Polars": "polars",
    "Pandas": "pandas",
    "Parquet": "parquet",
    "SQLite": "sqlite",
    "SQLAlchemy": "sqlalchemy",
    "Pydantic": "pydantic",
    "httpx": "httpx",
    "Prefect": "prefect",
    "Airflow": "airflow",
    "Scikit-learn": "scikit-learn",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "DoWhy": "dowhy",
    "EconML": "econml",
    "SHAP": "shap",
    "Optuna": "optuna",
    "Statsmodels": "statsmodels",
    "PyMC": "pymc",
    "PyTorch": "pytorch",
    "TensorFlow": "tensorflow",
    "Hugging Face": "hugging face",
    "Transformers": "transformers",
    "UMAP": "umap",
    "HDBSCAN": "hdbscan",
    "MLflow": "mlflow",
    "FastAPI": "fastapi",
    "Pytest": "pytest",
    "Git": "git",
    "Streamlit": "streamlit",
    "React": "react",
    "Plotly": "plotly",
    "Matplotlib": "matplotlib",
    "Seaborn": "seaborn",
    "GLiNER": "gliner",
}


def chunk_text(text: str, chunk_words: int = 130, overlap: int = 30) -> list[str]:
    """Split text into overlapping word windows to respect BGE's 512-token context."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    step = max(1, chunk_words - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def evaluate_structural_gate(job: JobRow, min_word_count: int = 100) -> tuple[str, list[str]]:
    """Classify non-JD portal pages and truncated JDs before embedding."""
    reasons: list[str] = []
    title = job.title.strip()
    parsed = urlparse(job.url)

    if any(pat.match(title) for pat in _NOISE_TITLE_PATTERNS):
        reasons.append(f"Generic portal/search title: '{title}'")
    if any(pat.search(parsed.path) for pat in _NOISE_PATH_PATTERNS):
        reasons.append(f"Generic careers search URL path: '{parsed.path}'")
    if reasons:
        return "REJECT_NOISE", reasons

    if job.word_count < min_word_count:
        reasons.append(f"Word count {job.word_count} below threshold {min_word_count}")
    if job.word_count < 220 and _TRUNCATION_TAIL_RE.search(job.description_text):
        reasons.append("Description appears truncated with trailing continuation marker")
    if reasons:
        return "NEEDS_HYDRATION", reasons

    return "PASS", []


def analyze_skill_coverage(
    text: str,
    claimable_aliases: set[str],
) -> tuple[list[str], list[str], float, float]:
    """Detect JD skills and split into matched vs. unmatched against Ground Truth."""
    matched: list[str] = []
    unmatched: list[str] = []

    for label, pattern in TECH_SKILL_PATTERNS.items():
        if not pattern.search(text):
            continue
        alias = _DISPLAY_TO_ALIAS.get(label, label.lower())
        if alias in claimable_aliases:
            matched.append(label)
        else:
            unmatched.append(label)

    total = len(matched) + len(unmatched)
    if total == 0:
        return matched, unmatched, 0.5, 0.0

    coverage = len(matched) / total
    # Only apply mismatch penalty when unmatched tools are substantial (>= 2)
    mismatch_ratio = len(unmatched) / total
    penalty = mismatch_ratio if len(unmatched) >= 2 else 0.0
    return matched, unmatched, coverage, penalty


class Stage2Scorer:
    """Local CPU scorer combining structural checks, skill coverage, and chunked BGE."""

    def __init__(
        self,
        reference: ReferenceBundle,
        embedder: Embedder,
        min_word_count: int = 100,
        chunk_words: int = 130,
        chunk_overlap: int = 30,
    ) -> None:
        self._ref = reference
        self._embedder = embedder
        self._min_word_count = min_word_count
        self._chunk_words = chunk_words
        self._chunk_overlap = chunk_overlap

        self._cap_ids = sorted(reference.capabilities.keys())
        self._cap_texts = [
            reference.capabilities[cid].embedding_text() for cid in self._cap_ids
        ]
        self._ev_ids = sorted(reference.evidences.keys())
        self._ev_texts = [
            reference.evidences[eid].embedding_text() for eid in self._ev_ids
        ]
        self._cap_vecs: np.ndarray | None = None
        self._ev_vecs: np.ndarray | None = None

    def _ensure_reference_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cap_vecs is None:
            self._cap_vecs = self._embedder.embed(self._cap_texts)
        if self._ev_vecs is None:
            self._ev_vecs = self._embedder.embed(self._ev_texts)
        return self._cap_vecs, self._ev_vecs

    def score_job(self, job: JobRow) -> Stage2Score:
        """Score a single JobRow locally on CPU."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        gate_status, gate_reasons = evaluate_structural_gate(
            job, min_word_count=self._min_word_count
        )

        combined_text = f"{job.title}\n{job.description_text}".strip()
        matched, unmatched, coverage, penalty = analyze_skill_coverage(
            combined_text,
            self._ref.all_claimable_skill_aliases,
        )

        if gate_status != "PASS":
            return Stage2Score(
                job_key=job.job_key,
                jd_hash=job.jd_hash,
                title=job.title,
                company=job.company,
                gate_status=gate_status,  # type: ignore[arg-type]
                gate_reasons=gate_reasons,
                skill_coverage_ratio=coverage,
                mismatch_penalty=penalty,
                final_score=0.0,
                matched_skills=matched,
                unmatched_skills=unmatched,
                scored_at=now,
            )

        chunks = chunk_text(
            combined_text,
            chunk_words=self._chunk_words,
            overlap=self._chunk_overlap,
        )
        cap_vecs, ev_vecs = self._ensure_reference_vectors()
        chunk_vecs = self._embedder.embed(chunks)

        # Cosine similarities (vectors are L2-normalized)
        cap_sims = chunk_vecs @ cap_vecs.T  # (num_chunks, num_caps)
        ev_sims = chunk_vecs @ ev_vecs.T  # (num_chunks, num_evs)

        per_cap_max = cap_sims.max(axis=0)
        per_ev_max = ev_sims.max(axis=0)

        top_cap_indices = np.argsort(per_cap_max)[::-1][:3]
        top_ev_indices = np.argsort(per_ev_max)[::-1][:3]

        bge_max_score = float(np.clip(per_cap_max[top_cap_indices[0]], 0.0, 1.0))
        bge_topk_score = float(np.clip(per_cap_max[top_cap_indices].mean(), 0.0, 1.0))
        ev_topk_mean = float(np.clip(per_ev_max[top_ev_indices].mean(), 0.0, 1.0))

        top_capabilities = [
            f"{self._cap_ids[i]}: {self._ref.capabilities[self._cap_ids[i]].capability} ({per_cap_max[i]:.3f})"
            for i in top_cap_indices
        ]

        raw_score = (
            0.55 * bge_topk_score
            + 0.25 * ev_topk_mean
            + 0.20 * coverage
            - 0.15 * penalty
        )
        final_score = float(np.clip(raw_score, 0.0, 1.0))

        return Stage2Score(
            job_key=job.job_key,
            jd_hash=job.jd_hash,
            title=job.title,
            company=job.company,
            gate_status="PASS",
            gate_reasons=[],
            bge_max_score=round(bge_max_score, 4),
            bge_topk_score=round(bge_topk_score, 4),
            skill_coverage_ratio=round(coverage, 4),
            mismatch_penalty=round(penalty, 4),
            final_score=round(final_score, 4),
            matched_skills=matched,
            unmatched_skills=unmatched,
            top_capabilities=top_capabilities,
            scored_at=now,
        )

    def score_batch(self, jobs: list[JobRow]) -> list[Stage2Score]:
        """Score a batch of jobs and return sorted descending by final_score."""
        scores = [self.score_job(job) for job in jobs]
        scores.sort(key=lambda s: s.final_score, reverse=True)
        return scores

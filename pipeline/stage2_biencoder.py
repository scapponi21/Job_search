"""Pure Bi-Encoder Stage 2 scorer (no hardcoded tool/title regex rules)."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np

from pipeline.embedder import Embedder
from pipeline.schemas import JobRow, ReferenceBundle, Stage2Score

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Semantic contrastive prototypes (no exact-keyword regex rules) used to detect
# non-JD navigation/portal boilerplate and off-profile roles via cosine similarity.
_PORTAL_NOISE_PROTOTYPES = [
    (
        "Careers website search and apply portal page: browse all vacancies, "
        "filter jobs by location or department, sign in to candidate account, "
        "register for job alerts, accessibility statement and cookie settings."
    ),
]

_OFF_PROFILE_PROTOTYPES = [
    (
        "Enterprise BI reporting analyst building executive dashboards in Power BI, "
        "Tableau, Looker, SSRS, DAX, Excel spreadsheets, and corporate finance reporting."
    ),
    (
        "Enterprise cloud solutions architect leading pre-sales workshops, governance, "
        "networking, Kubernetes infrastructure, and Java or .NET enterprise systems."
    ),
]


def split_semantic_segments(
    text: str,
    max_words: int = 85,
    min_words: int = 12,
) -> list[str]:
    """Split a JD into coherent sentence/bullet segments without fixed keyword rules."""
    raw_lines = [line.strip(" \t•-*▪◦") for line in text.splitlines()]
    segments: list[str] = []
    buffer: list[str] = []
    buffer_words = 0

    for line in raw_lines:
        if not line:
            if buffer and buffer_words >= min_words:
                segments.append(" ".join(buffer))
                buffer = []
                buffer_words = 0
            continue

        # Split overly long paragraphs into sentences
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            if buffer_words + len(words) > max_words and buffer:
                segments.append(" ".join(buffer))
                buffer = []
                buffer_words = 0
            buffer.append(sent)
            buffer_words += len(words)
            if buffer_words >= max_words // 2 and sent.endswith((".", "!", "?")):
                segments.append(" ".join(buffer))
                buffer = []
                buffer_words = 0

    if buffer:
        if segments and buffer_words < min_words:
            segments[-1] = f"{segments[-1]} {' '.join(buffer)}".strip()
        else:
            segments.append(" ".join(buffer))

    return segments or ([text.strip()] if text.strip() else [])


def _format_anchor_label(text: str, max_len: int = 64) -> str:
    """Shorten an anchor label cleanly at a word boundary without dangling brackets."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    cutoff = max_len - 3
    head = cleaned[:cutoff]
    last_space = head.rfind(" ")
    if last_space >= max_len // 2:
        head = head[:last_space]
    head = head.rstrip(" ,;:-(")
    if head.count("(") > head.count(")"):
        return f"{head}...)"
    return f"{head}..."


class BiEncoderStage2Scorer:
    """Pure semantic Stage 2 scorer using a Bi-Encoder (e.g. BAAI/bge-small-en-v1.5).

    Replaces regex-based skill lists and portal title rules with semantic similarity
    across Ground-Truth capabilities, evidence records, verified skill anchors,
    and contrastive off-profile/portal prototypes.
    """

    def __init__(
        self,
        reference: ReferenceBundle,
        embedder: Embedder,
        min_word_count: int = 80,
        use_bge_query_prefix: bool = True,
        skill_match_threshold: float = 0.62,
    ) -> None:
        self._ref = reference
        self._embedder = embedder
        self._min_word_count = min_word_count
        self._query_prefix = BGE_QUERY_PREFIX if use_bge_query_prefix else ""
        self._skill_match_threshold = skill_match_threshold

        self._cap_ids = sorted(reference.capabilities.keys())
        self._cap_texts = [
            reference.capabilities[cid].embedding_text() for cid in self._cap_ids
        ]
        self._ev_ids = sorted(reference.evidences.keys())
        self._ev_texts = [
            reference.evidences[eid].embedding_text() for eid in self._ev_ids
        ]
        self._skill_texts = list(reference.ground_truth.verified_skills_raw) + [
            f"{p.title}: {p.aim}" for p in reference.ground_truth.projects.values()
        ]
        self._skill_labels = [
            _format_anchor_label(s) for s in reference.ground_truth.verified_skills_raw
        ] + [
            _format_anchor_label(f"Project: {p.title}")
            for p in reference.ground_truth.projects.values()
        ]

        self._cap_vecs: np.ndarray | None = None
        self._ev_vecs: np.ndarray | None = None
        self._skill_vecs: np.ndarray | None = None
        self._portal_vecs: np.ndarray | None = None
        self._off_vecs: np.ndarray | None = None

    def _ensure_anchors(self) -> None:
        if self._cap_vecs is None:
            self._cap_vecs = self._embedder.embed(self._cap_texts)
        if self._ev_vecs is None:
            self._ev_vecs = self._embedder.embed(self._ev_texts)
        if self._skill_vecs is None:
            self._skill_vecs = self._embedder.embed(self._skill_texts)
        if self._portal_vecs is None:
            self._portal_vecs = self._embedder.embed(_PORTAL_NOISE_PROTOTYPES)
        if self._off_vecs is None:
            self._off_vecs = self._embedder.embed(_OFF_PROFILE_PROTOTYPES)

    def score_job(self, job: JobRow) -> Stage2Score:
        """Score a single job using pure Bi-Encoder cosine similarities."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if job.word_count < self._min_word_count:
            return Stage2Score(
                job_key=job.job_key,
                jd_hash=job.jd_hash,
                title=job.title,
                company=job.company,
                gate_status="NEEDS_HYDRATION",
                gate_reasons=[
                    f"Word count {job.word_count} below minimum {self._min_word_count}"
                ],
                final_score=0.0,
                scored_at=now,
            )

        self._ensure_anchors()
        assert self._cap_vecs is not None
        assert self._ev_vecs is not None
        assert self._skill_vecs is not None
        assert self._portal_vecs is not None
        assert self._off_vecs is not None

        combined_text = f"{job.title}\n{job.description_text}".strip()
        segments = split_semantic_segments(combined_text)
        query_inputs = [f"{self._query_prefix}{seg}" for seg in segments]
        seg_vecs = self._embedder.embed(query_inputs)

        cap_sims = seg_vecs @ self._cap_vecs.T  # (S, 25)
        ev_sims = seg_vecs @ self._ev_vecs.T  # (S, 27)
        skill_sims = seg_vecs @ self._skill_vecs.T  # (S, K)
        portal_sims = seg_vecs @ self._portal_vecs.T  # (S, 1)
        off_sims = seg_vecs @ self._off_vecs.T  # (S, 2)

        per_cap_max = cap_sims.max(axis=0)
        per_ev_max = ev_sims.max(axis=0)

        top_cap_idx = np.argsort(per_cap_max)[::-1][:3]
        top_ev_idx = np.argsort(per_ev_max)[::-1][:3]

        bge_max_score = float(np.clip(per_cap_max[top_cap_idx[0]], 0.0, 1.0))
        bge_topk_score = float(np.clip(per_cap_max[top_cap_idx].mean(), 0.0, 1.0))
        ev_topk_mean = float(np.clip(per_ev_max[top_ev_idx].mean(), 0.0, 1.0))

        # Check semantic portal/navigation dominance vs. technical capability alignment
        portal_score = float(np.percentile(portal_sims.max(axis=1), 75))
        if portal_score > bge_max_score and portal_score >= 0.62:
            return Stage2Score(
                job_key=job.job_key,
                jd_hash=job.jd_hash,
                title=job.title,
                company=job.company,
                gate_status="REJECT_NOISE",
                gate_reasons=[
                    f"Semantic portal/navigation match ({portal_score:.3f}) > capability max ({bge_max_score:.3f})"
                ],
                bge_max_score=round(bge_max_score, 4),
                bge_topk_score=round(bge_topk_score, 4),
                final_score=0.0,
                scored_at=now,
            )

        # Segment-level semantic alignment: how many JD segments align strongly with
        # Ground-Truth capabilities/skills vs. drifting closer to off-profile roles
        seg_best_pos = np.maximum(cap_sims.max(axis=1), skill_sims.max(axis=1))
        seg_best_off = off_sims.max(axis=1)

        matched_seg_indices = [
            i for i, sim in enumerate(seg_best_pos) if sim >= self._skill_match_threshold
        ]
        off_seg_indices = [
            i
            for i in range(len(segments))
            if seg_best_off[i] > seg_best_pos[i] + 0.02
        ]

        # Surface top aligned ground-truth skill/project anchors and unmatched JD clauses
        per_skill_max = skill_sims.max(axis=0)
        top_skill_idx = np.argsort(per_skill_max)[::-1][:5]
        matched_anchors = [
            f"{self._skill_labels[i]} ({per_skill_max[i]:.2f})"
            for i in top_skill_idx
            if per_skill_max[i] >= self._skill_match_threshold
        ]
        unmatched_clauses = [
            f"{segments[i][:65]}... ({seg_best_pos[i]:.2f} vs off:{seg_best_off[i]:.2f})"
            for i in off_seg_indices[:4]
        ]

        semantic_coverage = len(matched_seg_indices) / max(1, len(segments))
        off_ratio = len(off_seg_indices) / max(1, len(segments))
        contrastive_penalty = float(np.clip(off_ratio, 0.0, 1.0))

        top_capabilities = [
            f"{self._cap_ids[i]}: {self._ref.capabilities[self._cap_ids[i]].capability} ({per_cap_max[i]:.3f})"
            for i in top_cap_idx
        ]

        raw_score = (
            0.50 * bge_topk_score
            + 0.25 * ev_topk_mean
            + 0.25 * semantic_coverage
            - 0.25 * contrastive_penalty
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
            skill_coverage_ratio=round(semantic_coverage, 4),
            mismatch_penalty=round(contrastive_penalty, 4),
            final_score=round(final_score, 4),
            matched_skills=matched_anchors,
            unmatched_skills=unmatched_clauses,
            top_capabilities=top_capabilities,
            scored_at=now,
        )

    def score_batch(self, jobs: list[JobRow]) -> list[Stage2Score]:
        """Score a batch of jobs and return sorted descending by final_score."""
        scores = [self.score_job(job) for job in jobs]
        scores.sort(key=lambda s: s.final_score, reverse=True)
        return scores

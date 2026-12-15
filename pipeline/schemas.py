"""Pydantic v2 contracts for reference data and Stages 2–4 pipeline outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Reference Data Models
# ---------------------------------------------------------------------------


class EvidenceRecord(BaseModel):
    """Single atomic row (E001..E027) from the Evidence sheet."""

    evidence_id: str
    experience_or_project: str
    context: str
    problem_addressed: str
    actions_performed: str
    methods_techniques: str
    tools_technologies: str
    outputs: str
    status: str
    demonstrated_capabilities: str
    related_concepts: str
    evidence_strength: str
    boundaries_limitations: str
    cv_evidence_wording: str
    verification_needed: str

    def embedding_text(self) -> str:
        """Render rich retrieval text for Stage 2 and Stage 4 BGE indexing."""
        return (
            f"{self.experience_or_project}. {self.demonstrated_capabilities} "
            f"Methods: {self.methods_techniques}. Tools: {self.tools_technologies}. "
            f"Related: {self.related_concepts}"
        ).strip()


class CapabilityRecord(BaseModel):
    """Single capability row (C001..C025) from the Capability Library sheet."""

    capability_id: str
    capability: str
    definition: str
    evidence_ids: list[str]
    related_terms: str
    claim_boundary: str

    def embedding_text(self) -> str:
        """Render capability retrieval text for BGE indexing."""
        return (
            f"{self.capability}: {self.definition} "
            f"Related terms: {self.related_terms}"
        ).strip()


class EvidenceCapabilityEdge(BaseModel):
    """Typed link from Evidence-Capability Map."""

    evidence_id: str
    capability_id: str
    relationship: Literal["Direct", "Analogous", "Transferable", "Not mapped"]
    why_supports: str
    caution: str


class SectorProjectMapping(BaseModel):
    """Row from CV Ground-Truth.md Section 5 lookup table."""

    target_sector: str
    primary_projects: list[str]
    secondary_projects: list[str]


class ProjectFactBlock(BaseModel):
    """Verified project summary and DO NOT CLAIM guardrails from Section 6."""

    project_id: str
    title: str
    aim: str
    architecture_and_methods: list[str]
    verified_outcomes: list[str]
    scope_boundary_do_not_claim: str


class GroundTruthProfile(BaseModel):
    """Normalized CV Ground-Truth profile loaded from Markdown."""

    verified_skills_raw: list[str]
    verified_skill_aliases: set[str]
    sector_project_map: list[SectorProjectMapping]
    projects: dict[str, ProjectFactBlock]
    unresolved_placeholders: list[str]


class ReferenceBundle(BaseModel):
    """Unified reference dataset combining Excel Evidence DB and CV Ground-Truth."""

    evidences: dict[str, EvidenceRecord]
    capabilities: dict[str, CapabilityRecord]
    edges: list[EvidenceCapabilityEdge]
    ground_truth: GroundTruthProfile
    all_claimable_skill_aliases: set[str]


# ---------------------------------------------------------------------------
# Stage 1 Input View (from data/jobs.parquet)
# ---------------------------------------------------------------------------


class JobRow(BaseModel):
    """Row read from data/jobs.parquet."""

    job_key: str
    source: str
    url: str
    title: str = ""
    company: str = ""
    location: str = ""
    description_text: str
    word_count: int
    captured_at: datetime
    jd_hash: str


# ---------------------------------------------------------------------------
# Stage 2 Outputs (Preliminary Scoring & Structural Gate)
# ---------------------------------------------------------------------------


GateStatus = Literal["PASS", "REJECT_NOISE", "NEEDS_HYDRATION"]


class Stage2Score(BaseModel):
    """Output of local CPU scoring + skill coverage analysis."""

    job_key: str
    jd_hash: str
    title: str
    company: str
    gate_status: GateStatus
    gate_reasons: list[str] = Field(default_factory=list)
    bge_max_score: float = 0.0
    bge_topk_score: float = 0.0
    skill_coverage_ratio: float = 0.0
    mismatch_penalty: float = 0.0
    final_score: float = 0.0
    matched_skills: list[str] = Field(default_factory=list)
    unmatched_skills: list[str] = Field(default_factory=list)
    top_capabilities: list[str] = Field(default_factory=list)
    scored_at: datetime


# ---------------------------------------------------------------------------
# Stage 3 Outputs (Deep JD Analysis — LLM Call 1)
# ---------------------------------------------------------------------------


class RequirementItem(BaseModel):
    """Typed single requirement row from Part D Matrix (R01..Rn)."""

    req_id: str = Field(..., pattern=r"^R\d{2,}$")
    requirement_text: str = Field(..., min_length=3)
    category: Literal[
        "Technical",
        "Methodological",
        "Analytical",
        "Professional",
        "Domain-specific",
    ]
    employer_need_addressed: str = ""
    evidence_in_jd: str = ""
    explicitness: Literal["Explicit", "Strongly implied", "Inferred"] = "Explicit"
    priority: Literal["Essential", "Important", "Desirable", "Uncertain"]
    required_proficiency: Literal[
        "Awareness",
        "Working knowledge",
        "Practical implementation",
        "Independent design",
        "Technical leadership",
    ] = "Practical implementation"
    expected_application: str = ""
    confidence: Literal["High", "Medium", "Low"] = "High"
    explicit_tools: list[str] = Field(default_factory=list)


class JobAnalysisResult(BaseModel):
    """Structured output of Stage 3 (LLM Call 1)."""

    job_key: str
    jd_hash: str
    target_sector: str
    role_summary: str
    parts_a_to_e_markdown: str
    requirements: list[RequirementItem] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Stage 4 Outputs (Deterministic Join + Guardrailed Mapping — LLM Call 2)
# ---------------------------------------------------------------------------


class ToolVerification(BaseModel):
    """Deterministic check of a requirement's explicit tools against Ground Truth."""

    tool_name: str
    status: Literal["VERIFIED", "UNVERIFIED_DO_NOT_CLAIM"]


class JoinedEvidenceCandidate(BaseModel):
    """Deterministic Evidence + Capability + Caution bundle passed to LLM Call 2."""

    evidence_id: str
    capability_id: str
    capability_name: str
    relationship: Literal["Direct", "Analogous", "Transferable", "Not mapped"]
    evidence_strength: str
    status: str
    why_supports: str
    caution: str
    boundaries_limitations: str
    verification_needed: str
    cv_evidence_wording: str


class RequirementJoinContext(BaseModel):
    """Full deterministic context prepared for one requirement Rxx."""

    req_id: str
    requirement_text: str
    priority: Literal["Essential", "Important", "Desirable", "Uncertain"]
    explicitness: str = "Explicit"
    required_proficiency: str = "Practical implementation"
    employer_need_addressed: str = ""
    evidence_in_jd: str = ""
    expected_application: str = ""
    tool_checks: list[ToolVerification]
    candidates: list[JoinedEvidenceCandidate]


class MappedRequirementOutput(BaseModel):
    """LLM Call 2 structured mapping for one requirement Rxx."""

    req_id: str
    match_strength: Literal["Direct", "Analogous", "Transferable", "Gap"]
    evidence_ids: list[str] = Field(default_factory=list)
    capability_ids: list[str] = Field(default_factory=list)
    tailored_cv_evidence: str
    rationale: str
    do_not_claim: list[str] = Field(default_factory=list)


class LLMStage4Payload(BaseModel):
    """JSON schema requested from LLM Call 2."""

    overall_fit_summary: str
    selected_projects: list[str] = Field(default_factory=list)
    mappings: list[MappedRequirementOutput]
    global_do_not_claim: list[str] = Field(default_factory=list)


class Stage4MappingResult(BaseModel):
    """Persisted, audited Stage 4 output."""

    job_key: str
    jd_hash: str
    model_name: str
    target_sector: str
    selected_projects: list[str]
    overall_fit_summary: str
    mappings: list[MappedRequirementOutput]
    global_do_not_claim: list[str]
    audit_passed: bool
    audit_violations: list[str] = Field(default_factory=list)
    markdown_report: str
    mapped_at: datetime

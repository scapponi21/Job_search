"""Stage 3: Deep Job Advert Analysis (LLM Call 1) with DuckDB caching."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from pipeline.llm_client import LLMClient
from pipeline.schemas import JobAnalysisResult, JobRow, ReferenceBundle, RequirementItem
from pipeline.store import PipelineStore


class _LLMStage3Payload(BaseModel):
    target_sector: str
    role_summary: str
    parts_a_to_c_markdown: str
    part_e_and_conclusions_markdown: str
    requirements: list[RequirementItem] = Field(..., min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_field_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "parts_a_to_c_markdown" not in out:
            for alias in ("parts_a_to_c", "parts_a_c_markdown", "parts_a_to_c_md"):
                if alias in out:
                    out["parts_a_to_c_markdown"] = out[alias]
                    break
        if "part_e_and_conclusions_markdown" not in out:
            for alias in (
                "part_e_and_conclusions",
                "part_e_markdown",
                "part_e",
                "conclusions_markdown",
                "key_conclusions_markdown",
                "key_conclusions",
            ):
                if alias in out:
                    out["part_e_and_conclusions_markdown"] = out[alias]
                    break
        return out


# Token-efficient compromise preserving all 8 subsections, rules, and 10-column Part D
# from `Job Advert Analysis Prompt.md` without duplicating the Part D table in Markdown + JSON.
STAGE3_SYSTEM_PROMPT = """Act as an experienced recruitment analyst, technical hiring manager and domain specialist.
Analyse ONLY the supplied job description independently — do NOT assess any candidate or invent unsupported assumptions.

General rules:
- Analyse the actual vacancy content, not a generic stereotype of the job title.
- Distinguish explicitly stated facts from reasonable interpretations/inferences; cite supporting JD wording.
- Distinguish familiarity/awareness vs. practical use vs. independent design vs. troubleshooting/leadership.
- Do not treat every mentioned tool/desirable skill as essential; prioritise by role centrality, not keyword frequency.
- If information is missing or vague, state that it is missing.

Return structured JSON with ALL 5 required top-level keys (`target_sector`, `role_summary`, `parts_a_to_c_markdown`, `part_e_and_conclusions_markdown`, `requirements`):
1. `target_sector`: Closest sector from the provided list (or "Other").
2. `role_summary`: Concise executive interpretation (2–3 sentences) of what the role actually exists to deliver.
3. `parts_a_to_c_markdown`: Markdown covering:
   - **PART A — Understanding the Employer's Actual Needs**
     - *1. Employer's underlying needs and objectives*: problems to solve, business/scientific drivers, explicit vs. inferred goals.
     - *2. Expected responsibilities and outcomes*: concrete tasks/deliverables/ownership (translate vague phrases like "data-driven decisions" into concrete activities).
   - **PART B — Technical and Intellectual Requirements**
     - *3. Technical and analytical capabilities*: practical capabilities across coding, data engineering/ETL, modelling/AI, evaluation, visualisation, APIs/deployment, testing/reproducibility, plus required depth (knowledge vs. use vs. design vs. evaluation).
     - *4. Underlying methodological and conceptual knowledge*: maths, stats, ML theory, causal inference, optimisation, algorithms/SWE — mark as explicit, strongly implied, or merely useful.
   - **PART C — Professional Expectations and Context**
     - *5. Autonomy, responsibility and professional maturity*: independence, problem ambiguity, leadership/mentoring, stakeholder interaction (assessed from evidence, not title alone).
     - *6. Business and organisational context*: sector, users/stakeholders, research vs. product vs. operational focus, regulatory/operational constraints.
4. `part_e_and_conclusions_markdown`: Markdown covering:
   - **PART E — Critical Interpretation**
     - *8. Uncertainties, ambiguities and missing information*: vague requirements, uncontextualised tools, seniority discrepancies, missing info, plus 3–5 targeted questions for the recruiter/hiring manager.
   - **Key Conclusions**: 5–8 central capabilities, core methodological knowledge, expected autonomy, main problems to solve, and top uncertainties.
5. `requirements`: **PART D — Consolidated Requirements Matrix (`R01..Rn`)** as typed items (rendered into Markdown automatically downstream):
   - `req_id` (`R01`, `R02`, ...)
   - `requirement_text`: concise description
   - `category`: `"Technical" | "Methodological" | "Analytical" | "Professional" | "Domain-specific"`
   - `employer_need_addressed`: problem/objective supported
   - `evidence_in_jd`: supporting phrase/responsibility from the JD
   - `explicitness`: `"Explicit" | "Strongly implied" | "Inferred"`
   - `priority`: `"Essential" | "Important" | "Desirable" | "Uncertain"`
   - `required_proficiency`: `"Awareness" | "Working knowledge" | "Practical implementation" | "Independent design" | "Technical leadership"`
   - `expected_application`: what the candidate would actually do with this capability
   - `confidence`: `"High" | "Medium" | "Low"`
   - `explicit_tools`: concrete tools/languages/platforms named in this requirement (empty list if none)
"""


def _esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_part_d_table(requirements: list[RequirementItem]) -> str:
    """Render the 10-column Part D Matrix deterministically from typed RequirementItems."""
    lines = [
        "## PART D — Requirement Prioritisation",
        "",
        "### 7. Consolidated requirements matrix",
        "",
        "| Req ID | Requirement | Category | Employer need addressed | Evidence in JD | Explicitness | Priority | Required proficiency | Expected application | Confidence |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in requirements:
        lines.append(
            f"| {r.req_id} | {_esc(r.requirement_text)} | {r.category} | "
            f"{_esc(r.employer_need_addressed)} | {_esc(r.evidence_in_jd)} | "
            f"{r.explicitness} | {r.priority} | {r.required_proficiency} | "
            f"{_esc(r.expected_application)} | {r.confidence} |"
        )
    return "\n".join(lines)


def build_stage3_user_prompt(job: JobRow, sector_labels: list[str]) -> str:
    """Build the candidate-agnostic user prompt for Stage 3."""
    sectors_str = "\n".join(f"- {s}" for s in sector_labels)
    return (
        f"Available target_sector labels:\n{sectors_str}\n- Other\n\n"
        f"Job Key: {job.job_key}\n"
        f"Title: {job.title}\n"
        f"Company: {job.company}\n"
        f"Location: {job.location}\n"
        f"URL: {job.url}\n\n"
        f"Job Description:\n{job.description_text}"
    )


class Stage3Analyzer:
    """Runs LLM Call 1 on shortlisted jobs with (job_key, jd_hash) caching."""

    def __init__(
        self,
        store: PipelineStore,
        reference: ReferenceBundle,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._store = store
        self._sector_labels = [m.target_sector for m in reference.ground_truth.sector_project_map]
        self._llm = llm_client

    def build_prompt(self, job: JobRow) -> tuple[str, str]:
        """Return (system_prompt, user_prompt) for dry-run inspection or execution."""
        return STAGE3_SYSTEM_PROMPT, build_stage3_user_prompt(job, self._sector_labels)

    def analyze_job(self, job: JobRow, force: bool = False) -> JobAnalysisResult:
        """Analyze one job, returning cached result if unchanged unless force=True."""
        if not force:
            cached = self._store.get_analysis(job.job_key, job.jd_hash)
            if cached is not None:
                return cached

        if self._llm is None:
            raise RuntimeError("No LLM client configured for Stage 3 analysis.")

        system_prompt, user_prompt = self.build_prompt(job)
        payload = self._llm.complete_json(system_prompt, user_prompt, _LLMStage3Payload)
        full_markdown = (
            f"### Executive Interpretation\n{payload.role_summary}\n\n"
            f"{payload.parts_a_to_c_markdown.strip()}\n\n"
            f"{render_part_d_table(payload.requirements)}\n\n"
            f"{payload.part_e_and_conclusions_markdown.strip()}"
        )
        result = JobAnalysisResult(
            job_key=job.job_key,
            jd_hash=job.jd_hash,
            target_sector=payload.target_sector,
            role_summary=payload.role_summary,
            parts_a_to_e_markdown=full_markdown,
            requirements=payload.requirements,
        )
        self._store.save_analysis(result, model_name=self._llm.model_name)
        return result

"""Stage 3: Deep Job Advert Analysis (LLM Call 1) with DuckDB caching."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, model_validator

from pipeline.llm_client import LLMClient
from pipeline.schemas import JobAnalysisResult, JobRow, ReferenceBundle, RequirementItem
from pipeline.store import PipelineStore


class _LLMRequirementItem(RequirementItem):
    """Strict Stage 3 LLM item schema ensuring Part D columns are populated."""

    employer_need_addressed: str = Field(..., min_length=3)
    evidence_in_jd: str = Field(..., min_length=3)
    expected_application: str = Field(..., min_length=3)


class _LLMStage3Payload(BaseModel):
    target_sector: str = Field(..., min_length=1)
    role_summary: str = Field(..., min_length=1)
    parts_a_to_c_markdown: str = Field(..., min_length=1)
    part_e_and_conclusions_markdown: str = Field(..., min_length=1)
    requirements: list[_LLMRequirementItem] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _reject_blank_sections(self) -> _LLMStage3Payload:
        for field_name in (
            "target_sector",
            "role_summary",
            "parts_a_to_c_markdown",
            "part_e_and_conclusions_markdown",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank.")
        return self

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
Analyse ONLY the supplied job description independently — do NOT assess any candidate.

Core analytical rules (CRITICAL):
- Do NOT merely paraphrase, compress, or genericise the advert. Your analysis must add depth and practical interpretation beyond what is literally written.
- UNPACK vague, high-level, or domain-specific phrases using your technical and sector knowledge: explain what each phrase concretely implies in this specific organisation's context (probable data sources, modelling/analytical methods, workflows, metrics, stakeholders, and deliverables).
- Never drop domain or business qualifiers (e.g., never reduce "Hands-on data science in consumer marketing and personalisation across CRM and lifecycle marketing" to "Python for data analysis and ML" — keep the consumer marketing, CRM, and lifecycle scope and unpack what methods/deliverables that entails here).
- Clearly distinguish `[Explicit]` JD facts from `[Inferred]` domain-grounded interpretations, and cite supporting JD wording.
- Distinguish familiarity/awareness vs. practical use vs. independent design vs. troubleshooting/leadership.
- Do not treat every mentioned tool/desirable skill as essential; prioritise by role centrality, not keyword frequency.
- Where operational details (e.g., team size, data stack, scale) are genuinely absent from the JD, note what is missing in Part E rather than inventing fake facts about the company, while still explaining probable technical workflows implied by the role.

Return structured JSON with ALL 5 required top-level keys (`target_sector`, `role_summary`, `parts_a_to_c_markdown`, `part_e_and_conclusions_markdown`, `requirements`):
1. `target_sector`: Closest sector from the provided list (or "Other").
2. `role_summary`: Analytical 3–4 sentence interpretation of why this role exists, what commercial/scientific/operational outcomes it drives, and the implied technical core.
3. `parts_a_to_c_markdown`: Rich, concrete Markdown covering ONLY Parts A, B, and C (do NOT include Part D or Part E here):
   - **PART A — Understanding the Employer's Actual Needs**
     - *1. Employer's underlying needs and objectives*: underlying problems to solve, business/scientific drivers, and why the organisation is hiring; distinguish `[Explicit]` goals from `[Inferred]` operational/commercial drivers.
     - *2. Expected responsibilities and outcomes*: unpack general or domain phrases (e.g. "data-driven decisions", "personalisation", "lifecycle marketing") into concrete probable tasks, models, systems, metrics, and deliverables in this sector.
   - **PART B — Technical and Intellectual Requirements**
     - *3. Technical and analytical capabilities*: practical capabilities across coding, data engineering/ETL, modelling/AI, experimentation/evaluation, visualisation, APIs/deployment, testing/reproducibility, with required depth (knowledge vs. use vs. design vs. evaluation) and concrete examples of how each applies here.
     - *4. Underlying methodological and conceptual knowledge*: maths, stats, ML theory, causal inference, experimentation/A-B testing, optimisation, algorithms/SWE — mark each as `[Explicit]`, `[Strongly implied]`, or `[Inferred / Useful]`, explaining *why* it matters for this role's problems.
   - **PART C — Professional Expectations and Context**
     - *5. Autonomy, responsibility and professional maturity*: independence, problem ambiguity, leadership/mentoring, stakeholder interaction (assessed from responsibilities/scope, not title alone).
     - *6. Business and organisational context*: sector, products/users/stakeholders, research vs. product vs. operational focus, commercial/regulatory constraints, and how that context shapes model evaluation and delivery.
4. `part_e_and_conclusions_markdown`: Markdown covering ONLY Part E and Key Conclusions (do NOT repeat Part D or Parts A–C here):
   - **PART E — Critical Interpretation**
     - *8. Uncertainties, ambiguities and missing information*: vague requirements, uncontextualised tools, seniority discrepancies, missing technical/organisational details, plus 3–5 targeted questions for the recruiter/hiring manager.
   - **Key Conclusions**: 5–8 central capabilities, core methodological knowledge, expected autonomy, main problems to solve, and top uncertainties.
5. `requirements`: **PART D — Consolidated Requirements Matrix (`R01..Rn`)** as typed items (rendered into Markdown automatically downstream — every field except `explicit_tools` is REQUIRED and must be non-empty):
   - `req_id` (`R01`, `R02`, ...)
   - `requirement_text`: information-preserving requirement description retaining ALL domain, product, and organisational qualifiers from the JD (do NOT collapse domain specifics into generic tool phrases).
   - `category`: `"Technical" | "Methodological" | "Analytical" | "Professional" | "Domain-specific"`
   - `employer_need_addressed`: concrete business/operational problem or objective this requirement solves in the employer's context (do not merely repeat `requirement_text`).
   - `evidence_in_jd`: verbatim or near-verbatim supporting phrase/responsibility from the JD.
   - `explicitness`: `"Explicit" | "Strongly implied" | "Inferred"`
   - `priority`: `"Essential" | "Important" | "Desirable" | "Uncertain"`
   - `required_proficiency`: `"Awareness" | "Working knowledge" | "Practical implementation" | "Independent design" | "Technical leadership"`
   - `expected_application`: concrete, domain-specific explanation of what the candidate would actually build, analyse, measure, and deliver day-to-day (expanding high-level JD terms into probable methods, workflows, and outputs, labelling domain inferences `[Inferred]`).
   - `confidence`: `"High" | "Medium" | "Low"`
   - `explicit_tools`: concrete tools/languages/platforms named in this requirement (empty list if none)
"""


_LEAKED_DE_HEADING_RE = re.compile(
    r"(?im)^#{1,4}\s*(?:\*\*|__)?\s*(?:PART\s+[DE]\b|Key\s+Conclusions\b)"
)
_PART_D_HEADING_RE = re.compile(r"(?im)^#{1,4}\s*(?:\*\*|__)?\s*PART\s+D\b")
_PART_E_OR_CONCL_RE = re.compile(
    r"(?im)^#{1,4}\s*(?:\*\*|__)?\s*(?:PART\s+E\b|Key\s+Conclusions\b)"
)


def _sanitize_stage3_sections(parts_a_to_c: str, part_e: str) -> tuple[str, str]:
    """Ensure Parts A–C never bleed into Part D/E and Part E never repeats Part D."""
    clean_abc = parts_a_to_c.strip()
    leaked_match = _LEAKED_DE_HEADING_RE.search(clean_abc)
    if leaked_match:
        clean_abc = clean_abc[: leaked_match.start()].strip()

    clean_e = part_e.strip()
    part_d_match = _PART_D_HEADING_RE.search(clean_e)
    if part_d_match:
        after_d = clean_e[part_d_match.end() :]
        e_match = _PART_E_OR_CONCL_RE.search(after_d)
        if e_match:
            clean_e = (
                clean_e[: part_d_match.start()].strip()
                + "\n\n"
                + after_d[e_match.start() :].strip()
            ).strip()
        else:
            clean_e = clean_e[: part_d_match.start()].strip()

    return clean_abc, clean_e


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
        clean_abc, clean_e = _sanitize_stage3_sections(
            payload.parts_a_to_c_markdown,
            payload.part_e_and_conclusions_markdown,
        )
        full_markdown = (
            f"### Executive Interpretation\n{payload.role_summary}\n\n"
            f"{clean_abc}\n\n"
            f"{render_part_d_table(payload.requirements)}\n\n"
            f"{clean_e}"
        )
        normalized_reqs = [
            RequirementItem.model_validate(r.model_dump()) for r in payload.requirements
        ]
        result = JobAnalysisResult(
            job_key=job.job_key,
            jd_hash=job.jd_hash,
            target_sector=payload.target_sector,
            role_summary=payload.role_summary,
            parts_a_to_e_markdown=full_markdown,
            requirements=normalized_reqs,
        )
        self._store.save_analysis(result, model_name=self._llm.model_name)
        return result

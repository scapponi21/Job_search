"""Stage 4: Deterministic Evidence-Capability DB Join, Guardrailed LLM Call 2, and Auditor."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import numpy as np

from pipeline.embedder import Embedder
from pipeline.llm_client import LLMClient
from pipeline.schemas import (
    JoinedEvidenceCandidate,
    JobAnalysisResult,
    LLMStage4Payload,
    MappedRequirementOutput,
    ProjectFactBlock,
    ReferenceBundle,
    RequirementItem,
    RequirementJoinContext,
    Stage2Score,
    Stage4MappingResult,
    ToolVerification,
)
from pipeline.store import PipelineStore

# Unfinished/planned scope phrases from CV Ground-Truth.md Section 6 & Evidence Read Me
_FORBIDDEN_COMPLETION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\bstation\s*4\b", re.IGNORECASE),
        "Claimed AmazonFashion Station 4 (planned next step, not yet built)",
    ),
    (
        re.compile(r"\bgraphsage\b", re.IGNORECASE),
        "Claimed GraphSAGE GNN implementation (planned in IBM_AML_FraudDetection, not yet built)",
    ),
    (
        re.compile(r"\bisolation\s*forest\b", re.IGNORECASE),
        "Claimed IsolationForest anomaly scoring (planned in IBM_AML_FraudDetection, not yet built)",
    ),
    (
        re.compile(r"\btrained\s+(?:a\s+)?(?:temporal\s+fusion\s+transformer|tft)\b", re.IGNORECASE),
        "Claimed trained TFT model (not yet built in FInance_Forecast / EnergyPrediction)",
    ),
]

_TOOL_ALIAS_SYNONYMS: dict[str, str] = {
    "sklearn": "scikit-learn",
    "apache spark": "spark",
    "pyspark": "spark",
    "postgresql": "sql",
    "postgres": "sql",
    "mysql": "sql",
    "t-sql": "sql",
    "huggingface": "hugging face",
    "transformers": "hugging face",
    "github": "git",
}

STAGE4_SYSTEM_PROMPT = """You are a strict, honest CV evidence mapper.
Map each job requirement (R01..Rn) ONLY to the retrieved candidate evidence records (E001..E027) and capabilities (C001..C025) provided in the context.

MANDATORY GUARDRAILS:
1. NEVER invent evidence IDs, metrics, dates, titles, or tools. Every non-Gap mapping MUST cite at least one `E0xx` in `evidence_ids` and at least one `C0xx` in `capability_ids` from that requirement's `candidates` list.
2. Any tool marked `UNVERIFIED_DO_NOT_CLAIM` MUST NOT be claimed in `tailored_cv_evidence` and MUST appear in `do_not_claim`.
3. Respect every `Boundaries / limitations`, `Caution`, and `Scope Boundary (DO NOT CLAIM)` rule verbatim, and carry relevant cautions/limitations into `do_not_claim`.
4. Do NOT rate a requirement `"Direct"` unless at least one cited candidate edge has `relationship == "Direct"` and the scope genuinely matches (e.g. batch/prototype work is NOT production deployment or team leadership — use `"Transferable"` or `"Analogous"` instead).
5. If the only candidate edge is `Not mapped` or evidence does not honestly satisfy a requirement, set `match_strength` to `"Gap"`, leave `evidence_ids` empty, and explain the gap honestly.
6. Keep `tailored_cv_evidence` grounded in `cv_evidence_wording` and verified Section 6 project facts. Always populate `selected_projects` from `selected_projects_ground_truth` and `global_do_not_claim` from their `scope_boundary_do_not_claim` rules.
"""


def _normalize_tool_name(tool: str) -> str:
    lower = tool.strip().lower()
    return _TOOL_ALIAS_SYNONYMS.get(lower, lower)


def verify_requirement_tools(
    explicit_tools: list[str],
    claimable_aliases: set[str],
) -> list[ToolVerification]:
    """Deterministically classify each explicit tool against Ground-Truth aliases."""
    checks: list[ToolVerification] = []
    for tool in explicit_tools:
        norm = _normalize_tool_name(tool)
        status = (
            "VERIFIED"
            if norm in claimable_aliases or tool.strip().lower() in claimable_aliases
            else "UNVERIFIED_DO_NOT_CLAIM"
        )
        checks.append(ToolVerification(tool_name=tool, status=status))
    return checks


def select_projects_for_sector(
    target_sector: str,
    ref: ReferenceBundle,
) -> list[ProjectFactBlock]:
    """Select Primary + Secondary projects from CV Ground-Truth Section 5."""
    gt = ref.ground_truth
    sector_lower = target_sector.lower()
    selected_ids: list[str] = []

    for row in gt.sector_project_map:
        if row.target_sector.lower() == sector_lower or any(
            token in row.target_sector.lower()
            for token in re.split(r"[\s,/&]+", sector_lower)
            if len(token) >= 4
        ):
            selected_ids = row.primary_projects + row.secondary_projects
            break

    if not selected_ids:
        selected_ids = list(gt.projects.keys())[:3]

    return [gt.projects[pid] for pid in selected_ids if pid in gt.projects]


class Stage4Mapper:
    """Deterministic Evidence-Capability join + guardrailed LLM Call 2 + Post-LLM auditor."""

    def __init__(
        self,
        store: PipelineStore,
        reference: ReferenceBundle,
        embedder: Embedder,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._store = store
        self._ref = reference
        self._embedder = embedder
        self._llm = llm_client

        self._cap_ids = sorted(reference.capabilities.keys())
        self._cap_texts = [
            reference.capabilities[cid].embedding_text() for cid in self._cap_ids
        ]
        self._cap_vecs: np.ndarray | None = None

        # Pre-index edges by capability_id
        self._edges_by_cap: dict[str, list] = {}
        for edge in reference.edges:
            self._edges_by_cap.setdefault(edge.capability_id, []).append(edge)

    def _get_cap_vecs(self) -> np.ndarray:
        if self._cap_vecs is None:
            self._cap_vecs = self._embedder.embed(self._cap_texts)
        return self._cap_vecs

    def build_join_contexts(
        self,
        requirements: list[RequirementItem],
        top_caps_per_req: int = 4,
    ) -> list[RequirementJoinContext]:
        """Deterministically join R01..Rn -> C001..C025 -> Evidence-Capability Map -> E001..E027."""
        req_texts = [
            f"{r.requirement_text} {r.expected_application} {r.employer_need_addressed} {' '.join(r.explicit_tools)}".strip()
            for r in requirements
        ]
        req_vecs = self._embedder.embed(req_texts)
        cap_vecs = self._get_cap_vecs()
        sims = req_vecs @ cap_vecs.T  # (num_reqs, num_caps)

        contexts: list[RequirementJoinContext] = []
        for idx, req in enumerate(requirements):
            tool_checks = verify_requirement_tools(
                req.explicit_tools,
                self._ref.all_claimable_skill_aliases,
            )

            req_tokens = set(
                re.findall(
                    r"[a-z0-9_+-]{3,}",
                    f"{req.requirement_text} {req.expected_application}".lower(),
                )
            )
            scored_caps: list[tuple[float, str]] = []
            for c_idx, cid in enumerate(self._cap_ids):
                cap = self._ref.capabilities[cid]
                cap_tokens = set(
                    re.findall(
                        r"[a-z0-9_+-]{3,}",
                        f"{cap.capability} {cap.related_terms}".lower(),
                    )
                )
                overlap = len(req_tokens & cap_tokens)
                combined_sim = float(sims[idx, c_idx]) + min(0.15, 0.03 * overlap)
                scored_caps.append((combined_sim, cid))

            scored_caps.sort(key=lambda pair: pair[0], reverse=True)
            chosen_cap_ids = [cid for _, cid in scored_caps[:top_caps_per_req]]

            candidates: list[JoinedEvidenceCandidate] = []
            seen_pairs: set[tuple[str, str]] = set()
            for cid in chosen_cap_ids:
                cap = self._ref.capabilities[cid]
                for edge in self._edges_by_cap.get(cid, []):
                    pair = (edge.evidence_id, cid)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    ev = self._ref.evidences[edge.evidence_id]
                    candidates.append(
                        JoinedEvidenceCandidate(
                            evidence_id=ev.evidence_id,
                            capability_id=cid,
                            capability_name=cap.capability,
                            relationship=edge.relationship,
                            evidence_strength=ev.evidence_strength,
                            status=ev.status,
                            why_supports=edge.why_supports,
                            caution=edge.caution or cap.claim_boundary,
                            boundaries_limitations=ev.boundaries_limitations,
                            verification_needed=ev.verification_needed,
                            cv_evidence_wording=ev.cv_evidence_wording,
                        )
                    )

            contexts.append(
                RequirementJoinContext(
                    req_id=req.req_id,
                    requirement_text=req.requirement_text,
                    priority=req.priority,
                    explicitness=req.explicitness,
                    required_proficiency=req.required_proficiency,
                    employer_need_addressed=req.employer_need_addressed,
                    evidence_in_jd=req.evidence_in_jd,
                    expected_application=req.expected_application,
                    tool_checks=tool_checks,
                    candidates=candidates,
                )
            )
        return contexts

    def build_prompt(
        self,
        analysis: JobAnalysisResult,
        contexts: list[RequirementJoinContext],
        projects: list[ProjectFactBlock],
    ) -> tuple[str, str]:
        """Build (system_prompt, user_prompt) for Stage 4 LLM Call 2."""
        # Deduplicate repeated Evidence metadata across requirements to keep token usage low
        evidence_catalog: dict[str, dict[str, str]] = {}
        compact_reqs: list[dict[str, object]] = []
        for ctx in contexts:
            compact_cands: list[dict[str, str]] = []
            for cand in ctx.candidates:
                if cand.evidence_id not in evidence_catalog:
                    ev_entry = {
                        "evidence_strength": cand.evidence_strength,
                        "status": cand.status,
                        "cv_evidence_wording": cand.cv_evidence_wording,
                    }
                    if cand.boundaries_limitations:
                        ev_entry["boundaries_limitations"] = cand.boundaries_limitations
                    if cand.verification_needed:
                        ev_entry["verification_needed"] = cand.verification_needed
                    evidence_catalog[cand.evidence_id] = ev_entry

                edge_entry: dict[str, str] = {
                    "evidence_id": cand.evidence_id,
                    "capability_id": cand.capability_id,
                    "capability_name": cand.capability_name,
                    "relationship": cand.relationship,
                    "why_supports": cand.why_supports,
                }
                if cand.caution:
                    edge_entry["caution"] = cand.caution
                compact_cands.append(edge_entry)

            req_entry: dict[str, object] = {
                "req_id": ctx.req_id,
                "requirement_text": ctx.requirement_text,
                "priority": ctx.priority,
                "required_proficiency": ctx.required_proficiency,
                "candidates": compact_cands,
            }
            if ctx.employer_need_addressed:
                req_entry["employer_need_addressed"] = ctx.employer_need_addressed
            if ctx.expected_application:
                req_entry["expected_application"] = ctx.expected_application
            if ctx.tool_checks:
                req_entry["tool_checks"] = [t.model_dump() for t in ctx.tool_checks]
            compact_reqs.append(req_entry)

        payload = {
            "job_key": analysis.job_key,
            "target_sector": analysis.target_sector,
            "role_summary": analysis.role_summary,
            "evidence_catalog": evidence_catalog,
            "requirements_with_joined_evidence": compact_reqs,
            "selected_projects_ground_truth": [p.model_dump() for p in projects],
            "unresolved_cv_placeholders": self._ref.ground_truth.unresolved_placeholders,
        }
        user_prompt = (
            "Map each requirement (R01..Rn) strictly using the deterministic join context below "
            "(full evidence wording & boundaries are in `evidence_catalog` keyed by `evidence_id`).\n\n"
            + json.dumps(payload, separators=(",", ":"))
        )
        return STAGE4_SYSTEM_PROMPT, user_prompt

    def audit_output(
        self,
        llm_payload: LLMStage4Payload,
        contexts: list[RequirementJoinContext],
    ) -> tuple[bool, list[str]]:
        """Post-LLM deterministic guardrail check on cited IDs, unverified tools, and scope."""
        violations: list[str] = []
        context_by_req = {c.req_id: c for c in contexts}

        for mapping in llm_payload.mappings:
            ctx = context_by_req.get(mapping.req_id)
            if ctx is None:
                violations.append(f"Unknown req_id '{mapping.req_id}' returned by LLM.")
                continue

            allowed_candidates = [
                cand for cand in ctx.candidates if cand.relationship != "Not mapped"
            ]
            allowed_ev_ids = {cand.evidence_id for cand in allowed_candidates}
            allowed_cap_ids = {cand.capability_id for cand in allowed_candidates}
            unverified_tools = [
                t.tool_name
                for t in ctx.tool_checks
                if t.status == "UNVERIFIED_DO_NOT_CLAIM"
            ]

            if mapping.match_strength == "Gap":
                if mapping.evidence_ids:
                    violations.append(
                        f"{mapping.req_id}: match_strength='Gap' must have empty evidence_ids."
                    )
            else:
                if not mapping.evidence_ids:
                    violations.append(
                        f"{mapping.req_id}: match_strength='{mapping.match_strength}' must cite at least one Evidence ID from candidates (or be marked 'Gap')."
                    )
                if not mapping.capability_ids:
                    violations.append(
                        f"{mapping.req_id}: match_strength='{mapping.match_strength}' must cite at least one Capability ID from candidates."
                    )

            for eid in mapping.evidence_ids:
                if eid not in self._ref.evidences:
                    violations.append(f"{mapping.req_id}: non-existent Evidence ID '{eid}'.")
                elif eid not in allowed_ev_ids:
                    violations.append(
                        f"{mapping.req_id}: cited Evidence ID '{eid}' was not an allowed candidate in the deterministic join."
                    )

            for cid in mapping.capability_ids:
                if cid not in self._ref.capabilities:
                    violations.append(f"{mapping.req_id}: non-existent Capability ID '{cid}'.")
                elif allowed_cap_ids and cid not in allowed_cap_ids:
                    violations.append(
                        f"{mapping.req_id}: cited Capability ID '{cid}' was not an allowed candidate in the deterministic join."
                    )

            if mapping.match_strength == "Direct" and mapping.evidence_ids:
                cited_edges = [
                    cand
                    for cand in allowed_candidates
                    if cand.evidence_id in mapping.evidence_ids
                    and (
                        not mapping.capability_ids
                        or cand.capability_id in mapping.capability_ids
                    )
                ]
                if cited_edges and not any(c.relationship == "Direct" for c in cited_edges):
                    violations.append(
                        f"{mapping.req_id}: rated 'Direct' but cited Evidence-Capability edges "
                        f"({', '.join(mapping.evidence_ids)}) are not 'Direct' in the Evidence-Capability Map."
                    )

            dnc_text = " ".join(mapping.do_not_claim).lower()
            for tool in unverified_tools:
                pattern = re.compile(rf"(?<!\w){re.escape(tool.lower())}(?!\w)")
                if not pattern.search(dnc_text):
                    violations.append(
                        f"{mapping.req_id}: unverified tool '{tool}' must be listed in do_not_claim."
                    )

            if mapping.match_strength != "Gap":
                lower_claim = mapping.tailored_cv_evidence.lower()
                for tool in unverified_tools:
                    # Only flag if tool name appears as an affirmative claim outside explicit negation
                    pattern = re.compile(rf"(?<!\w){re.escape(tool.lower())}(?!\w)")
                    if pattern.search(lower_claim) and not any(
                        neg in lower_claim for neg in ("no direct", "gap", "not evidenced", "do not claim")
                    ):
                        violations.append(
                            f"{mapping.req_id}: unverified tool '{tool}' appears in tailored_cv_evidence."
                        )

                for pat, msg in _FORBIDDEN_COMPLETION_PATTERNS:
                    if pat.search(mapping.tailored_cv_evidence):
                        violations.append(f"{mapping.req_id}: {msg}")

        for pat, msg in _FORBIDDEN_COMPLETION_PATTERNS:
            if pat.search(llm_payload.overall_fit_summary):
                violations.append(f"overall_fit_summary: {msg}")

        return (len(violations) == 0), violations

    def render_markdown_report(
        self,
        analysis: JobAnalysisResult,
        score: Stage2Score | None,
        contexts: list[RequirementJoinContext],
        payload: LLMStage4Payload,
        audit_passed: bool,
        audit_violations: list[str],
        selected_projects: list[str] | None = None,
        global_do_not_claim: list[str] | None = None,
    ) -> str:
        """Render an actionable Markdown dossier combining Stages 2, 3, and 4."""
        display_projects = (
            selected_projects if selected_projects is not None else payload.selected_projects
        )
        display_global_dnc = (
            global_do_not_claim
            if global_do_not_claim is not None
            else payload.global_do_not_claim
        )
        lines: list[str] = [
            f"# Job Intelligence Dossier: {analysis.job_key}",
            "",
            f"- **Target Sector:** {analysis.target_sector}",
            f"- **Audit Status:** {'PASSED' if audit_passed else 'VIOLATIONS DETECTED'}",
        ]
        if score is not None:
            lines.extend(
                [
                    f"- **Stage 2 Score:** {score.final_score:.3f} (BGE Top-K: {score.bge_topk_score:.3f}, Skill Coverage: {score.skill_coverage_ratio:.2f})",
                    f"- **Matched Skills:** {', '.join(score.matched_skills) or 'None'}",
                    f"- **Unmatched JD Skills:** {', '.join(score.unmatched_skills) or 'None'}",
                ]
            )
        lines.extend(
            [
                "",
                "## Overall Fit Summary",
                payload.overall_fit_summary,
                "",
                f"**Selected Portfolio Projects:** {', '.join(display_projects) or 'None'}",
                "",
                "## Stage 3: Job Advert Analysis (Parts A–E)",
                analysis.parts_a_to_e_markdown,
                "",
                "## Stage 4: Evidence Mapping (R01..Rn ◄──► E001..E027)",
                "",
                "| Req | Match | Evidence IDs | Tailored CV Evidence | DO NOT CLAIM |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for m in payload.mappings:
            evs = ", ".join(m.evidence_ids) if m.evidence_ids else "—"
            dnc = "; ".join(m.do_not_claim) if m.do_not_claim else "—"
            cv_text = m.tailored_cv_evidence.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {m.req_id} | {m.match_strength} | {evs} | {cv_text} | {dnc} |")

        if display_global_dnc:
            lines.extend(["", "## Global DO NOT CLAIM Guardrails"])
            lines.extend(f"- {item}" for item in display_global_dnc)

        if self._ref.ground_truth.unresolved_placeholders:
            lines.extend(["", "## CV Ground-Truth Placeholders to Fill Before Submitting"])
            lines.append(
                "- " + ", ".join(self._ref.ground_truth.unresolved_placeholders)
            )

        if audit_violations:
            lines.extend(["", "## Post-LLM Audit Violations"])
            lines.extend(f"- {v}" for v in audit_violations)

        return "\n".join(lines) + "\n"

    def map_analysis(
        self,
        analysis: JobAnalysisResult,
        score: Stage2Score | None = None,
        force: bool = False,
    ) -> Stage4MappingResult:
        """Run deterministic join, LLM Call 2, and post-LLM audit for an analyzed job."""
        if not force:
            cached = self._store.get_mapping(analysis.job_key, analysis.jd_hash)
            if cached is not None:
                return cached

        if self._llm is None:
            raise RuntimeError("No LLM client configured for Stage 4 mapping.")

        contexts = self.build_join_contexts(analysis.requirements)
        projects = select_projects_for_sector(analysis.target_sector, self._ref)
        system_prompt, user_prompt = self.build_prompt(analysis, contexts, projects)

        llm_payload = self._llm.complete_json(system_prompt, user_prompt, LLMStage4Payload)
        audit_passed, audit_violations = self.audit_output(llm_payload, contexts)

        resolved_projects = llm_payload.selected_projects or [p.project_id for p in projects]
        resolved_global_dnc = list(llm_payload.global_do_not_claim) or [
            f"{p.project_id}: {p.scope_boundary_do_not_claim}"
            for p in projects
            if p.scope_boundary_do_not_claim
        ]

        markdown_report = self.render_markdown_report(
            analysis=analysis,
            score=score,
            contexts=contexts,
            payload=llm_payload,
            audit_passed=audit_passed,
            audit_violations=audit_violations,
            selected_projects=resolved_projects,
            global_do_not_claim=resolved_global_dnc,
        )

        result = Stage4MappingResult(
            job_key=analysis.job_key,
            jd_hash=analysis.jd_hash,
            model_name=self._llm.model_name,
            target_sector=analysis.target_sector,
            selected_projects=resolved_projects,
            overall_fit_summary=llm_payload.overall_fit_summary,
            mappings=llm_payload.mappings,
            global_do_not_claim=resolved_global_dnc,
            audit_passed=audit_passed,
            audit_violations=audit_violations,
            markdown_report=markdown_report,
            mapped_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )
        self._store.save_mapping(result)
        return result

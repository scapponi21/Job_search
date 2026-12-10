"""Load and validate the Excel Evidence DB and CV Ground-Truth Markdown."""

from __future__ import annotations

import re
from pathlib import Path

from openpyxl import load_workbook

from pipeline.schemas import (
    CapabilityRecord,
    EvidenceCapabilityEdge,
    EvidenceRecord,
    GroundTruthProfile,
    ProjectFactBlock,
    ReferenceBundle,
    SectorProjectMapping,
)

# Extra common aliases that correspond directly to entries in Section 3 / Evidence
_CANONICAL_ALIAS_EXPANSIONS: dict[str, set[str]] = {
    "duckdb": {"duckdb"},
    "polars": {"polars"},
    "pandas": {"pandas"},
    "apache parquet": {"apache parquet", "parquet"},
    "sqlite / sqlalchemy": {"sqlite", "sqlalchemy"},
    "pydantic v2": {"pydantic", "pydantic v2"},
    "async httpx / tenacity": {"httpx", "tenacity"},
    "prefect": {"prefect"},
    "apache airflow": {"airflow", "apache airflow"},
    "scikit-learn": {"scikit-learn", "sklearn"},
    "xgboost": {"xgboost"},
    "lightgbm": {"lightgbm"},
    "dowhy": {"dowhy"},
    "econml": {"econml", "drlearner"},
    "shap": {"shap"},
    "optuna": {"optuna"},
    "statsmodels": {"statsmodels"},
    "pymc": {"pymc"},
    "pytorch": {"pytorch", "torch"},
    "tensorflow": {"tensorflow"},
    "hugging face transformers": {"hugging face", "huggingface", "transformers"},
    "qwen2-vl / qwen2.5": {"qwen2-vl", "qwen2.5", "qwen"},
    "bge embeddings": {"bge", "bge embeddings"},
    "umap & hdbscan": {"umap", "hdbscan"},
    "mlflow": {"mlflow"},
    "fastapi & apscheduler": {"fastapi", "apscheduler"},
    "pytest": {"pytest"},
    "git / github": {"git", "github"},
    "streamlit": {"streamlit"},
    "react": {"react", "vite"},
    "plotly & pydeck": {"plotly", "pydeck"},
    "matplotlib & seaborn": {"matplotlib", "seaborn"},
    "python": {"python"},
    "sql": {"sql"},
}

# Skills explicitly noted in CV Ground-Truth.md as unverified/excluded from claims
_UNVERIFIED_TOOL_MARKERS = {"r", "matlab", "tableau", "power bi", "hadoop"}

# Tokens in Evidence.Tools that are descriptive notes rather than concrete tools
_NON_TOOL_PHRASES = {
    "not specified",
    "research code",
    "ml research tools",
    "custom equipment",
    "python",
}


def _clean_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _split_semicolon_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def _normalize_skill_aliases(raw_skill: str) -> set[str]:
    """Expand a bullet item from CV Ground-Truth Section 3 into lowercase aliases."""
    lower = raw_skill.lower().strip()
    aliases: set[str] = set()
    for trigger, expanded in _CANONICAL_ALIAS_EXPANSIONS.items():
        if trigger in lower:
            aliases.update(expanded)

    # Strip parenthetical notes like "(out-of-core / disk-spilling)"
    no_parens = re.sub(r"\([^)]*\)", "", lower).strip()
    if no_parens:
        aliases.add(no_parens)
        for part in re.split(r"[/,&]+", no_parens):
            cleaned = part.strip()
            if cleaned and len(cleaned) >= 2:
                aliases.add(cleaned)
    return aliases


def load_evidence_workbook(
    xlsx_path: Path,
) -> tuple[dict[str, EvidenceRecord], dict[str, CapabilityRecord], list[EvidenceCapabilityEdge]]:
    """Load Evidence, Capability Library, and Evidence-Capability Map sheets."""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Evidence workbook not found: {xlsx_path}")

    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        evidences: dict[str, EvidenceRecord] = {}
        ev_sheet = wb["Evidence"]
        for row in ev_sheet.iter_rows(min_row=2, values_only=True):
            ev_id = _clean_cell(row[0])
            if not ev_id:
                continue
            evidences[ev_id] = EvidenceRecord(
                evidence_id=ev_id,
                experience_or_project=_clean_cell(row[1]),
                context=_clean_cell(row[2]),
                problem_addressed=_clean_cell(row[3]),
                actions_performed=_clean_cell(row[4]),
                methods_techniques=_clean_cell(row[5]),
                tools_technologies=_clean_cell(row[6]),
                outputs=_clean_cell(row[7]),
                status=_clean_cell(row[8]),
                demonstrated_capabilities=_clean_cell(row[9]),
                related_concepts=_clean_cell(row[10]),
                evidence_strength=_clean_cell(row[11]),
                boundaries_limitations=_clean_cell(row[12]),
                cv_evidence_wording=_clean_cell(row[13]),
                verification_needed=_clean_cell(row[14]),
            )

        capabilities: dict[str, CapabilityRecord] = {}
        cap_sheet = wb["Capability Library"]
        for row in cap_sheet.iter_rows(min_row=2, values_only=True):
            cap_id = _clean_cell(row[0])
            if not cap_id:
                continue
            capabilities[cap_id] = CapabilityRecord(
                capability_id=cap_id,
                capability=_clean_cell(row[1]),
                definition=_clean_cell(row[2]),
                evidence_ids=_split_semicolon_list(_clean_cell(row[3])),
                related_terms=_clean_cell(row[4]),
                claim_boundary=_clean_cell(row[5]),
            )

        edges: list[EvidenceCapabilityEdge] = []
        map_sheet = wb["Evidence-Capability Map"]
        for row in map_sheet.iter_rows(min_row=2, values_only=True):
            ev_id = _clean_cell(row[0])
            cap_id = _clean_cell(row[1])
            if not ev_id or not cap_id:
                continue
            rel = _clean_cell(row[2])
            if rel not in {"Direct", "Analogous", "Transferable", "Not mapped"}:
                raise ValueError(f"Unexpected relationship '{rel}' for {ev_id}->{cap_id}")
            if ev_id not in evidences:
                raise ValueError(f"Map references unknown Evidence ID '{ev_id}'")
            if cap_id not in capabilities:
                raise ValueError(f"Map references unknown Capability ID '{cap_id}'")
            edges.append(
                EvidenceCapabilityEdge(
                    evidence_id=ev_id,
                    capability_id=cap_id,
                    relationship=rel,  # type: ignore[arg-type]
                    why_supports=_clean_cell(row[3]),
                    caution=_clean_cell(row[4]),
                )
            )
    finally:
        wb.close()

    return evidences, capabilities, edges


def _extract_section(markdown: str, heading_prefix: str) -> str:
    """Slice a level-2 markdown section from CV Ground-Truth.md."""
    pattern = re.compile(
        rf"^##\s+\*\*{re.escape(heading_prefix)}.*$",
        re.MULTILINE,
    )
    match = pattern.search(markdown)
    if not match:
        return ""
    start = match.end()
    next_h2 = re.search(r"^##\s+\*\*\d+", markdown[start:], re.MULTILINE)
    end = start + next_h2.start() if next_h2 else len(markdown)
    return markdown[start:end]


def _parse_technical_skills(section_text: str) -> tuple[list[str], set[str]]:
    raw_skills: list[str] = []
    aliases: set[str] = set()
    for line in section_text.splitlines():
        m = re.match(r"^\s{2,}\*\s+(.+?)\s*$", line)
        if not m:
            continue
        skill = m.group(1).strip()
        raw_skills.append(skill)
        aliases.update(_normalize_skill_aliases(skill))
    return raw_skills, aliases


def _parse_sector_table(section_text: str) -> list[SectorProjectMapping]:
    mappings: list[SectorProjectMapping] = []
    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or ":----" in stripped or "Target Sector" in stripped:
            continue
        cells = [c.strip().replace("\\_", "_") for c in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        sector = re.sub(r"\*\*", "", cells[0]).strip()
        primary = [p.strip() for p in cells[1].split(",") if p.strip()]
        secondary = [s.strip() for s in cells[2].split(",") if s.strip()]
        mappings.append(
            SectorProjectMapping(
                target_sector=sector,
                primary_projects=primary,
                secondary_projects=secondary,
            )
        )
    return mappings


def _parse_projects(section_text: str) -> dict[str, ProjectFactBlock]:
    projects: dict[str, ProjectFactBlock] = {}
    heading_re = re.compile(
        r"^###\s+\*\*Project\s+\d+:\s+([A-Za-z0-9_\\]+)\s+—\s+(.+?)\*\*\s*$",
        re.MULTILINE,
    )
    matches = list(heading_re.finditer(section_text))
    for idx, match in enumerate(matches):
        project_id = match.group(1).replace("\\_", "_").strip()
        title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(section_text)
        block = section_text[start:end]

        aim = ""
        methods: list[str] = []
        outcomes: list[str] = []
        scope_boundary = ""
        mode = ""

        for raw_line in block.splitlines():
            line = raw_line.strip().replace("\\_", "_")
            if not line:
                continue
            if line.startswith("* **Aim:**"):
                aim = line.replace("* **Aim:**", "").strip()
                mode = "aim"
            elif line.startswith("* **Verified Architecture & Methods:**"):
                mode = "methods"
            elif line.startswith("* **Verified Outcomes & Metrics"):
                mode = "outcomes"
            elif line.startswith("* **Scope Boundary (DO NOT CLAIM):**"):
                scope_boundary = line.replace("* **Scope Boundary (DO NOT CLAIM):**", "").strip()
                mode = "boundary"
            elif line.startswith("* ") and mode in {"methods", "outcomes"}:
                item = line[2:].strip()
                if mode == "methods":
                    methods.append(item)
                else:
                    outcomes.append(item)

        projects[project_id] = ProjectFactBlock(
            project_id=project_id,
            title=title,
            aim=aim,
            architecture_and_methods=methods,
            verified_outcomes=outcomes,
            scope_boundary_do_not_claim=scope_boundary,
        )
    return projects


def load_ground_truth_md(md_path: Path) -> GroundTruthProfile:
    """Parse CV Ground-Truth.md into verified skills, projects, and placeholders."""
    if not md_path.exists():
        raise FileNotFoundError(f"CV Ground-Truth Markdown not found: {md_path}")

    content = md_path.read_text(encoding="utf-8")
    sec3 = _extract_section(content, "3\\.")
    sec5 = _extract_section(content, "5\\.")
    sec6 = _extract_section(content, "6\\.")

    raw_skills, aliases = _parse_technical_skills(sec3)
    sector_map = _parse_sector_table(sec5)
    projects = _parse_projects(sec6)

    placeholders = sorted(
        {
            m.group(0).replace("\\[", "[").replace("\\]", "]")
            for m in re.finditer(r"\\?\[(?:X|Start Date|University Name|MSc / BSc Degree|Dates|2019[^\]]*)\\?\]", content)
        }
    )

    return GroundTruthProfile(
        verified_skills_raw=raw_skills,
        verified_skill_aliases=aliases,
        sector_project_map=sector_map,
        projects=projects,
        unresolved_placeholders=placeholders,
    )


def _extract_evidence_tool_aliases(evidences: dict[str, EvidenceRecord]) -> set[str]:
    aliases: set[str] = set()
    for ev in evidences.values():
        for token in _split_semicolon_list(ev.tools_technologies):
            lower = token.lower().strip()
            if (
                not lower
                or "not specified" in lower
                or "not recorded" in lower
                or "to confirm" in lower
                or "need confirmation" in lower
                or "per component" in lower
                or lower in _NON_TOOL_PHRASES
            ):
                continue
            # Keep short concrete tool names (e.g., gliner, sentence transformers, gpt-2, github)
            if len(lower) <= 32 and "(" not in lower:
                aliases.add(lower)
    return aliases


def load_reference_bundle(xlsx_path: Path, md_path: Path) -> ReferenceBundle:
    """Load both reference files and compute unified verified tool aliases."""
    evidences, capabilities, edges = load_evidence_workbook(xlsx_path)
    ground_truth = load_ground_truth_md(md_path)
    ev_aliases = _extract_evidence_tool_aliases(evidences)

    all_aliases = (ground_truth.verified_skill_aliases | ev_aliases) - _UNVERIFIED_TOOL_MARKERS
    return ReferenceBundle(
        evidences=evidences,
        capabilities=capabilities,
        edges=edges,
        ground_truth=ground_truth,
        all_claimable_skill_aliases=all_aliases,
    )

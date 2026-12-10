"""Tests for loading Professional_Evidence_Database_Initial.xlsx and CV Ground-Truth.md."""

from __future__ import annotations

from pathlib import Path

from pipeline.reference_loader import load_reference_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
XLSX_PATH = REPO_ROOT / "reference_data" / "Professional_Evidence_Database_Initial.xlsx"
MD_PATH = REPO_ROOT / "reference_data" / "CV Ground-Truth.md"


def test_load_reference_bundle_counts_and_integrity() -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)

    assert len(bundle.evidences) == 27
    assert "E001" in bundle.evidences
    assert "E027" in bundle.evidences

    assert len(bundle.capabilities) == 25
    assert "C001" in bundle.capabilities
    assert "C025" in bundle.capabilities

    assert len(bundle.edges) == 33
    assert any(edge.relationship == "Not mapped" for edge in bundle.edges)

    # Verified skills include core Python/ML tools and exclude unverified wish-list items
    assert "python" in bundle.all_claimable_skill_aliases
    assert "duckdb" in bundle.all_claimable_skill_aliases
    assert "dowhy" in bundle.all_claimable_skill_aliases
    assert "gliner" in bundle.all_claimable_skill_aliases
    for unverified in ("r", "matlab", "tableau", "power bi", "hadoop"):
        assert unverified not in bundle.all_claimable_skill_aliases


def test_ground_truth_projects_and_scope_boundaries() -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)
    gt = bundle.ground_truth

    assert len(gt.sector_project_map) == 5
    assert set(gt.projects.keys()) == {
        "AmazonFashion",
        "IBM_AML_FraudDetection",
        "FInance_Forecast",
        "CHURN_Causal",
        "EnergyPrediction",
    }

    assert "Station 4" in gt.projects["AmazonFashion"].scope_boundary_do_not_claim
    assert "GraphSAGE" in gt.projects["IBM_AML_FraudDetection"].scope_boundary_do_not_claim
    assert len(gt.unresolved_placeholders) >= 3

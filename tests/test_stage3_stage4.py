"""Offline tests for Stages 3–4 caching, deterministic joins, and post-LLM auditor."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

import httpx
import pytest
from pydantic import BaseModel

from pipeline.config import get_pipeline_settings
from pipeline.llm_client import HttpLLMClient
from pipeline.reference_loader import load_reference_bundle
from pipeline.schemas import (
    JobAnalysisResult,
    JobRow,
    LLMStage4Payload,
    MappedRequirementOutput,
    RequirementItem,
    Stage2Score,
)
from pipeline.stage3_analyzer import Stage3Analyzer, _LLMStage3Payload
from pipeline.stage4_mapper import Stage4Mapper
from pipeline.store import PipelineStore
from tests.test_stage2_scorer import _KeywordBagEmbedder

T = TypeVar("T", bound=BaseModel)

REPO_ROOT = Path(__file__).resolve().parents[1]
XLSX_PATH = REPO_ROOT / "reference_data" / "Professional_Evidence_Database_Initial.xlsx"
MD_PATH = REPO_ROOT / "reference_data" / "CV Ground-Truth.md"


class _FakeLLMClient:
    """Mock LLM client returning canned structured responses and counting calls."""

    def __init__(self, stage4_payload: LLMStage4Payload | None = None) -> None:
        self.model_name = "mock-llm"
        self.calls: list[str] = []
        self._stage4_payload = stage4_payload

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        self.calls.append(response_model.__name__)
        if response_model is _LLMStage3Payload:
            return response_model.model_validate(
                {
                    "target_sector": "Product, SaaS, Telecom & Causal DS",
                    "role_summary": "Lead causal experimentation and out-of-core Python analytics.",
                    "parts_a_to_c_markdown": "## PART A\nCausal DS role\n## PART B\nDoWhy/EconML\n## PART C\nHigh autonomy",
                    "requirements": [
                        {
                            "req_id": "R01",
                            "requirement_text": "Estimate causal treatment effects using DoWhy or EconML.",
                            "category": "Methodological",
                            "employer_need_addressed": "Measure intervention impact",
                            "evidence_in_jd": "working with DoWhy, EconML",
                            "explicitness": "Explicit",
                            "priority": "Essential",
                            "required_proficiency": "Independent design",
                            "expected_application": "Design uplift/treatment pipelines",
                            "confidence": "High",
                            "explicit_tools": ["DoWhy", "EconML"],
                        },
                        {
                            "req_id": "R02",
                            "requirement_text": "Build Tableau executive dashboards.",
                            "category": "Technical",
                            "employer_need_addressed": "Stakeholder reporting",
                            "evidence_in_jd": "and Tableau",
                            "explicitness": "Explicit",
                            "priority": "Desirable",
                            "required_proficiency": "Working knowledge",
                            "expected_application": "Publish dashboards",
                            "confidence": "High",
                            "explicit_tools": ["Tableau"],
                        },
                    ],
                    "part_e_and_conclusions_markdown": "## PART E\nUnclear scale.\n\n### Key Conclusions\nFocus on causal ML.",
                }
            )

        assert self._stage4_payload is not None
        return response_model.model_validate(self._stage4_payload.model_dump())


def _sample_job() -> JobRow:
    desc = "Senior Causal Data Scientist working with DoWhy, EconML, Python, and Tableau."
    return JobRow(
        job_key="linkedin:999",
        source="linkedin",
        url="https://www.linkedin.com/jobs/view/999/",
        title="Senior Causal Data Scientist",
        company="Example Ltd",
        location="London",
        description_text=desc,
        word_count=len(desc.split()),
        captured_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
        jd_hash="hash-999",
    )


def test_stage3_caches_by_job_key_and_jd_hash(tmp_path: Path) -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)
    store = PipelineStore(tmp_path / "pipeline.duckdb")
    llm = _FakeLLMClient()
    analyzer = Stage3Analyzer(store=store, reference=bundle, llm_client=llm)

    job = _sample_job()
    first = analyzer.analyze_job(job)
    second = analyzer.analyze_job(job)

    assert first.job_key == second.job_key
    assert len(first.requirements) == 2
    assert "## PART D — Requirement Prioritisation" in first.parts_a_to_e_markdown
    assert "| R01 |" in first.parts_a_to_e_markdown
    assert len(llm.calls) == 1  # second call served from DuckDB cache
    store.close()


def test_stage4_deterministic_join_and_guardrail_auditor(tmp_path: Path) -> None:
    bundle = load_reference_bundle(XLSX_PATH, MD_PATH)
    store = PipelineStore(tmp_path / "pipeline.duckdb")
    embedder = _KeywordBagEmbedder()

    analysis = JobAnalysisResult(
        job_key="linkedin:999",
        jd_hash="hash-999",
        target_sector="Product, SaaS, Telecom & Causal DS",
        role_summary="Causal experimentation role.",
        parts_a_to_e_markdown="Parts A-E",
        requirements=[
            RequirementItem(
                req_id="R01",
                requirement_text="Causal treatment-effect estimation with DoWhy and EconML DRLearner.",
                category="Methodological",
                priority="Essential",
                required_proficiency="Independent design",
                explicit_tools=["DoWhy", "EconML"],
            ),
            RequirementItem(
                req_id="R02",
                requirement_text="Build BI dashboards in Tableau.",
                category="Technical",
                priority="Desirable",
                required_proficiency="Working knowledge",
                explicit_tools=["Tableau"],
            ),
        ],
    )

    clean_payload = LLMStage4Payload(
        overall_fit_summary="Strong causal inference alignment via CHURN_Causal.",
        selected_projects=["CHURN_Causal"],
        mappings=[
            MappedRequirementOutput(
                req_id="R01",
                match_strength="Direct",
                evidence_ids=["E021"],
                capability_ids=["C020"],
                tailored_cv_evidence="Estimated ATE/CATE in churn prototypes using DoWhy and EconML DRLearner.",
                rationale="Direct causal prototype match.",
                do_not_claim=["Do not claim real-world intervention impact without deployment."],
            ),
            MappedRequirementOutput(
                req_id="R02",
                match_strength="Gap",
                evidence_ids=[],
                capability_ids=[],
                tailored_cv_evidence="No verified Tableau experience; dashboarding evidenced with Streamlit/Plotly.",
                rationale="Tableau is unverified in Ground Truth.",
                do_not_claim=["Tableau"],
            ),
        ],
        global_do_not_claim=["Do not claim Tableau proficiency."],
    )
    mapper = Stage4Mapper(
        store=store,
        reference=bundle,
        embedder=embedder,
        llm_client=_FakeLLMClient(stage4_payload=clean_payload),
    )
    contexts = mapper.build_join_contexts(analysis.requirements, top_caps_per_req=4)
    assert contexts[0].tool_checks[0].status == "VERIFIED"
    assert contexts[1].tool_checks[0].status == "UNVERIFIED_DO_NOT_CLAIM"
    assert any(c.evidence_id == "E021" for c in contexts[0].candidates)

    res_clean = mapper.map_analysis(analysis)
    assert res_clean.audit_passed is True
    assert res_clean.audit_violations == []
    assert "E021" in res_clean.markdown_report

    bad_payload = LLMStage4Payload(
        overall_fit_summary="Built GraphSAGE production risk models.",
        selected_projects=["CHURN_Causal"],
        mappings=[
            MappedRequirementOutput(
                req_id="R01",
                match_strength="Direct",
                evidence_ids=["E999"],
                capability_ids=["C020"],
                tailored_cv_evidence="Used DoWhy and GraphSAGE.",
                rationale="Bad claim.",
                do_not_claim=[],
            ),
            MappedRequirementOutput(
                req_id="R02",
                match_strength="Analogous",
                evidence_ids=[],
                capability_ids=[],
                tailored_cv_evidence="Delivered executive dashboards in Tableau.",
                rationale="Bad tool claim.",
                do_not_claim=[],
            ),
        ],
        global_do_not_claim=[],
    )
    bad_mapper = Stage4Mapper(
        store=store,
        reference=bundle,
        embedder=embedder,
        llm_client=_FakeLLMClient(stage4_payload=bad_payload),
    )
    res_bad = bad_mapper.map_analysis(analysis, force=True)
    assert res_bad.audit_passed is False
    joined_violations = "\n".join(res_bad.audit_violations)
    assert "E999" in joined_violations
    assert "GraphSAGE" in joined_violations
    assert "Tableau" in joined_violations
    store.close()


def test_http_llm_client_fails_fast_on_401_and_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_post(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        return httpx.Response(401, request=req)

    monkeypatch.setattr(httpx, "post", fake_post)
    client = HttpLLMClient(provider="openai", model_name="gpt-4o-mini", api_key="bad-key", max_retries=2)
    with pytest.raises(RuntimeError, match="LLM HTTP 401 from openai"):
        client.complete_json("sys", "usr", _LLMStage3Payload)
    assert calls == 1  # must not retry 401 Unauthorized

    placeholder_client = HttpLLMClient(provider="openai", model_name="gpt-4o-mini", api_key="...")
    with pytest.raises(ValueError, match="Valid API key required"):
        placeholder_client.complete_json("sys", "usr", _LLMStage3Payload)

    ollama_client = HttpLLMClient(provider="ollama", model_name="qwen2.5:7b", api_key="...")
    assert ollama_client.api_key == ""


def test_config_falls_back_to_provider_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JOB_SEARCH_LLM_API_KEY", raising=False)
    monkeypatch.setenv("JOB_SEARCH_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-123")
    settings = get_pipeline_settings()
    assert settings.llm_provider == "gemini"
    assert settings.llm_api_key == "gem-test-123"


def test_http_llm_client_retries_with_validation_feedback_and_ollama_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    recorded_bodies: list[dict] = []  # type: ignore[type-arg]
    recorded_urls: list[str] = []

    def fake_post(url: str, **kwargs):  # type: ignore[no-untyped-def]
        recorded_urls.append(url)
        body = kwargs["json"]
        recorded_bodies.append(body)
        req = httpx.Request("POST", url)
        # First call: simulate Ollama rejecting complex schema format (400),
        # second call: fallback format="json" returns missing part_e_and_conclusions_markdown,
        # third call: corrective retry returns complete valid JSON wrapped in prose + fences.
        if len(recorded_bodies) == 1:
            return httpx.Response(400, request=req)
        if len(recorded_bodies) == 2:
            incomplete = {
                "target_sector": "Other",
                "role_summary": "Summary",
                "parts_a_to_c_markdown": "Parts A-C",
                "requirements": [
                    {
                        "req_id": "R01",
                        "requirement_text": "Python programming",
                        "category": "Technical",
                        "priority": "Essential",
                    }
                ],
            }
            return httpx.Response(200, request=req, json={"message": {"content": json.dumps(incomplete)}})
        complete = {
            "target_sector": "Other",
            "role_summary": "Summary",
            "parts_a_to_c_markdown": "Parts A-C",
            "part_e_and_conclusions_markdown": "Part E and conclusions",
            "requirements": [
                {
                    "req_id": "R01",
                    "requirement_text": "Python programming",
                    "category": "Technical",
                    "priority": "Essential",
                }
            ],
        }
        wrapped = f"Here is the corrected JSON:\n```json\n{json.dumps(complete)}\n```"
        return httpx.Response(200, request=req, json={"message": {"content": wrapped}})

    monkeypatch.setattr(httpx, "post", fake_post)
    client = HttpLLMClient(
        provider="ollama",
        model_name="qwen2.5:7b-instruct",
        api_key="",
        base_url="http://127.0.0.1:11434/v1",
        max_retries=2,
    )
    payload = client.complete_json("sys", "usr", _LLMStage3Payload)
    assert payload.part_e_and_conclusions_markdown == "Part E and conclusions"
    assert all(u == "http://127.0.0.1:11434/api/chat" for u in recorded_urls)
    assert isinstance(recorded_bodies[0]["format"], dict)
    assert recorded_bodies[0]["options"]["num_ctx"] == 16384
    assert recorded_bodies[1]["format"] == "json"
    # Third request includes corrective validation error feedback
    assert len(recorded_bodies[2]["messages"]) == 4
    assert "part_e_and_conclusions_markdown" in recorded_bodies[2]["messages"][3]["content"]


def test_stage3_payload_normalizes_part_e_alias() -> None:
    payload = _LLMStage3Payload.model_validate(
        {
            "target_sector": "Other",
            "role_summary": "Summary",
            "parts_a_to_c_markdown": "Parts A-C",
            "part_e_markdown": "Part E via alias",
            "requirements": [
                {
                    "req_id": "R01",
                    "requirement_text": "Python programming",
                    "category": "Technical",
                    "priority": "Essential",
                }
            ],
        }
    )
    assert payload.part_e_and_conclusions_markdown == "Part E via alias"


def test_config_and_cli_override_llm_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pipeline.cli import _make_llm_client, main as cli_main

    monkeypatch.setenv("JOB_SEARCH_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("JOB_SEARCH_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("JOB_SEARCH_LLM_MODEL", "qwen2.5:7b-instruct")
    monkeypatch.setenv("JOB_SEARCH_LLM_TEMPERATURE", "0.25")
    monkeypatch.setenv("JOB_SEARCH_LLM_NUM_CTX", "24576")
    monkeypatch.setenv("JOB_SEARCH_LLM_NUM_PREDICT", "4096")
    monkeypatch.setenv("JOB_SEARCH_LLM_TIMEOUT_SECONDS", "240")

    settings = get_pipeline_settings()
    assert settings.llm_temperature == 0.25
    assert settings.llm_num_ctx == 24576
    assert settings.llm_num_predict == 4096
    assert settings.llm_timeout_seconds == 240.0

    client = _make_llm_client(settings, dry_run=False)
    assert client is not None
    assert client.temperature == 0.25
    assert client.num_ctx == 24576
    assert client.num_predict == 4096
    assert client.timeout_seconds == 240.0

    # Verify CLI flags override environment defaults and reach _make_llm_client
    captured: dict[str, object] = {}
    sample_job = _sample_job()
    sample_score = Stage2Score(
        job_key=sample_job.job_key,
        jd_hash=sample_job.jd_hash,
        title=sample_job.title,
        company=sample_job.company,
        gate_status="PASS",
        final_score=0.9,
        scored_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )

    def fake_make_llm_client(cfg, dry_run: bool):  # type: ignore[no-untyped-def]
        captured["temperature"] = cfg.llm_temperature
        captured["num_ctx"] = cfg.llm_num_ctx
        captured["num_predict"] = cfg.llm_num_predict
        captured["timeout"] = cfg.llm_timeout_seconds
        return None

    monkeypatch.setattr("pipeline.cli._make_llm_client", fake_make_llm_client)
    monkeypatch.setattr("pipeline.cli.run_stage2", lambda *a, **kw: [sample_score])
    monkeypatch.setattr("pipeline.cli.load_jobs_from_parquet", lambda *a, **kw: [sample_job])

    rc = cli_main(
        [
            "analyze",
            "--dry-run",
            "--top",
            "3",
            "--temperature",
            "0.15",
            "--num-ctx",
            "32768",
            "--num-predict",
            "2048",
            "--timeout",
            "90",
        ]
    )
    assert rc == 0
    assert captured == {
        "temperature": 0.15,
        "num_ctx": 32768,
        "num_predict": 2048,
        "timeout": 90.0,
    }


def test_gemini_filters_thought_parts_and_retries_429(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import time

    sleeps: list[float] = []
    calls = 0

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def fake_post(url: str, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        assert "key=" not in url
        assert kwargs["headers"]["x-goog-api-key"] == "gem-test-key"
        req = httpx.Request("POST", url)
        if calls == 1:
            return httpx.Response(429, request=req, headers={"Retry-After": "12"})
        if calls == 2:
            return httpx.Response(503, request=req)
        complete = {
            "target_sector": "Other",
            "role_summary": "Summary",
            "parts_a_to_c_markdown": "Parts A-C",
            "part_e_and_conclusions_markdown": "Part E and conclusions",
            "requirements": [
                {
                    "req_id": "R01",
                    "requirement_text": "Python programming",
                    "category": "Technical",
                    "priority": "Essential",
                }
            ],
        }
        return httpx.Response(
            200,
            request=req,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Internal reasoning before JSON"},
                                {"thought": False, "text": json.dumps(complete)},
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(httpx, "post", fake_post)

    client = HttpLLMClient(
        provider="gemini",
        model_name="gemini-3.8-flash",
        api_key="gem-test-key",
        max_retries=2,
    )
    payload = client.complete_json("sys", "usr", _LLMStage3Payload)
    assert payload.part_e_and_conclusions_markdown == "Part E and conclusions"
    assert calls == 3
    assert sleeps == [12.0, 10.0]

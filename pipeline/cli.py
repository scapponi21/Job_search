"""CLI entrypoint for Stages 2–4 of the JOB_Search pipeline."""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import replace
from pathlib import Path

from pipeline.config import PipelineSettings, get_pipeline_settings
from pipeline.embedder import FastEmbedBGE
from pipeline.llm_client import HttpLLMClient
from pipeline.reference_loader import load_reference_bundle
from pipeline.schemas import JobRow, Stage2Score
from pipeline.stage2_biencoder import BiEncoderStage2Scorer
from pipeline.stage2_scorer import Stage2Scorer
from pipeline.stage3_analyzer import Stage3Analyzer
from pipeline.stage4_mapper import Stage4Mapper, select_projects_for_sector
from pipeline.store import PipelineStore, load_jobs_from_parquet


def _safe_filename(job_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", job_key).strip("_")[:100]


def _make_llm_client(settings: PipelineSettings, dry_run: bool) -> HttpLLMClient | None:
    if dry_run:
        return None
    return HttpLLMClient(
        provider=settings.llm_provider,
        model_name=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        num_ctx=settings.llm_num_ctx,
        num_predict=settings.llm_num_predict,
        min_interval_seconds=settings.llm_min_interval_seconds,
    )


def run_stage2(
    settings: PipelineSettings,
    store: PipelineStore,
    force: bool = False,
    scorer_mode: str = "rules",
) -> list[Stage2Score]:
    """Score all new or changed jobs from data/jobs.parquet."""
    ref = load_reference_bundle(settings.evidence_xlsx_path, settings.ground_truth_md_path)
    jobs = load_jobs_from_parquet(settings.jobs_parquet_path)
    if not jobs:
        print(f"No jobs found in {settings.jobs_parquet_path}")
        return []

    existing_hashes = {} if force else store.get_scored_hashes()
    to_score = [j for j in jobs if existing_hashes.get(j.job_key) != j.jd_hash]

    if to_score:
        t0 = time.perf_counter()
        embedder = FastEmbedBGE(model_name=settings.bge_model)
        if scorer_mode == "biencoder":
            scorer: Stage2Scorer | BiEncoderStage2Scorer = BiEncoderStage2Scorer(
                reference=ref,
                embedder=embedder,
                min_word_count=settings.min_word_count,
            )
        else:
            scorer = Stage2Scorer(
                reference=ref,
                embedder=embedder,
                min_word_count=settings.min_word_count,
                chunk_words=settings.chunk_words,
                chunk_overlap=settings.chunk_overlap,
            )
        new_scores = scorer.score_batch(to_score)
        for s in new_scores:
            store.save_score(s)
        elapsed = time.perf_counter() - t0
        print(f"Scored {len(new_scores)} job(s) locally ({scorer_mode}) in {elapsed:.2f}s.")
    else:
        print("All jobs in Parquet are already scored for their current content.")

    return store.list_scores(limit=500)


def _select_target_jobs(
    jobs: list[JobRow],
    scores: list[Stage2Score],
    top: int,
    job_key: str | None,
) -> list[tuple[JobRow, Stage2Score]]:
    job_by_key = {j.job_key: j for j in jobs}
    if job_key:
        score_map = {s.job_key: s for s in scores}
        if job_key not in job_by_key or job_key not in score_map:
            raise SystemExit(f"Job key not found or not scored: {job_key}")
        return [(job_by_key[job_key], score_map[job_key])]

    passing = [s for s in scores if s.gate_status == "PASS"][:top]
    return [(job_by_key[s.job_key], s) for s in passing if s.job_key in job_by_key]


def _print_scores(scores: list[Stage2Score]) -> None:
    print(f"\n{'Score':>6}  {'Gate':<15}  {'Cov':>5}  {'Matched / Unmatched':<36}  Title (Company)")
    print("-" * 110)
    for s in scores:
        matched_str = ", ".join(s.matched_skills[:4]) or "-"
        unmatched_str = ", ".join(s.unmatched_skills[:4]) or "-"
        skills_col = f"+[{matched_str}] / -[{unmatched_str}]"
        if len(skills_col) > 36:
            skills_col = skills_col[:33] + "..."
        label = f"{s.title} ({s.company})" if s.company else s.title
        print(
            f"{s.final_score:6.3f}  {s.gate_status:<15}  {s.skill_coverage_ratio:5.2f}  "
            f"{skills_col:<36}  {label}"
        )
        if s.gate_reasons:
            print(f"        Gate reason: {'; '.join(s.gate_reasons)}")
        elif s.top_capabilities:
            print(f"        Top cap: {s.top_capabilities[0]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pipeline.cli",
        description="JOB_Search Stages 2–4 Local Scoring & Evidence Mapping Pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("score", "analyze", "map", "run"):
        p = sub.add_parser(cmd)
        p.add_argument("--top", type=int, default=5, help="Top-N passing jobs for Stages 3–4")
        p.add_argument("--job-key", type=str, default=None, help="Target a specific job_key")
        p.add_argument("--force", action="store_true", help="Recompute even if cached")
        p.add_argument(
            "--scorer",
            choices=("rules", "biencoder"),
            default="rules",
            help="Stage 2 scoring strategy: 'rules' (regex+BGE) or 'biencoder' (pure BGE)",
        )
        if cmd in {"analyze", "map", "run"}:
            p.add_argument(
                "--dry-run",
                action="store_true",
                help="Dump exact prompts/join context to data/reports/prompts without calling an LLM",
            )
            p.add_argument(
                "--temperature",
                type=float,
                default=None,
                help="Override LLM sampling temperature (default: JOB_SEARCH_LLM_TEMPERATURE or 0.1)",
            )
            p.add_argument(
                "--num-ctx",
                type=int,
                default=None,
                help="Override Ollama context window tokens (default: JOB_SEARCH_LLM_NUM_CTX or 16384)",
            )
            p.add_argument(
                "--num-predict",
                type=int,
                default=None,
                help="Override Ollama max generated tokens (default: JOB_SEARCH_LLM_NUM_PREDICT or unlimited)",
            )
            p.add_argument(
                "--timeout",
                type=float,
                default=None,
                help="Override LLM HTTP request timeout in seconds (default: JOB_SEARCH_LLM_TIMEOUT_SECONDS or 180.0)",
            )

    args = parser.parse_args(argv)
    settings = get_pipeline_settings()
    cli_overrides: dict[str, object] = {}
    if getattr(args, "temperature", None) is not None:
        if args.temperature < 0.0:
            parser.error("--temperature must be >= 0.0")
        cli_overrides["llm_temperature"] = args.temperature
    if getattr(args, "num_ctx", None) is not None:
        if args.num_ctx <= 0:
            parser.error("--num-ctx must be > 0")
        cli_overrides["llm_num_ctx"] = args.num_ctx
    if getattr(args, "num_predict", None) is not None:
        if args.num_predict <= 0:
            parser.error("--num-predict must be > 0")
        cli_overrides["llm_num_predict"] = args.num_predict
    if getattr(args, "timeout", None) is not None:
        if args.timeout <= 0.0:
            parser.error("--timeout must be > 0")
        cli_overrides["llm_timeout_seconds"] = args.timeout
    if cli_overrides:
        settings = replace(settings, **cli_overrides)  # type: ignore[arg-type]

    store = PipelineStore(settings.pipeline_db_path)

    try:
        if args.command == "score":
            scores = run_stage2(settings, store, force=args.force, scorer_mode=args.scorer)
            _print_scores(scores)
            return 0

        # Ensure Stage 2 has scored current Parquet entries
        scores = run_stage2(
            settings,
            store,
            force=args.force if args.command == "run" else False,
            scorer_mode=args.scorer,
        )
        if args.command == "run":
            _print_scores(scores)

        jobs = load_jobs_from_parquet(settings.jobs_parquet_path)
        targets = _select_target_jobs(jobs, scores, top=args.top, job_key=args.job_key)
        if not targets:
            print("No passing jobs available for Stages 3–4.")
            return 0

        ref = load_reference_bundle(settings.evidence_xlsx_path, settings.ground_truth_md_path)
        llm_client = _make_llm_client(settings, dry_run=bool(getattr(args, "dry_run", False)))
        analyzer = Stage3Analyzer(store=store, reference=ref, llm_client=llm_client)
        prompts_dir = settings.reports_dir / "prompts"

        if args.command in {"analyze", "run"}:
            for job, _ in targets:
                if args.dry_run:
                    prompts_dir.mkdir(parents=True, exist_ok=True)
                    sys_p, usr_p = analyzer.build_prompt(job)
                    out_file = prompts_dir / f"{_safe_filename(job.job_key)}_stage3.txt"
                    out_file.write_text(
                        f"=== SYSTEM ===\n{sys_p}\n\n=== USER ===\n{usr_p}\n",
                        encoding="utf-8",
                    )
                    print(f"[dry-run] Wrote Stage 3 prompt: {out_file}")
                else:
                    analysis = analyzer.analyze_job(job, force=args.force)
                    print(
                        f"[Stage 3] Analyzed {job.job_key} -> sector='{analysis.target_sector}', "
                        f"{len(analysis.requirements)} requirements"
                    )

        if args.command in {"map", "run"}:
            embedder = FastEmbedBGE(model_name=settings.bge_model)
            mapper = Stage4Mapper(
                store=store,
                reference=ref,
                embedder=embedder,
                llm_client=llm_client,
            )
            settings.reports_dir.mkdir(parents=True, exist_ok=True)

            for job, score in targets:
                analysis = store.get_analysis(job.job_key, job.jd_hash)
                if analysis is None:
                    print(
                        f"[Stage 4] Skipping {job.job_key}: no Stage 3 analysis cached yet "
                        "(run Stage 3 without --dry-run first)."
                    )
                    continue

                if args.dry_run:
                    prompts_dir.mkdir(parents=True, exist_ok=True)
                    contexts = mapper.build_join_contexts(analysis.requirements)
                    projects = select_projects_for_sector(analysis.target_sector, ref)
                    sys_p, usr_p = mapper.build_prompt(analysis, contexts, projects)
                    out_file = prompts_dir / f"{_safe_filename(job.job_key)}_stage4.txt"
                    out_file.write_text(
                        f"=== SYSTEM ===\n{sys_p}\n\n=== USER ===\n{usr_p}\n",
                        encoding="utf-8",
                    )
                    print(f"[dry-run] Wrote Stage 4 prompt + deterministic join: {out_file}")
                else:
                    mapping = mapper.map_analysis(analysis, score=score, force=args.force)
                    report_path = settings.reports_dir / f"{_safe_filename(job.job_key)}.md"
                    report_path.write_text(mapping.markdown_report, encoding="utf-8")
                    status = "PASSED" if mapping.audit_passed else f"VIOLATIONS({len(mapping.audit_violations)})"
                    print(f"[Stage 4] Mapped {job.job_key} [{status}] -> {report_path}")

        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())

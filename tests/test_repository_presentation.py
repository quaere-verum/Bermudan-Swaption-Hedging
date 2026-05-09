from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PHRASES = (
    "practitioner-oriented",
    "desk-legible",
    "serious baseline",
    "production calibration",
    "decorative extra",
    "sell-side",
    "recruiter",
    "hiring",
    "trading-book",
    "front-office",
    "live bank",
)

REMOVED_WORKFLOW_NAMES = (
    "phase1_swaption_delta_hedge",
    "delta_frequency_sanity",
    "semistatic_vanilla",
    "semistatic_rich_swaption_grid",
    "run_semistatic_hedge",
    "compare_semistatic_benchmarks",
    "run_rich_semistatic_benchmark",
    "run_semistatic_rich_instrument_suite",
    "strategy_comparison.png",
    "misspecification_comparison",
    "exercise_boundary_residual_concentration",
    "summary_metrics",
)

CANONICAL_EXPERIMENT_CONFIGS = {
    "exercise_focused_workflow.yaml",
    "front_office_risk_explain.yaml",
    "hw1f_swaption_delta_hedge.yaml",
    "inner_outer_misspecification.yaml",
    "paper_bermudan_benchmark.yaml",
    "semistatic_boundary_weighting_example.yaml",
    "strategy_comparison.yaml",
}

CANONICAL_STRATEGY_CONFIGS = {
    "delta_hedge.yaml",
    "dynamic_delta_vega.yaml",
    "no_hedge.yaml",
    "paper_semi_static_bond_option.yaml",
    "paper_semi_static_residual_delta.yaml",
    "static_hedge.yaml",
}


def test_readme_has_standard_sections_and_plain_language() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    for heading in (
        "## Quickstart",
        "## Scope",
        "## Case Study Result",
        "## Results Snapshot",
        "## Canonical Workflows",
        "## Accounting Convention",
        "## Interpretation",
        "## Limitations",
    ):
        assert heading in readme

    lower = readme.lower()
    for phrase in FORBIDDEN_PHRASES:
        assert phrase not in lower

    assert "```powershell" in readme
    assert "python docs/readme_assets/generate_readme_assets.py --profile quick" in readme
    assert "python experiments/run_experiment.py experiment=paper_bermudan_benchmark" in readme
    assert readme.count("```") % 2 == 0

    for asset in (
        "docs/readme_assets/figures/loss_distribution.png",
        "docs/readme_assets/figures/tail_frontier.png",
        "docs/readme_assets/figures/model_risk_heatmap.png",
        "docs/readme_assets/case_study_summary.md",
        "docs/readme_assets/hedge_policy_metrics.md",
        "docs/readme_assets/pnl_explain_summary.md",
    ):
        assert asset in readme
        assert (REPO_ROOT / asset).exists()


def test_public_workflow_surface_is_curated() -> None:
    experiment_configs = {path.name for path in (REPO_ROOT / "configs" / "experiment").glob("*.yaml")}
    strategy_configs = {path.name for path in (REPO_ROOT / "configs" / "strategy").glob("*.yaml")}
    scripts = {path.name for path in (REPO_ROOT / "scripts").glob("*.py")}
    experiment_entrypoints = {path.name for path in (REPO_ROOT / "experiments").glob("*.py")}

    assert experiment_configs == CANONICAL_EXPERIMENT_CONFIGS
    assert strategy_configs == CANONICAL_STRATEGY_CONFIGS
    assert scripts == {"analyze_semistatic_residuals.py"}
    assert experiment_entrypoints == {
        "__init__.py",
        "common.py",
        "front_office_risk_explain.py",
        "generate_outer_artifacts.py",
        "run_experiment.py",
    }


def test_docs_do_not_reference_removed_workflows() -> None:
    text_parts = []
    for directory in ("docs", "configs", "experiments", "scripts", "tests"):
        for path in (REPO_ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in {".md", ".py", ".yaml"}:
                if path == Path(__file__).resolve():
                    continue
                text_parts.append(path.read_text(encoding="utf-8"))
    combined = "\n".join(text_parts)

    for name in REMOVED_WORKFLOW_NAMES:
        assert name not in combined


def test_canonical_configs_load_and_default_run_config_points_to_bermudan() -> None:
    run_config = OmegaConf.load(REPO_ROOT / "configs" / "run_experiment.yaml")
    defaults = OmegaConf.to_container(run_config.defaults, resolve=False)
    assert {"experiment": "paper_bermudan_benchmark"} in defaults

    for config_name in CANONICAL_EXPERIMENT_CONFIGS:
        OmegaConf.load(REPO_ROOT / "configs" / "experiment" / config_name)
    for config_name in CANONICAL_STRATEGY_CONFIGS:
        OmegaConf.load(REPO_ROOT / "configs" / "strategy" / config_name)

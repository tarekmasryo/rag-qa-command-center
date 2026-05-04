from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path

import pandas as pd

from src.analytics import CONFIG_OBJECTIVE_WEIGHTS, EVIDENCE_STRENGTH_WEIGHTS, RISK_SCORE_WEIGHTS

REQUIRED_DOCS = [
    "README.md",
    "DEPLOYMENT.md",
    "docs/architecture.md",
    "docs/limitations.md",
    "docs/testing_strategy.md",
    "docs/artifact_manifest.md",
]

REQUIRED_VIEWS = [
    "overview.py",
    "quality_map.py",
    "retrieval_lab.py",
    "risk_board.py",
    "config_comparison.py",
    "policy_simulator.py",
    "trace_explorer.py",
    "export_center.py",
]


def test_required_docs_exist(repo_root: Path) -> None:
    assert all((repo_root / path).exists() for path in REQUIRED_DOCS)


def test_app_entrypoint_is_thin(repo_root: Path) -> None:
    app_text = (repo_root / "app.py").read_text()
    assert "CommandCenterApp().run()" in app_text and len(app_text.splitlines()) <= 10


def test_views_are_split(repo_root: Path) -> None:
    views_dir = repo_root / "src" / "views"
    assert all((views_dir / name).exists() for name in REQUIRED_VIEWS)


def test_dashboard_no_longer_contains_page_methods(repo_root: Path) -> None:
    text = (repo_root / "src" / "dashboard.py").read_text()
    assert "def _page_trace_explorer" not in text and "def _page_policy_simulator" not in text


def test_docker_runtime_files_exist(repo_root: Path) -> None:
    assert (repo_root / "Dockerfile").exists() and (repo_root / "docker-compose.yml").exists()


def test_dockerfile_uses_parse_safe_healthcheck(repo_root: Path) -> None:
    text = (repo_root / "Dockerfile").read_text()
    assert "HEALTHCHECK" in text
    assert "CMD python scripts/check_http_health.py" in text
    assert "<<'PY'" not in text


def test_ci_builds_and_smoke_tests_docker_image(repo_root: Path) -> None:
    text = (repo_root / ".github" / "workflows" / "ci.yml").read_text()
    assert "docker-build" in text
    assert "python3 scripts/docker_smoke.py --image rag-qa-command-center:ci" in text
    assert (repo_root / "scripts" / "docker_smoke.py").exists()
    assert "http://127.0.0.1:{args.port}/_stcore/health" in (
        repo_root / "scripts" / "docker_smoke.py"
    ).read_text()


def test_makefile_check_runs_lint_compile_test_and_smoke(repo_root: Path) -> None:
    text = (repo_root / "Makefile").read_text()
    assert "check: lint compile test smoke" in text
    assert "python scripts/run_pytest.py -q" in text
    assert "CommandCenterApp" in text


def test_requirements_do_not_include_unused_sklearn(repo_root: Path) -> None:
    assert "scikit-learn" not in (repo_root / "requirements.txt").read_text()


def test_pyproject_declares_runtime_dependencies(repo_root: Path) -> None:
    text = (repo_root / "pyproject.toml").read_text()
    for dependency in ["streamlit", "pandas", "numpy", "plotly"]:
        assert dependency in text


def test_ci_matrix_tests_python_311_and_312(repo_root: Path) -> None:
    text = (repo_root / ".github" / "workflows" / "ci.yml").read_text()
    assert '["3.11", "3.12"]' in text
    assert "actions/checkout@v6" in text
    assert "actions/setup-python@v6" in text
    assert "Streamlit import smoke test" in text


def test_readme_has_honest_scope_boundary(repo_root: Path) -> None:
    text = (repo_root / "README.md").read_text()
    assert "does **not** include live RAG serving" in text


def test_artifact_manifest_matches_packaged_files(repo_root: Path) -> None:
    manifest = (repo_root / "docs" / "artifact_manifest.md").read_text()
    for path in sorted((repo_root / "data").glob("*.csv")) + [repo_root / "docs" / "data_dictionary.csv"]:
        rel = path.relative_to(repo_root).as_posix()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = len(pd.read_csv(path))
        assert rel in manifest and sha in manifest and f"| `{rel}` | {rows}" in manifest


def test_class_helpers_without_self_are_explicit_staticmethods(repo_root: Path) -> None:
    """Prevent Streamlit render helpers from passing CI while failing at runtime.

    A method defined inside a class without ``self`` is valid Python syntax but fails
    when called as ``self.method(...)`` unless it is marked as ``@staticmethod``.
    """
    source_files = [repo_root / "src" / "dashboard.py", *sorted((repo_root / "src" / "views").glob("*.py"))]
    offenders: list[str] = []
    for file_path in source_files:
        tree = ast.parse(file_path.read_text(), filename=file_path.as_posix())
        for class_node in [node for node in tree.body if isinstance(node, ast.ClassDef)]:
            for method in [node for node in class_node.body if isinstance(node, ast.FunctionDef)]:
                decorators = {
                    deco.id for deco in method.decorator_list if isinstance(deco, ast.Name)
                }
                if decorators.intersection({"staticmethod", "classmethod"}):
                    continue
                if not method.args.args:
                    offenders.append(f"{file_path.relative_to(repo_root)}::{class_node.name}.{method.name}")
                    continue
                first_arg = method.args.args[0].arg
                if first_arg not in {"self", "cls"}:
                    offenders.append(f"{file_path.relative_to(repo_root)}::{class_node.name}.{method.name}")
    assert offenders == []


def test_weight_constants_are_documented(repo_root: Path) -> None:
    text = (repo_root / "src" / "analytics.py").read_text()
    assert "RISK_SCORE_WEIGHTS" in text
    assert "CONFIG_OBJECTIVE_WEIGHTS" in text
    assert "not learned coefficients or production SLAs" in text
    assert "not model confidence" in text



def test_review_weight_constants_sum_to_one() -> None:
    assert math.isclose(sum(RISK_SCORE_WEIGHTS.values()), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(EVIDENCE_STRENGTH_WEIGHTS.values()), 1.0, abs_tol=1e-12)
    for objective, weights in CONFIG_OBJECTIVE_WEIGHTS.items():
        assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12), objective

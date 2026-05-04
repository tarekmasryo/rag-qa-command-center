from __future__ import annotations

import inspect

import pandas as pd
import pytest

pytest.importorskip("streamlit")

import app  # noqa: E402,F401
from src.dashboard import CommandCenterApp  # noqa: E402
from src.models import APP_TITLE, APP_VERSION, AppSettings  # noqa: E402


def test_streamlit_entrypoint_and_controller_import() -> None:
    candidate = CommandCenterApp(AppSettings())

    assert candidate.settings.data_dir == "data"
    assert APP_TITLE == "RAG QA Command Center"
    assert APP_VERSION == "1.0.0"


def test_runtime_helpers_have_safe_binding() -> None:
    expected_static = [
        (CommandCenterApp, "_apply_preset"),
        (CommandCenterApp, "_render_kpis"),
        (CommandCenterApp, "_diagnose_example"),
        (CommandCenterApp, "_render_policy_metrics"),
        (CommandCenterApp, "_domain_difficulty_table"),
        (CommandCenterApp, "_risk_view"),
    ]
    for cls, method_name in expected_static:
        assert isinstance(inspect.getattr_static(cls, method_name), staticmethod)

    candidate = CommandCenterApp(AppSettings())
    eval_df = pd.DataFrame(
        {
            "domain": ["Support", "Billing"],
            "difficulty": ["easy", "hard"],
            "is_correct": [1, 0],
            "hallucination_flag": [0, 1],
            "recall_at_10": [0.9, 0.2],
            "total_latency_ms": [100.0, 900.0],
            "total_cost_usd": [0.001, 0.02],
        }
    )

    assert len(candidate._apply_preset(eval_df, "Error review")) == 1
    assert candidate._diagnose_example(eval_df.iloc[1]) == ("Hallucination review needed", "bad")
    assert not candidate._domain_difficulty_table(eval_df).empty
    assert "slice" in candidate._risk_view(pd.DataFrame({"domain": ["Support"], "n": [30], "risk_score": [0.2]})).columns

from __future__ import annotations

import streamlit as st

from src.analytics import config_leaderboard
from src.charts import cost_quality_scatter
from src.formatting import fmt_latency_ms, fmt_pct
from src.ui import callout, section_title


class ConfigComparisonViewMixin:
    """Configuration comparison page."""

    def _page_config_comparison(self) -> None:
        section_title("Config Comparison", "Compare retriever/generator combinations under different objectives.")
        objective = st.radio(
            "Optimization objective",
            ["Balanced", "Max quality", "Min hallucination", "Low latency", "Low cost"],
            horizontal=True,
            key="config_objective",
        )
        configs = config_leaderboard(self.ctx.filtered_eval, objective=objective, min_n=self.filters.min_config_n)
        if configs.empty:
            callout("warn", "Config comparison skipped", f"No configuration reaches the current minimum sample size of n ≥ {self.filters.min_config_n}.")
            return

        left, right = st.columns([1.08, 0.92], gap="large")
        with left:
            self._plot(cost_quality_scatter(configs, objective), "config_cost_quality")
        with right:
            show_cols = ["config", "n", "score", "correct_rate", "correct_rate_ci_low", "correct_rate_ci_high", "hallucination_rate", "recall_at_10", "p95_latency_ms", "avg_cost_usd"]
            st.dataframe(configs[[c for c in show_cols if c in configs.columns]].head(20), use_container_width=True, hide_index=True)
        best = configs.iloc[0]
        callout(
            "good",
            "Current best configuration",
            (
                f"{best['config']} leads under the {objective.lower()} objective with score={best['score']:.3f}, "
                f"n={int(best['n'])}, correct={fmt_pct(best['correct_rate'])} "
                f"(95% CI {fmt_pct(best['correct_rate_ci_low'])}–{fmt_pct(best['correct_rate_ci_high'])}), "
                f"hallucination={fmt_pct(best['hallucination_rate'])}, p95 latency={fmt_latency_ms(best['p95_latency_ms'])}."
            ),
        )


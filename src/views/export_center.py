from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.analytics import config_leaderboard, policy_curve
from src.ui import section_title


@st.cache_data(show_spinner=False)
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Return deterministic CSV bytes for Streamlit downloads."""
    return df.to_csv(index=False).encode("utf-8")


class ExportCenterViewMixin:
    """Download and evidence export page."""

    def _page_export_center(self) -> None:
        section_title("Export Center", "Download filtered evidence, risk tables, config leaderboards, and executive briefs.")
        objective_export = st.selectbox("Export config objective", ["Balanced", "Max quality", "Min hallucination", "Low latency", "Low cost"], index=0, key="export_objective")
        export_configs = config_leaderboard(self.ctx.filtered_eval, objective=objective_export, min_n=self.filters.min_config_n)
        export_policy = policy_curve(self.ctx.filtered_eval, reference_df=self.data.eval_runs)

        left, middle, right = st.columns(3)
        with left:
            st.download_button("Download filtered eval rows", to_csv_bytes(self.ctx.filtered_eval), "filtered_eval_rows.csv", "text/csv", key="download_eval")
            st.download_button("Download filtered retrieval rows", to_csv_bytes(self.ctx.filtered_retrieval), "filtered_retrieval_events.csv", "text/csv", disabled=self.ctx.filtered_retrieval.empty, key="download_retrieval")
            st.download_button("Download risk slices", to_csv_bytes(self.ctx.risk_slices), "risk_slices.csv", "text/csv", disabled=self.ctx.risk_slices.empty, key="download_risk")
        with middle:
            st.download_button("Download config leaderboard", to_csv_bytes(export_configs), "config_leaderboard.csv", "text/csv", disabled=export_configs.empty, key="download_configs")
            st.download_button("Download policy curve", to_csv_bytes(export_policy), "policy_curve.csv", "text/csv", disabled=export_policy.empty, key="download_policy")
        with right:
            st.download_button(
                "Download executive brief JSON",
                json.dumps(self._brief_payload(), indent=2).encode("utf-8"),
                "executive_brief.json",
                "application/json",
                key="download_brief",
            )

        if not self.data.dictionary.empty:
            section_title("Data dictionary", "Reference columns from the packaged dataset documentation.", "REFERENCE")
            st.dataframe(self.data.dictionary, use_container_width=True, hide_index=True)

    def _brief_payload(self) -> dict[str, object]:
        return {
            "quality_posture": self.ctx.brief.posture,
            "main_driver": self.ctx.brief.main_driver,
            "highest_risk_slice": self.ctx.brief.worst_slice,
            "best_config": self.ctx.brief.best_config,
            "recommended_action": self.ctx.brief.recommended_action,
            "metrics": self.ctx.metrics,
        }


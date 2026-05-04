from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import ranked_bar, treemap_risk
from src.formatting import fmt_pct
from src.ui import callout, section_title


class RiskBoardViewMixin:
    """Operational risk queue page."""

    def _page_risk_board(self) -> None:
        section_title("Risk Board", "Turn slices into a prioritized operational review queue.")
        if self.ctx.risk_slices.empty:
            callout("warn", "No risk table", "Lower the sidebar minimum slice size or relax filters.")
            return

        risk_view = self._risk_view(self.ctx.risk_slices)
        left, right = st.columns([0.88, 1.12], gap="large")
        with left:
            self._plot(treemap_risk(self.ctx.risk_slices), "risk_treemap")
        with right:
            self._plot(ranked_bar(risk_view, "risk_score", "slice", "Risk slices", color="domain", height=520), "risk_ranked")

        selected = st.selectbox("Inspect a risk slice", risk_view["slice"].head(40).tolist(), key="risk_slice_selector")
        row = risk_view[risk_view["slice"] == selected].iloc[0]
        callout(
            "warn" if row["risk_score"] >= risk_view["risk_score"].median() else "info",
            f"Selected slice · {selected}",
            (
                f"n={int(row['n'])}, correct={fmt_pct(row.get('correct_rate', np.nan))}, "
                f"hallucination={fmt_pct(row.get('hallucination_rate', np.nan))}, "
                f"recall@10={fmt_pct(row.get('recall_at_10', np.nan))}."
            ),
        )

    @staticmethod
    def _risk_view(risk_df: pd.DataFrame) -> pd.DataFrame:
        label_cols = [c for c in ["domain", "scenario_type", "difficulty"] if c in risk_df.columns]
        out = risk_df.copy()
        out["slice"] = out[label_cols].astype(str).agg(" / ".join, axis=1) if label_cols else out.index.astype(str)
        return out


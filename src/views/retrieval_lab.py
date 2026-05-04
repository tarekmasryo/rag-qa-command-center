from __future__ import annotations

import streamlit as st

from src.analytics import RETRIEVAL_OK_THRESHOLD
from src.charts import rank_distribution, readable_failure_mode, retrieval_mode_donut
from src.ui import callout, section_title


class RetrievalLabViewMixin:
    """Retrieval diagnostics page."""

    def _page_retrieval_lab(self) -> None:
        section_title("Retrieval Lab", "Separate retrieval weakness from generation failure and inspect rank-level evidence.")
        left, right = st.columns([0.95, 1.05], gap="large")
        with left:
            self._plot(retrieval_mode_donut(self.ctx.retrieval_outcomes), "retrieval_outcomes")
            if not self.ctx.retrieval_outcomes.empty:
                outcomes_view = self.ctx.retrieval_outcomes.copy()
                outcomes_view["failure_mode"] = outcomes_view["failure_mode"].map(readable_failure_mode)
                st.dataframe(outcomes_view, use_container_width=True, hide_index=True)
        with right:
            self._plot(rank_distribution(self.ctx.filtered_retrieval), "retrieval_rank_distribution")
        callout(
            "info",
            "Retrieval OK threshold",
            f"Recall@10 ≥ {RETRIEVAL_OK_THRESHOLD:.2f} is used only as an offline diagnostic boundary, not a production policy.",
        )


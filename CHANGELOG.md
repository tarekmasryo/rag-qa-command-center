# Changelog

## v1.0.0

- Fixed Dockerfile health-check syntax so Docker parses the file correctly instead of treating heredoc body lines as Docker instructions.
- Added cross-platform CI helper scripts for pytest and Docker smoke checks.
- Updated GitHub Actions to Node 24-compatible official action versions.
- Made `make check` portable on Windows by routing pytest through `scripts/run_pytest.py`.
- Renamed the offline policy score from `confidence_proxy` to `evidence_strength_proxy` to avoid implying calibrated LLM confidence.
- Added regression coverage that verifies all deterministic review-weight dictionaries sum to 1.0.
- Removed duplicated risk/outcome aggregation from the dashboard context build path.
- Clarified that `unsafe_allow_html=True` is used only for static CSS injection.
- Fixed Streamlit runtime binding for controller and view helper methods by marking stateless helpers as explicit `@staticmethod`s.
- Added regression tests that catch class methods missing `self` or `@staticmethod` before they can pass CI unnoticed.
- Documented risk-slice and configuration-leaderboard scoring weights as deterministic offline review lenses.
- Added implementation-boundary notes for defensive DataFrame copies and non-learned scoring weights.
- Hardened Trace Explorer search so user text is treated as a literal substring instead of a regex pattern.
- Added runtime dependencies to `pyproject.toml` for editable/project installs.
- Extended Docker verification with a container health-smoke check in CI and Makefile tooling.
- Locked the project as `RAG QA Command Center`.
- Refactored the app into a thin entrypoint, controller, and focused `src/views/` modules.
- Added startup data validation for required columns, primary keys, referential integrity, and metric ranges.
- Added Docker, Docker Compose, Makefile, deployment docs, architecture docs, limitations, testing strategy, and artifact manifest.
- Removed unused runtime dependency.
- Expanded tests for data contracts, analytics behavior, numeric scoring expectations, policy simulation, Streamlit import smoke coverage, and release hygiene.
- Added CI Docker build verification and stronger validation for retrieval rank and relevance flags.
- Hardened data-contract validation and standardization against missing primary/foreign keys, missing required numeric metrics, and non-numeric corruption.
- Added regression tests for strict validation edge cases.
- Updated README, architecture notes, testing strategy, and release notes for a clear, non-overstated GitHub release.

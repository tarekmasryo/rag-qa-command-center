# Release Notes

## v1.0.0

Initial locked GitHub release of RAG QA Command Center.

### Highlights

- Docker CI fix: Dockerfile health checking now uses a parse-safe script, and CI runs a real build/start/health probe through `scripts/docker_smoke.py`.
- Cross-platform Makefile test runner so `make check` works from Windows as well as Linux/macOS shells.
- GitHub Actions workflow updated to Node 24-compatible official action versions.
- Clearer policy wording: the offline threshold signal is now named `evidence_strength_proxy`, not confidence.
- Regression tests verify deterministic review-weight dictionaries remain normalized.
- Dashboard context construction avoids duplicate risk/outcome aggregation work.
- Static CSS injection comments now state the exact `unsafe_allow_html` boundary.
- Runtime binding fix for stateless Streamlit controller/view helpers that are called through `self` during render paths.
- Regression coverage for class helper binding so CI catches missing `self` / missing `@staticmethod` errors.
- Documented deterministic scoring weights for risk slices and config leaderboards.
- Streamlit command center for offline RAG QA evaluation review.
- Separated app controller, data layer, analytics layer, chart factories, UI primitives, and focused view modules.
- Fail-fast bundle validation for schema, key presence, references, strict numeric conversion, required numeric fields, and metric ranges.
- Dockerfile, Docker Compose, Makefile, CI workflow with Docker build and container health-smoke verification, and release documentation.
- Artifact manifest with row counts and SHA256 checksums.
- Expanded test coverage for data contracts, strict standardization/validation edge cases, numeric analytics outputs, policy behavior, literal Trace Explorer search behavior, Streamlit import smoke coverage, and project hygiene.

### Scope

This release is a deterministic review console over bundled synthetic/offline data. It is not a live RAG serving platform.

# Release notes

## v0.1.0 — Initial development
Repository structure, documentation, ignored files, and Python packages initialized.

## v0.2.0 — Core implementation
SQLite transaction storage; historical RFM; synthetic data; rule baseline; logistic regression; validation-only threshold selection; retention recommendation; actual demonstration output.

## v0.3.0 — Testing completion
41 unit tests. Reopening a persistent database initially failed because schema creation was not idempotent; IF NOT EXISTS fixed the issue. All 41 tests passed on rerun. Initial and final logs preserved.

## v1.0.0 — Unit 5 core prototype release
Reproducible analytics and test instructions, model configuration, release documentation, and reviewed local milestone history. This release is a CLI/core prototype, not a finished web application or a hosted GitHub release. The dashboard, authentication, full CSV workflow and end-to-end/security evaluation remain future work.

# BehaviorShift AI - Unit 5 core prototype
Python 3.10+ standard-library implementation of the Unit 3 analytics design.
Scope: transaction validation and SQLite storage, RFM aggregation, baseline and logistic regression, retention recommendations, and unit tests. No browser or authentication implementation in this milestone.

## Run
From this directory with Python 3.10 or later:

```sh
python -m src.demo
python -m unittest discover -v
```

The demo creates an in-memory database with 1,500 independent synthetic customers, separated into 600 training, 400 validation, and 500 held-out customers. It prints model results and writes `evidence/model.json`. The committed logs preserve the original run and the initial failing and final passing unit-test runs. The historical window includes the cutoff date and preceding 89 days; the outcome window includes the next 60 days. Synthetic data is not evidence of real-world prediction quality.

## Local milestones and publishing
See `docs/releases.md`. The distributed project archive contains the local `.git` history. No GitHub remote is configured. Create an empty repository on your own GitHub account, then from this directory run:

```sh
git remote add origin https://github.com/YOUR-USERNAME/behaviorshift-ai.git
git push -u origin main
git push origin development feature/core-analytics feature/unit-tests
git push origin --tags
```

In GitHub, create releases from the existing tags (`v0.1.0`, `v0.2.0`, `v0.3.0`, `v1.0.0`), using the matching notes in `docs/releases.md`. Make the repository public or grant instructor access. Copy the actual repository link into Part C of the report. Verify the branches, tags and hosted releases from an authorized account. Never publish real customer data, secrets or passwords.

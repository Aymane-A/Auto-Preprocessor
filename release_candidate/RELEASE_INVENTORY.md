# M6 release candidate inventory

The official source is the repository root. `sync_release_candidate.py` copies a
curated source set into this directory. It does not copy local datasets, caches,
secrets, virtual environments, or generated frontend output.

## Included

- 22 Python runtime/support modules, including M4 protocol contracts and final
  evaluation, M5 optional MLflow adapter, M7 local Encoding Assistant, Feature
  Engineering, custom KNN, feature selection, and preprocessing.
- `frontend/index.html`, `frontend/src/**`, and the locked npm manifests. Build
  with `npm ci` and `npm run build`; `frontend/dist` is generated locally.
- `tests/**`: the current 38 source Python test modules, a release-owned demo
  fixture test, and the M7 real-local runner.
  Tests include portable synthetic-data adaptations for the release fixture.
- `data/generate_demo_fixtures.py`, three deterministic synthetic CSV fixtures,
  their manifest, and `DATASET_PROVENANCE.md`. These files are release-owned.
- The current M1–M5 and M7 milestone documents under `docs/`, this README,
  `requirements.txt`, `requirements-dev.txt`, optional
  `requirements-mlflow.txt`, `pytest.ini`, `.gitignore`, and `LICENSE`.

## Excluded

- Upstream `data/` tables with unverified redistribution rights, including
  Titanic, hotel, stroke, credit-card and upstream demo CSVs.
- Local inputs, exports, MLflow stores, model files, build output, dependency
  directories, caches, logs, credentials, and transient validation artifacts.

## Historical records

`CLEAN_CHECKOUT_VALIDATION.md` and `GITHUB_PUBLICATION_REPORT.md` describe the
2026-11-24 candidate. Their old file counts, test results, and missing-license
finding do not describe this M6 candidate. See `M6_RELEASE_VALIDATION.md` for
the current validation status. No release publication is implied.

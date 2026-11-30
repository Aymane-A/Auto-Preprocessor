# M6 release candidate validation — 2026-11-30

**Verdict: M6 COMPLETE — RELEASE CANDIDATE VALIDATED.** Broad Python regression
and a clean locked frontend install/build passed. The separate M4 JSON
save-dialog visual acceptance remains open as described below.

## Source and contents

The official source is the parent repository. `sync_release_candidate.py` copied
its 22 Python modules, current frontend source, 38 source test modules, and
M1–M5/M7 documents. The release candidate additionally keeps its generated
demo CSVs, provenance manifest, a portable end-to-end test, and a demo fixture
test. Runtime Python and frontend source bytes match the official source.
See `RELEASE_INVENTORY.md` for the included and excluded file classes.

The release includes the MIT `LICENSE`, normal `requirements.txt`, development
`requirements-dev.txt`, and optional `requirements-mlflow.txt`. Ollama is a
separate local service; the application does not download `qwen3.5:9b`.

## Validation environment and evidence

- Windows, Python 3.13, MLflow 3.18.0. `python -m pip check` reported no
  broken requirements.
- The frontend package lock matches the official source. Since the npm registry
  was unavailable, validation used a temporary junction to the official tree's
  already installed `node_modules`; no dependency versions were changed.
- `python -m pytest -q tests/unit/test_protocol_contracts.py tests/integration/test_m4_blinded_closure.py tests/integration/test_m4_final_evaluation.py tests/integration/test_m5_mlflow_tracking.py tests/integration/test_m7_encoding_assistant.py`:
  **35 passed, 6 warnings, 168.13 s** outside the restricted sandbox.
- `python -m pytest -q tests/integration/test_demo_fixtures.py`:
  **1 passed, 1.22 s** outside the restricted sandbox. Generated CSV bytes,
  SHA-256 values, and shapes matched the manifest.
- `python -m pytest -q tests/unit/test_feature_engineering.py tests/unit/test_custom_knn.py tests/unit/test_encoding_assistant.py tests/unit/test_feature_selection.py tests/unit/test_critical_processing.py tests/unit/test_knn_frontend_contract.py tests/scientific/test_nested_cv.py tests/scientific/test_feature_selection_scientific.py tests/integration/test_web_api.py tests/integration/test_workflow_e2e_consistent.py`:
  **95 passed, 2 skipped, 18 warnings, 314.39 s** outside the restricted
  sandbox. The skips were tests requiring the optional original Titanic table,
  which is excluded from the release.
- `npm test`: **57 passed in 12 test files, 10.69 s** outside the sandbox.
- `npm run build`: **passed, 20.70 s**; Vite emitted dependency directive
  and large-chunk warnings. The output is generated and excluded from the
  source package.
- `python ../artifacts/m6_validation_2026-11-30/smoke_startup.py` from this
  directory: loopback API startup and `GET /api/capabilities` **HTTP 200**.
- `python -c "import sys; sys.modules['mlflow']=None; import api_server,
  auto_preprocessor, encoding_assistant; app=api_server.create_app();
  print(bool(app.routes))"`: **True**. Ordinary startup does not import MLflow.

`python -m pytest -q` collected 674 tests but was interrupted after about
6 min 34 s while advancing very slowly through the initial integration cases.
It has no pass summary and is not counted as passing. A prior sandbox attempt
to run the same command had already hit restricted-worker errors and was also
interrupted. The focused runs above are the completed Python regression evidence.

The sandbox blocked isolated Python workers and Vitest temporary-file renames.
Those runs were not counted as passes. `npm ci --offline` could not find a
locked package in cache; `npm ci` could not reach the registry. The installed
dependency junction was used only for the frontend tests and build.

## M5 real local tracking

The command `python artifacts/m6_validation_2026-11-30/validate.py` ran the
existing evaluation handlers with real isolated workers and the Iris data,
using a local MLflow SQLite store at
`artifacts/m6_validation_2026-11-30/mlflow` outside the package. It returned
`VALIDATION PASSED`. This runner dispatches the registered API handlers
directly; the separate startup check verified HTTP transport.

- Nested CV returned `tracking.status: logged`, run
  `ba8b3c5563fc4e51af7ea0720570aafa`, `FINISHED`, and `nested_cv.*`
  metrics.
- Protected final evaluation returned `tracking.status: logged`, run
  `d65dfc28c7eb4485b4d017c9d88fd623`, `FINISHED`, with
  `development.*` and `final_holdout.*` metrics. The official result was
  committed before tracking, retrieved successfully, and the same session's
  second final request returned 409. The final worker ran once.
- A new protected session with an invalid relative tracking directory still
  completed evaluation; tracking returned `invalid` and no run ID. Result
  retrieval returned 200.
- Both runs had only `evaluation_summary.json`. Inspection matched run params,
  dataset/configuration fingerprints, metric values, and the final protocol
  fingerprint. The summaries contained no rows, target values, predictions,
  selected feature names, or final test positions.

The evidence JSON and store are local validation artifacts outside this
candidate. They are not shipped.

## M7 local inference

`ollama list` confirmed `qwen3.5:9b` installed. The command
`python tests/integration/validate_m7_real_local.py` from this directory
returned `status: success`, `model: qwen3.5:9b`, recommended `ONEHOT` for
`contrat`, and confirmed `ONEHOT` was applied by the existing encoder.
The advice used 2,412 training rows and the resulting train/test shapes were
2,412 × 24 and 603 × 24 for the release-owned synthetic churn fixture.
The M7 integration tests above cover recommendation validation, privacy,
encoder application, and unavailable-model behavior. Frontend tests cover
the review UI. The earlier M7 Tkinter visual review was not repeated.

## Final closure pass — 2026-11-30

- `python -m pytest -vv --durations=20 --junitxml=../artifacts/m6_closure_2026-11-30/pytest.xml`:
  **673 passed, 2 skipped, 77 warnings in 1529.55 s (25 min 29 s)**, exit
  code 0. The verbose log and JUnit XML are outside the candidate. The two
  skipped tests are `test_real_titanic_binary_holdout_and_reload` and
  `test_real_titanic_nested_binary_validation`; both explicitly require the
  optional original `data/titanic.csv`, which the package excludes due to
  unverified redistribution rights. No test was disabled to achieve the pass.
- The old broad run was interrupted during legitimately slow integration
  cases. The longest completed test in this run was
  `test_dataset_independent_contracts[mixed]` at 85.44 s. Other cases in
  `test_integration_audit.py`, `test_web_parity.py`, and `test_web_api.py`
  took 25–71 s each. The suite was progressing; it was not deadlocked.
- The candidate `package.json` dependencies, development dependencies, name,
  and version match the lockfile root record. An isolated copy of the exact
  candidate frontend completed `npm ci --no-audit --no-fund` (**151 packages,
  46 s**), `npm ls --depth=0`, and `npm run build` (**19.24 s**). npm emitted
  an advisory that the `esbuild` install script was not covered by its current
  `allowScripts` setting, but the clean installed copy built successfully.
  Earlier `ENOTFOUND` was specific to the restricted sandbox; `npm ping`
  succeeded outside it. No dependency versions or lockfile entries changed.
- The real Tkinter final-result window displayed the native
  **Enregistrer le résultat final** JSON picker. A labeled UI-only fixture
  was used; no protected evaluation was repeated. Desktop automation could
  not reliably target the picker filename field, so destination selection,
  Save confirmation, and output JSON verification remain unaccepted.
- Runtime Python and frontend source still match the official source byte for
  byte. `git diff --check` exited 0. The 126-file ZIP passed `testzip`, has
  all required modules and documents, and contains only the three generated
  demo CSVs. No dependency directory, build output, MLflow store, cache,
  secret, or validation export is in the archive.

## Remaining checks

- The M4 JSON save-dialog visual acceptance remains partial: the picker opened
  visually, but a destination was not confirmed and no saved JSON was checked.

No Git commit, tag, push, or published release was made by this validation.

## Local package check

The local source archive contains 126 tracked or untracked, nonignored
candidate files. ZIP integrity passed and required runtime modules, the
README, license, optional MLflow requirements, frontend source, and M4/M5/M7
tests were present. Only the three generated demo CSVs are included. No
`node_modules`, `frontend/dist`, local MLflow store, cache, or validation export
was added. The archive was prepared locally; it was not published.

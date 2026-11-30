# M4 final closure — blinded evaluation and reserve at import

28 November 2026. **Verdict: Core Implementation Complete — Blinded End-to-End Acceptance Pending.** The protected Web flow was exercised in a real browser through final metrics. Tkinter's protected lifecycle passed an integration test with a real Tk window, but its complete visual final dialog and JSON export were not exercised because the native Windows file picker did not accept automated path entry.

## Initial gap analysis

The M4 worker already had deterministic final partitions, development-only nested CV, fold-local preprocessing/selection/resampling, actual final predictions, fingerprints, server-owned persistence, and a one-shot guard. The gap was earlier in the user journey: Web upload exposed raw rows and configuration requested full-file EDA before reservation; Tkinter displayed raw rows and allowed analysis before reservation. Both surfaces needed a protected entry path and a visible reservation state. The standard preparation/export path retains its established full-file descriptive and 20% export behavior.

## Exact protected lifecycle

The user selects **Étude protégée** before importing. Import reads the source and returns general metadata (column names, types, shape, source fingerprint) but no row preview, target suggestion, missing-value statistics, or model evidence. The user then chooses an explicit target and classification/regression task plus row, group, or time final protocol (10% and seed 42 by default). `/api/config` validates target/eligible rows and invokes the shared `final_partition` worker before committing configuration. Its returned reservation includes original source positions, counts, dataset and protocol fingerprints. Only then are EDA, recommendations, feature profiles, selection preview, model comparison, and nested CV available. Final evaluation rechecks and uses the stored partition, fits on development, predicts reserved test rows once, and persists the result atomically. This is **reservation after valid configuration**, not at raw file upload.

Tkinter uses the same `validate_config`, `final_partition`, and `evaluate_final` workers. It withholds the raw data table until reservation and passes development rows into analysis. The 20% preprocessing/export action is blocked while the protected mode is active; a standard import retains that separate export behavior.

## Isolation and invalidation

`development_frame` applies stored source positions and checks disjoint, in-range partitions. Protected EDA, per-feature distributions, correlations, target relationships, recommendations, selection preview, preprocessing preview, and exploratory model comparison use this development frame. The existing nested/final workers already filter to development for CV and use fold-local fitting. The final worker rejects a stored reservation if its recomputed dataset/protocol fingerprint or positions differ. No second partitioning algorithm was added.

Web configuration changes clear dependent analysis and output caches and replace the reservation only after successful validation. React clears its old reservation and final result when dataset, target, task, or protocol changes. Its final panel is disabled until a valid reservation exists and checks fingerprints, test positions, and prediction count before showing metrics. The API rejects a mismatched stored final result and refuses re-reservation after a completed final evaluation in the same session. Tkinter traces target/task/protocol fields to clear reservation and analysis; its final result guard checks both dataset and protocol fingerprints. Pending, running, completed, invalidated, and unavailable states are displayed according to real backend state.

## Files changed for this closure

`web_processing.py`, `api_server.py`, `app_preprocess.py`, `frontend/src/api.ts`, `frontend/src/useWorkflow.ts`, `frontend/src/panels.tsx`, `frontend/src/main.tsx`, `frontend/src/NestedEvaluation.tsx`, `frontend/src/ProtectedImport.test.tsx`, and `tests/integration/test_m4_blinded_closure.py`. Earlier uncommitted M1–M4 files in this workspace were preserved. No KNN engine, feature-engineering algorithm, recipe version, artifact version, or legacy export split was changed for this closure.

## Leakage and metric evidence

The new temporal sentinel test places `signal=10000` in the final six source rows. Upload hides preview; development has 54 positions, final test has positions 54–59, and development EDA/feature maxima stop at 53. Rewriting the source after reservation causes development access to fail on the dataset fingerprint. The HTTP test verifies no EDA before configuration, validation rejects missing protocol/automatic task, recommendations and selection previews use development, protected legacy export is blocked, and incompatible partition requests are rejected. A real Tk test verifies the hidden initial table, exact temporal positions, development-only table, and target/protocol invalidation. The shared final worker checks the stored source fingerprint and exact original positions before fitting.

The prior M4 final tests independently recompute classification accuracy and regression MAE from stored predictions/targets, instrument every preprocessing `fit` to exclude test sentinels, check SMOTE and custom KNN donor isolation, assert nested CV positions exclude final rows, and verify the HTTP one-shot result. Those tests are rerun in the regression set below. The browser showed actual development nested-CV accuracy **0.76704755** on external predictions, then final-test accuracy **0.74503311** on **302** reserved rows; these were separate panels and no placeholder scores were used.

## Visual verification

### React

Real in-app browser at `http://127.0.0.1:8000`, using `data/churn_telecom_demo.csv`: protected import showed 3,015 rows and no raw preview; configuration of `churn`/classification created 2,713 development and 302 test rows; EDA explicitly showed 2,713 development rows; nested CV with two outer/two inner folds returned external prediction metrics; final evaluation returned actual metrics and disabled its run button. Changing target cleared the old result. A subsequent configuration in that already evaluated session returned HTTP 409 with a fresh-import instruction, consistent with the one-shot guard. Protocol-change-before-final was covered by the UI state logic and backend test, not a separate browser replay.

### Tkinter

The native app opened and the protected checkbox and import dialog were visible. Automation could not complete the Windows file chooser: the path-entry actions left the filename empty. The full desktop sequence of dataset loading, development evaluation, final dialog, snapshot, and JSON export therefore remains visually unverified. The real-Tk integration test exercises loading/reservation/development preview/invalidation; direct worker tests exercise final metrics and fingerprints. Those checks do not substitute for the missing visual sequence.

## Verification commands and results

| Check | Command | Result |
| --- | --- | --- |
| Frontend unit/component | `cd frontend; npm test` with workspace-local `TEMP`/`TMP` | 56 passed, 11 files. |
| TypeScript | `cd frontend; npx tsc --noEmit` | Passed. |
| Production build | `cd frontend; npm run build` | Passed; Vite large-chunk advisory only. |
| Python compilation | `python -m py_compile app_preprocess.py web_processing.py api_server.py` | Passed. |
| Tk protected integration | `python -m pytest -q --basetemp .m4c_tk7 tests/integration/test_m4_blinded_closure.py -k tk_protected` with workspace-local `TEMP`/`TMP` | 1 passed after the source-fingerprint change; included again in the 180-test final set. |
| M1/M2/M3/KNN/resampling | `python -m pytest -q --basetemp .m4c_core` on protocol, Feature Engineering, custom KNN, KNN frontend contract, and resampling files | 45 passed. |
| Protocol, M4, protected closure, nested CV, Tk/unit | `python -m pytest -q --basetemp .m4c_finaltests` on the files in the focused command below | 180 passed, 1 deselected; the omitted test passed separately. |
| Web API | `python -m pytest -q --basetemp .m4c_webapi2 tests/integration/test_web_api.py` | 6 passed. After the last preview ordering change, both affected demo flows were rerun: 2 passed. |
| Whitespace | `git diff --check` | Passed; line-ending conversion warnings only. |

The initial frontend test invocation used the sandbox temporary directory and failed during Vitest cache rename before collecting any tests. Re-running with `TEMP` and `TMP` inside `frontend` passed all 56 tests. The initial Tk test invocation hit the same sandbox temporary-directory limitation; workspace-local `TEMP`/`TMP` resolved it. No product failure was inferred from either environment error.

Focused final regression command: `python -m pytest -q --basetemp .m4c_finaltests tests/integration/test_protocol_execution.py tests/integration/test_m4_final_evaluation.py tests/integration/test_m4_blinded_closure.py tests/scientific/test_nested_cv.py tests/unit/test_auto_preprocessor.py -k 'not benchmark and not test_target_provided_populates_relation_cible_for_all_features'`, with workspace-local `TEMP`/`TMP`. The excluded target-relationship unit test passed separately (`1 passed`). The final regression set was run after the source-fingerprint and preview fixes. An earlier combined run was interrupted after failures from the intermediate preview implementation; the final runs above are the acceptance evidence.

## Remaining limits

- Full Tkinter visual final-result and JSON-export acceptance remains open.
- A person can import the same source into a new session after seeing its earlier final result; the one-shot guard applies per session.
- Group and temporal boundaries enforce partition membership, but cannot prove real-world predictor availability dates.
- The standard full-file exploration mode is separate from the protected study; it must not be treated as blinded model-selection evidence.

M4 should be accepted as fully complete only after the remaining desktop visual sequence is exercised successfully. The final regression set is clean; until desktop visual acceptance, the requested conservative verdict applies.

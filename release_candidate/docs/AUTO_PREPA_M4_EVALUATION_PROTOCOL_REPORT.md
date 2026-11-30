# M4 — Evaluation protocol completion

> Subsequent reserve-at-import closure work is documented in [AUTO_PREPA_M4_FINAL_CLOSURE_REPORT.md](AUTO_PREPA_M4_FINAL_CLOSURE_REPORT.md). The limitations and verdict below describe the earlier core implementation, before that closure work.

## Initial gap analysis

M1 already reserved source positions for a deterministic 10% final holdout and kept the legacy export split at 20%. M3 already provided the custom KNN engine. Nested CV already created fresh preprocessing and model pipelines for inner and outer folds, with group and temporal CV support. The missing piece was a final fit and prediction stage: `/api/final-partition` returned positions only, while `/api/evaluate` and `/api/evaluate-nested` used the full file. Configured resampling was not applied inside the nested training folds. The React and Tkinter interfaces did not present an actual final-test result.

## Implemented protocol

The final worker first partitions raw, target-eligible source rows. It supports row, group, and temporal splits, validates disjoint positions, and applies an optional temporal gap before the test. Development CV receives only reserved development rows, while its reported positions refer to the original file. The selected configuration is chosen by mean *inner-search* scores across outer folds; outer-validation and final-test metrics do not enter that choice. A new pipeline is fitted on all development rows, then predicts the original final-test rows once. The result includes actual targets, predictions, metrics, class support for classification, selected features, dataset/protocol/configuration fingerprints, split metadata, seed, CV structure, source positions, resampling metadata, status, and warnings. Numeric metrics are not rounded in the API.

The existing export split remains 20% by default and is independent of the 10% final evaluation reservation. A zero temporal gap preserves existing M1 protocol fingerprints. Recipe and artifact versions did not change.

Resampling runs after a fresh fold-local preprocessor and before classifier fitting, using the shared `rebalance` function and its project-owned KNN donor index. Inner and outer validation and final-test rows never enter `rebalance`. The worker reports original validation/test row counts and the resampling profile for each inner fit, outer refit, and final development fit separately. `class_weight` is explicitly rejected by nested/final evaluation because the model-family wide sample-weight contract is not implemented; it is not silently treated as applied. Resampling with sparse output is also rejected because the current shared resampler requires a dense feature frame.

## Interfaces and invalidation

The API stores a session reservation and requires the same protocol for final evaluation. Once a final result succeeds, another final run or reservation in that session is rejected. The result is written atomically to a server-owned JSON file and is available from `/api/final-result/{session_id}` while the session remains valid. Subsequent exploratory and nested CV requests use the development reservation; incompatible group or temporal exploratory requests are rejected instead of silently using a row split. Reconfiguring the target or task clears the reservation. The React panel shows pending, invalidated, running, and completed states separately from Nested CV and checks returned dataset fingerprint, protocol fingerprint, final row positions, and prediction length before displaying final metrics. It can export the result JSON; its score formatter preserves significant digits. Tkinter exposes a separate final evaluation dialog for row/group/temporal reservation, uses the same Python worker and WebOptions contract, checks whether the source and options changed during the run, and displays the completed snapshot with both CV and final metrics labeled. Its result dialog can save the complete JSON artifact.

## Files changed for M4

| Area | Files |
| --- | --- |
| Protocol and fold fitting | `protocol_contracts.py`, `nested_cv.py` |
| Contracts and endpoints | `web_contracts.py`, `web_processing.py`, `api_server.py` |
| Interfaces | `frontend/src/api.ts`, `frontend/src/NestedEvaluation.tsx`, `app_preprocess.py` |
| Tests | `tests/integration/test_m4_final_evaluation.py`, `tests/unit/test_protocol_contracts.py`, `frontend/src/NestedEvaluation.test.tsx` |

## Verification

Focused direct worker tests cover deterministic classification, independently recomputed accuracy, regression MAE, group isolation, temporal gap and ordering, source-position preservation, reserved rows absent from development CV, SMOTE/local validation row counts, Custom KNN effective settings, and dataset fingerprint invalidation. A final-test sentinel test instruments every `AutoPreprocessor.fit` call and confirms that the held-out sentinel never enters an inner, outer, or final-development fit. A temporal exploratory test verifies that the timestamp is split metadata, not a predictor. The HTTP integration test covers upload, configure, reserve, final evaluation, stored result retrieval, and rejection of a second final run. The React tests cover reservation/result matching, stale-result rejection, and the pending state without fabricated metrics.

Verification completed on 28 November 2026:

| Check | Result |
| --- | --- |
| M1, M2, M3, nested CV, resampling and M4 non-HTTP regression set | 80 passed. |
| Focused follow-up checks for protocol fingerprint, metric validity, temporal predictor exclusion and final evaluation | 6 passed across the focused runs. |
| Additional sparse-resampling and final-test sentinel checks | 3 passed across targeted runs. |
| Inner-resampling metadata and nested determinism follow-up | 2 passed. |
| Final HTTP endpoint, persistence and one-shot guard | 1 passed. |
| Existing KNN HTTP regression checks | 2 passed. |
| React suite | 55 passed across 10 files. |
| TypeScript and production build | Passed (`npm run build`); Vite emitted a large-chunk advisory. |
| Python compilation and whitespace | Passed. |

The Python regression set ran before the last narrow metadata and validation edits; the affected cases were rerun in the focused follow-up checks.

## Remaining limitations

- Existing descriptive EDA and legacy preprocessing/export flows still operate on their established full-file or 20% export semantics. The final protocol must be reserved before using model-development evidence. The UI instructs this, but prior exploratory work on the same file cannot be undone. These legacy flows are not evidence for the final model choice.
- Group-aware and temporal splits ensure group disjointness or chronological ordering, but they cannot verify when every predictor became available in the real world.
- The browser and Tkinter final dialogs were not exercised in a complete visual end-to-end run. API, component, contract, and direct-worker checks cover their logic; visual interaction remains to be checked manually.
- A one-shot session guard prevents repeated final evaluation within a session. It cannot prevent a person from importing the same source as a new session and using the previous test result to revise a model.

## Acceptance status

The final worker's partition, fold fitting, train-only SMOTE, final fit, and actual final-test metrics are implemented and covered by the tests above. M4 should **not yet be declared fully complete** as a blinded end-to-end study: the normal Web and Tkinter paths can show full-file descriptive evidence before the final reservation. That earlier evidence may influence a user's recipe or model choice, and code cannot undo it after the fact. A separate reserve-at-import workflow that keeps test rows out of all subsequent exploratory views is still needed for that stronger guarantee. The final dialogs also need a complete visual interaction check.

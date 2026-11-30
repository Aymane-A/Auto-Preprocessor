# AutoPrépa KNN frontend integration and UX audit

## Initial findings

M3 already exposed KNN in the nested CV model list, with three React fields for neighbor count, metric, and weights. The model factory and nested API already used the custom Python engine. The per-column preprocessing editor and Tkinter used the same Python parameter parser, but both presented KNN settings as a comma-separated text field. The React editor did not show which columns used KNN, did not retain a field draft when switching imputation methods, and gave little guidance about numeric versus categorical constraints. Switching away from a non-KNN model in nested CV cleared its JSON configuration. The exploratory model comparison offered KNN with fixed backend defaults but no way to send KNN settings or display the effective ones.

## Improvements and affected UI

| Area | Change |
| --- | --- |
| Nested CV model form | Reuses a compact KNN field group for classifier and regressor, keeps settings when switching model families, validates before submission, and displays the requested and fold-selected settings alongside actual backend metrics. |
| Exploratory model comparison | Offers the same KNN settings and sends them in `model_params`; its result shows the effective values returned by Python, or “indisponibles” when absent. Other model families still send no model settings. |
| Per-column preprocessing editor | Replaces the KNN text field with neighbor, distance, and weighting controls; shows columns currently using KNN; preserves a draft when switching methods; explains that numeric KNN columns share settings while categorical KNN columns can differ and need a numeric predictor. |
| Tkinter editor | Keeps the shared parser and comma-format entry, adds constraint-specific help, preserves per-action drafts, and clarifies that the model-family dropdown is context for recommendations. Tkinter does not run a model evaluation UI. |

The UI configures Python only. It does not calculate neighbors or predictions. KNN model defaults remain 3 neighbors, Euclidean distance, uniform weights; imputation defaults remain 5, Euclidean, uniform. All other preprocessing actions and model families retain their existing paths.

## Files changed for this audit

| File | Purpose |
| --- | --- |
| `frontend/src/KnnSettings.tsx`, `frontend/src/KnnSettings.test.tsx` | Shared typed controls, defaults, validation, text conversion, and payload tests. |
| `frontend/src/NestedEvaluation.tsx` | Model switching, grouping, task labels, and backend-result summaries. |
| `frontend/src/StepEditor.tsx`, `frontend/src/labels.ts`, `frontend/src/style.css` | Per-column KNN editing, method-draft persistence, column summary, copy, and responsive styling. |
| `frontend/src/AdvancedSettings.tsx`, `frontend/src/api.ts`, `frontend/src/useWorkflow.ts`, `frontend/src/main.tsx` | Exploratory KNN controls, exact API payload, and result display. |
| `web_contracts.py`, `api_server.py`, `web_processing.py`, `model_evaluation.py` | Validate and carry exploratory KNN parameters to the existing custom model factory; return the effective values. |
| `app_preprocess.py` | Desktop help and per-action parameter draft preservation. |
| `tests/unit/test_knn_frontend_contract.py`, `tests/integration/test_web_parity.py` | Backend, desktop/parser, per-column, and HTTP endpoint checks. |

## Parity and compatibility

React serializes a selected imputation setting such as `3, manhattan, distance`, which `parse_step_parameters` converts to `n_neighbors=3`, `metric=manhattan`, and `weights=distance` in both web and Tkinter flows. The backend still enforces shared numeric KNN settings and permits independent categorical settings. The exploratory API accepts an optional `model_params` object only for KNN; an omitted object uses the original three-neighbor default. Non-KNN response fingerprints keep their original inputs. No recipe or artifact version changed.

## Verification and limits

Verification completed on 28 November 2026:

| Check | Result |
| --- | --- |
| Python unit and protocol integration tests | 33 passed (`test_knn_frontend_contract.py`, `test_custom_knn.py`, `test_protocol_contracts.py`, `test_protocol_execution.py`). |
| HTTP endpoint checks | 2 passed, including nondefault KNN settings and invalid metric rejection. |
| Frontend suite | 53 passed across 10 files. |
| TypeScript and production build | Passed via `npm run build`; Vite reported only the existing large-chunk advisory. |
| Whitespace | `git diff --check` passed. |

The browser displayed the built import page, but its file-chooser operation stalled and the browser session expired before the KNN configuration screens could be reached. Responsive layout and live switching were therefore checked by component structure, CSS breakpoints, and state tests, not by a completed end-to-end visual run. Tkinter’s model-family choice remains recommendation context; it does not offer a classifier/regressor training form.

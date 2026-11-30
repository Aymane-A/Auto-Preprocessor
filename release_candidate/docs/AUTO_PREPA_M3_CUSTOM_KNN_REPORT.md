# M3 — AutoPrépa custom KNN implementation report

## Architecture and behavior

`custom_knn.py` owns the exact brute-force `NeighborIndex` shared by `CustomKNNClassifier`, `CustomKNNRegressor`, and `CustomKNNImputer`. Distances are computed in bounded query/training blocks and neighbors are ranked by `(distance, training-row position)`. Supported metrics are Euclidean and Manhattan; supported weighting is uniform or inverse distance. A zero-distance neighborhood gives weight only to zero-distance donors. Class labels have stable sorted order. Classification votes tie first by summed distance of contributing donors, then class order. Regression directly computes weighted means. No production KNN estimator delegates its search, vote, aggregation, or imputation to sklearn.

The imputer fits only on training rows. It preserves observed cells, excludes each training row as its own donor in `fit_transform`, and selects donors observed for the target column. If no row shares an observed feature with a query, it uses the training median or lexically tied training mode. A completely missing categorical target uses `__MISSING__`; a completely missing numeric target raises a clear error. Numeric predictors are standardized from training statistics for categorical imputation. The existing numeric multivariate path retains its own training-only standardization and passes already standardized values to the shared imputer.

## Integration and files

| File | M3 change |
| --- | --- |
| `custom_knn.py` | Shared exact index and three estimators, parameter and memory validation, deterministic serialization state. |
| `model_evaluation.py` | Existing `knn` model factory now returns the project classifier/regressor. |
| `auto_preprocessor.py` | Existing numeric multivariate imputation uses the project imputer; opt-in categorical KNN runs before existing encoders and on transform; legacy fitted sklearn KNN imputer artifacts migrate at load. |
| `nested_cv.py`, `web_contracts.py` | KNN model settings are validated and the server controls the distance memory budget; each fold constructs and fits its own model. |
| `app_preprocess.py`, `web_processing.py` | Shared desktop/web per-column KNN parser and report accept neighbors, metric, and weights; selected numeric KNN columns must share settings. |
| `frontend/src/NestedEvaluation.tsx` | Typed KNN neighbor, metric, and weight controls for nested evaluation. |
| `resampling.py` | Existing SMOTE donor lookup uses the same project index with explicit self-exclusion. |
| `tests/unit/test_custom_knn.py`, `frontend/src/NestedEvaluation.test.tsx` | Focused core, parity, integration, serialization, migration, fold isolation, and web-contract checks. |
| `benchmark_custom_knn.py` | Reproducible local-data benchmark. |

The React preprocessing editor and Tkinter editor both use the existing shared backend parameter parser. Default model `k` remains 3; default imputer `k` remains 5. Recipe and artifact schema versions remain unchanged because KNN settings fit the existing per-column override and model-parameter contracts. On load, a legacy fitted sklearn KNN imputer is converted from its stored donor matrix; missing or incompatible fitted state raises an error. Existing non-KNN artifacts retain their load path.

## Verification

The focused tests cover both metrics, exact position ties, chunk parity, voting, probabilities, zero-distance behavior, multi-output regression, numeric parity against sklearn on selected no-tie examples, categorical donors and fallbacks, train-only fitting, joblib reload, old-artifact conversion, existing model factory, nested fold train size, and configuration validation. Results: 21 focused engine and numeric multivariate tests passed; 9 SMOTE tests passed; 20 scientific nested CV tests passed; 15 web parity cases passed, including the KNN HTTP evaluation endpoint; 23 M1/M2 protocol and feature engineering regression tests passed; 48 frontend tests passed, including the KNN request contract; the TypeScript/Vite production build passed. The isolated worker's actual `web_processing.evaluate` function also returned the expected two KNN fold scores on a 64-row sample. The HTTP suite required execution outside the sandbox because the sandbox blocks TestClient startup and localhost sockets.

## Measured performance and limits

`python benchmark_custom_knn.py` on `data/fraud_signal_demo.csv` with 800 training rows, 200 prediction rows, two numeric features, five neighbors, and a 4 MiB distance budget measured:

| Operation | Wall time | Python traced peak |
| --- | ---: | ---: |
| Classifier fit | 0.004 s | 0.06 MiB |
| Predict 200 rows against 800 donors | 0.352 s | 2.23 MiB |
| Imputer fit | 0.011 s | 0.08 MiB |
| Impute 800 rows, 80 missing cells | 0.223 s | 3.26 MiB |

These are one-run local measurements, not scale guarantees. Exact brute-force search grows with query count, training count, and feature width. The input matrix itself must fit the configured dense conversion budget. The block budget bounds distance intermediates, but Python `tracemalloc` does not measure every native-library allocation. Sparse model input is converted to dense only when it fits that budget. Unknown categorical predictor values receive a distinct mismatch code; categorical targets fall back to the training mode if no comparable donor exists.

# AutoPrépa 1.1.0

This release builds on `v1.0.0` with two read-only review panels, an
experimental advisor, and a set of post-release stabilization fixes. The
`release_candidate/` directory remains the frozen v1.0.0 snapshot and does
not contain these changes.

## Added

- **Dataset Diagnosis (M8.1).** A deterministic report computed only from
  training data (from the reserved development partition in a protected
  session). It aggregates missingness, exact duplicates, IQR outliers,
  identifier and leakage signals, class imbalance, and target association,
  and ranks findings by documented review thresholds. It does not train a
  model or change any pipeline choice. Optional interpretation by local
  Ollama (`qwen3.5:9b`) is rejected if it adds numeric or certainty claims;
  the deterministic findings are kept either way. The report shows at most
  100 findings and requests interpretation for at most five.
  See [M8.1 report](docs/M8_1_DATASET_DIAGNOSIS_VALIDATION_2026-12-02.md).
- **Pipeline Explainer (M8.2).** A read-only list of the configured
  operations in the engine's real execution order, marked `configured` or
  `fit_dependent`, with deterministic checks for task-incompatible class
  rebalancing, overlapping selection lists, unknown source references,
  target-dependent steps without a target, and invalid Feature Engineering
  outputs. Optional local interpretation receives only opaque operation IDs
  and fixed codes, never rows, column names, targets, or predictions. It never
  consumes a protected final result.
  See [M8.2 report](docs/M8_2_PIPELINE_EXPLAINER_VALIDATION_2026-12-03.md).
- **Pipeline Advisor and Ordinal Advisor (experimental).** Train-scoped,
  reviewable suggestions for the existing pipeline configuration, and opt-in
  advice on the order of ordinal categories. This work has no published
  validation report yet and should be treated as experimental.

## Fixed

From the [post-release stabilization report](docs/POST_RELEASE_STABILIZATION_2026-11-30.md):

- Selection preview no longer fails when every column is kept raw.
- A protected import can no longer submit an automatic task; the interface
  now requires an explicit classification or regression choice.
- Fisher's exact p-value is no longer displayed beside a chi-square statistic
  as if both came from the same test.
- Unreadable train-sample text and misaligned Nested CV controls were fixed.
- Unexpected worker errors are logged with a traceback internally while the
  API returns a generic, user-safe message.
- Structured per-step choices, such as an explicit KNN imputer, no longer
  cause HTTP 422 in selection preview.
- A failed preview-image save in the desktop application now shows an
  actionable error and keeps the preview open. The protected final-evaluation
  JSON Save As, the item deferred in v1.0.0, was completed through the real
  Windows dialog and its contents matched the committed result.

## Validation

- Python: full suite on a fresh clone of the release commit, **719 passed,
  3 skipped, 0 failed** in 28 min 57 s on 2026-12-09 (Windows, Python 3.13).
  The 3 skips are tests that need the optional Titanic dataset, which is not
  shipped.
- Frontend: **74 tests passed in 17 files** on the same clone, with `npm ci`
  and a successful production build.

## Limitations

- Windows 10/11 and Python 3.13 are the validated environment.
- Ollama and MLflow are optional local services. Local CPU inference can be
  slow, and the Encoding Assistant handles at most five columns per request.
- In live acceptance runs, the local model's interpretation for Dataset
  Diagnosis was rejected by the no-new-numeric-claims guard, and for Pipeline
  Explainer the model did not answer within the request. In both cases the
  deterministic results were preserved. A successful live interpretation for
  these two panels is not claimed.
- The Pipeline Advisor and Ordinal Advisor are experimental.
- Recommendations are statistical guidance, not a guarantee of predictive
  performance or scientific validity.
- Larger real datasets and broader responsive visual coverage were not part of
  the stabilization checks.
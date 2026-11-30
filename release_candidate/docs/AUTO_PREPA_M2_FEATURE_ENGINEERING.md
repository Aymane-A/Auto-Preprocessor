# AutoPrépa — M2 Feature Engineering implementation

## Scope and placement

`feature_engineering.py` owns a versioned `FeatureEngineeringConfig` and a fitted scikit-learn-compatible `FeatureEngineer`. `AutoPreprocessor` runs this stage after cleaning, imputation, scaling, date/text extraction and category encoding, including out-of-fold supervised encodings, and before its existing feature selector. Existing date extraction, text vectorization, rare-category grouping, categorical encoding and missing-value logic remain in their fitted `AutoPreprocessor` branches and are configured through the existing per-column choices. The FE recipe adds numeric operations on their intermediate numeric outputs.

Raw rows are split before fitting. Web export and selection preview fit on their train partition. Nested CV creates a fresh `AutoPreprocessor`, including FE, for each inner candidate and outer refit. Final holdout rows remain excluded by the M1 raw-row partition contract; M2 does not score them. The target and group split identifier must be absent from predictor input. A recipe that refers to a removed or nonnumeric intermediate column fails clearly.

## Supported recipe

```json
{"version":1,"operations":[
  {"id":"age_band","kind":"numeric_bin","inputs":["age"],"output":"age_band","params":{"strategy":"quantile","bins":5}},
  {"id":"price_per_person","kind":"arithmetic","inputs":["price","people"],"output":"price_per_person","params":{"operator":"divide","zero":"zero"}},
  {"id":"joint_signal","kind":"interaction","inputs":["age","people"],"output":"joint_signal","params":{"operator":"multiply"}}
]}
```

Operations run in list order and append one output each. Input columns refer to retained numeric intermediate columns; raw names are normalized using the existing `AutoPreprocessor` name mapping. Outputs cannot collide with an existing or previous output. IDs and outputs are unique. Interactions cannot repeat the same unordered input set. At most 64 operations and 16 inputs per interaction are accepted. The generated dense width is checked with the existing `check_dense_allocation` budget before materialization.

`numeric_bin` supports train-fitted quantile and uniform boundaries (2–32 requested bins) and fixed, strictly increasing finite edges (1–31 edges). Repeated quantile boundaries collapse deterministically. Values below/above the learned range receive the extreme bin; missing/nonfinite values receive `-1`. The existing preprocessing stage normally imputes missing values first. Arithmetic supports add, subtract, multiply and divide. Divide by zero either yields zero or raises according to `zero`; nonfinite results (including missing arithmetic operands and overflow) raise instead of silently entering selection. `interaction` multiplies 2–16 distinct numeric columns and also rejects nonfinite output. These operations are unsupervised; FE does not accept target labels as inputs.

The web `WebOptions.feature_engineering` field uses a typed, bounded Pydantic contract and exposes its schema through `/api/capabilities`. React has a dedicated stage before preview and selection. Its editor updates the shared options and clears stale results; its train-only preview displays the backend recipe, intermediate schema and generated sample. Tkinter provides the same numeric operation families in its parameters tab and passes the same recipe through `Options.engine_options` and `build_config`. The existing per-column controls in both interfaces continue to configure date, text and rare-category processing.

## Recipe and artifact compatibility

Effective recipes now use schema version 2 and include the FE configuration in both the preprocessing snapshot and the dedicated ordered operation list. Fingerprints change when operations change. Version 1 recipes are accepted only with their original empty FE list; unsupported versions and nonempty version 1 lists fail. Joblib artifacts now use schema version 3. Loading version 2 M1 artifacts restores an empty FE stage and checks their original recipe and fingerprint; version 1 legacy artifacts retain their prior compatibility path. Joblib files must still be trusted input.

## Deferred work and limits

Group aggregation is rejected with a specific message because safe cross-row provenance and cross-fitting are not yet available. Target aggregation and target encoding as new FE operations are outside M2. Existing supervised category encoding retains its out-of-fold training behavior. FE outputs are dense numeric columns with a projected width budget; existing text and category branches keep their sparse behavior where configured. A configured source removed by existing preprocessing will raise during FE fitting; the user must choose a retained numeric intermediate output.

The historical live loopback HTTP check remains unverified in this managed sandbox. A direct socket request failed with `WinError 10013` even though the isolated worker ran successfully; direct route and processing tests cover the application path, but do not establish live transport behavior.

## Verification in this workspace

- M1 baseline before implementation: 13 passed.
- Affected Python preprocessing, protocol, web selection and nested CV suite: 178 passed, 2 warnings.
- Broader Python suite with five `TestClient` files excluded: 469 passed, 33 warnings. The unrestricted run was stopped after reaching a `TestClient` test that stalled in this sandbox.
- Final targeted FE, protocol, preview and fold-local tests: 24 passed, 1 warning.
- Frontend Vitest: 48 passed across 9 files. TypeScript and production Vite build: passed.
- No Hotel Booking Demand file was present in the repository, so integration used small deterministic fixtures.

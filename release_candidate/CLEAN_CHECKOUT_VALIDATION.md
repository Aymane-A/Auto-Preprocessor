# Clean-checkout validation

Date: 2026-11-24

## Result

**Functional validation: PASS for the web application on Windows / Python 3.13.**
The isolated copy installed its dependencies, ran the frontend suite, built
the production frontend, started the backend, and processed independent CSV
and XLSX datasets through the browser workflow. The full Python suite had one
non-reproduced 120-second worker timeout; the exact test passed on a focused
rerun, as detailed below.

**Public-release readiness: BLOCKED.** No project `LICENSE` is present. The
three bundled demo/test CSVs have been replaced with documented, deterministic
synthetic fixtures, resolving their external-data redistribution concern.
Do not publish until the owner selects and authorizes a code license.

## Isolation and environment

- Validation used a separate directory copy containing only the proposed
  release files; it did not import code or data from the original checkout.
- The proposed copy contained 90 files before this requested publication
  report was added. The Python virtual environment was kept outside that copy;
  `node_modules`, `frontend/dist`, and test caches were generated only inside
  the isolated copy and are ignored by its `.gitignore`.
- Python 3.13.15, Node.js 24.21.0, and npm 11.19.0 on Windows.
- `python -m pip check`: exit 0, `No broken requirements found.`

## Commands and evidence

Commands below were run from the isolated copy (the venv itself was stored
outside it to keep dependencies out of the proposed publication file set).

### Python

```powershell
py -3.13 -m venv <fresh-venv>
<fresh-venv>\Scripts\python.exe -m pip install -r requirements-dev.txt
<fresh-venv>\Scripts\python.exe -m pytest -q
```

- Dependency installation: exit 0; runtime and test dependencies installed
  from the isolated copy's manifests.
- Full suite: exit 1 — **591 passed, 3 skipped, 1 failed, 280 warnings** in
  36,910.85 s (10:15:10), per pytest. The failure was
  `test_web_api.py::test_demo_flow[fraud_signal_demo.csv-is_fraud-transaction_id-montant-scaling:MINMAX]`:
  the isolated `/api/eda/.../feature/montant` endpoint returned HTTP 504 at its
  configured 120-second worker limit.
- Follow-up: direct `feature_eda` on that fixture took 0.055 s. The exact
  failing API test passed in isolation: **1 passed, 1 warning in 37.08 s**.
  The timeout was not reproduced in the focused rerun; its cause is unknown,
  so the full-suite failure remains a reliability warning.
- The first collection attempt exited 2 because the candidate initially lacked
  scientific-test helper modules (`signal_check.py`,
  `audit_split_protocols.py`, and `compare_selection_real.py`). Those
  test-required helpers and their manifest dependency were added to the
  candidate; the full suite above is the final rerun.

### Frontend

```powershell
Push-Location frontend
npm ci
npm test -- --run
npm run build
Pop-Location
```

- `npm ci`: exit 0; lockfile install completed; npm reported 0 vulnerabilities.
- Vitest: exit 0 — **8 test files, 46 tests passed**.
- Production build: exit 0 — TypeScript check passed; Vite transformed 861
  modules and generated `frontend/dist`.
- Non-blocking output: npm warned that the `esbuild` install script was not
  covered by the current `allowScripts` list; Vite reported ignored
  `"use client"` directives and an `OrbitalScene` chunk above 500 kB. The build
  still completed successfully.

### Backend and browser workflow

- Started the isolated copy with `python serve.py`; `GET
  http://127.0.0.1:8000/` returned HTTP 200 and loaded the built UI.
- Browser flow 1: generated, non-bundled mixed CSV with **120 rows × 5
  columns**, binary string target `decision_label`, categorical and numeric
  predictors, and missing values. EDA reported 3.2% missing cells. The
  application completed preprocessing and reported **96 train rows and 24
  test rows**; the selection preview predicted 96 × 8 output columns.
- Browser flow 2: a separate generated, non-bundled mixed CSV with **100 rows
  × 5 columns**, numeric regression target `yield score`, different column
  names, and missing `sensor_reading` values. The application completed
  preprocessing and reported **80 train rows and 20 test rows**. The export
  view confirmed 80 × 7 train, 20 × 7 test, and 100 × 7 complete output; it
  retained the target and classified `subject_key` as an identifier.
- Switching files closed the first session and created a new one. The second
  file's target and regression task were used; no result from the first file
  appeared in the second export.
- Backend upload, config, EDA, analyze, selection-preview, preprocess, and
  report requests returned HTTP 200 for the exercised flows.
- The browser showed Three.js `THREE.Clock` deprecation warnings. No
  application page error or failed backend request was observed.
- The formal standalone Playwright `.cjs` scripts were **NOT RUN**: they
  depend on an undeclared hidden Playwright installation and a fixed Edge path,
  so they are excluded from the candidate. Manual browser-driven upload,
  processing, dataset switching, and export-view checks were performed as
  described above.
- The desktop Tkinter window was not manually launched. Python regression
  coverage passed, but this report does not claim a visual desktop test.

## Generalization evidence

The Python suite includes tests for multiclass classification,
unsupervised/no-target operation, regression, duplicate handling, missing
values, fold isolation, and unseen categories. The browser test additionally
used two independent datasets with non-project column names, mixed data types,
missing values, and different row counts. No bundled real-world dataset was
used by either browser flow.

The regression tests use the three bundled synthetic CSV fixtures. Their
generator, seeds, shapes, and hashes are documented in
`DATASET_PROVENANCE.md`; they contain no externally sourced records. Synthetic
provenance does not establish a license for the application code.

## Remaining limitations and release gates

1. Select and add an appropriate project license; none was invented.
2. Python dependency ranges are not a fully pinned Python lockfile; the
   successful installation records one clean resolution on the versions above,
   not a guarantee of identical future resolutions.
3. One full-suite API timeout was not reproduced by a focused test rerun; its
   cause remains unknown.
4. The standalone `.cjs` E2E harnesses and a manual desktop UI run remain
   unvalidated.

No files were staged, committed, or pushed.
# Historical validation record (2026-11-24)

This report describes the earlier candidate. Its file counts, test outcomes,
and licensing state are superseded by `M6_RELEASE_VALIDATION.md` and the current
`LICENSE`. It is retained as validation history.

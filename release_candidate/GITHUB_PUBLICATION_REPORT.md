# GitHub publication report

Date: 2026-11-24

## Decision

**BLOCKED for public publication.** The application and clean-checkout
workflows have been validated, but the project has no `LICENSE`. The owner
must choose and authorize a code license before publication. No license was
invented or added. Do not publish until this gate is resolved and a human
approves the release.

No files were staged, committed, or pushed. The candidate is a folder inside
the original working tree, not a separate Git repository. The original source
files were not edited as part of the candidate validation; release-specific
changes are confined to `release_candidate/`.

## Final candidate inventory

The final candidate has **91 files**. Before this report was added, it
contained 90 files. The authoritative file-by-file classification and runtime
dependency inventory are in
[RELEASE_INVENTORY.md](./RELEASE_INVENTORY.md); a second view of installation
and test evidence is in [CLEAN_CHECKOUT_VALIDATION.md](./CLEAN_CHECKOUT_VALIDATION.md).

The retained set consists of:

- Python runtime modules and entry points (`serve.py`, `api_server.py`, the
  shared processing, preprocessing, selection, evaluation, and resampling
  modules).
- Frontend source, its package manifest and lockfile, build configuration,
  and all eight Vitest test files.
- All 29 Python regression test files and required test support modules.
- Three deterministic synthetic CSV fixtures, their generator, and manifest.
- User documentation, fixture provenance, and release inventory/validation
  evidence.

No generated cache, virtual environment, `node_modules`, frontend build output,
local dataset, or log file was present in the candidate inventory. The
candidate `.gitignore` excludes these artifacts and local tables, while
explicitly allowing the three generated demo CSVs and Python requirements
files.

## Installation and application verification

Validation used an isolated Windows copy of the proposed release files and a
fresh virtual environment stored outside that copy. The environment was
Python 3.13.15, Node.js 24.21.0, and npm 11.19.0.

Commands used:

```powershell
py -3.13 -m venv <fresh-venv>
<fresh-venv>\Scripts\python.exe -m pip install -r requirements-dev.txt
<fresh-venv>\Scripts\python.exe -m pip check
<fresh-venv>\Scripts\python.exe -m pytest -q

Push-Location frontend
npm ci
npm test -- --run
npm run build
Pop-Location

<fresh-venv>\Scripts\python.exe serve.py
```

Results:

- Fresh Python dependency installation: **PASS**, exit 0.
- `pip check`: **PASS**, exit 0; `No broken requirements found.`
- Full Python suite: **FAIL**, exit 1 — 591 passed, 3 skipped, 1 failed, and
  280 warnings in 36,910.85 seconds (10:15:10), per pytest. The failure was
  `test_web_api.py::test_demo_flow[fraud_signal_demo.csv-is_fraud-transaction_id-montant-scaling:MINMAX]`:
  the isolated `/api/eda/.../feature/montant` request returned HTTP 504 at the
  configured 120-second worker limit.
- Follow-up evidence: direct `feature_eda` on the same fixture completed in
  0.055 seconds. The exact failing API test then passed in a focused rerun
  (1 passed, 1 warning in 37.08 seconds). This makes the full-suite timeout
  non-reproducible in isolation, but does not establish its cause; retain it as
  a performance/reliability warning rather than reporting the full suite as
  passing.
- Frontend `npm ci`: **PASS**, exit 0; lockfile installation completed and npm
  reported zero vulnerabilities.
- Frontend Vitest: **PASS**, exit 0; 8 test files and 46 tests passed.
- Frontend production build: **PASS**, exit 0; TypeScript check passed, Vite
  transformed 861 modules, and `frontend/dist` was generated.
- Windows README installation commands and built web-app launch were exercised
  from the isolated copy. The backend served the UI at
  `http://127.0.0.1:8000/` with HTTP 200.

Non-blocking frontend build output included an `esbuild` install-script
allowlist warning, ignored `"use client"` directives, and a JavaScript chunk
above 500 kB. The build completed successfully.

## Dataset import and processing tests

Two separately generated datasets, neither bundled with the project, were
uploaded through the browser UI and processed:

1. Mixed CSV classification: 120 rows × 5 columns, binary string target,
   numeric and categorical predictors, and missing values. The user selected
   the target and classification task; preprocessing completed with 96 train
   and 24 test rows.
2. Mixed XLSX regression: 100 rows × 5 columns, numeric target named
   `yield score`, different column names, and missing values. The user selected
   the target and regression task; preprocessing completed with 80 train and
   20 test rows, and the export view reported the expected 100-row combined
   output.

Both files used explicit targets and task types. Switching files cleared the
previous session's target/results. Upload, configuration, EDA, analysis,
selection-preview, preprocessing, and report requests returned HTTP 200 for
these flows.

The three bundled example/test CSVs are synthetic and generated locally by
`data/generate_demo_fixtures.py`; no external records are used. Current
manifest hashes match the checked-in files:

| Fixture | Shape | SHA-256 |
|---|---:|---|
| `data/churn_telecom_demo.csv` | 3,015 × 12 | `e06816f19e5dea8f776401dbd25848d1943d69caaa3f2d1d85c9fc7108dbeb82` |
| `data/fraud_signal_demo.csv` | 1,000 × 14 | `56b62e551ed10d8b1adb27bafcf8b58aa02dae8f5bfd6229853fb19b898cd0cd` |
| `data/immobilier_demo.csv` | 2,000 × 10 | `45e83a4e787bb96337f2a0345ab5f80ac339886d3651d20101fc6ffdccfbfa66` |

This verifies reproducible synthetic fixture provenance, not scientific
validity or real-world model performance.

## License and provenance

- **Code license:** absent. Owner authorization and license selection are
  required; this is the publication blocker.
- **Bundled data:** three project-generated synthetic fixtures; generation
  details and seeds are documented in
  [DATASET_PROVENANCE.md](./DATASET_PROVENANCE.md).
- No named real-world source dataset is bundled in the candidate. Existing
  provenance metadata for optional, separately sourced datasets does not
  grant redistribution rights.

## Security, privacy, and ignore review

Read-only scans of candidate files found no matches for credential/token
patterns, email addresses, or machine-specific home-directory paths. The
candidate ignore rules cover virtual environments, caches, logs, build
outputs, local tables, and credential/config files; explicit exceptions retain
only the three synthetic fixture CSVs. The parent checkout's read-only audit
found no ignored tracked files; `release_candidate/` itself has no Git
metadata.

The app is intended for trusted local inputs. Its worker limits do not sandbox
filesystem or network access; the README warns against treating it as a
security boundary or exposing the service publicly.

## Remaining limitations

- Do not publish without an owner-approved project code license.
- Python dependencies are specified by requirements files, not a fully pinned
  Python lockfile; the clean install verifies one resolution, not all future
  dependency resolutions.
- The standalone Playwright `.cjs` E2E scripts were **NOT RUN**; their hidden
  Playwright dependency and fixed Edge path are not portable. The browser
  workflows above were exercised separately.
- The Tkinter desktop UI was not manually visually tested.
- The full Python suite had one non-reproduced HTTP 504 timeout; see the exact
  evidence above. Do not describe the full suite as passing.
- Python 3.13.15 was the validated interpreter. The supported Windows setup
  and file-format limits are documented in `README.md`.

## Publication commands (not executed)

After the owner adds an authorized license, review this report, and approve
publication, first make a clean standalone copy of `release_candidate/`. Run
these commands from that copy's root—not from the original project root:

```powershell
git init -b main
git add -- .
git diff --cached --check
git status --short
git commit -m "Prepare minimal AutoPrepa GitHub release"
git remote add origin https://github.com/<OWNER>/Auto-Preprocessor.git
git push -u origin main
```

The staging command is intentionally scoped to the clean standalone candidate.
It must not be run in the original working tree, which contains unrelated
pre-existing modifications and untracked development artifacts. None of the
commands above has been run.
# Historical publication audit (2026-11-24)

This report describes the earlier candidate. Its missing-license finding was
resolved by the current `LICENSE`. The M6 candidate has not been published;
see `M6_RELEASE_VALIDATION.md` for its current validation state.

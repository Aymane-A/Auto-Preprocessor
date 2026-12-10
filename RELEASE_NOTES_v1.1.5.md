# AutoPrépa 1.1.5

This source release includes the accepted Protected Evaluation workflow that followed v1.1.0, plus the Step 06 explanation of its internal train/test split. Earlier v1.0.0 and v1.1.0 tags and the frozen `release_candidate/` snapshot remain unchanged.

## Changes since v1.1.0

- Protected import reserves final holdout rows by a row-aware, group-aware, or time-aware protocol. The reservation records the final row positions and protocol fingerprint.
- Development-only preprocessing, feature selection, Nested CV, and model selection exclude the reserved final rows. Development exports, including train provenance, exclude protected rows.
- Protected session state persists across backend restarts. Configuration freeze and session locks prevent later workflow changes from bypassing the reservation. Final evaluation is atomic and one-shot.
- Step 07 exposes the permitted development exports. The Protected and Standard browser workflows and focused API tests cover export isolation and restart recovery.
- In Protected Mode, Step 06 now labels its percentage **Part du test interne (%)**. Its 20% default, 1–50% range, and `test_size_pct` API contract are unchanged. This random internal split (stratified for classification) applies only to development exports and does not change the final holdout, which may use a time or group protocol. Standard Mode retains its label and behavior.
- The narrow Git ignore rules for local protected state and temporary compiler/test directories reduce Git status noise without changing runtime behavior.

## Capabilities carried forward

The source includes Feature Engineering, row/group/time split protocols, nested evaluation safeguards, the custom KNN classifier, regressor and imputer, optional local MLflow tracking, and the local Ollama Encoding Assistant. The v1.1.0 Dataset Diagnosis and Pipeline Explainer remain read-only. Pipeline Advisor and Ordinal Advisor remain experimental. See [v1.1.0 notes](RELEASE_NOTES_v1.1.0.md) for their original scope and limitations.

## Install the exact release

On Windows 10 or 11 with Python 3.13 and Node.js, use the tag rather than the moving `main` branch:

```powershell
git clone https://github.com/Aymane-A/Auto-Preprocessor.git
cd Auto-Preprocessor
git checkout v1.1.5
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
Push-Location frontend
npm ci
npm run build
Pop-Location
.\.venv\Scripts\python.exe serve.py
```

The Tkinter interface can be started with `.\.venv\Scripts\python.exe app_preprocess.py`. Ollama and MLflow are optional local services. No executable installer is bundled with this release candidate; GitHub's tag source archives are the intended distribution.

## Verification

The committed [9 December acceptance report](artifacts/AUTOPREPA_ACCEPTANCE_2026-12-09.md) records 730 Python passes, 75 frontend passes, a production build, and Protected and Standard browser workflows for the prior `4d2c097` source. Those results are historical evidence for that commit, not a fresh validation of this candidate. Candidate-specific verification on this release worktree (Windows, Python 3.13.15, Node.js 24.21.0):

- `python -m pytest -q tests/integration/test_protected_freeze_api.py tests/integration/test_protected_process_restart.py tests/unit/test_development_execution.py tests/scientific/test_resampling.py --basetemp=.pytest_tmp_release_v115`: **16 passed, 7 dependency warnings**. This includes the new 20%/30% internal-split regression: internal test rows changed from 13 to 20 while the reserved final row positions and protocol fingerprint stayed equal, and protected sentinels stayed out of development exports.
- `npm ci --offline`, `npm test -- --reporter=dot`: **77 passed in 17 files**. `npm run build`: TypeScript and Vite build passed, with existing Framer Motion directive and >500 kB chunk warnings.
- `node tests/e2e/protected_workflow_restart.cjs`: passed an isolated real-browser Protected workflow, including the 30% `test_size_pct` payload, development processing, model selection, freeze, backend restart recovery, one-shot final evaluation, and eight UI exports.
- `node tests/e2e/standard_mode_browser.cjs`: passed an isolated real-browser Standard workflow with processing, nested evaluation, final evaluation, and Step 07 exports.

These are focused candidate checks, not a rerun of the full Python suite or a clean-clone validation. The source and test files did not change after these checks; only release documentation was finalized.

## Limits

The browser evidence uses controlled local fixtures; performance and behavior on every real dataset are not established. The internal development split is random even when the independent final holdout is temporal or grouped. Ollama advice is optional and may fall back to deterministic results; MLflow is optional. Standard Mode does not offer the Protected Mode blind-holdout guarantee. Windows 10/11 and Python 3.13 are the validated platform stated by the earlier release documentation.

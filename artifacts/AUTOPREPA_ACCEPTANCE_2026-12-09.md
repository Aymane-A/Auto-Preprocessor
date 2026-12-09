# AutoPrépa — final acceptance, 9 December 2026

## Standard Mode timeout diagnosis

The original `page.waitForResponse` timeout had no saved request, console, page, or backend trace, so its precise cause cannot be proven retrospectively. In two instrumented reruns, the final button was enabled and clicked; the React UI sent `POST /api/evaluate-final` with the current session, dataset fingerprint, model settings, and reserved row protocol. Both responses were HTTP 200. The final rerun took 6.3 seconds. The endpoint and response predicate were correct. The UI had previously received HTTP 200 from `POST /api/final-partition`; no protected state was used. Backend logs corroborate the final request and response. No product regression or backend failure was reproduced.

**Classification:** timing/test-harness bound, plausible but not proven as the historical cause. The browser waiter allowed 30 seconds while the backend worker budget is 120 seconds. The harness now allows 130 seconds for this response only and still requires the browser action, the exact POST, HTTP 200, result validation, and UI downloads. It records requests, responses, console errors, page state, and backend logs on failure. The 404 console message is the expected initial `GET /api/final-result/{session_id}` before evaluation; all other Standard Mode API responses were 200.

## Verification commands

| Check | Exact command | Exit | Result | Warnings |
|---|---|---:|---|---|
| Focused backend, protection/restart/resampling | `python -m pytest -q tests/integration/test_protected_freeze_api.py tests/integration/test_protected_process_restart.py tests/unit/test_development_execution.py tests/scientific/test_resampling.py --basetemp=.pytest_tmp_acceptance_focused_elevated_20261209` | 0 | 15 passed, 0 failed, 0 skipped | 6 deprecations |
| Full backend | `python -m pytest -q --basetemp=.pytest_tmp_acceptance_full_20261209` | 0 | 730 passed, 0 failed, 0 skipped | 88 library/scientific warnings |
| Frontend | `npm test -- --reporter=dot` (from `frontend/`) | 0 | 75 passed in 17 files, 0 failed, 0 skipped | None reported |
| Production build | `npm run build` (from `frontend/`) | 0 | TypeScript and Vite build passed | Framer Motion `use client` directives ignored; one >500 kB chunk |
| Protected real-browser and backend restart | `node tests/e2e/protected_workflow_restart.cjs` | 0 | 1 complete browser workflow, 2 backend starts, 8 UI exports, no failed assertions | Expected transient protected-state 409s during lock contention |
| Standard Mode real-browser, final harness | `node tests/e2e/standard_mode_browser.cjs` | 0 | 1 complete browser workflow, 7 Step 07 exports plus nested/final JSON | Expected pre-evaluation final-result 404 |
| Export leakage | Included in protected browser command and focused backend command | 0 | 8 protected UI exports checked for sentinels, including provenance; 4 API export types checked in integration | None beyond above |
| Resampling provenance | Included in protected browser command and focused backend command | 0 | Random oversampling added 8 rows; provenance CSV contains 8 rows and no holdout sentinel | None beyond above |

Diagnostic command history: `node tests/e2e/standard_mode_browser.cjs` exited 1 before browser startup under sandboxed socket denial (0 tests, no test warnings); `python -m pytest -q tests/integration/test_protected_freeze_api.py tests/integration/test_protected_process_restart.py tests/unit/test_development_execution.py tests/scientific/test_resampling.py --basetemp=.pytest_tmp_acceptance_focused_20261209` was interrupted with exit 1 after no progress (count unavailable, no output warnings). An instrumented `node tests/e2e/standard_mode_browser.cjs` exited 1 after all workflow and export assertions because a generic console check counted the expected pre-evaluation 404 (1 browser workflow reached completion, 0 workflow assertion failures). The final harness distinguishes that expected probe, checks unexpected HTTP errors, and passes.

## Browser evidence

- [Standard Mode JSON](standard_browser_1796855596183/standard-browser-evidence.json): `POST /api/preprocess`, `/api/evaluate-nested`, `/api/final-partition`, and `/api/evaluate-final` all returned 200. Processing reported 80 input rows and 33 train + 15 test = 48 transformed rows; downloaded CSV counts matched. Final holdout had 8 rows. Seven Step 07 controls downloaded files with expected names; Excel files had ZIP signatures and the JSON report parsed. `request_failures` and page errors were empty. Four screenshots and backend logs are in the same directory.
- [Protected JSON](protected_browser_1796854763664/e2e-evidence.json): 8 holdout rows reserved before exploration; processing scope was 72 development rows; random oversampling added 8 rows. Selection and freeze succeeded, reload and real backend restart restored state, first final evaluation returned 200, repeat returned 409. A direct pre-freeze final request returned 409. Eight Step 07 controls downloaded files; train/test/full/provenance row counts were 65/15/80/8. No sentinel appeared in any applicable export, including XLSX, JSON, joblib, and provenance. Seven screenshots are in the same directory.

## Change review

The current product diffs expose `Content-Disposition` to the allowed development origin, retry only the idempotent protected-state GET on transient 409 for up to 20 attempts at 250 ms spacing, type the resampling response, count both synthetic and duplicated rows in the UI, and explain absent provenance when no resampling was applied. The retry does not issue a mutation, replace a lock, or alter the SQLite one-shot evaluation claim. Integration tests verify lock contention and recovery, prerequisite rejection, freeze tampering, and a successful one-shot evaluation. `git diff --check` found no whitespace errors. No product source was changed in this continuation; only the Standard Mode browser harness was improved.

## 13-criterion acceptance matrix

| # | Criterion | Status | Implementation, automated, and browser evidence |
|---:|---|---|---|
| 1 | Protected import | IMPLEMENTED AND VERIFIED | API stores protected flag; integration upload and browser `POST /api/upload?protected=1` returned 200. |
| 2 | Holdout reserved before exploration | IMPLEMENTED AND VERIFIED | Config reserves final positions; integration and browser show rows 72–79 reserved before EDA. |
| 3 | Feature selection exclusively on development data | IMPLEMENTED AND VERIFIED | Protected selection passes reservation to worker; integration and browser selection returned 200 on 72 development rows. |
| 4 | Functional development-only Step 06 processing | IMPLEMENTED AND VERIFIED | `/api/process-development` and worker use reservation; focused test and browser show 72 input rows and no holdout sentinels. |
| 5 | Step 07 after processing | IMPLEMENTED AND VERIFIED | Browser opened Step 07 and downloaded eight protected files after processing. |
| 6 | Development exports exclude holdout rows | IMPLEMENTED AND VERIFIED | Integration API and browser sentinel checks, including provenance, Excel, JSON, and joblib, passed. |
| 7 | Model selection uses development only | IMPLEMENTED AND VERIFIED | Protected selection route requires processed reserved session; browser nested result uses 72 development rows and no protected sentinel. |
| 8 | Final evaluation succeeds | IMPLEMENTED AND VERIFIED | Protected and Standard Mode browser `POST /api/evaluate-final` returned 200; protected result has 8 holdout rows. |
| 9 | Successful final evaluation cannot repeat | IMPLEMENTED AND VERIFIED | Backend SQLite claim plus integration and browser repeat requests return 409. |
| 10 | Reload, direct API, and restart cannot bypass protection | IMPLEMENTED AND VERIFIED | Browser reload/restart restored frozen state; pre-freeze direct API and post-evaluation repeat returned 409; restart integration passed. |
| 11 | Standard Mode remains operational | IMPLEMENTED AND VERIFIED | Separate browser workflow completed processing, nested CV, final evaluation, and seven Step 07 downloads; standard route remained `/api/preprocess`. |
| 12 | Backend and frontend regressions pass | IMPLEMENTED AND VERIFIED | 730 backend and 75 frontend tests passed; production build passed. |
| 13 | Real-browser E2E verifies both workflows | IMPLEMENTED AND VERIFIED | Both Playwright/Edge harnesses exited 0 with screenshots, network facts, and structured JSON. |

**Acceptance:** READY for the tested local workflows. No critical protection requirement remains unverified in these fixtures.

## Remaining limitations by impact

| Limitation | Confidentiality | Integrity | Availability | Usability |
|---|---|---|---|---|
| Original 30-second Standard Mode timeout lacked historical trace; two reruns passed and the waiter now matches the worker budget. | None observed | None observed | Intermittent browser-test timing remains possible on slower hosts | Test duration may grow to 130 seconds before timeout |
| Standard Mode intentionally permits exploration before its optional final reservation. | No protected guarantee in Standard Mode by design | Final estimate may reflect earlier exploration choices | None | UI warns users to reimport in Protected Evaluation for a blind study |
| Initial final-result probe returns 404 before evaluation. | None | None | None | One expected browser console resource message |
| Full suite and build emit dependency, scientific-edge, and bundle-size warnings. | None demonstrated | None demonstrated | Large bundle may affect slow clients | Build/dependency maintenance remains |
| Browser fixtures are synthetic and local. | Real-world data patterns remain untested | Generalization to every dataset is unproven | Environment-specific failures remain possible | None |

No commit, push, tag, release, or `release_candidate/` modification was made.

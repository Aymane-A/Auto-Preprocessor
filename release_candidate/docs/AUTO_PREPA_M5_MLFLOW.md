# M5 — Optional local MLflow tracking

Tracking is disabled by default. Install the optional dependency with
`python -m pip install -r requirements-mlflow.txt` after the normal application
requirements. The ordinary install and application startup do not import MLflow.

Enable **Enregistrer les métriques dans MLflow** in the React Nested CV panel or
Tkinter final evaluation dialog. The API also accepts `tracking: {"enabled": true,
"experiment_name": "AutoPrépa"}` on `/api/evaluate`, `/api/evaluate-nested`, and
`/api/evaluate-final`. Advanced API callers may provide `backend_dir`, an absolute
local directory. The default is `%LOCALAPPDATA%/AutoPrepa/mlflow` on Windows or
`~/.local/share/AutoPrepa/mlflow` elsewhere. The directory contains `tracking.db`
and `artifacts/`. HTTP/remote tracking URIs are not accepted. No MLflow server is
needed to record runs. If desired, launch an MLflow UI separately and bind it to
loopback with this SQLite backend.

Each successful evaluation logs a single run identified by its dataset and
configuration fingerprints and evaluation kind. Repeated logging of the same
completed result reuses the finished run. The adapter logs allowlisted scalar
metrics under `cv.*`, `nested_cv.*`, `development.*`, or `final_holdout.*`, plus a
small `evaluation_summary.json` containing those metrics and safe metadata. It
includes bounded KNN settings when the completed result supplies them. It
does not log target labels, feature names, rows, predictions, scores by row,
model files, raw data, or arbitrary configuration strings. The official final
result is atomically saved before tracking starts; a tracking failure has its own
status and leaves that result available through `/api/final-result/{session_id}`.
Tkinter records only after its completed result enters desktop state. Neither UI
uses tracking metrics for configuration selection. The Tkinter result window
shows the finished MLflow run ID when tracking succeeds.

The response's `tracking.status` is `disabled`, `logged`, `unavailable`, `invalid`,
or `failed`. `run_id` is present only for a finished tracked run. The adapter
does not retry failed logging automatically. Retry by evaluating a new eligible
session or using the adapter with an already completed result; the final holdout
endpoint remains one-shot. Local storage survives web session expiry. This M5
implementation does not include an in-app run comparison or MLflow UI server.

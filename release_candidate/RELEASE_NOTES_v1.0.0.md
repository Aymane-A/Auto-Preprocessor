# AutoPrépa 1.0.0

This is the first versioned release. The version follows the existing
`frontend/package.json` and `release_candidate/frontend/package.json` value
of `1.0.0`. The release archive contains the validated, self-contained
`release_candidate` tree.

## Included

- M4 protected final evaluation: reserve the holdout before development
  analysis, use nested CV for development, and evaluate the final configuration
  once per protected session. The result remains retrievable after tracking
  errors.
- M5 optional local MLflow integration for completed CV and final-holdout
  summaries. Tracking is disabled by default and uses an allowlisted local
  store; ordinary preprocessing works without MLflow.
- M7 local Encoding Assistant through Ollama with `qwen3.5:9b`. It provides
  reviewable advice from aggregate training metadata and applies accepted
  choices through the existing encoders. Ordinary encoding remains available
  when Ollama or the model is unavailable. No model is downloaded by the app.
- Feature Engineering recipes, the project-owned configurable KNN engine,
  feature selection, and the existing preprocessing workflows.

## Install and run

Windows 10/11 and Python 3.13 are the validated environment. For the web
interface, use Node.js 20.19+ or 22.12+ and npm. In the release archive,
install `requirements.txt`, then run `npm ci` and `npm run build` in `frontend`.
Start the web app with `python serve.py` or the desktop app with
`python app_preprocess.py`. The repository source tree splits web dependencies
into `requirements-web.txt`; install it after the root `requirements.txt`.

For MLflow, install `requirements-mlflow.txt` separately. For M7, install and
run Ollama locally and make `qwen3.5:9b` available. Neither component is
needed for standard preprocessing.

## Validation and limitations

The release candidate passed 673 Python tests with 2 skips requiring an
excluded optional Titanic dataset, 57 frontend tests, a clean locked frontend
install and production build, real local MLflow Nested CV/final-holdout
tracking, real local Ollama inference, and ZIP integrity checks. See
`M6_RELEASE_VALIDATION.md` in the archive for exact evidence.

The M4 Tkinter JSON save dialog opened visually, but destination selection,
Save confirmation, and resulting file verification remain a deferred visual
acceptance item. Local CPU inference can be slow; the assistant handles at
most five columns per request. MLflow and Ollama are optional local services.
The package includes only three project-generated demo CSVs; independently
sourced datasets with unverified redistribution rights are excluded.

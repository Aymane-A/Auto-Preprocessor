# AutoPrepa

**Release version: 1.0.0.** See [release notes](RELEASE_NOTES_v1.0.0.md).

**Local, leakage-aware preprocessing for tabular machine-learning datasets: a scikit-learn-compatible Python module with a browser interface and a Tkinter desktop app.**

AutoPrepa (repository name: `Auto-Preprocessor`; environment variables use the `AUTOPREP_` prefix) is a university engineering project. It inspects a tabular dataset, recommends a preprocessing pipeline per column, lets you review and adjust it, and exports a fully numeric dataset together with the fitted preprocessor and a report.

It supports supervised classification and regression as well as unsupervised preprocessing, and works on different datasets without dataset-specific code.

## Why AutoPrepa?

- **No data leakage by design.** The preprocessor is fitted on the training split only. Target encoding uses out-of-fold values on the training data, and every cross-validation comparison refits the preprocessor inside each fold.
- **Automatic type detection.** Identifiers, constants, binary, ordinal, numeric, low- and high-cardinality categorical, date/time, and free-text columns each get an appropriate treatment.
- **Explainable decisions.** Every dropped column, detected type, and transformation is recorded in a report.
- **Leakage warnings.** Columns that predict the target far better than all others are flagged, or dropped on request.
- **Honest evaluation.** The benchmark compares against a standard scikit-learn pipeline with paired statistics, and includes a shuffled-target sanity check.

## Features

- Import CSV, TSV, TXT, XLSX, XLS, JSON, and Parquet files.
- Inspect missing values, distributions, outliers, duplicates, correlations, and relationships to a selected target.
- Review and modify per-column preprocessing recommendations.
- Configure imputation, scaling, outlier handling, categorical and text encoding, feature selection, and class-imbalance handling.
- Compare preprocessing configurations using cross-validation, including nested evaluation options.
- Define feature-engineering recipes and use the project-owned configurable KNN engine.
- Reserve a protected final holdout, run nested CV on development data, and evaluate the final configuration once.
- Optionally record safe evaluation summaries in a local MLflow store.
- Optionally request local encoding advice from Ollama using `qwen3.5:9b`.
- Export transformed training, testing, and full datasets, along with reports and the fitted preprocessor.
- Run the web interface or the Tkinter desktop application locally.

Recommendations are statistical guidance, not a guarantee of predictive performance or scientific validity. Evaluate the resulting workflow using a split appropriate to the data and an independent validation protocol.

## Requirements

- Windows 10 or Windows 11
- Python 3.13 (currently validated version)
- Node.js 20.19+ or 22.12+, and npm (only for the web interface)

Python runtime dependencies are in `requirements.txt`, development and testing dependencies in `requirements-dev.txt`, and frontend dependencies are locked in `frontend/package-lock.json`.
MLflow is optional and installed separately with `requirements-mlflow.txt`.
The Encoding Assistant requires a separately installed, running Ollama service
with the local `qwen3.5:9b` model. AutoPrepa never downloads the model.

## Installation and Launch

### 1. Clone the repository

```powershell
git clone https://github.com/Aymane-A/Auto-Preprocessor.git
cd Auto-Preprocessor
```

### 2. Set up the Python environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For optional local MLflow tracking, run `python -m pip install -r requirements-mlflow.txt`.
Ordinary preprocessing and encoding do not require MLflow or Ollama.

If PowerShell blocks activation, skip it and call the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py
```

### 3. Install and build the frontend

```powershell
Push-Location frontend
npm ci
npm run build
Pop-Location
```

### 4. Start the web application

```powershell
python serve.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Press `Ctrl+C` in the terminal to stop the server.

### Desktop application (Tkinter)

No frontend build is needed:

```powershell
python app_preprocess.py
```

## Import and Prepare a Dataset

1. Select a local dataset in the Import step.
2. Choose supervised mode and select a target column (classification or regression), or choose unsupervised mode when no target is available.
3. Review the exploratory analysis and preprocessing recommendations.
4. Configure the pipeline and inspect the preview.
5. Run preprocessing.
6. Download the transformed data and reports from the export step.

Dataset files are processed by the local service and are not uploaded to a remote application service. The web server binds to `127.0.0.1` by default.

## Use as a Python Module

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from auto_preprocessor import AutoPreprocessor

df = pd.read_csv("my_file.csv")
y = df.pop("my_target")
df_train, df_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, stratify=y, random_state=42
)

prep = AutoPreprocessor(task="classification")   # or "regression", or "auto"
X_train = prep.fit_transform(df_train, y_train)  # out-of-fold target encoding
X_test = prep.transform(df_test)

print(prep.report())
```

Always call `fit_transform` on the training data and `transform` on the test data.

## Historical Benchmark Results

Protocol: cross-validation with the preprocessor refitted inside each fold, identical raw columns and splits for every approach, and a shuffled-target check to detect leakage. The approaches compared are a naive baseline, a standard scikit-learn pipeline (median imputation, scaling, One-Hot), AutoPrepa, and AutoPrepa with leaky columns dropped.

<!-- Verify these figures against resultats/rapport.md after your last benchmark_multi.py run before publishing. -->

| Finding | Detail |
|---|---|
| Random Forest | On par with the standard pipeline on 9 of 10 datasets |
| Linear models, clear gain | `california_housing`: RMSE 0.8714 → 0.7187 |
| Linear models, within noise | `diabetes`, `breast_cancer`, `pima`, `wine` |
| Slight loss | `adult` (-0.007) and `credit_g` (-0.010 linear, -0.024 Random Forest) |
| Leakage detected | `Titanic`: the `boat` column leaks the target; RF AUC = 0.8551 once dropped |
| Shuffled target | Scores fall to chance level everywhere: no leakage in the pipeline |

The gain is mainly for linear models with outliers and skewed features; for tree-based models it is small. Full details are generated by `benchmark_multi.py`.

## Supported Formats and Limits

### File formats

| Format | Details |
|---|---|
| CSV, TSV, TXT | Comma, semicolon, tab, and pipe separators are detected. UTF-8 and Latin-1 encodings are tried. |
| XLSX | Read using `openpyxl`. |
| XLS | Read using `xlrd`. |
| JSON | Read as a pandas table. |
| Parquet | Read using `pyarrow`. |

Macro-enabled XLSM files are not accepted by the web uploader. Save them as XLSX before importing.

### Resource limits

| Resource | Default limit |
|---|---:|
| Web upload size | 200 MiB |
| Expanded Excel archive size | 300 MiB |
| Excel archive entries | 10,000 |
| Per-entry Excel compression ratio | 1,000 |
| Parquet rows | 2,000,000 |
| Parquet uncompressed size | 300 MiB |
| Worker memory | 2 GiB |
| Worker timeout | 120 seconds |
| Desktop input size | 100 MiB |

Web limits can be adjusted with `AUTOPREP_MAX_TABLE_MB`, `AUTOPREP_WORKER_MB`, and `AUTOPREP_TIMEOUT_SECONDS`. They are intended for trusted local workloads and do not guarantee that a large dataset fits in available memory. Wrapper-based feature-selection methods are intentionally bounded and can be much slower than filter methods.

## Known Limitations

- Encoding Assistant advice is limited to five columns per request. Local CPU inference can take about a minute; an unavailable Ollama service or model is reported while the normal encoders remain available. Review advice before applying it.
- The protected final evaluation can be executed only once per session. M4 JSON save-dialog visual acceptance remains deferred until it is exercised in the desktop UI.
- A column that legitimately leaks the target is dropped automatically only when at least 10 candidate columns exist; otherwise it is only flagged.
- Leakage detection tests columns one at a time, so leakage spread across several columns is not detected.
- Preprocessing cannot create signal: if features and target are unrelated, scores stay near chance.
- On small datasets with few positives, uninformative date, identifier, or high-cardinality columns add noise and can lower performance. Remove them beforehand if they have no business meaning.
- A "regression" task requested on a text target (for example "Yes"/"No") is converted to classification with a warning.

## Testing

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

See `M6_RELEASE_VALIDATION.md` for results run against this release candidate.

Frontend tests and build:

```powershell
Push-Location frontend
npm ci
npm test
npm run build
Pop-Location
```

## Demo and Dataset Provenance

The `data` directory contains deterministic, project-generated synthetic demo and test fixtures. They contain no sourced customer or property records and are not required to import or process your own datasets.

```powershell
python data/generate_demo_fixtures.py
```

See [`DATASET_PROVENANCE.md`](DATASET_PROVENANCE.md) for details. Common dataset files are ignored by Git: keep personal inputs under `local_datasets/` or `datasets/`, not in the demo fixture directory.

## Troubleshooting

| Problem | What to check |
|---|---|
| The page does not load | Confirm `npm run build` completed and the server is running at `http://127.0.0.1:8000`. |
| Port 8000 already in use | Stop the other process using the port, then restart `python serve.py`. |
| Upload rejected | Check the file extension, size, readability, and the configured limits. |
| Timeout or memory limit | Reduce the dataset size or adjust the local worker limits for a trusted workload. Never expose the service to a network to bypass limits. |
| Excel or Parquet import fails | Install the matching dependency: `openpyxl` (XLSX), `xlrd` (XLS), `pyarrow` (Parquet). |
| PowerShell activation denied | Use the `.venv\Scripts\python.exe` commands from the installation section. |
| Install or build errors | Confirm Python 3.13 and Node.js 20.19+ or 22.12+. |

## Security and Local Processing

AutoPrepa is designed for local processing. The API listens on loopback by default and handles uploads in worker processes with memory and time limits. These limits do not restrict worker filesystem or network access, and they do not make hostile files safe.

- Use trusted input files.
- Keep the service bound to `127.0.0.1`.
- Do not expose the application on a public interface without a separate security review.
- Use a separately restricted environment for untrusted datasets.
- The exported fitted preprocessor (`.joblib`) relies on `pickle`: only load preprocessor files that you generated yourself or obtained from a source you trust, since loading one can execute arbitrary code.

**Local processing is not a security sandbox.**

## Project Status

AutoPrepa is an evolving university engineering project. Its goal is to make tabular preprocessing more transparent, configurable, and reproducible, while keeping data preparation separate from model evaluation. Scientific validity depends on the dataset, the preprocessing configuration, the model, and the evaluation protocol.

Feedback, bug reports, and suggestions are welcome.

## License

See the [`LICENSE`](LICENSE) file. Check it before redistributing or reusing the software.

---

**Developed by [Aymane A.](https://github.com/Aymane-A)** · [Repository](https://github.com/Aymane-A/Auto-Preprocessor)

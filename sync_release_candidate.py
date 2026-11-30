"""Synchronize the curated release tree from this repository's source tree.

Run from any directory with ``python sync_release_candidate.py``. Demo CSVs and
their provenance manifest are intentionally owned by the release tree.
"""

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parent
RELEASE = (ROOT / "release_candidate").resolve()
if RELEASE.parent != ROOT or not RELEASE.is_dir():
    raise RuntimeError("The existing release_candidate directory was not found")

RUNTIME = {
    "api_server.py", "app_preprocess.py", "audit_split_protocols.py",
    "auto_preprocessor.py", "compare_selection_real.py", "custom_knn.py",
    "encoding_assistant.py", "experiment_tracking.py", "feature_engineering.py",
    "feature_selection.py", "fold_safe_selection.py", "isolated_processing.py",
    "model_evaluation.py", "nested_cv.py", "prepare_scientific_data.py",
    "protocol_contracts.py", "resampling.py", "serve.py", "signal_check.py",
    "statistical_profile.py", "web_contracts.py", "web_processing.py",
}
CONFIG = {
    "LICENSE", "RELEASE_NOTES_v1.0.0.md", "pytest.ini", "requirements-mlflow.txt",
    "frontend/index.html", "frontend/package.json",
    "frontend/package-lock.json", "frontend/tsconfig.json",
}
DOCS = {
    "AUTO_PREPA_M1_PROTOCOL_CONTRACTS.md",
    "AUTO_PREPA_M2_FEATURE_ENGINEERING.md",
    "AUTO_PREPA_M3_CUSTOM_KNN_REPORT.md",
    "AUTO_PREPA_M4_EVALUATION_PROTOCOL_REPORT.md",
    "AUTO_PREPA_M4_FINAL_CLOSURE_REPORT.md",
    "AUTO_PREPA_M5_MLFLOW.md",
    "AUTO_PREPA_M7_ENCODING_ASSISTANT.md",
    "AUTO_PREPA_KNN_FRONTEND_UX_AUDIT.md",
}


def copy(relative: Path) -> None:
    source = ROOT / relative
    target = RELEASE / relative
    if not source.is_file() or not target.resolve().is_relative_to(RELEASE):
        raise RuntimeError(f"Unsafe or missing source: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


# Keep release-specific, synthetic-data assertions from the existing candidate.
portable_path = RELEASE / "test_workflow_e2e_consistent.py"
if not portable_path.exists():
    portable_path = RELEASE / "tests/integration/test_workflow_e2e_consistent.py"
portable_workflow = portable_path.read_bytes()

for name in sorted(RUNTIME | CONFIG):
    copy(Path(name))
for name in sorted(DOCS):
    copy(Path("docs") / name)
release_m7 = RELEASE / "docs/AUTO_PREPA_M7_ENCODING_ASSISTANT.md"
m7_text = release_m7.read_text(encoding="utf-8")
validation_heading = "## Validation locale du 29 novembre 2026"
release_note = (
    "Les résultats ci-dessous concernent le jeu de démonstration de l'arbre source.\n"
    "Le candidat M6 contient des fichiers de démonstration synthétiques différents;\n"
    "sa validation réelle du 30 novembre et ses dimensions sont consignées dans\n"
    "`../M6_RELEASE_VALIDATION.md`.\n\n"
)
if release_note not in m7_text:
    release_m7.write_text(m7_text.replace(validation_heading,
        validation_heading + "\n\n" + release_note), encoding="utf-8")
for source in sorted((ROOT / "frontend" / "src").rglob("*")):
    if source.is_file():
        copy(source.relative_to(ROOT))
for source in sorted((ROOT / "tests").rglob("test_*.py")):
    copy(source.relative_to(ROOT))
copy(Path("tests/integration/validate_m7_real_local.py"))

# The source test accidentally edits a nonexistent Age column in the housing
# demo. Retain the release test's correct column and truthful synthetic label.
housing_path = RELEASE / "tests/scientific/test_feature_selection_scientific.py"
housing = housing_path.read_text(encoding="utf-8")
housing = housing.replace("changed.loc[valid.index, \"Age\"] = 1e6", "changed.loc[valid.index, \"surface_m2\"] = 1e6")
housing = housing.replace("test_real_housing_independent_external_split_and_unknown_category", "test_synthetic_housing_demo_independent_external_split_and_unknown_category")
housing = housing.replace("Use a tracked real dataset, including missing values and a new category.", "Use the local demo fixture with missing values and a new category.")
housing_path.write_text(housing, encoding="utf-8")

workflow_path = RELEASE / "tests/integration/test_workflow_e2e_consistent.py"
workflow_path.write_bytes(portable_workflow)

# Remove only known legacy, flat test duplicates after all new tests exist.
for old in sorted(RELEASE.glob("test_*.py")):
    old.unlink()

print(f"Synchronized {len(RUNTIME)} Python source files, {len(DOCS)} milestone documents, frontend/src, and the current tests tree.")
print("Retained release-owned synthetic demo datasets and portable test adaptations.")

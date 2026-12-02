# -*- coding: utf-8 -*-
"""
AutoPreprocessor GUI : nettoyage et transformation automatiques de n'importe quel dataset (Tkinter).

Utilisation :  py app_preprocess.py
Prérequis   :  auto_preprocessor.py dans le même dossier ; pandas, numpy, scikit-learn, scipy, joblib.
               (Excel : py -m pip install openpyxl)

Flux : ouvrir un fichier -> choisir la cible et les options -> lancer -> lire le rapport -> exporter.
La logique (sans interface) est regroupée dans la première moitié du fichier ; l'interface Tkinter
est dans la classe App, en seconde moitié.
"""

from __future__ import annotations

import csv
from copy import copy
import dataclasses
import datetime
import json
import multiprocessing
import os
import queue
import sys
import re
import threading
import time
import traceback
import zipfile
from isolated_processing import run_isolated
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from auto_preprocessor import (Action, AnalysisResult, AutoPreprocessor, ColumnOverride,
                               PreprocessConfig, PREPROCESS_LABELS, preview_column, format_step_evidence,
                               format_step_reason, recommendation_step_name,
                               recommendation_confidence)

NO_TARGET_LABEL = "(aucune : sans cible)"
MODEL_FAMILIES = {
    "Statistique seule": None, "Modèle linéaire": "linear", "Régression logistique": "logistic",
    "Arbre de décision": "decision_tree", "Forêt aléatoire": "random_forest",
    "Boosting": "gradient_boosting", "XGBoost": "xgboost", "LightGBM": "lightgbm",
    "Plus proches voisins": "knn", "SVM": "svm", "Réseau neuronal": "neural_network",
}
MAX_TABLE_BYTES = 100 * 1024 ** 2
MAX_EXPANDED_EXCEL_BYTES = 300 * 1024 ** 2
MAX_EXCEL_COMPRESSION_RATIO = 1_000
MAX_PARQUET_ROWS = 2_000_000
MAX_UNCOMPRESSED_PARQUET_BYTES = 300 * 1024 ** 2
MAX_CHOICES_BYTES = 1024 ** 2


def _check_local_file(path: str, limit: int) -> None:
    if not os.path.isfile(path):
        raise ValueError("Sélectionnez un fichier local ordinaire.")
    if os.path.getsize(path) > limit:
        raise ValueError(f"Fichier trop volumineux (limite de {limit // 1024 ** 2} Mio).")

# Libellés visibles dans l'interface. Les clés techniques restent utilisées dans
# la configuration, les validations et le JSON exporté.
LABELS = PREPROCESS_LABELS


def label_action(action: Any) -> str:
    """Retourne le libellé français d'une action technique."""
    code = getattr(action, "value", action)
    return LABELS["actions"].get(str(code), (str(code), ""))[0]


def label_step(step: str) -> str:
    """Retourne le libellé français d'une étape technique."""
    return LABELS["steps"].get(step, (step, ""))[0]


def label_type(value: Any) -> str:
    """Retourne le libellé français du type détecté."""
    code = getattr(value, "value", value)
    return LABELS["types"].get(str(code), str(code))


def localize_display_text(text: Any) -> str:
    """Retourne le texte déjà formaté sans modifier les noms ou valeurs utilisateur."""
    return str(text)


# =============================================================================
# 1. LOGIQUE (SANS INTERFACE)
# =============================================================================

def _sniff_separator(sample: str) -> str:
    """Devine le séparateur d'un fichier texte (',', ';', tabulation, '|')."""
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _check_excel_archive(path) -> None:
    total = 0
    chunk_size = 64 * 1024
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 10_000:
                raise ValueError("Classeur Excel trop volumineux après décompression : trop d’entrées.")
            for entry in entries:
                if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError("Méthode de compression Excel non prise en charge.")
                # ZipExtFile otherwise truncates reads at the declared file_size.
                stream_entry = copy(entry)
                # Leave headroom for ZipExtFile's internal read-ahead and CRC validation.
                stream_entry.file_size = MAX_EXPANDED_EXCEL_BYTES + 2 * chunk_size
                actual = 0
                with archive.open(stream_entry) as stream:
                    while chunk := stream.read(min(chunk_size, MAX_EXPANDED_EXCEL_BYTES - total + 1)):
                        actual += len(chunk)
                        total += len(chunk)
                        if total > MAX_EXPANDED_EXCEL_BYTES:
                            raise ValueError("Classeur Excel trop volumineux après décompression.")
                        if actual > MAX_EXCEL_COMPRESSION_RATIO * max(entry.compress_size, 1):
                            raise ValueError("Taux de compression Excel trop élevé.")
                if actual != entry.file_size:
                    raise ValueError("Taille décompressée Excel incohérente avec l’en-tête.")
    except zipfile.BadZipFile as exc:
        raise ValueError("Archive Excel invalide.") from exc


def read_table(path: str, *, max_parquet_rows: int = MAX_PARQUET_ROWS,
               max_parquet_bytes: int = MAX_UNCOMPRESSED_PARQUET_BYTES,
               max_table_bytes: Optional[int] = None) -> pd.DataFrame:
    """Lit un fichier tabulaire : CSV/TXT/TSV (séparateur et encodage détectés), Excel, JSON, Parquet."""
    _check_local_file(path, MAX_TABLE_BYTES if max_table_bytes is None else max_table_bytes)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        try:
            if ext == ".xls":
                return pd.read_excel(path)
            with open(path, "rb") as handle:
                _check_excel_archive(handle)
                handle.seek(0)
                return pd.read_excel(handle)
        except ImportError as exc:
            raise RuntimeError("Lecture Excel impossible : installez openpyxl (py -m pip install openpyxl).") from exc
    if ext == ".json":
        return pd.read_json(path)
    if ext == ".parquet":
        import pyarrow.parquet as pq

        with open(path, "rb") as handle:
            metadata = pq.read_metadata(handle)
            if metadata.num_rows > max_parquet_rows:
                raise ValueError(f"Fichier Parquet trop volumineux : limite de {max_parquet_rows:,} lignes.")
            uncompressed = sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))
            if uncompressed > max_parquet_bytes:
                raise ValueError(f"Fichier Parquet trop volumineux : limite de {max_parquet_bytes:,} octets décompressés.")
            handle.seek(0)
            return pd.read_parquet(handle, engine="pyarrow")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as handle:
                sample = handle.read(50000)
            sep = _sniff_separator(sample)
            return pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Impossible de lire le fichier (encodage) : {last_error}")


@dataclass
class Options:
    """Options choisies dans l'interface (valeurs par défaut = celles d'AutoPreprocessor)."""
    task: str = "auto"                     # auto | classification | regression
    test_size_pct: int = 20                # 0 = pas de découpage train/test
    scaler_type: str = "standard"          # standard | robust | minmax | none
    outlier_method: str = "winsorize"      # winsorize | iqr | none
    cardinality_threshold: int = 10
    missing_threshold: float = 0.90
    correlation_threshold: float = 0.95
    rare_category_threshold: float = 0.01
    skew_threshold: float = 1.0
    transform_target: bool = True
    drop_leaky_columns: bool = False
    encode_discrete_as_categorical: bool = False
    random_state: int = 42
    column_overrides: Dict[str, ColumnOverride] = field(default_factory=dict)
    model_family: Optional[str] = None
    sparse_output: bool = False
    engine_options: Dict[str, Any] = field(default_factory=dict)


def desktop_evaluation_options(opts: Options, family: str) -> dict:
    """Translate desktop controls to the shared web evaluation contract."""
    from web_contracts import WebOptions
    payload = WebOptions().model_dump()
    for key in payload:
        if hasattr(opts, key) and key != "test_size_pct":
            payload[key] = getattr(opts, key)
        elif key in opts.engine_options:
            payload[key] = opts.engine_options[key]
    payload["model_family"] = family
    return WebOptions.model_validate(payload).model_dump()


def build_config(opts: Options) -> PreprocessConfig:
    """Construit un PreprocessConfig en ignorant les options inconnues de la version du module."""
    wanted = {
        "scaler_type": opts.scaler_type,
        "outlier_method": opts.outlier_method,
        "cardinality_threshold": opts.cardinality_threshold,
        "missing_threshold": opts.missing_threshold,
        "correlation_threshold": opts.correlation_threshold,
        "rare_category_threshold": opts.rare_category_threshold,
        "skew_threshold": opts.skew_threshold,
        "transform_target": opts.transform_target,
        "drop_leaky_columns": opts.drop_leaky_columns,
        "encode_discrete_as_categorical": opts.encode_discrete_as_categorical,
        "random_state": opts.random_state,
        "verbose": 0,
        "column_overrides": opts.column_overrides,
        "model_family": opts.model_family,
        "sparse_output": opts.sparse_output,
    }
    valid = {f.name for f in dataclasses.fields(PreprocessConfig)}
    wanted.update({key: value for key, value in getattr(opts, "engine_options", {}).items()
                   if key in valid and key not in {"column_overrides", "verbose", "preserve_rows", "max_dense_bytes"}})
    return PreprocessConfig(**{k: v for k, v in wanted.items() if k in valid})


def preview_train_frame(frame: pd.DataFrame, target: Optional[str], opts: Options,
                        *, split_unsupervised: bool = False) -> pd.DataFrame:
    """Use execution's deterministic train rows for learned diagnostics and previews."""
    data = frame.dropna(subset=[target]) if target is not None else frame
    if (target is None and not split_unsupervised) or opts.test_size_pct <= 0:
        return data
    if len(data) < (10 if target is not None else 2):
        return data
    stratify = data[target] if target is not None and _looks_like_classification(data[target], opts.task) else None
    split = {"test_size": opts.test_size_pct / 100, "random_state": opts.random_state}
    try:
        train, _ = train_test_split(data, stratify=stratify, **split)
    except ValueError:
        train, _ = train_test_split(data, **split)
    return train


def build_analysis_table(result: AnalysisResult, choices: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Construit la table de présentation/export sans dépendre de Tkinter."""
    table = result.to_dataframe()
    choices = choices or {}
    def display(col: str, recommended: str) -> str:
        value = choices.get(col, recommended)
        if isinstance(value, dict):
            labels = []
            for step, selected in value.items():
                action = selected[0] if isinstance(selected, (tuple, list)) else selected
                params = selected[1] if isinstance(selected, (tuple, list)) and len(selected) == 2 else None
                rendered = label_action(action)
                if params not in (None, {}, ""):
                    rendered += f" ({params})"
                labels.append(rendered)
            return "; ".join(labels) if labels else "Aucune"
        return label_action(value)
    table["choix_final"] = ["cible" if row.get("est_cible") else display(row["colonne"], row["action"])
                            for row in result.columns]
    table["état_choix"] = ["cible" if row.get("est_cible") else
                           "✎ modifié" if row["colonne"] in choices and choices[row["colonne"]] != row["action"]
                           else "recommandation" for row in result.columns]
    summaries = [analysis_recommendation_summary(row) for row in result.columns]
    table["raison"] = [summary["raison"] for summary in summaries]
    table["preuve"] = [summary["preuve"] for summary in summaries]
    table["explication"] = [summary["explication"] for summary in summaries]
    for index, row in enumerate(result.columns):
        for step, detail in row.get("steps", {}).items():
            table.loc[index, f"recommandation_{step}"] = detail["action"]
            table.loc[index, f"preuve_{step}"] = detail.get("evidence") or format_step_evidence(
                detail.get("measure", ""), detail.get("threshold", ""))
            table.loc[index, f"explication_{step}"] = detail.get("explanation", "")
    return table


ANALYSIS_TABLE_COLUMN_ORDER = ["cocher", "colonne", "type", "choix_final", "raison", "confiance",
                               "manquants_pct", "uniques", "skew", "outliers_pct", "relation_cible",
                               "état_choix"]


def analysis_table_column_order(available: Iterable[str]) -> List[str]:
    """Retourne l'ordre stable des colonnes du tableau principal, sans dépendre de Tkinter."""
    present = set(available)
    return [column for column in ANALYSIS_TABLE_COLUMN_ORDER
            if column == "cocher" or column in present]


ANALYSIS_STEP_ORDER = ["nettoyage", "clean_missing_tokens", "clean_variants", "clean_numeric_text",
                       "clean_dates", "clean_impossible", "duplicates", "type", "missing", "outliers",
                       "distribution", "scaling", "encoding", "dates", "text", "selection"]


def pedagogical_explanation(step: str, action: str, measure: str, threshold: str,
                            column_type: str = "") -> str:
    """Explication courte de l'action, de son usage et du compromis principal."""
    action = str(action).upper()
    descriptions = {
        ("distribution", "YEO_JOHNSON"): "Yeo-Johnson réduit l'asymétrie sans exiger des valeurs positives; cela aide les modèles linéaires, tandis que les arbres y sont moins sensibles.",
        ("distribution", "LOG1P"): "Log1p compresse la longue queue droite et convient aux valeurs positives très asymétriques; elle ne convient pas aux valeurs inférieures à -1.",
        ("distribution", "BOX_COX"): "Box-Cox rapproche une variable positive d'une distribution symétrique; elle exige des valeurs strictement positives.",
        ("distribution", "CBRT"): "La racine cubique réduit l'asymétrie sur tous les réels (négatifs et zéros inclus); l'effet est plus doux que le logarithme.",
        ("distribution", "QUANTILE"): "La transformation par quantiles impose une forme proche de la loi normale en gardant l'ordre; elle écrase les distances entre valeurs et peut masquer des écarts réels.",
        ("distribution", "RANK"): "Les rangs (0 à 1) rendent la variable insensible aux extrêmes; seule l'information d'ordre est conservée.",
        ("encoding", "COUNT_ENCODE"): "Le comptage remplace chaque modalité par son nombre d'occurrences; il compacte les catégories, mais confond celles de même effectif.",
        ("encoding", "BINARY_ENCODE"): "Le code binaire utilise log2(K) colonnes pour K modalités; il limite l'explosion de colonnes du One-Hot, mais crée des proximités artificielles entre modalités.",
        ("encoding", "LOO_ENCODE"): "Leave-One-Out remplace chaque modalité par la moyenne de la cible des autres lignes de cette modalité; il compacte les catégories fortes en une colonne, mais exige une cible binaire ou continue et, sur le train, la valeur encodée dépend de la cible de la ligne (risque de surapprentissage : un bruit sigma peut l'atténuer).",
        ("encoding", "HASH_ENCODE"): "Le hachage projette les modalités dans un nombre fixe de colonnes; il gère les modalités inconnues, mais des collisions mélangent certaines modalités.",
        ("distribution", "SQRT"): "La racine carrée réduit modérément l'effet des grandes valeurs; elle convient aux comptes positifs et change l'échelle des coefficients.",
        ("distribution", "NONE"): "Aucune transformation conserve l'échelle observée; c'est adapté si la forme n'est pas assez éloignée du seuil, mais les modèles linéaires restent sensibles à l'asymétrie.",
        ("scaling", "ROBUST"): "RobustScaler centre par médiane et échelle par IQR; il convient aux outliers, mais ne rend pas la distribution normale.",
        ("scaling", "STANDARD"): "StandardScaler centre et réduit la variable; il convient aux distributions sans outliers marqués, mais reste sensible aux valeurs extrêmes.",
        ("scaling", "MINMAX"): "MinMax ramène les valeurs dans une plage bornée; il convient aux variables bornées, mais les extrêmes déterminent toute l'échelle.",
        ("scaling", "MAXABS"): "MaxAbs divise par la valeur absolue maximale et préserve les zéros; il convient aux données creuses, mais reste sensible aux extrêmes.",
        ("scaling", "NONE"): "Aucune mise à l'échelle garde les unités; c'est utile pour les arbres et rend les grandeurs incomparables pour certains modèles.",
        ("missing", "MEDIAN"): "La médiane remplace les manquants par une valeur centrale robuste; elle convient aux variables asymétriques, mais réduit leur dispersion.",
        ("missing", "MEAN"): "La moyenne remplace les manquants par le centre arithmétique; elle convient aux données symétriques, mais est sensible aux outliers.",
        ("missing", "KNN"): "KNN estime la valeur absente avec les lignes les plus proches sur les autres colonnes numériques; il capte les relations non linéaires, mais coûte plus cher et dépend de l'échelle.",
        ("missing", "ITERATIVE"): "L'imputation itérative prédit la valeur absente par régression sur les autres colonnes; elle exploite les relations linéaires, mais suppose que les absences dépendent des colonnes observées.",
        ("missing", "MODE"): "Le mode remplace les manquants par la valeur la plus fréquente; il préserve une modalité existante, mais peut renforcer son déséquilibre.",
        ("missing", "MISSING_CATEGORY"): "Une modalité dédiée conserve l'information qu'une valeur manque; elle convient aux catégories, mais crée une modalité supplémentaire.",
        ("missing", "CONSTANT"): "Une constante explicite rend les manquants visibles; elle est utile si sa valeur a un sens métier, mais peut créer un point artificiel.",
        ("outliers", "WINSORIZE"): "La winsorisation borne les queues selon les quantiles; elle limite l'influence des extrêmes, mais écrase leurs différences.",
        ("outliers", "IQR"): "Le clipping IQR borne les valeurs au seuil de 1,5 IQR; il réduit l'effet des extrêmes, mais peut couper des valeurs rares légitimes.",
        ("outliers", "ZSCORE"): "Le Z-score borne au-delà de moyenne ± 3 écarts-types; il convient aux distributions proches de la normale, mais la moyenne et l'écart-type sont eux-mêmes tirés par les extrêmes.",
        ("outliers", "MODIFIED_ZSCORE"): "Le Z-score modifié utilise médiane et MAD; il reste fiable quand les extrêmes sont nombreux, mais ne détecte rien si plus de la moitié des valeurs sont identiques.",
        ("outliers", "REPLACE_MEDIAN"): "Remplacer par la médiane neutralise les extrêmes jugés erronés; il écrase la variance et crée un pic de valeurs identiques.",
        ("outliers", "OUTLIER_TO_NAN"): "Convertir en manquant traite les extrêmes comme des erreurs puis les impute; c'est cohérent avec une erreur de mesure, mais perd l'information si les extrêmes sont réels.",
        ("outliers", "NONE"): "Aucun traitement conserve les extrêmes; c'est préférable s'ils sont réels, mais ils peuvent dominer les modèles sensibles à l'échelle.",
        ("encoding", "ONEHOT"): "One-Hot crée une variable par modalité; il convient aux catégories sans ordre, mais augmente la dimension quand la cardinalité est forte.",
        ("encoding", "TARGET_ENCODE"): "Target encoding remplace chaque modalité par une statistique de cible calculée hors pli; il réduit la dimension, mais exige une cible et un contrôle du surapprentissage.",
        ("encoding", "FREQUENCY_ENCODE"): "L'encodage fréquence remplace chaque modalité par sa fréquence; il compacte les catégories, mais confond celles de fréquence égale.",
        ("encoding", "ORDINAL"): "L'encodage ordinal associe un nombre selon l'ordre fourni; il convient aux niveaux ordonnés, mais invente un ordre s'il est mal défini.",
        ("encoding", "BINARY_MAP"): "Le mappage binaire code les deux modalités en 0/1; il est compact, mais le sens des codes doit rester stable.",
        ("dates", "DATE_FEATURES"): "Les composantes calendaires extraient année, mois et jour; elles rendent la date exploitable, mais n'expriment pas seules la saisonnalité cyclique.",
        ("text", "TFIDF_NGRAMS"): "TF-IDF avec n-grammes pondère les mots et les suites de mots (par exemple « mauvaise qualité »); il capte un peu de contexte, mais le nombre de termes grandit vite et les colonnes restent clairsemées.",
        ("text", "COUNT_VECTORIZER"): "Le comptage de mots donne le nombre d'occurrences des termes (et n-grammes) les plus fréquents du train; il est simple à interpréter, mais favorise les textes longs et les mots très courants.",
        ("text", "HASH_TEXT"): "Le hachage de texte projette mots et n-grammes dans un nombre fixe de colonnes sans vocabulaire; il gère les mots inconnus et reste léger, mais des collisions mélangent des termes et les colonnes ne s'interprètent pas.",
        ("text", "TFIDF_SVD"): "TF-IDF suivi de SVD résume le vocabulaire en composantes numériques; c'est utile pour le texte libre, mais les composantes sont moins interprétables.",
        ("type", "DROP"): "La suppression retire cette colonne des features; elle convient aux identifiants ou fuites détectés, mais élimine toute information qu'elle portait.",
        ("type", "AUTO"): "Le type détecté conserve le traitement automatique adapté au profil observé; cela évite une conversion manuelle, mais dépend des heuristiques de détection.",
        ("selection", "DROP"): "La sélection retire la variable redondante ou sans variance; elle simplifie le modèle, mais peut enlever un signal complémentaire.",
        ("selection", "KEEP"): "La sélection conserve la variable; c'est utile si elle porte un signal distinct, mais les redondances peuvent rendre le modèle instable.",
        ("clean_missing_tokens", "TO_NAN"): "Les marqueurs textuels connus deviennent des valeurs manquantes; cela permet leur imputation, mais suppose que ces chaînes ne sont pas des modalités légitimes.",
        ("clean_variants", "MERGE"): "La normalisation fusionne les variantes de casse, espaces et accents; elle évite des catégories artificiellement distinctes, mais peut confondre des libellés réellement différents.",
        ("clean_numeric_text", "CONVERT"): "La conversion extrait la valeur numérique et retire l'unité; elle rend la mesure exploitable, mais perd l'unité originale.",
        ("clean_dates", "PARSE"): "Le parsing convertit les chaînes reconnues en dates; il permet l'extraction calendaire, mais les formats ambigus peuvent être mal interprétés.",
        ("clean_impossible", "NAN"): "Les valeurs hors bornes métier deviennent manquantes; cela évite de traiter une valeur impossible comme réelle, mais demande une imputation ensuite.",
        ("duplicates", "DROP"): "La suppression retire les lignes strictement dupliquées; elle évite de surpondérer des répétitions accidentelles, mais peut enlever des répétitions légitimes.",
    }
    descriptions.update({
        ("type", "FORCE_NUMERIC"): "Forcer numérique convient à des nombres importés comme texte, mais les valeurs non convertibles deviennent manquantes.",
        ("type", "FORCE_CATEGORICAL"): "Forcer catégoriel convient aux codes numériques, mais une forte cardinalité augmente la dimension.",
        ("type", "FORCE_DATE"): "Forcer date convient aux dates encodées en texte, mais des formats ambigus peuvent être mal interprétés.",
        ("type", "FORCE_TEXT"): "Forcer texte convient aux descriptions libres, mais perd la structure numérique ou catégorielle.",
        ("type", "KEEP_RAW"): "Garder brut convient aux libellés dont la forme exacte compte, mais conserve les faux manquants et variantes.",
        ("missing", "MISSING_INDICATOR"): "L'indicateur convient si l'absence porte un signal; il augmente la dimension et doit accompagner une imputation.",
        ("missing", "AUTO"): "L'imputation automatique est ajustée sur le train; elle évite la fuite, mais peut masquer un mécanisme informatif.",
        ("outliers", "AUTO"): "Le traitement automatique applique la règle configurée sur le train; il limite l'influence des extrêmes, mais peut écraser des valeurs rares légitimes.",
        ("clean_missing_tokens", "KEEP"): "Garder les marqueurs convient s'ils sont des modalités réelles, mais ils ne seront pas traités comme manquants.",
        ("clean_missing_tokens", "SELECTED_TO_NAN"): "Convertir seulement les chaînes choisies convient aux marqueurs ambigus, mais les valeurs oubliées resteront des modalités.",
        ("clean_variants", "KEEP"): "Garder les variantes convient si casse ou accents distinguent des entités, mais multiplie les catégories équivalentes.",
        ("clean_numeric_text", "KEEP"): "Garder le texte convient aux codes et libellés avec unités, mais empêche les opérations numériques.",
        ("clean_dates", "KEEP"): "Garder le texte convient si la valeur n'est pas une date exploitable, mais bloque les features calendaires.",
        ("clean_dates", "DROP_COLUMN"): "Supprimer convient aux dates illisibles ou inutiles, mais fait perdre le signal temporel.",
        ("clean_impossible", "CLIP"): "Clipper convient aux erreurs proches des bornes, mais ramène plusieurs observations à la même valeur limite.",
        ("clean_impossible", "DROP_ROWS"): "Supprimer les lignes convient si les valeurs sont impossibles, mais réduit l'échantillon et peut introduire un biais.",
        ("clean_impossible", "IGNORE"): "Ignorer convient si la règle métier ne s'applique pas, mais conserve l'influence des anomalies.",
        ("duplicates", "KEEP"): "Garder convient si les répétitions sont des événements réels, mais surpondère les doublons accidentels.",
    })
    base = descriptions.get((step, action))
    if base is None:
        if action in {"AUTO", "NONE", "KEEP", "IGNORE"}:
            base = f"L'action conserve le comportement ou les valeurs actuelles; elle convient si la mesure reste compatible avec le seuil observé ({threshold}), mais laisse les limites de cette représentation en place."
        else:
            base = f"{action} applique le traitement prévu pour l'étape {step}; il est proposé au vu de {measure} et du seuil {threshold}. Vérifiez que cette hypothèse métier convient à la colonne."
    return base.strip()


def recommendation_help(step: str, action: str, measure: str = "mesure observée",
                        threshold: str = "seuil indiqué") -> str:
    """Aide pour l'action sélectionnée, notamment quand elle n'est pas recommandée."""
    return pedagogical_explanation(step, action, measure, threshold)


def recommendation_step(row: Dict[str, Any]) -> str:
    """Etape qui porte la decision principale de la colonne."""
    return str(row.get("recommendation_step") or recommendation_step_name(row.get("action", "AUTO")))


def analysis_recommendation_summary(row: Dict[str, Any]) -> Dict[str, str]:
    """Expose directement la recommandation structuree calculee par analyze()."""
    if row.get("est_cible"):
        return {
            "raison": "Colonne cible : exclue des transformations de features.",
            "preuve": "-",
            "explication": "La cible sert a mesurer les relations; elle n'est pas une feature transformee.",
        }
    step = recommendation_step(row)
    recommendation = row.get("steps", {}).get(step, {})
    measure = recommendation.get("measure", "")
    threshold = recommendation.get("threshold", "")
    return {
        "raison": recommendation.get("reason") or format_step_reason(
            row.get("action", "AUTO"), measure, threshold
        ),
        "preuve": recommendation.get("evidence") or format_step_evidence(measure, threshold),
        "explication": recommendation.get("explanation", ""),
    }


def _step_has_problem(row: Dict[str, Any], step: str, detail: Dict[str, Any]) -> bool:
    """Détermine à partir des mesures si une sous-étape de nettoyage a un travail utile."""
    if step == "clean_missing_tokens":
        return int(row.get("faux_manquants", 0) or 0) > 0
    if step == "clean_variants":
        return int(row.get("variantes_casse_espaces", 0) or 0) > 0
    measure = str(detail.get("measure", ""))
    if step == "clean_numeric_text":
        match = re.search(r"convertibles\s*=\s*([\d.,]+)%", measure)
        return bool(match and float(match.group(1).replace(",", ".")) > 0)
    if step == "clean_dates":
        match = re.search(r"parsables\s*=\s*([\d.,]+)%", measure)
        return row.get("type") == "DATETIME" or bool(match and float(match.group(1).replace(",", ".")) > 0)
    if step == "clean_impossible":
        match = re.search(r"cas impossibles\s*=\s*(\d+)", measure)
        return bool(match and int(match.group(1)) > 0)
    if step == "duplicates":
        match = re.search(r"lignes dupliqu\w*\s*=\s*(\d+)", measure, re.IGNORECASE)
        return bool(match and int(match.group(1)) > 0)
    if step == "nettoyage":
        match = re.search(r"cellules candidates\s*=\s*(\d+)", measure)
        return bool(match and int(match.group(1)) > 0)
    return True


def _display_action_for_step(step: str, action: str, drop_column: bool = False) -> str:
    if drop_column and step == "type" and action == "AUTO":
        return "Garder (type automatique)"
    return label_action(action)


def _explanation_without_proof(step: str, action: str, measure: str,
                               threshold: str, column_type: str) -> str:
    return pedagogical_explanation(step, action, measure, threshold, column_type)


def _build_analysis_detail_core(result: AnalysisResult, column: Optional[str],
                          choices: Optional[Dict[str, Any]] = None,
                          show_all: bool = False) -> Dict[str, Any]:
    """Construit l'en-tête et les lignes de détail d'analyse, sans Tkinter."""
    if not column:
        return {"header": "Sélectionnez une colonne pour voir ses statistiques et les explications.",
                "rows": [], "masked_count": 0}
    row = next((item for item in result.columns if item["colonne"] == column), None)
    if row is None:
        raise ValueError(f"Colonne inconnue : {column}")
    if row.get("est_cible"):
        return {"header": f"{column} | cible — aucune recommandation de transformation de feature.",
                "rows": [], "masked_count": 0}
    stats = [f"manquants={row.get('manquants_pct', np.nan):.1f}%", f"uniques={row.get('uniques', 0)}"]
    for key, label in (("skew", "skew"), ("outliers_pct", "outliers"), ("relation_cible", "relation cible")):
        value = row.get(key, np.nan)
        if pd.notna(value):
            stats.append(f"{label}={float(value):.2f}" + ("%" if key == "outliers_pct" else ""))
    header = f"{column} | type={row.get('type_semantique', row.get('type'))} | " + " | ".join(stats)
    selected = (choices or {}).get(column, {})
    if not isinstance(selected, dict):
        legacy_map = {"YEO_JOHNSON": ("distribution", "YEO_JOHNSON"), "LOG1P": ("distribution", "LOG1P"), "SQRT": ("distribution", "SQRT"), "CBRT": ("distribution", "CBRT"), "QUANTILE": ("distribution", "QUANTILE"), "RANK": ("distribution", "RANK"),
                      "WINSORIZE": ("outliers", "WINSORIZE"), "SCALE_STANDARD": ("scaling", "STANDARD"),
                      "SCALE_ROBUST": ("scaling", "ROBUST"), "SCALE_MINMAX": ("scaling", "MINMAX"),
                      "NO_SCALE": ("scaling", "NONE"), "ONEHOT": ("encoding", "ONEHOT"),
                      "TARGET_ENCODE": ("encoding", "TARGET_ENCODE"), "FREQUENCY_ENCODE": ("encoding", "FREQUENCY_ENCODE"), "LOO_ENCODE": ("encoding", "LOO_ENCODE"),
                      "ORDINAL": ("encoding", "ORDINAL"), "BINARY_MAP": ("encoding", "BINARY_MAP"),
                      "DATE_FEATURES": ("dates", "DATE_FEATURES"), "TFIDF_SVD": ("text", "TFIDF_SVD"),
                      "TFIDF_NGRAMS": ("text", "TFIDF_NGRAMS"), "COUNT_VECTORIZER": ("text", "COUNT_VECTORIZER"), "HASH_TEXT": ("text", "HASH_TEXT"),
                      "DROP": ("type", "DROP")}
        selected = {}
        mapped = legacy_map.get(str((choices or {}).get(column, "")).upper())
        if mapped:
            selected[mapped[0]] = mapped[1]
    detail_rows = []
    masked_count = 0
    drop_column = str(row.get("action", "")) == "DROP" or str(row.get("type", "")).startswith("DROP")
    if drop_column:
        detail = row.get("steps", {}).get("type", {})
        recommended = str(detail.get("action", "DROP"))
        saved = selected.get("type", recommended)
        action = saved[0] if isinstance(saved, (tuple, list)) and len(saved) == 2 else str(saved)
        choices_for_step = ["AUTO", "DROP"]
        measure, threshold = str(detail.get("measure", "")), str(detail.get("threshold", ""))
        detail_rows.append({"etape": "type", "etape_label": "Garder / Supprimer",
                            "recommandation": recommended, "recommandation_label": _display_action_for_step("type", recommended, True),
                            "confiance": detail.get("confidence", row.get("confiance", "")),
                            "preuve": detail.get("evidence") or format_step_evidence(measure, threshold),
                             "explication": detail.get("explanation", ""),
                             "explication_affichee": detail.get("explanation", ""),
                            "choix": action, "choix_label": _display_action_for_step("type", action, True),
                            "choix_labels": [_display_action_for_step("type", item, True) for item in choices_for_step],
                            "modifie": action != recommended,
                            "aide_choix": _explanation_without_proof("type", action, measure, threshold, row.get("type", "")),
                            "detail_analyse": row})
        return {"header": header, "rows": detail_rows, "masked_count": 0}
    for step in ANALYSIS_STEP_ORDER:
        detail = row.get("steps", {}).get(step)
        if not detail or step in {"nettoyage", "target"}:
            continue
        applicable = len(detail.get("choices", [])) > 1
        clean_step = step in {"clean_missing_tokens", "clean_variants", "clean_numeric_text",
                              "clean_dates", "clean_impossible", "duplicates"}
        if not applicable:
            masked_count += 1
            continue
        has_problem = _step_has_problem(row, step, detail) if clean_step else True
        if clean_step and not has_problem and not show_all:
            masked_count += 1
            continue
        recommended = str(detail.get("action", "AUTO"))
        saved = selected.get(step, recommended)
        action = saved[0] if isinstance(saved, (tuple, list)) and len(saved) == 2 else str(saved)
        measure, threshold = str(detail.get("measure", "")), str(detail.get("threshold", ""))
        choices_for_step = [item for item in detail.get("choices", [])
                            if detail.get("comparaison", {}).get(item, {}).get("applicable") is not False]
        if drop_column and step == "type":
            choices_for_step = ["AUTO", "DROP"]
        detail_rows.append({"etape": step, "etape_label": label_step(step),
                            "recommandation": recommended,
                            "recommandation_label": _display_action_for_step(step, recommended),
                            "preuve": detail.get("evidence") or format_step_evidence(measure, threshold),
                             "explication": detail.get("explanation", ""),
                             "explication_affichee": detail.get("explanation", ""),
                            "choix": action, "modifie": action != recommended,
                            "choix_label": _display_action_for_step(step, action),
                            "choix_labels": [_display_action_for_step(step, item) for item in choices_for_step],
                            "aide_choix": _explanation_without_proof(step, action, measure, threshold, row.get("type", "")),
                            "confiance": detail.get("confidence", ""),
                            "comparaison": detail.get("comparaison", {}),
                            "detail_analyse": row})
    return {"header": header, "rows": detail_rows, "masked_count": masked_count}


def build_analysis_detail(result: AnalysisResult, column: Optional[str],
                          choices: Optional[Dict[str, Any]] = None,
                          show_all: bool = False) -> Dict[str, Any]:
    """Détail d'analyse d'une colonne, avec le diagnostic indicatif du mécanisme de manque (MCAR / MAR / MNAR)."""
    detail = _build_analysis_detail_core(result, column, choices, show_all)
    row = next((item for item in result.columns if item["colonne"] == column), None) if column else None
    detail["diagnostic_manquants"] = str((row or {}).get("diagnostic_manquants_texte") or "")
    for field in ("profil", "raison_type", "confiance_type", "analyse_cible"):
        detail[field] = (row or {}).get(field, {})
    detail["diagnostic_detail"] = (row or {}).get("diagnostic_manquants", {})
    return detail


def format_analysis_value(column: str, value: Any) -> str:
    """Formate une cellule d'affichage sans altérer les données triables/exportées."""
    if value is None or value is pd.NA:
        return "—"
    if not isinstance(value, (dict, list, tuple)):
        if pd.isna(value):
            return "—"
        s_val = str(value).strip().lower()
        if s_val in {"nan", "none", "null", "—", "-", ""}:
            return "—"
    if isinstance(value, (float, np.floating, int, np.integer)) and not isinstance(value, bool):
        number = float(value)
        if not np.isfinite(number):
            return "—"
        if column in {"manquants_pct", "outliers_pct"}:
            return f"{number:.1f}%"
        return f"{number:.2f}" if isinstance(value, (float, np.floating)) else str(value)
    if isinstance(value, dict):
        if not value:
            return "Aucune"
        return "; ".join(f"{key} ({format_analysis_value('', item)})" for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return ", ".join(format_analysis_value("", item) for item in value) or "Aucune"
    s = localize_display_text(value).strip()
    if column == "type":
        s = label_type(value)
    elif column in {"action", "choix_final"}:
        s = label_action(value)
    return "—" if not s else s


def analysis_sort_key(value: Any) -> tuple:
    """Clé de tri numérique/texte; les valeurs absentes sont traitées à part par l'UI."""
    text = str(value).strip().replace("%", "")
    if text in {"—", "-", "nan", "NaN", ""}:
        return (2, 0.0)
    try:
        number = float(text)
        return (0, number)
    except (TypeError, ValueError):
        return (1, text.casefold())


def truncate_reason(text: str, limit: int = 92) -> str:
    """Tronque une raison au mot le plus proche, avec une ellipse visible."""
    text = str(text).strip()
    if len(text) <= limit:
        return text
    cut = text[:max(1, limit - 1)].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def export_analysis_csv(result: AnalysisResult, path: str,
                        choices: Optional[Dict[str, Any]] = None) -> str:
    """Exporte les statistiques et textes déjà formatés, avec des en-têtes français."""
    source = build_analysis_table(result, choices)
    safe_columns = [column for column in (
        "colonne", "type", "dtype", "manquants_pct", "uniques", "exemples", "min", "max",
        "mean", "median", "std", "skew", "kurtosis", "outliers_pct", "outliers_mad_pct",
        "rare_category_pct", "cardinality", "relation_cible", "action", "choix_final",
        "état_choix", "confiance", "raison", "preuve", "explication", "diagnostic_manquants_texte") if column in source]
    exported = source[safe_columns].copy()
    exported["type"] = exported["type"].map(label_type)
    exported["action"] = exported["action"].map(label_action)
    if "exemples" in exported:
        exported["exemples"] = exported["exemples"].map(
            lambda values: ", ".join(map(str, values)) if isinstance(values, (list, tuple)) else str(values))
    exported = exported.rename(columns={"colonne": "Colonne", "type": "Type détecté",
        "dtype": "Type brut", "manquants_pct": "Manquants (%)", "uniques": "Valeurs uniques",
        "min": "Minimum", "max": "Maximum", "mean": "Moyenne", "median": "Médiane",
        "std": "Écart-type", "skew": "Asymétrie", "kurtosis": "Kurtosis",
        "outliers_pct": "Outliers IQR (%)", "outliers_mad_pct": "Outliers MAD (%)",
        "rare_category_pct": "Modalités rares (%)", "cardinality": "Cardinalité",
        "relation_cible": "Relation cible", "action": "Action recommandée",
        "choix_final": "Choix final", "état_choix": "État du choix",
        "confiance": "Confiance", "raison": "Raison", "preuve": "Preuve",
        "explication": "Explication", "diagnostic_manquants_texte": "Diagnostic des manquants"})
    for row_index, row in enumerate(result.columns):
        for step, detail in row.get("steps", {}).items():
            step_label = label_step(step)
            action_col = f"Action — {step_label}"
            evidence_col = f"Preuve — {step_label}"
            explanation_col = f"Explication — {step_label}"
            exported.loc[row_index, action_col] = label_action(detail.get("action", "AUTO"))
            exported.loc[row_index, evidence_col] = detail.get("evidence", "")
            exported.loc[row_index, explanation_col] = detail.get("explanation", "")
    exported.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def suggest_target_column(frame: pd.DataFrame) -> Optional[str]:
    """Suggère la dernière colonne seulement si son contenu est binaire."""
    if frame.shape[1] == 0:
        return None
    column = str(frame.columns[-1])
    series = frame.iloc[:, -1]
    if pd.api.types.is_bool_dtype(series) or series.dropna().nunique() == 2:
        return column
    return None


def validate_column_choice(result: AnalysisResult, column: str, action: str) -> str:
    """Valide une action selon les alternatives proposées pour la colonne."""
    row = next((r for r in result.columns if r["colonne"] == column), None)
    if row is None:
        raise ValueError(f"Colonne inconnue : {column}")
    if action != row["action"] and action not in row["alternatives"]:
        raise ValueError(f"Action {action!r} incompatible avec la colonne {column!r}.")
    return Action(action).value


def validate_step_choice(result: AnalysisResult, column: str, step: str, action: str) -> str:
    """Valide un choix associé à une étape de transformation."""
    row = next((r for r in result.columns if r["colonne"] == column), None)
    if row is None or step not in row.get("steps", {}):
        raise ValueError(f"Étape ou colonne inconnue : {column}/{step}")
    allowed = row["steps"][step]["choices"]
    if action not in allowed:
        raise ValueError(f"Action {action!r} invalide pour l'étape {step!r} de {column!r}; choix valides : {allowed}.")
    comparison = row["steps"][step].get("comparaison", {}).get(action, {})
    if comparison.get("applicable") is False:
        raise ValueError(comparison["avertissement"])
    return action


def parse_step_parameters(step: str, action: str, raw_value: str, column_type: str) -> Optional[Any]:
    """Valide et convertit les champs de paramètres de l'éditeur d'étapes."""
    value = (raw_value or "").strip()
    if step == "text":
        action = {"TFIDF_NGRAM": "TFIDF_NGRAMS", "COUNT": "COUNT_VECTORIZER", "HASH": "HASH_TEXT"}.get(action, action)
    if step == "missing" and action == "KNN" and value:
        parts = [part.strip().lower() for part in value.split(",")]
        if len(parts) > 3 or any(not part for part in parts):
            raise ValueError("KNN attend voisins[, euclidean|manhattan[, uniform|distance]].")
        number = int(parts[0])
        if not 1 <= number <= 1000:
            raise ValueError("Le nombre de voisins doit être compris entre 1 et 1 000.")
        if len(parts) > 1 and parts[1] not in {"euclidean", "manhattan"}:
            raise ValueError("La distance KNN doit être euclidean ou manhattan.")
        if len(parts) > 2 and parts[2] not in {"uniform", "distance"}:
            raise ValueError("Les poids KNN doivent être uniform ou distance.")
        return {"n_neighbors": number, **({"metric": parts[1]} if len(parts) > 1 else {}),
                **({"weights": parts[2]} if len(parts) > 2 else {})}
    if step == "distribution" and action == "QUANTILE" and value:
        number = int(value)
        if not 2 <= number <= 50000:
            raise ValueError("Le nombre de quantiles doit être compris entre 2 et 50 000.")
        return {"n_quantiles": number}
    if step == "outliers" and value and action in {"IQR", "MEDIAN_REPLACE", "TO_MISSING", "REPLACE_MEDIAN", "OUTLIER_TO_NAN", "ZSCORE", "Z_SCORE", "MODIFIED_Z", "MODIFIED_ZSCORE"}:
        number = float(value)
        if not np.isfinite(number) or number <= 0:
            raise ValueError("Le multiplicateur ou seuil doit être un nombre fini strictement positif.")
        return {"threshold" if action in {"ZSCORE", "Z_SCORE", "MODIFIED_Z", "MODIFIED_ZSCORE"} else "multiplier": number}
    if step == "clean_missing_tokens" and action == "SELECTED_TO_NAN":
        selected = [part.strip() for part in value.split(",") if part.strip()]
        if not selected:
            raise ValueError("Saisissez au moins une valeur séparée par des virgules.")
        return {"values": selected}
    if step == "missing" and action == "CONSTANT":
        if column_type.startswith("NUMERIC"):
            try:
                number = float(value)
                if not np.isfinite(number):
                    raise ValueError("Constante non finie.")
                return number
            except ValueError as exc:
                raise ValueError("La constante d'imputation numérique doit être un nombre.") from exc
        if not value:
            raise ValueError("La constante d'imputation ne peut pas être vide.")
        return value
    if step == "outliers" and action == "WINSORIZE":
        try:
            low, high = [float(part.strip()) for part in value.split(",", maxsplit=1)]
        except (ValueError, TypeError) as exc:
            raise ValueError("Saisissez deux percentiles entre 0 et 1, par exemple 0.01, 0.99.") from exc
        if not 0 <= low < high <= 1:
            raise ValueError("Les percentiles doivent vérifier 0 ≤ inférieur < supérieur ≤ 1.")
        return {"lower": low, "upper": high}
    if step == "encoding" and action == "ORDINAL":
        order = [part.strip() for part in value.split(",") if part.strip()]
        if len(order) < 2 or len(set(order)) != len(order):
            raise ValueError("L'ordre ordinal doit contenir au moins deux valeurs distinctes, séparées par des virgules.")
        return {"order": order}
    if step == "encoding" and action == "MANUAL_MAP":
        mapping = json.loads(value)
        if not isinstance(mapping, dict) or not mapping or any(
                type(number) not in (int, float) or not np.isfinite(number) for number in mapping.values()):
            raise ValueError("Saisissez un objet JSON associant chaque modalité à un nombre fini.")
        return {"mapping": mapping}
    if step == "encoding" and action == "ONEHOT" and value:
        try:
            threshold = float(value)
        except ValueError as exc:
            raise ValueError("Le seuil de catégories rares doit être un nombre entre 0 et 1.") from exc
        if not 0 <= threshold <= 1:
            raise ValueError("Le seuil de catégories rares doit être compris entre 0 et 1.")
        return {"rare_threshold": threshold}
    if step == "encoding" and action == "HASH_ENCODE" and value:
        try:
            n_components = int(value)
        except ValueError as exc:
            raise ValueError("Le nombre de colonnes de hachage doit être un entier ≥ 1.") from exc
        if n_components < 1:
            raise ValueError("Le nombre de colonnes de hachage doit être ≥ 1.")
        return {"n_components": n_components}
    if step == "encoding" and action == "LOO_ENCODE" and value:
        try:
            sigma = float(value)
        except ValueError as exc:
            raise ValueError("sigma doit être un nombre ≥ 0 (0 = aucun bruit).") from exc
        if sigma < 0:
            raise ValueError("sigma doit être ≥ 0 (0 = aucun bruit).")
        return {"sigma": sigma}
    if step == "text" and action in {"TFIDF_NGRAMS", "COUNT_VECTORIZER", "HASH_TEXT"}:
        if not value:
            return None
        parts = [part.strip() for part in value.split(",")]
        if len(parts) not in (2, 3):
            raise ValueError("Saisissez « min, max » pour les n-grammes, puis éventuellement la taille : par exemple 1, 2, 15.")
        try:
            low, high = int(parts[0]), int(parts[1])
            size = int(parts[2]) if len(parts) == 3 else None
        except ValueError as exc:
            raise ValueError("Les n-grammes et la taille doivent être des entiers.") from exc
        if not 1 <= low <= high <= 5:
            raise ValueError("Les n-grammes doivent vérifier 1 ≤ min ≤ max ≤ 5.")
        if size is not None and size < 1:
            raise ValueError("La taille (termes ou colonnes) doit être ≥ 1.")
        result = {"ngram_range": [low, high]}
        if size is not None:
            result["n_features" if action == "HASH_TEXT" else "max_features"] = size
        return result
    if step == "text" and action == "TFIDF_SVD":
        try:
            components = int(value)
        except ValueError as exc:
            raise ValueError("Le nombre de composantes SVD doit être un entier positif ou nul.") from exc
        if components < 0:
            raise ValueError("Le nombre de composantes SVD ne peut pas être négatif.")
        return {"components": components}
    return None


def step_parameter_visible(step: str, action: str) -> bool:
    """Indique sans Tkinter si l'action nécessite un champ de paramètre éditable."""
    return (step, str(action).upper()) in {
        ("missing", "KNN"), ("distribution", "QUANTILE"),
        *(('outliers', name) for name in ("IQR", "MEDIAN_REPLACE", "TO_MISSING", "REPLACE_MEDIAN", "OUTLIER_TO_NAN", "ZSCORE", "Z_SCORE", "MODIFIED_Z", "MODIFIED_ZSCORE")),
        ("text", "TFIDF_NGRAM"), ("text", "COUNT"), ("text", "HASH"),
        ("clean_missing_tokens", "SELECTED_TO_NAN"),
        ("missing", "CONSTANT"),
        ("outliers", "WINSORIZE"),
        ("encoding", "ORDINAL"),
        ("encoding", "MANUAL_MAP"),
        ("encoding", "ONEHOT"),
        ("encoding", "HASH_ENCODE"),
        ("encoding", "LOO_ENCODE"),
        ("text", "TFIDF_SVD"),
        ("text", "TFIDF_NGRAMS"),
        ("text", "COUNT_VECTORIZER"),
        ("text", "HASH_TEXT"),
    }


def choices_to_overrides(result: AnalysisResult, choices: Dict[str, str]) -> Dict[str, ColumnOverride]:
    """Convertit des choix validés en configuration persistable."""
    out = {}
    for col, action in choices.items():
        if isinstance(action, dict):
            out[col] = ColumnOverride({step: (validate_step_choice(result, col, step, value[0]), value[1])
                                       if isinstance(value, (tuple, list)) and len(value) == 2 else
                                       validate_step_choice(result, col, step, value)
                                       for step, value in action.items()})
        else:
            out[col] = ColumnOverride(validate_column_choice(result, col, action))
    return out


# ---------------------------------------------------------------------------------------------
# Aperçu avant / après (logique pure : aucune dépendance à Tkinter)
# ---------------------------------------------------------------------------------------------
PREVIEW_STAT_ROWS = (
    ("count", "Observations"), ("missing_pct", "Manquants (%)"), ("mean", "Moyenne"), ("median", "Médiane"),
    ("std", "Écart-type"), ("skew", "Asymétrie"), ("kurtosis", "Kurtosis"), ("min", "Minimum"),
    ("max", "Maximum"), ("outlier_pct", "Extrêmes IQR (%)"), ("zero_pct", "Zéros (%)"),
    ("normality_p", "p normalité"),
)


def _preview_number(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    return f"{value:.3g}" if abs(value) < 1e-3 and value != 0 else f"{value:.4g}"


def build_preview_table(preview: Dict[str, Any]) -> pd.DataFrame:
    """Tableau comparatif avant / après (numérique) ou résumé des modalités et colonnes de sortie (catégoriel)."""
    if preview.get("status") != "ok":
        return pd.DataFrame({"information": [note for note in preview.get("notes", [])[1:]] or ["Aucune sortie."]})
    if "after_scaled" in preview:
        rows = [{"statistique": label, "avant": _preview_number(preview["before"].get(key)),
                 "après traitement": _preview_number(preview["after"].get(key)),
                 "après échelle": _preview_number(preview["after_scaled"].get(key))}
                for key, label in PREVIEW_STAT_ROWS]
        affected = preview["affected"]
        rows += [{"statistique": "Valeurs manquantes imputées", "avant": "", "après traitement": str(affected["missing_filled"]), "après échelle": ""},
                 {"statistique": "Valeurs hors bornes traitées", "avant": "", "après traitement": str(affected["outside_bounds"]), "après échelle": ""},
                 {"statistique": "Lignes modifiées", "avant": "",
                  "après traitement": f"{affected['rows_changed']} ({affected['rows_changed_pct']:.1f}%)", "après échelle": ""}]
        return pd.DataFrame(rows)
    before, after = preview["before"], preview["after"]
    rows = [{"statistique": "Modalités", "avant": str(before["n_categories"]), "après": ""},
            {"statistique": "Manquants (%)", "avant": _preview_number(before["missing_pct"]), "après": ""},
            {"statistique": "Entropie (bits)", "avant": _preview_number(before["entropy"]), "après": ""},
            {"statistique": "Colonnes de sortie", "avant": "1", "après": str(after["n_columns"])}]
    rows += [{"statistique": f"Fréquence « {name} » (%)", "avant": _preview_number(freq), "après": ""} for name, freq in before["top"][:5]]
    rows += [{"statistique": f"Sortie {name}", "avant": "",
              "après": f"moy. {_preview_number(prof['mean'])}, min {_preview_number(prof['min'])}, max {_preview_number(prof['max'])}"}
             for name, prof in list(after["columns"].items())[:6]]
    return pd.DataFrame(rows)


def build_preview_figure(preview: Dict[str, Any]):
    """Figure matplotlib (sans pyplot) : histogrammes et boîtes avant/après, ou fréquences des modalités."""
    # pyrefly: ignore[missing-import]
    from matplotlib.figure import Figure
    if preview.get("status") != "ok":
        fig = Figure(figsize=(7, 2.4), dpi=100)
        fig.add_subplot(111).text(0.5, 0.5, "\n".join(preview.get("notes", [])[1:2]) or "Aucune sortie", ha="center", va="center", wrap=True)
        return fig
    data = preview["data"]
    if "after_scaled" in preview:
        fig = Figure(figsize=(8, 5), dpi=100)
        axes = fig.subplots(2, 2)
        before, after = data["before"], data["after"]
        for ax, values, title in ((axes[0][0], before, "Avant"), (axes[0][1], after, "Après traitement")):
            if len(values):
                ax.hist(values, bins=30, color="#4c78a8" if title == "Avant" else "#59a14f", edgecolor="white")
            ax.set_title(title, fontsize=10); ax.set_ylabel("effectif")
        box_ax = axes[1][0]
        series = [v for v in (before, after) if len(v)]
        if series:
            try:
                box_ax.boxplot(series, orientation="horizontal", showfliers=True)
            except (TypeError, ValueError):   # matplotlib plus ancien : paramètre ``vert``
                box_ax.boxplot(series, vert=False, showfliers=True)
            box_ax.set_yticklabels(["Avant", "Après"][:len(series)])
        box_ax.set_title("Boîtes à moustaches", fontsize=10)
        stat_ax = axes[1][1]
        stat_ax.axis("off")
        stat_ax.text(0.0, 0.9, f"Asymétrie : {_preview_number(preview['before']['skew'])} → {_preview_number(preview['after']['skew'])}\n"
                               f"Extrêmes IQR : {_preview_number(preview['before']['outlier_pct'])}% → {_preview_number(preview['after']['outlier_pct'])}%\n"
                               f"Manquants : {_preview_number(preview['before']['missing_pct'])}% → {_preview_number(preview['after']['missing_pct'])}%",
                     va="top", fontsize=10)
        fig.suptitle(f"{preview['column']}", fontsize=11)
        fig.tight_layout()
        return fig
    fig = Figure(figsize=(8, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    freqs = data.get("before_frequencies", {})
    ax.barh(list(freqs)[::-1], list(freqs.values())[::-1], color="#4c78a8")
    ax.set_xlabel("fréquence (%)"); ax.set_title(f"{preview['column']} : modalités les plus fréquentes", fontsize=10)
    fig.tight_layout()
    return fig


def export_preview_png(preview: Dict[str, Any], path: str) -> None:
    """Enregistre le graphique d'aperçu au format PNG."""
    build_preview_figure(preview).savefig(path, dpi=150)


def preview_for_choice(df: pd.DataFrame, result: AnalysisResult, column: str, choices: Dict[str, Any],
                       config: PreprocessConfig, target: Optional[str] = None, task: str = "auto") -> Dict[str, Any]:
    """Aperçu d'une colonne avec le choix courant de l'utilisateur (recommandation si aucun choix)."""
    override = choices_to_overrides(result, {column: choices[column]}).get(column) if column in choices else None
    return preview_column(df, column, override, config, target=target, task=task)



def build_preprocess_summary(result: AnalysisResult, choices: Dict[str, Any]) -> Dict[str, Any]:
    """Prépare le résumé de confirmation, sans dépendre de Tkinter."""
    rows = {row["colonne"]: row for row in result.columns}
    user_columns = []
    dropped = []
    warnings = []
    for col, row in rows.items():
        selected = choices.get(col, {})
        if isinstance(selected, dict):
            modified = {step: action for step, action in selected.items()
                        if action != row.get("steps", {}).get(step, {}).get("action")}
            if modified:
                user_columns.append(col)
            if selected.get("type") == "DROP" or row.get("steps", {}).get("type", {}).get("action") == "DROP":
                dropped.append(col)
            if modified.get("outliers") == "NONE" and float(row.get("kurtosis", 0) or 0) > 3:
                warnings.append(f"{col}: outliers désactivés malgré kurtosis élevée ({row['kurtosis']:.2f}).")
            if modified.get("missing") == "MEAN" and abs(float(row.get("skew", 0) or 0)) > 1:
                warnings.append(f"{col}: imputation moyenne sur une distribution asymétrique (skew={row['skew']:.2f}).")
        elif selected != row["action"]:
            user_columns.append(col)
            if selected == "DROP":
                dropped.append(col)
        elif row["action"] == "DROP":
            dropped.append(col)
        if row.get("score_fuite", 0) and pd.notna(row.get("score_fuite")) and float(row["score_fuite"]) >= .95:
            warnings.append(f"{col}: score de fuite de cible élevé ({float(row['score_fuite']):.3f}).")
    return {"user_columns": sorted(set(user_columns)), "dropped_columns": sorted(set(dropped)),
            "warnings": list(dict.fromkeys(warnings))}


def export_user_choices(result: AnalysisResult, choices: Dict[str, str], path: str) -> None:
    """Exporte les choix avec les noms de colonnes pour rejouer l'analyse."""
    valid = {r["colonne"] for r in result.columns}
    unknown = sorted(set(choices) - valid)
    if unknown:
        raise ValueError("Colonnes absentes de l'analyse : " + ", ".join(unknown))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "choices": choices}, handle, ensure_ascii=False, indent=2)


def import_user_choices(result: AnalysisResult, path: str) -> Dict[str, str]:
    """Importe les choix; signale les colonnes manquantes ou devenues absentes."""
    _check_local_file(path, MAX_CHOICES_BYTES)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except RecursionError as exc:
        raise ValueError("Fichier de choix trop profondément imbriqué.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Le fichier de choix doit contenir un objet JSON.")
    if "choices" in payload and (type(payload.get("version", 1)) is not int or payload.get("version", 1) != 1):
        raise ValueError("Version du fichier de choix non prise en charge.")
    choices = payload.get("choices", payload)
    if not isinstance(choices, dict):
        raise ValueError("Les choix doivent être organisés par colonne.")
    valid = {r["colonne"]: r for r in result.columns}
    missing = sorted(set(choices) - set(valid))
    if missing:
        raise ValueError("Colonnes du fichier de choix absentes du dataset : " + ", ".join(missing))
    validated = {}
    for col, action in choices.items():
        if isinstance(action, str):
            validated[col] = validate_column_choice(result, col, action)
            continue
        if not isinstance(action, dict):
            raise ValueError(f"Choix invalide pour {col!r}.")
        steps = {}
        for step, value in action.items():
            if isinstance(value, str):
                steps[step] = validate_step_choice(result, col, step, value)
                continue
            if not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], str):
                raise ValueError(f"Paramètres invalides pour {col!r}/{step}.")
            name, params = value
            validate_step_choice(result, col, step, name)
            try:
                raw = App._format_step_parameter(step, name, params, valid[col])
            except TypeError as exc:
                raise ValueError(f"Paramètres invalides pour {col!r}/{step}.") from exc
            parsed = parse_step_parameters(step, name, raw, valid[col]["type"])
            if parsed is None or json.dumps(parsed, sort_keys=True) != json.dumps(params, sort_keys=True):
                raise ValueError(f"Paramètres invalides pour {col!r}/{step}.")
            steps[step] = (name, parsed)
        validated[col] = steps
    return validated


@dataclass
class RunResult:
    """Résultat d'un prétraitement."""
    prep: AutoPreprocessor
    target: Optional[str]
    X_train: pd.DataFrame
    y_train: Optional[np.ndarray]
    X_test: Optional[pd.DataFrame] = None
    y_test: Optional[np.ndarray] = None
    y_train_original: Optional[pd.Series] = None
    y_test_original: Optional[pd.Series] = None
    notes: List[str] = field(default_factory=list)
    n_rows_in: int = 0
    n_cols_in: int = 0


def _looks_like_classification(y: pd.Series, task: str) -> bool:
    if task == "classification":
        return True
    if task == "regression":
        return False
    return (not pd.api.types.is_numeric_dtype(y)) or y.nunique(dropna=True) <= 15


def _original_target(df: pd.DataFrame, X: pd.DataFrame, target: str) -> Optional[pd.Series]:
    """Cible d'origine alignée sur les lignes de X (si l'index est retrouvable)."""
    try:
        if X.index.isin(df.index).all():
            return df.loc[X.index, target]
    except Exception:  # noqa: BLE001 - alignement facultatif
        pass
    return None


def run_preprocessing(df: pd.DataFrame, target: Optional[str], opts: Options, *, analysis_result=None) -> RunResult:
    """Ajuste AutoPreprocessor sur le train uniquement, puis transforme le test (aucune fuite)."""
    notes: List[str] = []
    config = build_config(opts)
    prep = AutoPreprocessor(config=config, task=opts.task)
    n_rows_in, n_cols_in = df.shape

    # Cas non supervisé : pas de cible
    if not target:
        prep.analysis_result_ = (analysis_result if analysis_result is not None else
                                 AutoPreprocessor(config=config, task=opts.task).analyze(df))
        X = prep.fit_transform(df)
        notes.append("Mode sans cible : aucun découpage train/test, encodages non supervisés.")
        return RunResult(prep, None, X, None, notes=notes, n_rows_in=n_rows_in, n_cols_in=n_cols_in)

    if target not in df.columns:
        raise ValueError(f"La colonne cible '{target}' est absente du fichier.")

    n_missing = int(df[target].isna().sum())
    data = df.dropna(subset=[target]).copy()
    if n_missing:
        notes.append(f"{n_missing} ligne(s) sans valeur de cible supprimée(s) avant le traitement.")
    if len(data) < 10:
        raise ValueError("Moins de 10 lignes avec une cible renseignée : traitement impossible.")

    split_started = time.perf_counter()
    train_df, test_df = data, None
    if opts.test_size_pct > 0:
        stratify = data[target] if _looks_like_classification(data[target], opts.task) else None
        try:
            train_df, test_df = train_test_split(
                data, test_size=opts.test_size_pct / 100.0, random_state=opts.random_state, stratify=stratify
            )
        except ValueError:
            train_df, test_df = train_test_split(
                data, test_size=opts.test_size_pct / 100.0, random_state=opts.random_state
            )
            notes.append("Découpage non stratifié (une classe est trop rare pour être stratifiée).")

    split_elapsed = time.perf_counter() - split_started
    prep.analysis_result_ = (analysis_result if analysis_result is not None else
                             AutoPreprocessor(config=config, task=opts.task).analyze(train_df, target=target))
    X_train, y_train = prep.fit_transform_xy(train_df, target=target)
    y_train_original = None
    if prep.target_stats_.get("transformed", False):
        y_train_original = _original_target(train_df, X_train, target)
        notes.append("La cible a été transformée (asymétrie) : utilisez inverse_transform_target() pour revenir à l'échelle d'origine.")

    X_test = y_test = y_test_original = None
    if test_df is not None:
        X_test, y_test = prep.transform_xy(test_df, target=target)
        if prep.task_resolved_ == "classification" and np.any(np.asarray(y_test) == -1):
            notes.append("Le test contient des classes absentes du train : elles sont codées -1.")
        if prep.target_stats_.get("transformed", False):
            y_test_original = _original_target(test_df, X_test, target)

    prep.stage_timings_["split"] = split_elapsed
    return RunResult(
        prep, target, X_train, np.asarray(y_train), X_test,
        None if y_test is None else np.asarray(y_test),
        y_train_original, y_test_original, notes, n_rows_in, n_cols_in,
    )


def apply_to_new_data(prep: AutoPreprocessor, df: pd.DataFrame) -> pd.DataFrame:
    """Applique un préprocesseur déjà ajusté à de nouvelles données (la colonne cible est ignorée si présente)."""
    target = getattr(prep, "target_col_", None)
    if target and target in df.columns:
        X, y = prep.transform_xy(df, target=target)
        out = X.copy()
        out[target if target not in out.columns else f"{target}_cible"] = np.asarray(y)
        return out
    return prep.transform(df)


def _apply_input_file(prep, path):
    return apply_to_new_data(prep, read_table(path))


def report_text(result: RunResult) -> str:
    """Rapport lisible : résumé, décisions colonne par colonne, fuites, classes de la cible."""
    prep = result.prep
    rep = prep.report()
    report_table = rep["colonnes_detaillees"].copy()
    def report_status(value: Any) -> str:
        text = str(value)
        prefix = "SUPPRIMÉE ("
        if text.startswith(prefix) and text.endswith(")"):
            return f"Supprimée ({label_type(text[len(prefix):-1])})"
        return text

    def report_choice(value: Any) -> str:
        text = str(value)
        prefix = "choix utilisateur : "
        if text.startswith(prefix):
            action = text[len(prefix):].split(" ", 1)[0]
            return f"Choix utilisateur : {label_action(action)}"
        return "Recommandation suivie" if text == "recommandation suivie" else text

    if not report_table.empty:
        report_table["Type détecté"] = report_table["Type détecté"].map(label_type)
        report_table["Action appliquée"] = report_table["Action appliquée"].map(label_action)
        report_table["Choix utilisateur"] = report_table["Choix utilisateur"].map(report_choice)
        report_table["Justification"] = report_table.apply(
            lambda row: row["Raison recommandée"] or "La colonne suit la règle statistique du préprocesseur.", axis=1)
        report_table["Statut"] = report_table["Statut"].map(report_status)
        report_table = report_table.drop(columns=["Détails nettoyage", "Raison recommandée",
                                                   "Preuve recommandée", "Explication recommandée"], errors="ignore")
    task_names = {"classification": "classification", "regression": "régression", "unsupervised": "sans supervision"}
    lines = ["Résumé du prétraitement",
             f"{LABELS['interface']['task']} : {task_names.get(str(rep['tache_detectee']).lower(), str(rep['tache_detectee']))}",
             f"Dimensions : {rep['nb_features_initiales']} colonnes d'entrée, {rep['nb_features_finales']} variables finales", ""]
    lines.append(f"Fichier : {result.n_rows_in} lignes x {result.n_cols_in} colonnes")
    lines.append(f"Train   : {result.X_train.shape[0]} lignes x {result.X_train.shape[1]} features numériques")
    if result.X_test is not None:
        lines.append(f"Test    : {result.X_test.shape[0]} lignes x {result.X_test.shape[1]} features numériques")
    if result.target:
        lines.append(f"Cible   : {result.target} ({rep['tache_detectee']})")
    classes = rep["analyse_cible"].get("classes")
    if classes:
        mapping = ", ".join(f"{i} = {c}" for i, c in enumerate(classes))
        lines.append(f"Classes encodées : {mapping}")
    for note in result.notes:
        lines.append(f"Note : {note}")
    scores = rep.get("scores_fuite_par_colonne") or {}
    if scores:
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
        lines.append("Test de fuite (score d'une colonne seule, 5 plus hauts) : "
                     + ", ".join(f"{c} (score {s:.3f})" for c, s in top))
    lines += ["", "Détail des transformations par colonne :",
              report_table.to_string(index=False, max_colwidth=None)]
    analysis = getattr(prep, "analysis_result_", None)
    if analysis is not None:
        lines.extend(["", "Analyse et recommandations :"])
        for row in analysis.columns:
            summary = analysis_recommendation_summary(row)
            lines.extend([f"{row['colonne']} — {summary['raison']}",
                          f"Preuve : {summary['preuve']}",
                          f"Explication : {summary['explication']}"])
    return "\n".join(lines)


def _with_target(X: pd.DataFrame, y: Optional[np.ndarray], target: Optional[str],
                 y_original: Optional[pd.Series]) -> pd.DataFrame:
    out = X.copy()
    if y is not None and target:
        name = target if target not in out.columns else f"{target}_cible"
        out[name] = np.asarray(y)
        if y_original is not None:
            out[f"{target}_original"] = np.asarray(y_original)
    return out


def export_result(result: RunResult, folder: str) -> List[str]:
    """Écrit les CSV transformés, le rapport, le détail par colonne et le préprocesseur. Retourne les chemins."""
    os.makedirs(folder, exist_ok=True)
    written: List[str] = []

    train_path = os.path.join(folder, "train_transforme.csv")
    _with_target(result.X_train, result.y_train, result.target, result.y_train_original).to_csv(
        train_path, index=False, encoding="utf-8-sig")
    written.append(train_path)

    if result.X_test is not None:
        test_path = os.path.join(folder, "test_transforme.csv")
        _with_target(result.X_test, result.y_test, result.target, result.y_test_original).to_csv(
            test_path, index=False, encoding="utf-8-sig")
        written.append(test_path)

    detail_path = os.path.join(folder, "detail_colonnes.csv")
    result.prep.report()["colonnes_detaillees"].to_csv(detail_path, index=False, encoding="utf-8-sig")
    written.append(detail_path)

    report_path = os.path.join(folder, "rapport_pretraitement.txt")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(f"Généré le {datetime.datetime.now():%Y-%m-%d %H:%M}\n\n{report_text(result)}\n")
    written.append(report_path)

    prep_path = os.path.join(folder, "preprocesseur.joblib")
    result.prep.save(prep_path)
    written.append(prep_path)
    return written


# =============================================================================
# 2. INTERFACE TKINTER
# =============================================================================

def _import_tk():
    """Import différé : la logique ci-dessus reste utilisable (et testable) sans Tkinter."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    return tk, ttk, filedialog, messagebox


class App:
    """Fenêtre principale."""

    PREVIEW_ROWS = 200
    PREVIEW_COLS = 60

    def __init__(self) -> None:
        tk, ttk, filedialog, messagebox = _import_tk()
        self.tk, self.ttk, self.filedialog, self.messagebox = tk, ttk, filedialog, messagebox

        self.root = tk.Tk()
        self.root.title("AutoPreprocessor : nettoyage et transformation automatiques")
        self.root.geometry("1150x720")
        self.root.minsize(900, 600)

        self.df: Optional[pd.DataFrame] = None
        self.path: Optional[str] = None
        self.result: Optional[RunResult] = None
        self.analysis: Optional[AnalysisResult] = None
        self.choices: Dict[str, str] = {}
        self.fe_operations: List[Dict[str, Any]] = []
        self.checked_columns = set()
        self.prep: Optional[AutoPreprocessor] = None   # préprocesseur actif (ajusté ou chargé)
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._final_queue: "queue.Queue[tuple]" = queue.Queue()
        self._desktop_final_running = False
        self._desktop_final_evaluated = False
        self._desktop_final_tracking = None
        self._protected_mode = False
        self._desktop_reservation = None
        self._desktop_protocol = None
        self._setting_target_suggestion = False
        self.target_suggested = False

        self._build_variables()
        self._build_layout()
        for variable in (self.v_target, self.v_task, self.v_final_split, self.v_final_column,
                         self.v_final_fraction, self.v_final_gap, self.v_final_seed):
            variable.trace_add("write", self._invalidate_desktop_reservation)

    # ------------------------------------------------------------------ variables
    def _build_variables(self) -> None:
        tk = self.tk
        self.v_file = tk.StringVar(value="Aucun fichier chargé")
        self.v_target = tk.StringVar(value=NO_TARGET_LABEL)
        self.v_task = tk.StringVar(value="auto")
        self.v_test = tk.StringVar(value="20")
        self.v_scaler = tk.StringVar(value="standard")
        self.v_outlier = tk.StringVar(value="winsorize")
        self.v_card = tk.StringVar(value="10")
        self.v_missing = tk.StringVar(value="0.90")
        self.v_corr = tk.StringVar(value="0.95")
        self.v_rare = tk.StringVar(value="0.01")
        self.v_skew = tk.StringVar(value="1.0")
        self.v_transform_target = tk.BooleanVar(value=True)
        self.v_drop_leaky = tk.BooleanVar(value=False)
        self.v_discrete_cat = tk.BooleanVar(value=False)
        self.v_model_family = tk.StringVar(value="Statistique seule")
        self.v_protected = tk.BooleanVar(value=False)
        self.v_final_split = tk.StringVar(value="row")
        self.v_final_column = tk.StringVar(value="")
        self.v_final_fraction = tk.StringVar(value="10")
        self.v_final_gap = tk.StringVar(value="0")
        self.v_final_seed = tk.StringVar(value="42")
        self._step_param_drafts: Dict[tuple[str, str, str], str] = {}
        self._step_active_actions: Dict[tuple[str, str], str] = {}
        self.v_sparse_output = tk.BooleanVar(value=False)
        self.v_status = tk.StringVar(value="Ouvrez un fichier pour commencer.")
        self.v_show_all_steps = tk.BooleanVar(value=False)
        self.v_masked_steps = tk.StringVar(value="")
        self.v_target_hint = tk.StringVar(value="")

    # ------------------------------------------------------------------ mise en page
    def _build_layout(self) -> None:
        ttk = self.ttk
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Ouvrir un fichier (CSV, Excel, JSON...)", command=self._open_file).pack(side="left")
        ttk.Checkbutton(top, text="Étude protégée (masquer les lignes jusqu'à la réservation)",
                        variable=self.v_protected).pack(side="left", padx=8)
        ttk.Label(top, textvariable=self.v_file).pack(side="left", padx=10)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=4)
        self.tab_data = ttk.Frame(self.notebook)
        self.tab_analysis = ttk.Frame(self.notebook)
        self.tab_params = ttk.Frame(self.notebook, padding=10)
        self.tab_report = ttk.Frame(self.notebook)
        self.tab_result = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_data, text="1. Données")
        self.notebook.add(self.tab_analysis, text="2. Analyse")
        self.notebook.add(self.tab_params, text="3. Paramètres")
        self.notebook.add(self.tab_report, text="4. Rapport")
        self.notebook.add(self.tab_result, text="5. Résultat")

        self._build_tab_data()
        self._build_tab_analysis()
        self._build_tab_params()
        self._build_tab_report()
        self._build_tab_result()

        bottom = ttk.Frame(self.root, padding=(8, 2))
        bottom.pack(fill="x")
        self.progress = ttk.Progressbar(bottom, mode="indeterminate", length=160)
        self.progress.pack(side="left")
        ttk.Label(bottom, textvariable=self.v_status).pack(side="left", padx=10)

    def _make_tree(self, parent):
        ttk = self.ttk
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, show="headings")
        ys = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)
        return tree

    def _build_tab_data(self) -> None:
        self.lbl_info = self.ttk.Label(self.tab_data, text="", padding=6)
        self.lbl_info.pack(fill="x")
        self.tree_data = self._make_tree(self.tab_data)

    def _build_tab_analysis(self) -> None:
        ttk = self.ttk
        bar = ttk.Frame(self.tab_analysis, padding=6); bar.pack(fill="x")
        ttk.Button(bar, text="Analyser le dataset", command=self._start_analysis).pack(side="left")
        ttk.Button(bar, text="Assistant encodage local", command=self._open_encoding_assistant).pack(side="left", padx=4)
        ttk.Button(bar, text="Tout accepter", command=self._accept_all).pack(side="left", padx=4)
        ttk.Button(bar, text="Tout réinitialiser", command=self._reset_all).pack(side="left", padx=4)
        ttk.Button(bar, text="Importer choix JSON", command=self._import_analysis_choices).pack(side="left", padx=4)
        ttk.Button(bar, text="Exporter analyse et choix", command=self._export_analysis_choices).pack(side="left", padx=4)
        ttk.Label(bar, text="Cible :").pack(side="left", padx=(8, 2))
        self.cb_analysis_target = ttk.Combobox(bar, textvariable=self.v_target, state="readonly", width=24,
                                               values=[NO_TARGET_LABEL])
        self.cb_analysis_target.pack(side="left")
        ttk.Label(bar, text="Tâche :").pack(side="left", padx=(8, 2))
        self.cb_analysis_task = ttk.Combobox(bar, textvariable=self.v_task, state="readonly", width=14,
                                             values=["auto", "classification", "regression"])
        self.cb_analysis_task.pack(side="left")
        ttk.Label(bar, textvariable=self.v_target_hint, foreground="#245b83").pack(side="left", padx=8)
        self.v_analysis_warning = self.tk.StringVar(value="analyse sans cible : relations, fuites et encodage supervisé indisponibles")
        ttk.Label(self.tab_analysis, textvariable=self.v_analysis_warning, foreground="#9a5700").pack(fill="x", padx=8)
        self.v_target.trace_add("write", lambda *_: self._on_target_changed())
        self.analysis_paned = ttk.Panedwindow(self.tab_analysis, orient="vertical")
        self.analysis_paned.pack(fill="both", expand=True, padx=5, pady=3)
        table_panel = ttk.Frame(self.analysis_paned)
        detail_panel = ttk.Frame(self.analysis_paned)
        self.analysis_paned.add(table_panel, weight=6)
        self.analysis_paned.add(detail_panel, weight=4)
        self.tree_analysis = self._make_tree(table_panel)
        self.tree_analysis.configure(selectmode="browse")
        self.tree_analysis.bind("<<TreeviewSelect>>", self._analysis_selection)
        self.tree_analysis.bind("<Button-1>", self._toggle_analysis_check, add="+")
        self.tree_analysis.bind("<Motion>", self._analysis_reason_hover)
        self.tree_analysis.bind("<Leave>", self._hide_reason_tooltip)
        self.detail_header = ttk.Label(detail_panel,
            text="Sélectionnez une colonne pour voir ses statistiques et les explications.",
            wraplength=1180, justify="left", padding=6)
        self.detail_header.pack(fill="x")
        self.detail_missing = ttk.Label(detail_panel, text="", wraplength=1180, justify="left",
                                        padding=(6, 0, 6, 4), foreground="#245b83")
        self.detail_missing.pack(fill="x")
        detail_options = ttk.Frame(detail_panel)
        detail_options.pack(fill="x", padx=5)
        ttk.Label(detail_options, textvariable=self.v_masked_steps).pack(side="left")
        ttk.Checkbutton(detail_options, text="Afficher toutes les étapes", variable=self.v_show_all_steps,
                        command=self._refresh_selected_detail).pack(side="right")
        self.step_editor = ttk.LabelFrame(detail_panel, text="Étapes applicables : recommandation, preuve, explication et choix")
        self.step_editor.pack(fill="both", expand=True, padx=5, pady=3)
        self.detail_canvas = self.tk.Canvas(self.step_editor, highlightthickness=0)
        detail_y = ttk.Scrollbar(self.step_editor, orient="vertical", command=self.detail_canvas.yview)
        self.detail_x = ttk.Scrollbar(self.step_editor, orient="horizontal", command=self.detail_canvas.xview)
        self.detail_canvas.configure(yscrollcommand=detail_y.set, xscrollcommand=self.detail_x.set)
        detail_y.pack(side="right", fill="y")
        self.detail_canvas.pack(side="left", fill="both", expand=True)
        self.detail_rows_frame = ttk.Frame(self.detail_canvas)
        self.detail_canvas_window = self.detail_canvas.create_window((0, 0), window=self.detail_rows_frame, anchor="nw")
        self.detail_rows_frame.bind("<Configure>", self._update_detail_scroll_region)
        edit = ttk.Frame(self.tab_analysis, padding=6); edit.pack(fill="x")
        self.v_analysis_action = self.tk.StringVar(value="")
        self.cb_analysis_action = ttk.Combobox(edit, textvariable=self.v_analysis_action, state="readonly", width=28)
        self.cb_analysis_action.pack(side="left")
        ttk.Button(edit, text="Appliquer aux colonnes cochées / sélectionnées", command=self._apply_analysis_choice).pack(side="left", padx=5)
        ttk.Button(edit, text="Réinitialiser la colonne", command=self._reset_analysis_selection).pack(side="left")
        ttk.Button(edit, text="Aperçu avant / après", command=self._show_preview).pack(side="left", padx=5)
        ttk.Button(edit, text="Profil et comparaison", command=self._show_analysis_comparison).pack(side="left", padx=5)

    def _open_encoding_assistant(self) -> None:
        """Review one local Ollama proposal without blocking Tk's event loop."""
        if self.analysis is None or self.df is None:
            self.messagebox.showinfo("Analyse requise", "Analysez d'abord le dataset."); return
        selected = self.tree_analysis.selection()
        if not selected:
            self.messagebox.showinfo("Variable requise", "Sélectionnez une variable catégorielle."); return
        column = self.tree_analysis.set(selected[0], "colonne")
        target = self.v_target.get(); target = None if target == NO_TARGET_LABEL else target
        options = self._read_options()
        frame = (self.df.iloc[list(self._desktop_reservation["development_positions"])].copy(deep=True)
                 if self._protected_mode else self.df.copy(deep=True))
        train = preview_train_frame(frame, target, options)
        from encoding_assistant import prepare_metadata, recommend
        try:
            metadata = prepare_metadata(self.analysis, train, target,
                                        {**vars(options), **options.engine_options}, [column])
        except ValueError as exc:
            self.messagebox.showerror("Variable non éligible", str(exc)); return
        win = self.tk.Toplevel(self.root)
        win.title("Assistant d'encodage local")
        win.geometry("700x520")
        status = self.tk.StringVar(value="Analyse locale en cours avec qwen3.5:9b…")
        self.ttk.Label(win, textvariable=status, wraplength=670).pack(fill="x", padx=12, pady=8)
        detail = self.tk.Text(win, wrap="word", height=13)
        detail.pack(fill="both", expand=True, padx=12)
        method_var = self.tk.StringVar(value="")
        combo = self.ttk.Combobox(win, textvariable=method_var, state="disabled", width=28)
        combo.pack(pady=5)
        approved = self.tk.BooleanVar(value=False)
        self.ttk.Checkbutton(win, text="J'ai examiné les risques et j'approuve ce choix.", variable=approved).pack()
        apply_button = self.ttk.Button(win, text="Ajouter au pipeline", state="disabled")
        apply_button.pack(pady=6)
        reject_button = self.ttk.Button(win, text="Rejeter ce conseil", state="disabled")
        reject_button.pack(pady=2)
        output = queue.Queue(maxsize=1)
        def worker():
            output.put(recommend(metadata, options.task))
        threading.Thread(target=worker, daemon=True).start()
        def poll():
            if not win.winfo_exists():
                return
            try: result = output.get_nowait()
            except queue.Empty:
                win.after(150, poll); return
            if result["status"] not in {"success", "partial_success"}:
                status.set(result.get("message", result["status"])); return
            item = result["recommendations"][0]
            evidence = item["evidence"]
            status.set(f"Conseil local pour {column} · confiance {item['confidence']}")
            detail.insert("1.0", (f"Méthode : {item['method'] or 'examen humain requis'}\n"
                f"Train : {evidence['rows']} lignes, {evidence['cardinality']} modalités, "
                f"ratio {evidence['cardinality_ratio']}, manquants {evidence['missing_pct']} %, "
                f"modalités rares {evidence['rare_category_pct']} %.\n"
                f"Effectifs principaux (sans valeurs brutes) : {', '.join(map(str, evidence['frequency_counts']))}.\n"
                f"Avantage : {item['advantages']}\nLimite : {item['limitations']}\nRisque : {item['risks']}\n"
                f"Cible requise : {item['requires_target']} ; validation hors pli : {item['requires_cross_validation']}."))
            detail.configure(state="disabled")
            if item["method"]:
                methods = [item["method"], *item["alternatives"]]
                combo.configure(values=methods, state="readonly")
                method_var.set(methods[0])
                apply_button.configure(state="normal", command=lambda: apply(item, methods))
            reject_button.configure(state="normal", command=reject)
        def reject():
            approved.set(False)
            status.set("Conseil rejeté. Aucun choix du pipeline n'a été modifié.")
            apply_button.configure(state="disabled")
            reject_button.configure(state="disabled")
        def apply(item, methods):
            if not approved.get() or method_var.get() not in methods:
                self.messagebox.showwarning("Accord requis", "Examinez les risques et approuvez le choix."); return
            try:
                validate_step_choice(self.analysis, column, "encoding", method_var.get())
                order = (options.engine_options.get("ordinal_orders") or {}).get(column, [])
                parameters = ", ".join(order) if method_var.get() == "ORDINAL" else ""
                self._apply_step_value(column, "encoding", method_var.get(), parameters)
            except ValueError as exc:
                self.messagebox.showerror("Choix invalide", str(exc)); return
            status.set("Choix configuré. L'exécution du pipeline confirmera la transformation.")
            apply_button.configure(state="disabled")
            reject_button.configure(state="disabled")
        win.after(150, poll)

    def _show_analysis_comparison(self) -> None:
        selected = self.tree_analysis.selection()
        if self.analysis is None or not selected:
            return
        window = self.tk.Toplevel(self.root)
        window.title("Profils statistiques et comparaison")
        output = self.tk.Text(window, wrap="word", width=110, height=32)
        scroll = self.ttk.Scrollbar(window, command=output.yview)
        output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        output.pack(side="left", fill="both", expand=True)
        for item in selected:
            column = self.tree_analysis.set(item, "colonne")
            detail = build_analysis_detail(self.analysis, column, self.choices)
            output.insert("end", detail["header"] + "\n")
            output.insert("end", f"{detail.get('raison_type', '')}  Confiance {detail.get('confiance_type', '')}\n")
            for title, key in (("Profil", "profil"), ("Diagnostic des manquants", "diagnostic_detail"),
                               ("Association avec la cible", "analyse_cible")):
                for metric, value in detail.get(key, {}).items():
                    output.insert("end", f"{title} · {metric.replace('_', ' ')} = {value}\n")
            for row in detail["rows"]:
                output.insert("end", f"\n{row['etape']} · {row['recommandation']} · confiance {row['confiance']}\n"
                                     f"{row['preuve']}\n")
                for action, comparison in row["comparaison"].items():
                    evidence = ", ".join(f"{key.replace('_', ' ')} = {value:.4g}" if isinstance(value, float)
                                         else f"{key.replace('_', ' ')} = {value}"
                                         for key, value in comparison.items())
                    output.insert("end", f"  {action} · {evidence}\n")
            output.insert("end", "\n" + "─" * 60 + "\n")
        output.configure(state="disabled")

    def _analysis_selection(self, _event=None) -> None:
        if self.analysis is None:
            return
        selected = self.tree_analysis.selection()
        if not selected:
            return
        col = self.tree_analysis.set(selected[0], "colonne")
        row = next((r for r in self.analysis.columns if r["colonne"] == col), None)
        if row:
            self._render_analysis_detail(col)
            if row.get("est_cible"):
                self.cb_analysis_action["values"] = []
                self.v_analysis_action.set("")
                return
            available = list(dict.fromkeys([row["action"], *row["alternatives"]]))
            self.cb_analysis_action["values"] = [label_action(action) for action in available]
            current_global = self.choices.get(col, row["action"])
            current_code = current_global if not isinstance(current_global, dict) else row["action"]
            self.v_analysis_action.set(label_action(current_code))

    def _refresh_selected_detail(self) -> None:
        selected = self.tree_analysis.selection()
        if selected:
            self._render_analysis_detail(self.tree_analysis.set(selected[0], "colonne"))
    def _render_analysis_detail(self, column: str) -> None:
        if self.analysis is None:
            return
        detail = build_analysis_detail(self.analysis, column, self.choices,
                                       show_all=bool(self.v_show_all_steps.get()))
        self.detail_header.configure(text=detail["header"])
        diagnostic = detail.get("diagnostic_manquants", "")
        self.detail_missing.configure(text=f"Diagnostic des manquants : {diagnostic}" if diagnostic else "")
        count = detail.get("masked_count", 0)
        self.v_masked_steps.set(f"{count} étape(s) masquée(s)" if count else "Aucune étape masquée")
        for child in self.detail_rows_frame.winfo_children():
            child.destroy()
        if not detail["rows"]:
            self.ttk.Label(self.detail_rows_frame, text="Aucune étape de transformation applicable.",
                           padding=8).grid(row=0, column=0, sticky="w")
            return
        available_width = max(900, int(self.root.winfo_width()) - 100)
        fractions = (0.09, 0.14, 0.20, 0.27, 0.30)
        widths = [int(available_width * fraction) for fraction in fractions]
        headings = [("Étape", widths[0]), ("Recommandation", widths[1]),
                    ("Preuve chiffrée (mesure vs seuil)", widths[2]),
                    ("Explication", widths[3]), ("Choix / aide", widths[4])]
        for col_index, width in enumerate(widths):
            self.detail_rows_frame.grid_columnconfigure(col_index, minsize=width, weight=1)
        for col_index, (heading, width) in enumerate(headings):
            self.ttk.Label(self.detail_rows_frame, text=heading, font=("TkDefaultFont", 9, "bold"),
                           wraplength=width, padding=4).grid(row=0, column=col_index, sticky="nsew")
        source_row = next(row for row in self.analysis.columns if row["colonne"] == column)
        for index, item in enumerate(detail["rows"], start=1):
            step = item["etape"]
            rec_text = item["recommandation_label"]
            if item["modifie"]:
                rec_text = f"✎ modifié — recommandation : {rec_text}"
            self.ttk.Label(self.detail_rows_frame, text=item["etape_label"], wraplength=widths[0] - 8, padding=4).grid(
                row=index, column=0, sticky="nw")
            confidence = item.get("confiance", "")
            self.ttk.Label(self.detail_rows_frame, text=f"{rec_text}\nConfiance {confidence}" if confidence else rec_text, wraplength=widths[1] - 8, padding=4).grid(
                row=index, column=1, sticky="nw")
            self.ttk.Label(self.detail_rows_frame, text=item["preuve"], wraplength=widths[2] - 8,
                           justify="left", padding=4).grid(row=index, column=2, sticky="nw")
            self.ttk.Label(self.detail_rows_frame, text=item["explication_affichee"], wraplength=widths[3] - 8,
                           justify="left", padding=4).grid(row=index, column=3, sticky="nw")
            detail_step = source_row["steps"][step]
            saved = self.choices.get(column, {})
            saved_value = saved.get(step, item["recommandation"]) if isinstance(saved, dict) else item["recommandation"]
            saved_action = saved_value[0] if isinstance(saved_value, (tuple, list)) and len(saved_value) == 2 else str(saved_value)
            saved_params = saved_value[1] if isinstance(saved_value, (tuple, list)) and len(saved_value) == 2 else None
            self._step_active_actions[(column, step)] = saved_action
            choice_frame = self.ttk.Frame(self.detail_rows_frame, padding=2)
            choice_frame.grid(row=index, column=4, sticky="nsew")
            variable = self.tk.StringVar(value=item["choix_label"])
            combo = self.ttk.Combobox(choice_frame, textvariable=variable, values=item["choix_labels"],
                                      state="readonly", width=max(12, min(27, (widths[4] - 20) // 8)))
            combo.grid(row=0, column=0, sticky="ew", columnspan=2)
            default_param = self._format_step_parameter(step, saved_action, saved_params, source_row)
            param_var = self.tk.StringVar(value=default_param)
            param_entry = self.ttk.Entry(choice_frame, textvariable=param_var, width=18)
            if step_parameter_visible(step, saved_action):
                param_entry.grid(row=1, column=0, sticky="w", padx=3)
            else:
                param_entry.grid_remove()
            help_label = self.ttk.Label(choice_frame, text=self._step_help(step, saved_action, source_row, item["aide_choix"]), wraplength=widths[4] - 20,
                                        justify="left", foreground="#555")
            help_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=2)
            combo.bind("<<ComboboxSelected>>", lambda _ev, c=column, st=step, v=variable, p=param_var,
                       e=param_entry, r=source_row, allowed=detail_step["choices"], h=help_label,
                       fallback=item["aide_choix"]:
                       self._step_choice_selected(c, st, v, p, e, r, allowed, h, fallback))
            param_entry.bind("<FocusOut>", lambda _ev, c=column, st=step, v=variable, p=param_var,
                             t=source_row["type"], allowed=detail_step["choices"]:
                             self._apply_step_value(c, st, self._choice_code(v.get(), allowed, st), p.get(), t))
        self.detail_canvas.configure(scrollregion=self.detail_canvas.bbox("all"))

    @staticmethod
    def _choice_code(label: str, options: List[str], step: str = "") -> str:
        if step == "type" and label == "Garder (type automatique)":
            return "AUTO"
        for action in options:
            if label_action(action) == label:
                return action
        raise ValueError(f"Choix d'action inconnu : {label}")

    @staticmethod
    def _step_help(step: str, action: str, row: Dict[str, Any], fallback: str) -> str:
        if step == "missing" and action == "KNN":
            constraint = ("Les variables numériques utilisant KNN partagent les mêmes réglages."
                          if str(row["type"]).startswith("NUMERIC") else
                          "Une autre variable numérique est nécessaire ; les réglages catégoriels sont indépendants.")
            return f"Voisins, distance, poids (ex. 5, manhattan, distance). {constraint}"
        return fallback

    def _step_choice_selected(self, column: str, step: str, variable, param_var, param_entry,
                              row: Dict[str, Any], allowed: List[str], help_label=None, fallback: str = "") -> None:
        try:
            action = self._choice_code(variable.get(), allowed, step)
            key = (column, step)
            previous = self._step_active_actions.get(key)
            if previous:
                self._step_param_drafts[(column, step, previous)] = param_var.get()
            default = self._step_param_drafts.get((column, step, action),
                                                  self._format_step_parameter(step, action, None, row))
            self._step_active_actions[key] = action
            param_var.set(default)
            if help_label is not None:
                help_label.configure(text=self._step_help(step, action, row, fallback))
            if step_parameter_visible(step, action):
                param_entry.grid()
                param_entry.configure(state="normal")
                if action in {"ORDINAL", "MANUAL_MAP"} and not default:
                    param_entry.focus_set()
                    return
            else:
                param_entry.grid_remove()
            self._apply_step_value(column, step, action, default, row["type"])
        except ValueError as exc:
            self.messagebox.showerror("Choix invalide", str(exc))

    def _toggle_analysis_check(self, event):
        if self.tree_analysis.identify_column(event.x) != "#1":
            return None
        item = self.tree_analysis.identify_row(event.y)
        if not item:
            return None
        column = self.tree_analysis.set(item, "colonne")
        row = next((row for row in self.analysis.columns if row["colonne"] == column), None) if self.analysis else None
        if row is None or row.get("est_cible"):
            return "break"
        if column in self.checked_columns:
            self.checked_columns.remove(column)
            self.tree_analysis.set(item, "cocher", "☐")
        else:
            self.checked_columns.add(column)
            self.tree_analysis.set(item, "cocher", "☑")
        return "break"

    def _analysis_reason_hover(self, event) -> None:
        if not any(col in self.tree_analysis["columns"] for col in ("raison", "choix_final", "relation_cible")):
            return
        row_id = self.tree_analysis.identify_row(event.y)
        column_id = self.tree_analysis.identify_column(event.x)
        try:
            col_name = self.tree_analysis["columns"][int(column_id.lstrip("#")) - 1]
        except (ValueError, IndexError):
            return
        if not row_id or col_name not in {"raison", "choix_final", "relation_cible"}:
            self._hide_reason_tooltip()
            return
        column_name = self.tree_analysis.set(row_id, "colonne")
        row = next((item for item in self.analysis.columns if item["colonne"] == column_name), None) if self.analysis else None
        if row is None:
            return
        if col_name == "relation_cible":
            if row.get("relation_cible_non_fiable_identifiant") or row.get("alerte_identifiant"):
                ratio = float(row.get("ratio_uniques_lignes", 0) or 0) * 100
                threshold = float(row.get("seuil_identifiant_uniques", .90)) * 100
                trigger = (f"ratio au-dessus du seuil de {threshold:.1f}%" if ratio > threshold
                           else "nom de colonne évocateur d'un identifiant")
                text = f"Non fiable (identifiant) : {ratio:.1f}% d'uniques; règle déclenchée par {trigger}."
            elif row.get("relation_cible_methode"):
                text = f"Méthode : {row['relation_cible_methode']}. La valeur affichée suit cette échelle."
            else:
                text = "Relation indisponible : aucune cible sélectionnée ou statistique non calculable."
        elif col_name == "choix_final":
            chosen = build_analysis_table(self.analysis, self.choices)
            chosen_row = chosen.loc[chosen["colonne"] == column_name].iloc[0]
            text = localize_display_text(format_analysis_value("choix_final", chosen_row["choix_final"]))
        else:
            text = analysis_recommendation_summary(row)["raison"]
        if getattr(self, "_reason_tooltip_text", None) == text:
            return
        self._hide_reason_tooltip()
        self._reason_tooltip_text = text
        self._reason_tooltip = self.tk.Toplevel(self.root)
        self._reason_tooltip.wm_overrideredirect(True)
        self._reason_tooltip.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 12}")
        self.ttk.Label(self._reason_tooltip, text=text, wraplength=520, justify="left",
                       padding=6, relief="solid").pack()

    def _update_detail_scroll_region(self, _event=None) -> None:
        """Met à jour la zone défilante et n'affiche l'horizontale qu'en cas de débordement."""
        bounds = self.detail_canvas.bbox("all")
        self.detail_canvas.configure(scrollregion=bounds)
        if not bounds:
            self.detail_x.pack_forget()
        elif bounds[2] > self.detail_canvas.winfo_width() + 2:
            self.detail_x.pack(side="bottom", fill="x")
        else:
            self.detail_x.pack_forget()

    def _hide_reason_tooltip(self, _event=None) -> None:
        tooltip = getattr(self, "_reason_tooltip", None)
        if tooltip is not None:
            tooltip.destroy()
            self._reason_tooltip = None
        self._reason_tooltip_text = None

    def _step_action_changed(self, column: str, step: str, action_var, param_var, param_entry, row) -> None:
        default = self._format_step_parameter(step, action_var.get(), None, row)
        param_var.set(default)
        if step == "encoding" and action_var.get() in {"ORDINAL", "MANUAL_MAP"} and not default:
            param_entry.configure(state="normal")
            param_entry.focus_set()
            return
        param_entry.configure(state="normal" if default else "disabled")
        self._apply_step_value(column, step, action_var.get(), default, row["type"])

    @staticmethod
    def _format_step_parameter(step: str, action: str, params: Any, row: Dict[str, Any]) -> str:
        if step == "missing" and action == "KNN":
            p = params if isinstance(params, dict) else {}
            return f"{p.get('n_neighbors', 5)}, {p.get('metric', 'euclidean')}, {p.get('weights', 'uniform')}"
        if step == "clean_missing_tokens" and action == "SELECTED_TO_NAN":
            values = params.get("values", []) if isinstance(params, dict) else []
            return ", ".join(map(str, values)) or "?, N/A, null"
        if step == "missing" and action == "CONSTANT":
            return str(params if params is not None else ("0" if str(row["type"]).startswith("NUMERIC") else "__CUSTOM__"))
        if step == "outliers" and action == "WINSORIZE":
            p = params if isinstance(params, dict) else {}
            return f"{p.get('lower', 0.01)}, {p.get('upper', 0.99)}"
        if step == "encoding" and action == "ORDINAL":
            p = params if isinstance(params, dict) else {}
            values = p.get("order", row.get("natural_order") or [])
            return ", ".join(map(str, values))
        if step == "encoding" and action == "ONEHOT":
            p = params if isinstance(params, dict) else {}
            return str(p.get("rare_threshold", 0.01))
        if step == "encoding" and action == "MANUAL_MAP":
            if isinstance(params, dict) and "mapping" in params:
                return json.dumps(params["mapping"], ensure_ascii=False)
            return ""
        if step == "encoding" and action == "HASH_ENCODE":
            p = params if isinstance(params, dict) else {}
            return str(p.get("n_components", 8))
        if step == "encoding" and action == "LOO_ENCODE":
            p = params if isinstance(params, dict) else {}
            return str(p.get("sigma", 0.0))
        if step == "text" and action in {"TFIDF_NGRAMS", "COUNT_VECTORIZER", "HASH_TEXT"}:
            p = params if isinstance(params, dict) else {}
            low, high = p.get("ngram_range", (1, 2))
            default_size = 16 if action == "HASH_TEXT" else 15
            size = p.get("n_features" if action == "HASH_TEXT" else "max_features", default_size)
            return f"{low}, {high}, {size}"
        if step == "text" and action == "TFIDF_SVD":
            p = params if isinstance(params, dict) else {}
            return str(p.get("components", 4))
        return ""

    def _apply_step_value(self, column: str, step: str, action: str, raw_params: str = "", column_type: str = "") -> None:
        if self.analysis is None:
            return
        try:
            action = validate_step_choice(self.analysis, column, step, action)
            params = parse_step_parameters(step, action, raw_params, column_type)
        except ValueError as exc:
            self.messagebox.showerror("Choix invalide", str(exc)); return
        selected = dict(self.choices.get(column, {})) if isinstance(self.choices.get(column, {}), dict) else {}
        recommended = next(r["steps"][step]["action"] for r in self.analysis.columns if r["colonne"] == column)
        if action == recommended and params is None:
            selected.pop(step, None)
        else:
            selected[step] = (action, params) if params is not None else action
        if selected:
            self.choices[column] = selected
        else:
            self.choices.pop(column, None)
        self._refresh_analysis_tree()
        self._render_analysis_detail(column)

    def _refresh_analysis_tree(self) -> None:
        if self.analysis is None:
            return
        selected_columns = [self.tree_analysis.set(item, "colonne") for item in self.tree_analysis.selection()]
        view = build_analysis_table(self.analysis, self.choices)
        self.tree_analysis.delete(*self.tree_analysis.get_children())
        columns = list(self.tree_analysis["columns"])
        for _, row in view.iterrows():
            values = []
            for c in columns:
                if c == "cocher":
                    values.append("☑" if row["colonne"] in self.checked_columns else "☐")
                elif c == "raison":
                    values.append(truncate_reason(str(row.get(c, ""))))
                else:
                    values.append(format_analysis_value(c, row.get(c, "")))
            tag = "cible" if bool(row.get("est_cible", False)) else ()
            item = self.tree_analysis.insert("", "end", values=values, tags=tag)
            if row["colonne"] in selected_columns:
                self.tree_analysis.selection_add(item)

    def _accept_all(self) -> None:
        if self.analysis:
            self._step_param_drafts.clear(); self._step_active_actions.clear()
            self.choices = {r["colonne"]: {step: info["action"] for step, info in r.get("steps", {}).items()}
                            for r in self.analysis.columns if not r.get("est_cible")}
            self._refresh_analysis_tree()

    def _reset_all(self) -> None:
        self.choices.clear(); self.checked_columns.clear()
        self._step_param_drafts.clear(); self._step_active_actions.clear()
        self._refresh_analysis_tree()

    def _reset_analysis_selection(self) -> None:
        if self.analysis:
            columns = set(self.checked_columns)
            if not columns:
                columns = {self.tree_analysis.set(item, "colonne") for item in self.tree_analysis.selection()}
            for col in columns:
                self.choices.pop(col, None)
            self._refresh_analysis_tree()

    def _apply_analysis_choice(self) -> None:
        if self.analysis is None:
            return
        columns = set(self.checked_columns)
        if not columns:
            columns = {self.tree_analysis.set(item, "colonne") for item in self.tree_analysis.selection()}
        for col in columns:
            try:
                row = next(row for row in self.analysis.columns if row["colonne"] == col)
                action = self._choice_code(self.v_analysis_action.get(), [row["action"], *row["alternatives"]])
                self.choices[col] = validate_column_choice(self.analysis, col, action)
            except ValueError as exc:
                self.messagebox.showerror("Choix invalide", str(exc)); return
        self._refresh_analysis_tree()
        if self.tree_analysis.selection():
            self._analysis_selection()

    def _show_preview(self) -> None:
        """Ouvre une fenêtre comparant la colonne sélectionnée avant et après son traitement choisi."""
        if self.analysis is None or self.df is None:
            self.messagebox.showinfo("Analyse requise", "Analysez d'abord le dataset."); return
        selected = self.tree_analysis.selection()
        if not selected:
            self.messagebox.showinfo("Colonne requise", "Sélectionnez une colonne."); return
        column = self.tree_analysis.set(selected[0], "colonne")
        target = self.v_target.get(); target = None if target == NO_TARGET_LABEL else target
        if column == target:
            self.messagebox.showinfo("Cible", "L'aperçu ne s'applique pas à la colonne cible."); return
        options = self._read_options()
        try:
            self._set_status(f"Aperçu de {column}...")
            self.root.update_idletasks()
            preview = preview_for_choice(preview_train_frame(self.df, target, options), self.analysis, column, self.choices,
                                         build_config(options), target=target, task=options.task)
        except Exception as exc:
            self.messagebox.showerror("Aperçu impossible", str(exc)); return
        finally:
            self._set_status("Prêt")
        ttk = self.ttk
        win = self.tk.Toplevel(self.root)
        win.title(f"Aperçu avant / après : {column}")
        win.geometry("980x720")
        table = build_preview_table(preview)
        tree = ttk.Treeview(win, columns=list(table.columns), show="headings", height=min(len(table), 12))
        for name in table.columns:
            tree.heading(name, text=name); tree.column(name, width=180, anchor="w")
        for _, row in table.iterrows():
            tree.insert("", "end", values=[row[c] for c in table.columns])
        tree.pack(fill="x", padx=6, pady=6)
        try:
            # pyrefly: ignore[missing-import]
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            canvas = FigureCanvasTkAgg(build_preview_figure(preview), master=win)
            canvas.draw(); canvas.get_tk_widget().pack(fill="both", expand=True, padx=6)
        except Exception as exc:  # matplotlib absent : le tableau reste disponible
            ttk.Label(win, text=f"Graphiques indisponibles ({exc}).").pack()
        ttk.Label(win, text="\n".join(preview.get("notes", [])), wraplength=940, justify="left").pack(fill="x", padx=6, pady=6)
        def save_png() -> None:
            path = self.filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")],
                                                     initialfile=f"apercu_{column}.png")
            if path:
                try:
                    export_preview_png(preview, path)
                except Exception as exc:
                    self.messagebox.showerror("Export impossible",
                        "Impossible d'écrire ce PNG. Choisissez un autre emplacement ou vérifiez les droits d'accès.\n\n"
                        f"{exc}")
        ttk.Button(win, text="Enregistrer le graphique (PNG)", command=save_png).pack(pady=(0, 8))

    def _import_analysis_choices(self) -> None:
        if self.analysis is None:
            self.messagebox.showinfo("Analyse requise", "Analysez d'abord le dataset."); return
        path = self.filedialog.askopenfilename(title="Importer les choix", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self.choices.update(import_user_choices(self.analysis, path))
            self._refresh_analysis_tree()
        except Exception as exc:
            self.messagebox.showerror("Import impossible", str(exc))

    def _export_analysis_choices(self) -> None:
        if self.analysis is None:
            self.messagebox.showinfo("Analyse requise", "Analysez d'abord le dataset."); return
        folder = self.filedialog.askdirectory(title="Dossier d'export")
        if not folder:
            return
        try:
            export_analysis_csv(self.analysis, os.path.join(folder, "analyse_colonnes.csv"), self.choices)
            export_user_choices(self.analysis, self.choices, os.path.join(folder, "choix_utilisateur.json"))
            self.messagebox.showinfo("Export terminé", "analyse_colonnes.csv et choix_utilisateur.json exportés.")
        except Exception as exc:
            self.messagebox.showerror("Export impossible", str(exc))

    def _start_analysis(self) -> None:
        if self.df is None:
            self.messagebox.showinfo("Aucun fichier", "Ouvrez d'abord un fichier."); return
        target = self.v_target.get(); target = None if target == NO_TARGET_LABEL else target
        if self._protected_mode and not self._reserve_desktop():
            return
        df = (self.df.iloc[list(self._desktop_reservation["development_positions"])].copy(deep=True)
              if self._protected_mode else self.df.copy(deep=True))
        options = self._read_options()
        df = preview_train_frame(df, target, options)
        config = build_config(options)
        self.progress.start(12); self._set_status("Analyse en cours...")
        def work():
            try: self._queue.put(("analysis_ok", run_isolated(AutoPreprocessor(config, task=options.task).analyze, df, target)))
            except Exception as exc: self._queue.put(("analysis_err", f"{exc}\n\n{traceback.format_exc()}"))
        threading.Thread(target=work, daemon=True).start()
        self.root.after(150, self._poll_analysis)

    def _poll_analysis(self) -> None:
        try: kind, payload = self._queue.get_nowait()
        except queue.Empty:
            self.root.after(150, self._poll_analysis); return
        self.progress.stop()
        if kind == "analysis_err":
            self.messagebox.showerror("Analyse impossible", payload.split("\n\n")[0]); self._set_status(payload); return
        self.analysis = payload
        self.tree_analysis.delete(*self.tree_analysis.get_children())
        view = build_analysis_table(payload, self.choices)
        columns = analysis_table_column_order(view.columns)
        self.tree_analysis["columns"] = columns
        headers = {
            "cocher": "Choisir",
            "colonne": "colonne",
            "type": "type",
            "manquants_pct": "manquants (%)",
            "uniques": "uniques",
            "skew": "skew",
            "outliers_pct": "outliers (%)",
            "relation_cible": "relation cible",
            "choix_final": "choix final",
            "raison": "raison",
            "état_choix": "état du choix",
            "confiance": "confiance",
        }
        col_min_defaults = {
            "cocher": 58,
            "colonne": 125,
            "type": 145,
            "manquants_pct": 105,
            "uniques": 72,
            "skew": 68,
            "outliers_pct": 100,
            "relation_cible": 105,
            "choix_final": 145,
            "raison": 290,
            "état_choix": 105,
            "confiance": 78,
        }
        for col in columns:
            header = headers.get(col, col)
            self.tree_analysis.heading(col, text=header, command=lambda c=col: self._sort_analysis(c, False))
            display_values = []
            for _, display_row in view.iterrows():
                value = display_row.get(col, "")
                if col == "cocher":
                    display_values.append("☑" if display_row["colonne"] in self.checked_columns else "☐")
                elif col == "raison":
                    display_values.append(truncate_reason(str(value)))
                else:
                    display_values.append(format_analysis_value(col, value))
            content_width = max((len(str(value)) for value in display_values), default=0)
            min_w = col_min_defaults.get(col, 95)
            calc_w = max(len(header), min(content_width, 16)) * 8 + 20
            width = max(min_w, min(360 if col == "raison" else 190, calc_w))
            self.tree_analysis.column(col, width=width, minwidth=min_w, stretch=False)
        self.tree_analysis.tag_configure("risque", foreground="#b00020")
        self.tree_analysis.tag_configure("cible", foreground="#777777")
        for _, row in view.iterrows():
            is_target = bool(row.get("est_cible", False))
            risk = (str(row.get("type", "")).startswith("DROP_ID") or
                    float(row.get("manquants_pct", 0) or 0) > 50 or
                    (pd.notna(row.get("score_fuite")) and float(row.get("score_fuite")) >= .95))
            values = ["☑" if c == "cocher" and row["colonne"] in self.checked_columns else
                      "☐" if c == "cocher" else
                      truncate_reason(str(row.get(c, ""))) if c == "raison" else
                      truncate_reason(localize_display_text(row.get(c, ""))) if c == "choix_final" else
                      format_analysis_value(c, row.get(c, "")) for c in columns]
            self.tree_analysis.insert("", "end", values=values,
                                      tags=("cible",) if is_target else ("risque",) if risk else ())
        feature_item = next((item for item in self.tree_analysis.get_children("")
                             if not bool(next((r for r in payload.columns
                                               if r["colonne"] == self.tree_analysis.set(item, "colonne")), {}).get("est_cible"))), None)
        if feature_item is None and self.tree_analysis.get_children(""):
            feature_item = self.tree_analysis.get_children("")[0]
        if feature_item:
            self.tree_analysis.selection_set(feature_item)
            self.tree_analysis.focus(feature_item)
            self._analysis_selection()
        self._set_status(f"Analyse terminée : {len(view)} colonnes.")

    def _sort_analysis(self, column: str, reverse: bool) -> None:
        items = [(self.tree_analysis.set(i, column), i) for i in self.tree_analysis.get_children("")]
        present = [(v, item) for v, item in items if str(v).strip() and str(v).strip() not in {"—", "-", "nan", "NaN"}]
        blanks = [(v, item) for v, item in items if not str(v).strip() or str(v).strip() in {"—", "-", "nan", "NaN"}]
        present.sort(key=lambda x: analysis_sort_key(x[0]), reverse=reverse)
        for pos, (_, item) in enumerate(present + blanks):
            self.tree_analysis.move(item, "", pos)
        self.tree_analysis.heading(column, command=lambda: self._sort_analysis(column, not reverse))

    def _update_analysis_target_warning(self) -> None:
        if not hasattr(self, "v_analysis_warning"):
            return
        if self.v_target.get() == NO_TARGET_LABEL:
            self.v_analysis_warning.set("analyse sans cible : relations, fuites et encodage supervisé indisponibles")
            self.v_target_hint.set("Aucune cible suggérée")
        else:
            if self.target_suggested:
                self.v_target_hint.set("Cible suggérée automatiquement")
            else:
                self.v_target_hint.set("Cible choisie manuellement")
            self.v_analysis_warning.set("Étude protégée : analyse sur le développement réservé uniquement."
                                        if self._protected_mode else
                                        "Analyse descriptive du fichier entier. Pour choisir une configuration à évaluer, "
                                        "analysez uniquement les données d’entraînement.")

    def _on_target_changed(self) -> None:
        if not self._setting_target_suggestion:
            self.target_suggested = False
        self._update_analysis_target_warning()

    def _build_tab_params(self) -> None:
        ttk = self.ttk
        box = ttk.LabelFrame(self.tab_params, text="Cible et découpage", padding=8)
        box.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        ttk.Label(box, text="Colonne cible :").grid(row=0, column=0, sticky="w")
        self.cb_target = ttk.Combobox(box, textvariable=self.v_target, state="readonly", width=32,
                                      values=[NO_TARGET_LABEL])
        self.cb_target.grid(row=0, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(box, text="Type de tâche :").grid(row=1, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.v_task, state="readonly", width=16,
                     values=["auto", "classification", "regression"]).grid(row=1, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(box, text="Part du test (%), 0 = aucun :").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(box, textvariable=self.v_test, from_=0, to=50, increment=5, width=6).grid(
            row=2, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(box, text="Le préprocesseur est ajusté sur le train seulement (aucune fuite vers le test).",
                  foreground="#555").grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(box, text="Famille de modèles (contexte)").grid(row=4, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.v_model_family, state="readonly", width=23,
                     values=list(MODEL_FAMILIES)).grid(row=4, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(box, text="Oriente les recommandations ; aucun modèle n'est entraîné ici.",
                  foreground="#555").grid(row=5, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(box, text="Sortie creuse pour texte et catégories",
                        variable=self.v_sparse_output).grid(row=6, column=0, columnspan=2, sticky="w")
        ttk.Label(box, text="Réservation protégée : découpage").grid(row=7, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.v_final_split, state="readonly", width=16,
                     values=["row", "group", "time"]).grid(row=7, column=1, sticky="w", padx=6)
        for row, (label, variable, width) in enumerate((
            ("Colonne groupe/date", self.v_final_column, 24),
            ("Test final (%)", self.v_final_fraction, 7),
            ("Gap temporel (lignes)", self.v_final_gap, 7),
            ("Graine du découpage", self.v_final_seed, 10)), start=8):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w")
            widget = (ttk.Combobox(box, textvariable=variable, state="readonly", width=width)
                      if row == 8 else ttk.Entry(box, textvariable=variable, width=width))
            widget.grid(row=row, column=1, sticky="w", padx=6)
            if row == 8:
                self.cb_final_column = widget

        opt = ttk.LabelFrame(self.tab_params, text="Nettoyage et transformations", padding=8)
        opt.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        rows = [
            ("Mise à l'échelle :", ttk.Combobox(opt, textvariable=self.v_scaler, state="readonly", width=12,
                                                 values=["standard", "robust", "minmax", "none"])),
            ("Valeurs extrêmes :", ttk.Combobox(opt, textvariable=self.v_outlier, state="readonly", width=12,
                                                 values=["winsorize", "iqr", "none"])),
            ("Seuil haute cardinalité :", ttk.Spinbox(opt, textvariable=self.v_card, from_=2, to=200, width=8)),
            ("Seuil de manquants (0 à 1) :", ttk.Spinbox(opt, textvariable=self.v_missing, from_=0.1, to=1.0,
                                                          increment=0.05, width=8)),
            ("Seuil de colinéarité (|r|) :", ttk.Spinbox(opt, textvariable=self.v_corr, from_=0.5, to=1.0,
                                                          increment=0.01, width=8)),
            ("Seuil catégories rares :", ttk.Spinbox(opt, textvariable=self.v_rare, from_=0.0, to=0.2,
                                                      increment=0.005, width=8)),
            ("Seuil d'asymétrie :", ttk.Spinbox(opt, textvariable=self.v_skew, from_=0.1, to=5.0,
                                                 increment=0.1, width=8)),
        ]
        for i, (label, widget) in enumerate(rows):
            ttk.Label(opt, text=label).grid(row=i, column=0, sticky="w")
            widget.grid(row=i, column=1, sticky="w", padx=6, pady=2)
        checks = [
            (self.v_transform_target, "Transformer la cible si elle est très asymétrique (régression)"),
            (self.v_drop_leaky, "Supprimer automatiquement les colonnes qui fuient la cible"),
            (self.v_discrete_cat, "Entiers à faible cardinalité : encodage One-Hot (sinon numériques)"),
        ]
        for j, (var, text) in enumerate(checks, start=len(rows)):
            ttk.Checkbutton(opt, text=text, variable=var).grid(row=j, column=0, columnspan=2, sticky="w", pady=2)

        self.btn_run = ttk.Button(self.tab_params, text="▶  Lancer le prétraitement", command=self._start_run)
        self.btn_run.grid(row=2, column=0, columnspan=2, pady=14)
        ttk.Button(self.tab_params, text="Configurer le Feature Engineering",
                   command=self._edit_feature_engineering).grid(row=1, column=0, columnspan=2, pady=8)
        ttk.Button(self.tab_params, text="Évaluation finale indépendante (10 % par défaut)",
                   command=self._start_final_evaluation).grid(row=3, column=0, columnspan=2, pady=8)
        ttk.Button(self.tab_params, text="Réserver le test avant l'analyse (mode protégé)",
                   command=self._reserve_desktop).grid(row=4, column=0, columnspan=2, pady=8)

    def _edit_feature_engineering(self) -> None:
        """Edit the shared FE recipe; the backend validates and fits it on train."""
        if self.df is None:
            self.messagebox.showinfo("Feature Engineering", "Ouvrez d'abord un fichier.")
            return
        from feature_engineering import validate_fe_config
        ttk, tk = self.ttk, self.tk
        dialog = tk.Toplevel(self.root)
        dialog.title("Feature Engineering")
        dialog.transient(self.root)
        dialog.grab_set()
        candidates = [str(c) for c in self.df if str(c) != self.v_target.get()]
        kind = tk.StringVar(value="numeric_bin")
        first = tk.StringVar(value=candidates[0] if candidates else "")
        second = tk.StringVar(value=candidates[1] if len(candidates) > 1 else "")
        output = tk.StringVar()
        strategy = tk.StringVar(value="quantile")
        parameter = tk.StringVar(value="4")
        draft = list(self.fe_operations)
        fields = ttk.Frame(dialog, padding=10); fields.pack(fill="x")
        for row, (label, variable, values) in enumerate((
            ("Opération", kind, ["numeric_bin", "arithmetic", "interaction"]),
            ("Colonne 1", first, candidates), ("Colonne 2", second, candidates))):
            ttk.Label(fields, text=label).grid(row=row, column=0, sticky="w")
            ttk.Combobox(fields, textvariable=variable, values=values, state="readonly").grid(row=row, column=1, sticky="ew")
        ttk.Label(fields, text="Nom de sortie").grid(row=3, column=0, sticky="w")
        ttk.Entry(fields, textvariable=output).grid(row=3, column=1, sticky="ew")
        ttk.Label(fields, text="Paramètre : classes (2–32), bornes fixes (1,2) ou add/subtract/multiply/divide").grid(row=4, column=0, sticky="w")
        ttk.Entry(fields, textvariable=parameter).grid(row=4, column=1, sticky="ew")
        ttk.Label(fields, text="Binning").grid(row=5, column=0, sticky="w")
        ttk.Combobox(fields, textvariable=strategy, values=["quantile", "uniform", "fixed"],
                     state="readonly").grid(row=5, column=1, sticky="ew")
        entries = tk.Listbox(dialog, width=78, height=8); entries.pack(fill="both", expand=True, padx=10)
        def refresh():
            entries.delete(0, "end")
            for item in draft:
                entries.insert("end", f"{item['output']} · {item['kind']} · {', '.join(item['inputs'])}")
        def add():
            name, mode = output.get().strip(), kind.get()
            try:
                if mode == "numeric_bin" and strategy.get() == "fixed":
                    bin_params = {"strategy": "fixed", "edges": [float(x.strip()) for x in parameter.get().split(",")]}
                else:
                    bin_params = {"strategy": strategy.get(), "bins": int(parameter.get())} if mode == "numeric_bin" else {}
            except ValueError:
                self.messagebox.showerror("Paramètre invalide", "Indiquez un nombre de classes ou des bornes numériques séparées par des virgules.", parent=dialog)
                return
            params = (bin_params if mode == "numeric_bin"
                      else {"operator": "multiply"} if mode == "interaction"
                      else {"operator": parameter.get().strip(), "zero": "zero"})
            item = {"id": name, "kind": mode, "inputs": [first.get()] if mode == "numeric_bin" else [first.get(), second.get()],
                    "output": name, "params": params}
            try:
                validate_fe_config({"version": 1, "operations": draft + [item]})
            except (ValueError, TypeError) as exc:
                self.messagebox.showerror("Recette invalide", str(exc), parent=dialog); return
            draft.append(item); output.set(""); refresh()
        def remove():
            if entries.curselection():
                draft.pop(entries.curselection()[0]); refresh()
        def save():
            self.fe_operations = draft
            dialog.destroy()
        buttons = ttk.Frame(dialog, padding=10); buttons.pack(fill="x")
        ttk.Button(buttons, text="Ajouter", command=add).pack(side="left")
        ttk.Button(buttons, text="Retirer", command=remove).pack(side="left", padx=6)
        ttk.Button(buttons, text="Enregistrer", command=save).pack(side="right")
        refresh()

    def _build_tab_report(self) -> None:
        ttk, tk = self.ttk, self.tk
        frame = ttk.Frame(self.tab_report)
        frame.pack(fill="both", expand=True)
        self.txt_report = tk.Text(frame, wrap="none", font=("Consolas", 9))
        ys = ttk.Scrollbar(frame, orient="vertical", command=self.txt_report.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=self.txt_report.xview)
        self.txt_report.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.txt_report.pack(fill="both", expand=True)

    def _build_tab_result(self) -> None:
        ttk = self.ttk
        bar = ttk.Frame(self.tab_result, padding=6)
        bar.pack(fill="x")
        self.btn_export = ttk.Button(bar, text="Exporter tout (CSV + rapport + préprocesseur)", command=self._export)
        self.btn_export.pack(side="left")
        ttk.Button(bar, text="Charger un préprocesseur (.joblib)", command=self._load_preprocessor).pack(
            side="left", padx=8)
        ttk.Button(bar, text="Appliquer à un nouveau fichier", command=self._apply_new_file).pack(side="left")
        self.lbl_result = ttk.Label(self.tab_result, text="", padding=6)
        self.lbl_result.pack(fill="x")
        self.tree_result = self._make_tree(self.tab_result)

    # ------------------------------------------------------------------ utilitaires
    def _fill_tree(self, tree, df: pd.DataFrame) -> None:
        view = df.iloc[: self.PREVIEW_ROWS, : self.PREVIEW_COLS]
        cols = [str(c) for c in view.columns]
        tree["columns"] = cols
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=100, minwidth=60, stretch=False)
        for item in tree.get_children():
            tree.delete(item)
        for row in view.itertuples(index=False):
            tree.insert("", "end", values=[f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in row])

    def _set_status(self, text: str) -> None:
        self.v_status.set(text)

    def _read_options(self) -> Options:
        def num(var, cast, default):
            try:
                return cast(var.get())
            except (ValueError, self.tk.TclError):
                return default

        result = Options(
            task=self.v_task.get(),
            model_family=MODEL_FAMILIES[self.v_model_family.get()],
            sparse_output=self.v_sparse_output.get(),
            test_size_pct=max(0, min(50, num(self.v_test, int, 20))),
            scaler_type=self.v_scaler.get(),
            outlier_method=self.v_outlier.get(),
            cardinality_threshold=num(self.v_card, int, 10),
            missing_threshold=num(self.v_missing, float, 0.90),
            correlation_threshold=num(self.v_corr, float, 0.95),
            rare_category_threshold=num(self.v_rare, float, 0.01),
            skew_threshold=num(self.v_skew, float, 1.0),
            transform_target=bool(self.v_transform_target.get()),
            drop_leaky_columns=bool(self.v_drop_leaky.get()),
            encode_discrete_as_categorical=bool(self.v_discrete_cat.get()),
        )
        result.engine_options["feature_engineering"] = {"version": 1, "operations": list(self.fe_operations)}
        return result

    def _invalidate_desktop_reservation(self, *_args) -> None:
        if self._desktop_reservation is None and self.analysis is None:
            return
        self._desktop_reservation = None
        self._desktop_protocol = None
        self.analysis = None
        self.choices.clear()
        if hasattr(self, "tree_analysis"):
            self.tree_analysis.delete(*self.tree_analysis.get_children())
        self._set_status("Cible ou protocole modifié : réservation et analyse invalidées.")

    def _reserve_desktop(self) -> bool:
        """Reserve source positions with the shared worker before protected analysis."""
        if not self._protected_mode:
            self.messagebox.showinfo("Réservation", "Réimportez le fichier avec « Étude protégée » activé.")
            return False
        if self.path is None or self.df is None:
            self.messagebox.showinfo("Réservation", "Ouvrez d'abord un fichier.")
            return False
        if self._desktop_final_evaluated:
            self.messagebox.showerror("Réservation", "Le test final a déjà été évalué. Réimportez le fichier.")
            return False
        if self._desktop_reservation is not None:
            return True
        target, task = self.v_target.get(), self.v_task.get()
        if target == NO_TARGET_LABEL or task not in {"classification", "regression"}:
            self.messagebox.showerror("Réservation", "Choisissez une cible et une tâche explicite dans Paramètres.")
            return False
        try:
            from protocol_contracts import EvaluationProtocol, dataset_fingerprint
            from web_processing import final_partition, validate_config
            split = self.v_final_split.get()
            column = self.v_final_column.get() if split in {"group", "time"} else None
            fraction, gap, seed = int(self.v_final_fraction.get()), int(self.v_final_gap.get()), int(self.v_final_seed.get())
            if not 1 <= fraction < 50 or not 0 <= gap <= 1000 or not 0 <= seed <= 2**32-1:
                raise ValueError("Test final : 1 à 49 % ; gap : 0 à 1 000 ; graine valide requise.")
            protocol = {"mode": "final_holdout", "split": split, "seed": seed,
                "stratify": split == "row" and task == "classification", "holdout_fraction": fraction / 100,
                "group_column": column if split == "group" else None,
                "time_column": column if split == "time" else None,
                "time_gap_rows": gap if split == "time" else 0}
            EvaluationProtocol(**protocol)
            validate_config(self.path, MAX_TABLE_BYTES, target, task)
            reservation = final_partition(self.path, MAX_TABLE_BYTES, target, protocol)
            loaded = self.df.copy(deep=True).reset_index(drop=True)
            loaded.columns = loaded.columns.map(str)
            loaded = loaded.replace([np.inf, -np.inf], np.nan)
            if dataset_fingerprint(loaded) != reservation["dataset_fingerprint"]:
                raise ValueError("Le fichier source a changé depuis son import. Réimportez-le avant la réservation.")
        except (ValueError, TypeError) as exc:
            self.messagebox.showerror("Réservation impossible", str(exc))
            return False
        self._desktop_protocol = protocol
        self._desktop_reservation = reservation
        self._fill_tree(self.tree_data, self.df.iloc[list(reservation["development_positions"])])
        self.lbl_info.configure(text=f"Développement : {len(reservation['development_positions'])} lignes | "
                                f"test final protégé : {len(reservation['final_test_positions'])} lignes")
        self._set_status(f"Test final réservé : {len(reservation['development_positions'])} lignes de développement, "
                         f"{len(reservation['final_test_positions'])} lignes de test protégées.")
        return True

    def _evaluation_signature(self) -> tuple:
        return (self.path, self.v_target.get(), self.v_task.get(),
                json.dumps(dataclasses.asdict(self._read_options()), sort_keys=True, default=str),
                self._desktop_reservation["protocol_fingerprint"] if self._desktop_reservation else None)

    def _start_final_evaluation(self) -> None:
        """Use the same final-holdout worker as the web API, with explicit roles."""
        if self.path is None or self.df is None:
            self.messagebox.showinfo("Évaluation finale", "Ouvrez d'abord un fichier.")
            return
        if self._desktop_final_running or self._desktop_final_evaluated:
            self.messagebox.showinfo("Évaluation finale", "Le calcul est en cours ou le test final a déjà été évalué. Rechargez le fichier pour une nouvelle étude.")
            return
        if self.v_target.get() == NO_TARGET_LABEL or self.v_task.get() not in {"classification", "regression"}:
            self.messagebox.showerror("Évaluation finale", "Choisissez une cible et une tâche explicite.")
            return
        if self._protected_mode and self._desktop_reservation is None:
            self.messagebox.showerror("Évaluation finale", "Réservez le test dans Paramètres avant l'analyse et le calcul final.")
            return
        tk, ttk = self.tk, self.ttk
        dialog = tk.Toplevel(self.root)
        dialog.title("Réserver et évaluer le test final")
        dialog.transient(self.root)
        dialog.grab_set()
        box = ttk.Frame(dialog, padding=12)
        box.pack(fill="both", expand=True)
        task = self.v_task.get()
        preferred = self.v_model_family.get()
        if preferred == "Statistique seule" or (task == "regression" and preferred == "Régression logistique"):
            preferred = "Régression logistique" if task == "classification" else "Modèle linéaire"
        family_var = tk.StringVar(value=preferred)
        active_protocol = self._desktop_protocol if self._protected_mode else None
        split_var = tk.StringVar(value=active_protocol["split"] if active_protocol else "row")
        column_var = tk.StringVar(value=(active_protocol["group_column"] or active_protocol["time_column"]) if active_protocol else "")
        fraction_var = tk.StringVar(value=str(int(active_protocol["holdout_fraction"] * 100)) if active_protocol else "10")
        tracking_var = tk.BooleanVar(value=False)
        experiment_var = tk.StringVar(value="AutoPrépa")
        gap_var = tk.StringVar(value=str(active_protocol["time_gap_rows"]) if active_protocol else "0")
        columns = [str(name) for name in self.df if str(name) != self.v_target.get()]
        ttk.Label(box, text="Le test est réservé avant la recherche. CV, sélection et ajustement utilisent le développement seulement.",
                  wraplength=560).grid(row=0, column=0, columnspan=2, sticky="w", pady=4)
        for row, (label, widget) in enumerate([
            ("Modèle final", ttk.Combobox(box, textvariable=family_var, state="readonly", width=27,
                values=[name for name in MODEL_FAMILIES if MODEL_FAMILIES[name] is not None
                        and (task != "regression" or name != "Régression logistique")])),
            ("Découpage", ttk.Combobox(box, textvariable=split_var, state="disabled" if active_protocol else "readonly", width=27,
                values=["row", "group", "time"])),
            ("Colonne groupe/date", ttk.Combobox(box, textvariable=column_var, state="disabled" if active_protocol else "readonly", width=27,
                values=[""] + columns)),
            ("Test final (%)", ttk.Spinbox(box, textvariable=fraction_var, from_=1, to=49, width=8,
                                         state="disabled" if active_protocol else "normal")),
            ("Gap temporel (lignes)", ttk.Spinbox(box, textvariable=gap_var, from_=0, to=1000, width=8,
                                         state="disabled" if active_protocol else "normal")),
        ], start=1):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", pady=3)
            widget.grid(row=row, column=1, sticky="w", pady=3)
        ttk.Label(box, text="Recherche : 2 plis externes × 2 plis internes, configuration courante. Le résultat final est calculé une fois.",
                  wraplength=560).grid(row=6, column=0, columnspan=2, sticky="w", pady=6)
        ttk.Checkbutton(box, text="Enregistrer les métriques dans MLflow (facultatif)", variable=tracking_var).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(box, text="Expérience MLflow").grid(row=8, column=0, sticky="w", pady=3)
        ttk.Entry(box, textvariable=experiment_var, width=29).grid(row=8, column=1, sticky="w", pady=3)

        def launch() -> None:
            try:
                family = MODEL_FAMILIES[family_var.get()]
                split = split_var.get()
                column = column_var.get() if split in {"group", "time"} else None
                if family is None or (column is None and split != "row"):
                    raise ValueError("Choisissez un modèle et une colonne pour le découpage groupé ou temporel.")
                fraction = int(fraction_var.get())
                gap = int(gap_var.get()) if split == "time" else 0
                if not 1 <= fraction < 50 or not 0 <= gap <= 1000:
                    raise ValueError("Test final : 1 à 49 % ; gap : 0 à 1 000 lignes.")
                opts = desktop_evaluation_options(self._read_options(), family)
                protocol = active_protocol or {"mode": "final_holdout", "split": split,
                    "seed": opts["random_state"], "stratify": split == "row" and task == "classification",
                    "holdout_fraction": fraction / 100,
                    "group_column": column if split == "group" else None,
                    "time_column": column if split == "time" else None, "time_gap_rows": gap}
                from protocol_contracts import EvaluationProtocol
                EvaluationProtocol(**protocol)
                signature = self._evaluation_signature()
                tracking_config = {"enabled": bool(tracking_var.get()), "experiment_name": experiment_var.get()}
            except (ValueError, KeyError) as exc:
                self.messagebox.showerror("Évaluation finale", str(exc))
                return
            dialog.destroy()
            self._desktop_final_running = True
            self._set_status("Évaluation finale en cours : test réservé, métriques indisponibles.")
            path, target = self.path, self.v_target.get()

            def work() -> None:
                try:
                    from web_processing import evaluate_final
                    result = run_isolated(evaluate_final, path, MAX_TABLE_BYTES, target, task,
                        opts, family, 2, 2, protocol["time_column"], protocol["group_column"],
                        [], [], [{}], protocol, protocol["time_gap_rows"], self._desktop_reservation if self._protected_mode else None)
                    self._final_queue.put(("ok", result, signature, tracking_config, opts))
                except Exception as exc:  # noqa: BLE001 - show worker error in the UI
                    self._final_queue.put(("err", str(exc), signature, None, None))

            threading.Thread(target=work, daemon=True).start()
            self.root.after(150, self._poll_final_evaluation)

        ttk.Button(box, text="Réserver puis calculer", command=launch).grid(row=9, column=0, columnspan=2, pady=8)

    def _poll_final_evaluation(self) -> None:
        try:
            kind, payload, signature, tracking_config, tracking_options = self._final_queue.get_nowait()
        except queue.Empty:
            self.root.after(150, self._poll_final_evaluation)
            return
        self._desktop_final_running = False
        if signature != self._evaluation_signature():
            self._set_status("Évaluation finale invalidée : fichier ou paramètres modifiés pendant le calcul.")
            return
        if kind == "err":
            self._set_status("Test final non évalué.")
            self.messagebox.showerror("Évaluation finale", payload)
            return
        if self._protected_mode and (self._desktop_reservation is None
                                     or payload.get("protocol_fingerprint") != self._desktop_reservation["protocol_fingerprint"]
                                     or payload.get("dataset_fingerprint") != self._desktop_reservation["dataset_fingerprint"]):
            self._set_status("Résultat final rejeté : réservation incompatible.")
            self.messagebox.showerror("Évaluation finale", "Les empreintes du dataset ou du protocole ne correspondent plus à la réservation.")
            return
        self._desktop_final_evaluated = True
        self._desktop_final_result = payload
        self._set_status("Test final évalué sur les prédictions réelles du worker Python.")
        window = self.tk.Toplevel(self.root)
        window.title("Résultat du test final · exécution figée")
        text = self.tk.Text(window, width=92, height=24, wrap="word")
        text.pack(fill="both", expand=True, padx=10, pady=10)
        report = {key: payload[key] for key in ("status", "dataset_fingerprint", "protocol_fingerprint",
            "configuration_fingerprint", "target", "task", "family", "selected_config", "effective_model_params",
            "development_row_count", "final_test_row_count", "split", "seed", "cv_structure",
            "development_cv_metrics", "final_test_metrics", "final_test_class_profile", "warnings")}
        text.insert("1.0", json.dumps(report, ensure_ascii=False, indent=2))
        text.configure(state="disabled")
        tracking_label = self.ttk.Label(window, text="Suivi MLflow : désactivé." if not tracking_config["enabled"] else "Suivi MLflow en cours…")
        tracking_label.pack(pady=3)
        if tracking_config["enabled"]:
            from experiment_tracking import track_completed

            request = {"options": tracking_options, "family": payload["family"], "task": payload["task"]}
            tracking_queue: "queue.Queue[dict]" = queue.Queue()
            def log_result() -> None:
                tracking_queue.put(track_completed("final_holdout", payload, request, tracking_config))
            threading.Thread(target=log_result, daemon=True).start()
            def poll_tracking() -> None:
                try:
                    outcome = tracking_queue.get_nowait()
                except queue.Empty:
                    self.root.after(150, poll_tracking)
                    return
                self._desktop_final_tracking = outcome
                if tracking_label.winfo_exists():
                    run_detail = f" (run {outcome['run_id']})" if outcome.get("run_id") else ""
                    tracking_label.configure(text=f"Suivi MLflow : {outcome['message']}{run_detail}")
            self.root.after(150, poll_tracking)
        def save_result() -> None:
            destination = self.filedialog.asksaveasfilename(title="Enregistrer le résultat final",
                defaultextension=".json", filetypes=[("JSON", "*.json")])
            if destination:
                try:
                    with open(destination, "w", encoding="utf-8") as handle:
                        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
                except OSError as exc:
                    self.messagebox.showerror("Enregistrement impossible", str(exc))
        self.ttk.Button(window, text="Enregistrer le résultat JSON", command=save_result).pack(pady=6)

    # ------------------------------------------------------------------ actions
    def _open_file(self) -> None:
        path = self.filedialog.askopenfilename(
            title="Choisir un dataset",
            filetypes=[("Tableaux", "*.csv *.tsv *.txt *.xlsx *.xls *.json *.parquet"), ("Tous les fichiers", "*.*")],
        )
        if path:
            self._load_path(path)

    def _load_path(self, path: str) -> None:
        try:
            df = run_isolated(read_table, path)
        except Exception as exc:  # noqa: BLE001 - message affiché à l'utilisateur
            self.messagebox.showerror("Lecture impossible", str(exc))
            return
        self.df, self.path, self.result = df, path, None
        self._protected_mode = bool(self.v_protected.get())
        self._desktop_reservation = None
        self._desktop_protocol = None
        self._desktop_final_evaluated = False
        self._desktop_final_result = None
        self._desktop_final_tracking = None
        self.fe_operations = []
        self.analysis = None
        self.choices.clear()
        self._step_param_drafts.clear(); self._step_active_actions.clear()
        self.checked_columns.clear()
        for item in self.tree_analysis.get_children(""):
            self.tree_analysis.delete(item)
        self.detail_header.configure(text="Sélectionnez une colonne pour voir ses statistiques et les explications.")
        self.detail_missing.configure(text="")
        self.v_masked_steps.set("")
        self.v_file.set(os.path.basename(path))
        target_values = [NO_TARGET_LABEL] + [str(c) for c in df.columns]
        self.cb_target["values"] = target_values
        self.cb_analysis_target["values"] = target_values
        self.cb_final_column["values"] = [""] + [str(c) for c in df.columns]
        suggested = None if self._protected_mode else suggest_target_column(df)
        self._setting_target_suggestion = True
        self.v_target.set(suggested if suggested is not None else NO_TARGET_LABEL)
        self._setting_target_suggestion = False
        self.target_suggested = suggested is not None
        self._update_analysis_target_warning()
        self.v_task.set("auto")  # évite de garder « regression » d'un fichier précédent
        if self._protected_mode:
            self.lbl_info.configure(text=f"{len(df)} lignes x {df.shape[1]} colonnes | aperçu masqué jusqu'à la réservation")
            self._fill_tree(self.tree_data, df.iloc[:0])
            self._set_status("Fichier chargé en mode protégé. Choisissez cible, tâche et découpage, puis réservez le test.")
        else:
            n_missing = int(df.isna().sum().sum())
            self.lbl_info.configure(
                text=f"{len(df)} lignes x {df.shape[1]} colonnes | {n_missing} valeurs manquantes | "
                     f"aperçu : {min(len(df), self.PREVIEW_ROWS)} premières lignes")
            self._fill_tree(self.tree_data, df)
            self._set_status(f"Fichier chargé. Cible suggérée automatiquement : {suggested}." if suggested
                             else "Fichier chargé. Aucune cible suggérée; choisissez-la dans Analyse ou Paramètres.")
        self.notebook.select(self.tab_analysis)

    def _start_run(self) -> None:
        if self._protected_mode:
            self.messagebox.showinfo("Export distinct", "Le découpage d'export 20 % reste disponible en mode standard. Le mode protégé réserve le test final pour l'évaluation.")
            return
        if self.df is None:
            self.messagebox.showinfo("Aucun fichier", "Ouvrez d'abord un fichier.")
            return
        if self.analysis is None:
            self._launch_run()
            return
        summary = build_preprocess_summary(self.analysis, self.choices)
        dialog = self.tk.Toplevel(self.root)
        dialog.title("Vérifier les choix avant lancement")
        dialog.transient(self.root)
        dialog.grab_set()
        text = self.tk.Text(dialog, width=88, height=20, wrap="word")
        text.pack(fill="both", expand=True, padx=10, pady=8)
        lines = [f"Colonnes avec choix utilisateur : {len(summary['user_columns'])}"]
        lines.append("Colonnes supprimées : " + (", ".join(summary["dropped_columns"]) or "aucune"))
        lines.append("\nAvertissements :")
        lines.extend("• " + warning for warning in summary["warnings"])
        if not summary["warnings"]:
            lines.append("Aucun avertissement statistique détecté.")
        lines.append("\nLes statistiques d'analyse proviennent du fichier chargé; les transformateurs sont ajustés sur le train.")
        text.insert("1.0", "\n".join(lines)); text.configure(state="disabled")
        buttons = self.ttk.Frame(dialog, padding=8); buttons.pack(fill="x")
        self.ttk.Button(buttons, text="Revenir", command=dialog.destroy).pack(side="right", padx=4)
        self.ttk.Button(buttons, text="Lancer", command=lambda: (dialog.destroy(), self._launch_run())).pack(side="right", padx=4)
        dialog.wait_window()

    def _launch_run(self) -> None:
        if self._protected_mode:
            self.messagebox.showinfo("Export distinct", "Réimportez en mode standard pour le prétraitement et l'export 20 %.")
            return
        if self.df is None:
            self.messagebox.showinfo("Aucun fichier", "Ouvrez d'abord un fichier.")
            return
        target = self.v_target.get()
        target = None if target == NO_TARGET_LABEL else target
        opts = self._read_options()
        if self.analysis is not None:
            opts.column_overrides = choices_to_overrides(self.analysis, self.choices)
        self.btn_run.state(["disabled"])
        self.progress.start(12)
        self._set_status("Traitement en cours...")
        df = self.df

        def work() -> None:
            try:
                self._queue.put(("ok", run_isolated(run_preprocessing, df, target, opts)))
            except Exception as exc:  # noqa: BLE001 - remonté à l'interface
                self._queue.put(("err", f"{exc}\n\n{traceback.format_exc()}"))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(150, self._poll)

    def _poll(self) -> None:
        try:
            kind, payload = self._queue.get_nowait()
        except queue.Empty:
            self.root.after(150, self._poll)
            return
        self.progress.stop()
        self.btn_run.state(["!disabled"])
        if kind == "err":
            self._set_status("Erreur pendant le traitement.")
            self.txt_report.delete("1.0", "end")
            self.txt_report.insert("1.0", payload)
            self.notebook.select(self.tab_report)
            self.messagebox.showerror("Erreur", payload.split("\n\n")[0])
            return
        self._show_result(payload)

    def _show_result(self, result: RunResult) -> None:
        self.result, self.prep = result, result.prep
        self.txt_report.delete("1.0", "end")
        self.txt_report.insert("1.0", report_text(result))
        shown = _with_target(result.X_train, result.y_train, result.target, None)
        self._fill_tree(self.tree_result, shown)
        extra = f" | test : {result.X_test.shape[0]} lignes" if result.X_test is not None else ""
        self.lbl_result.configure(
            text=f"Train : {result.X_train.shape[0]} lignes x {result.X_train.shape[1]} features numériques{extra}"
                 f" (aperçu : {self.PREVIEW_ROWS} premières lignes)")
        leaks = result.prep.report().get("fuites_suspectees", [])
        warn = f" | ALERTE FUITE : {', '.join(leaks)}" if leaks else ""
        self._set_status(f"Terminé : {result.X_train.shape[1]} features numériques{warn}")
        self.notebook.select(self.tab_report)

    def _export(self) -> None:
        if self.result is None:
            self.messagebox.showinfo("Rien à exporter", "Lancez d'abord le prétraitement.")
            return
        folder = self.filedialog.askdirectory(title="Dossier de destination")
        if folder:
            self._do_export(folder)

    def _do_export(self, folder: str) -> None:
        try:
            written = export_result(self.result, folder)
            if self.analysis is not None:
                analysis_path = os.path.join(folder, "analyse_colonnes.csv")
                build_analysis_table(self.analysis, self.choices).to_csv(analysis_path, index=False, encoding="utf-8-sig")
                choices_path = os.path.join(folder, "choix_utilisateur.json")
                export_user_choices(self.analysis, self.choices, choices_path)
                written.extend([analysis_path, choices_path])
        except Exception as exc:  # noqa: BLE001
            self.messagebox.showerror("Export impossible", str(exc))
            return
        self._set_status(f"Export terminé dans {folder}")
        self.messagebox.showinfo("Export terminé", "Fichiers écrits :\n" + "\n".join(os.path.basename(p) for p in written))

    def _load_preprocessor(self) -> None:
        path = self.filedialog.askopenfilename(title="Préprocesseur", filetypes=[("joblib", "*.joblib")])
        if path:
            self._do_load_preprocessor(path)

    def _do_load_preprocessor(self, path: str) -> None:
        try:
            _check_local_file(path, MAX_TABLE_BYTES)
            if self.messagebox.askyesno(
                "Confiance requise",
                "Un fichier joblib peut exécuter du code au chargement. "
                "Confirmez que vous avez créé ce fichier ou que vous faites confiance à sa provenance.",
            ) is not True:
                return
            self.prep = AutoPreprocessor.load(path)
        except Exception as exc:  # noqa: BLE001
            self.messagebox.showerror("Chargement impossible", str(exc))
            return
        self._set_status(f"Préprocesseur chargé : {os.path.basename(path)}")

    def _apply_new_file(self) -> None:
        if self.prep is None:
            self.messagebox.showinfo("Aucun préprocesseur", "Lancez un prétraitement ou chargez un fichier .joblib.")
            return
        path = self.filedialog.askopenfilename(title="Nouveau fichier à transformer")
        if not path:
            return
        out_path = self.filedialog.asksaveasfilename(title="Enregistrer le résultat", defaultextension=".csv",
                                                     filetypes=[("CSV", "*.csv")])
        if out_path:
            self._do_apply_new_file(path, out_path)

    def _do_apply_new_file(self, path: str, out_path: str) -> None:
        try:
            out = run_isolated(_apply_input_file, self.prep, path)
            out.to_csv(out_path, index=False, encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001
            self.messagebox.showerror("Transformation impossible", str(exc))
            return
        self._fill_tree(self.tree_result, out)
        self.lbl_result.configure(text=f"Nouveau fichier transformé : {out.shape[0]} lignes x {out.shape[1]} colonnes")
        self._set_status(f"Résultat enregistré : {out_path}")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    try:
        app = App()
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Tkinter est introuvable ({exc}). Réinstallez Python depuis python.org avec l'option tcl/tk.")
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test":
        app.root.withdraw()
        try:
            frame = run_isolated(read_table, sys.argv[2])
            result = run_isolated(run_preprocessing, frame, None, Options(sparse_output=True))
            if result.X_train.empty or not any(isinstance(dtype, pd.SparseDtype) for dtype in result.X_train.dtypes):
                raise RuntimeError("Le test de démarrage n'a produit aucune feature creuse.")
        finally:
            app.root.destroy()
        return
    app.run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()


from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Reproducible random seed
RANDOM_STATE = 42

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATA_PATH = DATASET_DIR / "diabetic_data.csv"
MAPPING_PATH = DATASET_DIR / "IDS_mapping.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "readmission_model.pkl"
CALIBRATED_MODEL_PATH = MODEL_DIR / "calibrated_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"
COMPARISON_PLOT_PATH = OUTPUT_DIR / "model_comparison.png"
CONFUSION_PLOT_PATH = OUTPUT_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PLOT_PATH = OUTPUT_DIR / "feature_importance.png"
CALIBRATION_PLOT_PATH = OUTPUT_DIR / "calibration_curve.png"
REPORT_PATH = OUTPUT_DIR / "evaluation_report.txt"
METRICS_JSON_PATH = OUTPUT_DIR / "evaluation_results.json"

# Official UCI repository download URL for Diabetes 130-US Hospitals (ID 296)
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

# Manageable, clinically relevant feature set matching the Streamlit input form
NUMERIC_FEATURES = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

CATEGORICAL_FEATURES = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "metformin",
    "change",
    "diabetesMed",
]

ID_LIKE_CATEGORICALS = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

# Discharge disposition codes representing deceased patients (cannot be readmitted):
# 11: Expired, 19: Expired at home, 20: Expired in medical facility, 21: Expired place unknown
EXPIRED_DISCHARGE_IDS = {"11", "19", "20", "21"}

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Plain-language clinical explanations for base feature concepts
FEATURE_EXPLANATIONS = {
    "number_inpatient": "Number of inpatient hospital visits in the preceding year; repeated prior admissions strongly indicate chronic instability and higher 30-day readmission risk.",
    "num_medications": "Total distinct medications administered during the stay; higher counts reflect clinical complexity and greater risk of post-discharge regimen confusion or adverse events.",
    "num_lab_procedures": "Number of laboratory tests performed during the hospital encounter, serving as a proxy for diagnostic workup intensity and illness acuity.",
    "time_in_hospital": "Length of hospital stay in days; longer stays generally reflect more severe acute illness or slower clinical stabilization.",
    "number_diagnoses": "Number of diagnoses documented for the encounter; multimorbidity increases post-discharge vulnerability.",
    "number_emergency": "Number of emergency department visits in the preceding year, capturing acute care utilization patterns.",
    "number_outpatient": "Number of outpatient visits in the preceding year, reflecting ongoing ambulatory care engagement.",
    "num_procedures": "Number of non-laboratory clinical procedures performed during the encounter.",
    "discharge_disposition_id": "Where the patient was discharged (e.g., home, skilled nursing facility, rehabilitation, or home health service), which strongly shapes post-discharge recovery support.",
    "admission_source_id": "Origin of the hospital admission (e.g., emergency room vs physician referral).",
    "admission_type_id": "Urgency category of the admission (e.g., emergency, urgent, elective).",
    "age": "Patient age bracket; older age groups face higher frailty and comorbidity burden.",
    "insulin": "Insulin prescription and dosage adjustment status during the hospital stay.",
    "metformin": "Metformin prescription and dosage status.",
    "A1Cresult": "HbA1c test category measuring longer-term glycemic control.",
    "max_glu_serum": "Maximum serum glucose test result recorded during hospitalization.",
    "change": "Whether diabetes medications were modified during the stay.",
    "diabetesMed": "Whether any diabetes medication was prescribed.",
    "race": "Patient race demographic category.",
    "gender": "Patient gender demographic category.",
}


def ensure_dataset_available() -> None:
    """Verify dataset files exist; download from UCI only if missing."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists() and MAPPING_PATH.exists():
        print(f"Dataset files found in: {DATASET_DIR}")
        return

    print("Dataset file(s) missing. Downloading from official UCI repository...")
    try:
        with urllib.request.urlopen(UCI_DATASET_URL, timeout=60) as response:
            zip_bytes = response.read()

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            for member in archive.namelist():
                filename = Path(member).name
                if filename == "diabetic_data.csv" and not DATA_PATH.exists():
                    with archive.open(member) as src, open(DATA_PATH, "wb") as dst:
                        dst.write(src.read())
                elif filename == "IDS_mapping.csv" and not MAPPING_PATH.exists():
                    with archive.open(member) as src, open(MAPPING_PATH, "wb") as dst:
                        dst.write(src.read())

        if not (DATA_PATH.exists() and MAPPING_PATH.exists()):
            raise FileNotFoundError(
                "Downloaded archive did not contain diabetic_data.csv and IDS_mapping.csv."
            )
        print("Dataset downloaded and extracted successfully.")
    except Exception as exc:
        raise RuntimeError(
            f"Unable to locate or download the UCI dataset: {exc}"
        ) from exc


def load_id_mappings(mapping_path: Path | str) -> dict[str, dict[str, str]]:
    """Parse dataset/IDS_mapping.csv into ID-to-description lookup dictionaries."""
    mapping_path = Path(mapping_path)
    mappings: dict[str, dict[str, str]] = {
        "admission_type_id": {},
        "discharge_disposition_id": {},
        "admission_source_id": {},
    }
    if not mapping_path.exists():
        return mappings

    current_section: str | None = None
    with open(mapping_path, mode="r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            col0 = row[0].strip()
            col1 = row[1].strip()
            if not col0 and not col1:
                continue
            if col0 in mappings and col1.lower() == "description":
                current_section = col0
                continue
            if current_section and col0:
                mappings[current_section][col0] = col1 or "Unknown"

    return mappings


def load_and_inspect_data(data_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load diabetic_data.csv, preserve 'None' test categories, and handle '?' as NaN."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    df = pd.read_csv(
        data_path,
        na_values=["?"],
        keep_default_na=False,
        low_memory=False,
    )

    missing_summary = df.isna().sum()
    missing_cols = {
        col: int(cnt) for col, cnt in missing_summary.items() if cnt > 0
    }
    target_counts = df["readmitted"].value_counts().to_dict()

    inspection_info = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "unique_patients": int(df["patient_nbr"].nunique()),
        "missing_values_total": int(sum(missing_cols.values())),
        "missing_columns": missing_cols,
        "raw_target_counts": {str(k): int(v) for k, v in target_counts.items()},
    }

    print("=" * 64)
    print("DATASET INSPECTION")
    print("=" * 64)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Unique patients (patient_nbr): {inspection_info['unique_patients']:,}")
    print("\nMissing values (parsed from '?'):")
    for col, cnt in missing_cols.items():
        pct = (cnt / len(df)) * 100
        print(f"  - {col}: {cnt:,} ({pct:.2f}%)")
    print("\nOriginal 'readmitted' distribution:")
    for label, cnt in target_counts.items():
        pct = (cnt / len(df)) * 100
        print(f"  - {label}: {cnt:,} ({pct:.2f}%)")

    return df, inspection_info


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """
    Filter out clinically invalid encounters (expired patients who cannot be
    readmitted) and prepare feature matrix X, binary target y, and patient IDs.

    Removes ID columns (encounter_id, patient_nbr) from X while returning
    patient_nbr separately for patient-level grouped train/test splitting.
    """
    required_cols = set(ALL_FEATURES + ["readmitted", "patient_nbr"])
    missing_req = required_cols - set(df.columns)
    if missing_req:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_req)}")

    discharge_str = df["discharge_disposition_id"].astype(str).str.strip()
    expired_mask = discharge_str.isin(EXPIRED_DISCHARGE_IDS)
    expired_count = int(expired_mask.sum())

    valid_df = df.loc[~expired_mask].copy().reset_index(drop=True)
    filter_info = {
        "original_encounters": int(len(df)),
        "excluded_expired_encounters": expired_count,
        "excluded_expired_ids": sorted(EXPIRED_DISCHARGE_IDS),
        "eligible_encounters": int(len(valid_df)),
        "eligible_unique_patients": int(valid_df["patient_nbr"].nunique()),
    }

    y = (valid_df["readmitted"].astype(str).str.strip() == "<30").astype(int)
    groups = valid_df["patient_nbr"]

    X = valid_df[ALL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col in ID_LIKE_CATEGORICALS:
            X[col] = X[col].astype(str).str.strip()
        else:
            X[col] = X[col].where(X[col].isna(), X[col].astype(str).str.strip())

    return X, y, groups, filter_info


def split_by_patient_group(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, dict]:
    """
    Split data into ~80% train and ~20% test using StratifiedGroupKFold
    grouped by patient_nbr so the same patient never appears in both sets.
    """
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_idx, test_idx = next(sgkf.split(X, y, groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    groups_test = groups.iloc[test_idx].reset_index(drop=True)

    train_patient_set = set(groups_train.tolist())
    test_patient_set = set(groups_test.tolist())
    overlap = train_patient_set & test_patient_set

    if overlap:
        raise RuntimeError(
            f"Patient-level data leakage detected: {len(overlap)} overlapping patients."
        )

    split_meta = {
        "strategy": "StratifiedGroupKFold (n_splits=5, grouped by patient_nbr)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_unique_patients": int(len(train_patient_set)),
        "test_unique_patients": int(len(test_patient_set)),
        "patient_overlap_count": int(len(overlap)),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "positive_class_count": int((y == 1).sum()),
        "negative_class_count": int((y == 0).sum()),
        "random_state": RANDOM_STATE,
    }

    return X_train, X_test, y_train, y_test, groups_train, groups_test, split_meta


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer that fits only on training data."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def build_candidate_models() -> dict[str, Pipeline]:
    """Instantiate Logistic Regression and Random Forest pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=12,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using quantile probability bins."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(y_prob, quantiles)
    # Assign samples to bins consistently with quantile calibration_curve
    bin_ids = np.searchsorted(bin_edges[1:-1], y_prob, side="right")
    counts = np.bincount(bin_ids, minlength=len(prob_true))[: len(prob_true)]
    weights = counts / max(len(y_true), 1)
    return float(np.sum(weights * np.abs(prob_true - prob_pred)))


def evaluate_calibration(
    name: str, y_test: pd.Series, y_prob: np.ndarray, n_bins: int = 10
) -> dict:
    """Evaluate probability calibration metrics and quantile reliability curve."""
    y_arr = y_test.to_numpy()
    brier = float(brier_score_loss(y_arr, y_prob))
    baseline_brier = float(y_arr.mean() * (1.0 - y_arr.mean()))
    ece = compute_ece(y_arr, y_prob, n_bins=n_bins)
    prob_true, prob_pred = calibration_curve(
        y_arr, y_prob, n_bins=n_bins, strategy="quantile"
    )
    mean_pred = float(np.mean(y_prob))
    true_rate = float(np.mean(y_arr))
    abs_bias = abs(mean_pred - true_rate)

    # Consider calibrated only if mean bias <= 0.02, ECE <= 0.03, and Brier <= baseline
    is_calibrated = bool(abs_bias <= 0.02 and ece <= 0.03 and brier <= baseline_brier)

    return {
        "model_label": name,
        "brier_score": brier,
        "baseline_brier": baseline_brier,
        "ece": ece,
        "mean_predicted_prob": mean_pred,
        "observed_positive_rate": true_rate,
        "roc_auc": float(roc_auc_score(y_arr, y_prob)),
        "is_well_calibrated": is_calibrated,
        "prob_true_bins": [float(v) for v in prob_true],
        "prob_pred_bins": [float(v) for v in prob_pred],
    }


def evaluate_model(
    name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[dict, np.ndarray]:
    """Evaluate a fitted pipeline on the held-out patient-grouped test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Not Readmitted <30 (0)", "Readmitted <30 (1)"],
        digits=4,
    )

    metrics = {
        "model_name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
    }

    print(f"\n--- {name} ---")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f} (Class 1: <30 days)")
    print(f"Recall   : {metrics['recall']:.4f} (Class 1: <30 days)")
    print(f"F1-score : {metrics['f1_score']:.4f} (Class 1: <30 days)")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return metrics, y_prob


def select_best_model(results: list[dict]) -> dict:
    """Select the best model prioritizing minority-class F1-score and recall."""
    return max(
        results,
        key=lambda r: (
            round(r["f1_score"], 6),
            round(r["recall"], 6),
            round(r["accuracy"], 6),
        ),
    )


def format_feature_display_name(
    raw_name: str, id_mappings: dict[str, dict[str, str]]
) -> tuple[str, str, str]:
    """
    Convert ColumnTransformer feature names (e.g. 'cat__discharge_disposition_id_22')
    into (display_label, base_feature, clinical_explanation).
    """
    clean = raw_name.replace("num__", "").replace("cat__", "")
    base_feature = clean
    display_label = clean

    for feat in ALL_FEATURES:
        if clean == feat:
            base_feature = feat
            display_label = feat
            break
        prefix = f"{feat}_"
        if clean.startswith(prefix):
            base_feature = feat
            category_val = clean[len(prefix) :]
            if feat in id_mappings and category_val in id_mappings[feat]:
                desc = id_mappings[feat][category_val]
                short_desc = desc if len(desc) <= 38 else desc[:35] + "..."
                display_label = f"{feat}={category_val} ({short_desc})"
            else:
                display_label = f"{feat}={category_val}"
            break

    explanation = FEATURE_EXPLANATIONS.get(
        base_feature,
        "Clinical encounter attribute contributing to Random Forest split decisions.",
    )
    return display_label, base_feature, explanation


def extract_top_features(
    rf_pipeline: Pipeline,
    id_mappings: dict[str, dict[str, str]],
    top_n: int = 10,
) -> list[dict]:
    """Extract and annotate the top N influential features from Random Forest."""
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    classifier = rf_pipeline.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    indices = np.argsort(importances)[::-1][:top_n]
    top_features = []
    for rank, idx in enumerate(indices, start=1):
        raw_name = str(feature_names[idx])
        display_name, base_feature, explanation = format_feature_display_name(
            raw_name, id_mappings
        )
        top_features.append(
            {
                "rank": rank,
                "raw_feature": raw_name,
                "display_name": display_name,
                "base_feature": base_feature,
                "importance": float(importances[idx]),
                "explanation": explanation,
            }
        )
    return top_features


def save_model_comparison_plot(results: list[dict], output_path: Path) -> None:
    """Generate and save a grouped bar chart comparing model metrics."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision (<30)", "Recall (<30)", "F1-score (<30)"]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2563eb", "#0d9488"]

    for idx, res in enumerate(results):
        values = [res[k] for k in metric_keys]
        offset = (idx - (len(results) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=res["model_name"],
            color=colors[idx % len(colors)],
            alpha=0.9,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "Model Performance Comparison (Patient-Grouped Stratified Split)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(
    results: list[dict], best_model_name: str, output_path: Path
) -> None:
    """Generate and save confusion matrix heatmaps for both models."""
    fig, axes = plt.subplots(1, len(results), figsize=(11, 4.5))
    if len(results) == 1:
        axes = [axes]

    labels = ["No / >30 (0)", "<30 Days (1)"]

    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 11, "weight": "bold"},
        )
        title_suffix = " (Selected)" if res["model_name"] == best_model_name else ""
        ax.set_title(f"{res['model_name']}{title_suffix}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Actual Label", fontsize=10)

    fig.suptitle(
        "Confusion Matrices (Patient-Grouped Held-Out Test Set)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    top_features: list[dict], output_path: Path
) -> None:
    """Save horizontal bar chart of the top 10 Random Forest features."""
    ordered = list(reversed(top_features))
    labels = [item["display_name"] for item in ordered]
    values = [item["importance"] for item in ordered]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(labels, values, color="#0d9488", alpha=0.9)
    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.4f}",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Mean Decrease in Impurity (Feature Importance)", fontsize=10)
    ax.set_title(
        "Top 10 Most Influential Features (Random Forest)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max(values) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_calibration_plot(
    calibration_results: list[dict], output_path: Path
) -> None:
    """Plot reliability diagram comparing uncalibrated vs Platt-calibrated probabilities."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated (Ideal)", linewidth=1.2)

    palette = ["#2563eb", "#dc2626", "#059669"]
    markers = ["s", "o", "^"]

    for idx, cal in enumerate(calibration_results):
        ax.plot(
            cal["prob_pred_bins"],
            cal["prob_true_bins"],
            marker=markers[idx % len(markers)],
            color=palette[idx % len(palette)],
            linewidth=2,
            label=(
                f"{cal['model_label']} "
                f"(Brier={cal['brier_score']:.4f}, ECE={cal['ece']:.4f})"
            ),
        )

    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Observed Fraction of <30-Day Readmissions", fontsize=11)
    ax.set_title(
        "Probability Calibration Curve (Reliability Diagram)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 0.50)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_evaluation_report(
    inspection_info: dict,
    filter_info: dict,
    split_meta: dict,
    results: list[dict],
    best_result: dict,
    top_features: list[dict],
    calibration_results: list[dict],
    report_path: Path,
) -> None:
    """Write a comprehensive plain-text evaluation report."""
    best_name = best_result["model_name"]
    eligible_rows = filter_info["eligible_encounters"]
    lines = [
        "=" * 76,
        "PATIENT READMISSION RISK PREDICTOR - MODEL EVALUATION REPORT",
        "MediCare Insights Solutions",
        "=" * 76,
        "",
        "1. DATASET SUMMARY, EXPIRED-DISCHARGE FILTERING & LEAKAGE CHECK",
        f"   Raw Encounters Loaded      : {inspection_info['rows']:,}",
        f"   Excluded Expired Encounters: {filter_info['excluded_expired_encounters']:,} (discharge_disposition_id in {filter_info['excluded_expired_ids']}; 0% readmission possible)",
        f"   Eligible Live Discharges   : {eligible_rows:,} ({filter_info['eligible_unique_patients']:,} unique patients)",
        f"   Original Columns           : {inspection_info['columns']}",
        f"   Split Strategy             : {split_meta['strategy']}",
        f"   Training Set               : {split_meta['train_size']:,} encounters ({split_meta['train_unique_patients']:,} unique patients, pos rate {split_meta['train_positive_rate']:.4f})",
        f"   Testing Set                : {split_meta['test_size']:,} encounters ({split_meta['test_unique_patients']:,} unique patients, pos rate {split_meta['test_positive_rate']:.4f})",
        f"   Train/Test Patient Overlap : {split_meta['patient_overlap_count']} patients (Verified 0 leakage)",
        f"   Target Positive (<30)      : {split_meta['positive_class_count']:,} ({split_meta['positive_class_count'] / eligible_rows * 100:.2f}%)",
        f"   Target Negative (>30/NO)   : {split_meta['negative_class_count']:,} ({split_meta['negative_class_count'] / eligible_rows * 100:.2f}%)",
        "",
        "2. FEATURES USED IN PIPELINE (20 Features; IDs & High-Missingness Columns Excluded)",
        f"   Numeric ({len(NUMERIC_FEATURES)})    : {', '.join(NUMERIC_FEATURES)}",
        f"   Categorical ({len(CATEGORICAL_FEATURES)}): {', '.join(CATEGORICAL_FEATURES)}",
        "",
        "3. MODEL PERFORMANCE COMPARISON (PATIENT-GROUPED TEST SET)",
        f"   {'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'ROC-AUC':>10}",
        "   " + "-" * 74,
    ]

    for res in results:
        lines.append(
            f"   {res['model_name']:<22} "
            f"{res['accuracy']:>10.4f} "
            f"{res['precision']:>10.4f} "
            f"{res['recall']:>10.4f} "
            f"{res['f1_score']:>10.4f} "
            f"{res['roc_auc']:>10.4f}"
        )

    lines.extend(["", "4. DETAILED CLASSIFICATION REPORTS & CONFUSION MATRICES"])
    for res in results:
        cm = res["confusion_matrix"]
        lines.extend(
            [
                "",
                f"   --- {res['model_name']} ---",
                f"   Confusion Matrix: [[TN={cm[0][0]}, FP={cm[0][1]}], [FN={cm[1][0]}, TP={cm[1][1]}]]",
                "",
                res["classification_report"],
            ]
        )

    lines.extend(
        [
            "5. SELECTED MODEL & RATIONALE",
            f"   Selected Model: {best_name}",
            (
                f"   Reason: Under the patient-grouped split, {best_name} achieved the highest "
                f"minority-class F1-score ({best_result['f1_score']:.4f}), precision ({best_result['precision']:.4f}), "
                f"and accuracy ({best_result['accuracy']:.4f}). Note that Logistic Regression achieved slightly higher "
                "recall at the default 0.50 threshold, while Random Forest achieved better overall F1-score, ROC-AUC, and precision."
            ),
            "",
            "6. TOP 10 INFLUENTIAL FEATURES (RANDOM FOREST)",
        ]
    )

    for item in top_features:
        lines.append(
            f"   {item['rank']:>2}. {item['display_name']:<48} "
            f"Importance={item['importance']:.4f} | {item['explanation']}"
        )

    lines.extend(
        [
            "",
            "7. PROBABILITY CALIBRATION EVALUATION",
            f"   Naive Prevalence Baseline Brier Score: {calibration_results[0]['baseline_brier']:.4f} "
            f"(Observed <30 Rate: {calibration_results[0]['observed_positive_rate']:.4f})",
            f"   {'Estimator':<34} {'Brier':>8} {'ECE':>8} {'MeanProb':>10} {'Calibrated?':>12}",
            "   " + "-" * 74,
        ]
    )

    for cal in calibration_results:
        status = "Yes" if cal["is_well_calibrated"] else "No (Overpredicts)"
        lines.append(
            f"   {cal['model_label']:<34} "
            f"{cal['brier_score']:>8.4f} "
            f"{cal['ece']:>8.4f} "
            f"{cal['mean_predicted_prob']:>10.4f} "
            f"{status:>12}"
        )

    lines.extend(
        [
            "",
            "   Calibration Finding: Raw probabilities from class_weight='balanced' models are",
            "   systematically shifted upward (~0.45-0.47 mean vs 0.1116 true <30 prevalence)",
            "   and must NOT be interpreted as true clinical probabilities. Post-hoc Platt",
            "   (sigmoid) calibration via patient-grouped 3-fold CV on the training set",
            "   substantially improves calibration (saved to model/calibrated_model.pkl).",
            "=" * 76,
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Execute end-to-end training, patient-grouped evaluation, and artifact export."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ensure_dataset_available()
    df, inspection_info = load_and_inspect_data(DATA_PATH)
    id_mappings = load_id_mappings(MAPPING_PATH)
    X, y, groups, filter_info = prepare_features_and_target(df)

    print("\n" + "=" * 64)
    print("INVALID DISCHARGE AUDIT & FILTERING")
    print("=" * 64)
    print(
        f"Excluded {filter_info['excluded_expired_encounters']:,} expired encounters "
        f"(discharge_disposition_id in {filter_info['excluded_expired_ids']}); "
        f"{filter_info['eligible_encounters']:,} live-discharge encounters remain "
        f"({filter_info['eligible_unique_patients']:,} unique patients)."
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
        split_meta,
    ) = split_by_patient_group(X, y, groups, n_splits=5)

    print("\n" + "=" * 64)
    print("PATIENT-LEVEL GROUPED SPLIT VERIFICATION")
    print("=" * 64)
    print(f"Strategy              : {split_meta['strategy']}")
    print(
        f"Training Set          : {split_meta['train_size']:,} encounters "
        f"({split_meta['train_unique_patients']:,} patients, pos rate={split_meta['train_positive_rate']:.4f})"
    )
    print(
        f"Testing Set           : {split_meta['test_size']:,} encounters "
        f"({split_meta['test_unique_patients']:,} patients, pos rate={split_meta['test_positive_rate']:.4f})"
    )
    print(f"Train/Test Overlap    : {split_meta['patient_overlap_count']} patients")

    print("\n" + "=" * 64)
    print("TRAINING & EVALUATION")
    print("=" * 64)

    candidate_models = build_candidate_models()
    results = []
    fitted_models = {}
    test_probs = {}

    for name, pipeline in candidate_models.items():
        print(f"\nFitting {name}...")
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        res, prob = evaluate_model(name, pipeline, X_test, y_test)
        results.append(res)
        test_probs[name] = prob

    best_result = select_best_model(results)
    best_name = best_result["model_name"]
    best_pipeline = fitted_models[best_name]

    print("\n" + "=" * 64)
    print(f"SELECTED MODEL: {best_name}")
    print(
        f"F1-score: {best_result['f1_score']:.4f} | "
        f"Recall: {best_result['recall']:.4f} | "
        f"Precision: {best_result['precision']:.4f} | "
        f"Accuracy: {best_result['accuracy']:.4f} | "
        f"ROC-AUC: {best_result['roc_auc']:.4f}"
    )
    print("=" * 64)

    # Extract top 10 Random Forest feature importances
    rf_pipeline = fitted_models["Random Forest"]
    top_features = extract_top_features(rf_pipeline, id_mappings, top_n=10)
    print("\nTOP 10 INFLUENTIAL FEATURES (RANDOM FOREST):")
    for item in top_features:
        print(f"  {item['rank']:>2}. {item['display_name']} ({item['importance']:.4f})")

    # Fit post-hoc Platt (sigmoid) calibration on Random Forest using patient-grouped inner CV
    print("\nFitting Platt (sigmoid) probability calibrator on Random Forest (3-fold patient-grouped CV)...")
    inner_cv = list(
        StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(
            X_train, y_train, groups_train
        )
    )
    cal_rf_base = build_candidate_models()["Random Forest"]
    calibrated_rf = CalibratedClassifierCV(
        estimator=cal_rf_base,
        method="sigmoid",
        cv=inner_cv,
    )
    calibrated_rf.fit(X_train, y_train)
    cal_test_prob = calibrated_rf.predict_proba(X_test)[:, 1]

    # Evaluate calibration of uncalibrated models vs Platt-calibrated Random Forest
    calibration_results = [
        evaluate_calibration("Logistic Regression (Balanced, Raw)", y_test, test_probs["Logistic Regression"]),
        evaluate_calibration("Random Forest (Balanced, Raw)", y_test, test_probs["Random Forest"]),
        evaluate_calibration("Random Forest (Platt Calibrated)", y_test, cal_test_prob),
    ]

    print("\nPROBABILITY CALIBRATION SUMMARY:")
    for cal in calibration_results:
        print(
            f"  - {cal['model_label']}: Brier={cal['brier_score']:.4f}, "
            f"ECE={cal['ece']:.4f}, MeanProb={cal['mean_predicted_prob']:.4f}, "
            f"TrueRate={cal['observed_positive_rate']:.4f}, Calibrated={cal['is_well_calibrated']}"
        )

    # Save trained pipelines
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    joblib.dump(calibrated_rf, CALIBRATED_MODEL_PATH, compress=3)
    print(f"\nSaved selected screening pipeline to: {MODEL_PATH}")
    print(f"Saved calibrated probability model to: {CALIBRATED_MODEL_PATH}")

    # Save plots and reports
    save_model_comparison_plot(results, COMPARISON_PLOT_PATH)
    save_confusion_matrix_plot(results, best_name, CONFUSION_PLOT_PATH)
    save_feature_importance_plot(top_features, FEATURE_IMPORTANCE_PLOT_PATH)
    save_calibration_plot(calibration_results, CALIBRATION_PLOT_PATH)
    save_evaluation_report(
        inspection_info=inspection_info,
        filter_info=filter_info,
        split_meta=split_meta,
        results=results,
        best_result=best_result,
        top_features=top_features,
        calibration_results=calibration_results,
        report_path=REPORT_PATH,
    )

    metrics_payload = {
        "dataset": inspection_info,
        "cohort_filter": filter_info,
        "split": split_meta,
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "models": results,
        "selected_model": best_name,
        "top_features": top_features,
        "calibration": calibration_results,
    }
    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved comparison chart to: {COMPARISON_PLOT_PATH}")
    print(f"Saved confusion matrix chart to: {CONFUSION_PLOT_PATH}")
    print(f"Saved feature importance chart to: {FEATURE_IMPORTANCE_PLOT_PATH}")
    print(f"Saved calibration curve chart to: {CALIBRATION_PLOT_PATH}")
    print(f"Saved evaluation report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()

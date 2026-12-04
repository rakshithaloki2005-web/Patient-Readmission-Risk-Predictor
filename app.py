"""
Patient Readmission Risk Predictor - Streamlit Dashboard
MediCare Insights Solutions

Interactive healthcare dashboard for exploring the UCI Diabetes 130-US Hospitals
dataset, reviewing patient-grouped model evaluation metrics, inspecting Random
Forest feature importances, checking probability calibration, and screening
patients for 30-day readmission risk.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "diabetic_data.csv"
MAPPING_PATH = BASE_DIR / "dataset" / "IDS_mapping.csv"
MODEL_PATH = BASE_DIR / "model" / "readmission_model.pkl"
CALIBRATED_MODEL_PATH = BASE_DIR / "model" / "calibrated_model.pkl"
COMPARISON_PLOT_PATH = BASE_DIR / "outputs" / "model_comparison.png"
CONFUSION_PLOT_PATH = BASE_DIR / "outputs" / "confusion_matrix.png"
FEATURE_IMPORTANCE_PLOT_PATH = BASE_DIR / "outputs" / "feature_importance.png"
CALIBRATION_PLOT_PATH = BASE_DIR / "outputs" / "calibration_curve.png"
REPORT_PATH = BASE_DIR / "outputs" / "evaluation_report.txt"
METRICS_JSON_PATH = BASE_DIR / "outputs" / "evaluation_results.json"

# Must match train_model.py feature definitions exactly
FEATURE_COLUMNS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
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

AGE_GROUPS = [
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]
RACE_OPTIONS = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
GENDER_OPTIONS = ["Female", "Male"]
GLU_SERUM_OPTIONS = ["None", "Norm", ">200", ">300"]
A1C_OPTIONS = ["None", "Norm", ">7", ">8"]
MED_STATUS_OPTIONS = ["No", "Steady", "Up", "Down"]
CHANGE_OPTIONS = ["No", "Ch"]
DIABETES_MED_OPTIONS = ["Yes", "No"]

EXPIRED_DISCHARGE_IDS = {"11", "19", "20", "21"}
NEWBORN_ADMISSION_SOURCE_IDS = {"11", "12", "13", "14", "23", "24"}


def apply_custom_theme() -> None:
    """Apply clean healthcare styling via custom CSS."""
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #0f4c81 0%, #0d9488 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            color: #ffffff;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            font-size: 1rem;
            color: #e6fffa;
        }
        .risk-box-high {
            background-color: #fef2f2;
            border-left: 6px solid #dc2626;
            padding: 1.1rem 1.3rem;
            border-radius: 8px;
            color: #7f1d1d;
        }
        .risk-box-low {
            background-color: #ecfdf5;
            border-left: 6px solid #059669;
            padding: 1.1rem 1.3rem;
            border-radius: 8px;
            color: #064e3b;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(model_path: Path):
    """Load a serialized scikit-learn estimator from disk."""
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data
def load_dataset(data_path: Path) -> pd.DataFrame | None:
    """Load the UCI dataset for overview and exploratory visualizations."""
    if not data_path.exists():
        return None
    df = pd.read_csv(
        data_path,
        na_values=["?"],
        keep_default_na=False,
        low_memory=False,
    )
    df["readmitted_30d"] = (df["readmitted"].astype(str).str.strip() == "<30").astype(int)
    return df


@st.cache_data
def load_id_mappings(mapping_path: Path) -> dict[str, dict[str, str]]:
    """Parse dataset/IDS_mapping.csv into ID-to-description lookup dicts."""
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


@st.cache_data
def load_evaluation_metrics(json_path: Path) -> dict | None:
    """Load saved evaluation metrics JSON generated by train_model.py."""
    if not json_path.exists():
        return None
    return json.loads(json_path.read_text(encoding="utf-8"))


def build_id_options(
    mapping_dict: dict[str, str],
    fallback_ids: list[str],
    exclude_ids: set[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Create readable dropdown options and a reverse map from label to ID."""
    ids = list(mapping_dict.keys()) if mapping_dict else fallback_ids
    if exclude_ids:
        ids = [i for i in ids if i not in exclude_ids]
    ids = sorted(set(ids), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    labels = []
    label_to_id = {}
    for item_id in ids:
        desc = mapping_dict.get(item_id, f"Code {item_id}")
        label = f"{item_id} - {desc}"
        labels.append(label)
        label_to_id[label] = item_id
    return labels, label_to_id


def validate_patient_inputs(patient_record: dict) -> list[str]:
    """Validate clinical coherence and block logically invalid patient scenarios."""
    errors = []

    if patient_record["discharge_disposition_id"] in EXPIRED_DISCHARGE_IDS:
        errors.append(
            "Invalid scenario: Patients with an Expired discharge disposition "
            "(codes 11, 19, 20, 21) cannot be screened for 30-day readmission."
        )

    is_newborn_admission = (
        patient_record["admission_type_id"] == "4"
        or patient_record["admission_source_id"] in NEWBORN_ADMISSION_SOURCE_IDS
    )
    if is_newborn_admission and patient_record["age"] != "[0-10)":
        errors.append(
            f"Invalid scenario: Newborn or birth-related admission codes cannot be "
            f"combined with age group `{patient_record['age']}`."
        )

    if patient_record["diabetesMed"] == "No" and (
        patient_record["insulin"] != "No"
        or patient_record["metformin"] != "No"
        or patient_record["change"] == "Ch"
    ):
        errors.append(
            "Contradictory medication inputs: When 'Any Diabetes Medication Prescribed?' "
            "is `No`, Insulin, Metformin, and Medication Change must all be `No`."
        )

    return errors


def explain_prediction(
    patient_data: dict,
    calibrated_prob: float | None,
    raw_score: float,
    predicted_class: int,
    base_rate: float,
) -> list[str]:
    """Generate clear clinical factor notes explaining the prediction and probability."""
    notes = []

    if calibrated_prob is not None:
        rel_ratio = calibrated_prob / max(base_rate, 1e-6)
        if predicted_class == 1:
            notes.append(
                f"The screening classifier flags **elevated 30-day readmission risk** "
                f"(Platt-calibrated 30-day probability: **{calibrated_prob:.1%}**, which is "
                f"**{rel_ratio:.2f}x** the dataset baseline rate of {base_rate:.1%}; "
                f"uncalibrated balanced screening score: {raw_score:.1%})."
            )
        else:
            notes.append(
                f"The screening classifier indicates **lower 30-day readmission risk** "
                f"(Platt-calibrated 30-day probability: **{calibrated_prob:.1%}**, compared to "
                f"the dataset baseline rate of {base_rate:.1%}; "
                f"uncalibrated balanced screening score: {raw_score:.1%})."
            )
    else:
        notes.append(
            f"The screening classifier predicted **{'Elevated Risk (1)' if predicted_class == 1 else 'Lower Risk (0)'}** "
            f"with an **uncalibrated** balanced score of **{raw_score:.1%}** "
            "(calibrated probability model unavailable; do not treat raw balanced score as a true clinical probability)."
        )

    if patient_data["number_inpatient"] >= 2:
        notes.append(
            f"- **Prior inpatient hospitalizations ({patient_data['number_inpatient']})**: "
            "Top model driver; multiple prior inpatient stays strongly elevate 30-day readmission risk."
        )
    elif patient_data["number_inpatient"] == 1:
        notes.append(
            "- **Prior inpatient visit (1)**: Recent hospitalization moderately increases readmission risk."
        )
    else:
        notes.append(
            "- **No prior inpatient visits (0)**: Absence of recent inpatient admissions lowers risk."
        )

    if patient_data["number_emergency"] >= 1:
        notes.append(
            f"- **Prior emergency visits ({patient_data['number_emergency']})**: "
            "Recent emergency care utilization indicates acute care instability."
        )

    if patient_data["time_in_hospital"] >= 7:
        notes.append(
            f"- **Extended hospital stay ({patient_data['time_in_hospital']} days)**: "
            "Longer inpatient stays often reflect higher clinical complexity."
        )

    if patient_data["num_medications"] >= 20:
        notes.append(
            f"- **High medication count ({patient_data['num_medications']})**: "
            "Polypharmacy increases post-discharge medication management complexity."
        )

    if patient_data["discharge_disposition_id"] in {"2", "3", "5", "6", "22", "23"}:
        notes.append(
            "- **Post-acute / home health discharge**: Transfer to another care facility or "
            "home health services is among the strongest Random Forest predictors."
        )

    if patient_data["A1Cresult"] in {">7", ">8"} or patient_data["max_glu_serum"] in {">200", ">300"}:
        notes.append(
            f"- **Elevated glycemic markers** (A1C: `{patient_data['A1Cresult']}`, "
            f"Glucose: `{patient_data['max_glu_serum']}`): Indicates suboptimal glycemic control."
        )

    if patient_data["change"] == "Ch":
        notes.append(
            "- **Medication regimen changed (`Ch`)**: Active diabetes medication adjustments "
            "benefit from close post-discharge follow-up."
        )

    return notes


def render_prediction_tab(
    model,
    calibrated_model,
    id_mappings: dict[str, dict[str, str]],
    metrics_data: dict | None,
) -> None:
    """Render the interactive patient input form and prediction output."""
    st.subheader("Patient Readmission Risk Assessment")
    st.write(
        "Enter patient clinical and encounter details below to screen for hospital "
        "readmission risk within 30 days of discharge."
    )

    if model is None:
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. "
            "Please run `python train_model.py` first to train and save the model."
        )
        return

    adm_type_labels, adm_type_map = build_id_options(
        id_mappings.get("admission_type_id", {}),
        ["1", "2", "3", "4", "5", "6", "7", "8"],
    )
    disch_labels, disch_map = build_id_options(
        id_mappings.get("discharge_disposition_id", {}),
        ["1", "2", "3", "6", "18"],
        exclude_ids=EXPIRED_DISCHARGE_IDS,
    )
    src_labels, src_map = build_id_options(
        id_mappings.get("admission_source_id", {}),
        ["1", "2", "4", "7", "17"],
    )

    with st.form("patient_risk_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics & Admission**")
            age = st.selectbox("Age Group", AGE_GROUPS, index=7)
            gender = st.selectbox("Gender", GENDER_OPTIONS, index=0)
            race = st.selectbox("Race", RACE_OPTIONS, index=0)
            admission_type_label = st.selectbox("Admission Type", adm_type_labels, index=0)
            discharge_label = st.selectbox("Discharge Disposition", disch_labels, index=0)
            admission_source_label = st.selectbox(
                "Admission Source",
                src_labels,
                index=min(6, len(src_labels) - 1),
            )

        with col2:
            st.markdown("**Stay & Utilization History**")
            time_in_hospital = st.slider("Hospital Stay Duration (days)", 1, 14, 4)
            number_inpatient = st.number_input("Previous Inpatient Visits (1 yr)", 0, 30, 0, step=1)
            number_emergency = st.number_input("Previous Emergency Visits (1 yr)", 0, 50, 0, step=1)
            number_outpatient = st.number_input("Previous Outpatient Visits (1 yr)", 0, 50, 0, step=1)
            number_diagnoses = st.slider("Number of Diagnoses", 1, 16, 7)

        with col3:
            st.markdown("**Labs & Medications**")
            num_lab_procedures = st.slider("Lab Procedures Performed", 1, 132, 43)
            num_procedures = st.slider("Non-Lab Procedures", 0, 6, 1)
            num_medications = st.slider("Number of Medications", 1, 81, 15)
            max_glu_serum = st.selectbox("Max Glucose Serum Result", GLU_SERUM_OPTIONS, index=0)
            A1Cresult = st.selectbox("HbA1c Test Result", A1C_OPTIONS, index=0)
            insulin = st.selectbox("Insulin Dosage Status", MED_STATUS_OPTIONS, index=1)
            metformin = st.selectbox("Metformin Dosage Status", MED_STATUS_OPTIONS, index=0)
            change = st.selectbox(
                "Diabetes Medication Changed?",
                CHANGE_OPTIONS,
                index=0,
                format_func=lambda v: "Yes (Ch)" if v == "Ch" else "No (No)",
            )
            diabetesMed = st.selectbox("Any Diabetes Medication Prescribed?", DIABETES_MED_OPTIONS, index=0)

        submitted = st.form_submit_button("Predict 30-Day Readmission Risk", type="primary")

    if submitted:
        patient_record = {
            "time_in_hospital": int(time_in_hospital),
            "num_lab_procedures": int(num_lab_procedures),
            "num_procedures": int(num_procedures),
            "num_medications": int(num_medications),
            "number_outpatient": int(number_outpatient),
            "number_emergency": int(number_emergency),
            "number_inpatient": int(number_inpatient),
            "number_diagnoses": int(number_diagnoses),
            "race": race,
            "gender": gender,
            "age": age,
            "admission_type_id": adm_type_map[admission_type_label],
            "discharge_disposition_id": disch_map[discharge_label],
            "admission_source_id": src_map[admission_source_label],
            "max_glu_serum": max_glu_serum,
            "A1Cresult": A1Cresult,
            "insulin": insulin,
            "metformin": metformin,
            "change": change,
            "diabetesMed": diabetesMed,
        }

        validation_errors = validate_patient_inputs(patient_record)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
            return

        input_df = pd.DataFrame([patient_record], columns=FEATURE_COLUMNS)

        try:
            predicted_class = int(model.predict(input_df)[0])
            raw_score = float(model.predict_proba(input_df)[0][1])
            calibrated_prob = (
                float(calibrated_model.predict_proba(input_df)[0][1])
                if calibrated_model is not None
                else None
            )
        except Exception as exc:
            st.error(f"Prediction failed due to invalid input or pipeline error: {exc}")
            return

        base_rate = (
            float(metrics_data["split"]["test_positive_rate"])
            if metrics_data and "split" in metrics_data and "test_positive_rate" in metrics_data["split"]
            else 0.1116
        )

        st.divider()
        res_col1, res_col2 = st.columns([2, 1])

        with res_col1:
            if predicted_class == 1:
                st.markdown(
                    """
                    <div class="risk-box-high">
                        <h3 style="margin-top:0;">Prediction: High Risk of Readmission (&lt;30 Days)</h3>
                        <p style="margin-bottom:0;">
                            This patient profile triggers the balanced screening classifier
                            for elevated 30-day post-discharge readmission risk.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="risk-box-low">
                        <h3 style="margin-top:0;">Prediction: Lower Risk of Readmission (&lt;30 Days)</h3>
                        <p style="margin-bottom:0;">
                            This patient profile does not cross the balanced screening threshold
                            for elevated 30-day readmission risk.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with res_col2:
            if calibrated_prob is not None:
                st.metric(
                    label="Calibrated 30-Day Readmission Probability",
                    value=f"{calibrated_prob:.1%}",
                    delta=f"vs {base_rate:.1%} hospital baseline",
                    delta_color="inverse" if calibrated_prob >= base_rate else "normal",
                )
                st.progress(min(max(calibrated_prob, 0.0), 1.0))
                st.caption(f"Uncalibrated balanced screening score: {raw_score:.1%}")
            else:
                st.metric(
                    label="Uncalibrated Screening Score",
                    value=f"{raw_score:.1%}",
                    delta="Not calibrated",
                    delta_color="off",
                )
                st.warning(
                    "Calibrated model (`model/calibrated_model.pkl`) not found. "
                    "Raw `class_weight='balanced'` scores are uncalibrated and overpredict true risk."
                )

        st.markdown("#### Explanation of Result")
        for note in explain_prediction(
            patient_record, calibrated_prob, raw_score, predicted_class, base_rate
        ):
            st.markdown(note)

        st.caption(
            f"Calibration & Clinical Note: Because `class_weight='balanced'` shifts raw model "
            f"probabilities upward relative to the {base_rate:.2%} live-discharge prevalence, "
            "probabilities displayed above come from post-hoc Platt (sigmoid) calibration "
            "evaluated on an independent patient-grouped test set. This prototype has not "
            "undergone prospective clinical validation and must not replace clinical judgment."
        )


def render_eda_tab(df: pd.DataFrame | None) -> None:
    """Render dataset overview and exploratory data analysis charts."""
    st.subheader("Dataset Overview & Exploratory Analysis")

    if df is None:
        st.warning(
            f"Dataset file not found at `{DATASET_PATH}`. "
            "Run `python train_model.py` to download and prepare the dataset."
        )
        return

    total_rows = int(df.shape[0])
    total_cols = int(df.shape[1]) - 1  # Exclude derived readmitted_30d column
    readmitted_30 = int(df["readmitted_30d"].sum())
    readmitted_pct = (readmitted_30 / total_rows) * 100
    unique_patients = int(df["patient_nbr"].nunique())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Encounters", f"{total_rows:,}")
    m2.metric("Unique Patients", f"{unique_patients:,}")
    m3.metric("Original Columns", f"{total_cols}")
    m4.metric("Readmitted <30 Days", f"{readmitted_30:,} ({readmitted_pct:.2f}%)")

    st.write(
        "The **UCI Diabetes 130-US Hospitals (1999–2008)** dataset contains 10 years of "
        "clinical care records across 130 US hospitals. Because only **11.16%** of encounters "
        "result in `<30` day readmission, the dataset has substantial class imbalance."
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**1. Readmission Category Distribution**")
        counts = df["readmitted"].value_counts().reindex(["NO", ">30", "<30"])
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#059669", "#f59e0b", "#dc2626"]
        bars = ax.bar(counts.index, counts.values, color=colors, alpha=0.9)
        for bar in bars:
            ax.annotate(
                f"{int(bar.get_height()):,}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlabel("Readmission Status")
        ax.set_ylabel("Number of Encounters")
        ax.set_title("Target Distribution (NO vs >30 vs <30)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("**2. 30-Day Readmission Rate by Age Group**")
        age_rates = (
            df.groupby("age")["readmitted_30d"]
            .mean()
            .reindex(AGE_GROUPS)
            .mul(100)
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(age_rates.index, age_rates.values, marker="o", color="#0f4c81", linewidth=2)
        ax.fill_between(range(len(age_rates)), age_rates.values, alpha=0.15, color="#0d9488")
        ax.set_xticks(range(len(age_rates)))
        ax.set_xticklabels(age_rates.index, rotation=35, ha="right")
        ax.set_ylabel("Readmitted <30 Days (%)")
        ax.set_title("30-Day Readmission Rate Across Age Brackets")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("**3. Previous Inpatient Visits vs 30-Day Readmission Rate**")
        inp_df = df.copy()
        inp_df["inpatient_capped"] = inp_df["number_inpatient"].clip(upper=5)
        inp_rates = inp_df.groupby("inpatient_capped")["readmitted_30d"].mean().mul(100)
        labels = [f"{i}" if i < 5 else "5+" for i in inp_rates.index]
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(labels, inp_rates.values, color="#0d9488", alpha=0.9)
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set_xlabel("Prior Inpatient Visits (Preceding Year)")
        ax.set_ylabel("Readmitted <30 Days (%)")
        ax.set_title("Readmission Risk Rises Sharply With Prior Inpatient Visits")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c4:
        st.markdown("**4. Hospital Stay Duration by Readmission (<30 vs Other)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_df = df[["time_in_hospital", "readmitted_30d"]].copy()
        plot_df["Group"] = plot_df["readmitted_30d"].map({0: "Not <30 (0)", 1: "Readmitted <30 (1)"})
        sns.boxplot(
            data=plot_df,
            x="Group",
            y="time_in_hospital",
            hue="Group",
            palette={"Not <30 (0)": "#3b82f6", "Readmitted <30 (1)": "#ef4444"},
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Days in Hospital")
        ax.set_title("Length of Stay Distribution by 30-Day Readmission")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_model_evaluation_tab(metrics_data: dict | None) -> None:
    """Render leakage-free evaluation results, feature importances, and calibration analysis."""
    st.subheader("Model Performance, Feature Importance & Calibration")

    if metrics_data is None:
        st.warning(
            f"Evaluation results not found at `{METRICS_JSON_PATH}`. "
            "Please run `python train_model.py` first."
        )
        return

    selected_name = metrics_data["selected_model"]
    models = metrics_data["models"]
    split_info = metrics_data["split"]
    cohort_filter = metrics_data.get("cohort_filter")

    st.success(
        f"**Selected Model:** `{selected_name}` | "
        f"**Split:** {split_info.get('strategy', 'Patient-grouped split')} — "
        f"{split_info['train_size']:,} train encounters ({split_info.get('train_unique_patients', 0):,} patients) / "
        f"{split_info['test_size']:,} test encounters ({split_info.get('test_unique_patients', 0):,} patients) | "
        f"**Patient Overlap:** `{split_info.get('patient_overlap_count', 0)}` patients"
    )
    if cohort_filter:
        st.caption(
            f"Cohort Integrity Filter: Excluded {cohort_filter['excluded_expired_encounters']:,} "
            f"expired-discharge encounters (codes {cohort_filter['excluded_expired_ids']}; 0% readmission possible), "
            f"retaining {cohort_filter['eligible_encounters']:,} live-discharge encounters "
            f"across {cohort_filter['eligible_unique_patients']:,} unique patients."
        )

    table_rows = []
    for m in models:
        table_rows.append(
            {
                "Model": m["model_name"],
                "Accuracy": round(m["accuracy"], 4),
                "Precision (<30)": round(m["precision"], 4),
                "Recall (<30)": round(m["recall"], 4),
                "F1-score (<30)": round(m["f1_score"], 4),
                "ROC-AUC": round(m.get("roc_auc", 0.0), 4),
                "Selected": "Yes" if m["model_name"] == selected_name else "No",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    obs_pct = split_info.get("test_positive_rate", 0.1135)
    st.info(
        "**Why Patient-Grouped Splitting & Minority-Class Metrics Matter:** Grouping by "
        "`patient_nbr` ensures zero patients appear in both train and test splits, eliminating "
        f"patient-level leakage. Because only {obs_pct:.2%} of live-discharge encounters result in "
        f"`<30` readmission, `{selected_name}` was selected based on minority-class F1-score, "
        "precision, accuracy, and ROC-AUC rather than accuracy alone."
    )

    col1, col2 = st.columns(2)
    with col1:
        if COMPARISON_PLOT_PATH.exists():
            st.image(str(COMPARISON_PLOT_PATH), caption="Model Metrics Comparison")
    with col2:
        if CONFUSION_PLOT_PATH.exists():
            st.image(str(CONFUSION_PLOT_PATH), caption="Test Set Confusion Matrices")

    st.divider()
    st.markdown("### Top 10 Influential Features (Random Forest)")
    top_features = metrics_data.get("top_features", [])
    fi_col1, fi_col2 = st.columns([1.15, 1])
    with fi_col1:
        if FEATURE_IMPORTANCE_PLOT_PATH.exists():
            st.image(
                str(FEATURE_IMPORTANCE_PLOT_PATH),
                caption="Top 10 Features by Mean Decrease in Impurity",
            )
    with fi_col2:
        if top_features:
            for item in top_features:
                st.markdown(
                    f"**{item['rank']}. `{item['display_name']}`** "
                    f"(Importance: `{item['importance']:.4f}`)  \n"
                    f"{item['explanation']}"
                )

    st.divider()
    st.markdown("### Probability Calibration Evaluation")
    calibration_list = metrics_data.get("calibration", [])
    cal_col1, cal_col2 = st.columns([1.15, 1])
    with cal_col1:
        if CALIBRATION_PLOT_PATH.exists():
            st.image(
                str(CALIBRATION_PLOT_PATH),
                caption="Reliability Diagram: Raw Balanced Scores vs Platt-Calibrated Probabilities",
            )
    with cal_col2:
        if calibration_list:
            cal_rows = [
                {
                    "Estimator": c["model_label"],
                    "Brier Score": round(c["brier_score"], 4),
                    "ECE": round(c["ece"], 4),
                    "Mean Pred Prob": round(c["mean_predicted_prob"], 4),
                    "Observed Rate": round(c["observed_positive_rate"], 4),
                    "Calibrated?": "Yes" if c["is_well_calibrated"] else "No (Overpredicts)",
                }
                for c in calibration_list
            ]
            st.dataframe(pd.DataFrame(cal_rows), width="stretch", hide_index=True)
            baseline_brier = calibration_list[0].get("baseline_brier", 0.0)
            obs_rate = calibration_list[0].get("observed_positive_rate", 0.0)
            raw_rf = next((c for c in calibration_list if "Random Forest (Balanced" in c["model_label"]), None)
            cal_rf = next((c for c in calibration_list if "Platt Calibrated" in c["model_label"]), None)
            if raw_rf and cal_rf:
                st.warning(
                    "**Calibration Finding:** Uncalibrated `class_weight='balanced'` models "
                    f"overpredict 30-day readmission probability (raw RF mean `{raw_rf['mean_predicted_prob']:.1%}` "
                    f"vs `{obs_rate:.2%}` observed rate, ECE `{raw_rf['ece']:.4f}`). Post-hoc Platt (sigmoid) "
                    "calibration fitted via patient-grouped CV on training data reduces Brier score from "
                    f"`{raw_rf['brier_score']:.4f}` to `{cal_rf['brier_score']:.4f}` (below the "
                    f"`{baseline_brier:.4f}` naive baseline) and reduces ECE to `{cal_rf['ece']:.4f}`."
                )

    if REPORT_PATH.exists():
        with st.expander("View Full Text Evaluation Report"):
            st.code(REPORT_PATH.read_text(encoding="utf-8"), language="text")


def main() -> None:
    st.set_page_config(
        page_title="Patient Readmission Risk Predictor | MediCare Insights Solutions",
        page_icon="🏥",
        layout="wide",
    )
    apply_custom_theme()

    st.markdown(
        """
        <div class="main-header">
            <h1>🏥 Patient Readmission Risk Predictor</h1>
            <p>MediCare Insights Solutions &bull; 30-Day Hospital Readmission Screening Dashboard</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model = load_model(MODEL_PATH)
    calibrated_model = load_model(CALIBRATED_MODEL_PATH)
    df = load_dataset(DATASET_PATH)
    id_mappings = load_id_mappings(MAPPING_PATH)
    metrics_data = load_evaluation_metrics(METRICS_JSON_PATH)

    with st.sidebar:
        st.header("MediCare Insights")
        st.write(
            "Predicting whether a hospitalized diabetic patient is likely to be "
            "readmitted within **30 days** of discharge."
        )
        if metrics_data:
            st.markdown(f"**Active Model:** `{metrics_data['selected_model']}`")
            best = next(
                m for m in metrics_data["models"] if m["model_name"] == metrics_data["selected_model"]
            )
            st.metric("Minority Recall (<30)", f"{best['recall']:.2%}")
            st.metric("Minority F1-Score (<30)", f"{best['f1_score']:.4f}")
            st.metric("Test Accuracy", f"{best['accuracy']:.2%}")
            st.caption(
                f"Patient-grouped split: {metrics_data['split'].get('patient_overlap_count', 0)} overlapping patients"
            )
        else:
            st.warning("Run `python train_model.py` to generate model artifacts.")

        st.divider()
        st.caption("Dataset: UCI Diabetes 130-US Hospitals (1999–2008)")

    tab1, tab2, tab3 = st.tabs(
        [
            "Risk Prediction",
            "Dataset & Exploratory Analysis",
            "Model Performance",
        ]
    )

    with tab1:
        render_prediction_tab(model, calibrated_model, id_mappings, metrics_data)

    with tab2:
        render_eda_tab(df)

    with tab3:
        render_model_evaluation_tab(metrics_data)


if __name__ == "__main__":
    main()

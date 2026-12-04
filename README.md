# Patient Readmission Risk Predictor

**Prepared for:** MediCare Insights Solutions

## Project Overview
The **Patient Readmission Risk Predictor** is an end-to-end machine learning application designed to screen hospitalized diabetic patients for unplanned hospital readmission within **30 days** after discharge. The project pairs a leakage-free scikit-learn training pipeline (`train_model.py`) with an interactive healthcare dashboard (`app.py`) built in Streamlit.

## Problem Statement
Early hospital readmissions (within 30 days of discharge) represent a major clinical and operational challenge, reflecting potential gaps in discharge planning, post-acute care coordination, or medication management. By screening patient demographics, utilization history, admission details, laboratory results, and medication regimens prior to discharge, care teams can prioritize high-risk patients for targeted follow-up.

## Dataset Source
- **Dataset:** UCI Machine Learning Repository — *Diabetes 130-US Hospitals for Years 1999–2008*
- **Files:**
  - `dataset/diabetic_data.csv` — 101,766 raw encounter records across 50 columns (71,518 unique patients).
  - `dataset/IDS_mapping.csv` — Lookup descriptions for `admission_type_id`, `discharge_disposition_id`, and `admission_source_id`.
- **Cohort Filtering (Invalid Discharge Audit):**
  - `1,652` encounters with deceased/expired discharge disposition (`discharge_disposition_id` in `{11, 19, 20, 21}`) were excluded prior to modeling because expired patients cannot be readmitted (0% readmission rate by definition, which creates deterministic target leakage and invalid prediction scenarios).
  - Remaining eligible live-discharge cohort: **`100,114` encounters** across **`70,439` unique patients**.
- **Target Variable (`readmitted`):**
  - `<30` mapped to `1` (`11,357` records / `11.34%` of live discharges — readmitted within 30 days)
  - `>30` and `NO` mapped to `0` (`88,757` records / `88.66%` of live discharges)

If dataset files are missing locally, `train_model.py` automatically downloads and extracts them from the official UCI repository without overwriting existing files.

## Technologies Used
- **Python**
- **Pandas & NumPy** — data loading, cleaning, cohort filtering, and manipulation
- **Scikit-learn** — patient-grouped stratified splitting (`StratifiedGroupKFold`), preprocessing pipelines (`ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`), `LogisticRegression`, `RandomForestClassifier`, `CalibratedClassifierCV`, and evaluation metrics
- **Matplotlib & Seaborn** — exploratory visualizations, model comparison charts, confusion matrices, feature importance plots, and calibration reliability diagrams
- **Streamlit** — interactive clinical screening dashboard with input validation guards
- **Joblib** — serializing the trained screening and calibrated probability models

## Project Structure
```text
Patient-Readmission-Predictor/
│
├── dataset/
│   ├── diabetic_data.csv
│   └── IDS_mapping.csv
│
├── model/
│   ├── readmission_model.pkl
│   └── calibrated_model.pkl
│
├── outputs/
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── calibration_curve.png
│   ├── evaluation_report.txt
│   └── evaluation_results.json
│
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation Instructions
1. Ensure Python 3.10+ is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Train the Model
Run the training script from the project root:
```bash
python train_model.py
```
This script:
1. Checks for `dataset/diabetic_data.csv` and `dataset/IDS_mapping.csv` (downloading from UCI only if missing).
2. Parses `?` missing values cleanly while preserving literal `"None"` values in `max_glu_serum` and `A1Cresult`.
3. Excludes `1,652` expired-discharge encounters (`discharge_disposition_id` in `{11, 19, 20, 21}`), retaining `100,114` live-discharge encounters.
4. Drops identifier columns (`encounter_id`, `patient_nbr`) from model features and splits data using **`StratifiedGroupKFold` (`n_splits=5`) grouped by `patient_nbr`**, guaranteeing **0 overlapping patients** between training (`80,090` encounters, `56,417` patients) and testing (`20,024` encounters, `14,022` patients).
5. Fits imputers, scalers, and encoders strictly inside a scikit-learn `Pipeline` on training data only.
6. Trains and evaluates **Logistic Regression** and **Random Forest** using `class_weight="balanced"`.
7. Extracts and plots the **Top 10 influential Random Forest features**.
8. Fits a **Platt-calibrated Random Forest (`CalibratedClassifierCV`, sigmoid)** exclusively on the training set using 3-fold patient-grouped CV, then evaluates reliability curves and Brier scores on the independent patient-grouped test set.
9. Saves `model/readmission_model.pkl`, `model/calibrated_model.pkl`, and all evaluation plots and reports in `outputs/`.

## How to Launch the Dashboard
Start the Streamlit application locally:
```bash
streamlit run app.py
```
Then open the displayed local URL (typically `http://localhost:8501`) in your browser.

The prediction interface excludes expired discharge codes (`11, 19, 20, 21`) and enforces input coherence checks blocking logically invalid combinations (e.g., newborn/birth admission codes for non-pediatric patients, or `diabetesMed = No` paired with active insulin/metformin/medication changes).

## Model Evaluation Metrics
Evaluated on the independent **patient-grouped** live-discharge test set (**20,024** encounters from **14,022** distinct patients; `17,752` negative, `2,272` positive `<30`, `0` patient overlap with training):

| Model | Accuracy | Precision (`<30`) | Recall (`<30`) | F1-score (`<30`) | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6710 | 0.1796 | 0.5326 | 0.2687 | 0.6581 |
| **Random Forest (Selected)** | **0.6939** | **0.1888** | **0.5150** | **0.2763** | **0.6602** |

- **Selection Rationale:** Because only `11.35%` of live-discharge test encounters result in `<30` readmission, accuracy alone is misleading. **Random Forest** achieved the highest minority-class F1-score (`0.2763`), precision (`0.1888`), accuracy (`0.6939`), and ROC-AUC (`0.6602`).

### Top 10 Influential Features (Random Forest)
1. `number_inpatient` (`0.2122`) — Prior inpatient hospitalizations in the preceding year
2. `num_medications` (`0.0651`) — Number of distinct medications administered during the stay
3. `discharge_disposition_id=1` (`0.0649`) — Discharged to home
4. `num_lab_procedures` (`0.0644`) — Diagnostic laboratory tests performed
5. `time_in_hospital` (`0.0551`) — Length of stay in days
6. `number_diagnoses` (`0.0503`) — Number of documented diagnoses
7. `number_emergency` (`0.0449`) — Prior emergency department visits
8. `discharge_disposition_id=22` (`0.0363`) — Discharged/transferred to another rehabilitation facility
9. `num_procedures` (`0.0308`) — Non-laboratory clinical procedures
10. `number_outpatient` (`0.0240`) — Prior outpatient visits in the preceding year

### Probability Calibration Evaluation
Evaluated on the independent patient-grouped test set (naive prevalence baseline Brier score: `0.1006`; observed `<30` rate: `0.1135`):

| Estimator | Brier Score | ECE | Mean Predicted Prob | Observed Rate | Calibrated? |
| --- | ---: | ---: | ---: | ---: | --- |
| Logistic Regression (Balanced, Raw) | 0.2264 | 0.3539 | 0.4674 | 0.1135 | No (Overpredicts) |
| Random Forest (Balanced, Raw) | 0.2110 | 0.3354 | 0.4489 | 0.1135 | No (Overpredicts) |
| **Random Forest (Platt Calibrated)** | **0.0969** | **0.0054** | **0.1131** | **0.1135** | **Yes** |

Raw probabilities from `class_weight="balanced"` models systematically overpredict 30-day readmission risk (`44.89%–46.74%` mean vs `11.35%` observed rate) and must not be interpreted as clinical probabilities. Post-hoc Platt (sigmoid) calibration fitted strictly on the training set via patient-grouped 3-fold CV achieves well-calibrated probabilities on the held-out test set (`Brier = 0.0969`, `ECE = 0.0054`).

## Project Limitations
- **Historical Data Scope:** Records span 1999–2008 across 130 US hospitals and may not generalize to modern clinical care pathways or outpatient follow-up protocols.
- **No Prospective Clinical Validation:** This application is a retrospective prototype and has not undergone clinical validation; predictions must not replace clinical judgment.
- **Excluded High-Cardinality / Sparse Features:** `weight` (~96.9% missing), `payer_code` (~39.6% missing), `medical_specialty` (~49.1% missing), and detailed ICD-9 diagnosis codes (`diag_1`, `diag_2`, `diag_3`) were excluded to keep the beginner-friendly feature set manageable and aligned with the input form.
- **Moderate Positive Predictive Value:** Precision of `0.1888` at the balanced screening threshold indicates substantial false positives among flagged patients; predictions are suited for prioritizing care-coordination outreach rather than definitive clinical diagnosis.

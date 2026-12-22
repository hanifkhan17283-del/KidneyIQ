# KidneyIQ: Explainable Machine Learning for Chronic Kidney Disease Risk Screening

An educational research project exploring explainable machine learning for chronic kidney disease (CKD) risk screening, with a reproducible analysis pipeline and an interactive Streamlit application.

**Project author:** Hanif Khan

> **Disclaimer:** KidneyIQ is for educational research only. It is not a medical device, does not provide a diagnosis, and must not be used to guide clinical decisions. Always consult a qualified healthcare professional.

## Problem statement and objectives

CKD screening involves multiple clinical measurements, often with missing values. This project studies whether a machine-learning workflow can identify patterns in the public UCI CKD dataset, compare full-feature and reduced-feature models, and explain model outputs.

Objectives:

- Explore and clean the UCI dataset while preserving missing values for appropriate imputation.
- Compare four classifiers using stratified cross-validation and an untouched hold-out test set.
- Evaluate an eight-feature screening model against a model using all 24 input features.
- Explain model behavior with SHAP and permutation importance.
- Demonstrate an interactive screening interface while clearly communicating its limitations.

---

## What the project does

| Stage | What is done | Where |
|---|---|---|
| Data collection | Official UCI CKD dataset (400 records, 24 features) parsed from ARFF → CSV; malformed rows repaired | `src/kidneycare/data.py`, notebook 01 |
| Preprocessing | Type cleaning, inconsistent-category repair, impossible values → missing, duplicate check, target encoding; imputation + one-hot + scaling **inside the pipeline** | `data.py`, `pipeline.py`, notebook 02 |
| EDA | Statistical summary, class balance, Mann–Whitney & chi-square tests, effect sizes, correlation and multicollinearity analysis | notebook 03 |
| Visualisation | All 10 charts from the proposal + missing values, CV stability, calibration, SHAP | `viz.py`, notebooks 04 & 06, `reports/visualizations/` |
| Modelling | Logistic Regression, Decision Tree, Random Forest, SVM · stratified 80/20 split · stratified 5-fold CV | `pipeline.py`, `evaluate.py`, notebook 05 |
| **Unique contribution** | **Experiment A (all 24 features) vs Experiment B (top-8 raw features chosen *inside every CV fold*)** — accuracy, precision, recall, F1, ROC-AUC, training time, #features | `evaluate.py`, notebook 06 |
| Explainable AI | Permutation importance, model importance, SHAP (global beeswarm + per-patient explanations) | `explain.py`, notebook 06 |
| Application | Streamlit app with quick (8-feature) and full (24-feature) screening, calibrated probability, SHAP explanation, performance/data dashboards, and downloadable screening summary | `app/streamlit_app.py` |

### Methodological safeguards
- **No data leakage:** everything learned from data (imputation statistics, encoders, scalers, feature
  selection) is part of a scikit-learn `Pipeline`, so it is re-fitted on the training folds only.
  Rule-based cleaning (type fixes, fixed clinical validity ranges) does not use other records' statistics.
- **Model selection without the test set:** models are ranked by CV recall → CV F1 → CV ROC-AUC → stability.
  The hold-out test set (80 records) is used once, for the final report.
- **Recall first:** in screening, a missed CKD case (false negative) is the costliest error.
- **Calibrated confidence:** the deployed model is wrapped in Platt scaling (5-fold); Brier scores are reported.
- **Reproducible:** fixed random seed (42), one command regenerates every artifact.

---

## Installation and use (Windows PowerShell)

Use Python 3.10–3.12. The bundled scikit-learn models were produced with scikit-learn 1.7.2; the requirements file keeps that version aligned.

From the project root:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
python -m streamlit run app/streamlit_app.py
```

If PowerShell blocks virtual-environment activation, allow it for the current terminal only, then activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

Run the test suite from the project root:

```powershell
python -m pytest -q
```

The committed dataset and model artifacts are ready to use. To regenerate the data products, models, figures, and report, run `python scripts/run_pipeline.py`. **This overwrites generated files under `dataset/`, `models/`, and `reports/`; back up any local changes to those files first.** `python scripts/build_notebooks.py --execute` also rewrites and executes the notebooks, so back up notebook edits before using it.

For interactive exploration, open `notebooks/` in Jupyter (`jupyter lab`) or VS Code and run notebooks 01–06 in order. The dependencies for Jupyter are included in `requirements.txt`.

---

## Project structure

```
KidneyIQ/
├── .streamlit/config.toml
├── app/
│   ├── assets/                 # Application logo
│   └── streamlit_app.py
├── dataset/
│   ├── raw/chronic_kidney_disease_full.arff   # original UCI file (+ .info.txt)
│   ├── kidney_disease.csv                     # original data as CSV ('?' → empty)
│   ├── kidney_disease_cleaned.csv             # cleaned dataset
│   ├── processed_train.csv / processed_test.csv  # imputed, encoded, scaled (fit on train)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_data_visualization.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_comparison.ipynb              # comparison + Explainable AI
├── src/kidneycare/                            # reusable, tested library code
│   ├── config.py        # paths, feature dictionary, constants
│   ├── data.py          # download, ARFF parsing, cleaning, split, outliers
│   ├── pipeline.py      # preprocessing, RawFeatureSelector, models
│   ├── evaluate.py      # experiments A/B, CV, test metrics, calibration
│   ├── explain.py       # permutation importance, SHAP
│   ├── viz.py           # all figures
│   └── train.py         # end-to-end orchestration
├── models/
│   ├── best_model.pkl          # deployed: calibrated, selected features (used by the app)
│   ├── best_model_full.pkl     # best model on all 24 features
│   └── model_metadata.json     # metrics, selected features, input ranges, examples
├── app/streamlit_app.py
├── reports/
│   ├── final_report.md         # auto-generated results report
│   ├── model_results.csv       # comparison table (CV mean/std + test metrics)
│   ├── cv_fold_scores.csv, feature_selection_frequency.csv,
│   ├── permutation_importance*.csv, shap_values_test.csv, outlier_summary.csv
│   └── visualizations/         # all PNG charts
├── presentation/
│   ├── KidneyIQ_Presentation.pptx
│   ├── KidneyIQ_Simple_Slides.pdf
│   └── build_deck.js
├── scripts/run_pipeline.py, scripts/build_notebooks.py
├── tests/                      # pytest suite
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset

**Chronic Kidney Disease** — UCI Machine Learning Repository
<https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease>

The repository includes the original UCI ARFF file and CSV derivatives: 400 records, 24 input features, a binary target (250 CKD / 150 not CKD), and missing values. The UCI source describes 11 numeric and 14 nominal attributes including the target; this implementation treats the three ordinal urine measurements as numeric, resulting in 14 numeric and 10 categorical model inputs. No separate dataset download is required for the checked-in project.

The UCI page states that the dataset is available under the [Creative Commons Attribution 4.0 International (CC BY 4.0) license](https://creativecommons.org/licenses/by/4.0/). Please retain attribution: Rubini, L., Soundarapandian, P., and Eswaran, P. (2015). *Chronic Kidney Disease*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5G020](https://doi.org/10.24432/C5G020).

| Code | Feature | Code | Feature |
|---|---|---|---|
| age | Age (years) | pcv | Packed cell volume (%) |
| bp | Diastolic blood pressure (mm/Hg) | wbcc | White blood cell count |
| sg | Urine specific gravity | rbcc | Red blood cell count |
| al / su | Urine albumin / sugar (grade 0–5) | htn | Hypertension |
| rbc / pc | Red blood cells / pus cells in urine | dm | Diabetes mellitus |
| pcc / ba | Pus cell clumps / bacteria | cad | Coronary artery disease |
| bgr | Random blood glucose (mg/dL) | appet | Appetite |
| bu | Blood urea (mg/dL) | pe | Pedal edema |
| sc | Serum creatinine (mg/dL) | ane | Anemia |
| sod / pot | Sodium / potassium (mEq/L) | hemo | Hemoglobin (g/dL) |

---

## Results

Experiment A uses all 24 input features. Experiment B selects eight raw features inside each training fold, preventing feature-selection leakage into validation data. Each of four algorithms is assessed using stratified 5-fold cross-validation on the 320-record training split and then evaluated on the 80-record hold-out test split. Reported measures include accuracy, precision, recall, F1-score, ROC-AUC, specificity, Brier score, false positives/negatives, and training time. The selection rule uses cross-validation recall first, then F1, ROC-AUC, and F1 stability; the hold-out test set is not used to select the model.

Current results are recorded in [`reports/final_report.md`](reports/final_report.md) and [`reports/model_results.csv`](reports/model_results.csv). They describe performance on this dataset only and should not be interpreted as evidence of clinical effectiveness.

## Explainable AI

- **Permutation importance** estimates how much the model score changes when an input feature is shuffled.
- **SHAP** provides global summaries and per-record feature contributions to the estimated CKD probability. Encoded columns are grouped back to their original clinical features.
- Tree-based feature importance is also reported where supported by the fitted estimator.

These are explanations of model behavior, not causal findings or clinical reasoning.

## Screenshots

To add screenshots, place appropriately scrubbed PNG images in `docs/screenshots/` and embed them here using a relative Markdown link, for example:

```markdown
![KidneyIQ screening interface](docs/screenshots/screening-interface.png)
```

Do not include identifiable patient information in screenshots.

## Limitations

- Small (400 records), single-centre dataset; the classes are well separated, so near-perfect scores are
  common in the literature for this dataset and do **not** imply clinical readiness.
- No external validation cohort.
- Feature selection may swap between strongly correlated features (e.g. hemoglobin / packed cell volume).
- The screening interface includes educational reference ranges and safeguards, but these are not a substitute for clinical judgment.
- The public dataset may not represent other populations, care settings, or current clinical practice.

Do not use the application for diagnosis, treatment decisions, or patient care. Do not add identifiable or confidential patient data to the repository, reports, notebooks, or screenshots. Outputs can be biased by the dataset's size, provenance, missingness, and class distribution.

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · SHAP · Streamlit · Jupyter · pytest

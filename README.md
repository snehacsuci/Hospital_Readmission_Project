# Predicting 30-Day Hospital Readmission for Diabetic Patients

Master's Computer Science project using machine learning and Explainable AI.

## Project overview

This project predicts whether a diabetic hospital encounter will be followed by a readmission within 30 days. It compares an interpretable Logistic Regression baseline with an XGBoost model and uses SHAP to explain the XGBoost predictions.

The project is a research and demonstration prototype. It is not a clinical decision system and should not be used for patient care without additional validation and clinical approval.

## Dataset

The project uses the **Diabetes 130-US Hospitals for Years 1999–2008** dataset.

- 101,766 hospital encounters
- 50 original columns
- Original target: `readmitted`
- Original target values: `NO`, `>30`, and `<30`

The binary target is defined as:

- `<30` → `1` — readmitted within 30 days
- `>30` and `NO` → `0` — not readmitted within 30 days

The original dataset uses `?` as a missing-value marker. The notebook converts `?` to pandas `NaN` in memory. The original CSV is not modified.

## Repository structure

```text
Hospital_Readmission_Project/
├── data/
│   └── diabetic_data.csv
├── artifacts/
│   ├── models/
│   │   ├── logistic_regression_pipeline.joblib
│   │   └── xgboost_pipeline.joblib
│   ├── preprocessing/
│   │   ├── logistic_regression_preprocessor.joblib
│   │   └── xgboost_preprocessor.joblib
│   ├── results/
│   │   ├── application_config.json
│   │   ├── model_comparison.csv
│   │   ├── shap_feature_importance.csv
│   │   ├── threshold_results.csv
│   │   ├── tuned_xgboost_threshold_results.csv
│   │   └── xgboost_tuning_results.csv
│   ├── figures/
│   └── explanations/
├── 01_Data_Understanding_and_EDA.ipynb
├── streamlit_app.py
├── requirements.txt
└── README.md
```

## Methodology

1. Inspected the dataset dimensions, columns, data types, duplicates, missing values, and categorical values.
2. Converted `?` to `NaN` for analysis and preprocessing.
3. Created the binary 30-day readmission target.
4. Excluded identifiers, target-derived columns, extreme-missingness features, constant features, and extremely rare features.
5. Grouped diagnosis codes into broad clinical categories because diagnosis codes are labels, not continuous measurements.
6. Created patient-level training, validation, and testing sets using `patient_nbr` only as a grouping variable.
7. Used median imputation for numerical features and an explicit `Missing` category for categorical features.
8. Applied one-hot encoding to categorical features.
9. Scaled numerical features for Logistic Regression but not for XGBoost.
10. Trained Logistic Regression and XGBoost with class-imbalance handling.
11. Tuned classification thresholds using validation data only.
12. Evaluated the final models on the untouched test set.
13. Applied SHAP for global and local XGBoost explanations.
14. Saved the final model and built a Streamlit demonstration application.

## Feature selection

The final model used 34 predictor columns before encoding. These became 234 encoded model features.

Excluded columns included:

- `encounter_id` and `patient_nbr` — identifiers
- `readmitted` and `readmitted_binary` — target or target-derived columns
- `weight`, `payer_code`, `max_glu_serum`, and `A1Cresult` — substantial missingness
- Constant and extremely rare medication features
- Original high-cardinality diagnosis-code columns

## Data splitting and leakage prevention

An initial random encounter-level split placed 7,001 patients in both training and testing data. To reduce this risk, the final workflow used `StratifiedGroupKFold` with `patient_nbr` as the grouping variable.

Final split:

- Training: 61,060 encounters
- Validation: 20,352 encounters
- Testing: 20,354 encounters

Patient groups did not overlap between the three splits. Preprocessing was fitted on training data only.

## Final test results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7055 | 0.1920 | 0.5106 | 0.2790 | 0.6761 | 0.2135 |
| XGBoost | 0.7181 | 0.1959 | 0.4912 | 0.2801 | 0.6792 | 0.2175 |

XGBoost performed marginally better overall. Logistic Regression achieved slightly higher recall. Accuracy was not treated as the only important metric because the positive class represented only 11.16% of encounters.

## Running the notebook

Create or activate a Python environment, then install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Open the notebook in VS Code or Jupyter:

```text
01_Data_Understanding_and_EDA.ipynb
```

Run the cells in order. The notebook creates the target, performs EDA, builds the features, trains the models, evaluates them, generates SHAP explanations, and saves artifacts.

## Running the Streamlit application

From the project root:

```bash
streamlit run streamlit_app.py
```

The application loads the saved XGBoost pipeline from `artifacts/models/`. It does not retrain the model when the application starts or refreshes.

The app displays:

- Predicted probability of 30-day readmission
- Classification using the validation-selected threshold of 0.53
- A local SHAP explanation for the prediction

The admission, discharge, and admission-source dropdowns display human-readable
descriptions while passing the original numeric category codes to the model.
These codes are categorical labels, not continuous measurements.

Some less common medication and diagnosis fields use documented demonstration defaults. This keeps the interface simple and should be improved before any real-world use.

## Explainability

SHAP is used to explain model behavior:

- Global SHAP plots show features with the strongest average influence.
- Local SHAP plots show why one individual prediction moved toward higher or lower risk.

SHAP importance does not prove causation.

## Limitations and future work

- The data represents hospitals and clinical practice from 1999–2008.
- There was no external hospital validation or temporal validation.
- Precision and F1-score were modest.
- Missing data may affect predictions.
- Discharge disposition is appropriate only if prediction is made at discharge.
- Future work should include calibration, external validation, fairness analysis, improved diagnosis grouping, and a more complete application form.

## Main dependencies

See `requirements.txt` for the tested package versions.

## Publishing the repository

The presentation slide deck is submitted separately as a PDF and is not part
of this code repository. The repository contains the notebook, saved model
artifacts, Streamlit application, and implementation documentation.

From the project root, initialize Git and create the first commit:

```bash
git init
git add .
git commit -m "Initial hospital readmission prediction project"
```

Create an empty repository on GitHub, then connect and push it:

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY_NAME` with your GitHub details. The repository URL can then be submitted to your professor.

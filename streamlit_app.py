import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="30-Day Readmission Prediction",
    page_icon="🏥",
    layout="centered"
)


# -----------------------------
# File paths
# -----------------------------

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR
    / "artifacts"
    / "models"
    / "xgboost_pipeline.joblib"
)

CONFIG_PATH = (
    PROJECT_DIR
    / "artifacts"
    / "results"
    / "application_config.json"
)


# -----------------------------
# Load saved model and settings
# -----------------------------

@st.cache_resource
def load_saved_artifacts():
    saved_model = joblib.load(MODEL_PATH)

    with open(CONFIG_PATH, "r") as file:
        saved_config = json.load(file)

    saved_preprocessor = (
        saved_model.named_steps["preprocessor"]
    )

    saved_xgb_model = (
        saved_model.named_steps["model"]
    )

    saved_explainer = shap.TreeExplainer(
        saved_xgb_model
    )

    saved_feature_names = (
        saved_preprocessor.get_feature_names_out()
    )

    return (
        saved_model,
        saved_config,
        saved_preprocessor,
        saved_explainer,
        saved_feature_names
    )


(
    model,
    config,
    model_preprocessor,
    shap_explainer,
    processed_feature_names
) = load_saved_artifacts()


# -----------------------------
# Application title
# -----------------------------

st.title("30-Day Hospital Readmission Prediction")

st.write(
    "This application uses a trained XGBoost model to estimate "
    "the probability of 30-day hospital readmission."
)

st.success(
    "Saved model and preprocessing pipeline loaded successfully."
)

classification_threshold = float(
    config["classification_threshold"]
)

st.caption(
    f"Classification threshold: {classification_threshold:.2f}"
)


# -----------------------------
# Patient input form
# -----------------------------

st.subheader("Patient and Hospitalization Information")

# The dataset stores these variables as numeric codes, but they represent
# categories rather than continuous measurements. The model still receives
# the numeric code; these labels make the demonstration easier to understand.
admission_type_labels = {
    1: "Emergency",
    2: "Urgent",
    3: "Elective",
    4: "Newborn",
    5: "Not available",
    6: "Unknown/other",
    7: "Trauma center",
    8: "Not mapped",
}

discharge_disposition_labels = {
    1: "Home",
    2: "Short-term hospital",
    3: "Skilled nursing facility",
    4: "Intermediate care facility",
    5: "Other facility",
    6: "Home with home health service",
    7: "Left against medical advice",
    8: "Home health service (alternate code)",
    11: "Expired",
    13: "Hospice - home",
    14: "Hospice - facility",
    18: "Unknown",
    22: "Inpatient rehabilitation",
    23: "Long-term care hospital",
    25: "Not mapped",
    28: "Psychiatric hospital",
}

admission_source_labels = {
    1: "Physician referral",
    2: "Clinic referral",
    3: "Health maintenance organization",
    4: "Transfer from hospital",
    5: "Transfer from skilled nursing facility",
    6: "Transfer from another healthcare facility",
    7: "Emergency room",
    8: "Court/law enforcement",
    9: "Not available",
    10: "Transfer from critical access hospital",
    11: "Normal delivery",
    13: "preadmission testing",
    14: "Extramural birth",
    17: "Not available",
    20: "Not mapped",
    22: "Transfer from another facility",
    25: "Not mapped",
}

with st.form("patient_information_form"):

    race = st.selectbox(
        "Race",
        [
            "Caucasian",
            "AfricanAmerican",
            "Hispanic",
            "Asian",
            "Other"
        ]
    )

    gender = st.selectbox(
        "Gender",
        [
            "Female",
            "Male",
            "Unknown/Invalid"
        ]
    )

    age = st.selectbox(
        "Age group",
        [
            "[0-10)",
            "[10-20)",
            "[20-30)",
            "[30-40)",
            "[40-50)",
            "[50-60)",
            "[60-70)",
            "[70-80)",
            "[80-90)",
            "[90-100)"
        ]
    )

    admission_type_id = st.selectbox(
        "Admission type",
        list(admission_type_labels),
        format_func=lambda code: f"{code} - {admission_type_labels[code]}"
    )

    discharge_disposition_id = st.selectbox(
        "Discharge disposition",
        list(discharge_disposition_labels),
        format_func=lambda code: f"{code} - {discharge_disposition_labels[code]}"
    )

    admission_source_id = st.selectbox(
        "Admission source",
        list(admission_source_labels),
        format_func=lambda code: f"{code} - {admission_source_labels[code]}"
    )

    time_in_hospital = st.number_input(
        "Time in hospital (days)",
        min_value=1,
        max_value=14,
        value=4
    )

    num_lab_procedures = st.number_input(
        "Number of laboratory procedures",
        min_value=1,
        max_value=132,
        value=44
    )

    num_procedures = st.number_input(
        "Number of procedures",
        min_value=0,
        max_value=6,
        value=1
    )

    num_medications = st.number_input(
        "Number of medications",
        min_value=1,
        max_value=81,
        value=15
    )

    number_outpatient = st.number_input(
        "Previous outpatient visits",
        min_value=0,
        max_value=42,
        value=0
    )

    number_emergency = st.number_input(
        "Previous emergency visits",
        min_value=0,
        max_value=76,
        value=0
    )

    number_inpatient = st.number_input(
        "Previous inpatient visits",
        min_value=0,
        max_value=21,
        value=0
    )

    number_diagnoses = st.number_input(
        "Number of diagnoses",
        min_value=1,
        max_value=16,
        value=8
    )

    medical_specialty = st.selectbox(
        "Medical specialty",
        [
            "Missing",
            "InternalMedicine",
            "Emergency/Trauma",
            "Family/GeneralPractice",
            "Cardiology",
            "Surgery-General",
            "Nephrology",
            "Other"
        ]
    )

    insulin = st.selectbox(
        "Insulin status",
        ["No", "Steady", "Up", "Down"]
    )

    change = st.selectbox(
        "Medication change",
        ["No", "Ch"]
    )

    diabetes_med = st.selectbox(
        "Diabetes medication prescribed",
        ["Yes", "No"]
    )

    diagnosis_group_options = [
        "Circulatory",
        "Respiratory",
        "Digestive",
        "Diabetes",
        "Injury",
        "Genitourinary",
        "Musculoskeletal",
        "Neoplasms",
        "Other",
        "Unknown"
    ]

    primary_diagnosis_group = st.selectbox(
        "Primary diagnosis group",
        diagnosis_group_options
    )

    submit_button = st.form_submit_button(
        "Predict 30-day readmission"
    )


# -----------------------------
# Prepare input and predict
# -----------------------------

if submit_button:

    # Create all expected model columns
    input_values = {
        column: np.nan
        for column in config["feature_columns"]
    }

    # Fill the user-provided values
    input_values.update({
        "race": race,
        "gender": gender,
        "age": age,
        "admission_type_id": admission_type_id,
        "discharge_disposition_id": discharge_disposition_id,
        "admission_source_id": admission_source_id,
        "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_outpatient": number_outpatient,
        "number_emergency": number_emergency,
        "number_inpatient": number_inpatient,
        "number_diagnoses": number_diagnoses,
        "insulin": insulin,
        "change": change,
        "diabetesMed": diabetes_med,
        "diag_1_group": primary_diagnosis_group,
        "diag_2_group": "Other",
        "diag_3_group": "Other"
    })

    # Missing specialty is passed as NaN
    if medical_specialty == "Missing":
        input_values["medical_specialty"] = np.nan
    else:
        input_values["medical_specialty"] = medical_specialty

    # Less common medication fields use "No" as the demonstration default
    medication_columns = [
        "metformin",
        "repaglinide",
        "nateglinide",
        "chlorpropamide",
        "glimepiride",
        "glipizide",
        "glyburide",
        "pioglitazone",
        "rosiglitazone",
        "acarbose",
        "miglitol",
        "tolazamide",
        "glyburide-metformin"
    ]

    for column in medication_columns:
        input_values[column] = "No"

    # Create one-row DataFrame in the exact training-column order
    input_data = pd.DataFrame(
        [input_values],
        columns=config["feature_columns"]
    )

    predicted_probability = (
        model.predict_proba(input_data)[0, 1]
    )

    predicted_class = int(
        predicted_probability >= classification_threshold
    )

    # -----------------------------
    # Display prediction
    # -----------------------------

    st.subheader("Prediction Result")

    st.metric(
        "Predicted probability of 30-day readmission",
        f"{predicted_probability:.2%}"
    )

    if predicted_class == 1:
        st.error(
            "Prediction: Higher risk of 30-day readmission"
        )
    else:
        st.success(
            "Prediction: Lower risk of 30-day readmission"
        )

    st.caption(
        f"The classification threshold used was "
        f"{classification_threshold:.2f}."
    )

    with st.expander("View prepared model input"):
        st.dataframe(input_data)

    # -----------------------------
    # SHAP local explanation
    # -----------------------------

    st.subheader("Explanation of This Prediction")

    transformed_input = (
        model_preprocessor.transform(input_data)
    )

    if hasattr(transformed_input, "toarray"):
        transformed_input = transformed_input.toarray()

    local_shap_explanation = shap_explainer(
        transformed_input
    )

    local_shap_explanation.feature_names = (
        processed_feature_names
    )

    shap.plots.waterfall(
        local_shap_explanation[0],
        max_display=12,
        show=False
    )

    st.pyplot(
        plt.gcf(),
        clear_figure=True
    )

    plt.close()

    st.caption(
        "Features moving the explanation to the right increase "
        "the predicted readmission risk. Features moving left "
        "decrease it. SHAP values describe model behavior and "
        "do not prove causation."
    )

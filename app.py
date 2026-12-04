
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="CardioRisk AI",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------
MODEL_PATH = Path(__file__).parent / "outputs" / "best_model.joblib"

FEATURES = [
    "AGEATSTART",
    "SEX",
    "HEIGHT",
    "WEIGHT",
    "MRW",
    "DIASTOLIC",
    "SYSTOLIC",
    "SMOKING",
    "CHOLESTEROL",
    "BMI"
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# -----------------------------------
# HEADER
# -----------------------------------
st.title("Cardiovascular Risk Analytics - CI/CD Demo")
st.subheader("Cardiovascular Mortality Prediction System")

st.write(
    "An experimental machine learning application "
    "for predicting mortality class from cardiovascular "
    "risk-related input features."
)

st.info(
    "For academic demonstration only. "
    "Predictions are not medical diagnoses or "
    "clinically validated risk assessments."
)

# -----------------------------------
# MODEL LOADING
# -----------------------------------
try:
    model = load_model()
    st.success("Machine learning model loaded successfully!")
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------
def generate_predictions(data):

    data = data.copy()
    data.columns = data.columns.str.strip().str.upper()

    missing = [col for col in FEATURES if col not in data.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    X = data[FEATURES].copy()

    predictions = model.predict(X)

    if not hasattr(model, "predict_proba"):
        raise ValueError("The selected model does not support probabilities.")

    probabilities = model.predict_proba(X)
    dead_class_index = list(model.classes_).index(1)

    results = data.copy()
    results["Predicted_Mortality"] = predictions
    results["Predicted_Status"] = [
        "Dead" if value == 1 else "Alive"
        for value in predictions
    ]
    results["Probability_Dead"] = probabilities[:, dead_class_index]

    return results

# -----------------------------------
# APPLICATION TABS
# -----------------------------------
single_tab, batch_tab = st.tabs([
    "Single Prediction",
    "CSV Batch Prediction"
])

# -----------------------------------
# SINGLE RECORD PREDICTION
# -----------------------------------
with single_tab:

    st.header("Individual Record Prediction")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age at Start",
                min_value=18,
                max_value=120,
                value=45
            )

            sex = st.selectbox(
                "Sex",
                ["Female", "Male"]
            )

            height = st.number_input(
                "Height",
                min_value=1.0,
                value=68.0
            )

            weight = st.number_input(
                "Weight",
                min_value=1.0,
                value=165.0
            )

            mrw = st.number_input(
                "MRW",
                min_value=1.0,
                value=120.0
            )

        with col2:
            diastolic = st.number_input(
                "Diastolic",
                min_value=1.0,
                value=85.0
            )

            systolic = st.number_input(
                "Systolic",
                min_value=1.0,
                value=140.0
            )

            smoking = st.number_input(
                "Smoking",
                min_value=0.0,
                value=10.0
            )

            cholesterol = st.number_input(
                "Cholesterol",
                min_value=1.0,
                value=230.0
            )

            bmi = st.number_input(
                "BMI",
                min_value=1.0,
                value=25.0
            )

        submitted = st.form_submit_button(
            "Predict Mortality Class",
            use_container_width=True
        )

    if submitted:
        input_data = pd.DataFrame([{
            "AGEATSTART": age,
            "SEX": sex,
            "HEIGHT": height,
            "WEIGHT": weight,
            "MRW": mrw,
            "DIASTOLIC": diastolic,
            "SYSTOLIC": systolic,
            "SMOKING": smoking,
            "CHOLESTEROL": cholesterol,
            "BMI": bmi
        }])

        try:
            result = generate_predictions(input_data).iloc[0]

            st.subheader("Prediction Result")

            if result["Predicted_Mortality"] == 1:
                st.error("Predicted Class: Dead")
            else:
                st.success("Predicted Class: Alive")

            st.metric(
                "Model-estimated Probability of Dead Class",
                f"{result['Probability_Dead']:.2%}"
            )

        except Exception as e:
            st.error(str(e))

# -----------------------------------
# CSV BATCH PREDICTION
# -----------------------------------
with batch_tab:

    st.header("Batch Prediction Using CSV")

    st.write(
        "Upload a CSV containing the 10 required "
        "predictor columns."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            input_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(input_df.head())

            if st.button("Generate Batch Predictions"):

                results = generate_predictions(input_df)

                st.subheader("Prediction Results")
                st.dataframe(results, use_container_width=True)

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="cardiovascular_predictions.csv",
                    mime="text/csv"
                )

                st.success(
                    f"Predictions generated for {len(results)} records!"
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# -----------------------------------
# FOOTER
# -----------------------------------
st.divider()

st.caption(
    "CardioRisk AI | Academic Machine Learning Project | "
    "Experimental predictions only — not for clinical use."
)


"""
Cardiovascular Risk Factors and Mortality Analytics
Model Inference Script

Loads the trained model and predicts mortality classes
for new records without retraining.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS AND REQUIRED FEATURES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "outputs" / "best_model.joblib"

REQUIRED_FEATURES = [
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


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

def load_model(model_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Download best_model.joblib from the GitHub Release "
            "and place it inside the outputs folder."
        )

    model = joblib.load(model_path)

    print("Trained model loaded successfully!")

    return model


# --------------------------------------------------
# 3. LOAD AND VALIDATE INPUT DATA
# --------------------------------------------------

def load_input_data(input_path):

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    # Standardize column names
    df.columns = df.columns.str.strip().str.upper()

    missing_columns = [
        col for col in REQUIRED_FEATURES
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Select features in the exact training order
    X = df[REQUIRED_FEATURES].copy()

    print("Input dataset loaded successfully!")
    print("Number of records:", len(X))

    return X


# --------------------------------------------------
# 4. GENERATE PREDICTIONS
# --------------------------------------------------

def predict(model, X):

    predicted_values = model.predict(X)

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "The loaded model does not contain class 1 (Dead)."
        )

    dead_index = classes.index(1)

    probability_dead = probabilities[:, dead_index]

    results = X.copy()

    results["Predicted_Mortality"] = predicted_values

    results["Predicted_Status"] = [
        "Dead" if value == 1 else "Alive"
        for value in predicted_values
    ]

    results["Probability_Dead"] = probability_dead

    print("\nPrediction completed successfully!")

    return results


# --------------------------------------------------
# 5. SAVE PREDICTION RESULTS
# --------------------------------------------------

def save_predictions(results, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_path, index=False)

    print("\nPredictions saved successfully!")
    print("Output file:", output_path)

    print("\nPrediction distribution:")
    print(results["Predicted_Status"].value_counts())


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Cardiovascular mortality model inference"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file"
    )

    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "new_predictions.csv"),
        help="Path to save prediction results"
    )

    parser.add_argument(
        "--model",
        default=str(MODEL_PATH),
        help="Path to trained joblib model"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model)

    model = load_model(model_path)

    X = load_input_data(input_path)

    results = predict(model, X)

    save_predictions(results, output_path)


if __name__ == "__main__":
    main()

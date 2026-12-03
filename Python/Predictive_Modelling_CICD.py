# ============================================================
# CARDIOVASCULAR RISK FACTORS AND MORTALITY ANALYTICS
# Reproducible Machine Learning Pipeline for CI/CD + MLFLOW
# ============================================================

from pathlib import Path
import warnings

import joblib
import mlflow
import mlflow.sklearn

import matplotlib
matplotlib.use("Agg")  # Headless plotting for GitHub Actions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score, precision_score, recall_score,
    roc_auc_score, RocCurveDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "HEART_FEATURES.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "MORTALITY"

CANDIDATE_FEATURES = [
    "AGEATSTART", "SEX", "HEIGHT", "WEIGHT", "MRW",
    "DIASTOLIC", "SYSTOLIC", "SMOKING", "CHOLESTEROL", "BMI",
]


# ============================================================
# MLFLOW CONFIGURATION - SQLITE BACKEND
# ============================================================

MLFLOW_TRACKING_DIR = OUTPUT_DIR / "mlruns"
MLFLOW_DATABASE = OUTPUT_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DATABASE.resolve().as_posix()}"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(
    "Cardiovascular-Mortality-Analytics"
)

print("MLflow Tracking URI:", mlflow.get_tracking_uri())
print("MLflow Experiment: Cardiovascular-Mortality-Analytics")


# ============================================================
# 3. LOAD AND VALIDATE DATASET
# ============================================================

def load_dataset(path: Path) -> pd.DataFrame:
    """Load CSV data and validate target and required predictors."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "Place HEART_FEATURES.csv inside the data/ folder."
        )

    data = pd.read_csv(path)
    data.columns = data.columns.astype(str).str.strip().str.upper()

    required = [TARGET] + CANDIDATE_FEATURES

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns are missing: {missing}"
        )

    data[TARGET] = pd.to_numeric(
        data[TARGET], errors="coerce"
    )

    data = data.dropna(subset=[TARGET]).copy()

    if data.empty:
        raise ValueError(
            "No records remain after removing missing target values."
        )

    values = set(data[TARGET].unique())

    if not values.issubset({0, 1}) or len(values) != 2:
        raise ValueError(
            f"{TARGET} must contain both classes 0 and 1; found {values}."
        )

    return data


df = load_dataset(DATA_PATH)

print("=" * 68)
print("CARDIOVASCULAR MORTALITY – MACHINE LEARNING PIPELINE")
print("=" * 68)

print("Dataset shape:", df.shape)

print(
    "Target distribution:\n",
    df[TARGET].value_counts().sort_index()
)


# ============================================================
# 4. SELECT SAFE PREDICTORS
# ============================================================

# Exclude STATUS, DEATHCAUSE, AGEATDEATH, SURVIVAL_AGE
# and engineered risk scores/flags to avoid outcome leakage.

X = df[CANDIDATE_FEATURES].copy()
y = df[TARGET].astype(int)

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nSelected predictors:", CANDIDATE_FEATURES)
print("Numerical predictors:", numeric_features)
print("Categorical predictors:", categorical_features)


# ============================================================
# 5. STRATIFIED TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"\nTraining records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")


# ============================================================
# 6. PREPROCESSING
# ============================================================

def create_preprocessor():

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
        ),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


# ============================================================
# 7. FOUR MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=RANDOM_STATE,
    ),
}


def create_model_pipeline(estimator):

    return Pipeline(steps=[
        ("preprocessor", create_preprocessor()),
        ("classifier", clone(estimator)),
    ])


# ============================================================
# 8. FIVE-FOLD STRATIFIED CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

cv_rows = []

print("\n" + "=" * 68)
print(f"{N_SPLITS}-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 68)

for name, estimator in models.items():

    print(f"\nCross-validating: {name}")

    scores = cross_validate(
        create_model_pipeline(estimator),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )

    cv_rows.append({

        "Model": name,

        "CV_Accuracy": scores["test_accuracy"].mean(),

        "CV_Precision": scores["test_precision"].mean(),

        "CV_Recall": scores["test_recall"].mean(),

        "CV_F1_Score": scores["test_f1"].mean(),

        "CV_ROC_AUC": scores["test_roc_auc"].mean(),

        "CV_Accuracy_SD": scores["test_accuracy"].std(),

        "CV_Recall_SD": scores["test_recall"].std(),

        "CV_F1_SD": scores["test_f1"].std(),
    })


cv_df = pd.DataFrame(cv_rows).sort_values(
    ["CV_Recall", "CV_F1_Score", "CV_ROC_AUC"],
    ascending=False,
).reset_index(drop=True)

cv_df.to_csv(
    OUTPUT_DIR / "Cross_Validation_Results.csv",
    index=False,
)

print(
    "\nCross-validation comparison:\n",
    cv_df.to_string(index=False)
)


# ============================================================
# 9. TRAIN MODELS AND EVALUATE ON TEST DATA
# ============================================================

test_rows = []
trained_models = {}
predictions = {}

print("\n" + "=" * 68)
print("HELD-OUT TEST SET EVALUATION")
print("=" * 68)

for name, estimator in models.items():

    print(f"\nTraining: {name}")

    pipeline = create_model_pipeline(estimator)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # --------------------------------------------------------
    # Calculate test metrics
    # --------------------------------------------------------

    test_metrics = {

        "Test_Accuracy": accuracy_score(y_test, y_pred),

        "Test_Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),

        "Test_Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),

        "Test_F1_Score": f1_score(
            y_test, y_pred, zero_division=0
        ),

        "Test_ROC_AUC": roc_auc_score(y_test, y_prob),
    }

    # --------------------------------------------------------
    # Retrieve cross-validation metrics for this model
    # --------------------------------------------------------

    cv_row = cv_df.loc[
        cv_df["Model"] == name
    ].iloc[0]

    cv_metrics = {

        "CV_Accuracy": float(cv_row["CV_Accuracy"]),

        "CV_Precision": float(cv_row["CV_Precision"]),

        "CV_Recall": float(cv_row["CV_Recall"]),

        "CV_F1_Score": float(cv_row["CV_F1_Score"]),

        "CV_ROC_AUC": float(cv_row["CV_ROC_AUC"]),
    }

    # ========================================================
    # 10. MLFLOW EXPERIMENT TRACKING
    # ========================================================

    # Each model gets a separate MLflow run.
    # We log parameters, CV metrics, test metrics and model artifact.

    with mlflow.start_run(run_name=name):

        # Log project information
        mlflow.set_tags({

            "project": (
                "Cardiovascular Risk Factors and Mortality Analytics"
            ),

            "model_name": name,

            "evaluation": (
                "5-fold stratified CV and held-out test set"
            ),

            "target": TARGET,
        })

        # Log model hyperparameters
        model_parameters = {
            key: str(value)
            for key, value in estimator.get_params().items()
        }

        mlflow.log_params(model_parameters)

        # Log pipeline configuration
        mlflow.log_params({

            "random_state": RANDOM_STATE,

            "test_size": TEST_SIZE,

            "cv_folds": N_SPLITS,

            "selected_features": ", ".join(CANDIDATE_FEATURES),
        })

        # Log cross-validation metrics
        mlflow.log_metrics(cv_metrics)

        # Log test metrics
        mlflow.log_metrics(test_metrics)

        # Log trained model as an MLflow artifact
       mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        print(f"MLflow run logged successfully: {name}")

    # --------------------------------------------------------
    # Store results for the original pipeline
    # --------------------------------------------------------

    test_rows.append({

        "Model": name,

        "Accuracy": test_metrics["Test_Accuracy"],

        "Precision": test_metrics["Test_Precision"],

        "Recall": test_metrics["Test_Recall"],

        "F1_Score": test_metrics["Test_F1_Score"],

        "ROC_AUC": test_metrics["Test_ROC_AUC"],
    })

    trained_models[name] = pipeline

    predictions[name] = (y_pred, y_prob)

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Alive", "Dead"],
            zero_division=0,
        )
    )


# ============================================================
# 11. MODEL COMPARISON
# ============================================================

test_df = pd.DataFrame(test_rows)

comparison_df = cv_df.merge(
    test_df,
    on="Model",
    how="left",
)

comparison_df.to_csv(
    OUTPUT_DIR / "Model_Comparison.csv",
    index=False,
)


# ============================================================
# 12. SELECT FINAL MODEL USING CV RANKING
# ============================================================

best_model_name = cv_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

y_pred, y_prob = predictions[best_model_name]

print(
    f"\nSelected model based on CV Recall, F1 and ROC-AUC: "
    f"{best_model_name}"
)

print(
    "\nMLflow logged one experiment run for each of the "
    "four candidate models."
)


# ============================================================
# 13. SAVE FINAL MODEL METRICS
# ============================================================

final_metrics = {

    "Selected_Model": best_model_name,

    "Accuracy": accuracy_score(y_test, y_pred),

    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),

    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),

    "F1_Score": f1_score(
        y_test, y_pred, zero_division=0
    ),

    "ROC_AUC": roc_auc_score(y_test, y_prob),

    "Training_Records": len(X_train),

    "Testing_Records": len(X_test),

    "CV_Recall": float(
        cv_df.loc[
            cv_df["Model"] == best_model_name,
            "CV_Recall"
        ].iloc[0]
    ),

    "CV_F1_Score": float(
        cv_df.loc[
            cv_df["Model"] == best_model_name,
            "CV_F1_Score"
        ].iloc[0]
    ),

    "CV_ROC_AUC": float(
        cv_df.loc[
            cv_df["Model"] == best_model_name,
            "CV_ROC_AUC"
        ].iloc[0]
    ),
}

pd.DataFrame([final_metrics]).to_csv(
    OUTPUT_DIR / "Final_Model_Metrics.csv",
    index=False,
)


# ============================================================
# 14. SAVE FINAL MODEL PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "Actual_Mortality": y_test.to_numpy(),

    "Predicted_Mortality": y_pred,

    "Probability_Dead": y_prob,
})

prediction_df["Prediction_Result"] = np.where(

    prediction_df["Actual_Mortality"]
    == prediction_df["Predicted_Mortality"],

    "Correct",

    "Incorrect",
)

prediction_df["Actual_Status"] = (
    prediction_df["Actual_Mortality"].map({
        0: "Alive",
        1: "Dead",
    })
)

prediction_df["Predicted_Status"] = (
    prediction_df["Predicted_Mortality"].map({
        0: "Alive",
        1: "Dead",
    })
)

prediction_df.to_csv(
    OUTPUT_DIR / "Final_Model_Predictions.csv",
    index=False,
)


# ============================================================
# 15. SAVE CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1],
)

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(
    cm,
    display_labels=["Alive", "Dead"],
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False,
)

ax.set_title(
    f"Confusion Matrix – {best_model_name}"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "Confusion_Matrix.png",
    dpi=160,
)

plt.close(fig)


# ============================================================
# 16. SAVE ROC CURVE
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6))

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    name=(
        f"{best_model_name} "
        f"(AUC = {final_metrics['ROC_AUC']:.3f})"
    ),
    ax=ax,
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)

ax.set_title(
    f"ROC Curve – {best_model_name}"
)

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "ROC_Curve.png",
    dpi=160,
)

plt.close(fig)


# ============================================================
# 17. LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

lr_pipeline = trained_models["Logistic Regression"]

lr_classifier = lr_pipeline.named_steps["classifier"]

lr_preprocessor = lr_pipeline.named_steps["preprocessor"]

feature_names = lr_preprocessor.get_feature_names_out()

coefficients = lr_classifier.coef_[0]

coefficient_df = pd.DataFrame({

    "Feature": feature_names,

    "Coefficient": coefficients,

    "Odds_Ratio": np.exp(coefficients),
}).sort_values(
    "Coefficient",
    ascending=False,
)

coefficient_df.to_csv(
    OUTPUT_DIR / "Logistic_Regression_Coefficients.csv",
    index=False,
)


# ============================================================
# 18. SAVE SELECTED TRAINED MODEL
# ============================================================

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_model.joblib",
)


# ============================================================
# 19. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 68)
print("FINAL MODEL METRICS")
print("=" * 68)

for key, value in final_metrics.items():

    if isinstance(value, (float, np.floating)):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")


print("\nConfusion matrix:\n", cm)

print("\nGenerated files:")

for output_file in sorted(OUTPUT_DIR.iterdir()):

    if output_file.is_file():

        print(" -", output_file.name)


print("\nMLflow tracking directory:")
print(MLFLOW_TRACKING_DIR)

print("\nMachine learning pipeline completed successfully.")


# ============================================================
# CARDIOVASCULAR RISK FACTORS AND MORTALITY ANALYTICS
# ML PIPELINE + MLFLOW + DATA QUALITY VALIDATION
# ============================================================

from pathlib import Path
import warnings

import joblib
import mlflow
import mlflow.sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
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

MIN_DATASET_ROWS = 50

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "HEART_FEATURES.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "MORTALITY"

CANDIDATE_FEATURES = [
    "AGEATSTART",
    "SEX",
    "HEIGHT",
    "WEIGHT",
    "MRW",
    "DIASTOLIC",
    "SYSTOLIC",
    "SMOKING",
    "CHOLESTEROL",
    "BMI",
]

NUMERIC_FEATURES_EXPECTED = [
    "AGEATSTART",
    "HEIGHT",
    "WEIGHT",
    "MRW",
    "DIASTOLIC",
    "SYSTOLIC",
    "SMOKING",
    "CHOLESTEROL",
    "BMI",
]


# ============================================================
# 2. MLFLOW CONFIGURATION - SQLITE BACKEND
# ============================================================

MLFLOW_TRACKING_DIR = OUTPUT_DIR / "mlruns"
MLFLOW_TRACKING_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_DATABASE = OUTPUT_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DATABASE.resolve().as_posix()}"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(
    "Cardiovascular-Mortality-Analytics"
)
REGISTERED_MODEL_NAME = "Cardiovascular-Mortality-Model"

print("MLflow Tracking URI:", mlflow.get_tracking_uri())
print("MLflow Experiment: Cardiovascular-Mortality-Analytics")



# ============================================================
# 3. DATASET LOADING AND DATA QUALITY VALIDATION
# ============================================================

def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load dataset and perform automated data quality validation.

    Checks:
    1. Dataset file existence.
    2. Required column availability.
    3. Missing and invalid mortality labels.
    4. Binary target values.
    5. Minimum dataset size.
    6. Minimum examples per target class.
    7. Predictor columns with no usable values.
    8. Numeric predictor conversion.
    """

    print("\n" + "=" * 68)
    print("DATA QUALITY VALIDATION")
    print("=" * 68)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    data = pd.read_csv(path)

    original_rows = len(data)

    data.columns = (
        data.columns.astype(str).str.strip().str.upper()
    )

    print("\nDataset loaded successfully.")
    print("Original records:", original_rows)
    print("Original columns:", len(data.columns))

    # --------------------------------------------------------
    # CHECK 1: REQUIRED COLUMNS
    # --------------------------------------------------------

    required_columns = [TARGET] + CANDIDATE_FEATURES

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"DATA QUALITY FAILED: Missing required columns: "
            f"{missing_columns}"
        )

    print("\n[PASS] All required columns are present.")

    # --------------------------------------------------------
    # CHECK 2: DATASET SIZE
    # --------------------------------------------------------

    if original_rows < MIN_DATASET_ROWS:
        raise ValueError(
            f"DATA QUALITY FAILED: Dataset has only "
            f"{original_rows} rows. Minimum required: "
            f"{MIN_DATASET_ROWS}."
        )

    print(
        f"[PASS] Dataset size: {original_rows} records."
    )

    # --------------------------------------------------------
    # CHECK 3: MISSING AND INVALID TARGET VALUES
    # --------------------------------------------------------

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce"
    )

    missing_targets = int(data[TARGET].isna().sum())

    if missing_targets > 0:
        raise ValueError(
            f"DATA QUALITY FAILED: {missing_targets} "
            f"missing or invalid {TARGET} values found."
        )

    print("[PASS] No missing or invalid mortality labels.")

    # --------------------------------------------------------
    # CHECK 4: VALID BINARY TARGET
    # --------------------------------------------------------

    unique_values = set(data[TARGET].unique())

    if not unique_values.issubset({0, 1}):
        raise ValueError(
            f"DATA QUALITY FAILED: {TARGET} must contain "
            f"only 0 and 1. Found: {unique_values}"
        )

    if len(unique_values) != 2:
        raise ValueError(
            f"DATA QUALITY FAILED: Both mortality classes "
            f"are required. Found: {unique_values}"
        )

    print("[PASS] Mortality target contains valid binary values.")

    # --------------------------------------------------------
    # CHECK 5: CLASS DISTRIBUTION
    # --------------------------------------------------------

    class_counts = data[TARGET].value_counts()

    alive_count = int(class_counts.get(0, 0))
    dead_count = int(class_counts.get(1, 0))

    print("\nTarget class distribution:")
    print("Alive (0):", alive_count)
    print("Dead (1):", dead_count)

    if min(alive_count, dead_count) < N_SPLITS:
        raise ValueError(
            f"DATA QUALITY FAILED: Each target class must "
            f"have at least {N_SPLITS} records for "
            f"{N_SPLITS}-fold stratified cross-validation."
        )

    print(
        f"[PASS] Both classes have at least {N_SPLITS} records."
    )

    # --------------------------------------------------------
    # CHECK 6: NUMERIC PREDICTOR VALIDATION
    # --------------------------------------------------------

    for column in NUMERIC_FEATURES_EXPECTED:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        # Infinite values are treated as missing values.
        data[column] = data[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

        if data[column].isna().all():
            raise ValueError(
                f"DATA QUALITY FAILED: Predictor '{column}' "
                "contains no usable numeric values."
            )

    print(
        "[PASS] All numeric predictors contain usable values."
    )

    # --------------------------------------------------------
    # CHECK 7: CATEGORICAL PREDICTOR VALIDATION
    # --------------------------------------------------------

    for column in ["SEX"]:

        if data[column].isna().all():
            raise ValueError(
                f"DATA QUALITY FAILED: Predictor '{column}' "
                "contains no usable values."
            )

    print(
        "[PASS] Categorical predictors contain usable values."
    )

    # --------------------------------------------------------
    # CHECK 8: DUPLICATE RECORDS
    # --------------------------------------------------------

    duplicate_count = int(data.duplicated().sum())

    print(
        f"[INFO] Duplicate records detected: {duplicate_count}"
    )

    print("\nDATA QUALITY VALIDATION PASSED")

    return data


df = load_dataset(DATA_PATH)


# ============================================================
# 4. SAVE DATA QUALITY VALIDATION REPORT
# ============================================================

validation_report = pd.DataFrame([
    {
        "Check": "Dataset File Exists",
        "Status": "PASS",
    },
    {
        "Check": "Required Columns",
        "Status": "PASS",
    },
    {
        "Check": "Minimum Dataset Size",
        "Status": "PASS",
    },
    {
        "Check": "Missing Mortality Targets",
        "Status": "PASS",
    },
    {
        "Check": "Binary Target Values",
        "Status": "PASS",
    },
    {
        "Check": "Minimum Class Distribution",
        "Status": "PASS",
    },
    {
        "Check": "Numeric Predictor Validation",
        "Status": "PASS",
    },
    {
        "Check": "Categorical Predictor Validation",
        "Status": "PASS",
    },
])

validation_report.to_csv(
    OUTPUT_DIR / "Data_Validation_Report.csv",
    index=False,
)

print("\nData validation report saved.")


# ============================================================
# 5. DATASET INFORMATION
# ============================================================

print("\n" + "=" * 68)
print("CARDIOVASCULAR MORTALITY - MACHINE LEARNING PIPELINE")
print("=" * 68)

print("Dataset shape:", df.shape)

print(
    "Target distribution:\n",
    df[TARGET].value_counts().sort_index()
)


# ============================================================
# 6. SELECT SAFE PREDICTORS
# ============================================================

# Exclude STATUS, DEATHCAUSE, AGEATDEATH, SURVIVAL_AGE
# and engineered risk flags/scores to avoid data leakage.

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
# 7. STRATIFIED TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ============================================================
# 8. PREPROCESSING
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
                drop="first",
            ),
        ),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


# ============================================================
# 9. FOUR MACHINE LEARNING MODELS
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
# 10. FIVE-FOLD STRATIFIED CROSS-VALIDATION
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
print("5-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 68)

for name, estimator in models.items():

    print("\nCross-validating:", name)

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
# 11. TRAIN MODELS AND EVALUATE ON TEST DATA
# ============================================================

test_rows = []
trained_models = {}
predictions = {}

print("\n" + "=" * 68)
print("HELD-OUT TEST SET EVALUATION")
print("=" * 68)

for name, estimator in models.items():

    print("\nTraining:", name)

    pipeline = create_model_pipeline(estimator)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Test metrics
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

    # Cross-validation metrics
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
    # 12. MLFLOW EXPERIMENT TRACKING
    # ========================================================

    with mlflow.start_run(run_name=name):

        mlflow.set_tags({
            "project": "Cardiovascular Risk Factors and Mortality Analytics",
            "model_name": name,
            "evaluation": "5-fold stratified CV and held-out test set",
            "target": TARGET,
        })

        model_parameters = {
            key: str(value)
            for key, value in estimator.get_params().items()
        }

        mlflow.log_params(model_parameters)

        mlflow.log_params({
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": N_SPLITS,
            "selected_features": ", ".join(CANDIDATE_FEATURES),
        })

        mlflow.log_metrics(cv_metrics)
        mlflow.log_metrics(test_metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        print(
            "MLflow run logged successfully:",
            name
        )

    # Save evaluation results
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
# 13. MODEL COMPARISON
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
# 14. SELECT FINAL MODEL USING CV RANKING
# ============================================================

best_model_name = cv_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

y_pred, y_prob = predictions[best_model_name]

# ============================================================
# REGISTER SELECTED MODEL IN MLFLOW MODEL REGISTRY
# ============================================================

with mlflow.start_run(
    run_name=f"Register-{best_model_name}"
):

    mlflow.set_tags({
        "project": "Cardiovascular Risk Analytics",
        "registered_model": REGISTERED_MODEL_NAME,
        "selected_algorithm": best_model_name,
    })

    mlflow.log_metrics({
        "test_accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "test_recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "test_f1": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "test_roc_auc": float(
            roc_auc_score(y_test, y_prob)
        ),
    })

    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="registered_model",
        registered_model_name=REGISTERED_MODEL_NAME,
    )

print(
    "Model registered successfully:",
    REGISTERED_MODEL_NAME
)

print(
    "\nSelected model based on CV Recall, F1 and ROC-AUC:",
    best_model_name
)

print(
    "\nMLflow logged one experiment run for each of the "
    "four candidate models."
)


# ============================================================
# 15. SAVE FINAL MODEL METRICS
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
# 16. SAVE FINAL MODEL PREDICTIONS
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
# 17. SAVE CONFUSION MATRIX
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
# 18. SAVE ROC CURVE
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
# 19. LOGISTIC REGRESSION COEFFICIENTS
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
# 20. SAVE SELECTED TRAINED MODEL
# ============================================================

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_model.joblib",
)


# ============================================================
# 21. PRINT FINAL SUMMARY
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

print("\nDATA QUALITY VALIDATION: PASSED")
print("MACHINE LEARNING PIPELINE COMPLETED SUCCESSFULLY.")

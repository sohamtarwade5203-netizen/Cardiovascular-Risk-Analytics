

# ==========================================================
# CARDIOVASCULAR RISK FACTORS AND MORTALITY ANALYTICS
# Training and Testing of Four Machine Learning Models
# ==========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ----------------------------------------------------------
# 1. LOAD DATASET FROM SAS WORK LIBRARY
# ----------------------------------------------------------

df = SAS.sd2df("WORK.HEART_FEATURES_CSV")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Standardize column names
df.columns = df.columns.str.upper()

print("\nAvailable columns:")
print(df.columns.tolist())

# ----------------------------------------------------------
# 2. DEFINE TARGET VARIABLE
# ----------------------------------------------------------

target = "MORTALITY"

if target not in df.columns:
    raise ValueError("MORTALITY column not found in dataset!")

df[target] = pd.to_numeric(df[target], errors="coerce")

# Remove records where target is missing
df = df.dropna(subset=[target]).copy()

# ----------------------------------------------------------
# 3. SELECT SAFE PREDICTOR VARIABLES
# ----------------------------------------------------------

# Use original health-related variables and BMI.
# Exclude outcome-related and derived risk variables
# to reduce the possibility of target leakage.

candidate_features = [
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

features = [col for col in candidate_features if col in df.columns]

if len(features) == 0:
    raise ValueError("No selected predictor columns were found!")

print("\nSelected predictors:")
print(features)

X = df[features].copy()
y = df[target].astype(int)

# Verify binary target
if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Mortality must contain only 0 and 1.")

print("\nTarget distribution:")
print(y.value_counts())

# ----------------------------------------------------------
# 4. IDENTIFY NUMERICAL AND CATEGORICAL VARIABLES
# ----------------------------------------------------------

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("Categorical features:", categorical_features)

# ----------------------------------------------------------
# 5. TRAIN-TEST SPLIT (80:20)
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ----------------------------------------------------------
# 6. DATA PREPROCESSING
# ----------------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ----------------------------------------------------------
# 7. DEFINE FOUR MACHINE LEARNING MODELS
# ----------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}

# ----------------------------------------------------------
# 8. TRAIN AND TEST ALL FOUR MODELS
# ----------------------------------------------------------

results = []
trained_models = {}
predictions = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    # Create complete preprocessing + model pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    y_pred = pipeline.predict(X_test)

    # Predicted probability for Dead class
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc
    })

    trained_models[name] = pipeline
    predictions[name] = {
        "actual": y_test,
        "predicted": y_pred,
        "probability": y_prob
    }

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Alive", "Dead"],
        zero_division=0
    ))

# ----------------------------------------------------------
# 9. COMPARE ALL FOUR MODELS
# ----------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["Recall", "F1_Score", "ROC_AUC"],
    ascending=False
).reset_index(drop=True)

print("\n\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# ----------------------------------------------------------
# 10. IDENTIFY THE BEST MODEL
# ----------------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\n" + "=" * 60)
print("BEST MODEL BASED ON RECALL, F1-SCORE AND ROC-AUC")
print("=" * 60)

print("Selected Model:", best_model_name)
print(results_df.iloc[0].to_string())

print("\nModel training and testing completed successfully!")

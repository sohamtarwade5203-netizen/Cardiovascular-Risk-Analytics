
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score


def test_dataset_exists_and_has_required_columns():
    df = pd.read_csv("data/HEART_FEATURES.csv")

    required_columns = [
        "MORTALITY",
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

    df.columns = df.columns.str.upper()

    for column in required_columns:
        assert column in df.columns


def test_target_contains_two_classes():
    df = pd.read_csv("data/HEART_FEATURES.csv")
    df.columns = df.columns.str.upper()

    y = pd.to_numeric(df["MORTALITY"], errors="coerce").dropna()

    assert set(y.unique()) == {0, 1}


def test_train_test_split_preserves_data():
    df = pd.read_csv("data/HEART_FEATURES.csv")
    df.columns = df.columns.str.upper()

    df["MORTALITY"] = pd.to_numeric(
        df["MORTALITY"], errors="coerce"
    )
    df = df.dropna(subset=["MORTALITY"])

    X = df[
        [
            "AGEATSTART", "SEX", "HEIGHT", "WEIGHT",
            "MRW", "DIASTOLIC", "SYSTOLIC",
            "SMOKING", "CHOLESTEROL", "BMI"
        ]
    ]

    y = df["MORTALITY"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    assert len(X_train) + len(X_test) == len(df)
    assert len(X_train) > len(X_test)


def test_metrics_are_valid():
    actual = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 1, 1])

    accuracy = accuracy_score(actual, predicted)
    recall = recall_score(actual, predicted)
    f1 = f1_score(actual, predicted)

    assert 0 <= accuracy <= 1
    assert 0 <= recall <= 1
    assert 0 <= f1 <= 1



import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "HEART_FEATURES.csv"


def load_test_data():
    assert DATA_PATH.exists(), "HEART_FEATURES.csv not found"

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.upper()
    return df


def test_dataset_has_required_columns():
    df = load_test_data()

    required_columns = [
        "MORTALITY", "AGEATSTART", "SEX", "HEIGHT",
        "WEIGHT", "MRW", "DIASTOLIC", "SYSTOLIC",
        "SMOKING", "CHOLESTEROL", "BMI"
    ]

    assert all(column in df.columns for column in required_columns)


def test_mortality_has_two_classes():
    df = load_test_data()

    y = pd.to_numeric(df["MORTALITY"], errors="coerce").dropna()

    assert set(y.unique()) == {0, 1}


def test_dataset_has_expected_records():
    df = load_test_data()

    assert len(df) > 0
    assert len(df.columns) >= 11


def test_train_test_split():
    df = load_test_data()

    df["MORTALITY"] = pd.to_numeric(
        df["MORTALITY"], errors="coerce"
    )
    df = df.dropna(subset=["MORTALITY"])

    X = df[[
        "AGEATSTART", "SEX", "HEIGHT", "WEIGHT", "MRW",
        "DIASTOLIC", "SYSTOLIC", "SMOKING",
        "CHOLESTEROL", "BMI"
    ]]
    y = df["MORTALITY"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    assert len(X_train) + len(X_test) == len(df)
    assert len(X_train) > len(X_test)


def test_metrics_are_valid():
    actual = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 1, 1])

    assert 0 <= accuracy_score(actual, predicted) <= 1
    assert 0 <= recall_score(actual, predicted) <= 1
    assert 0 <= f1_score(actual, predicted) <= 1

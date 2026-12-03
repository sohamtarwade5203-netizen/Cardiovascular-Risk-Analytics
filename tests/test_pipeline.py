
import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score

from Python.data_validation import validate_dataset, load_dataset


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "HEART_FEATURES.csv"
)


def create_valid_dataset(rows=100):
    """Create synthetic data for validation unit tests."""

    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "MORTALITY": [0, 1] * (rows // 2),
        "AGEATSTART": rng.integers(30, 80, rows),
        "SEX": ["Male", "Female"] * (rows // 2),
        "HEIGHT": rng.normal(170, 10, rows),
        "WEIGHT": rng.normal(70, 12, rows),
        "MRW": rng.normal(100, 15, rows),
        "DIASTOLIC": rng.integers(60, 100, rows),
        "SYSTOLIC": rng.integers(100, 180, rows),
        "SMOKING": rng.integers(0, 2, rows),
        "CHOLESTEROL": rng.integers(150, 280, rows),
        "BMI": rng.normal(25, 4, rows),
    })


def load_test_data():
    assert DATA_PATH.exists(), "HEART_FEATURES.csv not found"
    return load_dataset(DATA_PATH)


# ------------------------------------------------------------
# EXISTING DATASET TESTS
# ------------------------------------------------------------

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

    assert set(df["MORTALITY"].unique()) == {0, 1}


def test_dataset_has_expected_records():
    df = load_test_data()

    assert len(df) >= 50
    assert len(df.columns) >= 11


def test_train_test_split():
    df = load_test_data()

    X = df[[
        "AGEATSTART", "SEX", "HEIGHT", "WEIGHT", "MRW",
        "DIASTOLIC", "SYSTOLIC", "SMOKING",
        "CHOLESTEROL", "BMI"
    ]]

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

    assert 0 <= accuracy_score(actual, predicted) <= 1
    assert 0 <= recall_score(actual, predicted) <= 1
    assert 0 <= f1_score(actual, predicted) <= 1


# ------------------------------------------------------------
# NEW DATA VALIDATION UNIT TESTS
# ------------------------------------------------------------

def test_valid_dataset_passes_validation():
    df = create_valid_dataset()

    validated = validate_dataset(df)

    assert len(validated) == 100
    assert set(validated["MORTALITY"].unique()) == {0, 1}


def test_missing_required_column_fails():
    df = create_valid_dataset()
    df = df.drop(columns=["BMI"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(df)


def test_missing_mortality_target_fails():
    df = create_valid_dataset()
    df.loc[0, "MORTALITY"] = np.nan

    with pytest.raises(ValueError, match="missing or invalid"):
        validate_dataset(df)


def test_invalid_mortality_value_fails():
    df = create_valid_dataset()
    df.loc[0, "MORTALITY"] = 2

    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_dataset(df)


def test_single_mortality_class_fails():
    df = create_valid_dataset()
    df["MORTALITY"] = 0

    with pytest.raises(ValueError, match="Both mortality classes"):
        validate_dataset(df)


def test_small_dataset_fails():
    df = create_valid_dataset(rows=20)

    with pytest.raises(ValueError, match="at least 50"):
        validate_dataset(df)


def test_numeric_predictor_without_values_fails():
    df = create_valid_dataset()
    df["BMI"] = np.nan

    with pytest.raises(ValueError, match="no usable numeric values"):
        validate_dataset(df)


def test_missing_predictor_values_are_allowed():
    df = create_valid_dataset()
    df.loc[0, "SMOKING"] = np.nan

    validated = validate_dataset(df)

    assert validated["SMOKING"].isna().sum() == 1


def test_invalid_numeric_predictor_values_are_coerced():
    df = create_valid_dataset()
    df.loc[0, "BMI"] = "invalid"

    validated = validate_dataset(df)

    assert pd.isna(validated.loc[0, "BMI"])


def test_missing_categorical_predictor_fails():
    df = create_valid_dataset()
    df["SEX"] = np.nan

    with pytest.raises(ValueError, match="no usable values"):
        validate_dataset(df)


def test_missing_dataset_file_fails():
    missing_path = DATA_PATH.parent / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        load_dataset(missing_path)

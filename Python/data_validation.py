
from pathlib import Path

import numpy as np
import pandas as pd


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

NUMERIC_FEATURES = [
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


def validate_dataset(
    data: pd.DataFrame,
    min_rows: int = 50,
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Validate cardiovascular dataset before model training.

    Returns the validated DataFrame.
    Raises ValueError when a mandatory quality check fails.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    data = data.copy()

    data.columns = (
        data.columns.astype(str).str.strip().str.upper()
    )

    # Check required columns
    required_columns = [TARGET] + CANDIDATE_FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check minimum dataset size
    if len(data) < min_rows:
        raise ValueError(
            f"Dataset must contain at least {min_rows} records."
        )

    # Validate mortality target
    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce",
    )

    if data[TARGET].isna().any():
        raise ValueError(
            "Mortality target contains missing or invalid values."
        )

    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Mortality target must contain only 0 and 1."
        )

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "Both mortality classes (0 and 1) are required."
        )

    class_counts = data[TARGET].value_counts()

    if class_counts.min() < n_splits:
        raise ValueError(
            f"Each mortality class must contain at least "
            f"{n_splits} records."
        )

    # Validate numeric predictors
    for col in NUMERIC_FEATURES:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

        data[col] = data[col].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        if data[col].isna().all():
            raise ValueError(
                f"Predictor '{col}' contains no usable numeric values."
            )

    # Validate categorical predictors
    if data["SEX"].isna().all():
        raise ValueError(
            "Predictor 'SEX' contains no usable values."
        )

    return data


def load_dataset(
    path: Path,
    min_rows: int = 50,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Load a CSV file and validate its contents."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    data = pd.read_csv(path)

    return validate_dataset(
        data,
        min_rows=min_rows,
        n_splits=n_splits,
    )


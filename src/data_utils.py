import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CANONICAL_DATASET_PATH,
    EXPECTED_COVTYPE_COLUMNS,
    RANDOM_STATE,
    TEST_SIZE,
)


def validate_covtype_schema(df):
    missing_columns = [
        column_name
        for column_name in EXPECTED_COVTYPE_COLUMNS
        if column_name not in df.columns
    ]
    unexpected_columns = [
        column_name
        for column_name in df.columns
        if column_name not in EXPECTED_COVTYPE_COLUMNS
    ]

    if missing_columns or unexpected_columns:
        raise ValueError(
            "The canonical dataset schema does not match the expected Forest "
            f"CoverType columns. Missing columns: {missing_columns}. "
            f"Unexpected columns: {unexpected_columns}."
        )


def load_covtype_data():
    csv_path = CANONICAL_DATASET_PATH

    if not csv_path.exists():
        raise FileNotFoundError(
            "The canonical dataset file is missing. Expected it at "
            f"{csv_path}."
        )

    print(f"Loading dataset from canonical file: {csv_path}")
    df = pd.read_csv(csv_path)

    validate_covtype_schema(df)

    X = df.drop(columns=["Cover_Type"])
    y = df["Cover_Type"]
    return X, y


def make_train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=None,
):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]

TARGET_COLUMN = "income"


NUMERIC_FEATURES = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]


CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def load_data(
    file_path="test_data.csv"
):

    data = pd.read_csv(
        file_path
    )

    X = data[
        FEATURE_COLUMNS
    ].copy()

    # Convert target:
    #
    # <=50K  -> 0
    # >50K   -> 1
    #
    # The replace() handles the original
    # UCI representation if it contains
    # a trailing period.

    y = (
        data[TARGET_COLUMN]
        .astype(str)
        .str.strip()
        .str.replace(">50K.", ">50K")
        .str.replace("<=50K.", "<=50K")
        .str.replace(".", "", regex=False)
        .eq(">50K")
        .astype(int)
    )

    # Safety check: Adult Income must be binary classification
    unique_classes = sorted(y.unique())

    if unique_classes != [0, 1]:
        raise ValueError(
            f"Expected binary target [0, 1], "
            f"but found {unique_classes}"
        )

    return X, y


def create_preprocessor():

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            ),
        ]
    )

    return preprocessor


def get_train_test_data(
    file_path="test_data.csv"
):

    X, y = load_data(
        file_path
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y,
            random_state=42
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )
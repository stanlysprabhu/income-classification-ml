from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from model.data_preprocessing import (
    create_preprocessor,
    get_train_test_data,
)


MODEL_NAME = "Random Forest"


def train_model(
    X_train,
    y_train
):

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor()
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1
                )
            ),
        ]
    )

    model.fit(
        X_train,
        y_train
    )

    return model


def evaluate_model(
    model,
    X_test,
    y_test
):

    predictions = model.predict(
        X_test
    )

    probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    metrics = {
        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "AUC": roc_auc_score(
            y_test,
            probabilities
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "MCC": matthews_corrcoef(
            y_test,
            predictions
        ),
    }

    return (
        metrics,
        predictions,
        probabilities
    )


def run_model(
    file_path="test_data.csv"
):

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = get_train_test_data(
        file_path
    )

    model = train_model(
        X_train,
        y_train
    )

    (
        metrics,
        predictions,
        probabilities
    ) = evaluate_model(
        model,
        X_test,
        y_test
    )

    return {
        "name": MODEL_NAME,
        "model": model,
        "metrics": metrics,
        "predictions": predictions,
        "probabilities": probabilities,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


if __name__ == "__main__":

    result = run_model()

    print("\n" + "=" * 60)
    print(MODEL_NAME)
    print("=" * 60)

    for metric, value in (
        result["metrics"].items()
    ):
        print(
            f"{metric}: {value:.4f}"
        )
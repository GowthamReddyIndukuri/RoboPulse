
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
MODEL_DIR = ROOT_DIR / "ml" / "saved_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    columns_to_drop = [
        "UDI",
        "Product ID",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ]

    X = df.drop(columns=columns_to_drop)
    y = df["Machine failure"]

    return X, y


def build_preprocessor(X):
    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )


def evaluate_model(name, model, X_test, y_test, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "model": name,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
    }


def choose_threshold(y_validation, probabilities):
    best_threshold = 0.50
    best_f1 = -1.0

    threshold_results = []

    for threshold in np.arange(0.10, 0.81, 0.01):
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_validation, predictions, zero_division=0
        )
        recall = recall_score(
            y_validation, predictions, zero_division=0
        )
        f1 = f1_score(
            y_validation, predictions, zero_division=0
        )

        threshold_results.append({
            "threshold": round(float(threshold), 2),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        })

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, threshold_results


def main():
    print("\n========== ROBOPULSE MODEL TRAINING ==========\n")

    X, y = load_dataset()

    print(f"Total records: {len(X)}")
    print(f"Input features: {len(X.columns)}")
    print(f"Normal records: {(y == 0).sum()}")
    print(f"Failure records: {(y == 1).sum()}")

    # First reserve 20% for final testing.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Split remaining 80% into training and validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val,
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Test records: {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }

    all_results = []
    trained_models = []

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)

        validation_probabilities = pipeline.predict_proba(X_val)[:, 1]

        best_threshold, threshold_results = choose_threshold(
            y_val, validation_probabilities
        )

        print(f"Selected validation threshold: {best_threshold:.2f}")

        test_metrics = evaluate_model(
            name, pipeline, X_test, y_test, best_threshold
        )

        print(f"Test accuracy:  {test_metrics['accuracy']:.4f}")
        print(f"Test precision: {test_metrics['precision']:.4f}")
        print(f"Test recall:    {test_metrics['recall']:.4f}")
        print(f"Test F1 score:  {test_metrics['f1_score']:.4f}")
        print(f"Test ROC-AUC:   {test_metrics['roc_auc']:.4f}")
        print(f"Test AP:        {test_metrics['average_precision']:.4f}")
        print(f"Confusion matrix: {test_metrics['confusion_matrix']}")

        all_results.append({
            "model": name,
            "selected_threshold": best_threshold,
            "validation_threshold_results": threshold_results,
            "test_metrics": test_metrics,
        })

        trained_models.append((test_metrics, pipeline, best_threshold))

    # Select using validation-derived F1 thresholds.
    # Test metrics are reported for comparison, not used for tuning.
    best_result = max(
        trained_models,
        key=lambda item: item[2]  # placeholder replaced below
    )

    # Choose the model using its best validation F1.
    best_model_name = max(
        all_results,
        key=lambda result: max(
            item["f1_score"]
            for item in result["validation_threshold_results"]
        ),
    )["model"]

    best_metrics, best_model, best_threshold = next(
        item for item in trained_models
        if item[0]["model"] == best_model_name
    )

    joblib.dump(
        {
            "model": best_model,
            "threshold": best_threshold,
        },
        MODEL_DIR / "best_model.joblib",
    )

    with open(MODEL_DIR / "metrics.json", "w") as file:
        json.dump(
            {
                "best_model": best_metrics,
                "all_models": all_results,
            },
            file,
            indent=4,
        )

    print("\n========== TRAINING COMPLETE ==========")
    print(f"Selected model: {best_model_name}")
    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Final test recall: {best_metrics['recall']:.4f}")
    print(f"Final test F1 score: {best_metrics['f1_score']:.4f}")
    print(f"\nSaved model: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved metrics: {MODEL_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()

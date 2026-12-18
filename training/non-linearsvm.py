
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

FEATURE_DIR = BASE_DIR / "data" / "features"
MODEL_DIR = BASE_DIR / "models" / "svm_classifier"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Load feature datasets
    train_df = pd.read_csv(
        FEATURE_DIR / "train_features.csv"
    )

    validation_df = pd.read_csv(
        FEATURE_DIR / "validation_features.csv"
    )

    # Select embedding columns
    feature_columns = [
        col for col in train_df.columns
        if col.startswith("feature_")
    ]

    X_train = train_df[feature_columns].values
    y_train = train_df["class"].values

    X_validation = validation_df[feature_columns].values
    y_validation = validation_df["class"].values

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    # Hyperparameter combinations
    c_values = [0.1, 1, 10, 100]
    gamma_values = ["scale", 0.001, 0.01, 0.1]

    best_model = None
    best_c = None
    best_gamma = None
    best_f1 = -1

    # Hyperparameter tuning
    for c in c_values:

        for gamma in gamma_values:

            print(
                f"\nTraining RBF SVM | C={c} | Gamma={gamma}"
            )

            model = Pipeline([
                ("scaler", StandardScaler()),

                ("svm", SVC(
                    kernel="rbf",
                    C=c,
                    gamma=gamma,
                    random_state=42,
                    cache_size=2000
                ))
            ])

            # Train
            model.fit(X_train, y_train)

            # Validate
            predictions = model.predict(X_validation)

            accuracy = accuracy_score(
                y_validation, predictions
            )

            f1 = f1_score(
                y_validation,
                predictions,
                pos_label=1,
                zero_division=0
            )

            print("Accuracy:", round(accuracy, 4))
            print("Abusive-class F1:", round(f1, 4))

            if f1 > best_f1:

                best_f1 = f1
                best_c = c
                best_gamma = gamma
                best_model = model

    # Best model
    print("\n--- BEST MODEL ---")

    print("Best C:", best_c)
    print("Best Gamma:", best_gamma)
    print("Validation F1:", round(best_f1, 4))

    # Detailed validation evaluation
    validation_predictions = best_model.predict(
        X_validation
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_validation,
            validation_predictions,
            target_names=["Not abusive", "Abusive"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_validation,
            validation_predictions
        )
    )

    # Combine training and validation data
    X_combined = pd.concat(
        [
            train_df[feature_columns],
            validation_df[feature_columns]
        ],
        ignore_index=True
    ).values

    y_combined = pd.concat(
        [
            train_df["class"],
            validation_df["class"]
        ],
        ignore_index=True
    ).values

    # Retrain final model
    best_model.fit(X_combined, y_combined)

    # Save model
    model_path = MODEL_DIR / "deberta_rbf_svm_nonlinear.joblib"

    joblib.dump(
        {
            "model": best_model,
            "feature_columns": feature_columns,
            "best_c": best_c,
            "best_gamma": best_gamma
        },
        model_path
    )

    print("\nFinal model saved:", model_path)


if __name__ == "__main__":
    main()

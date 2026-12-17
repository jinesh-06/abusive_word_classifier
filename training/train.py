
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report,confusion_matrix,accuracy_score,f1_score)

BASE_DIR = Path(__file__).resolve().parents[1]

FEATURE_DIR = BASE_DIR / "data" / "features"
MODEL_DIR = BASE_DIR / "models" / "svm_classifier"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    train_df = pd.read_csv(FEATURE_DIR / "train_features.csv")

    validation_df = pd.read_csv(FEATURE_DIR / "validation_features.csv")

    feature_columns = [col for col in train_df.columns if col.startswith("feature_")]

    X_train = train_df[feature_columns].values
    y_train = train_df["class"].values

    X_validation = validation_df[feature_columns].values
    y_validation = validation_df["class"].values

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    # Try different regularization strengths
    c_values = [0.01, 0.1, 1, 10]

    best_model = None
    best_c = None
    best_f1 = -1

    for c in c_values:

        print(f"\nTraining Linear SVM with C:{c}")
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", LinearSVC(
                C=c,
                max_iter=10000,
                random_state=42,
                dual="auto"
            ))
        ])

        # Train using training data only
        model.fit(X_train, y_train)
        # Validate
        predictions = model.predict(X_validation)
        accuracy = accuracy_score(
            y_validation, predictions
)

        f1 = f1_score(
            y_validation, predictions,
            pos_label=1
        )

        print("Accuracy:", round(accuracy, 4))
        print("Abusive-class F1:", round(f1, 4))

        if f1 > best_f1:
            best_f1 = f1
            best_c = c
            best_model = model

    print("\n--- BEST MODEL ---")
    print("Best C:", best_c)
    print("Validation F1:", round(best_f1, 4))

    # Detailed validation evaluation
    validation_predictions = best_model.predict(X_validation)

    print("\nClassification Report:")
    print(classification_report(y_validation,validation_predictions,target_names=["Not abusive", "Abusive"],zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_validation,validation_predictions))

    X_combined = pd.concat(
        [train_df[feature_columns],validation_df[feature_columns]],ignore_index=True ).values

    y_combined = pd.concat(
        [train_df["class"],validation_df["class"]],ignore_index=True).values

    best_model.fit(X_combined, y_combined)

    # Save model and feature column order
    model_path = MODEL_DIR / "deberta_svm.joblib"

    joblib.dump(
        {
            "model": best_model,
            "feature_columns": feature_columns,
            "best_c": best_c
        },
        model_path
    )
    print("\nFinal model saved:", model_path)
if __name__ == "__main__":
    main()

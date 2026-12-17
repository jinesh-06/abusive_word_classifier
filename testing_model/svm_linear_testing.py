import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parents[1]


def main():
    saved_bundel=joblib.load(BASE_DIR /"models"/"svm_classifier"/"deberta_svm.joblib")
    model=saved_bundel["model"]
    test_df = pd.read_csv(BASE_DIR /"data"/"features"/"test_features.csv")

    predictions = model.predict(test_df.drop(columns=["class"]))
    actual = test_df["class"]

    print("="*40,"test results","="*40)
    print("Accuracy:", accuracy_score(actual, predictions))
    print("F1 Score:", f1_score(actual, predictions, average='weighted'))
    print("Classification Report:")
    print(classification_report(actual, predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(actual, predictions))

if __name__ == "__main__":
    main()
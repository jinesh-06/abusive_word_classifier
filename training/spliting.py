
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "raw" / "abused_word_classification.csv"
OUTPUT_DIR = BASE_DIR / "data" / "splits"

RANDOM_STATE = 42


def main():
    df = pd.read_csv(DATA_FILE)

    df = df[["text", "class"]]

    train_df, temp_df = train_test_split(df,test_size=0.30,random_state=RANDOM_STATE,stratify=df["class"])

    validation_df, test_df = train_test_split(temp_df,test_size=0.50,random_state=RANDOM_STATE,stratify=temp_df["class"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)


    print("\n--- DATASET SPLIT REPORT ---")

    for name, dataset in [
        ("Training", train_df),
        ("Validation", validation_df),
        ("Test", test_df)
    ]:
        print(f"\n{name} Dataset")
        print("Total samples:", len(dataset))
    print("All datasets saved successfully!")
if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
from features.preprocess import clean_text

DATA = Path("data/processed/emails.csv")
MODEL = Path("model/model.pkl")

def main():
    pipe = joblib.load(MODEL)
    df = pd.read_csv(DATA).dropna(subset=["text", "label"])
    X = df["text"].astype(str).map(clean_text).values
    y = df["label"].astype(int).values

    y_pred = pipe.predict(X)

    print("Accuracy :", f"{accuracy_score(y, y_pred):.3f}")
    print("Precision:", f"{precision_score(y, y_pred):.3f}")
    print("Recall   :", f"{recall_score(y, y_pred):.3f}")
    print("F1       :", f"{f1_score(y, y_pred):.3f}")
    print("\nConfusion matrix:\n", confusion_matrix(y, y_pred))
    print("\nDetailed report:\n", classification_report(y, y_pred))

if __name__ == "__main__":
    main()
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model" / "model.pkl"
DATA = ROOT / "data" / "processed" / "emails.csv"

def main():
    pipe = joblib.load(MODEL)
    df = pd.read_csv(DATA)
    X = df["text"].astype(str).values
    y = df["label"].astype(int).values
    y_pred = pipe.predict(X)

    print("Accuracy :", f"{accuracy_score(y, y_pred):.3f}")
    print("Precision:", f"{precision_score(y, y_pred, zero_division=0):.3f}")
    print("Recall   :", f"{recall_score(y, y_pred, zero_division=0):.3f}")
    print("F1       :", f"{f1_score(y, y_pred, zero_division=0):.3f}")
    print("\nConfusion matrix:\n", confusion_matrix(y, y_pred))
    print("\nDetailed report:\n", classification_report(y, y_pred, digits=3))

if __name__ == "__main__":
    main()
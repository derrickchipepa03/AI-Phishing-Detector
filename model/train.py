from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "emails.csv"
MODEL = ROOT / "model" / "model.pkl"

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df

def build_pipeline() -> Pipeline:
    vect = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2)
    clf = LogisticRegression(max_iter=400)
    return Pipeline([("tfidf", vect), ("clf", clf)])

def main():
    print(f"[INFO] Loading {DATA} ...")
    df = load_data(DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].values, df["label"].values, test_size=0.2, random_state=42, stratify=df["label"].values
    )
    pipe = build_pipeline()
    print("[INFO] Training ...")
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    print(f"[INFO] Eval | Acc: {acc:.3f} Prec: {pre:.3f} Rec: {rec:.3f} F1: {f1:.3f}")

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL)
    print(f"[INFO] Saved: {MODEL}")

if __name__ == "__main__":
    main()
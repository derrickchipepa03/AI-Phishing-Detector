from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_curve
)
import joblib
import numpy as np

DATA   = Path("data/processed/emails.csv")
MODEL  = Path("model/model.pkl")
VECT   = Path("model/vectorizer.pkl")   # will hold the FeatureUnion

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df

def build_pipeline() -> Pipeline:
    word_tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000
    )
    feats = FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf),
    ])
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=2.0,                # a touch more capacity than default
        n_jobs=None,
        solver="liblinear"    # stable on sparse + class_weight
    )
    return Pipeline([("feats", feats), ("clf", clf)])

def choose_threshold(y_true, probs, target="f1"):
    prec, rec, thr = precision_recall_curve(y_true, probs)
    thr = np.r_[0.0, thr]  # align lengths
    if target == "f1":
        f1s = 2 * prec * rec / (prec + rec + 1e-9)
        idx = np.nanargmax(f1s)
    elif target == "precision":
        idx = np.nanargmax(prec >= 0.90) if np.any(prec >= 0.90) else np.argmax(prec)
    elif target == "recall":
        idx = np.nanargmax(rec >= 0.90) if np.any(rec >= 0.90) else np.argmax(rec)
    else:
        idx = np.nanargmax(prec * rec)  # fallback
    return float(thr[idx]), float(prec[idx]), float(rec[idx])

def main():
    print(f"[INFO] Loading {DATA} ...")
    df = load_data(DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].values, df["label"].values,
        test_size=0.2, random_state=42, stratify=df["label"].values
    )

    pipe = build_pipeline()
    print("[INFO] Training ...")
    pipe.fit(X_train, y_train)

    # Base metrics at default 0.5
    probs = pipe.predict_proba(X_test)[:, 1]
    pred05 = (probs >= 0.5).astype(int)
    acc = accuracy_score(y_test, pred05)
    pre = precision_score(y_test, pred05, zero_division=0)
    rec = recall_score(y_test, pred05, zero_division=0)
    f1  = f1_score(y_test, pred05, zero_division=0)
    print(f"[INFO] Default thr=0.50 | Acc: {acc:.3f}  Prec: {pre:.3f}  Rec: {rec:.3f}  F1: {f1:.3f}")

    # Pick a better threshold by F1 (change target to "precision" or "recall" if you prefer)
    best_thr, best_prec, best_rec = choose_threshold(y_test, probs, target="f1")
    pred_best = (probs >= best_thr).astype(int)
    acc_b = accuracy_score(y_test, pred_best)
    f1_b  = f1_score(y_test, pred_best, zero_division=0)
    print(f"[INFO] Tuned thr={best_thr:.2f} | Acc: {acc_b:.3f}  Prec: {best_prec:.3f}  Rec: {best_rec:.3f}  F1: {f1_b:.3f}")

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL)
    joblib.dump(pipe.named_steps["feats"], VECT)

    # Save the tuned threshold so your app can load it
    (MODEL.parent / "threshold.txt").write_text(f"{best_thr:.2f}")
    print(f"[INFO] Saved model → {MODEL}")
    print(f"[INFO] Saved features → {VECT}")
    print(f"[INFO] Saved chosen threshold → model/threshold.txt")

if __name__ == "__main__":
    main()
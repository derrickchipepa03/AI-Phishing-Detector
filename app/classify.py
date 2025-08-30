from pathlib import Path
import joblib
from features.preprocess import clean_text

MODEL_PATH = Path("model/model.pkl")

def load_model():
    """Load the saved sklearn Pipeline (TF-IDF + LogisticRegression)."""
    return joblib.load(MODEL_PATH)

def predict_label(pipe, text: str) -> int:
    """Return 1 = phishing, 0 = safe."""
    return int(pipe.predict([clean_text(text)])[0])

def predict_proba(pipe, text: str) -> float:
    """Return probability of phishing (class 1)."""
    proba = pipe.predict_proba([clean_text(text)])[0][1]
    return float(proba)
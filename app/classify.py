from pathlib import Path
import sys

# import features package reliably
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
from features.preprocess import clean_text

MODEL = ROOT / "model" / "model.pkl"

def load_model():
    return joblib.load(MODEL)

def predict_proba(pipe, text: str) -> float:
    proba = pipe.predict_proba([clean_text(text)])[0][1]  # probability of class 1 = phishing
    return float(proba)
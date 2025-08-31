from pathlib import Path
import sys

# make "app" and project root importable whether launched from root or /app
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from classify import load_model, predict_proba
from features.heuristics import heuristic_flags

MODEL_PATH = ROOT / "model" / "model.pkl"

st.set_page_config(page_title="AI Phishing Detector", page_icon="🛡️", layout="wide")
st.title("🛡️ AI Phishing Detector")

try:
    pipe = load_model()
    st.success("Model loaded.")
except Exception as e:
    st.error(f"Model file missing or corrupted at: {MODEL_PATH}\n{e}")
    st.stop()

left, right = st.columns([2, 1])

with left:
    threshold = st.slider("Phishing probability threshold", 0.10, 0.90, 0.50, 0.05)
    text = st.text_area("Paste email text to check:", height=220)

    if st.button("Classify"):
        if not text.strip():
            st.warning("Please paste some text.")
        else:
            p = predict_proba(pipe, text)
            label = 1 if p >= threshold else 0
            verdict = "Phishing" if label == 1 else "Safe"
            st.subheader(f"Result: **{verdict}** (p={p:.2f})")

            flags = heuristic_flags(text)
            if flags:
                st.markdown("**Signals detected:** " + ", ".join(flags))
            else:
                st.caption("No heuristic red flags found.")

with right:
    st.markdown("**How it works**")
    st.write(
        "- TF-IDF + Logistic Regression on a combined phishing/legit dataset.\n"
        "- Adjust threshold to be stricter or more lenient.\n"
        "- Heuristics list common red-flag phrases."
    )
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent))
import streamlit as st
from classify import load_model, predict_proba
from features.heuristics import heuristic_flags

MODEL = Path("model/model.pkl")
THR   = Path("model/threshold.txt")

st.set_page_config(page_title="AI Phishing Detector", page_icon="🛡️", layout="wide")
st.title("🛡️ AI Phishing Detector")

try:
    pipe = load_model()
    st.success("Model loaded.")
except Exception as e:
    st.error(f"Model missing/corrupt at {MODEL}\n{e}")
    st.stop()

default_thr = 0.50
if THR.exists():
    try:
        default_thr = float(THR.read_text().strip())
    except:
        pass

left, right = st.columns([2,1])
with left:
    threshold = st.slider("Sensitivity (lower = more cautious)", 0.10, 0.90, float(default_thr), 0.01)
    text = st.text_area("Paste email text:", height=220)

    if st.button("Classify"):
        if not text.strip():
            st.warning("Please paste some text.")
        else:
            p = predict_proba(pipe, text)
            label = 1 if p >= threshold else 0
            verdict = "Phishing" if label == 1 else "Safe"
            st.subheader(f"Result: **{verdict}**  (p={p:.2f}, thr={threshold:.2f})")

            flags = heuristic_flags(text)
            if flags:
                st.caption("Signals: " + ", ".join(flags))

with right:
    st.markdown("**Model**")
    st.write("TF-IDF (word + char) → Logistic Regression")
    st.markdown("**Tip**")
    st.write("Drag the sensitivity if you prefer fewer false positives (raise) or fewer false negatives (lower).")
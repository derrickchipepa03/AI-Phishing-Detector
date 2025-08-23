📧 AI Phishing Email Detector

🔹 Overview

Phishing is the most common cyberattack method worldwide, often tricking users into revealing sensitive information. This project is a lightweight web app that detects whether an email is Phishing or Legitimate using NLP and machine learning.

Users paste an email into the app → the system outputs:
	•	Prediction: Phishing / Legitimate
	•	Confidence score
	•	Highlighted “red flags” (e.g., suspicious URLs, urgent language)

⸻

🔹 System Architecture

The system follows a simple ML pipeline:
1.	User pastes email in the UI (Streamlit/Flask).
	2.	Email is preprocessed (clean text, tokenize, extract URLs).
	3.	Features extracted via TF-IDF vectorizer + heuristics.
	4.	Logistic Regression model predicts Phishing / Legit.
	5.	Confidence + flagged signals are returned to the user.
	6.	Predictions are logged for analysis (CSV/SQLite).

⸻

🔹 Tech Stack
	•	Python (scikit-learn, pandas, numpy)
	•	NLP: TF-IDF, NLTK
	•	App: Streamlit (simple web UI)
	•	Storage: CSV/SQLite for logs
	•	Visualization: matplotlib/plotly (for metrics & logs)

⸻

🔹 Dataset
	•	Public phishing vs ham datasets from Kaggle.
	•	Train/validation/test split: 70/15/15.
	•	Preprocessing: remove HTML tags, lowercase, tokenize, remove stopwords.

⸻

🔹 Model & Evaluation
	•	Baseline: TF-IDF + Logistic Regression.
	•	Metrics:
	•	Accuracy: XX%
	•	Precision (Phishing): XX%
	•	Recall (Phishing): XX%
	•	F1 Score: XX
	•	Confusion matrix:
    🔹 Features
	•	✅ Paste or upload email text
	•	✅ Classify as Phishing / Legit with confidence
	•	✅ Highlight risky signals (URLs, urgent tone, suspicious domains)
	•	✅ Log predictions with timestamp & confidence
	•	✅ “About” page showing metrics & model info
🔹 Setup & Run

1. Clone Repo
git clone https://github.com/username/phishing-detector.git
cd phishing-detector
2. Create Virtual Environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
3. Install Requirements
pip install -r requirements.txt
4. Run App
streamlit run app/main.py
🔹 Security & Privacy Notes
	•	Email text is not stored permanently (only optional logs with hash + confidence).
	•	Input sanitization prevents injection/XSS attacks.
	•	Tool is for educational/demo purposes only, not a replacement for enterprise security systems.

⸻

🔹 Limitations & Future Work
	•	Only trained on English text.
	•	Limited against advanced phishing (image-based, obfuscation).
	•	Future improvements:
	•	Support for .eml files
	•	Chrome extension integration
	•	Deep learning models for improved accuracy

⸻

🔹 Demo

🚀 Live Demo Link (Streamlit Cloud)
🎥 GIF Demo:
🔹 What I Learned
	•	Designing end-to-end ML systems (data → model → deployment).
	•	Evaluating models with precision/recall trade-offs.
	•	Building explainable AI features (highlighting risky tokens).
	•	Deploying secure, user-friendly ML apps.

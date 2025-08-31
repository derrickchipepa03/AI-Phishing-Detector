# 🛡️ AI Phishing Detector

A lightweight machine learning project that detects whether an email is **Phishing** or **Safe**.  
Built with **Python, scikit-learn, and Streamlit** in one week.

---

## 🔑 Highlights
- Trained on a Kaggle dataset of phishing & legitimate emails.  
- **TF-IDF + Logistic Regression** text classification.  
- Simple **Streamlit web app** to paste in any email and get an instant result.  
- Adjustable **sensitivity slider** to fine-tune detection.  
- Extra **heuristics** (keyword red flags) for more explainability.  

---

## ⚙️ How to Run
```bash
# install dependencies
pip install -r requirements.txt

# train and evaluate
python model/train.py
python model/evaluate.py

# run the app
streamlit run app/main.py

🖥️ Example
Input (Safe):
Meeting notes from today are attached. Let’s review Monday.
Output: ✅ Safe
Input (Phishing):
Your account will be deactivated in 24h unless you click this link: http://bit.ly/xyz
Output: ❌ Phishing

🛠️ Tech Stack
	•	Python (pandas, scikit-learn, joblib)
	•	Streamlit for the UI
	•	TF-IDF text vectorization
	•	Logistic Regression classification

	🧑‍💻 Skills Demonstrated
	•	Data preprocessing & feature engineering
	•	Machine learning model training & evaluation
	•	Building and deploying ML apps with Streamlit
	•	Communicating ML results in a recruiter-friendly way

	🚀 Next Steps
	•	Add larger datasets (SpamAssassin, Enron, Nazario).
	•	Experiment with transformers (e.g. DistilBERT) for long emails.
	•	Deploy to Streamlit Cloud or Heroku for public demo.
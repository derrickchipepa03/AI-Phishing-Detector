from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_DIR = Path("model/transformer")

_tokenizer = None
_model = None

def load_pipeline():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model.eval()
    return _tokenizer, _model

@torch.inference_mode()
def predict_proba(text: str) -> float:
    tokenizer, model = load_pipeline()
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).numpy()[0]
    return float(probs[1])

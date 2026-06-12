import torch
from transformers import pipeline
from tqdm import tqdm
from config import SENTIMENT_MODEL, BATCH_SIZE

_model = None

def load_model():
    global _model
    if _model is None:
        _model = pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL,
            device=0 if torch.cuda.is_available() else -1,
            truncation=True,
            max_length=512,
        )
    return _model

LABEL_MAP = {"LABEL_0": "NEGATIVE", "LABEL_1": "NEUTRAL", "LABEL_2": "POSITIVE"}

def analyze_batch(texts: list[str]) -> list[dict]:
    model = load_model()
    results = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Sentiment"):
        batch = [t[:512] for t in texts[i:i + BATCH_SIZE]]
        try:
            preds = model(batch)
            for p in preds:
                results.append({
                    "sentiment_label": LABEL_MAP.get(p["label"], p["label"]),
                    "sentiment_score": round(float(p["score"]), 4),
                })
        except Exception as e:
            results.extend([{"sentiment_label": "ERROR", "sentiment_score": 0.0}] * len(batch))
    return results

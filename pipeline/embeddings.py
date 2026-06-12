import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, BATCH_SIZE

_model = None

def load_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model

def build_enriched_text(row: pd.Series) -> str:
    text = str(row.get("review_text", ""))
    title = row.get("title", "")
    if pd.notna(title) and title:
        text = f"{title}. {text}"
    aspects = row.get("aspects", [])
    if aspects:
        asp_text = ", ".join(f"{a['aspect']} {a['sentiment'].lower()}" for a in aspects)
        text = f"{text}. Aspects: {asp_text}"
    return text

def encode(texts: list[str]) -> np.ndarray:
    model = load_model()
    return model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True, convert_to_numpy=True)

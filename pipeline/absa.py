import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
from config import ABSA_MODEL, BATCH_SIZE

_tokenizer = None
_model = None
_device = None

def load_model():
    global _tokenizer, _model, _device
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(ABSA_MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(ABSA_MODEL)
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = _model.to(_device)
    return _tokenizer, _model, _device

POSITIVE_WORDS = {"POSITIVE", "POS", "GOOD", "GREAT", "EXCELLENT", "AMAZING", "PERFECT", "LOVELY", "NICE"}
NEGATIVE_WORDS = {"NEGATIVE", "NEG", "BAD", "POOR", "TERRIBLE", "AWFUL", "HORRIBLE", "DISAPPOINTING"}
NEUTRAL_WORDS  = {"NEUTRAL", "NEU", "OKAY", "OK", "AVERAGE", "DECENT"}

def _parse(raw: str) -> list[dict]:
    aspects = []
    for aspect, sentiment in re.findall(r'([a-zA-Z][a-zA-Z\s-]+?)\s*[:\(]\s*([a-zA-Z]+)', raw):
        aspect = aspect.strip().lower()
        sentiment = sentiment.strip().upper()
        if len(aspect) < 2:
            continue
        if sentiment in POSITIVE_WORDS:
            sentiment = "POSITIVE"
        elif sentiment in NEGATIVE_WORDS:
            sentiment = "NEGATIVE"
        elif sentiment in NEUTRAL_WORDS:
            sentiment = "NEUTRAL"
        else:
            continue
        aspects.append({"aspect": aspect, "sentiment": sentiment})
    return aspects[:5]

def _build_prompt(text: str) -> str:
    return (
        "Definition: Extract aspect terms and classify sentiment as positive, negative, or neutral.\n"
        "Positive example 1:\nInput: The food was delicious but the service was terrible.\n"
        "Output: food: positive, service: negative\n"
        "Positive example 2:\nInput: Great quality but too expensive.\n"
        "Output: quality: positive, price: negative\n"
        f"Now complete:\nInput: {text[:400]}\nOutput:"
    )

def extract_batch(texts: list[str]) -> list[list[dict]]:
    tokenizer, model, device = load_model()
    results = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="ABSA"):
        batch = texts[i:i + BATCH_SIZE]
        for text in batch:
            if not text or not text.strip():
                results.append([])
                continue
            try:
                prompt = _build_prompt(text)
                inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model.generate(**inputs, max_length=100, num_beams=2, early_stopping=True)
                raw = tokenizer.decode(outputs[0], skip_special_tokens=True)
                results.append(_parse(raw))
            except Exception:
                results.append([])
    return results

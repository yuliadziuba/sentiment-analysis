import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
CHROMA_DIR = BASE_DIR / "storage" / "chroma_db"

# Groq (free tier: https://console.groq.com)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

# Models (HuggingFace, all free)
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ABSA_MODEL = "kevinscaria/joint_tk-instruct-base-def-pos-neg-neut-combined"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # lighter than multilingual, 384-dim

# Processing
BATCH_SIZE = 16
MAX_REVIEWS = 1000  # set None to process all

# Azure AI Search (optional — for production)
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT", "")
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY", "")
AZURE_SEARCH_INDEX = "product-feedback"

# Alert thresholds
NEGATIVE_SPIKE_THRESHOLD = 0.4   # >40% negative in a batch = alert
MIN_REVIEWS_FOR_ALERT = 20        # minimum reviews to evaluate

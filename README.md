# Sentiment Analysis Chat Agent

A conversational agent that analyses customer reviews from a women's clothing e-commerce dataset. The pipeline runs three NLP models to classify sentiment, extract product aspects, and generate semantic embeddings, then stores everything in a local vector database. A Groq-powered chat agent sits on top and answers natural-language questions about the data using tool calls.

---

## How it works

The project has two independent parts: a **processing pipeline** and a **chat agent**.

### Pipeline

1. **Load** — reads the CSV dataset, drops rows without review text, and renames columns to a consistent schema.
2. **Sentiment analysis** — runs each review through a fine-tuned RoBERTa model to assign a label (`positive`, `negative`, `neutral`) and a confidence score.
3. **Aspect-Based Sentiment Analysis (ABSA)** — a seq2seq model extracts product aspects and their sentiment from each review (e.g. `fit: positive`, `fabric: negative`).
4. **Embeddings** — each review is enriched with its title and extracted aspects, then encoded into a 384-dimensional vector using a sentence transformer.
5. **Storage** — embeddings and all metadata (clothing ID, rating, sentiment, aspects, department, category) are written to ChromaDB.

### Chat agent

The agent receives a user question and runs a tool-call loop (up to 8 rounds):

- `search_reviews` — semantic similarity search over the vector store; optionally filtered by sentiment.
- `get_stats` — returns the total number of indexed reviews.
- `get_top_items_by_sentiment` — aggregates reviews by `clothing_id` and returns the products with the most reviews of a given sentiment.

The LLM (Llama 3.3 70B via Groq) decides which tools to call, interprets the results, and produces a factual answer. It never generates answers from memory — every response is grounded in data retrieved from the database.

---

## Technologies

| Component | Library / Model |
|---|---|
| Sentiment classification | `cardiffnlp/twitter-roberta-base-sentiment-latest` (HuggingFace Transformers) |
| Aspect-Based Sentiment Analysis | `kevinscaria/joint_tk-instruct-base-def-pos-neg-neut-combined` (seq2seq) |
| Sentence embeddings | `all-MiniLM-L6-v2` (Sentence Transformers, 384 dimensions) |
| Vector database | ChromaDB (persistent local storage, cosine similarity) |
| LLM for the agent | Llama 3.3 70B Versatile via Groq API |
| Data processing | pandas, numpy |
| Deep learning runtime | PyTorch (CPU or CUDA) |

---

## Project structure

```
sentiment_analysis/
├── app.py                  # Entry point — pipeline and chat CLI
├── config.py               # Paths, model names, API keys
├── requirements.txt
├── .env                    # API keys (not committed)
├── .env.example
├── data/
│   └── reviews.csv         # Dataset (not committed)
├── pipeline/
│   ├── sentiment.py        # RoBERTa sentiment model
│   ├── absa.py             # Aspect extraction model
│   └── embeddings.py       # Sentence transformer + text enrichment
├── storage/
│   └── chroma.py           # ChromaDB wrapper (upsert, search, aggregate)
└── agents/
    └── review_agent.py     # Groq agent loop with tool definitions
```

---

## Prerequisites

- Python 3.10 or later
- A free [Groq API key](https://console.groq.com)
- The Women's Clothing E-Commerce Reviews dataset (see below)

GPU is optional. All models run on CPU, but the pipeline will be significantly faster with a CUDA-compatible GPU.

---

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/sentiment-analysis.git
cd sentiment-analysis
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add your Groq API key**

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

```
GROQ_API_KEY=gsk_your_key_here
```

**5. Download the dataset**

Download **Women's Clothing E-Commerce Reviews** from Kaggle:
https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Place the CSV file at `data/reviews.csv`.

---

## Running the project

**Run the full pipeline and then start the chat:**

```bash
python app.py
```

**Run only the pipeline (process CSV and store in ChromaDB):**

```bash
python app.py --run-pipeline
```

**Run only the chat agent (requires the pipeline to have run at least once):**

```bash
python app.py --chat
```

**Use a custom CSV path:**

```bash
python app.py --run-pipeline --csv path/to/your/file.csv
```

The pipeline processes the first 1000 reviews by default. To change this, edit `MAX_REVIEWS` in `config.py` (set to `None` to process all rows).

---

## Example questions for the agent

```
Which product has the highest number of negative reviews?
What are customers most satisfied with?
Show me negative reviews about sizing issues.
Which items get the most positive feedback?
How many reviews are in the database?
```

---

## Notes

- The Groq free tier allows 100,000 tokens per day. If you hit the limit, wait 24 hours for it to reset.
- ChromaDB stores its data in `storage/chroma_db/` (excluded from git). If you re-run the pipeline, it upserts records — no duplicates are created.
- Model weights are downloaded from HuggingFace on first run and cached locally by the `transformers` and `sentence-transformers` libraries.

"""
Main entry point.

Usage:
  python app.py --run-pipeline   # process CSV and store in ChromaDB
  python app.py --chat           # interactive chat with the agent
  python app.py                  # pipeline + chat
"""
import argparse
import sys
import pandas as pd
from pathlib import Path

from config import DATA_DIR, MAX_REVIEWS
from pipeline import sentiment, absa, embeddings
from storage.chroma import upsert, count
from agents.review_agent import chat


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(csv_path: Path) -> pd.DataFrame:
    print(f"\n[1/4] Loading data from {csv_path} ...")
    df = pd.read_csv(csv_path)
    df = df[df["Review Text"].notna()].rename(columns={
        "Clothing ID": "clothing_id",
        "Review Text": "review_text",
        "Title": "title",
        "Rating": "rating",
        "Division Name": "division_name",
        "Department Name": "department_name",
        "Class Name": "class_name",
    })
    if MAX_REVIEWS:
        df = df.head(MAX_REVIEWS)
    print(f"      {len(df):,} reviews loaded")

    print("\n[2/4] Sentiment analysis ...")
    texts = df["review_text"].tolist()
    sent_results = sentiment.analyze_batch(texts)
    df["sentiment_label"] = [r["sentiment_label"] for r in sent_results]
    df["sentiment_score"] = [r["sentiment_score"] for r in sent_results]
    print(f"      Distribution: {df['sentiment_label'].value_counts().to_dict()}")

    print("\n[3/4] Aspect extraction (ABSA) ...")
    df["aspects"] = absa.extract_batch(texts)

    print("\n[4/4] Generating embeddings ...")
    df["text_for_embedding"] = df.apply(embeddings.build_enriched_text, axis=1)
    vecs = embeddings.encode(df["text_for_embedding"].tolist())
    df["embedding"] = vecs.tolist()

    stored = upsert(df)
    print(f"\n      Stored {stored:,} reviews in ChromaDB (total: {count():,})")
    return df


# ── Chat loop ─────────────────────────────────────────────────────────────────

def run_chat():
    print(f"\nReview database: {count():,} reviews indexed.")
    print("Type 'exit' or Ctrl+C to quit.\n")
    history = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        reply, history = chat(user_input, history)
        print(f"\nAgent: {reply}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis Pipeline & Chat Agent")
    parser.add_argument("--run-pipeline", action="store_true", help="Run the analysis pipeline on the CSV")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat with the agent")
    parser.add_argument("--csv", type=str, default=None, help="Path to reviews CSV (default: data/reviews.csv)")
    args = parser.parse_args()

    run_pipe = args.run_pipeline
    run_chat_mode = args.chat

    # Default: run both
    if not run_pipe and not run_chat_mode:
        run_pipe = True
        run_chat_mode = True

    if run_pipe:
        csv_path = Path(args.csv) if args.csv else DATA_DIR / "reviews.csv"
        if not csv_path.exists():
            print(f"ERROR: CSV not found at {csv_path}")
            print("Download the Women's Clothing Reviews dataset and place it at data/reviews.csv")
            sys.exit(1)
        run_pipeline(csv_path)

    if run_chat_mode:
        if count() == 0:
            print("WARNING: No reviews in the database. Run --run-pipeline first.")
        run_chat()


if __name__ == "__main__":
    main()

# Databricks notebook source
# DBTITLE 1,Overview
# MAGIC %md
# MAGIC # Sentiment Analysis & Aspect Extraction Pipeline
# MAGIC
# MAGIC ## 🎯 Ціль
# MAGIC Аналіз відгуків про жіночий одяг:
# MAGIC - **Overall Sentiment Analysis**: Загальний позитивний/негативний/нейтральний сентимент відгуку (3 класи)
# MAGIC - **ABSA (Aspect-Based Sentiment Analysis)**: Автоматичне витягування аспектів з тексту (модель САМА знаходить що важливо: fit, quality, style, price, тощо) ТА визначення sentiment для кожного аспекту
# MAGIC
# MAGIC ## 🧠 Моделі
# MAGIC 1. **Twitter-RoBERTa** - для загального sentiment classification (3 класи: POSITIVE, NEGATIVE, NEUTRAL)
# MAGIC 2. **Joint TK-Instruct** - для ABSA (автоматично знаходить аспекти + визначає їх sentiment)
# MAGIC
# MAGIC ## 📂 Дані
# MAGIC - **Джерело**: `workspace.default.womens_clothing_reviews`
# MAGIC - **Результати**: `workspace.default.womens_clothing_reviews_analyzed`
# MAGIC
# MAGIC ## 🚀 Порядок виконання
# MAGIC 1. Завантаження бібліотек (run once)
# MAGIC 2. Імпорт і завантаження даних
# MAGIC 3. Завантаження моделей (Sentiment + ABSA + Embeddings)
# MAGIC 4. Sentiment & Aspect аналіз
# MAGIC 5. Створення збагаченого тексту з аспектами
# MAGIC 6. Генерація векторних embeddings
# MAGIC 7. BERTopic кластеризація
# MAGIC 8. Збереження фінальної таблиці
# MAGIC
# MAGIC ## ⚡ Важливо для продуктивності
# MAGIC - **Sentiment модель**: Twitter-RoBERTa підтримує 3 класи (POSITIVE, NEGATIVE, NEUTRAL)
# MAGIC - **ABSA модель**: joint_tk-instruct потребує специфічного prompt формату ("Definition: ... Input: ... Output:")
# MAGIC - **Regex парсинг**: ✅ Використовуємо regex для надійного парсингу виводу моделі (не крихкий `.split()`)
# MAGIC - **Батч обробка**: ✅ Обробляємо тексти батчами замість по одному (в рази швидше)
# MAGIC - **Progress tracking**: ✅ Додано tqdm для відстеження прогресу обробки
# MAGIC - **Spark UDF**: ❌ Не використовуємо Spark UDF для ML моделей! Завантаження T5 на кожному executor дуже сповільнить роботу
# MAGIC - **Альтернатива**: Для великих датасетів краще використовувати pandas_udf або MLflow model serving

# COMMAND ----------

# DBTITLE 1,Cell 1
# Load data from Delta table in Unity Catalog
df_raw = spark.table("workspace.default.womens_clothing_reviews")

# Show sample data
print(f"Total reviews: {df_raw.count():,}")
df_raw.show(5)
df_raw.printSchema()

# COMMAND ----------

# MAGIC
# MAGIC %pip install azure-ai-textanalytics transformers torch sentence-transformers

# COMMAND ----------

pip install sentence-transformers transformers

# COMMAND ----------

# MAGIC %pip install transformers sentence-transformers

# COMMAND ----------

# DBTITLE 1,Import Libraries
# Restart Python to clear import cache if needed
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Import ML Libraries
import torch
import pandas as pd
import numpy as np
from pyspark.sql.functions import col, udf, explode, array
from pyspark.sql.types import StringType, FloatType, ArrayType, StructType, StructField
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

print(" All libraries imported successfully")

# COMMAND ----------

# DBTITLE 1,Initialize Sentiment Model
sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=0 if torch.cuda.is_available() else -1
)

print(" Sentiment model loaded (3-class: POSITIVE, NEGATIVE, NEUTRAL)")
print(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

# COMMAND ----------

# DBTITLE 1,Initialize Aspect Extraction
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

absa_model_name = "kevinscaria/joint_tk-instruct-base-def-pos-neg-neut-combined"
absa_tokenizer = AutoTokenizer.from_pretrained(absa_model_name)
absa_model = AutoModelForSeq2SeqLM.from_pretrained(absa_model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
absa_model = absa_model.to(device)

print("✓ ABSA model loaded (automatic aspect extraction)")
print(f"Device: {device}")
print("Model will automatically discover aspects from review text")

# COMMAND ----------

# DBTITLE 1,Define UDF Functions

def analyze_sentiment(text):
    if not text or text.strip() == "":
        return {"label": "NEUTRAL", "score": 0.0}
    
    try:
        text = text[:512]
        result = sentiment_model(text)[0]

        label_map = {"LABEL_0": "NEGATIVE", "LABEL_1": "NEUTRAL", "LABEL_2": "POSITIVE"}
        label = label_map.get(result["label"], result["label"])
        return {"label": label, "score": float(result["score"])}
    except Exception as e:
        return {"label": "ERROR", "score": 0.0}

import re
from tqdm import tqdm

def parse_absa_output(result: str) -> list:
    """Надійний парсинг виводу ABSA моделі за допомогою regex"""
    aspects = []
    
    # Розширений мапінг сентиментів (модель може використовувати різні слова)
    positive_words = ['POSITIVE', 'POS', 'GOOD', 'GREAT', 'EXCELLENT', 'AMAZING', 'BEAUTIFUL', 'PERFECT', 'LOVELY', 'NICE']
    negative_words = ['NEGATIVE', 'NEG', 'BAD', 'POOR', 'TERRIBLE', 'AWFUL', 'HORRIBLE', 'DISAPPOINTING']
    neutral_words = ['NEUTRAL', 'NEU', 'OKAY', 'OK', 'AVERAGE', 'DECENT']
    
    # Шукаємо патерн: "aspect: sentiment" або "aspect (sentiment)"
    pattern = r'([a-zA-Z][a-zA-Z\s-]+?)\s*[:\(]\s*([a-zA-Z]+)'
    matches = re.findall(pattern, result)
    
    for aspect, sentiment in matches:
        aspect = aspect.strip().lower()
        sentiment = sentiment.strip().upper()
        
        # Фільтруємо дуже короткі або порожні аспекти
        if aspect and len(aspect) > 1:
            # Нормалізуємо sentiment
            if sentiment in positive_words:
                sentiment = "POSITIVE"
            elif sentiment in negative_words:
                sentiment = "NEGATIVE" 
            elif sentiment in neutral_words:
                sentiment = "NEUTRAL"
            else:
                # Якщо не розпізнали - пропускаємо
                continue
                
            aspects.append({"aspect": aspect, "sentiment": sentiment})
    
    return aspects[:5]

def extract_absa(text):
    """Витягує аспекти та їх sentiment з одного тексту"""
    if not text or text.strip() == "":
        return []
    
    try:
        text = text[:400]
        # Правильний prompt для TK-Instruct моделі з чіткими інструкціями
        prompt = f"""Definition: Extract aspect terms from the review and classify sentiment as ONLY positive, negative, or neutral.
Positive example 1:
Input: The food was delicious but the service was terrible.
Output: food: positive, service: negative
Positive example 2:
Input: Great quality but too expensive.
Output: quality: positive, price: negative
Now complete (use ONLY positive/negative/neutral):
Input: {text}
Output:"""
        
        inputs = absa_tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        

        outputs = absa_model.generate(
            **inputs,
            max_length=100,
            num_beams=2,
            early_stopping=True
        )
        
        result = absa_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return parse_absa_output(result)
        
    except Exception as e:
        print(f"Error in ABSA: {e}")
        return []

def extract_absa_batch(texts, batch_size=8):
    """Обробка батчами для швидкості (в рази швидше за послідовну обробку)"""
    results = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Processing batches"):
        batch = texts[i:i+batch_size]
        batch_results = []
        
        for text in batch:
            batch_results.append(extract_absa(text))
        
        results.extend(batch_results)
    
    return results

print("✓ ABSA functions defined")

# COMMAND ----------

# DBTITLE 1,Apply Sentiment Analysis
# Беремо sample для тестування (1000 рев'ю)
df_sample = df_raw.filter(col("review_text").isNotNull()).limit(1000)

print(f"Processing {df_sample.count()} reviews...")

df_pandas = df_sample.select(
    "clothing_id", 
    "review_text", 
    "rating",
    "title"
).toPandas()

print("\n[1/2] Analyzing sentiment...")
tqdm.pandas(desc="Sentiment")
sentiment_results = df_pandas["review_text"].progress_apply(analyze_sentiment)
df_pandas["sentiment_label"] = sentiment_results.apply(lambda x: x["label"])
df_pandas["sentiment_score"] = sentiment_results.apply(lambda x: x["score"])

print("\n[2/2] Extracting aspects with ABSA (batch processing)...")
df_pandas["aspects"] = extract_absa_batch(df_pandas["review_text"].tolist(), batch_size=8)

print("\n Analysis complete!\n")
print(f"Sentiment distribution:")
print(df_pandas["sentiment_label"].value_counts())
print(f"\nSample results:")
display(df_pandas[["review_text", "rating", "sentiment_label", "sentiment_score", "aspects"]].head(10))

# COMMAND ----------

# DBTITLE 1,Vector Embeddings
# MAGIC %md
# MAGIC ## 🔢 Vector Embeddings
# MAGIC
# MAGIC Генеруємо векторні представлення для відгуків:
# MAGIC - **Модель**: `all-MiniLM-L6-v2` (швидка, 384 розміри)
# MAGIC - **Застосування**: Semantic search, clustering, similarity matching
# MAGIC - **Оптимізація**: Batch encoding для швидкості

# COMMAND ----------

# DBTITLE 1,Load Embedding Model
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm

# Завантажуємо мультимовну модель для кращої якості
embedding_model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

print(f"✓ Embedding model loaded")
print(f"Model: {embedding_model.get_sentence_embedding_dimension()} dimensions (768)")
print(f"Max sequence length: {embedding_model.max_seq_length}")
print("Supports multilingual text including English")

# COMMAND ----------

# DBTITLE 1,Generate Embeddings
# Варіант В: Збагачений текст з аспектами для найкращої кластеризації
print("Creating enriched text with aspects...")

def create_enriched_text(row):
    """
    Об'єднує текст відгуку з витягнутими аспектами.
    Формат: "[title]. review_text. Aspects: aspect1 sentiment1, aspect2 sentiment2"
    """
    text = row["review_text"]
    
    # Додаємо title якщо є (більше контексту)
    if pd.notna(row.get("title")) and row["title"]:
        text = f"{row['title']}. {text}"
    
    # Додаємо аспекти
    aspects = row.get("aspects", [])
    if aspects and len(aspects) > 0:
        aspects_text = ", ".join([
            f"{a['aspect']} {a['sentiment'].lower()}" 
            for a in aspects
        ])
        text = f"{text}. Aspects: {aspects_text}"
    
    return text

df_pandas["text_for_embedding"] = df_pandas.apply(create_enriched_text, axis=1)

print("\n📝 Приклади збагаченого тексту:")
for i in range(min(2, len(df_pandas))):
    print(f"\n{i+1}. Original: {df_pandas.iloc[i]['review_text'][:80]}...")
    print(f"   Enriched: {df_pandas.iloc[i]['text_for_embedding'][:150]}...")

print(f"\n✓ Created enriched text for {len(df_pandas)} reviews")

# Генеруємо embeddings для збагачених текстів
print("\nGenerating embeddings...")
texts_for_embedding = df_pandas["text_for_embedding"].tolist()

embeddings = embedding_model.encode(
    texts_for_embedding,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print(f"\n✓ Embeddings shape: {embeddings.shape}")
df_pandas["embedding"] = embeddings.tolist()

print(f"Sample embedding (first 10 dims): {embeddings[0][:10]}")

# COMMAND ----------

# DBTITLE 1,Semantic Search Example
from sklearn.metrics.pairwise import cosine_similarity

# Функція для семантичного пошуку
def semantic_search(query_text, embeddings_df, top_k=5):
    """
    Знаходить найбільш схожі відгуки до запиту
    """
    # Генеруємо ембединг для запиту
    query_embedding = embedding_model.encode([query_text])[0]
    
    # Обчислюємо cosine similarity
    embeddings_matrix = np.vstack(embeddings_df["embedding"].values)
    similarities = cosine_similarity([query_embedding], embeddings_matrix)[0]
    
    # Знаходимо топ-K
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "similarity": similarities[idx],
            "text": embeddings_df.iloc[idx]["review_text"],
            "rating": embeddings_df.iloc[idx]["rating"]
        })
    
    return results

# Тестуємо semantic search
query = "comfortable fit and great quality"
print(f"Query: '{query}'\n")
print("="*80)

results = semantic_search(query, df_embed_pandas, top_k=5)

for i, result in enumerate(results, 1):
    print(f"\n{i}. Similarity: {result['similarity']:.3f} | Rating: {result['rating']}/5")
    print(f"   {result['text'][:150]}...")
    print("-"*80)

# COMMAND ----------

# DBTITLE 1,Clustering with BERTopic
# MAGIC %md
# MAGIC ## 🎯 Кластеризація з BERTopic
# MAGIC
# MAGIC **Навіщо кластеризація якщо вже є аспекти?**
# MAGIC - Аспекти кажуть **що згадується** (fit, quality, price)
# MAGIC - Кластеризація знаходить **групи відгуків зі схожим змістом автоматично** без заздалегідь заданих категорій
# MAGIC - Можуть з'явитись **несподівані теми** які не передбачені у словнику аспектів
# MAGIC
# MAGIC **BERTopic** автоматично називає кластери по найчастіших словах — дуже зручно!

# COMMAND ----------

# DBTITLE 1,Install BERTopic
# MAGIC %pip install bertopic

# COMMAND ----------

# DBTITLE 1,BERTopic Clustering
from bertopic import BERTopic
import warnings
warnings.filterwarnings('ignore')

print("📐 Кластеризуємо відгуки...")

topic_model = BERTopic(
    language="multilingual",
    nr_topics=15,          # скільки кластерів шукаємо
    min_topic_size=10,     # мінімум відгуків у кластері
    verbose=True
)

# Використовуємо вже готові embeddings
texts = df_pandas["text_for_embedding"].tolist()
embeddings_array = np.array(df_pandas["embedding"].tolist())

topics, probs = topic_model.fit_transform(texts, embeddings_array)

df_pandas["cluster_id"] = topics
df_pandas["cluster_prob"] = probs

print("\n✓ Кластеризація завершена!")
print(f"\n📊 Знайдені кластери (топ-10):")
topic_info = topic_model.get_topic_info()
display(topic_info.head(10))

print("\nПриклади кластерів:")
for topic_id in topic_info["Topic"].head(5):
    if topic_id != -1:  # -1 = outliers
        topic_words = topic_model.get_topic(topic_id)
        words = ", ".join([word for word, _ in topic_words[:5]])
        count = len(df_pandas[df_pandas["cluster_id"] == topic_id])
        print(f"\nCluster {topic_id}: {count} відгуків")
        print(f"Keywords: {words}")

# COMMAND ----------

# DBTITLE 1,Save Final Results to Delta
# Зберігаємо фінальну таблицю з усіма результатами
print("💾 Зберігаємо результати...")

# Вибираємо потрібні колонки
df_final = df_pandas[[
    "clothing_id",
    "review_text",
    "title",
    "rating",
    "sentiment_label",
    "sentiment_score",
    "aspects",
    "text_for_embedding",
    "cluster_id",
    "cluster_prob"
]].copy()

# Конвертуємо в Spark DataFrame
df_spark = spark.createDataFrame(df_final)

# Зберігаємо в Delta table
df_spark.write.mode("overwrite").saveAsTable(
    "workspace.default.womens_clothing_reviews_analyzed"
)

print("\n✓ Results saved to workspace.default.womens_clothing_reviews_analyzed")
print(f"   Total records: {len(df_final):,}")
print(f"   Columns: {', '.join(df_final.columns)}")

# Перевіряємо
verify = spark.table("workspace.default.womens_clothing_reviews_analyzed")
print(f"\n🔍 Перевірка: {verify.count():,} рядків у таблиці")
display(verify.limit(3))
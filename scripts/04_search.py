import os
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
INPUT_PARQUET = "../data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "../embeddings/embeddings.npy"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

# Завантаження моделі
print("Loading SPECTER2 model...")
model = SentenceTransformer(MODEL_NAME)

# Завантаження локальних даних
df = pd.read_parquet(INPUT_PARQUET)  # для отримання повного abstract
print("Loading dataset...")

print("Loading embeddings...")
embeddings = np.load(INPUT_EMBEDDINGS)

print(f"Documents: {len(df)}")
print(f"Embedding shape: {embeddings.shape}")


# 2. Кодування запиту в ембеддинг
def encode_query(text: str):
    return model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True
    )


def print_results(title, matches):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for rank, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        print(f"\n#{rank}")
        print(f"Score: {match['score']:.4f}")
        print(f"Title: {metadata.get('title')}")
        print(f"Category: {metadata.get('category')}")
        print(f"Year: {metadata.get('year')}")
        abstract = metadata.get("abstract", "")
        print(f"Abstract: {abstract[:250]}...")


# 3. Чистий семантичний пошук
query_text = "teaching machines to recognize objects in pictures"
query_embedding = encode_query(query_text)
results = index.query(
    vector=query_embedding.tolist(),
    top_k=TOP_K,
    include_metadata=True
)

print_results(
    f"Semantic Search: {query_text}",
    results["matches"]
)

# 4. Пошук з фільтрацією
current_year = datetime.now().year

# A. Reinforcement Learning + останні 5 років + cs.LG
query_a = "reinforcement learning"
query_vector = encode_query(query_a).tolist()
results_a = index.query(
    vector=query_vector,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "category": {"$eq": "cs.LG"},
        "year": {"$gte": current_year - 5}
    }
)

print_results(
    "Filtered Search A (RL + cs.LG + last 5 years)",
    results_a["matches"]
)

# B. Старі статті до 2015 року
query_vector = encode_query(query_a).tolist()
results_b = index.query(
    vector=query_vector,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "year": {"$lt": 2015}
    }
)

print_results(
    "Filtered Search B (before 2015)",
    results_b["matches"]
)

# 5. Порівняння локальних метрик

# Cosine Similarity
cos_scores = cosine_similarity(query_embedding.reshape(1, -1), embeddings)[0]
cos_top_idx = np.argsort(cos_scores)[::-1][:TOP_K]

# Dot Product
dot_scores = embeddings @ query_embedding
dot_top_idx = np.argsort(dot_scores)[::-1][:TOP_K]

# L2 Distance
l2_distances = np.linalg.norm(embeddings - query_embedding, axis=1)
l2_top_idx = np.argsort(l2_distances)[:TOP_K]


# Вивід локальних результатів
def print_local_results(metric_name, indices, scores):
    print("\n")
    print("=" * 80)
    print(metric_name)
    print("=" * 80)

    for rank, idx in enumerate(indices, start=1):
        row = df.iloc[idx]
        print(f"\n#{rank}")
        if scores is not None:
            print(f"Score: {scores[idx]:.4f}")
        print(f"Title: {row['title']}")
        print(f"Category: {row.get('category', '-')}")
        print(f"Year: {row.get('year', '-')}")
        print(f"Abstract: {str(row['abstract'])[:250]}...")


print_local_results("COSINE SIMILARITY", cos_top_idx, cos_scores)
print_local_results("DOT PRODUCT", dot_top_idx, dot_scores)
print_local_results("L2 DISTANCE", l2_top_idx, None)

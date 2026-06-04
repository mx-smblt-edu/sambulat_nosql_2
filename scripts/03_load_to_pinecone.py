import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "../data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "../embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=768,  # повинна збігатися з розмірністю моделі
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
    )
    print("Index '{INDEX_NAME}' created.")
else:
    print(f"Index '{INDEX_NAME}' already exists.")

index = pc.Index(INDEX_NAME)

# 2. Завантаження даних

print("Завантаження датасету...")
df = pd.read_parquet(INPUT_PARQUET)

print("Завантаження ембеддингів...")
embeddings = np.load(INPUT_EMBEDDINGS)

assert len(df) == len(embeddings), "Кількість записів та ембеддингів не співпадає!"

print(f"Записів: {len(df)}")


# 3. Підготовка та завантаження батчами
def truncate(value, max_length):
    if pd.isna(value):
        return ""
    return str(value)[:max_length]


def get_metadata(row):
    return {
        "arxiv_id": str(row.get("id", "")),
        "title": truncate(row.get("title", ""), 500),
        "abstract": truncate(row.get("abstract", ""), 500),
        "authors": truncate(row.get("authors", ""), 200),
        "year": int(row.get("year", 0)) if pd.notna(row.get("year")) else 0,
        "category": str(row.get("category", ""))
    }


total_records = len(df)
for start_idx in tqdm(range(0, total_records, BATCH_SIZE), desc="Завантаження в Pinecone"):
    vectors = []
    end_idx = min(start_idx + BATCH_SIZE, total_records)
    batch_df = df.iloc[start_idx:end_idx]
    batch_embeddings = embeddings[start_idx:end_idx]

    for row_idx, (_, row) in enumerate(batch_df.iterrows()):
        global_idx = start_idx + row_idx
        metadata = get_metadata(row)
        vectors.append(
            {
                "id": f"paper_{global_idx}",
                "values": batch_embeddings[row_idx].tolist(),
                "metadata": metadata
            }
        )
    index.upsert(vectors=vectors)

# 5. Перевірка результату
stats = index.describe_index_stats()
total_vectors = stats["total_vector_count"]
print("\nЗавантаження завершено.")
print(f"Загальна кількість векторів в індексі: {total_vectors}")

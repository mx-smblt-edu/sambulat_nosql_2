import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. Завантаження датасету
df = pd.read_parquet("../data/arxiv_subset.parquet")

# 2. Підготовка текстів у форматі: title + " [SEP] " + abstract
texts = (
        df["title"].fillna("").astype(str)
        + " [SEP] "
        + df["abstract"].fillna("").astype(str)
).tolist()

# 3. Завантаження моделі SPECTER2
model = SentenceTransformer("allenai/specter2_base")

# 4. Генерація ембеддингів
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

# 5. Виведення статистики
print(f"Кількість оброблених текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")

# 6-7. Створення директорії та збереження ембеддингів
os.makedirs("../embeddings", exist_ok=True)
output_path = "../embeddings/embeddings.npy"
np.save(output_path, embeddings)

print(f"Ембеддинги збережено у: {output_path}")

import os
import re
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
INPUT_PARQUET = "../data/arxiv_subset.parquet"

FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"

DIMENSION = 768
EMBED_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 200
FIXED_CHUNK_SIZE = 120
FIXED_OVERLAP = 20
SEMANTIC_MAX_WORDS = 120


# Функції створення chunk
def fixed_chunking(text, chunk_size, overlap):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.replace("\\n", " "))
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunking(text, max_words):
    sentences = split_sentences(text)
    chunks = []
    current = []
    current_words = 0
    for sentence in sentences:
        count = len(sentence.split())
        if current_words + count > max_words:
            chunks.append(" ".join(current))
            current = [sentence]
            current_words = count
        else:
            current.append(sentence)
            current_words += count

    if current:
        chunks.append(" ".join(current))

    return chunks


# Функція створення індексу
def create_index_if_needed(index_name):
    existing = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing:
        print(f"Creating index {index_name}")
        pc.create_index(
            name=index_name,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
    return pc.Index(index_name)


def build_chunks(df, strategy):
    records = []
    print(f"Encoding {strategy} chunks...")
    for _, row in df.iterrows():
        abstract = str(row["abstract"])
        if strategy == "fixed":
            chunks = fixed_chunking(abstract, FIXED_CHUNK_SIZE, FIXED_OVERLAP)
        else:
            chunks = semantic_chunking(abstract, SEMANTIC_MAX_WORDS)

        for idx, chunk in enumerate(chunks):
            records.append(
                {
                    "arxiv_id": str(row.get("id", "")),
                    "title": str(row.get("title", "")),
                    "chunk_text": chunk,
                    "chunk_number": int(idx),
                    "year": int(row.get("year", 0)) if pd.notna(row.get("year")) else 0,
                    "category": str(row.get("category", ""))
                }
            )

    return records


def encode_chunks(records, model):
    print("Encoding chunks...")
    texts = [item["chunk_text"] for item in records]
    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    return embeddings


def upload_chunks(
        index,
        chunks,
        embeddings,
        prefix
):
    total_chanks = len(chunks)
    idx = 0
    for start in tqdm(range(0, total_chanks, UPSERT_BATCH_SIZE), desc=f"Uploading {prefix}"):
        vectors = []
        end = min(start + UPSERT_BATCH_SIZE, total_chanks)
        for i in range(start, end):
            row = chunks[i]
            vectors.append(
                {
                    "id": f"{prefix}_{idx}",
                    "values": embeddings[i].tolist(),
                    "metadata":
                        {
                            "arxiv_id": row["arxiv_id"],
                            "title": row["title"][:500],
                            "chunk_text": row["chunk_text"][:2000],
                            "chunk_number": row["chunk_number"],
                            "year": row["year"],
                            "category": row["category"]
                        }
                }
            )
            idx += 1

        index.upsert(vectors=vectors)


def encode_query(query, model):
    return model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )


def search_chunks(index, query, model, top_k=5):
    embedding = encode_query(query, model)
    result = index.query(
        vector=embedding.tolist(),
        top_k=top_k,
        include_metadata=True
    )
    return result["matches"]


def trim(text, length):
    t = text.replace("\n", " ")
    if len(t) <= length:
        return t
    return t[:length] + " ..."


def print_results(title, results):
    print(f"\n[{title}]")
    print("=" * 80)
    for rank, item in enumerate(results, start=1):
        metadata = item["metadata"]
        print(f"\n#{rank} {trim(metadata['title'], 100)}")
        print(f"Text:  {trim(metadata["chunk_text"], 300)}")
        print(f"Score: {item['score']:.4f}")
        print(f"Chunk: {int(metadata['chunk_number'])}")


# 1. Вибрати 30 статей із найдовшими анотаціями.
df = pd.read_parquet(INPUT_PARQUET)
df["abstract_length"] = (
    df["abstract"]
    .fillna("")
    .astype(str)
    .str.split()
    .str.len()
)
top30 = (
    df.sort_values("abstract_length", ascending=False)
    .head(30)
    .reset_index(drop=True)
)
print(f"Selected papers: {len(top30)}")

# 2. Розбити тексти на чанки двома стратегіями
fixed_chunks = build_chunks(df, "fixed")
semantic_chunks = build_chunks(df, "semantic")
print(f"Fixed chunks: {len(fixed_chunks)}")
print(f"Semantic chunks: {len(semantic_chunks)}")

# 3. Створити окремі індекси в Pinecone для кожного типу чанків
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
fixed_index = create_index_if_needed(FIXED_INDEX)
semantic_index = create_index_if_needed(SEMANTIC_INDEX)

# 4 створити ембеддинг
model = SentenceTransformer(MODEL_NAME)
fixed_embeddings = encode_chunks(fixed_chunks, model)
semantic_embeddings = encode_chunks(semantic_chunks, model)

# 5. Завантажувати чанки в Pinecone батчами і відображати прогрес.
upload_chunks(fixed_index, fixed_chunks, fixed_embeddings, "fixed")
upload_chunks(semantic_index, semantic_chunks, semantic_embeddings, "semantic")

# 6.1 виконати пошук за кількома тестовими запитами
queries = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text"
]

for i, query in enumerate(queries, start=1):
    print(f"\nQuery {i}: {query}")
    print("=" * 80)

    fixed_results = search_chunks(fixed_index, query, model)
    semantic_results = search_chunks(semantic_index, query, model)
    print_results("FIXED CHUNKING", fixed_results)
    print_results("SEMANTIC CHUNKING", semantic_results)

import os
from collections import defaultdict

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
INPUT_PARQUET = "../data/arxiv_subset.parquet"
RRF_K = 60

df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
documents = (
        df["title"].fillna("")
        + " "
        + df["abstract"].fillna("")
)


def tokenize_docs(corpus):
    return [doc.lower().split() for doc in corpus]


tokenized_docs = tokenize_docs(documents)
bm25 = BM25Okapi(tokenized_docs)

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)


def tokenize_query(query):
    return query.lower().split()


def encode_query(query):
    return model.encode(query, normalize_embeddings=True, convert_to_numpy=True)


# Реалізувати функції пошуку: BM25
def bm25_search(query, top_k=5):
    tokens = tokenize_query(query)
    bm25_scores = bm25.get_scores(tokens)
    bm25_ranking = np.argsort(bm25_scores)[::-1][:top_k]
    results = []
    for idx in bm25_ranking:
        row = df.iloc[idx]
        results.append(
            {
                "doc_id": row["id"],
                "score": float(bm25_scores[idx]),
                "rank_source": "bm25",
                "row": row
            }
        )
    return results


# Реалізувати функції пошуку: векторний (Pinecone)
def vector_search(query, top_k=5):
    embedding = encode_query(query)
    response = index.query(
        vector=embedding.tolist(),
        top_k=top_k,
        include_metadata=True
    )
    results = []
    for match in response["matches"]:
        results.append(
            {
                "doc_id": match["metadata"]["arxiv_id"],
                "score": match["score"],
                "metadata": match["metadata"]
            }
        )
    return results


# Реалізувати функції пошуку: гібридний (BM25 + векторний через RRF)
def hybrid_search(query, top_k=5):
    bm25_results = bm25_search(query, top_k=top_k)
    vector_results = vector_search(query, top_k=top_k)
    fused = reciprocal_rank_fusion(bm25_results, vector_results, k=RRF_K)
    return fused[:top_k]


# RRF
def reciprocal_rank_fusion(bm25_results, vector_results, k=5):
    scores = defaultdict(float)
    documents = {}

    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item["doc_id"]
        scores[doc_id] += (1.0 / (k + rank))
        title = item["row"]["title"]
        documents[doc_id] = title

    for rank, item in enumerate(vector_results, start=1):
        doc_id = item["doc_id"]
        scores[doc_id] += (1.0 / (k + rank))
        title = item["metadata"]["title"]
        documents[doc_id] = title

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    results = []
    for doc_id, score in ranked:
        results.append(
            {
                "doc_id": doc_id,
                "rrf_score": score,
                "title": documents[doc_id]
            }
        )
    return results


def print_bm25_results(title, results):
    print(f"\n[{title}]")
    for rank, result in enumerate(results, start=1):
        row = result["row"]
        print(f"{rank}. {result['doc_id']} {row['title']} (score: {result['score']:.4f})")


def print_vector_results(title, results):
    print(f"\n[{title}]")
    for rank, result in enumerate(results, start=1):
        md = result["metadata"]
        print(f"{rank}. {result['doc_id']} {md.get('title')} (score: {result['score']:.4f})")


def print_hybrid_results(title, results):
    print(f"\n[{title}]")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result['doc_id']} {result['title']} (score: {result['rrf_score']:.6f})")


queries = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text"
]

for i, query in enumerate(queries, start=1):
    print(f"\nQuery {i}: {query}")
    print("=" * 80)

    bm25_results = bm25_search(query)
    vector_results = vector_search(query)
    hybrid_results = hybrid_search(query)

    print_bm25_results("BM25 search", bm25_results)
    print_vector_results("VECTOR search", vector_results)
    print_hybrid_results("HYBRID (RRF) search", hybrid_results)

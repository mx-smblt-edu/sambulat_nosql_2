import os
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()

FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"
DIMENSION = 768
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
zero_vector = [0.0] * DIMENSION

# Пошук індексів у яких chunk_number > 0
fixed_index = pc.Index(FIXED_INDEX)
results_fixed_index = fixed_index.query(
    vector=zero_vector,
    top_k=TOP_K,
    filter={"chunk_number": {"$gt": 0}},
    include_metadata=True
)

semantic_index = pc.Index(SEMANTIC_INDEX)
results_semantic_index = semantic_index.query(
    vector=zero_vector,
    top_k=TOP_K,
    filter={"chunk_number": {"$gt": 0}},
    include_metadata=True
)

# Кількість знайдених збігів
print(f"Matches in fixed index with chunk_number > 0: {len(results_fixed_index['matches'])}")
for match in results_fixed_index['matches']:
    print(match['metadata']['title'])

print(f"Matches in semantic index with chunk_number > 0: {len(results_semantic_index['matches'])}")
for match in results_fixed_index['matches']:
    print(match['metadata']['title'])

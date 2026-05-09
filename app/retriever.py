from pathlib import Path
import pickle

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = 'all-MiniLM-L6-v2'

BASE_DIR = Path(__file__).resolve().parent.parent
STORE_DIR = BASE_DIR / 'store'

INDEX_PATH = STORE_DIR / 'faiss_index'
CHUNKS_PATH = STORE_DIR / 'chunks'

model = SentenceTransformer(MODEL_NAME)


def retriever(query: str, k: int = 5):

    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        raise FileNotFoundError('Run ingest.py first')

    index = faiss.read_index(str(INDEX_PATH))

    with open(CHUNKS_PATH, 'rb') as f:
        chunks = pickle.load(f)

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype('float32')

    distances, indices = index.search(query_embedding, k)

    results = []

    for i in indices[0]:
        results.append(chunks[i].page_content)

    return results
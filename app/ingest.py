from pathlib import Path
import faiss
import numpy as np
import pickle

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
STORE_DIR = BASE_DIR / 'store'

INDEX_PATH = STORE_DIR / 'faiss_index'
CHUNKS_PATH = STORE_DIR / 'chunks'


def load_docs(data_path: Path):
    docs = []

    for file in data_path.glob('*.pdf'):
        loader = PyPDFLoader(str(file))
        docs.extend(loader.load())

    return docs


def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(docs)


def create_embeddings(chunks):
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [chunk.page_content for chunk in chunks]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype('float32')

    return embeddings, chunks


def store_faiss(embeddings, chunks):
    STORE_DIR.mkdir(exist_ok=True)

    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    with open(CHUNKS_PATH, 'wb') as f:
        pickle.dump(chunks, f)


if __name__ == '__main__':
    docs = load_docs(DATA_DIR)
    print(f'Loaded {len(docs)} documents')


    chunks = split_docs(docs)
    print(f'Split into {len(chunks)} chunks')

    embeddings, chunks = create_embeddings(chunks)

    store_faiss(embeddings, chunks)

    print('FAISS index created successfully')
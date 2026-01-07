import numpy as np
from app.llm.client import LLMClient
from app.rag.ingest import load_documents, chunk_text
from app.rag.index_faiss import build_faiss_index, save_meta

def build(content_dir: str, store_dir: str, llm: LLMClient):
    docs = load_documents(content_dir)

    metas = []
    vecs = []

    for doc in docs:
        chunks = chunk_text(doc["text"])
        for j, ch in enumerate(chunks):
            vec = llm.embed(ch)
            vecs.append(vec)
            metas.append({
                "chunk_id": f"{doc['source']}::chunk{j}",
                "source": doc["source"],
                "text": ch
            })

    X = np.vstack(vecs).astype(np.float32)
    build_faiss_index(X, store_dir)
    save_meta(store_dir, metas)
    print(f"Index listo: {len(metas)} chunks en {store_dir}")

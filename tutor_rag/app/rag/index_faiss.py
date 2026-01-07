import os, json
import numpy as np
import faiss

def _save_jsonl(path: str, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def build_faiss_index(vectors: np.ndarray, store_dir: str):
    os.makedirs(store_dir, exist_ok=True)
    vectors = vectors.astype(np.float32)
    faiss.normalize_L2(vectors)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine via vectores normalizados
    index.add(vectors)
    faiss.write_index(index, os.path.join(store_dir, "faiss.index"))

def load_faiss_index(store_dir: str):
    return faiss.read_index(os.path.join(store_dir, "faiss.index"))

def save_meta(store_dir: str, metas: list[dict]):
    _save_jsonl(os.path.join(store_dir, "meta.jsonl"), metas)

def load_meta(store_dir: str) -> list[dict]:
    return _load_jsonl(os.path.join(store_dir, "meta.jsonl"))

def search(index, query_vec: np.ndarray, k: int):
    q = query_vec.astype(np.float32)[None, :]
    faiss.normalize_L2(q)
    scores, ids = index.search(q, k)
    return scores[0], ids[0]

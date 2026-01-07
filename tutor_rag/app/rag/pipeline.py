import numpy as np
from app.llm.client import LLMClient
from app.rag.index_faiss import load_faiss_index, load_meta, search

SYSTEM_TUTOR = (
    "Eres un tutor. Responde SOLO usando el CONTEXTO. "
    "Si no alcanza, dilo y especifica qué falta. "
    "Cita fuentes como [1], [2]..."
)

def answer(question: str, llm: LLMClient, store_dir: str, top_k: int = 5) -> str:
    index = load_faiss_index(store_dir)
    metas = load_meta(store_dir)

    qv = llm.embed(question)
    scores, ids = search(index, qv, top_k)

    ctx_blocks = []
    for i, idx in enumerate(ids):
        if idx == -1:
            continue
        m = metas[idx]
        ctx_blocks.append(f"[{i+1}] ({m['source']})\n{m['text']}")

    context = "\n\n".join(ctx_blocks) if ctx_blocks else "(sin contexto recuperado)"

    messages = [
        {"role": "system", "content": SYSTEM_TUTOR},
        {"role": "user", "content": f"CONTEXTO:\n{context}\n\nPREGUNTA:\n{question}\n\nRESPUESTA:"}
    ]
    return llm.chat(messages, temperature=0.2)

import os, glob
import yaml

def load_documents(content_dir: str) -> list[dict]:
    items = []
    for path in glob.glob(os.path.join(content_dir, "**/*"), recursive=True):
        if os.path.isdir(path):
            continue
        if path.endswith((".md", ".txt")):
            with open(path, "r", encoding="utf-8") as f:
                items.append({"source": path, "text": f.read()})
        elif path.endswith((".yaml", ".yml")):
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            text = yaml.dump(data, allow_unicode=True)
            items.append({"source": path, "text": text})
    return items

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i+chunk_size])
        i += max(1, chunk_size - overlap)
    return [c.strip() for c in out if c.strip()]

import typer
from dotenv import load_dotenv
from app.config import load_settings
from app.llm.providers import make_llm
from app.rag.build_index import build as build_index
from app.rag.pipeline import answer as rag_answer

app = typer.Typer()

@app.command()
def index():
    load_dotenv()
    s = load_settings()
    llm = make_llm(s)
    build_index(s.content_dir, s.store_dir, llm)

@app.command()
def ask(q: str):
    load_dotenv()
    s = load_settings()
    llm = make_llm(s)
    print(rag_answer(q, llm, s.store_dir, top_k=s.top_k))

if __name__ == "__main__":
    app()

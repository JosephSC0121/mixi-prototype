from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Settings:
    provider: str              
    base_url: str
    api_key: str | None
    chat_model: str
    embed_model: str
    store_dir: str = "store"
    content_dir: str = "content"
    top_k: int = 5

def load_settings() -> Settings:
    provider = os.getenv("PROVIDER", "ollama").lower()

    if provider == "fireworks":
        return Settings(
            provider="fireworks",
            base_url=os.getenv("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1"),
            api_key=os.getenv("FIREWORKS_API_KEY"),
            chat_model=os.getenv("CHAT_MODEL", "accounts/fireworks/models/llama-v3p1-8b-instruct"),
            embed_model=os.getenv("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5"),
        )

    return Settings(
        provider="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("OLLAMA_API_KEY"),  
        chat_model=os.getenv("CHAT_MODEL", "llama3.2:3b-instruct"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
    )

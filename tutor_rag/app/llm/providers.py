from app.config import Settings
from app.llm.client import LLMClient

def make_llm(settings: Settings) -> LLMClient:
    return LLMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        chat_model=settings.chat_model,
        embed_model=settings.embed_model,
    )

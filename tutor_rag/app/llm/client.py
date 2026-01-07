from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
from openai import OpenAI

Message = Dict[str, str]  # {"role": "system|user|assistant", "content": "..."}

@dataclass
class LLMClient:
    base_url: str
    api_key: Optional[str]
    chat_model: str
    embed_model: str

    def __post_init__(self):
        # OpenAI SDK (Fireworks u Ollama OpenAI-compat)
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
        )

    def embed(self, text: str) -> np.ndarray:
        # /v1/embeddings OpenAI-compatible
        resp = self._client.embeddings.create(model=self.embed_model, input=text)
        vec = np.array(resp.data[0].embedding, dtype=np.float32)
        return vec

    def chat(self, messages: List[Message], temperature: float = 0.2) -> str:
        # /v1/chat/completions OpenAI-compatible
        resp = self._client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=temperature,
        )
        return resp.choices[0].message.content

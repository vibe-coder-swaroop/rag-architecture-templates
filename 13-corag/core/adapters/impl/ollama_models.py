from __future__ import annotations

import httpx

from ..base import ChatLLM, Embedder, LLMResult


class OllamaChat(ChatLLM):
    def __init__(self, name: str, base_url: str = "http://localhost:11434") -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")

    def complete(self, system, messages, max_tokens=700, temperature=0.0) -> LLMResult:
        payload = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        with httpx.Client(timeout=120) as client:
            r = client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        return LLMResult(
            text=data.get("message", {}).get("content", ""),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            cost_usd=0.0,
        )


class OllamaEmbed(Embedder):
    def __init__(self, name: str, base_url: str = "http://localhost:11434") -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.dim = 768

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=120) as client:
            for text in texts:
                r = client.post(f"{self.base_url}/api/embeddings", json={"model": self.name, "prompt": text})
                r.raise_for_status()
                vectors.append(r.json()["embedding"])
        if vectors:
            self.dim = len(vectors[0])
        return vectors

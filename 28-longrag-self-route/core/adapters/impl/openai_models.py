from __future__ import annotations

from ..base import ChatLLM, Embedder, Entailment, LLMResult

PRICES_PER_MTOK = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "text-embedding-3-small": (0.02, 0.0),
}


def _cost(model: str, inp: int, out: int) -> float | None:
    price = PRICES_PER_MTOK.get(model)
    if not price:
        return None
    return round(inp / 1e6 * price[0] + out / 1e6 * price[1], 6)


class OpenAIChat(ChatLLM):
    def __init__(self, name: str, api_key: str | None = None, base_url: str | None = None) -> None:
        from openai import OpenAI  # imported lazily so the package stays optional

        self.name = name
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def complete(self, system, messages, max_tokens=700, temperature=0.0) -> LLMResult:
        resp = self._client.chat.completions.create(
            model=self.name,
            messages=[{"role": "system", "content": system}, *messages],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        usage = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
            cost_usd=_cost(self.name, getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0)),
        )

    def stream(self, system, messages, max_tokens=700, temperature=0.0):
        stream = self._client.chat.completions.create(
            model=self.name,
            messages=[{"role": "system", "content": system}, *messages],
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class OpenAIEmbed(Embedder):
    def __init__(self, name: str, api_key: str | None = None, base_url: str | None = None) -> None:
        from openai import OpenAI

        self.name = name
        self.dim = 1536
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self.name, input=texts)
        vectors = [d.embedding for d in resp.data]
        if vectors:
            self.dim = len(vectors[0])
        return vectors


class LLMJudgeEntailment(Entailment):
    """Entailment via an LLM judge, used when no NLI cross-encoder is available."""

    def __init__(self, llm: ChatLLM) -> None:
        self.name = f"judge:{llm.name}"
        self._llm = llm

    def entails(self, premise: str, hypothesis: str) -> float:
        system = (
            "TASK: JUDGE\n"
            "Return only a number between 0 and 1: how fully the PREMISE supports the HYPOTHESIS.\n"
            f"PREMISE:\n{premise}\nHYPOTHESIS follows in the user message."
        )
        out = self._llm.complete(system, [{"role": "user", "content": hypothesis}], max_tokens=8)
        try:
            return max(0.0, min(1.0, float(out.text.strip().split()[0])))
        except (ValueError, IndexError):
            return 0.0

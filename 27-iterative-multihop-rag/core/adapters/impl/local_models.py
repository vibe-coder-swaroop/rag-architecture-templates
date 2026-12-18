from __future__ import annotations

from ..base import Embedder, Entailment, Reranker


class SentenceTransformerEmbed(Embedder):
    def __init__(self, name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = name
        self._model = SentenceTransformer(name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.encode(texts, normalize_embeddings=True)]


class CrossEncoderReranker(Reranker):
    def __init__(self, name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.name = name
        self._model = CrossEncoder(name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        raw = self._model.predict([(query, p) for p in passages])
        return [float(x) for x in raw]


class CrossEncoderNLI(Entailment):
    def __init__(self, name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.name = name
        self._model = CrossEncoder(name)

    def entails(self, premise: str, hypothesis: str) -> float:
        import math

        scores = self._model.predict([(premise, hypothesis)])[0]
        values = list(scores) if hasattr(scores, "__iter__") else [scores]
        if len(values) == 3:  # contradiction, entailment, neutral
            exps = [math.exp(float(v)) for v in values]
            total = sum(exps) or 1.0
            return exps[1] / total
        return float(values[0])

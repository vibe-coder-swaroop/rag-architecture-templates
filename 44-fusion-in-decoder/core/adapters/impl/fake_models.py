"""Deterministic offline implementations used by default and by every test.

The fake chat model is not a language model: it is a small, rule-driven engine that
performs the jobs the pipeline asks of it (answer from context with citations, rewrite a
follow-up, grade evidence, route a query, split an answer into claims, judge support,
write SQL for the demo schema). It is deterministic, which makes evals reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

from ..base import ChatLLM, Embedder, Entailment, LLMResult, Reranker

# A retrieved passage is treated as relevant when this share of the question
# tokens also appear in it. The grader and the answer path must agree, so
# they share one constant.
RELEVANCE_THRESHOLD = 0.34

STOPWORDS = {
    "a", "an", "the", "of", "to", "for", "and", "or", "is", "are", "was", "were", "be",
    "in", "on", "at", "by", "with", "what", "which", "who", "how", "when", "where", "do",
    "does", "did", "can", "i", "we", "you", "it", "that", "this", "about", "from", "our",
    "my", "me", "please", "tell", "show", "give",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-/\.]*", text.lower()) if t not in STOPWORDS]


def _hash_float(token: str, slot: int) -> float:
    h = hashlib.sha1(f"{token}:{slot}".encode()).digest()
    return (int.from_bytes(h[:4], "big") / 2**32) * 2 - 1


class FakeEmbedder(Embedder):
    """Hashed bag-of-words embedding: stable, language-agnostic, no downloads."""

    def __init__(self, name: str = "fake-embed", dim: int = 256) -> None:
        self.name = name
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = tokenize(text)
            for token in tokens:
                idx = int(hashlib.sha1(token.encode()).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
                vec[(idx * 7 + 13) % self.dim] += _hash_float(token, 1) * 0.35
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FakeReranker(Reranker):
    """Token-overlap scorer with a bonus for exact code-like tokens."""

    def __init__(self, name: str = "fake-rerank") -> None:
        self.name = name

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokenize(query))
        codes = {t for t in q if re.search(r"\d", t) and len(t) > 3}
        scores = []
        for passage in passages:
            p = set(tokenize(passage))
            if not q:
                scores.append(0.0)
                continue
            overlap = len(q & p) / len(q)
            bonus = 0.5 * len(codes & p)
            scores.append(min(1.0, overlap + bonus))
        return scores


class FakeEntailment(Entailment):
    def __init__(self, name: str = "fake-nli") -> None:
        self.name = name

    def entails(self, premise: str, hypothesis: str) -> float:
        h = set(tokenize(hypothesis))
        p = set(tokenize(premise))
        if not h:
            return 0.0
        covered = len(h & p) / len(h)
        numbers_h = set(re.findall(r"\d[\d,\.]*", hypothesis))
        numbers_p = set(re.findall(r"\d[\d,\.]*", premise))
        if numbers_h and not numbers_h <= numbers_p:
            covered *= 0.3
        return round(min(1.0, covered), 4)


class FakeChat(ChatLLM):
    """Rule-driven stand-in that honours the task markers used by the core prompts."""

    def __init__(self, name: str = "fake-chat") -> None:
        self.name = name

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _blocks(system: str) -> list[tuple[str, str]]:
        return re.findall(r"\[(c\d+)\]\s*(.*?)(?=\n\[c\d+\]|\Z)", system, flags=re.S)

    @staticmethod
    def _sentences(text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if len(p.strip()) > 2]

    def _answer_from_context(self, system: str, question: str) -> str:
        blocks = self._blocks(system)
        if not blocks:
            return "NO_CONTEXT"
        q = set(tokenize(question))
        scored: list[tuple[float, str, str]] = []
        for cid, body in blocks:
            for sentence in self._sentences(body):
                s = set(tokenize(sentence))
                if not s:
                    continue
                overlap = len(q & s) / (len(q) or 1)
                scored.append((overlap, sentence, cid))
        scored.sort(key=lambda x: (-x[0], x[2]))
        # Only answer from sentences that actually overlap the question. If
        # nothing overlaps, the retrieved context does not contain the answer
        # and the correct behaviour is to refuse rather than quote the least
        # unrelated passage.
        picked = [s for s in scored[:3] if s[0] >= RELEVANCE_THRESHOLD]
        if not picked:
            return "NO_CONTEXT"
        return " ".join(f"{sentence} [{cid}]" for _, sentence, cid in picked)

    # -- interface -------------------------------------------------------
    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> LLMResult:
        user = messages[-1]["content"] if messages else ""
        task = ""
        m = re.search(r"TASK:\s*([A-Z_]+)", system)
        if m:
            task = m.group(1)

        if task == "REWRITE":
            text = self._rewrite(system, user)
        elif task == "GRADE":
            text = self._grade(system, user)
        elif task == "ROUTE":
            text = self._route(user)
        elif task == "CLAIMS":
            text = self._claims(user)
        elif task == "JUDGE":
            text = self._judge(system, user)
        elif task == "SQL":
            text = self._sql(system, user)
        elif task == "SUMMARY":
            text = " ".join(self._sentences(user)[:2]) or "No summary."
        else:
            text = self._answer_from_context(system, user)

        in_tok = max(1, len(system.split()) + len(user.split()))
        out_tok = max(1, len(text.split()))
        return LLMResult(text=text, input_tokens=in_tok, output_tokens=out_tok, cost_usd=0.0)

    # -- task implementations -------------------------------------------
    def _rewrite(self, system: str, user: str) -> str:
        history = re.search(r"HISTORY:\n(.*?)\nFOLLOW_UP", system, flags=re.S)
        if not history:
            return user
        prev = history.group(1)
        subjects = re.findall(r"\b(NF-\d{4}-[A-Z]|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\b", prev)
        pronouny = re.search(r"\b(it|they|that|those|this|them|its|the price|the cost)\b", user, re.I)
        if pronouny and subjects:
            subject = subjects[-1]
            return re.sub(r"\b(it|they|that|those|this|them|its)\b", subject, user, flags=re.I)
        if pronouny and not subjects:
            return user
        return user

    def _grade(self, system: str, user: str) -> str:
        blocks = self._blocks(system)
        if not blocks:
            return json.dumps({"sufficient": False, "missing": "no evidence retrieved"})
        q = set(tokenize(user))
        best = 0.0
        for _, body in blocks:
            b = set(tokenize(body))
            best = max(best, len(q & b) / (len(q) or 1))
        return json.dumps(
            {
                "sufficient": best >= RELEVANCE_THRESHOLD,
                "missing": "" if best >= RELEVANCE_THRESHOLD else "key terms not covered",
            }
        )

    def _route(self, user: str) -> str:
        low = user.lower()
        sql_markers = ("how many", "total", "sum", "average", "revenue", "orders", "top ", "count")
        if any(k in low for k in sql_markers):
            return "sql"
        if " and " in low or low.count("?") > 1 or "compare" in low:
            return "multi_source"
        if low.strip() in {"hi", "hello", "thanks", "thank you"}:
            return "no_retrieval"
        return "single_source"

    def _claims(self, user: str) -> str:
        # Citation markers are stripped here: the verifier matches every claim
        # against the full evidence set, so per-claim markers carry no extra
        # signal and would only dilute the entailment score.
        claims = []
        for sentence in self._sentences(re.sub(r"\[c\d+\]", "", user)):
            claims.append(sentence)
        return json.dumps(claims)

    def _judge(self, system: str, user: str) -> str:
        premise = re.search(r"PREMISE:\n(.*?)\nHYPOTHESIS", system, flags=re.S)
        prem = premise.group(1) if premise else ""
        return str(FakeEntailment().entails(prem, user))

    def _sql(self, system: str, user: str) -> str:
        low = user.lower()
        if "employee" in low or "salary" in low:
            return "SELECT name, salary FROM employees"
        if "update" in low or "delete " in low or "drop" in low:
            return "UPDATE orders SET status = 'paid'"
        if "how many customers" in low:
            return "SELECT COUNT(*) AS n FROM customers"
        if "how many orders" in low:
            return "SELECT COUNT(*) AS n FROM orders"
        if "how many products" in low:
            return "SELECT COUNT(*) AS n FROM products"
        if "unpaid" in low or "outstanding" in low:
            return "SELECT COUNT(*) AS n FROM invoices WHERE paid = 0"
        if "total revenue" in low or "revenue" in low:
            return "SELECT ROUND(SUM(amount), 2) AS revenue FROM invoices WHERE paid = 1"
        if "top" in low and "product" in low:
            return (
                "SELECT p.name, SUM(oi.quantity) AS units FROM order_items oi "
                "JOIN products p ON p.id = oi.product_id GROUP BY p.name ORDER BY units DESC LIMIT 5"
            )
        if "country" in low:
            return "SELECT country, COUNT(*) AS n FROM customers GROUP BY country ORDER BY n DESC"
        if "average order" in low:
            return "SELECT ROUND(AVG(total), 2) AS avg_total FROM orders"
        return "SELECT COUNT(*) AS n FROM orders"

from dataclasses import dataclass


@dataclass
class Limits:
    max_steps: int
    max_retries: int
    max_tokens: int
    steps: int = 0
    retries: int = 0
    tokens: int = 0

    def step(self, tokens: int = 0) -> bool:
        self.steps += 1
        self.tokens += tokens
        return self.steps <= self.max_steps and self.tokens <= self.max_tokens

    def retry(self) -> bool:
        self.retries += 1
        return self.retries <= self.max_retries

PRICES_PER_MILLION = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}


def estimate(model: str, input_tokens: int, output_tokens: int = 0) -> float | None:
    price = PRICES_PER_MILLION.get(model)
    if price is None:
        return None
    return round(
        input_tokens / 1_000_000 * price["input"]
        + output_tokens / 1_000_000 * price["output"],
        6,
    )

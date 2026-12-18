from __future__ import annotations

from .loaders import Page

ROUTES = ("clean_text", "table", "scan", "figure_heavy")


def classify(page: Page) -> str:
    """Route a page: explicit kind wins, otherwise infer from content."""
    if page.kind == "table" or page.rows:
        return "table"
    if page.kind == "scan" or (not page.text.strip() and not page.rows):
        return "scan"
    if page.kind == "figure":
        return "figure_heavy"
    return "clean_text"


def triage(pages: list[Page]) -> dict[str, list[Page]]:
    buckets: dict[str, list[Page]] = {route: [] for route in ROUTES}
    for page in pages:
        buckets[classify(page)].append(page)
    return buckets

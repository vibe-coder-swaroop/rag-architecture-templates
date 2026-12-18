from __future__ import annotations

from pathlib import Path


def write_report(path: str, title: str, config_hash: str, metrics: dict, failures: list[dict]) -> None:
    lines = [
        f"# {title}",
        "",
        f"Config hash: `{config_hash}`",
        "",
        "## Metrics",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key, value in metrics.items():
        lines.append(f"| {key} | {value:.4f} |" if isinstance(value, float) else f"| {key} | {value} |")
    lines += ["", "## Failed questions", ""]
    if failures:
        for item in failures:
            lines += [
                f"### {item.get('question', 'unknown')}",
                "",
                f"- reason: {item.get('reason', 'failed')}",
                f"- retrieved: `{item.get('retrieved', [])}`",
                "",
            ]
    else:
        lines.append("None.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")

"""Document loaders.

Reads plain text, Markdown, HTML, PDF, DOCX and CSV into Document objects.
PDF and DOCX need optional extras (see requirements.txt); when they are not
installed the loader reports the file as skipped rather than crashing the run.
"""

from __future__ import annotations

import html as html_module
import re
from pathlib import Path
from typing import Iterable

from naive_rag.schemas import Document

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".json", ".yaml", ".yml"}
HTML_SUFFIXES = {".html", ".htm"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}

# Directories never worth indexing.
SKIP_DIRS = {
    ".git", ".github", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".idea",
}


def load_file(path: Path) -> Document:
    """Load a single file into a Document.

    Raises:
        ValueError: If the file type is unsupported or a required extra is
            missing.
    """
    suffix = path.suffix.lower()

    if suffix in TEXT_SUFFIXES:
        return Document(text=path.read_text(encoding="utf-8", errors="replace"), source=str(path))

    if suffix in HTML_SUFFIXES:
        raw = path.read_text(encoding="utf-8", errors="replace")
        return Document(text=strip_html(raw), source=str(path))

    if suffix in PDF_SUFFIXES:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ValueError(
                "PDF support requires the optional 'pdf' extra: pip install 'pypdf'"
            ) from exc
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return Document(
            text="\n\n".join(pages),
            source=str(path),
            metadata={"pages": len(pages), "type": "pdf"},
        )

    if suffix in DOCX_SUFFIXES:
        try:
            import docx  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ValueError(
                "DOCX support requires the optional 'docx' extra: pip install 'python-docx'"
            ) from exc
        document = docx.Document(str(path))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        return Document(text=text, source=str(path), metadata={"type": "docx"})

    raise ValueError(f"Unsupported file type: {suffix or path.name}")


def strip_html(raw: str) -> str:
    """Remove tags and collapse whitespace, keeping readable text."""
    raw = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", raw)
    text = html_module.unescape(text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def iter_files(paths: Iterable[str]) -> tuple[list[Path], list[str]]:
    """Expand paths into a list of readable files plus a list of skips.

    Accepts individual files and directories. Directories are walked
    recursively, skipping hidden and common build directories.
    """
    files: list[Path] = []
    skipped: list[str] = []

    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if not child.is_file():
                    continue
                if any(part in SKIP_DIRS or part.startswith(".") for part in child.parts):
                    continue
                files.append(child)
        else:
            skipped.append(raw)

    return files, skipped


def load_paths(paths: Iterable[str]) -> tuple[list[Document], list[str]]:
    """Load every readable document under the given paths.

    Returns:
        A tuple of (documents, skipped) where skipped lists paths that could
        not be read or whose type is unsupported.
    """
    files, skipped = iter_files(paths)
    documents: list[Document] = []

    for file in files:
        try:
            document = load_file(file)
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
            skipped.append(f"{file} ({exc})")
            continue
        if document.text.strip():
            documents.append(document)
        else:
            skipped.append(f"{file} (empty)")

    return documents, skipped

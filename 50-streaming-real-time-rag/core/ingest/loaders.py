from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".md", ".txt", ".json", ".csv", ".html", ".pdf", ".docx", ".pptx"}


@dataclass
class Page:
    number: int
    text: str
    kind: str = "text"  # text | table | scan | figure
    table_label: str | None = None
    rows: list[list[str]] = field(default_factory=list)


@dataclass
class LoadedDoc:
    doc_id: str
    path: str
    doc_type: str
    pages: list[Page]
    date: str | None = None
    tenant_id: str = "default"
    acl: list[str] = field(default_factory=lambda: ["all"])


def _doc_type_from_path(path: Path) -> str:
    for part in reversed(path.parts[:-1]):
        if part in {"handbook", "catalogue", "sops", "memos", "tables", "scans", "slides", "compliance", "web"}:
            return part
    return "doc"


def _load_json_doc(path: Path) -> list[Page]:
    """Synthetic docs are JSON-described so tables and scans work without binary parsers."""
    data = json.loads(path.read_text(encoding="utf-8"))
    pages: list[Page] = []
    for i, page in enumerate(data.get("pages", []), start=1):
        pages.append(
            Page(
                number=page.get("page", i),
                text=page.get("text", ""),
                kind=page.get("kind", "text"),
                table_label=page.get("table_label"),
                rows=page.get("rows", []),
            )
        )
    return pages


def _load_pdf(path: Path) -> list[Page]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [Page(1, path.read_text(encoding="utf-8", errors="ignore"), "text")]
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            pages.append(Page(i, text, "text" if text else "scan"))
    return pages


def _load_docx(path: Path) -> list[Page]:
    try:
        import docx
    except ImportError:
        return [Page(1, path.read_text(encoding="utf-8", errors="ignore"))]
    document = docx.Document(str(path))
    return [Page(1, "\n".join(p.text for p in document.paragraphs))]


def _load_pptx(path: Path) -> list[Page]:
    try:
        from pptx import Presentation
    except ImportError:
        return [Page(1, path.read_text(encoding="utf-8", errors="ignore"))]
    prs = Presentation(str(path))
    pages = []
    for i, slide in enumerate(prs.slides, start=1):
        text = "\n".join(s.text for s in slide.shapes if hasattr(s, "text"))
        pages.append(Page(i, text, "figure" if not text.strip() else "text"))
    return pages


def load_file(path: Path, tenant_id: str = "default", acl: list[str] | None = None) -> LoadedDoc | None:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        return None
    if suffix == ".json":
        pages = _load_json_doc(path)
    elif suffix == ".pdf":
        pages = _load_pdf(path)
    elif suffix == ".docx":
        pages = _load_docx(path)
    elif suffix == ".pptx":
        pages = _load_pptx(path)
    else:
        pages = [Page(1, path.read_text(encoding="utf-8", errors="ignore"))]

    date = None
    stem = path.stem
    if len(stem) >= 7 and stem[:4].isdigit() and stem[4] == "-":
        date = stem[:7] + "-01"
    return LoadedDoc(
        doc_id=str(path),
        path=str(path),
        doc_type=_doc_type_from_path(path),
        pages=pages,
        date=date,
        tenant_id=tenant_id,
        acl=acl or ["all"],
    )


def load_dir(root: str | Path, tenant_id: str = "default", acl: list[str] | None = None) -> list[LoadedDoc]:
    docs: list[LoadedDoc] = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            doc = load_file(path, tenant_id=tenant_id, acl=acl)
            if doc:
                docs.append(doc)
    return docs

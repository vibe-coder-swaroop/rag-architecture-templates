from __future__ import annotations

from pathlib import Path

from ..ingest.pipeline import IngestPipeline
from ..store.base import VectorStore
from ..verify.audit import AuditStore


class TenantManager:
    def __init__(self, pipeline: IngestPipeline, store: VectorStore, root: str, audit: AuditStore | None = None) -> None:
        self.pipeline = pipeline
        self.store = store
        self.root = Path(root)
        self.audit = audit

    def sync(self, tenant_id: str, acl: list[str] | None = None):
        path = self.root / tenant_id
        return self.pipeline.ingest_path(path, tenant_id=tenant_id, acl=acl or ["all"])

    def offboard(self, tenant_id: str) -> dict:
        vectors = self.store.delete_tenant(tenant_id)
        audit_rows = self.audit.delete_tenant(tenant_id) if self.audit else 0
        token_map = self.root / tenant_id / ".pii_tokens"
        if token_map.exists():
            token_map.unlink()
        return {"tenant_id": tenant_id, "vectors_deleted": vectors, "audit_rows_deleted": audit_rows}

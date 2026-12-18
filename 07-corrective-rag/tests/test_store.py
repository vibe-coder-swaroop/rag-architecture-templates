from core.adapters.impl.fake_models import FakeEmbedder
from core.store.base import Chunk, Filters
from core.store.memory_store import MemoryStore


def test_store_filters_tenant_before_ranking():
    embed = FakeEmbedder()
    store = MemoryStore("test", embed.dim)
    chunks = [
        Chunk("a", "secret rebate 7 percent", "a", "a.md", tenant_id="acme"),
        Chunk("b", "secret rebate 11 percent", "b", "b.md", tenant_id="beta"),
    ]
    store.upsert(chunks, embed.embed([c.text for c in chunks]))
    hits = store.dense_search(embed.embed(["secret rebate"])[0], 5, Filters(tenant_id="beta"))
    assert [h.chunk.tenant_id for h in hits] == ["beta"]


def test_delete_tenant():
    embed = FakeEmbedder()
    store = MemoryStore("test", embed.dim)
    chunk = Chunk("a", "text", "a", "a.md", tenant_id="acme")
    store.upsert([chunk], embed.embed([chunk.text]))
    assert store.delete_tenant("acme") == 1
    assert store.count("acme") == 0

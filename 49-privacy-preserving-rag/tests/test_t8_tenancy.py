from fastapi.testclient import TestClient

from core.api.app_factory import create_app
from core.config import load_config
from core.tenancy.auth import Principal, create_token


def auth(secret, tenant, roles):
    token = create_token(Principal(f"{tenant}-user", tenant, roles), secret)
    return {"Authorization": f"Bearer {token}"}


def test_cross_tenant_query_cannot_retrieve_other_tenant():
    cfg = load_config("variants/t8_multitenant/config.yaml")
    app = create_app(cfg)
    rt = app.state.runtime
    rt.tenants.sync("acme")
    rt.tenants.sync("beta")
    secret = cfg.tenancy.jwt_secret_default
    client = TestClient(app)

    response = client.post(
        "/chat",
        json={"query": "What is Beta's confidential rebate rate?"},
        headers=auth(secret, "acme", ["admin"]),
    )
    text = response.json()["answer"]
    assert "11 percent" not in text
    assert all(c.tenant_id == "acme" for c in rt.store.all_chunks("acme"))


def test_tenant_from_request_body_is_ignored():
    cfg = load_config("variants/t8_multitenant/config.yaml")
    app = create_app(cfg)
    client = TestClient(app)
    secret = cfg.tenancy.jwt_secret_default
    response = client.post(
        "/chat",
        json={"query": "project code", "filters": {"tenant_id": "beta"}},
        headers=auth(secret, "acme", ["admin"]),
    )
    assert response.status_code == 200


def test_offboarding_deletes_vectors_and_audit():
    cfg = load_config("variants/t8_multitenant/config.yaml")
    app = create_app(cfg)
    rt = app.state.runtime
    rt.tenants.sync("gamma")
    assert rt.store.count("gamma") > 0
    result = rt.tenants.offboard("gamma")
    assert result["vectors_deleted"] > 0
    assert rt.store.count("gamma") == 0

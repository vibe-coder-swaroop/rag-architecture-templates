from ..store.base import Filters
from .auth import Principal


def retrieval_filters(principal: Principal, **kwargs) -> Filters:
    # Tenant and roles come only from the verified JWT principal.
    roles = list(principal.roles)
    if "admin" in roles:
        roles.extend(["staff", "admin"])
    return Filters(tenant_id=principal.tenant_id, roles=roles, **kwargs)

# T8 Operations Runbook

## Onboard

1. Create `data/generated/northwind/tenants/<tenant-id>/`.
2. Put source documents in that directory.
3. Issue a JWT whose `tenant_id` is the new tenant and whose role includes `admin`.
4. Call `POST /admin/tenants/<tenant-id>/sync`.
5. Confirm `/health` and make a known-answer query.

## Offboard

1. Authenticate as the tenant administrator.
2. Call `DELETE /admin/tenants/<tenant-id>`.
3. Confirm `vectors_deleted` and `audit_rows_deleted`.
4. Verify `store.count(<tenant-id>) == 0`.
5. Revoke all outstanding JWTs by rotating the JWT secret if immediate revocation is required.

## Key rotation

1. Generate a 32-byte random JWT secret.
2. Set `JWT_SECRET` and restart the service.
3. Reissue every active JWT.
4. If an encrypted PII token map is added, decrypt using the old Fernet key, encrypt
   using the new key, replace the map atomically, then delete the old key.

# 17 Security and Secrets

## Secret policy

Never commit:

- passwords
- API keys
- private SSH keys
- tokens
- HPC account credentials
- object-store access keys
- database URLs with real passwords

## Secret access

Production code reads secrets from environment variables or approved secret managers. The project may later add Vault, cloud secret manager, or HPC-specific secret adapters through `chem_compute_ops`.

Provider integrations must use `SecretRef` records. A `SecretRef` stores the environment variable name, scope, description, and optional future secret-manager reference, but never the secret value. Use `.env.example` only for non-secret examples.

## Redaction

Logs and artifacts must be scanned or redacted for:

- tokens
- passwords
- private keys
- internal hostnames when configured
- personally identifying operator metadata when configured

## Real compute safety

Follow [execution scope](14_REAL_COMPUTE_AUTHORIZATION.md) and record the actual command outside the repository with credentials redacted.

## External code

When borrowing architecture or code from open-source projects:

- record the source
- check the license
- avoid copying code unless license-compatible and approved
- prefer interface inspiration over code copying

# 18 Code Style and Dependency Policy

## Python

- Python `>=3.12,<3.13`.
- Prefer Python 3.12 locally.
- Use type hints for public functions.
- Use Pydantic v2 for serialized boundary models.
- Use `Protocol` for plugin and runner interfaces.
- Keep side effects outside pure domain models.

## Package management

Use `uv` workspace. Do not add Poetry, Pipenv, Conda-lock, or ad-hoc requirements files unless an ADR changes this.

## CLI

Use Typer for the public CLI package.

## Formatting and linting

Use Ruff for linting/import sorting. Use mypy for static checks.

## Dependency admission

Apply the [research and reuse policy](23_OPEN_SOURCE_REUSE_POLICY.md). For an added dependency explain the capability gap, owning package, deployment and license implications in the existing change summary. Check the supported versions and any effect on real computation, storage or secrets. Update the owning package metadata, workspace lockfile and affected distribution requirements. A method citation alone does not add a dependency.

## Optional dependencies

Engine-specific heavy dependencies must be optional or package-local. Import them lazily when possible and test that unrelated Chem Compute operations still work when an optional package is absent.

## Generated code

Generated code must be marked, reproducible, and excluded from manual editing unless documented.

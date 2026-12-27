# AGENTS.md for chem_compute_core

## Package responsibility

Core contracts, models, and registries.

## Rules

- Follow root `AGENTS.md` first.
- Do not create duplicate common infrastructure.
- Do not import from sibling engine packages unless this package is `chem_compute_campaign` and the import is through approved plugin interfaces.
- Do not import from `tools`, `examples`, `docs`, or legacy packages.
- Record changes in the commit and final report as specified in the root AGENTS.md.

## Validation

Follow the [shared validation scope](../../CONTRIBUTING.md#验证范围与覆盖率).
Reproduce locally and run the affected tests, callers and boundary cases first.
Coordinate broader checks and root contracts once on the integrated candidate.

For metadata-only dependency adoption, include the dependency smoke test,
`uv lock --check`, touched-file Ruff and root contracts. For production changes
to shared runtime contracts, include all affected packages in integration.

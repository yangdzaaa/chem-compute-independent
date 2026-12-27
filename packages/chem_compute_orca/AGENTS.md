# chem_compute_orca

ORCA inputs, scientific parsing, recovery and project adapters. Follow root AGENTS.md.
Depend only on chem_compute_core and scientific libraries; keep execution transport in the shared runtime.
Preserve unknown input blocks and printed units. Scientific defaults must be explicit and versioned.
## Validation

Follow the [shared validation scope](../../CONTRIBUTING.md#验证范围与覆盖率).
Reproduce locally and run the affected tests, callers and boundary cases first.
Coordinate broader checks and root contracts once on the integrated candidate.

Include focused ORCA tests, touched-file Ruff and `tools/verify_repo_contracts.py`.

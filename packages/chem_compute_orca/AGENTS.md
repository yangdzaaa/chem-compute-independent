# chem_compute_orca

ORCA inputs, scientific parsing, recovery and project adapters. Follow root AGENTS.md.
Depend only on chem_compute_core and scientific libraries; keep execution transport in the shared runtime.
Preserve unknown input blocks and printed units. Scientific defaults must be explicit and versioned.
Validate with focused ORCA tests, touched-file Ruff and tools/verify_repo_contracts.py.

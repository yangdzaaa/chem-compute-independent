Repair the affected engine plugin within the scope of the reported issue.

Required reading:

- AGENTS.md
- docs/ARCHITECTURE_MAP.md
- CONTRIBUTING.md
- docs/06_ENGINE_PLUGIN_CONTRACT.md
- docs/04_PACKAGE_BOUNDARIES.md
- docs/12_VALIDATION_AND_GATE_CONTRACT.md
- target package AGENTS.md

Rules:

- Implement only engine-specific rendering/parsing/recovery/analysis.
- Use core models and protocols.
- Do not create artifact/provenance/runner/CLI systems inside the engine package.
- For real compute follow [the compute instructions](CODEX_REAL_COMPUTE_CHANGE.md).
- Keep the plugin manifest and interface tests consistent with the implementation.

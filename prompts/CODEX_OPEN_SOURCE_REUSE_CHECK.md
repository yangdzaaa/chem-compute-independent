# Codex Prompt: Open-Source Reuse Check

Use this prompt when assessing reuse for an in-scope repair.

Read:

1. `AGENTS.md`
2. `docs/ARCHITECTURE_MAP.md`
3. `CONTRIBUTING.md`
4. relevant package `AGENTS.md`

Task:

1. Define the feature precisely.
2. Search the web for mature open-source implementations, official libraries, and maintained scientific packages.
3. Check licenses and maintenance status.
4. Compare options against Chem Compute package boundaries.
5. If user-owned legacy code exists for the same feature, compare it against official/open-source/current-repo/new implementation options.
6. Prefer dependency, optional dependency, or adapter reuse over from-scratch implementation when it is the best production path.
7. Reject options that impose incompatible architecture, unknown license, poor provenance, weak maintenance, unsafe secret handling, or worse scientific traceability than another option.
8. If adopting a dependency, update the relevant `pyproject.toml` and lockfile.
9. If copying code, update notices and add an ADR or explicit task authorization.

PR report must include:

```text
Open-source reuse check performed:
Search terms:
Projects considered:
Legacy alternatives considered:
Selected option:
Selected option reason:
Reuse mode:
License evidence:
Reason for from-scratch implementation, if any:
```

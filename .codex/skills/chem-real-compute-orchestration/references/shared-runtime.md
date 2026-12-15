# Transport-independent project operations

The running Runtime provides `GET /api/projects` with per-project capabilities, and the project/action APIs. Use `chem_compute_ops.runtime_client.RuntimeClient` with the URL returned by the existing runtime connector; do not start a second server or assume a fixed port. Native clients use `chem_compute_cli.runtime_connection.connect_runtime`.

```python
from pathlib import Path
from chem_compute_cli.runtime_connection import connect_runtime

project = Path("/absolute/project")
client = connect_runtime([project], evidence_root=Path("/absolute/evidence"))
row = next(item for item in client.projects()["projects"]
           if Path(item["root"]).resolve() == project.resolve())
tasks = client.tasks(row["project_id"])
```

Inspect the returned capabilities and request contract before a write. Runtime `project_action` and `analysis` call the same public business services as the native desktop. Keep source configuration and evidence directories separate. Discovery is read-only; capability registration does not prove solver availability.

`chem-compute project <action> --request /absolute/request.json` uses the ordinary project interface. An explicitly selected installed-manager compatibility route can still use its existing MCP transport; it does not create separate scientific rules. MCP project tools and domain schemas remain valid optional adapters, with schema discovery through the router.

Sources to inspect in the repository:
- `repo:packages/chem_compute_ops/src/chem_compute_ops/runtime_client.py`
- `repo:packages/chem_compute_core/src/chem_compute_core/business_capabilities.py`
- `repo:packages/chem_compute_cli/src/chem_compute_cli/runtime_connection.py`

Scientific planning records and workflow checkpoints belong to the existing project/research services. Reuse an existing objective and task; preserve the user's goal and record uncovered branches. Do not turn planning or formal publication assessment into mandatory manual approval for ordinary calculation.

"""Fresh-process, import-only probe used by runtime parity checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import chem_mcp_server as mcp_server
from mcp_paths import PROJECT_ROOT, RUNTIME_ROOT
from runtime_parity import runtime_content_sha256

import chem_compute_core


def main(*, binding: dict[str, str] | None = None, managed: bool = False) -> int:
    router = Path(mcp_server.__file__).resolve()
    core = Path(chem_compute_core.__file__).resolve()
    if not router.is_relative_to(RUNTIME_ROOT) or not core.is_relative_to(PROJECT_ROOT / "packages"):
        raise SystemExit("runtime_probe_imported_external_checkout")
    print(
        json.dumps(
            {
                "server_version": mcp_server.runtime_server_version(),
                **({"managed_release": True} if managed and binding and
                   os.environ.get("CHEM_COMPUTE_RUNTIME_PROBE_BINDING") == "1" else {}),
                "runtime_content_sha256": runtime_content_sha256(
                    RUNTIME_ROOT, PROJECT_ROOT / "packages"
                ),
                "mcp_entrypoint": "chem-compute",
                "internal_domains": mcp_server.compute_domain_servers(),
                "router_tools": sorted(mcp_server.build_tools("compute")),
                "router_module": router.relative_to(PROJECT_ROOT).as_posix(),
                "core_module": core.relative_to(PROJECT_ROOT).as_posix(),
                **({"runtime_root": str(RUNTIME_ROOT)}
                   if os.environ.get("CHEM_COMPUTE_RUNTIME_PROBE_ORIGIN") == "1" else {}),
                **({"probed_release": binding}
                   if binding and os.environ.get("CHEM_COMPUTE_RUNTIME_PROBE_BINDING") == "1" else {}),
            },
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

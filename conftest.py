from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

# Configure historical transport fixtures before any workspace package is imported.
# Production deliberately has no personal cluster defaults.
if os.name == "posix":
    # Keep the test transport local in subprocesses as well. Explicit isolated
    # transport fixtures can still supply their own CHEM_COMPUTE_COMMAND_SSH.
    isolated_ssh = ROOT / "packages/chem_compute_core/tests/fixtures/ssh"
    if not os.access(isolated_ssh, os.X_OK):
        raise RuntimeError(f"Cannot isolate test SSH. Restore execute permission on {isolated_ssh}")
    os.environ["CHEM_COMPUTE_COMMAND_SSH"] = str(isolated_ssh)
    os.environ["PATH"] = os.pathsep.join([str(isolated_ssh.parent), os.environ.get("PATH", "")])

for key, value in {
    "CHEM_REMOTE_PROFILE_ID": "yzw-cluster",
    "CHEM_REMOTE_SSH_TARGET": "yzw-cluster",
    "CHEM_REMOTE_PROJECT_ROOT": "/home/gengzi/yzw",
    "CHEM_MLIP_RUNTIME_ROOT": "/home/gengzi/apps/mlip_runtime",
}.items():
    os.environ.setdefault(key, value)

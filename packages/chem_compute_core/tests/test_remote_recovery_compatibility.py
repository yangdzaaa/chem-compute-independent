from __future__ import annotations

import ast
import shlex

from _mcp_router_helpers import load_mcp_module


def test_generated_recovery_program_has_complete_python36_helpers(tmp_path):
    load_mcp_module("mcp_results")
    from vaspkit_remote import recovery_script

    script = recovery_script(
        {"remote_root": "/owned/project"}, {}, {}, old="/owned/project/old", new="/owned/project/new",
    )
    program = script.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    ast.parse(program, feature_version=(3, 6))
    # Exercise bundled dependencies rather than only checking syntax or names.
    program = program.rsplit("print(json.dumps(recover_on_cluster", 1)[0]
    namespace = {}
    exec(compile(program, "<remote-recovery-helpers>", "exec"), namespace)
    poscar = tmp_path / "POSCAR"
    poscar.write_text("Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nDirect\n0 0 0\n")
    assert namespace["parse_poscar"](poscar)["atom_symbols"] == ["Cu"]
    # Synthetic public metadata, with no licensed pseudopotential content.
    metadata = namespace["parse_potcar_metadata_bytes"](
        b"TITEL = PAW_PBE Cu 01Jan2000\nEnd of Dataset\n",
    )
    assert metadata["symbols"] == ["Cu"]
    assert shlex.split(script.splitlines()[1])[0] == "python3"

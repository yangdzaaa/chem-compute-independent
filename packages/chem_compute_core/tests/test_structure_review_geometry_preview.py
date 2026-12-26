"""Exercise the opt-in, unsigned workflow through the source MCP transport."""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import sys
from contextlib import contextmanager
from io import BytesIO

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_request,
    start_mcp_server,
)
from ase import Atoms
from ase.constraints import FixAtoms, FixScaled
from ase.io import write
from jsonschema import validate
from PIL import Image
from test_modeling_offline_handoffs import _example
from tools.mcp.structure_review_runtime_acceptance_protocol import (
    StructureReviewDeploymentError,
    _validate_installed_mcp_prepare_response,
)

_PREPARE = "structure_review_prepare_vasp"


@contextmanager
def _preview_router(root):
    proc = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root),
        "CHEM_COMPUTE_PYTHON_MAIN": sys.executable,
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_STRUCTURE_REVIEW_CONFIG": str(root / "absent.json"),
        "CHEM_COMPUTE_STRUCTURE_REVIEW_IDENTITY": str(root / "absent-identity.json"),
        "CHEM_COMPUTE_STRUCTURE_REVIEW_SERVICE_FACTORY": "",
    })
    sequence = itertools.count(2)

    def invoke(name, arguments):
        spec = call_mcp_tool(proc, "chem_compute_list_tools", {
            "server": "structure", "tool": name, "detail": "input",
        }, next(sequence))
        [tool] = spec["tools"]
        assert tool["name"] == name
        validate(arguments, tool["inputSchema"])
        response = mcp_request(proc, {
            "jsonrpc": "2.0", "id": next(sequence), "method": "tools/call",
            "params": {"name": "chem_compute_call_tool", "arguments": {
                "server": "structure", "tool": name, "arguments": arguments,
            }},
        })
        result = response["result"]
        envelope = json.loads(result["content"][0]["text"])
        assert envelope == result["structuredContent"]
        return response, envelope.get("result") or envelope

    try:
        initialize_mcp(proc)
        assert "structure" in call_mcp_tool(
            proc, "chem_compute_list_servers", {"compact": True}, next(sequence)
        )["servers"]
        yield invoke
    finally:
        proc.stdin.close()
        proc.wait(timeout=15)


def _sample(root):
    folder = root / "copper"
    folder.mkdir()
    atoms = Atoms(
        "Cu3CO", positions=[[3.6, 3.4, 6], [1.6, 2, 6], [5, 1, 6],
                            [3.6, 3.4, 7.8], [3.6, 3.4, 8.94]],
        cell=[[7.2, 0, 0], [2.4, 6.8, 0], [3, 0, 20]], pbc=True,
        constraint=[FixAtoms([0]), FixScaled(1, [False, True, True])],
    )
    scaled = atoms.get_scaled_positions()
    scaled[1, 0] = -2e-12
    atoms.set_scaled_positions(scaled)
    write(folder / "POSCAR", atoms, format="vasp", direct=True)
    return folder / "POSCAR"


def _check_preview(response, result):
    assert result["status"] == "geometry_preview", result.get("blockers")
    assert result["qualification_ceiling"] == "unsigned_geometry_only"
    for key in ("execution_authorized", "materialization_permitted", "runner_dispatch_permitted",
                "scientific_success", "claim_release_performed", "capability_promotion_performed"):
        assert result[key] is False
    for key in ("preparation_ref", "review_receipt_ref", "review_receipt", "outcome"):
        assert result[key] is None
    assert "__mcp_content__" not in result
    with pytest.raises(StructureReviewDeploymentError, match="status mismatch"):
        _validate_installed_mcp_prepare_response(response)
    geometry = result["geometry"]
    assert geometry["parsers"] == ["ovito", "ase", "pymatgen"]
    assert geometry["constraint_parsers"] == ["ase", "pymatgen"]
    blocks = response["result"]["content"][1:]
    assert len(blocks) == len({item["backend_id"] for item in geometry["images"]}) == 2
    for block, item in zip(blocks, geometry["images"], strict=True):
        assert block["type"] == "image" and block["mimeType"] == "image/png"
        assert block["_meta"] == item
        assert item["layout"] == [["TOP", "SIDE-U"], ["SIDE-V", "OBLIQUE"]]
        png = base64.b64decode(block["data"], validate=True)
        assert len(png) == item["byte_count"]
        assert hashlib.sha256(png).hexdigest() == item["sha256"]
        with Image.open(BytesIO(png)) as image:
            image.load()
            assert image.format == "PNG" and image.size == (2048, 2048)
    return geometry


def test_skew_boundary_with_direct_constraints_and_occluded_carbon(tmp_path):
    source = _sample(tmp_path)
    reference = source.with_name("CONTCAR")
    reference.write_bytes(source.read_bytes())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    args = _example(_PREPARE, "copper_preview", tmp_path)
    args.update(preview_system_kind="adsorption", input_candidate_locator=str(reference),
                expected_hashes={"review_subject": digest, "input_candidate": digest})
    with _preview_router(tmp_path) as run:
        geometry = _check_preview(*run(_PREPARE, args))
        assert geometry["raw_input_sha256"] == geometry["input_candidate_sha256"] == digest
        assert geometry["atom_count"] == 5 and geometry["element_counts"] == {"Cu":3,"C":1,"O":1}
        assert geometry["direct_fixed_rows"] == geometry["direct_partially_fixed_rows"] == 1
        assert sorted(geometry["occlusions_by_view"]["TOP"]["hidden_by_row_pairs"]) == [[0,4],[3,4]]
        # The very same ID must not resolve the preview from a review cache.
        for name in (_PREPARE, "structure_review_vasp"):
            _, blocked = run(name, {k:v for k,v in args.items()
                                    if k not in ("mode", "preview_system_kind")})
            assert blocked["status"] == "blocked"
            assert blocked["blockers"] == ["structure_review_runtime_config_missing"]
            assert not blocked.get("preparation_ref") and not blocked["review_receipt_ref"]
    assert sorted(x.name for x in source.parent.iterdir()) == ["CONTCAR", "POSCAR"]


def test_preview_rejects_unpinned_changes_and_review_claims(tmp_path):
    source = _sample(tmp_path)
    args = _example(_PREPARE, "copper_preview", tmp_path)
    with _preview_router(tmp_path) as run:
        def rejects(reason, **changes):
            response, result = run(_PREPARE, dict(args, **changes))
            assert result["status"] == "blocked" and result["blockers"] == [reason], result
            assert not result["execution_authorized"] and not result.get("preparation_ref")
            assert len(response["result"]["content"]) == 1

        rejects("geometry_preview_requires_manual_invocation", invocation_kind="pre_submit")
        rejects("geometry_preview_requires_local_files_only", caller_claims={"decision":"ok"})
        rejects("preview_input_sha256_mismatch", expected_hashes={"review_subject":"0"*64})
        rejects("preview_expected_hashes_invalid", expected_hashes={"input_candidate":"0"*64})
        rejects("invalid_review_prepare_mode", mode="authority_review")
        args.pop("preview_system_kind")
        rejects("preview_system_kind_required")
        args["preview_system_kind"] = "slab"
        reference = source.with_name("CONTCAR")
        rows = source.read_text().splitlines()
        rows[10], rows[11] = rows[11], rows[10]
        reference.write_text("\n".join(rows)+"\n")
        rejects("preview_candidate_cell_coordinates_or_constraints_mismatch",
                input_candidate_locator=str(reference))
        rows[5] = "Cu O C"
        reference.write_text("\n".join(rows)+"\n")
        rejects("preview_candidate_species_order_mismatch", input_candidate_locator=str(reference))
        rows[10] = "0.1 0.2 0.3 Y N T"
        source.write_text("\n".join(rows)+"\n")
        rejects("invalid_selective_dynamics_flags")

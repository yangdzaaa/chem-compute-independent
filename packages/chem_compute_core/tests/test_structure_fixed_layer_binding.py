"""Check independent role declarations, generated identity maps and periodic layers."""

import json
from pathlib import Path

import pytest
from _mcp_test_helpers import import_structure_server
from test_structure_endpoint_mapping import _inputs


def test_fixed_layer_checks_distinguish_omitted_and_explicit_empty(tmp_path):
    server = import_structure_server()
    opts = _inputs(tmp_path)
    built = server.structure_build_adsorption_sites(opts)
    subject = Path(built["candidates"][0]["path"])
    params = dict(
        structure_path=str(subject),
        adsorbate_indices=[3, 4],
        slab_indices=[0, 1, 2],
        adsorbate_bond_pairs=[[3, 4]],
    )
    inspect = server.structure_adsorption_preflight
    row = inspect(params)
    assert row["selective_dynamics"]["frozen_direct_axes"] == {"0": [1, 2], "2": [0, 1, 2]}
    assert row["status"] == "ok"
    none = inspect(dict(params, fixed_layer_indices=[]))
    assert none["status"] == "invalid" and "fixed_layer_mask_mismatch" in none["problems"]


def test_group_partition_must_agree_with_explicit_roles_and_layer_indices(tmp_path):
    server = import_structure_server()
    model = server.structure_build_adsorption_sites(
        {
            **_inputs(tmp_path, free=True),
            "freeze_policy": {"mode": "bottom_layers", "layer_count": 1},
        }
    )
    path = model["candidates"][0]["path"]
    policy = dict(
        groups=[
            dict(
                name="slab",
                role="support",
                indices=[0, 1, 2],
                constraint="bottom_layers",
                layer_count=1,
            ),
            dict(name="OH", role="adsorbate", indices=[3, 4], constraint="mobile"),
        ]
    )
    args = dict(
        structure_path=path,
        adsorbate_indices=[3, 4],
        slab_indices=[0, 1, 2],
        adsorbate_bond_pairs=[[3, 4]],
        selective_dynamics_policy=policy,
    )
    inspect = server.structure_adsorption_preflight
    ok = inspect(dict(args, fixed_layer_indices=[2]))
    assert ok["status"] == "ok", ok["problems"]
    assert ok["constraint_policy_audit"]["summary"]["actual_fixed_atom_count"] == 1
    unexpected = inspect(dict(args, fixed_layer_indices=[]))
    assert "fixed_layer_mask_mismatch" in unexpected["problems"]
    policy["groups"][1]["role"] = "other"
    mismatch = inspect(args)
    assert (
        mismatch["status"] == "invalid"
        and "selective_dynamics_policy_role_mismatch" in mismatch["problems"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "source_index",
        "source_hash",
        "role",
        "fixed",
        "checks",
        "receipt",
        "source_element",
        "identity_schema",
    ],
)
def test_map_digest_does_not_replace_source_consistency(tmp_path, fault):
    server = import_structure_server()
    from servers.structure_source_artifacts import stable_json_hash

    built = server.structure_build_adsorption_sites(_inputs(tmp_path))
    manifest = Path(built["manifest_path"])
    args = dict(
        structure_path=built["candidates"][0]["path"], candidate_manifest_path=str(manifest)
    )
    data = json.loads(manifest.read_bytes())
    row = data["candidates"][0]
    entries = row["atom_identity_map"]
    verified = row["constraint_verification"]
    if fault == "source_index":
        entries[1]["source_atom_index"] = 0
    elif fault == "source_hash":
        entries[0]["source_sha256"] = "sha256:" + "2" * 64
    elif fault == "role":
        entries[3]["role"] = "substrate"
    elif fault == "fixed":
        row["fully_fixed_atom_indices"] = []
    elif fault == "checks":
        verified["checks"]["selective_dynamics_roundtrip"] = "fail"
    elif fault == "receipt":
        row["builder_receipt"]["output_hash"] = "sha256:" + "1" * 64
    elif fault == "identity_schema":
        data["identity_schema"] = "unknown"
    else:
        entries[2]["source_element"] = "Cu"
    checksum = stable_json_hash(
        dict(poscar_sha256=verified["poscar_sha256"], atom_identity_map=entries)
    )
    row["atom_identity_map_sha256"] = verified["atom_identity_map_sha256"] = checksum
    manifest.write_text(json.dumps(data))
    invalid = server.structure_adsorption_preflight(args)
    assert invalid["status"] == "invalid"
    assert "adsorption_mapping_invalid" in invalid["problems"][0]

"""Real MCP route from native adsorption seeds to geometry-screened relaxation previews."""

import json
from itertools import count
from pathlib import Path

from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_request,
    skill_example,
    start_mcp_server,
)


def test_native_surface_batch_to_independent_previews(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    slab = project / "POSCAR.slab"
    slab.write_text(
        "Cu\n1\n10 0 0\n0 10 0\n0 0 25\nCu\n5\nSelective dynamics\nCartesian\n"
        "3 3 5 T T T\n5.5 3 5 T T T\n3 5.5 5 T T T\n5.5 5.5 5 T T T\n4.25 4.25 3 F F F\n"
    )
    atom = project / "O.xyz"
    atom.write_text("1\nO\nO 0 0 0\n")
    ids = count(2)
    with start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    ) as server:
        initialize_mcp(server)

        def run(tool, **kwargs):
            response = call_mcp_tool(
                server, "chem_compute_call_tool",
                {"server": tool.split("_")[0], "tool": tool, "arguments": kwargs},
                next(ids),
            )
            assert response.get("result"), response.get("error")
            return response["result"]

        generic = "chem_compute_recommend_engine_settings"
        listed = mcp_request(
            server, {"jsonrpc": "2.0", "id": next(ids), "method": "tools/list", "params": {}},
        )
        properties = next(
            item["inputSchema"]["properties"] for item in listed["result"]["tools"]
            if item["name"] == generic
        )
        assert {"candidate_batch", "candidate_manifest_path", "modeling_candidate",
                "expected_structure_sha256"}.issubset(properties)

        def routed(**options):
            response = call_mcp_tool(server, generic, {"engine": "vasp", **options}, next(ids))
            return response["recommendation_result"]

        built = run(
            "structure_build_adsorption_sites", slab_path=str(slab), adsorbate_path=str(atom),
            output_dir=str(project / "poses"), height=1.8,
        )
        paths = [Path(row["path"]) for row in built["candidates"]]
        original = [path.read_bytes() for path in paths]
        manifest = Path(built["manifest_path"])
        recommend = "vasp_recommend_task_settings"
        example = skill_example("chem-vasp-real-compute-runbook", recommend, case="adsorption_batch")
        args = dict(example["arguments"], workdir=str(project))
        result = run(recommend, **args)
        assert result["summary"] == {"invalid": 1, "preview": 2, "review": 0}, result
        assert routed(**args)["results"] == result["results"]
        selected = {k: v for k, v in args.items() if k != "candidate_batch"}
        selected["structure_path"] = str(paths[1])
        selected["expected_structure_sha256"] = result["results"][1]["structure_sha256"]
        assert routed(**selected)["application_plan"] == result["results"][1]["application_plan"]
        selected["expected_structure_sha256"] = "0" * 64
        assert routed(**selected)["blockers"] == ["structure_identity_changed"]
        rows = result["results"]
        assert [row["site_type"] for row in rows] == ["top", "bridge", "hollow"]
        assert rows[0]["problems"] == ["adsorbate_slab_distance_too_short"]
        assert "application_plan" not in rows[0] and not result["can_apply_automatically"]
        for i in (1, 2):
            row = rows[i]
            assert row["recommendation"]["selective_dynamics"]["fixed_atom_indices"] == [5]
            assert row["modeling_source"]["adsorbate_indices_1based"] == [6]
            params = row["application_plan"]["preview_parameters"]
            assert params["poscar_path"] == str(paths[i]) and not params["write"]
            target = project / row["site_type"]
            preview = run(
                "vasp_input_bundle_compile", **params, project_root=str(project), workdir=str(target),
            )
            assert preview["status"] == "preview", preview.get("blockers")
            assert preview["structure_identity"]["source_sha256"] == row["structure_sha256"]
            assert not target.exists()
        assert [path.read_bytes() for path in paths] == original
        _check_ionic_limits(run, project, args, rows[1], paths[1])
        pending = run(recommend, **dict(args, candidate_batch={}))
        assert pending["summary"]["review"] == 3
        assert all("application_plan" not in row for row in pending["results"])

        # Even a different valid file in the same manifest must not inherit a site label.
        paths[1].write_bytes(original[2])
        changed = run(recommend, **args)
        assert changed["results"][1]["problems"] == ["candidate_batch_manifest_row_mismatch"]
        assert changed["results"][2]["status"] == "preview"
        paths[1].write_bytes(original[1])
        folder = manifest.parent.rename(project / "moved")
        moved = run(recommend, **dict(args, candidate_manifest_path=str(folder / manifest.name)))
        assert moved["summary"] == result["summary"]
        assert moved["results"][2]["structure_path"] == str(folder / paths[2].name)
        # Splicing a real seed from another surface yields valid individual
        # models, but not a common-parent site comparison.
        old_slab = slab.read_text()
        slab.write_text(old_slab.replace("4.25 4.25 3", "4.25 4.25 2.5"))
        other = run(
            "structure_build_adsorption_sites", slab_path=str(slab), adsorbate_path=str(atom),
            output_dir=str(project / "other"), height=1.8,
        )
        other_manifest = Path(other["manifest_path"])
        combined = json.loads(other_manifest.read_bytes())
        combined["candidates"][1] = built["candidates"][1]
        Path(other["candidates"][1]["path"]).write_bytes(original[1])
        other_manifest.write_text(json.dumps(combined))
        mixed = run(recommend, **dict(args, candidate_manifest_path=str(other_manifest)))
        assert mixed["summary"] == {"preview": 0, "invalid": 1, "review": 2}
        assert mixed["results"][1]["review_reasons"] == ["candidate_batch_mixed_parents_or_frames"]
        assert all("application_plan" not in row for row in mixed["results"])

        # The slab's first O forces the guest O before its C after regrouping.
        slab.write_text(old_slab.replace("Cu\n5\n", "O Cu\n1 4\n"))
        molecule = project / "CO.xyz"
        molecule.write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n")
        co = run(
            "structure_build_adsorption_sites", slab_path=str(slab), adsorbate_path=str(molecule),
            output_dir=str(project / "co"), height=1.8, site_types=["bridge"],
        )
        co_args = dict(
            args, candidate_manifest_path=co["manifest_path"],
            candidate_batch={"adsorbate_source_bond_pairs": [[0, 1]]},
        )
        seed = run(recommend, **co_args)["results"][0]
        assert seed["status"] == "preview", seed
        assert seed["key_bond_lengths"][0]["indices"] == [6, 1]
        assert seed["key_bond_lengths"][0]["elements"] == ["C", "O"]
        assert seed["modeling_source"]["adsorbate_indices_1based"] == [2, 7]
        (folder / paths[2].name).unlink()
        (folder / paths[2].name).symlink_to(folder / paths[1].name)
        moved_args = dict(args, candidate_manifest_path=str(folder / manifest.name))
        refused = run(recommend, **moved_args)
        assert refused["results"][2]["problems"] == ["candidate_batch_requires_adjacent_regular_poscar"]
        assert refused["results"][1]["status"] == "preview"
        assert run(recommend, **moved_args, structure_path="POSCAR")["status"] == "BLOCK"
        (folder / manifest.name).write_text(json.dumps({"candidates": []}))
        assert run(recommend, **moved_args)["status"] == "BLOCK"


def _check_ionic_limits(run, project, args, default_row, bridge):
    from pymatgen.io.vasp.inputs import Incar

    tool = "vasp_recommend_task_settings"
    alternate = run(tool, **args, method_profile="relax")["results"][1]
    single_args = {k: v for k, v in args.items() if k != "candidate_batch"}
    single_args["structure_path"] = str(bridge)
    default = run(tool, **single_args)
    selected = run(tool, **single_args, method_profile="relax")
    for index, (regular, relax) in enumerate(((default_row, alternate), (default, selected))):
        template = int(regular["recommendation"]["incar"]["NSW"]["recommended"])
        reviewed = int(relax["recommendation"]["incar"]["NSW"]["recommended"])
        assert template != reviewed
        for name, row, expected in (
            ("default", regular, template), ("relax", relax, reviewed), ("custom", relax, 37),
        ):
            folder = project / f"limit-{index}-{name}"
            params = dict(
                row["application_plan"]["preview_parameters"], project_root=str(project),
                workdir=str(folder),
            )
            if name == "default":
                assert "NSW" not in params["incar_overrides"]
            if name == "custom":
                params["incar_overrides"] = dict(params["incar_overrides"], NSW=expected)
            preview = run("vasp_input_bundle_compile", **params)
            assert preview["status"] == "preview", preview.get("blockers")
            reasons = {
                key: f"合成表面弛豫复核 {name} 的 {key} 初始参数。"
                for key in preview["missing_incar_parameter_reasons"]
            }
            params.update(write=True, parameter_reasons=reasons)
            receipt = run("vasp_input_bundle_compile", **params)
            assert receipt["status"] == "partial", receipt.get("blockers")
            assert Incar.from_file(folder / "INCAR")["NSW"] == expected
            assert (folder / "POSCAR").read_bytes() == bridge.read_bytes()

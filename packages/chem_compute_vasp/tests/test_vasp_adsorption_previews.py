"""Real MCP route from native adsorption seeds to geometry-screened relaxation previews."""

import hashlib
import json
from itertools import count
from pathlib import Path

from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    mcp_request,
    skill_example,
    start_mcp_server,
)


def test_native_surface_batch_to_independent_previews(tmp_path, monkeypatch):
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
        _check_group_publication(run, project, result["batch_preview_parameters"], paths, monkeypatch)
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


def _check_group_publication(run, project, seed, paths, monkeypatch):
    tool = "vasp_input_bundle_compile"
    dest = project / "approved"
    args = dict(seed, workdir=str(dest), project_root=str(project))
    batch = args["adsorption_batch"]
    assert batch["manifest_indices"] == [1, 2]
    refused = run(tool, **dict(args, adsorption_batch=dict(batch, manifest_indices=[0, 2])))
    assert refused["status"] == "BLOCK" and not dest.exists()
    draft = run(tool, **args)
    assert draft["status"] == "preview" and not dest.exists()
    assert set(draft["common"]) == {"INCAR", "KPOINTS"}
    assert all("sampling_review" not in row for row in draft["results"])
    conflict = run(tool, **dict(args, incar_overrides={"KSPACING": 0.16}))
    assert conflict["status"] == "preview" and not dest.exists()
    assert conflict["common"]["KPOINTS"] == draft["common"]["KPOINTS"]
    for item in conflict["results"]:
        assert item["sampling_review"]["ignored_incar"] == {"KSPACING": "0.16"}
    assert all("INCAR" not in row and "KPOINTS" not in row for row in draft["results"])
    assert run(tool, **dict(args, write=True, expected_batch_sha256=draft["batch_sha256"]))[
        "blockers"
    ] == ["missing_incar_parameter_reasons"]
    args["parameter_reasons"] = {
        key: f"同批合成吸附初态使用已审核的 {key} 模板值。"
        for key in draft["missing_incar_parameter_reasons"]
    }
    deferred = run(tool, **args)
    assert deferred["batch_sha256"] != draft["batch_sha256"]
    partial = project / "partial"
    subset = dict(args, workdir=str(partial), adsorption_batch=dict(batch, manifest_indices=[1]))
    preview = run(tool, **subset)
    receipt = run(tool, **dict(subset, write=True, expected_batch_sha256=preview["batch_sha256"]))
    assert receipt["status"] == "partial" and receipt["deferred_inputs"] == ["POTCAR"]
    assert not list(partial.rglob("POTCAR"))
    assert [d.name for d in (partial / "inputs").iterdir()] == ["01_bridge"]

    potcar = project / "synthetic-potential"
    data = "".join(
        f"TITEL = PAW_PBE {sym} 01Jan2000\nVRHFIN ={sym}: s1\nEnd of Dataset\n" for sym in ("Cu", "O")
    )
    args.update(defer_potcar=False, potcar_path=str(potcar))
    potcar.write_text(data.rsplit("End of Dataset", 1)[0])
    assert "potcar_dataset_terminator_mismatch" in run(tool, **args)["blockers"]
    potcar.write_text(data)
    full = run(tool, **args)
    assert full["status"] == "preview" and not dest.exists()
    args.update(write=True, expected_batch_sha256=full["batch_sha256"])
    potcar.write_text(data + "\n")
    assert run(tool, **args)["blockers"] == ["adsorption_batch_preview_missing_or_changed"]
    potcar.write_text(data)
    assert run(tool, **dict(args, incar_overrides={"NSW": 77}))["status"] == "BLOCK"
    original = paths[2].read_bytes()
    paths[2].write_bytes(original + b"\n")
    assert run(tool, **args)["status"] == "BLOCK" and not dest.exists()
    paths[2].write_bytes(original)

    # Inject a local write failure on the second site after the first was
    # compiled. Neither a final deck nor the private staging tree may remain.
    local = import_vasp_server()
    from servers import vasp_input_compiler

    publish = vasp_input_compiler._publish_vasp_compiled_inputs
    attempts = []

    def fail_second(directory, files):
        attempts.append(directory.name)
        if len(attempts) == 2:
            raise OSError("simulated second site failure")
        return publish(directory, files)

    with monkeypatch.context() as patch:
        patch.setattr(vasp_input_compiler, "_publish_vasp_compiled_inputs", fail_second)
        failed = local.vasp_input_bundle_compile(args)
        assert failed["status"] == "BLOCK" and attempts == ["01_bridge", "02_hollow"]
    assert not dest.exists() and not list(project.glob(".vasp-staging-*"))
    result = run(tool, **args)
    assert result["status"] == "compiled" and not result["can_promote_to_success"]
    assert "TITEL" not in str(result) and "submit_handoff" not in str(result)
    for row in result["results"]:
        assert row["input_check"] == "ok"
        folder = dest / "inputs" / row["directory"]
        assert (folder / "POSCAR").read_bytes() == paths[row["manifest_index"]].read_bytes()
        for name, digest in row["file_sha256"].items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    assert run(tool, **args)["blockers"] == ["local_output_exists"]


def test_cu111_oh_initial_contact_ranges_survive_recommendation_and_compile(tmp_path):
    from ase.build import fcc111
    from ase.io import write

    slab = tmp_path / "POSCAR.slab"
    write(slab, fcc111("Cu", size=(3, 3, 3), a=3.61, vacuum=10), format="vasp", direct=True)
    atom = tmp_path / "OH.xyz"
    atom.write_text("2\nOH\nO 0 0 0\nH 0 0 0.97\n")
    ids = count(2)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    }) as server:
        initialize_mcp(server)

        def run(tool, **kwargs):
            return call_mcp_tool(server, "chem_compute_call_tool", {
                "server": tool.split("_")[0], "tool": tool, "arguments": kwargs,
            }, next(ids))["result"]

        built = run(
            "structure_build_adsorption_sites", slab_path=str(slab), adsorbate_path=str(atom),
            output_dir=str(tmp_path / "poses"), height=1.9,
            freeze_policy={"mode": "bottom_layers", "layer_count": 1},
        )
        key = "vasp_recommend_task_settings"
        args = dict(
            skill_example("chem-vasp-real-compute-runbook", key, case="adsorption_batch")["arguments"],
            workdir=str(tmp_path), candidate_batch={
                "min_adsorbate_slab_distance": 1.65, "adsorbate_source_bond_pairs": [[0, 1]],
            },
        )
        assert run(key, **args)["summary"]["preview"] == 3
        policy = dict(ranges={"Cu-Cu": [0.5, 1.3], "Cu-O": [0.5, 1.2], "Cu-H": [0.5, 1.2],
                              "H-O": [0.65, 1.3]}, symprec_A=1e-5)
        check = run(
            "structure_adsorption_batch_preflight", structure_paths=[c["path"] for c in built["candidates"]],
            candidate_manifest_path=built["manifest_path"], adsorption=policy,
            min_adsorbate_slab_distance=1.65, adsorbate_bond_pairs=[[27, 28]],
        )
        args["candidate_batch"]["adsorption"] = policy
        plan = run(key, **args)
        for row, source in zip(plan["results"], check["results"], strict=True):
            assert source["candidate_manifest_sha256"] == plan["candidate_manifest_sha256"]
            for field in ("manifest_index", "review_reasons", "key_bond_lengths"):
                assert row[field] == source[field]
        hollow = plan["results"][2]
        assert hollow["review_reasons"] == ["adsorption_uncontacted_fragments"]
        assert hollow["status"] == "review" and "application_plan" not in hollow
        dest = tmp_path / "draft"
        draft = dict(plan["batch_preview_parameters"], project_root=str(tmp_path), workdir=str(dest))
        batch = draft["adsorption_batch"]
        assert batch["settings"]["candidate_batch"] == args["candidate_batch"]
        assert batch["manifest_indices"] == [0, 1]
        result = run("vasp_input_bundle_compile", **draft)
        assert [r["manifest_index"] for r in result["results"]] == [0, 1]
        batch["manifest_indices"] = [2]
        refused = run("vasp_input_bundle_compile", **draft)
        assert refused["blockers"] == ["adsorption_batch_selected_candidate_not_ready"]
        assert not dest.exists()

        policy["ranges"]["Cu-O"][1] = 1.25
        assert run(key, **args)["summary"]["preview"] == 3
        policy["ranges"]["H-O"][1] = 0.9
        mismatch = run(key, **args)
        assert mismatch["batch_preview_parameters"] is None
        for row in mismatch["results"]:
            assert row["status"] == "review"
            assert row["unconfirmed_bond_pairs"] == [[27, 28]]
            assert "candidate_batch_source_bonds_unconfirmed" in row["review_reasons"]

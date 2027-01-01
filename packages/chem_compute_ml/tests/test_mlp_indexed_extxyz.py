"""Disjoint revisions from one pinned ASE file preserve original frame indices."""

import hashlib
import io
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from itertools import count
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from chem_compute_core.runtime_support import JsonDict
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

Invoke = Callable[[JsonDict], JsonDict]


@contextmanager
def _server(project: Path) -> Iterator[Invoke]:
    evidence = project / "evidence"
    evidence.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
    })
    seq = count(2)

    def invoke(request: JsonDict) -> JsonDict:
        args = dict(project_root=str(project), artifact_read_root=str(evidence), request=request)
        inspect = request["operation"] == "inspect"
        if not inspect:
            args["output_dir"] = str(evidence)
        result = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "ml-train", "tool": "mlp_read_receipt" if inspect else "ml_train_mlp",
            "execution_mode": "assist", "arguments": args,
        }, next(seq))
        assert "result" in result, str(result)[:500]
        response = result["result"]
        assert isinstance(response, dict)
        return response

    try:
        initialize_mcp(process)
        assert "ml-train" in call_mcp_tool(
            process, "chem_compute_list_servers", {"compact": True}, next(seq),
        )["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "ml-train", "tool": "ml_train_mlp", "detail": "full",
        }, next(seq))["tools"][0]["inputSchema"]
        assert "select_by_source_index" in schema["$defs"]["AseLabelFile"]["properties"]
        yield invoke
    finally:
        process.terminate()
        process.wait(timeout=10)


def _trajectory(path: Path, frames: int = 141, *, split: str = "train") -> JsonDict:
    images = []
    single_point: Callable[..., SinglePointCalculator] = SinglePointCalculator
    for index in range(frames):
        atoms = Atoms("NaCl", positions=[[0, 0, 0], [2 + index * 0.001, 0, 0]], pbc=True, cell=[9]*3)
        atoms.info.update(
            aimd_frame_id=f"step-{index}", trajectory_id="mother-a", split=split,
            origin_trajectory_ref="mother-a", forces_units="eV/angstrom",
        )
        force = (index - 40) * 0.001
        atoms.calc = single_point(
            atoms, energy=-index * .02, forces=[[force, 0, 0], [-force, 0, 0]], stress=np.arange(6) * force,
        )
        images.append(atoms)
    write(path, images, format="extxyz")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(path=str(path), sha256=sha, bindings=[
        dict(
            frame_id=f"step-{i}", parent_id="parent-a", trajectory_id="mother-a", split=split,
            source=dict(
                evidence_kind="synthetic", source_ref=path.name, source_sha256=sha,
                source_frame_index=i, source_version="synthetic.v1", method_ref="analytic",
                energy_reference="zero", energy_kind="total_energy", electronic_converged=True,
                origin_trajectory_ref="mother-a",
            ),
        ) for i in range(frames)
    ])


def _revision(file: JsonDict, **kwargs: object) -> JsonDict:
    return dict(operation="revise_dataset", frames=dict(ase_labels=[file]), **kwargs)


def test_indexed_extxyz(tmp_path: Path) -> None:
    file = _trajectory(tmp_path / "sample.extxyz")
    with _server(tmp_path) as ml:
        _audit_energy_page(tmp_path, ml)
        _audit_move_mask(tmp_path, ml)
        _check_segment_groups(tmp_path, ml)
        charged = tmp_path / "charged.extxyz"
        source = _trajectory(charged, 2)
        charged.write_text(charged.read_text().replace("split=train", "net_charge=2 spin_multiplicity=1 split=train"))
        source["sha256"] = hashlib.sha256(charged.read_bytes()).hexdigest()
        for row in source["bindings"]:
            row["source"]["source_sha256"] = source["sha256"]
        assert ml(_revision(source))["code"] == "extxyz_electronic_state_binding_required"
        for row in source["bindings"]:
            row["source"]["electronic_state"] = dict(charge=0, multiplicity=1)
        assert ml(_revision(source))["code"] == "extxyz_electronic_state_mismatch"
        for row in source["bindings"]:
            row["source"]["electronic_state"]["charge"] = 2
        accepted = ml(_revision(source))
        assert "receipt" in accepted, accepted
        charged_page = ml(dict(operation="inspect", section="dataset_mace_extxyz", dataset_split="train",
                               receipt=accepted["receipt"]))["value"]
        assert charged_page["extxyz"].count("charge=2 multiplicity=1") == 2
        assert charged_page["reference_context"]["electronic_state"] == {"charge": 2, "multiplicity": 1}

        part = dict(file, bindings=file["bindings"][:128])
        refused = ml(_revision(part))
        assert refused["code"] == "extxyz_frame_count_mismatch", refused

        template = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_mlp", case="indexed-extxyz",
        )["request"]
        first = template["frames"]["ase_labels"][0]
        first.update(path=file["path"], sha256=file["sha256"])
        first["bindings"][0]["source"]["source_sha256"] = file["sha256"]
        assert first["bindings"] == file["bindings"][-1:]
        result = ml(template)
        assert result.get("status") == "ok" and not result["execution_performed"], str(result)[:500]
        assert ml(template)["reused"]
        for bindings in (file["bindings"][:-1:2], file["bindings"][1:-1:2]):
            request = _revision(dict(first, bindings=bindings), previous=result["receipt"])
            result = ml(request)
            assert result.get("status") == "ok", str(result)[:500]
        reference = read(file["path"], index=":")
        exported: dict[str, JsonDict] = {}
        offset = 0
        while True:
            page = ml(dict(operation="inspect", receipt=result["receipt"], section="dataset_export",
                           dataset_split="train", offset=offset, limit=16))["value"]
            assert page["total"] == len(reference) == 141
            for item in page["items"]:
                row = item["frame"]
                index = row["source"]["source_frame_index"]
                assert row["frame_id"] == f"step-{index}"
                assert row["source"]["source_sha256"] == file["sha256"]
                assert row["source"]["origin_trajectory_ref"] == row["trajectory_id"] == "mother-a"
                assert row["energy"] == reference[index].get_potential_energy()
                assert row["geometry"]["positions_angstrom"] == reference[index].positions.tolist()
                assert row["forces"] == reference[index].get_forces().tolist()
                assert row["stress"] == reference[index].get_stress().tolist()
                exported[row["frame_id"]] = row
            if page["next_offset"] is None:
                break
            offset = page["next_offset"]
        assert len(exported) == len(reference)
        mace = skill_example(
            "chem-ml-real-compute-runbook", "mlp_read_receipt", case="mace_dataset_partition", reference="methods.md",
        )["request"]
        mace["receipt"] = result["receipt"]
        payload = ml(mace)["value"]
        assert payload["extxyz_sha256"] == hashlib.sha256(payload["extxyz"].encode()).hexdigest()
        labels = read(io.StringIO(payload["extxyz"]), format="extxyz", index=":")
        assert len(labels) == 16
        for item, atoms in zip(payload["items"], labels, strict=True):
            row = exported[item["frame_id"]]
            assert atoms.info["REF_energy"] == row["energy"]
            np.testing.assert_allclose(atoms.arrays["REF_forces"], row["forces"])
            np.testing.assert_allclose(atoms.info["REF_stress"], row["stress"])
        for indices, code in (
            ([2, 2], "extxyz_indices_must_be_unique_and_increasing"),
            ([4, 1], "extxyz_indices_must_be_unique_and_increasing"),
            ([141], "extxyz_source_frame_index_out_of_range"),
            ([139], "extxyz_label_provenance_mismatch"),
        ):
            bad = [deepcopy(first["bindings"][0]) for i in indices]
            for binding, i in zip(bad, indices, strict=True):
                binding["source"]["source_frame_index"] = i
            assert ml(_revision(dict(first, bindings=bad)))["code"] == code
        wrong_origin = deepcopy(first)
        wrong_origin["bindings"][0]["source"]["origin_trajectory_ref"] = "renamed-mother"
        assert ml(_revision(wrong_origin))["code"] == "extxyz_label_provenance_mismatch"
        held = deepcopy(exported["step-140"])
        held.update(frame_id="held", parent_id="other", trajectory_id="other", split="test")
        held["source"]["source_sha256"] = "b" * 64
        held["geometry"]["positions_angstrom"][1][0] = 3.
        request = dict(operation="revise_dataset", previous=result["receipt"], frames=dict(inline=[held]))
        blocked = ml(request)
        assert blocked.get("code") == "cross_split_origin_trajectory_leakage", blocked
        held["source"]["origin_trajectory_ref"] = "other"
        assert ml(request)["status"] == "ok"
        Path(file["path"]).write_bytes(Path(file["path"]).read_bytes() + b"\n")
        assert ml(template)["code"] == "mlp_source_digest_mismatch"


def _audit_energy_page(project: Path, ml: Invoke) -> None:
    path = project / "dual.extxyz"
    source = _trajectory(path, 2)
    path.write_text(path.read_text().replace(" energy=", " free_energy=-1.0 energy="))
    sha = source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for binding in source["bindings"]:
        binding["source"].update(source_sha256=sha, energy_kind="free_energy")
    receipt = ml(_revision(source))["receipt"]
    request = dict(operation="inspect", section="dataset_export", receipt=receipt,
                   dataset_split="train", frame_ids=["step-1", "step-0"])
    frames = [item["frame"] for item in ml(request)["value"]["items"]]
    frames[0]["energy"] = -0.02  # legacy reader chose energy, not free_energy
    archived = ml(dict(operation="revise_dataset", frames=dict(inline=frames)))["receipt"]
    page = dict(request, section="dataset_mace_extxyz", receipt=archived)
    original = ml(page)["value"]
    assert original["ase_review"]["status"] == "not_rechecked"
    pin = dict(path=str(path), sha256=sha)
    audit = ml(dict(page, ase_label_file=pin))["value"]
    assert audit["export_withheld"] and "extxyz" not in audit
    assert audit["ase_review"]["changed_frame_ids"] == ["step-1"]
    first, second = audit["items"]
    assert first["source_frame_index"] == 1 and first["ase_review"]["status"] == "matches_energy_instead_of_free_energy"
    assert second["ase_review"]["status"] == "match"
    good = ml(dict(page, frame_ids=["step-0"], ase_label_file=pin))["value"]
    assert good["ase_review"]["status"] == "match" and good["extxyz"]
    assert ml(page)["value"]["extxyz_sha256"] == original["extxyz_sha256"]
    path.write_bytes(path.read_bytes() + b"\n")
    assert ml(dict(page, ase_label_file=pin))["code"] == "mlp_source_digest_mismatch"


def _check_segment_groups(project: Path, ml: Invoke) -> None:
    # New chunk IDs and file hashes must not split the original trajectory.
    def chunk(index: int, split: str) -> JsonDict:
        path = project / f"segment-{index}.extxyz"
        data = _trajectory(path, index + 1, split=split)
        image = read(path)
        image.info.pop("origin_trajectory_ref")
        image.info.update(source_trajectory_id="original-md", trajectory_id=f"segment-{index}")
        write(path, image)
        binding = data["bindings"][-1]
        binding.update(parent_id=f"parent-{index}", trajectory_id=f"segment-{index}")
        binding["source"].pop("origin_trajectory_ref")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        binding["source"].update(source_sha256=sha, source_frame_index=0)
        return dict(path=str(path), sha256=sha, bindings=[binding])

    first = chunk(0, "train")
    second = chunk(1, "test")
    receipt = ml(_revision(first))["receipt"]
    exported = ml(dict(operation="inspect", section="dataset_export", receipt=receipt))
    assert exported["value"]["items"][0]["frame"]["source"]["origin_trajectory_ref"] == "original-md"
    assert ml(_revision(second, previous=receipt))["code"] == "cross_split_origin_trajectory_leakage"
    second["bindings"][0]["source"]["origin_trajectory_ref"] = "wrong"
    assert ml(_revision(second))["code"] == "extxyz_label_provenance_mismatch"


def _audit_move_mask(project: Path, ml: Invoke) -> None:
    from ase.constraints import FixAtoms, FixCartesian

    path = project / "mask.extxyz"
    source = _trajectory(path, 3, split="test")
    images = read(path, index=":")
    assert isinstance(images, list)
    images[0].set_constraint(FixAtoms(indices=[0]))
    images[1].set_constraint(FixCartesian(1, mask=[True, False, True]))
    write(path, images)
    sha = source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for binding in source["bindings"]:
        binding["source"]["source_sha256"] = sha
    saved = ml(_revision(source))["receipt"]
    query = dict(operation="inspect", receipt=saved, dataset_split="test",
                 frame_ids=["step-2", "step-0", "step-1"])
    labels = ml(dict(query, section="dataset_export", ase_label_file=dict(path=str(path), sha256=sha)))["value"]
    assert labels["ase_review"]["status"] == "match"
    missing, fixed, partial = labels["items"]
    assert missing["cartesian_move_mask"] is None
    assert fixed["cartesian_move_mask"] == [[False] * 3, [True] * 3]
    assert partial["frame"]["cartesian_move_mask"] == [[True] * 3, [False, True, False]]
    assert partial["frame"]["forces"][1][0] != 0
    preview = dict(task_family="static", periodic_boundary_flags=[True] * 3, kpoints=[1] * 3)
    blind = ml(dict(query, section="dataset_prediction_extxyz", seed_preview=preview))["value"]
    assert blind["items"][1]["structure_review"]["output_fixed_indices"] == [0]
    review = blind["items"][2]["structure_review"]
    assert review["constraints_transferred"]
    restored = read(io.StringIO(review["poscar_content"]), format="vasp")
    assert isinstance(restored, Atoms)
    assert restored.constraints[0].mask.tolist() == [True, False, True]
    assert not blind["labels_included"]
    exported = read(io.StringIO(blind["extxyz"]), format="extxyz", index=":")
    assert isinstance(exported, list) and not exported[0].constraints
    assert exported[2].constraints[1].mask.tolist() == [True, False, True]
    for skew in (True, False):
        variant = deepcopy(partial["frame"])
        variant["cartesian_move_mask"][0] = [False] * 3
        variant["geometry"]["cell_angstrom"] = (
            [[9, 0, 0], [2, 9, 0], [0, 0, 9]] if skew else [[0, 0, 9], [9, 0, 0], [0, 9, 0]]
        )
        variant["source"]["electronic_state"] = dict(charge=0, multiplicity=1)
        receipt = ml(dict(operation="revise_dataset", frames=dict(inline=[variant])))["receipt"]
        page = ml(dict(query, section="dataset_prediction_extxyz", receipt=receipt,
                       frame_ids=["step-1"], seed_preview=preview))["value"]
        review = page["items"][0]["structure_review"]
        assert review["output_fixed_indices"] == [0]
        if skew:
            assert "partial_cartesian_mask_requires_review" in review["preview_blockers"]
            assert review["unmapped_output_indices"] == [1] and "application_plan" not in review
        else:
            params = review["application_plan"]["preview_parameters"]
            assert not params["write"] and review["constraints_transferred"]
            # Cartesian y coincides with the third lattice vector, not the second.
            restored = read(io.StringIO(params["poscar_content"]), format="vasp")
            assert isinstance(restored, Atoms)
            assert restored.constraints[0].mask.tolist() == [True, True, False]
    # Older archives did not retain the move mask. Recheck the original without editing the archive.
    legacy = dict(partial["frame"])
    legacy.pop("cartesian_move_mask")
    prior = ml(dict(operation="revise_dataset", frames=dict(inline=[legacy])))["receipt"]
    replay = ml(dict(query, receipt=prior, section="dataset_export", frame_ids=["step-1"],
                     ase_label_file=dict(path=str(path), sha256=sha)))["value"]
    assert replay["items"][0]["ase_review"]["status"] == "stored_frame_missing_cartesian_move_mask"

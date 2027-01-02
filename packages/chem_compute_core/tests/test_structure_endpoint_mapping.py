"""Preserve endpoints and restrict the original label to evidence for the same state."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_test_helpers import import_structure_server
from ase.io import read, write
from test_modeling_offline_handoffs import _example, _router


def _inputs(root, *, free=False):
    slab = root / "POSCAR.slab"
    slab.write_text(
        "O-containing support\n1\n12 0 0\n0 12 0\n2 0 24\nCu O\n2 1\n"
        + (
            "Cartesian\n3 3 4\n6 3 4\n2 2 2\n"
            if free
            else "Selective dynamics\nCartesian\n3 3 4 T F F\n6 3 4 T T T\n2 2 2 F F F\n"
        )
    )
    oh = root / "OH.xyz"
    oh.write_text("2\nOH\nO 0 0 0\nH 0 0 1\n")
    return dict(
        slab_path=str(slab),
        adsorbate_path=str(oh),
        output_dir=str(root / "poses"),
        height=1.8,
        placement=dict(
            site_indices=[0], molecule_index=0, molecule_axis=[0, 0, 1], direction="surface_normal"
        ),
    )


def _endpoints(root, source):
    atoms = read(source, format="vasp")
    assert atoms.get_chemical_symbols() == ["Cu", "Cu", "O", "O", "H"]
    assert atoms.get_distance(3, 4) == pytest.approx(1)
    endpoints = {}
    for name, rows, shift in (
        ("intact", [4], [0, 0, 0]),
        ("broken", [4], [0, 0, 1.2]),
        ("moved", [3, 4], [3, 0, 0]),
        ("lifted", [3, 4], [0, 0, 4]),
        ("fixed_drift", [2], [0, 0, 0.4]),
        ("allowed_direct", [0], [0.1, 0, 0]),
        ("locked_direct", [0], [0, 0.1, 0]),
    ):
        target = atoms.copy()
        target.positions[rows] += shift
        path = root / ("CONTCAR." + name)
        write(path, target, format="vasp", direct=True)
        endpoints[name] = path
    return endpoints


def test_mixed_oh_endpoints_advance_independently(tmp_path):
    with _router(tmp_path) as run:
        model = run("structure_build_adsorption_sites", _inputs(tmp_path))
        source = Path(model["candidates"][0]["path"])
        paths = _endpoints(tmp_path, source)
        inputs = {path: path.read_bytes() for path in paths.values()}
        paths["missing"] = tmp_path / "missing"
        key = "structure_adsorption_batch_preflight"
        args = _example(key, "oh_endpoints", tmp_path)
        args["reference"]["path"] = args["reference"]["path"].replace(
            "/project/", str(tmp_path) + "/"
        )
        response = run(key, {**args, "structure_paths": [str(p) for p in paths.values()]})
        result = dict(zip(paths, response["results"], strict=True))
        assert result["missing"]["status"] == "invalid"
        assert response["geometry_ready_paths"] == [
            str(paths[k]) for k in ("intact", "allowed_direct")
        ]
        assert response["status"] == "invalid"
        assert all(path.read_bytes() == content for path, content in inputs.items())
        for name, expected in [
            ("broken", "dissociation"),
            ("moved", "site_migration"),
            ("lifted", "contact_loss_check_desorption"),
        ]:
            row = result[name]
            assert row["status"] == "review"
            endpoint = row["endpoint_identity"]
            assert expected in endpoint["events"]
            assert endpoint["retain_original_label"] is False
            assert endpoint["source_poscar_sha256"] == sha256(inputs[paths[name]]).hexdigest()
            assert endpoint["reference_sha256"] == sha256(source.read_bytes()).hexdigest()
        intact = result["intact"]
        assert intact["adsorbate_indices"] == [3, 4] and intact["slab_indices"] == [0, 1, 2]
        assert intact["selective_dynamics"]["fixed_layer_indices"] == [2]
        assert intact["selective_dynamics"]["frozen_direct_axes"] == {"0": [1, 2], "2": [0, 1, 2]}
        assert intact["endpoint_identity"]["retain_original_label"] is True
        assert result["broken"]["key_bond_lengths"][0]["distance_angstrom"] == pytest.approx(2.2)
        changed = result["broken"]["endpoint_identity"]
        assert changed["original_species_status"] == "changed"
        assert "chemical_bond_changed:4:5" in changed["events"]
        assert "hydrogen_owner_changed:5" in changed["events"]
        assert (
            result["moved"]["endpoint_identity"]["original_species_status"]
            == "declared_checks_passed"
        )
        # A stale acceptance must not mask the nested endpoint evidence.
        parents = [
            dict(task_id=name, numerically_accepted=True, identity_valid=True,
                 retain_original_label=True, original_species_status="declared_checks_passed",
                 endpoint_identity=result[name]["endpoint_identity"])
            for name in ("intact", "broken", "moved", "lifted", "fixed_drift")
        ]
        parents.append(dict(parents[0], task_id="no_acceptance", identity_valid=False))
        parents.append(dict(parents[0], task_id="missing", endpoint_identity=None))
        cases = [
            dict(task_id="next-" + row["task_id"], parent_task_id=row["task_id"])
            for row in parents
        ]
        reviewed = run(key, dict(structure_paths=[], adsorbate_indices=[],
                                 parent_review=dict(parents=parents, cases=cases)))
        assert reviewed["parent_review"]["eligible_for_child_checks"] == ["next-intact"]
        assert reviewed["parent_review"]["review_children"][0]["reason"] == "parent_identity_changed"
        mapped = {k: v for k, v in args.items() if k != "structure_paths"}
        for key in (
            "structure_adsorption_preflight",
            "structure_scientific_preflight_by_task_family",
        ):
            single = dict(mapped, structure_path=str(paths["broken"]))
            if "task_family" in key:
                single["task_family"] = "adsorption"
            row = run(key, single)
            if "task_family" in key:
                row = row["preflight"]
            assert row["endpoint_identity"] == changed
        for name in ("fixed_drift", "locked_direct"):
            assert "frozen_parent_coordinates_changed" in result[name]["problems"]
            assert result[name]["endpoint_identity"]["retain_original_label"] is False


def test_manifests_are_digest_bound_and_must_not_infer_groups_from_elements(tmp_path):
    server = import_structure_server()
    model = server.structure_build_adsorption_sites(_inputs(tmp_path, free=True))
    source = Path(model["candidates"][0]["path"])
    args = dict(structure_path=str(source), candidate_manifest_path=model["manifest_path"])
    derived = server.structure_adsorption_preflight(args)
    assert derived["adsorbate_indices"] == [3, 4] and derived["slab_indices"] == [0, 1, 2]
    assert derived["selective_dynamics"]["frozen_direct_axes"] == {}
    assert derived["selective_dynamics"]["fixed_layer_indices"] == []
    for change in (dict(adsorbate_indices=[2, 4]), dict(fixed_layer_indices=[0])):
        assert server.structure_adsorption_preflight({**args, **change})["status"] == "invalid"
    manifest = Path(model["manifest_path"])
    payload = json.loads(manifest.read_text())
    payload["candidates"][0]["atom_identity_map"][2]["role"] = "adsorbate"
    manifest.write_text(json.dumps(payload))
    assert server.structure_adsorption_preflight(args)["status"] == "invalid"
    assert (
        server.structure_adsorption_preflight(dict(structure_path=str(source)))["status"]
        == "review"
    )


def test_reordered_surface_oxygen_and_missing_hydrogen_rule(tmp_path):
    server = import_structure_server()
    model = server.structure_build_adsorption_sites(_inputs(tmp_path))
    src = model["candidates"][0]["path"]
    atoms = read(src, format="vasp")[[0, 1, 3, 2, 4]]
    current = tmp_path / "CONTCAR"
    write(current, atoms, format="vasp")
    reference = {"path": src, "target_indices": [0, 1, 3, 2, 4]}
    policy = _example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)[
        "adsorption"
    ]
    args = dict(
        structure_path=str(current),
        candidate_manifest_path=model["manifest_path"],
        reference=reference,
        adsorption=policy,
    )
    checked = server.structure_adsorption_preflight(args)
    assert checked["status"] == "ok", checked["problems"]
    assert checked["adsorbate_indices"] == [2, 4] and checked["selective_dynamics"][
        "fixed_layer_indices"
    ] == [3]
    assert checked["endpoint_identity"]["retain_original_label"] is True
    drift = server.structure_adsorption_preflight(
        {**args, "reference": dict(reference, target_indices=[0, 1, 2, 3, 4])}
    )
    assert drift["status"] == "invalid"
    assert "selective_dynamics_mask_changed" in drift["problems"]
    policy["ranges"].pop("H-O")
    unknown = server.structure_adsorption_preflight(args)
    assert unknown["status"] == "review"
    assert unknown["endpoint_identity"]["retain_original_label"] is None
    assert unknown["endpoint_identity"]["original_species_status"] == "not_evaluated"


def test_proton_transfer_is_not_an_intact_oh_or_proof_of_a_reaction(tmp_path):
    reference = tmp_path / "POSCAR"
    reference.write_text(
        "two sites\n1\n12 0 0\n0 12 0\n0 0 24\nCu O H\n2 2 1\nCartesian\n"
        "3 3 4\n6.2 3 4\n3 3 5.8\n6.2 3 5.8\n4 3 5.8\n"
    )
    final = tmp_path / "CONTCAR"
    final.write_text(reference.read_text().replace("\n4 3 5.8", "\n5.2 3 5.8"))
    policy = _example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)[
        "adsorption"
    ]
    result = import_structure_server().structure_adsorption_preflight(
        dict(
            structure_path=str(final),
            adsorbate_indices=[2, 3, 4],
            slab_indices=[0, 1],
            reference={"path": str(reference), "target_indices": list(range(5))},
            adsorption=policy,
        )
    )
    assert result["status"] == "review"
    [event] = result["reference_comparison"]["events"]
    assert event["broken"] == [[2, 4]] and event["formed"] == [[3, 4]]
    assert "possible_proton_transfer" in result["endpoint_identity"]["events"]
    assert result["endpoint_identity"]["retain_original_label"] is False
    assert result["key_bond_lengths"][0]["distance_angstrom"] == pytest.approx(2.2)


def test_empty_batch_without_parent_evidence_cannot_pass():
    result = import_structure_server().structure_adsorption_batch_preflight({"structure_paths": []})
    assert result["status"] == "invalid" and not result["geometry_ready_paths"]


def test_same_bidentate_endpoint_different_initial_contacts(tmp_path):
    # OCO reaches either Cu neighbor of site 0, depending on the starting azimuth.
    slab = tmp_path / "POSCAR.bare"
    slab.write_text(
        "L\n1\n14 0 0\n1 14 0\n2 0 24\nCu\n4\nSelective dynamics\nCartesian\n"
        "3 3 4 T T T\n5.4 3 4 T T T\n3 5.4 4 T T T\n2 2 2 F F F\n"
    )
    xyz = tmp_path / "oco.xyz"
    xyz.write_text("3\nOCO\nO 0 0 0\nC 1.2 0 .55\nO 2.4 0 0\n")
    key = "structure_adsorption_batch_preflight"
    args = _example(key, "paired_oco_endpoints", tmp_path)
    args["adsorption"]["symprec_A"] = 1e-4
    args = json.loads(json.dumps(args).replace("/project/", str(tmp_path) + "/"))
    with _router(tmp_path) as run:
        built = run("structure_build_adsorption_sites", dict(
            slab_path=str(slab), adsorbate_path=str(xyz), output_dir=str(tmp_path / "poses"),
            height=1.8, placement=dict(
                site_indices=[0], local_frame=dict(frame_indices=[0, 1, 2], outward_hint=[0, 0, 1]),
                molecule_index=0, molecule_axis=[0, 0, 1], molecule_tangent=[1, 0, 0],
                direction="surface_normal", azimuth_angles_deg=[0, 90],
            ),
        ))
        paths = args["structure_paths"]
        indices = list(range(7))
        target = read(built["candidates"][1]["path"], format="vasp")
        target.positions[4:, 2] += .03
        for p in paths:
            write(p, target, format="vasp", direct=True)
        refs = args["reference"]["paths_by_structure"]
        assert list(refs) == paths[::-1]
        kept, moved = run(key, args)["results"]
        assert kept["source_poscar_sha256"] == moved["source_poscar_sha256"]
        for row, path in zip((kept, moved), paths, strict=True):
            assert row["reference_path"] == refs[path]
            endpoint = row["endpoint_identity"]
            assert endpoint["reference_sha256"] == sha256(Path(refs[path]).read_bytes()).hexdigest()
            assert row["adsorbate_indices"] == [4, 5, 6]
            assert row["adsorption"]["fragment_contacts"][0]["denticity"] == 2
        assert kept["endpoint_identity"]["retain_original_label"] is True
        assert moved["endpoint_identity"]["retain_original_label"] is False
        assert "site_migration" in moved["endpoint_identity"]["events"]
        # A periodic image of the retained endpoint is a layout review, not
        # another minimum. The other original orientation stays separate.
        wrapped = target.copy()
        wrapped.positions[5] += wrapped.cell[1]
        other = read(built["candidates"][0]["path"], format="vasp")
        other.positions[4:, 2] += .03
        image, distinct = (str(tmp_path / f"CONTCAR.{tag}") for tag in ("wrap", "distinct"))
        write(image, wrapped, format="vasp", direct=True)
        write(distinct, other, format="vasp", direct=True)
        extra_refs = {**refs, image: refs[paths[0]], distinct: refs[paths[1]]}
        batch = run(key, dict(
            args, structure_paths=[*paths, image, distinct],
            reference=dict(paths_by_structure=extra_refs, same_order=True),
        ))
        assert batch["equivalence"]["groups"] == [[0, 1, 2], [3]]
        assert batch["equivalence"]["duplicate_fraction"] == 0.5
        assert batch["geometry_ready_paths"] == [paths[0], distinct]
        assert batch["review_paths"] == [paths[1], image]
        assert batch["results"][:2] == [kept, moved]
        assert batch["results"][2]["endpoint_identity"]["retain_original_label"] is True
        explicit = dict(paths_by_structure=refs, target_indices=indices)
        assert run(key, dict(args, reference=explicit))["results"] == [kept, moved]
        for extra in ({"path": refs[paths[0]]}, {"target_indices": indices}):
            conflict = run(key, dict(args, reference={**args["reference"], **extra}))
            assert len(conflict["invalid_paths"]) == 2
        # Same final geometry, two distinct origins. Reorder equal elements on
        # just one row and ensure batch bindings match both individual calls.
        swapped = str(tmp_path / "CONTCAR.reordered")
        order = [1, 0, 2, 3, 6, 5, 4]
        write(swapped, target[order], format="vasp", direct=True)
        bindings = {
            swapped: dict(candidate_id="rotated", path=refs[paths[1]], target_indices=order),
            paths[0]: dict(candidate_id="retained", path=refs[paths[0]], target_indices=indices),
        }
        request = dict(
            args, structure_paths=[paths[0], swapped], reference=dict(paths_by_structure=bindings),
            initial_frame_pbc=[True, True, False],
        )
        mapped = run(key, request)["results"]
        for item, path in zip(mapped, request["structure_paths"], strict=True):
            ref = bindings[path]
            solo = run("structure_adsorption_preflight", dict(
                structure_path=path, adsorption=args["adsorption"], initial_frame_pbc=request["initial_frame_pbc"],
                candidate_manifest_path=args["candidate_manifest_path"],
                reference=dict(path=ref["path"], target_indices=ref["target_indices"]),
            ))
            assert item == dict(solo, candidate_id=ref["candidate_id"])
            assert item["initial_frame"]["initial_atom_map"] == ref["target_indices"]
        assert mapped[0]["initial_frame"]["initial_hash"] != mapped[1]["initial_frame"]["initial_hash"]
        assert run(key, dict(request, structure_paths=[swapped, paths[0]]))["results"] == mapped[::-1]
        # Exchanging two mobile Cu rows must not split a geometry group.
        # Keep the mapped order for attribution even though the slab set is identical.
        slab_order = [1, 0, 2, 3, 4, 5, 6]
        slab_swap = str(tmp_path / "CONTCAR.slab_swap")
        write(slab_swap, wrapped[slab_order], format="vasp", direct=True)
        grouped = run(key, dict(
            args, structure_paths=[paths[0], slab_swap, distinct],
            reference=dict(paths_by_structure={
                paths[0]: bindings[paths[0]],
                slab_swap: dict(candidate_id="moved", path=refs[paths[1]], target_indices=slab_order),
                distinct: dict(candidate_id="other", path=refs[paths[1]], target_indices=indices),
            }),
        ))
        assert grouped["equivalence"]["groups"] == [[0, 1], [2]]
        second = grouped["results"][1]
        assert second["slab_indices"] == slab_order[:4]
        assert "site_migration" in second["endpoint_identity"]["events"]
        assert second["endpoint_identity"]["retain_original_label"] is False
        bindings[swapped]["candidate_id"] = "retained"
        for row in run(key, request)["results"]:
            assert "duplicate_endpoint_candidate_id" in row["problems"]
            assert row["status"] == "invalid" and "initial_frame" not in row
            assert "manifest_index" not in row
        del bindings[swapped]["candidate_id"]
        remaining, missing_id = run(key, request)["results"]
        assert remaining == mapped[0]
        assert "endpoint_reference_requires_candidate_id" in str(missing_id["problems"])
        assert "initial_frame" not in missing_id
        first = refs.pop(paths[0])
        missing = run(key, args)
        assert missing["invalid_paths"] == [paths[0]]
        assert "endpoint_reference_path_missing" in str(missing["results"][0]["problems"])
        assert missing["results"][1] == moved
        Path(first).write_bytes(Path(first).read_bytes() + b"\n")
        refs[paths[0]] = first
        stale = run(key, args)
        assert stale["invalid_paths"] == [paths[0]]
        assert "candidate_manifest_requires_unique_poscar_match" in str(stale["results"][0]["problems"])
        assert stale["results"][1] == moved


def test_pinned_reference_keeps_unwrapped_images_and_inverts_target_rows(tmp_path):
    from chem_compute_ml.aligned_validation import digest

    build = _inputs(tmp_path)
    slab = Path(build["slab_path"])
    slab.write_text(slab.read_text().replace("3 3 4 T F F", "12.1 3 4 T F F"))
    Path(build["adsorbate_path"]).write_text("2\nOH\nO 0 0 0\nH 0.8 0 0.6\n")
    with _router(tmp_path) as run:
        made = run("structure_build_adsorption_sites", build)
        source = Path(made["candidates"][0]["path"])
        start = read(source, format="vasp")
        order = [1, 2, 0, 3, 4]
        endpoint = start[order]
        endpoint.wrap()
        assert start.positions[4, 0] - endpoint.positions[4, 0] == pytest.approx(12)
        target = tmp_path / "CONTCAR"
        write(target, endpoint, format="vasp", direct=True)
        tool = "structure_adsorption_batch_preflight"
        args = _example(tool, "oh_endpoints", tmp_path)
        args.update(
            structure_paths=[str(target)],
            reference=dict(path=str(source), target_indices=[2, 0, 1, 3, 4]),
        )
        assert "initial_frame" not in run(tool, args)["results"][0]
        args["initial_frame_pbc"] = [True, True, False]
        [row] = run(tool, args)["results"]
        pin = row["initial_frame"]
        assert pin["initial_atom_map"] == order
        expected = dict(
            geometry=dict(
                species=start.get_chemical_symbols(),
                positions_angstrom=start.positions.tolist(),
                cell_angstrom=start.cell.tolist(),
                pbc=args["initial_frame_pbc"],
            ),
            active_mask=[[True, False, False], [True] * 3, [False] * 3, [True] * 3, [True] * 3],
        )
        assert pin["initial"] == dict(expected, mask_basis="direct")
        assert pin["initial_hash"] == digest(expected)
        assert pin["initial_hash"] != row["endpoint_identity"]["reference_sha256"]
        assert row["endpoint_identity"]["retain_original_label"] is True

        # The wrong Cu assignment is ambiguous, not a validated initial pin.
        args["reference"]["target_indices"] = [0, 2, 1, 3, 4]
        [ambiguous] = run(tool, args)["results"]
        assert ambiguous["reference_mapping_review"]["status"] == "ambiguous"
        assert "initial_frame" not in ambiguous
        assert "manifest_index" not in ambiguous


def test_constraint_changes_name_reference_rows_after_wrapping_and_permutation(tmp_path):
    from ase.constraints import FixAtoms, FixScaled

    server = import_structure_server()
    built = server.structure_build_adsorption_sites(_inputs(tmp_path))
    source = built["candidates"][0]["path"]
    target = read(source, format="vasp")[[1, 2, 0, 3, 4]]
    target.positions[1] += target.cell[2]
    target.positions[2] += target.cell[0] * 0.1
    target.positions[4] -= target.cell[0]
    current = tmp_path / "CONTCAR"
    args = _example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)
    args.update(
        structure_paths=[str(current)],
        reference=dict(path=source, target_indices=[2, 0, 1, 3, 4]),
    )

    def endpoint():
        write(current, target, format="vasp", direct=True)
        return server.structure_adsorption_batch_preflight(args)["results"][0]["endpoint_identity"]

    assert "constraint_changes" not in endpoint()
    target.positions[2, 1] += 0.15
    target.set_constraint([FixAtoms([1]), FixScaled(2, mask=[False, False, True])])
    changed = endpoint()
    assert changed["constraint_changes"] == [
        dict(
            reference_row_1based=1, target_row_1based=3, released_direct_axes=["b"],
            newly_frozen_direct_axes=[], moved_frozen_direct_axes=["b"],
        )
    ]
    assert changed["retain_original_label"] is False
    target.positions[1] += 0.01 * target.cell[2]
    changes = endpoint()["constraint_changes"]
    assert changes[0] == changed["constraint_changes"][0]
    assert changes[1]["reference_row_1based"] == 3 and changes[1]["target_row_1based"] == 2
    assert changes[1]["moved_frozen_direct_axes"] == ["c"]


def test_periodic_endpoint_group_keeps_both_origins_but_skips_ambiguous_maps(tmp_path):
    server = import_structure_server()
    build = _inputs(tmp_path)
    del build["placement"]
    built = server.structure_build_adsorption_sites(dict(build, site_types=["top", "bridge"]))
    top, bridge = [row["path"] for row in built["candidates"]]
    refs = {}
    for key, source in (
        ("screen", top), ("reference", bridge), ("broken", top), ("detached", bridge),
        ("unresolved-a", top), ("unresolved-b", bridge),
    ):
        atoms = read(top, format="vasp")
        if key == "reference":
            atoms.positions[4] += atoms.cell[0]
        elif key == "broken":
            atoms.positions[4, 2] += 1.5
        elif key == "detached":
            atoms.positions[3:, 2] += 4
        path = str(tmp_path / f"CONTCAR.{key}")
        write(path, atoms, format="vasp", direct=True)
        refs[path] = dict(
            path=source, candidate_id=key,
            target_indices=[1, 0, 2, 3, 4] if key.startswith("unresolved") else list(range(5)),
        )
    args = _example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)
    args.update(
        structure_paths=list(refs), reference=dict(paths_by_structure=refs),
        initial_frame_pbc=[True, True, False],
    )
    args["adsorption"]["symprec_A"] = 1e-5
    result = server.structure_adsorption_batch_preflight(args)
    group = result["equivalence"]
    assert group["groups"] == [[0, 1], [2], [3]]
    assert group["duplicate_fraction"] == 0.25 and group["evaluated_count"] == 4
    assert group["skipped"] == [
        dict(index=i, reason="substrate_mapping_or_exchange_unresolved") for i in (4, 5)
    ]
    first, second, broken, detached, *unresolved = result["results"]
    assert first["initial_frame"]["initial_hash"] != second["initial_frame"]["initial_hash"]
    assert first["source_poscar_sha256"] != second["source_poscar_sha256"]
    assert first["endpoint_identity"]["retain_original_label"] is True
    assert "site_migration" in second["endpoint_identity"]["events"]
    assert second["endpoint_identity"]["retain_original_label"] is False
    assert "dissociation" in broken["endpoint_identity"]["events"]
    assert "contact_loss_check_desorption" in detached["endpoint_identity"]["events"]
    for row in unresolved:
        assert row["status"] == "review" and "initial_frame" not in row
        assert row["source_poscar_sha256"] == first["source_poscar_sha256"]


def test_manifest_cannot_reassign_an_initial_path_to_a_sibling(tmp_path):
    build = _inputs(tmp_path)
    del build["placement"]
    build["site_types"] = ["top", "bridge", "hollow"]
    with _router(tmp_path) as run:
        made = run("structure_build_adsorption_sites", build)
        sources = [Path(c["path"]) for c in made["candidates"]]
        originals = [src.read_bytes() for src in sources]
        refs = {}
        for i, source in enumerate(sources):
            target = tmp_path / f"CONTCAR.{i}"
            target.write_bytes(originals[i])
            refs[str(target)] = dict(
                path=str(source), target_indices=list(range(5)), candidate_id=f"ads{i}"
            )
        tool = "structure_adsorption_batch_preflight"
        args = _example(tool, "oh_endpoints", tmp_path)
        args["adsorption"]["symprec_A"] = 1e-5
        args.update(
            structure_paths=list(refs), initial_frame_pbc=[True, True, False],
            reference=dict(paths_by_structure=refs),
        )
        before = run(tool, args)["results"]
        assert len({r["initial_frame"]["initial_hash"] for r in before}) == 3
        # Neither rearranged Cu rows nor a moved H can replace the original.
        lines = originals[0].splitlines(keepends=True)
        lines[9], lines[10] = lines[10], lines[9]
        sources[0].write_bytes(b"".join(lines))
        sources[1].write_bytes(originals[1].replace(b"6.8", b"6.9"))
        changed = run(tool, args)
        assert changed["invalid_paths"] == list(refs)[:2]
        assert all("initial_frame" not in r for r in changed["results"][:2])
        assert changed["results"][2] == before[2]

        # A sibling has a valid digest, but not for this registered initial path.
        sources[1].write_bytes(originals[1])
        sources[0].write_bytes(originals[1])
        replaced = run(tool, args)
        assert replaced["invalid_paths"] == list(refs)[:1]
        bad = replaced["results"][0]
        assert "candidate_manifest_path_digest_conflict" in str(bad["problems"])
        assert bad["candidate_id"] == "ads0" and "initial_frame" not in bad
        assert replaced["equivalence"]["groups"] == [[1], [2]]
        assert replaced["results"][1:] == before[1:]
        # Filtered endpoint indices are not builder indices. Only use a
        # manifest index with its exact manifest, never as clearance.
        paths = list(refs)
        ordered = dict(args, structure_paths=[paths[2], paths[0], paths[1]])
        shuffled = run(tool, ordered)["results"]
        assert [r.get("manifest_index") for r in shuffled] == [2, None, 1]
        assert [r["candidate_id"] for r in shuffled] == ["ads2", "ads0", "ads1"]
        assert shuffled[0]["status"] == "review" and shuffled[0]["review_reasons"]
        assert not any(r["can_promote_to_success"] for r in shuffled)
        manifest = Path(made["manifest_path"])
        digest = sha256(manifest.read_bytes()).hexdigest()
        assert [r.get("candidate_manifest_sha256") for r in shuffled] == [digest, None, digest]
        assert [r["manifest_index"] for r in shuffled if r["status"] == "ok"] == [1]

        # A separately archived copy of the original is still usable by digest.
        archived = tmp_path / "archived.POSCAR"
        archived.write_bytes(originals[0])
        refs[next(iter(refs))]["path"] = str(archived)
        recovered = run(tool, args)["results"][0]
        assert recovered["initial_frame"] == before[0]["initial_frame"]
        assert recovered["endpoint_identity"] == before[0]["endpoint_identity"]
        del args["candidate_manifest_path"]
        assert all("initial_frame" not in row for row in run(tool, args)["results"])

"""Keep independent spectra readable and require usable modes for thermal corrections."""
from __future__ import annotations

import json

import pytest
from _mcp_test_helpers import import_vasp_server


@pytest.fixture
def parse(tmp_path):
    server = import_vasp_server()
    return lambda **kwargs: server.vasp_parse_phonon({"workdir": str(tmp_path), **kwargs})


def spectrum(row="1 f = 3 THz 100 cm-1 12.4 meV\n"):
    return ("Iteration 1( 1)\naborting loop because EDIFF is reached\n" + row
            + "General timing and accounting informations\n")


@pytest.mark.parametrize("bad", [
    "frequency: 4.5junk\n",
    "frequency: 3\nfrequency: .nan\n",
    "frequency: 1e999\n",
    "frequency_unit: cm-1\nfrequency: 4\n",
    "natom: 1\nnqpoint: 2\nphonon:\n- band: [{frequency: 1}]\n",
    None,
])
def test_bad_optional_band_does_not_hide_complete_outcar(parse, tmp_path, bad):
    (tmp_path / "OUTCAR").write_text(spectrum())
    band = tmp_path / "band.yaml"
    if bad is None:
        band.mkdir()
    else:
        band.write_text(bad)
    result = parse(temperature_k=300, expected_mode_count=1)
    assert result["frequency_source"] == "OUTCAR"
    assert result["harmonic_thermochemistry"]["zero_point_energy_ev"] == pytest.approx(.0062)
    assert "band.yaml" in result["spectrum_source_issues"]


def test_phonopy_spectrum_fallback_and_signed_modes(parse, tmp_path):
    (tmp_path / "phonopy.yaml").write_text("# frequency: 1\nmin_frequency: 2\n")
    band = tmp_path / "band.yaml"
    band.write_text("natom: 1\nnqpoint: 1\nphonon:\n- q-position: [0, 0, 0]\n  band:\n"
                    "  - frequency: -1e-9\n  - frequency: 0\n  - frequency: 3.0 # optical\n")
    result = parse()
    assert result["frequency_source"] == "band.yaml"
    assert result["frequency_count"] == 3
    assert result["imaginary_modes"] == [-1e-9]
    assert result["zero_mode_count"] == 1
    assert result["spectrum_review"] == "imaginary_modes_observed"


@pytest.mark.parametrize("line,issue", [
    ("1 f = 0 THz 0 cm-1 0.01 meV\n", "zero_frequency_requires_explicit_method"),
    ("1 f = -3 THz 100 cm-1 12.4 meV\n", "frequency_sign_mismatch"),
    ("1 f = ... THz 100 cm-1 12.4 meV\n", "invalid_frequency_mode_record"),
    ("1 f = 1e999 THz 100 cm-1 12.4 meV\n", "invalid_frequency_mode_record"),
    ("1 f = 3 THz 1e999 cm-1 12.4 meV\n", "invalid_frequency_mode_record"),
    ("1 f = 3 THz 100 cm-1 12.4 meV\n0 f = 3 THz 100 cm-1 12.4 meV\n", "invalid_frequency_mode_record"),
    ("2 f = 3 THz 100 cm-1 12.4 meV\n", "frequency_mode_index_gap"),
    ("1 f = 3 THz 100 cm-1 12.4 meV\n" * 2, "duplicate_frequency_mode_index"),
])
def test_mode_records_match_science_review(parse, tmp_path, line, issue):
    from chem_compute_vasp.project_engine import _native_method_observation
    from chem_compute_vasp.text_output import stream_outcar_summary
    from servers.vasp_convergence import frequency_science_review

    path = tmp_path / "OUTCAR"
    path.write_text(spectrum(line))
    result = parse(temperature_k=300, expected_mode_count=1)
    summary = result["outcar_frequency_summary"]
    assert summary["execution_verified"] and summary["status"] == "REVIEW"
    assert issue in summary["mode_blockers"]
    assert result["harmonic_thermochemistry"]["status"] == "unavailable"
    review = frequency_science_review(
        {"expected_frequency_modes": 1, "allowed_imaginary_mode_count": 0},
        stream_outcar_summary(path), is_frequency=True,
    )
    assert review["status"] == "needs_review" and issue in review["blockers"]
    received = _native_method_observation(
        tmp_path, "frequency", {"incar_tags": {"IBRION": 5}, "expected_frequency_modes": 1},
        stream_outcar_summary(path), {"OUTCAR": path.read_bytes()},
    )
    assert received["status"] == "partial" and issue in received["blockers"]


def test_bad_only_spectrum_does_not_report_success(parse, tmp_path):
    (tmp_path / "band.yaml").write_text("frequency: 4oops\n")
    result = parse()
    assert result["status"] == "unavailable"
    assert result["spectrum_source_issues"] == {"band.yaml": "invalid_phonopy_number"}


def test_legacy_summary_with_zero_mode_requires_review():
    import_vasp_server()
    from servers.vasp_convergence import frequency_science_review

    result = frequency_science_review(
        {"expected_frequency_modes": 1, "allowed_imaginary_mode_count": 0},
        {"frequency_mode_count": 1, "frequency_zero_mode_count": 1}, is_frequency=True,
    )
    assert result["status"] == "needs_review"
    assert result["blockers"] == ["zero_frequency_requires_explicit_method"]


def test_pending_frequency_gap_is_not_saved_as_a_permanent_blocker(tmp_path):
    from chem_compute_vasp.text_output import outcar_collector

    checkpoint = {}
    collect, snapshot = outcar_collector(tmp_path / "POSCAR", checkpoint=checkpoint)
    collect("2 f = 3 THz 100 cm-1 12.4 meV\n")
    assert snapshot()["frequency_mode_blockers"] == ["frequency_mode_index_gap"]
    assert snapshot()["frequency_mode_blockers"] == ["frequency_mode_index_gap"]
    resume, final = outcar_collector(tmp_path / "POSCAR", checkpoint=checkpoint)
    resume("1 f = 2 THz 66.7 cm-1 8.3 meV\n")
    assert final()["frequency_mode_blockers"] == []
    resume("2 f = 3 THz 100 cm-1 12.4 meV\n")
    assert final()["frequency_mode_blockers"] == ["duplicate_frequency_mode_index"]


@pytest.mark.parametrize("field,value", [
    ("nqpoint", True), ("frequency", True), ("q-position", "000"),
    ("q-position", [False, 0, 0]), ("frequency", "3x"),
])
def test_invalid_mesh_cannot_produce_thermal_rows(parse, tmp_path, field, value):
    point = {"q-position": [0, 0, 0], "weight": 1, "band": [{"frequency": n} for n in (1, 2, 3)]}
    mesh = {"mesh": [1, 1, 1], "nqpoint": 1, "natom": 1, "phonon": [point]}
    if field == "nqpoint":
        mesh[field] = value
    elif field == "frequency":
        point["band"][0][field] = value
    else:
        point[field] = value
    (tmp_path / "mesh.yaml").write_text(json.dumps(mesh))
    (tmp_path / "OUTCAR").write_text(spectrum())
    result = parse(mesh_temperatures_k=[0, 300], temperature_k=300, expected_mode_count=1)
    assert result["status"] == "partial"
    assert result["mesh_review"]["status"] == "unavailable"
    assert "thermal_rows" not in result["mesh_review"]
    assert result["harmonic_thermochemistry"]["status"] == "computed"


def test_neb_geometry_copy_cannot_override_collected_poscar(tmp_path, monkeypatch):
    import_vasp_server()
    from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint
    from packages.chem_compute_vasp.tests.test_neb_barrier_qualification import (
        _observation,
        _request,
    )
    from servers.vasp_neb_observation import vasp_neb_qualify_barrier

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    original = _observation()
    settings = {"temperature_k": 300, "expected_mode_count": 2, "reuse_frequency_observations": True}
    images, locations = [], {}
    for role, image in zip(("initial", "transition", "final"), original.images, strict=True):
        folder = tmp_path / role
        folder.mkdir()
        geometry = f"H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n2\nCartesian\n{int(image.image_id)} 0 0\n5 5 5\n"
        fingerprint = parse_neb_structure_fingerprint(geometry, source_file=image.structure.source_file)
        images.append(image.model_copy(update={"structure": fingerprint}))
        (folder / "POSCAR").write_text(geometry)
        locations[role] = str(folder / "POSCAR")
        mode = "f/i" if role == "transition" else "f"
        (folder / "OUTCAR").write_text(spectrum(
            f"1 {mode} = 2 THz 66.7 cm-1 8.3 meV\n2 f = 3 THz 100 cm-1 12.4 meV\n"
        ))
        settings[role + "_outcar"] = str(folder / "OUTCAR")
    settings["frequency_structures"] = locations
    request = _request(observation=original.model_copy(update={"images": tuple(images)}))

    def read():
        return vasp_neb_qualify_barrier({
            "request": request.model_dump(mode="json"), "harmonic_correction": settings,
        })["harmonic_barriers"]

    poscar = tmp_path / "initial/POSCAR"
    copy = tmp_path / "copy"
    copy.write_bytes(poscar.read_bytes())
    locations["initial"] = str(copy)
    good = read()
    assert good["status"] == "review"
    assert all(not state["reused"] for state in good["frequency_replay"].values())
    assert all(state["reused"] for state in read()["frequency_replay"].values())
    poscar.write_bytes((tmp_path / "final/POSCAR").read_bytes())
    failed = read()
    assert failed["status"] == "unavailable" and "forward" not in failed
    assert failed["ready_frequency_states"] == ["transition", "final"]
    assert failed["reason"] == "frequency_collected_poscar_conflict:initial"
    assert not failed["frequency_replay"]["initial"]["reused"]
    assert failed["frequency_replay"]["transition"]["reused"]
    assert failed["retry_frequency_artifacts"]["initial"][0]["path"] == str(poscar)
    poscar.write_bytes(copy.read_bytes())
    assert read()["forward"] == good["forward"]


def test_mesh_cryogenic_limit_matches_phonopy_at_room_temperature(parse, tmp_path):
    import numpy as np
    from phonopy.phonon.thermal_properties import mode_cv, mode_F, mode_S
    from phonopy.physical_units import get_physical_units

    points = [{"q-position": [x, 0, 0], "weight": w, "band": [{"frequency": v} for v in modes]}
              for x, w, modes in [(0, 1, [0, 0, 0]), (1/3, 2, [3, 4, 6])]]
    mesh = {"mesh": [3, 1, 1], "nqpoint": 2, "natom": 1, "phonon": points}
    (tmp_path / "mesh.yaml").write_text(json.dumps(mesh))
    result = parse(mesh_temperatures_k=[0, .05, 300], interpolate_k=[.01])["mesh_review"]
    assert result["status"] == "review"
    assert result["excluded_gamma_zero_modes"] == 3
    energies = np.array([3, 4, 6]) * get_physical_units().THzToEv
    zpe = energies.sum() / 3
    assert result["interpolation"][0]["direct_ev"] == pytest.approx(zpe)
    zero, low, room = result["thermal_rows"]
    for row in (zero, low):
        assert row["helmholtz_ev"] == row["internal_energy_ev"] == pytest.approx(zpe)
        assert row["entropy_ev_k"] == row["heat_capacity_ev_k"] == 0
    for key, fn in (("helmholtz_ev", mode_F), ("heat_capacity_ev_k", mode_cv), ("entropy_ev_k", mode_S)):
        assert room[key] == pytest.approx(2 * fn(300, energies).sum() / 3, abs=1e-14)


def test_neb_rejects_conflicting_preparation_even_when_local_input_matches(tmp_path, monkeypatch):
    import hashlib

    import_vasp_server()
    from servers.vasp_family_checks import _project_saddle_runs

    from chem_compute_ops import project_task_store

    root = tmp_path / "03_计算/path_01"
    for image in ("00", "01", "02"):
        (root / image).mkdir(parents=True)
    files = {"INCAR": "IMAGES=1\n", "POSCAR": "H3", "KPOINTS": "Gamma"}
    hashes = {"POTCAR": "a"*64}
    for name, value in files.items():
        (root / name).write_text(value)
        hashes[name] = hashlib.sha256(value.encode()).hexdigest()
    binding = {"target": "fixture", "remote_workdir": "/fixture/path"}
    record = {
        "calculation_id": "run-1", "scheduler_terminal_confirmed": True,
        "context": {**binding, "engine": "vasp", "local_bundle_dir": str(root)},
        "retained_vasp_collection": {
            **binding, "task_id": "path", "calculation_id": "run-1",
            "directory_relative": str(root.relative_to(tmp_path)),
        },
        "preparation_plan": {"local_hashes": {**hashes, "INCAR": "f"*64}},
        "input_identity": {name: {"sha256": digest} for name, digest in hashes.items()},
    }
    monkeypatch.setattr(project_task_store, "selected_latest_tasks", lambda args: [record])
    with pytest.raises(ValueError, match="saddle_task_preparation_mismatch:path:INCAR"):
        _project_saddle_runs(root, {"project_tasks": {"path": "path"}}, "neb", "acceptance", {})


def test_saddle_mode_replay_invalidates_replaced_outcar(tmp_path, monkeypatch):
    import hashlib
    import os

    import_vasp_server()
    from servers.vasp_neb_observation import _transition_mode

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    source = tmp_path / "OUTCAR"
    text = "1 f/i = 3 THz 100 cm-1 12.4 meV\nX Y Z dx dy dz\n0 0 0 1 0 0\n"
    source.write_text(text)
    stat = source.stat()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    values, cold = _transition_mode(source, 1, digest, True)
    assert cold == {"reused": False, "outcar_bytes_read": stat.st_size}
    assert values.tolist() == [[0, 0, 0, 1, 0, 0]]
    assert _transition_mode(source, 1, digest, True)[1] == {"reused": True, "outcar_bytes_read": 0}
    replacement = tmp_path / "other"
    replacement.write_text(text.replace("0 1 0 0", "0 0 1 0"))
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(source)
    with pytest.raises(ValueError, match="frequency_file_changed_or_truncated"):
        _transition_mode(source, 1, digest, True)
    new_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    values, fresh = _transition_mode(source, 1, new_digest, True)
    assert values.tolist() == [[0, 0, 0, 0, 1, 0]] and not fresh["reused"]


@pytest.fixture
def qha():
    from _mcp_test_helpers import skill_example

    return skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phonon_qha")["arguments"]["qha"]


def test_distinct_volumes_cannot_share_one_structure(parse, qha):
    points = qha["volume_points"]
    points[0]["structure_sha256"] = "a" * 64
    points[1]["structure_sha256"] = "A" * 64
    result = parse(qha=qha)
    assert result["reason"] == "phonon_qha_duplicate_volume_structure"
    assert "gibbs_free_energy_ev_per_cell" not in result


def test_unknown_imaginary_count_is_distinct_from_zero_across_volume_series(parse, qha):
    points = qha["volume_points"]
    points[0]["imaginary_mode_count"] = 0
    result = parse(qha=qha)
    assert result["status"] == "review"
    assert result["point_imaginary_mode_count"] == [0, None, None, None, None]
    assert result["scientific_qualification_status"] == "not_evaluated"
    points[-1]["imaginary_mode_count"] = 1
    blocked = parse(qha=qha)
    assert blocked["status"] == "blocked"
    assert blocked["point_imaginary_mode_count"] == [0, None, None, None, 1]
    assert [item["source_ref"] for item in blocked["retry_points"]] == [points[-1]["source_ref"]]


@pytest.mark.parametrize("damage,reason", [
    ("mesh", "meshes_must_be_distinct"),
    ("source_ref", "sources_must_be_distinct"),
    ("volume", "volume_source_mismatch"),
    ("skew", "tensor_not_symmetric"),
])
def test_failed_optional_transport_keeps_independent_qha_fit(parse, qha, damage, reason):
    volume = qha["volume_points"][2]
    rows = [
        {"source_ref": str(n), "mesh": [n] * 3, "kappa_tensors_w_m_k": [
            [[10, 0, 0], [0, 11, 0], [0, 0, 12]]
        ]}
        for n in [3, 5]
    ]
    handoff = {
        "volume_source_ref": volume["source_ref"], "volume_angstrom3": volume["volume_angstrom3"],
        "temperature_k": [300], "comparison_tolerance_w_m_k": .1, "mesh_results": rows,
    }
    qha["transport_handoff"] = handoff
    valid = parse(qha=qha)
    assert valid["transport_handoff"]["status"] == "review"
    if damage == "volume":
        handoff["volume_angstrom3"] += 1
    elif damage == "skew":
        rows[0]["kappa_tensors_w_m_k"][0][0][1] = 2
    else:
        rows[0][damage] = rows[1][damage]
    partial = parse(qha=qha)
    assert partial["status"] == "partial" and partial["reason"] == "phonon_qha_transport_" + reason
    assert partial["transport_handoff"] == {"status": "unavailable", "reason": partial["reason"]}
    assert partial["source_sha256"] == valid["source_sha256"]
    assert partial["gibbs_free_energy_ev_per_cell"] == pytest.approx(valid["gibbs_free_energy_ev_per_cell"])
    assert partial["equilibrium_volume_angstrom3"] == pytest.approx(valid["equilibrium_volume_angstrom3"])


def test_independent_mesh_failure_blocks_reuse_without_discarding_tensor(parse, tmp_path, monkeypatch):
    from chem_compute_vasp import phonon_transport

    key = "kappa_tensors_w_m_k"
    tensor = [[[10, 0, 0], [0, 11, 0], [0, 0, 12]]]
    monkeypatch.setattr(phonon_transport, "read_thermal_conductivity", lambda *_: {
        "primitive_cell": {}, "status": "review", key: tensor,
    })
    (tmp_path / "mesh.yaml").write_text("corrupted")
    result = parse(phono3py={"harmonic_mesh": {"source_sha256": "0" * 64, "soft_mode_threshold_thz": 0}})
    report = result["phono3py"]
    assert result["status"] == "partial"
    assert report["status"] == "blocked" and report[key] == tensor
    assert report["harmonic_mesh"]["blockers"] == ["phonopy_mesh_source_digest_mismatch"]


def test_duplicate_equilibrium_transport_does_not_erase_unrelated_point(parse, qha, monkeypatch):
    from chem_compute_vasp import phonon_transport

    base = parse(qha=qha)
    at_zero = base["equilibrium_volume_angstrom3"][0]
    calls = []

    def read(workdir, spec):
        calls.append(spec["kappa_file"])
        return {
            "primitive_cell": {"primitive_volume_angstrom3": at_zero},
            "temperature_k": [0], "source_sha256": "f" * 64, "mesh": [3, 3, 3],
            "solver_evidence": "lbte_with_rta_companion",
            "kappa_tensors_w_m_k": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
        }

    monkeypatch.setattr(phonon_transport, "read_thermal_conductivity", read)
    qha["equilibrium_transport"] = {
        "volume_tolerance_angstrom3": .01,
        "sources": [{"temperature_k": t, "phono3py": {"kappa_file": name}}
                    for t, name in [(300, "a"), (0, "b"), (300, "c")]],
    }
    partial = parse(qha=qha)
    assert partial["status"] == "partial" and calls == ["b"]
    bad, good = partial["equilibrium_transport"]
    assert bad["transport"]["reason"] == "phonon_qha_transport_temperatures_must_be_distinct"
    assert good["transport"]["status"] == "review"
    assert partial["equilibrium_volume_angstrom3"] == pytest.approx(base["equilibrium_volume_angstrom3"])


def test_optional_procar_damage_keeps_dos_and_eigenvalues(tmp_path):
    server = import_vasp_server()
    (tmp_path / "DOSCAR").write_text("h\n" * 5 + "10 -10 2 5.5 1\n-1 0.1\n0 0.2\n")
    (tmp_path / "EIGENVAL").write_text("h\n" * 5 + "2 1 2\n0 0 0 1\n1 4.0 2\n2 6.0 0\n")
    source = tmp_path / "PROCAR"

    def read(header, values):
        source.write_text(f"# of k-points: {header} # of bands: 2 # of ions: 1\n{values}\n")
        result = server.vasp_parse_dos_band({"workdir": str(tmp_path)})
        assert result["band_gap"] == 2 and result["fermi_energy"] == 5.5
        return result["procar_summary"]

    assert read("9" * 5000, "tot 1 2")["status"] == "unavailable"
    assert not read(1, "total energies 1 2 3\ntot 1 1E999\ntot 1 2junk")["has_projection_weights"]
    restored = read(1, "tot 0.2 0.3 0.5\ntot 0.5 0.2 0.7")
    assert restored["projection_row_count"] == 2 and restored["status"] == "review"
    assert restored["scope"] == "full_file_summary"


def test_family_parser_and_frequency_reader_share_outcar_observations(parse, tmp_path):
    from servers.vasp_output_routes import parse_family_output

    (tmp_path / "OUTCAR").write_text(spectrum("1 f/i = 3 THz 100 cm-1 12.4 meV\n"))
    (tmp_path / "band.yaml").write_text("frequency: not-a-number\n")
    result = parse_family_output("phonon", tmp_path)
    assert result == parse()
    assert result["frequency_source"] == "OUTCAR"
    assert result["frequency_count"] == result["imaginary_mode_count"] == 1
    assert result["outcar_frequency_summary"]["execution_verified"]


@pytest.mark.parametrize("kind", ["missing", "directory", "symlink", "empty", "nonempty"])
def test_phonon_handoff_requires_a_nonempty_local_file(parse, tmp_path, kind):
    from servers.vasp_output_routes import build_postprocess_route, postprocess_tool_ready

    path = tmp_path / "FORCE_CONSTANTS"
    if kind == "directory":
        path.mkdir()
    elif kind == "symlink":
        (tmp_path / "other").write_text("unrelated")
        path.symlink_to(tmp_path / "other")
    elif kind == "empty":
        path.touch()
    elif kind == "nonempty":
        path.write_text("1\n1 1\n2 0 0\n0 2 0\n0 0 2\n")
    ready = kind == "nonempty"
    step, = build_postprocess_route(tmp_path, "phonon")["steps"]
    assert step["ready"] == ready == parse()["force_constants_present"]
    assert step["missing_inputs"] == ([] if ready else ["FORCE_CONSTANTS"])
    assert postprocess_tool_ready(step["tool"], {path.name: path}) == ready

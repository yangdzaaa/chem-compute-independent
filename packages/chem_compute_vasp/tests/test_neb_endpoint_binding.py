"""Check the selected fixed references before preparing a peak Hessian."""

import hashlib

import pytest
from chem_compute_vasp.neb_observation import VaspNebObservation
from jsonschema import validate
from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server

from .test_neb_barrier_qualification import _input_evidence, _request, _write_checked_band


def _call(args, tool):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool(
        {**request, "execution_mode": "assist", "arguments": args}
    )
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


@pytest.mark.parametrize("image,source,x", [("00", "POSCAR", 1), ("02", "CONTCAR", 2)])
def test_checked_endpoint_must_match_final_evaluated_energy_frame(tmp_path, image, source, x):
    _write_checked_band(tmp_path)
    incar = tmp_path / "INCAR"
    inp = _input_evidence()
    values = inp.model_dump(exclude={"evidence_id", "content_sha256", "incar_sha256"})
    evidence = inp.issue(incar_sha256=hashlib.sha256(incar.read_bytes()).hexdigest(), **values)
    folder = tmp_path / image
    # First ionic iteration at x+3, final evaluated frame at x.
    out = folder / "OUTCAR"
    out.write_text(
        out.read_text().replace(
            " Iteration 1( 1)",
            (
                " Iteration 1( 1)\n POSITION TOTAL-FORCE\n ---\n"
                f" {x + 3} 0 0 0.1 0 0\n ---\n total drift: 0 0 0\n"
                " free energy TOTEN = -8 eV\n Iteration 2( 1)"
            ),
        )
    )
    osz = folder / "OSZICAR"
    osz.write_text(" 1 F= -8 E0= -8\n" + osz.read_text().replace(" 1 F=", " 2 F="))
    selected = folder / source
    original = selected.read_text()
    if source == "CONTCAR":
        (folder / "POSCAR").unlink()
    else:
        # Unrelated CONTCAR must not override the fixed endpoint.
        (folder / "CONTCAR").write_text(original.replace(f"{x}.0 0 0", "9.0 0 0"))
    for shift in (3, 10):
        selected.write_text(original.replace(f"{x}.0 0 0", f"{x + shift}.0 0 0"))
        obs = VaspNebObservation.model_validate(
            _call(dict(workdir=str(tmp_path)), "vasp_neb_check")
        )
        row = obs.images[int(image)]
        assert row.structure.source_file == source and row.ionic_step == 2
        frame = getattr(row, source.lower() + "_force_frame")
        assert frame.maximum_position_difference_angstrom == pytest.approx(3 if shift == 3 else 0)
        request = _request(observation=obs, input_evidence=evidence).model_dump(mode="json")
        args = dict(request=request)
        if shift == 3:
            args["prepare_ts_frequency"] = dict(
                neb_workdir=str(tmp_path),
                output_directory="fd",
                potim_angstrom=0.015,
            )
        result = _call(args, "vasp_neb_qualify_barrier")
        assert result["relative_energies_ev"] == pytest.approx([0, 0.8, 0.2])
        if shift == 3:
            reason = f"image:{image}:{source.lower()}_force_frame_mismatch"
            assert result["gate"]["blockers"] == [reason]
            assert result["forward_barrier_ev"] is result["transition_image_id"] is None
            assert result["ts_frequency_input"]["reason"] == reason
            assert not (tmp_path / "fd").exists()
        else:
            assert result["gate"]["status"] == "pass"
            assert result["forward_barrier_ev"] == pytest.approx(0.8)


def test_checked_band_requires_evaluated_geometry_also_between_peak_and_endpoint(tmp_path):
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        skill_example,
        start_mcp_server,
    )

    from .test_neb_barrier_qualification import _path_evidence

    ids = ("00", "01", "02", "03")
    _write_checked_band(tmp_path, (-10, -9.2, -9.5, -9.8))
    check = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_check", case="collected_images")
    check["arguments"]["workdir"] = str(tmp_path)
    qualify = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_neb_qualify_barrier",
        case="transition_hessian", reference="vasp-mcp-workflows.md",
    )
    qualify["arguments"]["prepare_ts_frequency"]["neb_workdir"] = str(tmp_path)
    inp = _input_evidence(image_ids=ids)
    values = inp.model_dump(exclude={"evidence_id", "content_sha256", "incar_sha256"})
    evidence = inp.issue(incar_sha256=hashlib.sha256((tmp_path / "INCAR").read_bytes()).hexdigest(), **values)
    with start_mcp_server("compute") as proc:
        initialize_mcp(proc)

        def evaluate(n):
            obs = VaspNebObservation.model_validate(call_mcp_tool(proc, "chem_compute_call_tool", check, n)["result"])
            qualify["arguments"]["request"] = _request(
                observation=obs, input_evidence=evidence, path_evidence=_path_evidence(image_ids=ids),
            ).model_dump(mode="json")
            return obs, call_mcp_tool(proc, "chem_compute_call_tool", qualify, n + 1)["result"]

        # A stale starting geometry selected when CONTCAR is absent, then a different nonpeak update.
        for n, image, source, x in ((2, "01", "POSCAR", "1.5"), (6, "02", "CONTCAR", "2.0")):
            selected = tmp_path / image / source
            if source == "POSCAR":
                (tmp_path / image / "CONTCAR").unlink()
            original = selected.read_text()
            selected.write_text(original.replace(f"{x} 0 0", "4.5 0 0"))
            obs, bad = evaluate(n)
            assert obs.images[int(image)].structure.source_file == source
            reason = f"image:{image}:{source.lower()}_force_frame_mismatch"
            frame = getattr(obs.images[int(image)], source.lower() + "_force_frame")
            assert frame.maximum_position_difference_angstrom == pytest.approx(4.5 - float(x))
            assert bad["gate"]["blockers"] == [reason]
            assert bad["relative_energies_ev"] == pytest.approx([0, 0.8, 0.5, 0.2])
            assert bad["forward_barrier_ev"] is bad["reverse_barrier_ev"] is bad["transition_image_id"] is None
            assert bad["ts_frequency_input"]["reason"] == reason
            selected.write_text(original)
            _, good = evaluate(n + 2)
            assert good["gate"]["status"] == "pass"
            assert good["forward_barrier_ev"] == pytest.approx(0.8)
            assert good["reverse_barrier_ev"] == pytest.approx(0.6)
            assert good["transition_image_id"] == "01"
            if source == "POSCAR":
                (tmp_path / image / "CONTCAR").write_text(original)


def test_local_parse_distinguishes_archived_input_from_evaluated_endpoint(tmp_path):
    _write_checked_band(tmp_path)
    out = tmp_path / "02/OUTCAR"
    template = out.read_text()
    cell = " direct lattice vectors  reciprocal lattice vectors\n 10 0 0\n 0 10 0\n 0 0 10\n"
    header = cell + " position of ions in fractional coordinates\n 0.2 0 0\n" + " padding\n" * 31000

    def review(x, last_cell=cell):
        log = template.replace(" Iteration", header + " Iteration").replace(" POSITION", last_cell + " POSITION")
        out.write_text(log.replace(" 2.0 0 0 0.02", f" {x} 0 0 0.02"))
        result = _call(dict(workdir=str(tmp_path)), "vasp_parse_neb")
        row = result["images"][-1]
        assert row["final_energy_ev"] == -9.8
        assert "endpoint_geometry_review" not in result["images"][1]
        data = row["endpoint_geometry_review"]
        assert not data["mapping_verified"]
        assert data["outcar_input"]["status"] == "matching_positions"
        return data

    shifted = review(12)
    assert shifted["outcar_final_force"]["matches_only_after_periodic_wrap"]
    assert "row_review" not in shifted
    displaced = review(12.1)
    assert displaced["outcar_final_force"]["maximum_position_difference_angstrom"] == pytest.approx(.1)
    assert displaced["row_review"]["status"] == "same_order_still_displaced"
    for lattice, status in [("", "unavailable"), (cell.replace("10", "11"), "different")]:
        unknown = review(12, lattice)
        assert unknown["outcar_final_force"] == {"cell": status}
        assert "row_review" not in unknown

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

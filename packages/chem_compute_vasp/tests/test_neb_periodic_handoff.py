"""Oblique Cu/H hop: keep frozen images and raw endpoint provenance distinct."""

from hashlib import sha256
from io import StringIO
from itertools import count

import numpy as np
import pytest
from chem_compute_vasp.modeling import LocalStructureSnapshot, review_neb_candidate_path
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

from .test_neb_band import band as band


def test_mcp_shortest_path_with_translated_support():
    from ase.io.vasp import read_vasp

    with start_mcp_server("compute") as server:
        initialize_mcp(server)
        ids = count(2)

        def interpolate(*, pbc=(True, True, True), fixed_x=1, shortest=True, swap_height=None):
            def endpoint(name, x, h):
                coords = [[x, 0.5, 0.25], [0.4, 0.4, 0.4], [h, 0.5, 0.6]]
                if swap_height is not None:
                    left, right = (0.3, 0.6) if name == "initial" else (0.6, 0.3)
                    coords[1:] = [[left, 0.5, 0.01], [right, 0.5, 0.01 + swap_height / 16]]
                return LocalStructureSnapshot.from_payload(
                    structure_id=name,
                    species=["Cu", "Cu", "H"],
                    lattice_angstrom=[[10, 0, 0], [2, 9, 0], [0, 0, 16]],
                    fractional_coordinates=coords,
                    constraints=((0,),),
                    pbc=pbc,
                ).model_dump(mode="json")

            arguments = {
                "request_id": "fixed-CuH",
                "initial_structure": endpoint("initial", 0, 0.97),
                "final_structure": endpoint("final", fixed_x, 0.03),
                "intermediate_image_count": 2,
                "shortest_cartesian": shortest,
            }
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "vasp",
                    "tool": "vasp_modeling_neb_interpolate",
                    "arguments": arguments,
                },
                next(ids),
            )
            if response.get("result"):
                request = response["result"]["neb_path"]["request"]
                for key in ("initial_structure", "final_structure"):
                    assert request[key] == arguments[key]
            return response

        path = interpolate()["result"]["neb_path"]
        reviewed = review_neb_candidate_path(path)
        assert reviewed["status"] == "ok", reviewed["blockers"]
        images = reviewed["images"]
        assert [image["image_id"] for image in images] == ["00", "01", "02", "03"]
        for image, support, h in zip(images, [0, 0, 0, 1], [0.97, 0.99, 1.01, 0.03], strict=True):
            poscar = image["poscar_content"]
            assert sha256(poscar.encode()).hexdigest() == image["sha256"]
            atoms = read_vasp(StringIO(poscar))
            assert atoms.get_chemical_symbols() == ["Cu", "Cu", "H"]
            assert atoms.constraints[0].get_indices().tolist() == [0]
            coords = atoms.get_scaled_positions(wrap=False)
            assert coords[0] == pytest.approx([support, 0.5, 0.25])
            assert coords[1] == pytest.approx([0.4, 0.4, 0.4])
            assert coords[2] == pytest.approx([h, 0.5, 0.6])

        for negative in ({"fixed_x": 1.01}, {"pbc": (False, True, True)}, {"shortest": False}):
            assert "neb_fixed_atom_moved" in str(interpolate(**negative)["error"])

        slab = (True, True, False)
        overlap = interpolate(pbc=slab, swap_height=0)["result"]
        assert overlap["status"] == "BLOCK"
        assert overlap["blockers"] == ["vasp.neb.linear_segment_collision"]
        # No wrap along z in the slab. With z periodic the same two atoms
        # instead pass 0.4 A apart across the upper and lower boundaries.
        assert interpolate(swap_height=15.6)["result"]["status"] == "BLOCK"
        separated = interpolate(pbc=slab, swap_height=15.6)["result"]
        geometry = separated["geometry_review"]
        assert geometry["status"] == "ok"
        assert geometry["geometry_scope"] == "model_snapshots_only"
        assert geometry["vasp_image_blockers"] == ["neb_vasp_images_require_fully_periodic_structure"]
        assert "images" not in geometry
        assert not review_neb_candidate_path(separated["neb_path"])["images"]

        partial = interpolate(pbc=slab)["result"]["neb_path"]
        assert review_neb_candidate_path(partial)["blockers"] == [
            "neb_vasp_images_require_fully_periodic_structure"
        ]

        _check_vacuum_shear(server, ids)


def _check_vacuum_shear(server, ids):
    # Independently prescribed Cartesian endpoints: one H moves (-.75, 0, 2)
    # relative to a fixed Cu. c -> c + 6a must not change the chosen image.
    for tilt in (0, 18):
        cell = np.array([[3, 0, 0], [0, 8, 0], [tilt, 0, 15]], dtype=float)

        def endpoint(name, support, h, cell=cell):
            frac = np.linalg.solve(cell.T, np.array([support, h]).T).T
            frac[:, :2] %= 1
            return LocalStructureSnapshot.from_payload(
                structure_id=name, species=["Cu", "H"], constraints=[[0]], pbc=(True, True, False),
                lattice_angstrom=cell.tolist(), fractional_coordinates=frac.tolist(),
            ).model_dump(mode="json")

        for obstructed in (False, True):
            support = [1.125, 4, 4] if obstructed else [0, 0, 0]
            arguments = {
                "request_id": "lower-face", "intermediate_image_count": 1, "shortest_cartesian": True,
                "initial_structure": endpoint("a", support, [1.5, 4, 3]),
                "final_structure": endpoint("b", support, [.75, 4, 5]),
            }
            result = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "vasp", "tool": "vasp_modeling_neb_interpolate", "arguments": arguments,
            }, next(ids))["result"]
            geometry = result["geometry_review"]
            assert geometry["geometry_scope"] == "model_snapshots_only"
            assert geometry["vasp_image_blockers"] == ["neb_vasp_images_require_fully_periodic_structure"]
            if obstructed:
                assert "vasp.neb.interatomic_collision" in result["blockers"]
            else:
                assert result["status"] == "ok"
            midpoint = result["neb_path"]["candidates"][0]["structure"]
            assert midpoint["lattice_angstrom"] == cell.tolist()
            xyz = np.asarray(midpoint["fractional_coordinates"]) @ cell
            xyz[:, 0] %= 3
            np.testing.assert_allclose(xyz, [support, [1.125, 4, 4]], atol=1e-12)


def test_mcp_restart_translated_fixed_layer_keeps_mobile_contcar_and_frame(band, monkeypatch):
    from chem_compute_vasp.neb_band import restart_path
    from chem_compute_vasp.neb_band_reader import read_band

    root = band / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    prepare = skill_example(
        "chem-vasp-real-compute-runbook", "chem_compute_project_prepare", case="neb_restart"
    )
    prepare["project_root"] = str(root)
    parent = root / prepare["neb_restart"]["source_dir"]
    parent.mkdir(parents=True)
    (parent / "INCAR").write_text(
        "IMAGES=2\nENCUT=450\nEDIFFG=-0.03\nIBRION=1\nPOTIM=0.1\nSPRING=-5\nLCLIMB=F\n"
    )
    (parent / "KPOINTS").write_text("mesh\n0\nGamma\n2 2 1\n0 0 0\n")
    potcar = root / "POTCAR.fixture"
    potcar.write_text(
        "".join(
            f"TITEL = PAW_PBE {s} 01Jan2000\nVRHFIN ={s}: s1\nEnd of Dataset\n" for s in ("H", "O")
        )
    )
    prepare["input_bundle_arguments"].update(potcar_path=str(potcar), potential_family="PBE")
    for index in range(4):
        image = parent / f"{index:02d}"
        (band / image.name).rename(image)
        for source in image.glob("*CAR"):
            if source.name in ("POSCAR", "CONTCAR"):
                text = source.read_text().replace("0 10 0", "2 10 0")
                if source.name == "CONTCAR" or index >= 2:
                    text = text.replace("0.8 0.8 0.8", "0.8 -0.2 0.8")
                source.write_text(text)
        if index in (1, 2):
            # Cartesian positions independently derived from the unshifted cell image.
            (image / "OUTCAR").write_text(
                " vasp.6.2.1\n executed on Linux\n Iteration 2( 1)\n POSITION TOTAL-FORCE\n ---\n"
                f" {index + 1}.1 0 0 0.3 0 0\n 9.6 8 8 0 0 0\n ---\n total drift: 0 0 0\n"
                " free energy TOTEN = -2 eV\n General timing and accounting informations\n"
                " Voluntary context switches: 5\n"
            )

    path = restart_path(read_band(parent, restart=True), expected_step=2)
    for index, candidate in enumerate(path.candidates, 1):
        assert candidate.structure.constraints == ((1,),)
        moving, frozen = candidate.structure.fractional_coordinates
        assert moving == pytest.approx([index * 0.1 + 0.11, 0, 0])
        assert frozen == pytest.approx([0.8, 0.8, 0.8])
    assert path.final_structure.fractional_coordinates[1] == pytest.approx([0.8, 0.8, 0.8])

    target = parent / "01/CONTCAR"
    original = target.read_text()
    with start_mcp_server("compute") as server:
        initialize_mcp(server)
        plan = call_mcp_tool(server, "chem_compute_project_prepare", prepare, 2)
        assert plan["status"] == "planned", plan.get("blockers")
        assert not plan["execution_performed"]
        assert plan["neb_restart"]["contcar_sha256"]["01"] == sha256(original.encode()).hexdigest()
        assert target.read_text() == original
        for n, (text, reason) in enumerate(
            (
                (original.replace("-0.2 ", "-0.21 "), "neb_restart_fixed_atom_moved:01"),
                (original.replace("0.21 ", "0.22 "), "neb_restart_contcar_frame_mismatch:01"),
            ),
            3,
        ):
            target.write_text(text)
            blocked = call_mcp_tool(server, "chem_compute_project_prepare", prepare, n)
            assert reason in blocked["blockers"]
            assert not blocked["execution_performed"]

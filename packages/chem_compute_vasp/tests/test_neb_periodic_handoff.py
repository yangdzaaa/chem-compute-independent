"""Oblique Cu/H hop: keep frozen images and raw endpoint provenance distinct."""

from hashlib import sha256
from io import StringIO
from itertools import count

import pytest
from chem_compute_vasp.modeling import LocalStructureSnapshot, review_neb_candidate_path
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
)


def test_mcp_shortest_path_with_translated_support():
    from ase.io.vasp import read_vasp

    with start_mcp_server("compute") as server:
        initialize_mcp(server)
        ids = count(2)

        def interpolate(*, pbc=(True, True, True), fixed_x=1, shortest=True):
            def endpoint(name, x, h):
                return LocalStructureSnapshot.from_payload(
                    structure_id=name, species=["Cu", "Cu", "H"],
                    lattice_angstrom=[[10, 0, 0], [2, 9, 0], [0, 0, 16]],
                    fractional_coordinates=[[x, .5, .25], [.4, .4, .4], [h, .5, .6]],
                    constraints=((0,),), pbc=pbc,
                ).model_dump(mode="json")

            arguments = {
                "request_id": "fixed-CuH",
                "initial_structure": endpoint("initial", 0, .97),
                "final_structure": endpoint("final", fixed_x, .03),
                "intermediate_image_count": 2,
                "shortest_cartesian": shortest,
            }
            response = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "vasp", "tool": "vasp_modeling_neb_interpolate", "arguments": arguments,
            }, next(ids))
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
        for image, support, h in zip(images, [0, 0, 0, 1], [.97, .99, 1.01, .03], strict=True):
            poscar = image["poscar_content"]
            assert sha256(poscar.encode()).hexdigest() == image["sha256"]
            atoms = read_vasp(StringIO(poscar))
            assert atoms.get_chemical_symbols() == ["Cu", "Cu", "H"]
            assert atoms.constraints[0].get_indices().tolist() == [0]
            coords = atoms.get_scaled_positions(wrap=False)
            assert coords[0] == pytest.approx([support, .5, .25])
            assert coords[1] == pytest.approx([.4, .4, .4])
            assert coords[2] == pytest.approx([h, .5, .6])

        for negative in ({"fixed_x": 1.01}, {"pbc": (False, True, True)}, {"shortest": False}):
            assert "neb_fixed_atom_moved" in str(interpolate(**negative)["error"])

        partial = interpolate(pbc=(True, True, False))["result"]["neb_path"]
        assert review_neb_candidate_path(partial)["blockers"] == [
            "neb_vasp_images_require_fully_periodic_structure"
        ]

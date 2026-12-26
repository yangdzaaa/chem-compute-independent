"""Explicit coordinate frames, effective nuclei and mask-preserving Cube handling."""

import copy
import hashlib
import math
from contextlib import suppress

import numpy as np
import pytest
from chem_compute_core._ester import grid_generation as grid
from chem_compute_core._ester import surface_analysis as surface
from chem_compute_core._ester.surface_analysis import SurfaceError

RAW = """O with six valence electrons
single scalar
1 0.000000 0.000000 0.000000
2 1.000000 0.000000 0.000000
2 0.000000 1.000000 0.000000
2 0.000000 0.000000 1.000000
8 6.000000 0.000000 0.000000 0.000000
0.0 1.0
2.0 3.0
4.0 5.0
6.0 7.0
"""


@pytest.fixture
def cube(tmp_path):
    source = tmp_path / "source.cub"
    source.write_text(RAW)
    return surface.read_scalar_cube(source)


def test_mixed_geometries_and_charge_cannot_share_a_surface(cube):
    surface.require_cube_pair(cube, copy.deepcopy(cube))
    for row, key, value in [
        ("atoms", "atomicNumber", 6), ("atoms", "nuclearCharge", 8),
        ("atoms", "position", [0.1, 0, 0]), ("grid", "coordinateUnit", "angstrom"),
        ("grid", "origin", [0, 0.1, 0]), ("grid", "dimensions", [3, 2, 2]),
    ]:
        other = copy.deepcopy(cube)
        target = other[row][0] if row == "atoms" else other[row]
        target[key] = value
        with pytest.raises(SurfaceError):
            surface.require_cube_pair(cube, other)
    material = {"materialId": "p", "fieldMetadata": copy.deepcopy(cube)}
    surface.verify_project_material_cube(material, cube)
    material["fieldMetadata"]["precision"]["origin"][0] = math.nan
    with pytest.raises(SurfaceError):
        surface.verify_project_material_cube(material, cube)


def test_angstrom_explicit_unit_dataset_and_roundtrip(tmp_path):
    source = tmp_path / "negative.cub"
    text = RAW.replace("\n2 ", "\n-2 ").replace("\n1 ", "\n-1 ").replace("\n0.0 1.0", "\n1 42\n0.0 1.0")
    source.write_text(text)
    with pytest.raises(SurfaceError, match="explicit"):
        surface.read_scalar_cube(source)
    original = surface.read_scalar_cube(source, coordinate_unit="angstrom")
    assert original["revision"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert original["datasetId"] == 42
    bohr = surface.write_canonical_surface_cube(original, tmp_path / "bohr.cub", ["converted", "bohr"], 4096)
    assert bohr["atoms"][0]["nuclearCharge"] == 6
    assert bohr["grid"]["axes"][2][2] == pytest.approx(1 / surface.BOHR_TO_ANGSTROM)
    assert bohr["precision"]["axes"][2][2] == pytest.approx(5e-7 / surface.BOHR_TO_ANGSTROM)
    np.testing.assert_array_equal(original["values"], bohr["values"])


@pytest.mark.parametrize(
    ("a", "b"),
    [("7.0", "NaN"), ("7.0", ""), ("7.0", "7 8"), ("7.0", "1_2"),
     ("2 1.000000", "-2 1.000000"), ("2 1.000000", "2 0.000000"),
     ("8 6.000000", "8 NaN"), ("1 0.000000", "-1 0.000000")],
)
def test_malformed_field_is_not_a_partial_observation(tmp_path, a, b):
    path = tmp_path / "broken.cube"
    path.write_text(RAW.replace(a, b))
    with pytest.raises(SurfaceError):
        surface.read_scalar_cube(path)


def test_cube_and_native_vertex_memory_limits(tmp_path):
    path = tmp_path / "source.cub"
    path.write_text(RAW)
    with pytest.raises(SurfaceError, match="memory"):
        surface.read_scalar_cube(path, memory_budget=63)
    assert surface.read_scalar_cube(path, memory_budget=64)["values"].nbytes == 64
    vertex = tmp_path / "vtx.txt"
    vertex.write_text("1\n1.0000000 0.0000000 2.0000000 0.0\n")
    result = surface.read_surface_vertex_file(vertex, 4096, True)
    assert result["values"] == [0] and result["positions"] == [(1, 0, 2)]
    with pytest.raises(SurfaceError, match="budget"):
        surface.read_surface_vertex_file(vertex, 4, True)


def test_masked_esp_keeps_physical_zero_and_never_interpolates_across_holes(cube):
    interpolate = surface.create_surface_mapping_sampler(cube)
    assert interpolate([0, 0, 0]) == 0
    assert interpolate([1, 1, 1]) == 7
    assert interpolate([0.5, 0.5, 0.5]) == 3.5
    with pytest.raises(SurfaceError):
        interpolate([1, 1, 1.000001])
    mask = [1] * 7 + [0]
    packed = surface.packed_cube_domain({"kind": "node-mask", "mask": mask}, 8)
    domain = surface.domain_node_mask(packed, 8)
    # The MCP JSON form of PackedArray is a list of integer memberships.
    np.testing.assert_array_equal(surface.domain_node_mask({"maskBinary": mask}, 8), domain)
    for bad in ([0, 256], [False, True], {"array": [1, 0]}, None):
        with pytest.raises(SurfaceError):
            surface.domain_node_mask({"maskBinary": bad}, 2)
    with pytest.raises(SurfaceError):
        surface.domain_node_mask({"mask": [0], "maskBinary": [1]}, 1)
    with pytest.raises(SurfaceError):
        surface.create_surface_mapping_sampler(cube, domain)([0.5] * 3)
    coverage = surface.crossing_domain_coverage(cube["values"], [2] * 3, 0.1, domain)
    assert coverage == dict(crossingCells=1, invalidCrossingCells=1, allEightValidCells=0)
    for bad in ([1, 256], [True, False], [0, 0, 1]):
        with pytest.raises(SurfaceError):
            surface.domain_node_mask({"kind": "node-mask", "mask": bad}, 2)


def test_direct_esp_domain_excludes_edges_and_copied_neighbours():
    density = np.zeros((5, 5, 5))
    density[2, 2, 2] = 1
    mask = surface.esp_direct_node_mask(density, density.shape, 0.001).reshape(density.shape)
    assert np.sum(mask) == 26 and not mask[2, 2, 2] and not mask[0].any()
    assert surface.target_grid_dimensions([[0, 0, 0]], 6, 32768) == [32] * 3
    with pytest.raises(SurfaceError):
        surface.esp_direct_node_mask(density, density.shape, 0.001, layers=True)


def test_surface_metrics_preserve_native_units_and_undefined_values():
    metrics = surface.parse_metrics("""Overall surface area: 136.09988 Bohr^2 (38.11185 Angstrom^2)
positive surface area: 73.80854 Bohr^2 (20.66850 Angstrom^2)
Negative surface area: 62.29134 Bohr^2 (17.44335 Angstrom^2)
Minimal value: -56.47096 kcal/mol Maximal value: 42.81655 kcal/mol
Overall variance (sigma^2_tot): 0.00109879 a.u.^2
Molecular polarity index (MPI): 1.21567448 eV
Positive skewness: NaN""")
    entries = {row["key"]: row for row in metrics}
    assert entries["area"]["unit"] == "angstrom^2"
    assert entries["positive-area"]["value"] + entries["negative-area"]["value"] == pytest.approx(38.11185)
    assert entries["minimum"]["unit"] == "kcal/mol" and entries["minimum"]["value"] < 0
    assert entries["variance"]["unit"] == "a.u.^2"
    assert entries["mpi"]["unit"] == "eV"
    assert entries["positive-skewness"]["value"] is None


def test_atom_selections_are_unique_one_based_and_consistent():
    assert surface.selected_atoms(dict(kind="fragment", atomIndices=[3, 1]), 3) == "1,3"
    for kind, indices in [("fragment", []), ("atoms", [1, 2]), ("molecule", [1]),
                          ("fragment", [1, 1]), ("atoms", [0]), ("atoms", [True])]:
        with pytest.raises(SurfaceError):
            surface.selected_atoms(dict(kind=kind, atomIndices=indices), 3)


def test_reference_point_route_preserves_z_fastest_order(tmp_path, cube):
    geometry = cube["grid"]
    geometry.update(coordinateUnit="angstrom", axes=[[1, 0.1, 0], [0, 1, 0], [0, 0, 1]])
    grid.reference_header(geometry)
    points = np.asarray(list(grid.affine_points(geometry)))
    np.testing.assert_allclose(points[1] * surface.BOHR_TO_ANGSTROM, [0, 0, 1])
    np.testing.assert_allclose(points[4] * surface.BOHR_TO_ANGSTROM, [1, 0.1, 0])
    grid.write_point_input(tmp_path, geometry, lambda: None)
    (tmp_path / "nucleiesp.cub").write_text(RAW)
    output = tmp_path / "point-values.txt"
    output.write_text("8\n" + "".join(f"{x:.7f} {y:.7f} {z:.7f} {i}.0\n" for i, (x, y, z) in enumerate(points)))
    grid.write_affine_cube(tmp_path, geometry, lambda: None)
    exported = surface.read_scalar_cube(tmp_path / "affine.cub")
    assert exported["atoms"][0]["nuclearCharge"] == 6
    np.testing.assert_array_equal(exported["values"], np.arange(8))
    assert surface.create_surface_mapping_sampler(exported)(points[-1] / 2) == pytest.approx(3.5)
    geometry["axes"][2] = geometry["axes"][1]
    with pytest.raises(SurfaceError):
        grid.reference_header(geometry)


def test_grid_menu_options_and_bounded_missing_ranges(tmp_path):
    box = dict(mode="box", originBohr=[-1] * 3, spacingBohr=[0.25] * 3, dimensions=[9] * 3)
    for index, options, filename in [(1, {}, "density.cub"), (4, {"orbital": "H-1"}, "MOvalue.cub"),
                                     (20, {"lengthBohr": 2}, "EDR.cub"), (25, {}, "vdWpot.cub")]:
        plan, _, files = grid.build_plan(dict(route="main5", function=index, options=options), box, False)
        assert files == [filename] and plan[:2] == ["5", str(index)] and "9,9,9" in plan
    for spec in [dict(route="main5", function=4), dict(route="main5", function=20),
                 dict(route="custom", beforeGrid=["../bad"], afterGrid=[], outputs=["test.cub"])]:
        with pytest.raises(SurfaceError):
            grid.build_plan(spec, box, False)
    batch = dict(route="orbitals", options={"orbitals": "1-999999"})
    (tmp_path / "orb000002.cub").write_text(RAW)
    # Still exercise the large missing range on hosts without symlink privileges.
    with suppress(NotImplementedError, OSError):
        (tmp_path / "orb000003.cub").symlink_to(tmp_path / "orb000002.cub")
    paths, missing = grid.select_output_paths(tmp_path, batch, None, [])
    assert [p.name for p in paths] == ["orb000002.cub"]
    assert missing == ["orb000001.cub", "orb000003.cub\u2013orb999999.cub"]

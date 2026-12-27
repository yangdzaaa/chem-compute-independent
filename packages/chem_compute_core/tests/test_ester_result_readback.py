"""Cross-check serialized scientific results against the native data behind them."""

import pytest
from chem_compute_core._ester import analysis_result_wire as wire
from chem_compute_core._ester import grid_generation as grid
from chem_compute_core._ester import interaction_analysis as interaction
from chem_compute_core._ester import orbitals
from chem_compute_core._ester import surface_analysis as surface
from chem_compute_core._ester import wavefunction_analysis as wf
from test_ester_domain_transport import _session
from test_ester_fchk_reference import FCHK
from test_ester_grid_surface import RAW
from test_ester_source_integrity import CUBE, DIMER, GRID


@pytest.mark.parametrize(
    "replacement",
    [
        "Shell types R N= 2\n 0.75 0",
        "Number of independent functions I 3\nShell types I N= 2\n 0 0",
        "Number of independant functions I 0\nShell types I N= 2\n 0 0",
        "Number of independent functions I 1\nNumber of independant functions I 2\nShell types I N= 2\n 0 0",
    ],
)
def test_fchk_inconsistent_basis_cannot_publish_orbitals(tmp_path, replacement):
    path = tmp_path / "source.fchk"
    path.write_text(FCHK.replace("Shell types                        I N= 2\n 0 0", replacement))
    with pytest.raises(orbitals.OrbitalError):
        orbitals.inspect_wavefunction(path)


def test_fchk_accepts_legacy_rank_spelling_and_reduced_basis(tmp_path):
    path = tmp_path / "source.fchk"
    path.write_text(
        FCHK.replace("Shell types", "Number of independant functions I 1\nShell types")
        .replace("Energies             R N= 2\n -0.5 0.3", "Energies             R N= 1\n -0.5")
        .replace(
            "R N= 4\n 6.02954483E-01 6.02954483E-01 8.94649878E-01 -8.94649878E-01",
            "R N= 2\n 6.02954483E-01 6.02954483E-01",
        )
    )
    meta = orbitals.inspect_wavefunction(path)
    assert meta["basisCount"] == 2
    assert [(o["id"], o["occupation"]) for o in meta["orbitals"]] == [("restricted:1", 2)]


@pytest.mark.parametrize(
    "bad",
    [
        "0.0000 0.0000 0.0000 1.0000 25.0000",
        "0.0000 0.0100 0.0050 1.0000 100.0000",
        "0.0000 0.0100 0.0050 1.0000 25.0000\n0.0100 0.0200 0.0150 ******* 0.0000",
        "0.0000 0.0100 0.0050 0.5000 12.5000",
    ],
)
def test_partial_histogram_keeps_molecular_denominator_and_readable_intervals(bad):
    request = dict(lower=0, upper=0.01, binCount=1, regionId="oxygen", valueUnit="a.u.", stamp={})

    def distribution(row):
        return surface.parse_distribution(
            f"Begin End Center Area %\n{row}\nSum: 1.0000 25.0000\n", request, 4.0
        )

    d = distribution("0.0000 0.0100 0.0050 1.0000 25.0000")
    assert d["coveredArea"] == 1 and d["bins"][0]["fraction"] == 0.25
    with pytest.raises(surface.SurfaceError):
        distribution(bad)


@pytest.mark.parametrize(
    "options",
    [
        {"route": "orbitals"},
        {"nativeFunction": 4},
        {"menu": "wrong"},
        {"threads": 17},
        {"orbital": "h"},
        {"spacingBohr": [1, 2, 3]},
    ],
)
def test_grid_provenance_cannot_be_supplied_as_an_unexecuted_option(options):
    spec = dict(route="main5", function=1, options=options)
    with pytest.raises(surface.SurfaceError, match="option"):
        grid.build_plan(spec, dict(mode="dimensions", dimensions=[3] * 3), False)


@pytest.mark.parametrize(
    "request_grid",
    [
        dict(mode="dimensions", dimensions=[7, 8, 9], spacingBohr=1e-5, originBohr=[100] * 3),
        dict(mode="low", dimensions=[7, 8, 9]),
        dict(mode="spacing", spacingBohr=0.5, dimensions=[7, 8, 9]),
        dict(mode="reference", fieldId="rho", geometry=GRID, originBohr=[0] * 3),
        dict(mode="periodic-cell", spacingBohr=0.1, dimensions=[7, 8, 9]),
        dict(mode="box", dimensions=[7, 8, 9], spacingBohr=[0.1] * 3, originBohr=[0] * 3, pointMode=True),
        dict(mode="spacing", spacingBohr=1e-30),
    ],
)
def test_grid_provenance_cannot_record_ignored_geometry(request_grid):
    with pytest.raises(surface.SurfaceError):
        grid.build_plan(dict(route="main5", function=1), request_grid, False)


def test_affine_reference_rejects_silent_order_conversion(tmp_path):
    source = tmp_path / "input.cub"
    source.write_text(RAW)
    geometry = surface.read_scalar_cube(source)["grid"]
    assert grid.reference_header(geometry)
    with pytest.raises(surface.SurfaceError):
        grid.reference_header(dict(geometry, ordering="x-fastest"))


EXTREMA = """Number of surface minima: 2
1 -0.04240377 -1.153865 -26.608788 -0.260005 -1.011891 -1.114225
* 2 -0.04256084 -1.158139 -26.707351 0.284500 1.117502 -1.004732
Number of surface maxima: 1
* 1 0.04698981 1.278658 29.486579 -0.132171 0.117783 2.248395
"""


@pytest.mark.parametrize(
    "bad",
    [
        EXTREMA.replace("* 2", "* 1"),
        EXTREMA.replace("* 2", "* 3"),
        EXTREMA + EXTREMA,
    ],
)
def test_surface_extrema_cannot_duplicate_or_lose_an_identity(bad):
    good = surface.parse_extrema(EXTREMA, "esp", "all")
    assert good[1]["id"] == "all:minimum:2" and good[2]["coordinateUnit"] == "angstrom"
    with pytest.raises(surface.SurfaceError, match="extrem"):
        surface.parse_extrema(bad, "esp")


def test_region_alias_and_subset_do_not_rebind_whole_molecule(monkeypatch):
    session, stamp = _session()
    session.atom_count = 2
    session.native = None
    whole = dict(
        selection=dict(id="molecule", kind="molecule"),
        extrema=surface.parse_extrema(EXTREMA, "esp"),
    )
    atom = dict(selection=dict(id="O", kind="atoms", atomIndices=[1]), extrema=[])
    session.analysis = dict(
        request=dict(stamp=stamp), result=dict(regions=[whole, atom]), wholeArea=34.03174
    )
    monkeypatch.setattr(session, "_ensure_analysis", lambda: None)
    monkeypatch.setattr(session, "_distribution_bounds", lambda native: {})
    monkeypatch.setattr(
        session, "_native_distribution", lambda request, *_: dict(regionId=request["regionId"])
    )
    monkeypatch.setattr(session, "_region", lambda sel: dict(selection=sel, extrema=[]))
    for bad in (
        dict(id="molecule", kind="atoms", atomIndices=[1]),
        dict(id="O", kind="fragment", atomIndices=[2]),
        dict(id=" ", kind="molecule"),
    ):
        with pytest.raises(surface.SurfaceError):
            session.region(dict(stamp=stamp, selection=bad))
    for name in ("molecule", "whole", "molecule"):
        result = session.region(dict(stamp=stamp, selection=dict(id=name, kind="molecule")))[
            "region"
        ]
        assert result["distribution"]["regionId"] == name
        assert len(result["extrema"]) == 3
        assert all(
            x["regionId"] == name and x["id"].startswith(name + ":") for x in result["extrema"]
        )
    assert whole["extrema"][0]["id"] == "molecule:minimum:1"


def test_restored_fields_cannot_escape_budget_or_alias_old_state(tmp_path):
    session, stamp = _session()
    for name in ("rho", "esp"):
        path = tmp_path / (name + ".cub")
        path.write_text(RAW.replace("single scalar", name))
        revision = wire.sha256_file(path)
        session.fields[name] = dict(
            path=str(path),
            revision=revision,
            restricted=False,
            stamp=stamp,
            descriptor=dict(
                id=name, source=dict(revision=revision), validDomain=dict(kind="full-grid")
            ),
        )
    session.generations["r"] = dict(
        analysisId="a",
        shapeId="rho",
        mappingId="esp",
        isovalue=0.001,
        quality=dict(mode="low"),
        provenance=dict(rawArtifacts=[]),
    )
    request = dict(stamp=stamp, generationId="r")
    session.resources["memoryBudgetBytes"] = 127
    with pytest.raises(surface.SurfaceError, match="memory"):
        session.restore_fields(request)
    session.resources["memoryBudgetBytes"] = 128
    restored = session.restore_fields(request)
    restored["pair"]["shape"]["source"]["revision"] = "stale"
    restored["quality"]["mode"] = "high"
    recovered = session.restore_fields(request)
    assert recovered["quality"]["mode"] == "low"
    assert recovered["pair"]["shape"]["source"]["revision"] == session.fields["rho"]["revision"]
    assert recovered["pair"]["shape"]["valuesBinary"].array.tolist() == list(range(8))
    session.generations["r"]["provenance"]["rawArtifacts"] = [
        dict(name="missing.log", revision="0" * 64)
    ]
    with pytest.raises(surface.SurfaceError, match="artifact"):
        session.restore_fields(request)


def test_mapping_rejects_wrong_order_and_validates_domain_on_wire(tmp_path):
    path = tmp_path / "field.cub"
    path.write_text(RAW)
    field = surface.read_scalar_cube(path)
    with pytest.raises(surface.SurfaceError, match="grid"):
        surface.verify_project_material_cube(
            dict(fieldMetadata={"grid": {"ordering": "x-fastest"}}), field
        )
    with pytest.raises(surface.SurfaceError, match="mask"):
        surface.packed_cube_domain(dict(kind="node-mask", maskBinary=[1] * 7), 8)
    valid = surface.packed_cube_domain(dict(kind="node-mask", maskBinary=[0, 1] * 4), 8)
    assert valid["maskBinary"].array.tolist() == [0, 1] * 4


PAIR = """Atomic delta-g indices of fragment  1 and percentage contributions
 Atom    1 :    0.762976  ( 100.00 % )
 Atomic delta-g indices of fragment  2 and percentage contributions
 Atom    2 :    0.381488  (  50.00 % )
 Atom    3 :    0.381488  (  50.00 % )
 Atomic pair delta-g indices and percentage contributions (zero terms are not shown)
    1    2 :    0.381488  (  50.00 % )
    1    3 :    0.381488  (  50.00 % )
 Sum of all atomic pair delta-g indices:    0.762976
"""


@pytest.mark.parametrize(
    "damage",
    [
        PAIR.replace("1    2 :", "1    4 :"),
        PAIR.replace("0.381488  (  50.00 % )", "0.200000  (    NaN % )", 1),
        PAIR.replace(
            "1    2 :    0.381488  (  50.00 % )", "1    2 :    0.700000  (  91.75 % )"
        ).replace("1    3 :    0.381488  (  50.00 % )", "1    3 :    0.062976  (   8.25 % )"),
        PAIR.replace(" Sum of", "    1    2 :    ******  (    NaN % )\n Sum of"),
    ],
)
def test_individual_pair_terms_have_to_match_atom_marginals(damage):
    args = (
        [dict(id="O", atomIndices=[1]), dict(id="H", atomIndices=[2, 3])],
        ["O", "H"],
        ["O", "H", "H"],
    )
    atoms, pairs, total = interaction.parse_contributions(PAIR, *args)
    assert len(atoms) == 3 and len(pairs) == 2 and total == pytest.approx(0.762976)
    with pytest.raises(interaction.InteractionError):
        interaction.parse_contributions(damage, *args)


def test_invalid_shell_token_cannot_become_a_physical_zero():
    text = """Printing threshold of absolute value: > 0.00000 %
Composition of different types of shells (%):
 s: 0.000 p: 100.000 d: 0.000 f: 0.000 g: 0.000 h: 0.000
Composition of each atom:
 Atom 1(H ) : 100.00000 %
 Atom 2(H ) : 0.00000 %
Orbital delocalization index: 100
"""
    assert wf.parse_composition(DIMER, text, "restricted:1")["angular"]["p"] == 100
    for replacement in ("p: *****", "p: 1.0x", "p: 0.000", "p: NaN"):
        with pytest.raises(orbitals.OrbitalError):
            wf.parse_composition(DIMER, text.replace("p: 100.000", replacement), "restricted:1")


def test_orbital_combined_underflow_and_true_nodes(tmp_path):
    path = tmp_path / "orb.cube"
    path.write_text(CUBE.replace("5 6 7 8", "5 6 7 0." + "0" * 231 + "1e-99"))
    with pytest.raises(orbitals.OrbitalError):
        orbitals.read_cube(path, GRID)
    path.write_text(CUBE.replace("5 6 7 8", "5 -0.000D-999 1e-315 8"))
    assert list(orbitals.read_cube(path, GRID)[-4:]) == [5, 0.0, 1e-315, 8]


def test_orbital_stream_preserves_exact_count_across_batches(tmp_path):
    path = tmp_path / "many.cub"
    header = CUBE.split("1.0D-1")[0].replace("2 0 0 1", "4096 0 0 1")
    geometry = dict(GRID, dimensions=[2, 2, 4096])
    rows = header + "1.0D+00 0.0 -3.0d-01 2.0\n" * 4095
    path.write_text(rows + "0 1 2 3")
    values = orbitals.read_cube(path, geometry)
    assert values.shape == (16384,)
    assert list(values[-8:]) == [1, 0, -0.3, 2, 0, 1, 2, 3]
    for last in ["0 1 2", "0 1 2 3 4", "0 1 2 1D-999", "0 1 2 ****"]:
        path.write_text(rows + last)
        with pytest.raises(orbitals.OrbitalError):
            orbitals.read_cube(path, geometry)


def test_orbital_and_affine_cubes_reject_underflow_and_missing_points(tmp_path):
    path = tmp_path / "orb.cube"
    path.write_text(CUBE.replace("5 6 7 8", "5 6 7 1D-999"))
    with pytest.raises(orbitals.OrbitalError):
        orbitals.read_cube(path, GRID)
    (tmp_path / "nucleiesp.cub").write_text(RAW)
    geometry = surface.read_scalar_cube(tmp_path / "nucleiesp.cub")["grid"]
    table = tmp_path / "point-values.txt"
    for bad in ("1E-999", "*****", "1_0"):
        table.write_text(
            "8\n0 0 0 "
            + bad
            + "\n"
            + "".join(f"{x} {y} {z} 0\n" for x, y, z in list(grid.affine_points(geometry))[1:])
        )
        with pytest.raises(surface.SurfaceError):
            grid.write_affine_cube(tmp_path, geometry, lambda: None)
        assert not (tmp_path / "affine.cub").exists()

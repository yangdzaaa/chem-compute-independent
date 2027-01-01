"""Recovered grid profiles through the documented compute MCP route."""

import hashlib
from itertools import count

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

from .test_workbench_fields import native_field

CELL = np.array([[5., 0, 0], [3., 4, 0], [0., 0, 2.]])
PROFILE = np.broadcast_to(np.array([5., 5., 6., 8., 10., 9., 7., 7.])[:, None, None], (8, 2, 2))
ION = ".5 .25 .5"


def outcar(fermi=1.5, spin=1):
    return f"""vasp.6.4.3
 ISPIN = {spin}   NIONS = 1   NGXF = 8  NGYF = 2  NGZF = 2
 LVHAR = T
 direct lattice vectors reciprocal lattice vectors
 5 0 0
 3 4 0
 0 0 2
 Iteration 1( 1)
 aborting loop because EDIFF is reached
 E-fermi : {fermi}
 POSITION TOTAL-FORCE
 ---------
 3.25 1 1 .01 0 0
 ---------
 General timing and accounting informations
"""


@pytest.fixture(scope="module")
def charge(tmp_path_factory):
    evidence = tmp_path_factory.mktemp("charge-post-evidence")
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence)}) as server:
        initialize_mcp(server)
        ids = count(2)

        def invoke(folder, operation="work_function", **attrs):
            if operation == "slice":
                args = skill_example("chem-vasp-real-compute-runbook", "critic2_run_and_parse", case="grid_slice")
                args["workdir"] = str(folder)
                args["observation"].update(attrs)
                request = {"server": "electronic-post", "tool": "critic2_run_and_parse", "arguments": args}
            else:
                case = "planar_electron_transfer" if operation == "charge_difference" else "slab_work_function"
                request = skill_example("chem-vasp-real-compute-runbook", "vasp_charge_post_check", case=case)
                options = request["arguments"].get(operation, {})
                request["arguments"] = {"workdir": str(folder), operation: {**options, **attrs}}
            envelope = call_mcp_tool(server, "chem_compute_call_tool", request, next(ids))
            assert envelope.get("result"), envelope.get("error")
            return envelope["result"]

        yield invoke


def test_tilted_slab_asymmetric_work_functions_and_partial_review(tmp_path, charge):
    from pymatgen.io.vasp.outputs import Locpot

    log, grid = tmp_path / "OUTCAR", tmp_path / "LOCPOT"
    log.write_text(outcar())
    grid.write_bytes(native_field([PROFILE], cell=CELL, positions=ION))
    result = charge(tmp_path)
    assert result["status"] == "review", result
    assert result["outcar_positions_checked"] and result["outcar_lattice_checked"] and result["outcar_grid_checked"]
    assert result["potential_definition"] == "ionic_hartree"
    assert result["outcar_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert result["source_sha256"] == hashlib.sha256(grid.read_bytes()).hexdigest()
    # b x c = (8,-6,0); V = 40, |b x c| = 10, d = 4, not |a| = 5.
    assert result["normal_cartesian"] == pytest.approx([.8, -.6, 0])
    assert result["distance_angstrom"] == pytest.approx(np.arange(8)*.5)
    reference = Locpot.from_file(grid).get_average_along_axis(0)
    assert result["planar_potential_ev"] == pytest.approx(reference)
    assert result["sides"]["upper"]["work_function_ev"] == pytest.approx(5.5)
    assert result["sides"]["lower"]["work_function_ev"] == pytest.approx(3.5)
    shifted = charge(tmp_path, origin_fraction=.125)
    assert shifted["native_fraction"][0] == .125 and shifted["planar_potential_ev"][-1] == 5
    changed = PROFILE.copy()
    changed[-1] += 1
    grid.write_bytes(native_field([changed], cell=CELL, positions=ION))
    partial = charge(tmp_path)
    assert partial["status"] == "partial"
    assert partial["sides"]["lower"]["work_function_ev"] == pytest.approx(3.5)
    assert partial["sides"]["upper"]["reason"] == "nonflat_vacuum_window"
    assert partial["sides"]["upper"]["work_function_ev"] is None


def test_work_function_rejects_conflicting_sources_and_implicit_spin(tmp_path, charge):
    log, grid = tmp_path / "OUTCAR", tmp_path / "LOCPOT"
    log.write_text(outcar(spin=2))
    for reason, raw in (
        ("locpot_outcar_lattice_mismatch", native_field([PROFILE], cell=CELL*2, positions=ION)),
        ("locpot_outcar_position_mismatch", native_field([PROFILE], cell=CELL, positions=".5625 .25 .5")),
        ("locpot_outcar_fine_grid_mismatch", native_field([PROFILE[:-1]], cell=CELL, positions=ION)),
        ("two_channel_locpot_requires_explicit_spin_selection", native_field([PROFILE, PROFILE+1], cell=CELL, positions=ION)),
    ):
        grid.write_bytes(raw)
        assert charge(tmp_path)["reason"] == reason
    assert charge(tmp_path, component="spin_up")["sides"]["upper"]["work_function_ev"] == pytest.approx(5.5)
    assert charge(tmp_path, component="spin_down")["sides"]["upper"]["work_function_ev"] == pytest.approx(6.5)
    log.write_text(outcar().replace("LVHAR = T", "LVHAR = T LVTOT = T"))
    assert charge(tmp_path)["reason"] == "conflicting_locpot_definitions"
    log.write_text(outcar().replace(" E-fermi : 1.5", ""))
    assert charge(tmp_path)["reason"] == "final_outcar_fermi_required"


def test_charge_series_cannot_borrow_one_vacuum_for_multiple_fermi_levels(tmp_path, charge):
    options = dict(vacuum_side="upper", reference_energy_ev=4.5, locpot_windows={"upper": [.75, 1]},
                   points=[{"charge_e": n, "outcar": f"out{n}", "locpot": "pot0"} for n in range(3)])
    for n in range(3):
        (tmp_path / f"pot{n}").write_bytes(native_field(
            [PROFILE.transpose(1, 2, 0)+n, PROFILE.transpose(1, 2, 0)+n+1], cell=CELL[[1, 2, 0]], positions=".25 .5 .5"
        ))
        (tmp_path / f"out{n}").write_text(
            outcar(1.5-n/2, spin=2).replace("5 0 0\n 3 4 0\n 0 0 2", "3 4 0\n 0 0 2\n 5 0 0")
            .replace("NGXF = 8", "NGXF = 2").replace("NGZF = 2", "NGZF = 8")
        )

    def run():
        return charge(tmp_path, "fixed_charge_series", **options)

    assert run()["reason"] == "two_channel_locpot_requires_explicit_spin_selection"
    options["locpot_component"] = "spin_down"
    assert run()["reason"] == "distinct_charge_series_locpot_sources_required"
    for n, point in enumerate(options["points"]):
        point["locpot"] = f"pot{n}"
    correct = run()
    assert correct["status"] == "review", correct
    assert correct["points"][0]["potential_v"] == pytest.approx(2.)
    (tmp_path / "pot2").write_bytes((tmp_path / "pot1").read_bytes())
    assert run()["reason"] == "distinct_charge_series_locpot_sources_required"


def test_difference_to_slice_includes_cell_factor_once_and_keeps_signed_residual(tmp_path, charge):
    from pymatgen.io.vasp.outputs import Chgcar

    one = np.ones((8, 2, 2))
    delta = one * np.array([-3, -1, 0, 0, 1, 1, 3, 7])[:, None, None]
    for role, values, positions in (
        ("system", [5*one + delta, 10*one], ION + "\n.75 .5 .5"),
        ("slab", [3*one], "1.5 .25 .5"), ("adsorbate", [2*one], ".75 .5 .5"),
    ):
        folder = tmp_path / role
        folder.mkdir()
        (folder / "CHGCAR").write_bytes(native_field(
            values, cell=CELL, positions=positions, counts="2" if role == "system" else "1", augment=True,
        ))
    result = charge(tmp_path, "charge_difference")
    assert result["status"] == "ok", result
    assert result["distance_angstrom"] == pytest.approx(np.arange(8)*.5)
    assert result["cut_distance_angstrom"] == pytest.approx(np.arange(9)*.5)
    assert result["cumulative_delta_electrons_e"] == pytest.approx(np.array([0, -3, -4, -4, -4, -3, -2, 1, 8])/8)
    assert result["delta_density_e_per_angstrom3"] == pytest.approx(delta[:, 0, 0]/40)
    assert result["integrated_delta_charge_e"] == pytest.approx(1.)
    assert result["accumulation_e"] == pytest.approx(1.5)
    assert result["depletion_e"] == pytest.approx(-.5)
    assert result["sources"]["system"]["component_count"] == 2
    assert {k: v["integral_e"] for k, v in result["sources"].items()} == {"system": 6, "slab": 3, "adsorbate": 2}
    for name, identity in result["sources"].items():
        assert identity["source_sha256"] == hashlib.sha256((tmp_path / name / "CHGCAR").read_bytes()).hexdigest()
    field = tmp_path / "CHGDIFF"
    assert result["field_source"]["source_sha256"] == hashlib.sha256(field.read_bytes()).hexdigest()
    np.testing.assert_allclose(Chgcar.from_file(field).data["total"], delta)
    check = charge(tmp_path, "slice", source=result["field_source"], slice_index_0based=7)
    np.testing.assert_allclose(check["slice"]["values"], delta[7]/40)
    assert check["planar_average"] == pytest.approx(result["delta_density_e_per_angstrom3"])
    assert charge(tmp_path, "charge_difference")["reason"] == "charge_difference_volume_output_exists"
    fragment = tmp_path / "adsorbate" / "CHGCAR"
    fragment.write_bytes(native_field([one], cell=CELL, positions=".8125 .5 .5"))
    assert charge(tmp_path, "charge_difference", volume_output="new")["reason"] == "charge_fragment_geometry_mismatch"
    fragment.write_bytes(native_field([one], cell=CELL, positions=".75 .5 .5") + b"8 2 2\n1 2\n")
    assert charge(tmp_path, "charge_difference", volume_output="new")["status"] == "BLOCK"
    assert not (tmp_path / "new").exists()


def test_difference_preserves_native_grid_order_across_blocks_and_gzip(tmp_path, monkeypatch):
    import gzip

    from chem_compute_vasp.charge_difference import planar_charge_difference
    from pymatgen.io.vasp.outputs import Chgcar

    from chem_compute_vasp import electronic_field

    monkeypatch.setattr(electronic_field, "BLOCK_POINTS", 7)
    grids = np.arange(60.).reshape(3, 4, 5)
    system, slab, adsorbate = [tmp_path / key for key in ("system.gz", "slab", "adsorbate")]
    system.write_bytes(gzip.compress(native_field([grids], cell=CELL, counts="2", positions=ION+"\n.75 .5 .5")))
    slab.write_bytes(native_field([grids/2], cell=CELL, positions=ION))
    adsorbate.write_bytes(native_field([grids/4], cell=CELL, positions=".75 .5 .5"))
    for index, axis in enumerate("abc"):
        field = tmp_path / (axis + ".gz")
        report = planar_charge_difference(system, slab, adsorbate, volume_output=field, axis=axis)
        expected = np.moveaxis(grids, index, 0).mean(axis=(1, 2)) / 160
        assert report["delta_density_e_per_angstrom3"] == pytest.approx(expected)
        assert ("distance_along_ab_plane_normal_angstrom" in report) == (axis == "c")
        np.testing.assert_allclose(Chgcar.from_file(field).data["total"], grids/4)


def test_shifted_vacuum_windows_keep_the_same_native_planes(tmp_path, charge):
    # On the tilted cell the two equivalent lower windows must both contain
    # the 9 eV plane. Missing it would turn a 4 eV excursion into a plateau.
    (tmp_path / "OUTCAR").write_text(
        outcar().replace("NGXF = 8", "NGXF = 10").replace("3.25 1 1", "4.75 1 1")
    )
    profile = np.broadcast_to(np.array([7, 6, 6, 9, 5, 5, 5, 10, 8, 7.])[:, None, None], (10, 2, 2))
    (tmp_path / "LOCPOT").write_bytes(native_field([profile], cell=CELL, positions=".8 .25 .5"))

    def observe(origin, lower, upper=None):
        windows = {"lower": lower}
        if upper:
            windows["upper"] = upper
        return charge(tmp_path, windows=windows, origin_fraction=origin, minimum_clearance_angstrom=.1)

    original = observe(0, [.3, .6])
    shifted = observe(.1, [.2, .5], [.75, 1])
    assert original["status"] == "BLOCK" and shifted["status"] == "partial"
    for result in (original, shifted):
        side = result["sides"]["lower"]
        assert side["planes"] == 3 and side["range_ev"] == 4
        assert side["reason"] == "nonflat_vacuum_window" and side["work_function_ev"] is None
        start, stop = side["profile_slice_0based"]
        assert result["native_fraction"][start:stop] == pytest.approx([.3, .4, .5])
        assert result["planar_potential_ev"][start:stop] == [9, 5, 5]
    upper = shifted["sides"]["upper"]
    assert upper["work_function_ev"] == pytest.approx(5.5)
    start, stop = upper["profile_slice_0based"]
    assert shifted["native_fraction"][start:stop] == pytest.approx([.9, 0])
    assert shifted["distance_angstrom"] == pytest.approx(np.arange(10)*.4)
    # The adjacent half-open window excludes that plane. A real displacement
    # of the lower bound beyond the grid knot must not be snapped back.
    assert observe(.1, [0, .2])["sides"]["lower"]["work_function_ev"] == pytest.approx(4.5)
    assert observe(.1, [.200000001, .5])["sides"]["lower"]["work_function_ev"] == pytest.approx(3.5)


def test_charge_fit_uses_only_screened_windows_and_reports_the_failed_point(tmp_path, charge):
    points = [dict(charge_e=n, outcar=f"out{n}", locpot=f"pot{n}") for n in range(3)]
    options = dict(points=points, vacuum_side="upper", reference_energy_ev=4.5, target_potential_v=2.,
                   locpot_windows={"lower": [0, .25], "upper": [.75, 1]})

    def potential(n, span):
        profile = PROFILE.copy()
        profile[0] += 1.5  # the unselected face is not a plateau
        profile[-1] += span
        (tmp_path / f"pot{n}").write_bytes(native_field(
            [profile.transpose(1, 2, 0) + n], cell=CELL[[1, 2, 0]], positions=".25 .5 .5",
        ))

    def run(**extra):
        return charge(tmp_path, "fixed_charge_series", **options, **extra)

    for n in range(3):
        potential(n, 1e-10)
        (tmp_path / f"out{n}").write_text(
            outcar(1.5-n/2).replace("5 0 0\n 3 4 0\n 0 0 2", "3 4 0\n 0 0 2\n 5 0 0")
            .replace("NGXF = 8", "NGXF = 2").replace("NGZF = 2", "NGZF = 8")
        )
    flat = run()
    assert flat["fit_available"] and flat["target"]["estimated_charge_e"] == pytest.approx(2/3)
    point = flat["points"][0]
    assert point["lower_vacuum_ev"] is None
    assert point["locpot_review"]["max_range_ev"] is None
    assert point["locpot_review"]["series_point_separation_v"] == 1e-10
    assert 1e-10 <= point["locpot_review"]["sides"]["upper"]["numerical_resolution_ev"] < 1.001e-10
    assert point["locpot_review"]["sides"]["lower"]["window_mean_ev"] == 5.75
    assert point["locpot_review"]["sides"]["upper"]["range_review"] == "numerically_constant"
    assert run(max_range_ev=0)["reason"] == "nonflat_vacuum_window:upper"

    potential(2, 4.)
    rejected = run()
    assert rejected["status"] == "BLOCK" and rejected["reason"] == "locpot_max_range_required:upper"
    assert not rejected["fit_available"] and "fit" not in rejected and "target" not in rejected
    failed = rejected["failed_point"]
    assert failed["charge_e"] == 2 and failed["vacuum_source"] == str(tmp_path / "pot2")
    side = failed["locpot_review"]["sides"]["upper"]
    assert side["window_mean_ev"] == 11 and side["range_ev"] == 4
    assert side["work_function_ev"] is None and side["vacuum_ev"] is None
    assert side["profile_slice_0based"] == [6, 8] and side["range_review"] == "tolerance_required"
    assert run(max_range_ev=.05)["reason"] == "nonflat_vacuum_window:upper"

    potential(2, .01)
    accepted = run(max_range_ev=.05)
    assert accepted["fit_available"]
    assert accepted["points"][2]["locpot_review"]["max_range_ev"] == .05
    assert accepted["points"][2]["locpot_review"]["sides"]["upper"]["range_review"] == "explicit_range_passed"


def test_grid_slice_with_persistent_cache_requires_evidence_root(tmp_path, monkeypatch):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server

    monkeypatch.delenv("CHEM_COMPUTE_EVIDENCE_ROOT", raising=False)
    raw = native_field([PROFILE], cell=CELL, positions=ION)
    (tmp_path / "LOCPOT").write_bytes(raw)
    args = skill_example("chem-vasp-real-compute-runbook", "critic2_run_and_parse", case="grid_slice")
    args["workdir"] = str(tmp_path)
    args["observation"]["source"] = {
        "id": "potential", "path": "LOCPOT", "source_sha256": hashlib.sha256(raw).hexdigest(),
    }
    server = load_chem_mcp_server()
    request = dict(server="electronic-post", tool="critic2_run_and_parse", arguments=args, execution_mode="assist")
    refused = server.chem_compute_call_tool(request)["result"]
    assert refused["status"] == "blocked" and refused["reason"] == "persistent_cache_requires_evidence_root"
    args["observation"]["persistent_cache"] = False
    uncached = server.chem_compute_call_tool(request)["result"]
    np.testing.assert_allclose(uncached["slice"]["values"], PROFILE[1])


def native_charge_points(folder):
    points = []
    for q in (-1, 0, 1):
        labels = ("Cu", "Ag") if q <= 0 else ("Ag", "Cu")
        headers = "".join(f" TITEL = PAW_PBE {s}\n VRHFIN = {s}:\n" for s in labels)
        counts = "2 1" if q <= 0 else "1 2"
        positions = [" 3.25 1 1 .01 0 0", " 1 1 1 0 0 0", " 3 3 1 0 0 0"]
        if q > 0:
            positions = positions[-1:] + positions[:2]
        path = folder / f"OUTCAR.{q}"
        path.write_text(
            outcar(1-q).replace("NIONS = 1", "NIONS = 3")
            .replace(" LVHAR", headers + f" ions per type = {counts}\n NELECT = {33-q}\n LVHAR")
            .replace(" POSITION", " vacuum level on the upper side and lower side of the slab : 5.44 6.44\n POSITION")
            .replace(" 3.25 1 1 .01 0 0", "\n".join(positions))
        )
        points.append({"outcar": path.name, "charge_e": q})
    return {"points": points, "reference_energy_ev": 4.44, "vacuum_side": "upper"}


def test_native_charge_series_compares_observed_cell_and_composition_without_order_assumptions(tmp_path, charge):
    options = native_charge_points(tmp_path)

    def run():
        return charge(tmp_path, "fixed_charge_series", target_potential_v=.1, **options)

    result = run()
    assert result["target"]["estimated_charge_e"] == pytest.approx(.1)
    for point in result["points"]:
        assert point["observed_composition"]["VRHFIN"] == {"Ag": 1, "Cu": 2}
        assert point["lattice_angstrom"] == CELL.tolist()
    last = tmp_path / "OUTCAR.1"
    text = last.read_text()
    for old, new, reason in (
        ("5 0 0\n 3 4", "6 0 0\n 3 4", "lattice_mismatch"),
        ("ions per type = 1 2", "ions per type = 2 1", "composition_mismatch"),
        ("PAW_PBE Cu", "PAW_PBE Cu_pv", "composition_mismatch"),
    ):
        last.write_text(text.replace(old, new))
        blocked = run()
        assert blocked["status"] == "BLOCK" and "target" not in blocked
        assert reason in blocked["reason"] and last.name in blocked["reason"]


def test_one_charge_series_can_be_read_on_she_or_rhe_without_rezeroing_twice(tmp_path, charge):
    sample = skill_example("chem-vasp-real-compute-runbook", "vasp_charge_post_check", case="fixed_charge_rhe")
    options = sample["arguments"]["fixed_charge_series"]
    target = options.pop("target_potential_v")
    for key, value in native_charge_points(tmp_path).items():
        assert options[key] == value

    def run(**extra):
        return charge(tmp_path, "fixed_charge_series", **(options | extra))

    # R*T*ln(10)/F at 298.15 K, independent of the CHE helper.
    shift = 7 * .05915935
    single = run(target_potential_v=target)
    assert single["potential_shift_v"] == pytest.approx(shift)
    assert single["target"]["estimated_charge_e"] == pytest.approx(.1-shift)
    assert single["reference"]["electrode"] == "RHE"
    assert single["reference_energy_scale"] == "SHE"
    assert single["reference_energy_ev"] == 4.44
    assert single["fit"]["zero_charge_potential_v"] == pytest.approx(shift)
    batch = run(target_potentials_v=[.1, -.9], energy_convention="vacuum_minus_fermi",
                reference_uncertainty_v=.02, target_tolerance_v=.05)
    assert batch["points"] == single["points"]
    assert batch["targets"][0]["charge_interval_e"] == pytest.approx([.08-shift, .12-shift])
    assert batch["targets"][1]["status"] == "outside_range"
    assert not batch["constant_potential_verified"]

    zero = single["effective_reference_energy_ev"]
    reverse = run(electrode="SHE", reference_energy_scale="RHE", reference_energy_ev=zero,
                  reference_ref="example:declared_absolute_RHE", target_potential_v=.1)
    assert reverse["target"]["estimated_charge_e"] == pytest.approx(.1)
    assert [x["work_function_ev"] for x in reverse["points"]] == [x["work_function_ev"] for x in batch["points"]]
    del options["reference_energy_scale"]
    legacy = run(reference_energy_ev=zero, reference_ref="example:declared_absolute_RHE", target_potential_v=.1)
    assert legacy["potential_shift_v"] == 0 and legacy["target"] == single["target"]

    del options["ph"]
    assert run(reference_energy_scale="SHE")["reason"] == "rhe_requires_ph_and_temperature"
    assert run(reference_energy_scale="SHE", electrode="custom")["status"] == "BLOCK"


def test_fixed_charge_failed_comparison_retains_independent_readbacks(tmp_path, charge):
    options = native_charge_points(tmp_path)
    for item in options["points"]:
        path = tmp_path / item["outcar"]
        path.write_text(path.read_text().replace(" LVHAR", " METAGGA = SCAN\n LVHAR"))

    def run(**extra):
        return charge(tmp_path, "fixed_charge_series", **options, target_potential_v=.1, **extra)

    same = run()
    assert same["target"]["estimated_charge_e"] == pytest.approx(.1)
    reference = run(electrode="RHE", reference_energy_scale="SHE", reference_ref="test", temperature_k=298)
    assert reference["reason"] == "rhe_requires_ph_and_temperature"
    middle = tmp_path / "OUTCAR.0"
    original = middle.read_text()
    middle.write_text(original.replace("SCAN", "R2SCAN"))
    mixed = run()
    assert "charge_series_inconsistent_settings" in mixed["reason"]
    assert [r["observed_settings"]["METAGGA"] for r in mixed["point_readbacks"]] == ["SCAN", "R2SCAN", "SCAN"]
    for report in (mixed, reference):
        assert report["status"] == "BLOCK" and not report["fit_available"]
        assert "target" not in report and "fit" not in report and not report["constant_potential_verified"]
        assert [r["work_function_ev"] for r in report["point_readbacks"]] == pytest.approx([3.44, 4.44, 5.44])
        assert all("potential_v" not in r for r in report["point_readbacks"])
    assert mixed["point_readbacks"][1]["outcar_sha256"] == hashlib.sha256(middle.read_bytes()).hexdigest()
    middle.write_text(original + " EFERMI_REF = -4.44\n")
    controlled = run()
    assert controlled["reason"] == "constant_potential_control_in_fixed_charge_series"
    assert [r["charge_e"] for r in controlled["point_readbacks"]] == [-1, 1]
    assert controlled["unreadable_points"][0]["source_outcar"] == str(middle)

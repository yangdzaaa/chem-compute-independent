"""Native mesh evidence gates differences, never availability of the stdout result."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase.io.espresso import units
from chem_compute_md.aimd_local_input import Protocol, QeSampling
from chem_compute_md.aimd_local_run import Continuation
from chem_compute_md.aimd_qe_mesh import NATIVE_XML, compare_meshes, mesh_evidence

_GRID = '<monkhorst_pack nk1="2" nk2="1" nk3="1" k1="1" k2="0" k3="0"/>'
_XML = f"""<q:espresso xmlns:q="urn:qes" Units="Hartree atomic units">
<input><control_variables><calculation>scf</calculation></control_variables>
<k_points_IBZ>{_GRID}</k_points_IBZ></input>
<output><atomic_structure nat="1" alat="8">
<atomic_positions><atom name="He" index="1">0 0 0</atom></atomic_positions>
<cell><a1>8 0 0</a1><a2>0 8 0</a2><a3>0 0 16</a3></cell></atomic_structure>
<convergence_info><scf_conv><convergence_achieved>true</convergence_achieved></scf_conv></convergence_info>
<total_energy><etot>-2</etot></total_energy>
<band_structure><occupations_kind>fixed</occupations_kind>
<starting_k_points>{_GRID}</starting_k_points><nks>1</nks>
<ks_energies><k_point weight="2">0.25 0 0</k_point></ks_energies>
</band_structure></output><exit_status>0</exit_status></q:espresso>""".encode()


def point(raw, method=None, *, width=None):
    protocol = SimpleNamespace(
        method=method or QeSampling(kpoints=[2, 1, 1], kpoints_strategy="monkhorst-pack"),
        geometry=SimpleNamespace(periodic_boundary_flags=[True, False, False]),
    )
    if width is not None:
        protocol.method = SimpleNamespace(sampling=protocol.method.sampling, gaussian_smearing_ry=width)
    frame = SimpleNamespace(
        symbols=("He",), positions=np.zeros((1, 3)), cell=np.diag([8, 8, 16]) * units["Bohr"],
        scf_status="converged", thermo={"potential_ev" if width is None else "electronic_free_energy_ev": -4 * units["Ry"]},
    )
    return mesh_evidence(protocol, frame, raw, "series")


@pytest.mark.parametrize("task", ["md", "optimization"])
def test_smearing_is_limited_to_explicit_single_points(task):
    with pytest.raises(ValueError, match="Gaussian smearing requires a QE single point"):
        Protocol(
            task=task, steps=2, method_ref="cu", expected_version="6.7",
            geometry=dict(symbols=["Cu"], positions_angstrom=[[0, 0, 0]], cell_angstrom=np.eye(3) * 5),
            method=dict(
                engine="qe", cutoff_ry=48, density_cutoff_ry=200, gaussian_smearing_ry=.02,
                kinds={"Cu": dict(mass_amu=63.546, potential=dict(path="Cu.upf", sha256="a" * 64))},
            ),
        )


def test_gaussian_width_verified_in_both_hartree_xml_records_not_as_fixed_total():
    smear = b'<smearing degauss="0.01">gaussian</smearing>'
    xml = _XML.replace(b"fixed", b"smearing").replace(
        b"<input>", b"<input><bands><occupations>smearing</occupations>" + smear + b"</bands>"
    ).replace(b"<band_structure>", b"<band_structure>" + smear)
    result = point(xml, width=.02)
    assert result["verification"] == "xml_and_stdout"
    assert result["electronic_free_energy_ev"] == -4 * units["Ry"]
    assert result["energy_basis"] == "gaussian_smearing_free_energy_per_cell"
    assert point(xml)["verification"] == "unverified"
    for other in (_XML, xml.replace(smear, b"", 1), xml.replace(b"gaussian", b"cold", 1),
                  xml.replace(b"0.01", b"0.02", 1), xml.replace(b"<band_structure>" + smear, b"<band_structure>")):
        bad = point(other, width=.02)
        assert bad["verification"] == "unverified"
        assert bad["electronic_free_energy_ev"] == result["electronic_free_energy_ev"]


def test_transferred_grid_requires_physical_coverage_even_for_normalized_weights():
    method = QeSampling(vasp_kpoints={"mesh": [2, 1, 1], "centering": "Gamma", "shift": [.5, 0, 0]})
    assert point(_XML, method)["verification"] == "unverified"
    xml = _XML.replace(b"<input>", b"<input><symmetry_flags><nosym>true</nosym></symmetry_flags>")
    assert point(xml, method)["verified_full_grid_points"] == 2
    # With N=4, +1/8 and its time reverse do not also cover +/-3/8.
    method.vasp_kpoints.mesh[0] = 4
    missing = xml.replace(b'nk1="2"', b'nk1="4"').replace(b"0.25", b"0.125")
    assert "do not cover" in point(missing, method)["diagnostic"]


@pytest.mark.parametrize("old,new", [
    (b">-2<", b">-4<"), (b">true<", b">false<"), (b"0.25", b"0.5"),
    (b'weight="2"', b'weight="1"'), (b' k1="1"', b' k1="0"'), (b"16</a3>", b"15</a3>"),
])
def test_mesh_conflicts_retain_stdout_but_do_not_verify(old, new):
    record = point(_XML.replace(old, new))
    assert record["verification"] == "unverified"
    assert record["total_energy_ev"] == -4 * units["Ry"]


def test_missing_xml_or_different_series_never_yields_a_delta():
    pin = Continuation(run_id="base", receipt_sha256="1" * 64)
    valid = point(_XML)
    assert valid["verification"] == "xml_and_stdout"

    def record(sample):
        return dict(
            state="finished", engine="qe", task="single_point", receipt_sha256=pin.receipt_sha256,
            parsed_trajectory={"qe_single_point": sample}, output_artifacts={NATIVE_XML: {}},
            executable={"sha256": "e" * 64},
        )

    for other, reason in (
        (point(None), "reference_missing_verified_xml"),
        (valid, "same_grid_and_offsets"),
        (dict(valid, gaussian_smearing_ry=.01), "occupation_settings_changed"),
        (dict(valid, energy_basis="gaussian_smearing_free_energy_per_cell"), "occupation_settings_changed"),
        (dict(valid, series_sha256="other"), "structure_boundary_method_or_executable_changed"),
    ):
        result = compare_meshes(record(valid), record(other), pin)
        assert result["status"] == "incomparable" and "delta_ev_per_cell" not in result
        assert result["reason"] == reason


@pytest.fixture
def sealed():
    import hashlib

    def record(name, x, energy, *, symbol="H", height=12, cutoff=40, potential="a", offset=0, n=2):
        raw = f"""&CONTROL
calculation = 'scf'
/
&SYSTEM
ibrav=0, nat=2, ntyp=2, ecutwfc={cutoff}
/
ATOMIC_SPECIES
C 12 C.upf
{symbol} 1 {symbol}.upf
K_POINTS automatic
{n} 2 1  {offset} 0 0
CELL_PARAMETERS angstrom
4 0 0
0 4 0
0 0 {height}
ATOMIC_POSITIONS angstrom
C 0 0 4
{symbol} {x} 0 7
""".encode()
        return dict(
            run_id=name, attempt=1, state="finished", engine="qe", task="single_point",
            executable={"sha256": "e"*64}, receipt_sha256="1"*64, reported_version="6.7", deck=raw,
            output_artifacts={
                "aimd.in": {"sha256": hashlib.sha256(raw).hexdigest()},
                "C.upf": {"sha256": "c"*64}, f"{symbol}.upf": {"sha256": potential*64},
            },
            parsed_trajectory=dict(qe_single_point=dict(
                verification="stdout_only", energy_basis="fixed_occupation_total_per_cell",
                total_energy_ev=energy, scf="converged", periodic_boundary_flags=[True, True, False],
                declared_sampling=dict(mesh=[n, 2, 1], offsets=[offset, 0, 0]),
            )),
        )

    return record


def test_configuration_axis_holds_model_constant_but_not_coordinates(sealed):
    from chem_compute_md.aimd_local_run import QeReference
    from chem_compute_md.aimd_qe_mesh import compare_configurations

    ref = sealed("top", 0, -20)
    pin = QeReference(run_id="top", receipt_sha256=ref["receipt_sha256"], kind="configuration")

    def compare(**options):
        return compare_configurations(sealed("bridge", 1, -20.125, **options), ref, pin, lambda r: r["deck"])

    result = compare()
    assert result["lower_electronic_energy"] == "current"
    assert result["lower_attempt"] == dict(run_id="bridge", attempt=1)
    assert result["current_configuration"]["positions_angstrom"][1] == [1, 0, 7]
    assert result["reference_configuration"]["positions_angstrom"][1] == [0, 0, 7]
    assert result["delta_ev_per_cell"] == -.125
    assert result["relative_ev_per_cell"] == {"current": 0, "reference": .125}
    for change in (dict(symbol="He"), dict(height=10), dict(cutoff=45), dict(potential="b"), dict(offset=1)):
        mismatch = compare(**change)
        assert mismatch["status"] == "incomparable" and "delta_ev_per_cell" not in mismatch
    ref_point = ref["parsed_trajectory"]["qe_single_point"]
    ref_point.update(energy_basis="gaussian_smearing_free_energy_per_cell", gaussian_smearing_ry=.02)
    assert compare()["reason"] == "occupation_settings_changed"
    ref_point.pop("gaussian_smearing_ry")
    ref_point.update(energy_basis="fixed_occupation_total_per_cell", scf="failed")
    assert compare()["reason"] == "reference_energy_or_scf_unconfirmed"


def test_gap_scan_checks_signed_range_not_only_latest_drift(sealed):
    from chem_compute_md.aimd_local_run import Status
    from chem_compute_md.aimd_qe_mesh import compare_gap_scan

    records, pairs = {}, []
    for n, gap in enumerate((12, -0.9, 0, 0.8), 1):
        pair = {}
        for x, role in enumerate(("current", "reference")):
            name = f"{role}{n}"
            energy = -100 * n + (gap / 1000 if not x else 0)
            item = records[name] = sealed(name, x, energy, n=n)
            item["output_artifacts"][NATIVE_XML] = {}
            item["parsed_trajectory"]["qe_single_point"].update(
                series_sha256=role, verification="xml_and_stdout", xml_total_energy_hartree=energy / units["Hartree"]
            )
            pair[role] = dict(run_id=name, receipt_sha256=item["receipt_sha256"])
        pairs.append(pair)

    def scan(tol=1, rows=pairs):
        request = Status(operation="status", project_root="/project", run_id="current4",
                         qe_gap_scan=dict(pairs=rows, tolerance_mev_per_cell=tol))
        return compare_gap_scan(request.qe_gap_scan, request, lambda pin: records.get(pin.run_id, {}),
                                lambda r: r["deck"])

    result = scan()
    assert result["target_met"] is False
    assert result["last_three_range_mev_per_cell"] == pytest.approx(1.7)
    assert result["last_three_refined_axes"] == ["a"]
    assert result["rows"][-1]["drift_mev_per_cell"] == pytest.approx(0.8)
    # One more pair can drop the -0.9 outlier, leaving the last two in range.
    assert result["mesh_followup"]["minimum_additional_pairs"] == 1
    assert result["mesh_followup"]["reusable_tail_rows_1based"] == [3, 4]
    assert result["cutoff_review"]["status"] == "not_tested"
    assert result["cutoff_review"]["input_cutoffs_ry"] == {"ecutwfc": 40}
    assert scan(.5)["mesh_followup"]["minimum_additional_pairs"] == 2
    assert scan(2)["target_met"] is True
    assert scan(2)["mesh_followup"]["minimum_additional_pairs"] == 0
    assert scan(2, pairs[-2:])["target_met"] is None
    assert scan(2, pairs[-2:])["mesh_followup"]["minimum_additional_pairs"] == 1
    assert scan(2, pairs[-1:])["mesh_followup"]["minimum_additional_pairs"] == 2
    # A new cutoff on both poses is still not a pure mesh refinement.
    original = records.copy()
    for x, role in enumerate(("current", "reference")):
        name = f"{role}4"
        changed = sealed(name, x, -100, n=4, cutoff=60)
        records[name] = dict(original[name], deck=changed["deck"], output_artifacts=changed["output_artifacts"])
        records[name]["output_artifacts"][NATIVE_XML] = {}
    mixed = scan()
    assert mixed["rows"][-1]["reason"] == "changed_input_cutoffs"
    assert "mesh_followup" not in mixed
    records.update(original)
    assert scan(100, [pairs[1], pairs[0], *pairs[2:]])["rows"][1]["reason"] == "not_strict_mesh_refinement"
    assert scan(100, [pairs[0], pairs[0], *pairs[2:]])["target_met"] is None
    pairs[1]["current"], pairs[1]["reference"] = pairs[1]["reference"], pairs[1]["current"]
    assert scan(100)["target_met"] is None
    assert scan(100)["rows"][1]["reason"] == "changed_pose_method_boundary_or_executable"
    pairs[1]["current"] = pairs[0]["current"]
    assert scan(100)["rows"][1]["reason"] == "changed_grid_or_offsets"
    pairs[1]["current"] = dict(run_id="missing", receipt_sha256="0"*64)
    missing = scan(100)
    assert missing["target_met"] is None and "gap_mev_per_cell" not in missing["rows"][1]
    assert "mesh_followup" not in missing and "cutoff_review" not in missing
    assert "drift_mev_per_cell" not in missing["rows"][2]
    assert missing["rows"][3]["drift_mev_per_cell"] == pytest.approx(0.8)


def test_public_paw_pbe_components_require_the_whole_qe_tuple():
    from chem_compute_md.aimd_local_input import validate_artifact

    def check(functional):
        # As printed by H.pbe-kjpaw.UPF, not inferred from the filename.
        data = f'<PP_HEADER element=" H" functional="{functional}" />'.encode()
        validate_artifact(SimpleNamespace(engine="qe"), "H.upf", data)

    check(" SLA  PW   PBX  PBC ")
    check("PBE")
    for other in ("SLA PW PSX PSC", "SLA PW RPB PBC", "SLA PW PBX", "SLA PW PBX PBC extra"):
        with pytest.raises(ValueError, match="PBE pseudopotential"):
            check(other)


def test_gap_preview_reuses_sealed_pair_and_checks_both_before_offering_prepare(tmp_path):
    import hashlib

    from chem_compute_md.aimd_local_input import render
    from chem_compute_md.aimd_local_run import (
        QeGapScan,
        _gap_preview,
        _physics_identity,
        local_aimd_run,
    )

    pseudo = tmp_path / "helium.upf"
    pseudo.write_bytes(b'<PP_HEADER element="He" functional="PBE"/>')
    digest = hashlib.sha256(pseudo.read_bytes()).hexdigest()
    records, pins = {}, {}
    for i, role in enumerate(("current", "reference")):
        protocol = Protocol(
            task="single_point", expected_version="6.7", method_ref="test",
            geometry=dict(symbols=["He"], positions_angstrom=[[1, 2, 3 + i]], cell_angstrom=np.eye(3)*6,
                          periodic_boundary_flags=[True, False, True]),
            method=dict(engine="qe", cutoff_ry=40, density_cutoff_ry=200, kpoints=[2, 1, 2],
                        kpoints_strategy="monkhorst-pack",
                        kinds={"He": dict(mass_amu=4, potential=dict(path=pseudo.name, sha256=digest))}),
        )
        raw = render(protocol)[0].encode()
        directory = tmp_path / role
        directory.mkdir()
        (directory / "aimd.in").write_bytes(raw)
        pins[role] = dict(run_id=role, receipt_sha256=str(i)*64)
        records[role] = dict(
            **pins[role], attempt=1, attempt_path=str(directory), state="finished",
            reported_version="6.7", ingest_segment=dict(method_ref="test"), executable=dict(sha256="e"*64),
            output_artifacts={"aimd.in": dict(sha256=hashlib.sha256(raw).hexdigest()), "He.upf": dict(sha256=digest)},
            parsed_trajectory=dict(qe_single_point=dict(
                declared_sampling=protocol.method.sampling(protocol.geometry.periodic_boundary_flags),
                periodic_boundary_flags=protocol.geometry.periodic_boundary_flags,
                series_sha256=_physics_identity(protocol, mesh_series=True),
            )),
        )

    def preview(mesh=None, **kwargs):
        if mesh is not None:
            kwargs["mesh"] = mesh
        scan = QeGapScan(pairs=[pins], tolerance_mev_per_cell=1,
                         preview=dict(upf_paths={"He.upf": pseudo.name}, **kwargs))
        row = dict(mesh=[2, 1, 2], offsets=[1, 0, 1], input_cutoffs_ry=dict(ecutwfc=40, ecutrho=200),
                   gap_mev_per_cell=-.5)
        report = dict(rows=[row], mesh_followup={})
        return _gap_preview(tmp_path, scan, report, lambda pin: records[pin.run_id], lambda _: None)

    result = preview([4, 1, 2])
    assert result["status"] == "prepared" and not result["execution_performed"]
    for i, role in enumerate(pins):
        args = result[role]["prepare_arguments"]
        assert args["operation"] == "prepare"
        assert args["protocol"]["geometry"]["positions_angstrom"] == [[1, 2, 3+i]]
        prepared = local_aimd_run(args, check_path=lambda _: None)
        assert prepared["input_sha256"] == result[role]["input_sha256"]
        assert "4 1 2  1 0 1" in prepared["input_text"]
    for wfc, rho, contrast in [(45, 200, "ecutwfc_only"), (40, 240, "ecutrho_only"), (48, 240, "joint")]:
        pair = preview(cutoff_ry=wfc, density_cutoff_ry=rho)
        assert pair["contrast"] == contrast and pair["sensitivity"] == "not_evaluated"
        assert pair["baseline_gap_mev_per_cell"] == -.5 and not pair["execution_performed"]
        for role in pins:
            deck = (tmp_path / role / "aimd.in").read_text()
            assert pair[role]["input_text"] == deck.replace("40.0", str(float(wfc))).replace("200.0", str(float(rho)))
            assert "2 1 2  1 0 1" in pair[role]["input_text"]
    with pytest.raises(ValueError):
        preview([4, 1, 2], cutoff_ry=45, density_cutoff_ry=200)
    with pytest.raises(ValueError):
        preview(cutoff_ry=45)
    assert preview(cutoff_ry=40, density_cutoff_ry=200)["reason"] == "unchanged_cutoffs"
    assert "four times" in preview(cutoff_ry=55, density_cutoff_ry=200)["reason"]
    assert "vacuum_axis_b" in preview([4, 2, 2])["reason"]
    assert preview([3, 1, 2])["reason"] == "refinement_would_change_grid_offsets"
    assert preview([4, 1, 1])["reason"] == "not_strict_mesh_refinement"
    pseudo.write_bytes(pseudo.read_bytes()+b"\n")
    assert "SHA-256" in preview([4, 1, 2])["reason"]
    pseudo.write_bytes(pseudo.read_bytes()[:-1])
    records["reference"]["parsed_trajectory"]["qe_single_point"]["series_sha256"] = "0"*64
    failed = preview([4, 1, 2])
    assert failed["role"] == "reference" and "current" not in failed


def test_cutoff_contrast_requires_the_same_change_on_both_poses(sealed):
    import hashlib

    from chem_compute_md.aimd_local_run import Status
    from chem_compute_md.aimd_qe_mesh import compare_cutoff_pairs

    def compare(wfc=45, rho=200, *, one_side=False, move=False, potential="a", wrong_xml=False):
        records, pairs = {}, []
        for i in range(2):
            pair = {}
            for x, role in enumerate(("current", "reference")):
                name = f"{role}{i}"
                energy = -100 - i - (0 if x else (.001 + .0002*i))
                w, r = (wfc, rho) if i and not (one_side and x) else (40, 200)
                item = records[name] = sealed(name, x + (.1 if i and x and move else 0), energy,
                                              cutoff=w, potential=potential if i else "a")
                deck = item["deck"].replace(b", ecutwfc=", f"\necutrho={r}\necutwfc=".encode())
                item["deck"] = deck
                item["output_artifacts"]["aimd.in"]["sha256"] = hashlib.sha256(deck).hexdigest()
                etot = energy / units["Hartree"]
                basis = f"<ecutwfc>{w/2}</ecutwfc><ecutrho>{r/2}</ecutrho>"
                reported = basis.replace(">22.5<", ">20<") if wrong_xml and x else basis
                xml = (
                    '<q:espresso xmlns:q="urn:qes" Units="Hartree atomic units">'
                    f'<input><basis>{basis}</basis></input><output><basis_set>{reported}</basis_set>'
                    f'<total_energy><etot>{etot}</etot></total_energy></output><exit_status>0</exit_status></q:espresso>'
                ).encode()
                item["xml"] = xml
                item["output_artifacts"][NATIVE_XML] = dict(sha256=hashlib.sha256(xml).hexdigest())
                item["parsed_trajectory"]["qe_single_point"].update(
                    series_sha256=name, verification="xml_and_stdout", xml_total_energy_hartree=etot
                )
                pair[role] = dict(run_id=name, receipt_sha256=item["receipt_sha256"])
            pairs.append(pair)
        request = Status(operation="status", run_id="current1", project_root="/project",
                         qe_gap_scan=dict(axis="cutoff", pairs=pairs))
        return compare_cutoff_pairs(request.qe_gap_scan, request, lambda pin: records[pin.run_id],
                                    lambda rec: rec["deck"], lambda rec: rec["xml"])

    result = compare()
    assert result["contrast"] == "ecutwfc_only"
    assert result["gap_change_mev_per_cell"] == pytest.approx(-.2)
    assert "target_met" not in result and "mesh_followup" not in result
    assert compare(40, 240)["contrast"] == "ecutrho_only"
    assert compare(45, 240)["contrast"] == "joint"
    for blocked in (compare(40), compare(one_side=True), compare(move=True),
                    compare(potential="b"), compare(wrong_xml=True)):
        assert blocked["status"] == "unassessed" and "gap_change_mev_per_cell" not in blocked
        assert blocked["rows"][0]["gap_mev_per_cell"] == pytest.approx(-1)

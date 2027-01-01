"""Native mesh evidence gates differences, never availability of the stdout result."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase.io.espresso import units
from chem_compute_md.aimd_local_input import QeSampling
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


def point(raw, method=None):
    protocol = SimpleNamespace(
        method=method or QeSampling(kpoints=[2, 1, 1], kpoints_strategy="monkhorst-pack"),
        geometry=SimpleNamespace(periodic_boundary_flags=[True, False, False]),
    )
    frame = SimpleNamespace(
        symbols=("He",), positions=np.zeros((1, 3)), cell=np.diag([8, 8, 16]) * units["Bohr"],
        scf_status="converged", thermo={"potential_ev": -4 * units["Ry"]},
    )
    return mesh_evidence(protocol, frame, raw, "series")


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
        (dict(valid, series_sha256="other"), "structure_boundary_method_or_executable_changed"),
    ):
        result = compare_meshes(record(valid), record(other), pin)
        assert result["status"] == "incomparable" and "delta_ev_per_cell" not in result
        assert result["reason"] == reason


def test_configuration_axis_holds_model_constant_but_not_coordinates():
    import hashlib

    from chem_compute_md.aimd_local_run import QeReference
    from chem_compute_md.aimd_qe_mesh import compare_configurations

    def sealed(name, x, energy, *, symbol="H", height=12, cutoff=40, potential="a", offset=0):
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
2 2 1  {offset} 0 0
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
                declared_sampling=dict(mesh=[2, 2, 1], offsets=[offset, 0, 0]),
            )),
        )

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
    ref["parsed_trajectory"]["qe_single_point"]["scf"] = "failed"
    assert compare()["reason"] == "reference_energy_or_scf_unconfirmed"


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

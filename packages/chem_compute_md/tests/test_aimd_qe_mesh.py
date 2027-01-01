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


def point(raw):
    protocol = SimpleNamespace(
        method=QeSampling(kpoints=[2, 1, 1], kpoints_strategy="monkhorst-pack"),
        geometry=SimpleNamespace(periodic_boundary_flags=[True, False, False]),
    )
    frame = SimpleNamespace(
        symbols=("He",), positions=np.zeros((1, 3)), cell=np.diag([8, 8, 16]) * units["Bohr"],
        scf_status="converged", thermo={"potential_ev": -4 * units["Ry"]},
    )
    return mesh_evidence(protocol, frame, raw, "series")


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

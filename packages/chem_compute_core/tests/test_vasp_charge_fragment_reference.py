"""Parent density is electronic evidence only for neutral static fragment preparation."""

from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _mcp_router_helpers import load_mcp_module
from test_vasp_defect_handoff import call

_HEADER = """pair
1
3 0 0
1 4 0
0 0 8
H
2
Direct
0 0 .25
.3 .4 .65

"""


def test_parent_electron_count_uses_total_not_spin_or_volume_and_preserves_charge(tmp_path, monkeypatch):
    from pymatgen.io.vasp.inputs import Potcar

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    source = tmp_path / "CHGCAR"
    incar = tmp_path / "INCAR"
    incar.write_text("ENCUT=450\nKSPACING=0.2\n")
    options = dict(system="CHGCAR", adsorbate_indices=[1])

    def prepare(**extra):
        return call("vasp_charge_post_check", workdir=str(tmp_path),
                    prepare_fragments={**options, **extra})

    # Only the local PAW reader and publisher are doubled. Never create a POTCAR.
    potentials = [SimpleNamespace(element="H", nelectrons=1.0)]
    monkeypatch.setattr(Potcar, "from_file", lambda path: potentials)
    publisher = Mock()
    monkeypatch.setattr(load_mcp_module("servers.vasp_charge_post"), "publish_new_vasp_bundle", publisher)
    spin = "2 1 1\n-0.2 0.4\n"
    source.write_text(_HEADER + "2 1 1\n2.0 4.0\n" + spin)
    plan = prepare()
    assert plan["status"] == "planned" and plan["parent_density"]["integral_e"] == 3
    assert plan["fragments"]["adsorbate"]["source_atom_indices"] == [1]
    assert "paw_neutral_e" not in plan["parent_density"]
    assert plan["parent_density"]["source_sha256"] == sha256(source.read_bytes()).hexdigest()
    build = dict(reference_inputs=".", output_directory="fragments")
    rejected = prepare(**build)
    assert rejected["status"] == "BLOCK"
    assert rejected["reason"] == "charge_parent_density_neutral_paw_mismatch"
    assert rejected["parent_density"]["paw_neutral_e"] == 2
    assert rejected["parent_density"]["excess_e"] == 1
    source.write_text(_HEADER + "2 1 1\n1.0 3.0\n" + spin)
    incar.write_text(incar.read_text() + "NELECT=3\n")
    assert prepare(**build)["reason"] == "charge_reference_requires_neutral_electron_count"
    publisher.assert_not_called()
    incar.write_text(incar.read_text().replace("NELECT=3", "NELECT=2"))
    neutral = prepare(**build)
    assert neutral["status"] == "inputs_prepared"
    assert neutral["parent_density"]["integral_e"] == 2
    assert neutral["parent_density"]["component_count"] == 2
    assert neutral["parent_density"]["same_run_verified"] is False
    assert neutral["parent_density"]["excess_e"] == 0
    publisher.assert_called_once()
    assert not (tmp_path / "fragments").exists()


@pytest.mark.parametrize("tail", ["2 1 1\n0.2 NaN\n", "2 1 1\n0.2\n", "2 1 1\n0 0\n" * 2])
def test_nonfinite_or_incomplete_parent_grid_never_publishes(tmp_path, tail):
    source = tmp_path / "CHGCAR"
    source.write_text(_HEADER + "2 1 1\n1.0 3.0\n" + tail)
    response = call(
        "vasp_charge_post_check", workdir=str(tmp_path),
        prepare_fragments=dict(system="CHGCAR", adsorbate_indices=[0], output_directory="bad"),
    )
    assert response["status"] == "BLOCK"
    assert "charge_fragment_preparation_failed" in response["blockers"]
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("count", [1, 2, 4])
def test_native_component_count_preserves_grid_and_augmentation(tmp_path, count):
    import gzip

    from pymatgen.io.vasp.outputs import Chgcar

    path = tmp_path / ("CHGCAR.gz" if count == 4 else "CHGCAR")
    shape = "2 1 1\n"
    text = _HEADER + shape + "1.0 3.0\n"
    text += "augmentation occupancies 1 2\n6.0 8.0\n"
    text += (shape + "0.2 -0.2\n") * (count - 1)
    path.write_bytes(gzip.compress(text.encode()) if count == 4 else text.encode())
    observed = call(
        "vasp_charge_post_check", workdir=str(tmp_path),
        prepare_fragments=dict(system=path.name, adsorbate_indices=[0]),
    )
    density = observed["parent_density"]
    assert density["component_count"] == count
    assert density["integral_e"] == Chgcar.from_file(path).data["total"].mean() == 2
    assert density["source_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert density["payload_sha256"] == sha256(text.encode()).hexdigest()
    assert [observed["incar_overrides"][name] for name in ("NGXF", "NGYF", "NGZF")] == [2, 1, 1]

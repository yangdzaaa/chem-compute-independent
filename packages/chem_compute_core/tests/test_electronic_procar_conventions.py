"""VASP occupation and decimal conventions at the PROCAR/XML boundary."""

import hashlib

import pytest
from chem_compute_vasp.electronic_descriptors import observation
from test_electronic_adsorption import xml


def compare(tmp_path, *, native_occ=2.0, xml_occ=1.0, energy=5.94004972, spins=1, stale=False,
            missing_spin=False, other_mesh=False):
    def source(name, text):
        path = tmp_path / name
        path.write_text(text)
        return {"id": name, "path": name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    procar = "PROCAR lm decomposed\n"
    eigenvalues = "<eigenvalues><array><set>"
    projections = "<projected><array><field>s</field><set>"
    for spin in range(1, spins + 1):
        procar += (
            "# of k-points: 1 # of bands: 1 # of ions: 2\n"
            "k-point 1 : 0 0 0 weight = 1\n"
            f"band 1 # energy {energy:.8f} # occ. {native_occ:.8f}\n"
            "ion s tot\n1 .213 .213\n2 .213 .213\ntot .426 .426\n"
        )
        eigenvalues += (
            f'<set comment="spin {spin}"><set comment="kpoint 1">'
            f"<r>5.9400 {xml_occ:.4f}</r></set></set>"
        )
        projections += (
            f'<set comment="spin{spin}"><set comment="kpoint 1"><set comment="band 1">'
            "<r>.213</r><r>.213</r></set></set></set>"
        )
    data = xml(["H", "H"], -2, 1).replace('name="ISPIN">1', f'name="ISPIN">{spins}')
    if missing_spin:
        data = data.replace('name="ISPIN"', 'name="UNREPORTED_SPIN"')
    if other_mesh:
        data = data.replace('name="kpointlist"><v>0 0 0', 'name="kpointlist"><v>0 0 .25')
    data = data.replace("</parameters>", '<i type="int" name="NBANDS">1</i></parameters>')
    states = eigenvalues + "</set></array></eigenvalues>" + projections + "</set></array></projected>"
    reference = source("vasprun.xml", data.replace("</calculation>", states + "</calculation>"))
    if stale:
        (tmp_path / "vasprun.xml").write_text(data)
    return observation(tmp_path, {
        "source": source("PROCAR", procar), "atom": 1, "orbital": "s", "fermi_ev": 0,
        "compare_xml": {"source": reference},
    }, bands=True)


@pytest.mark.parametrize(("native_occ", "xml_occ"), [(2, 1), (0.666698, 0.3333), (0, 0)])
def test_compare_spin_summed_procar_without_changing_native_values(tmp_path, native_occ, xml_occ):
    result = compare(tmp_path, native_occ=native_occ, xml_occ=xml_occ)
    assert result["status"] == "ok", result
    assert result["channels"]["unpolarized"]["occupation"] == [[native_occ]]
    check = result["xml_comparison"]
    assert not check["same_run_verified"]
    row = check["channels"]["unpolarized"]
    assert row["occupation"]["xml_to_procar_factor"] == 2
    assert row["energy_ev"]["maximum_absolute_difference"] == pytest.approx(0.00004972)


def test_spin_channels_have_no_degeneracy_factor(tmp_path):
    result = compare(tmp_path, spins=2, native_occ=.333349, xml_occ=.3333)
    assert result["status"] == "ok", result
    for spin in ("up", "down"):
        assert result["xml_comparison"]["channels"][spin]["occupation"]["xml_to_procar_factor"] == 1
    assert compare(tmp_path, spins=2, native_occ=1, xml_occ=.5)["status"] == "partial"


def test_comparison_never_fits_occupation_or_accepts_stale_sources(tmp_path):
    for options, field in [({"energy": 5.940051}, "energy_ev"), ({"native_occ": 1}, "occupation"),
                           ({"native_occ": 1.99989}, "occupation")]:
        result = compare(tmp_path, **options)
        assert result["status"] == "partial"
        assert result["xml_comparison"]["channels"]["unpolarized"][field]["status"] == "mismatch"
    assert compare(tmp_path, stale=True)["reason"] == "source_hash_mismatch"
    assert compare(tmp_path, other_mesh=True)["reason"] == "procar_xml_kpoint_mismatch"
    assert compare(tmp_path, missing_spin=True)["reason"] == "procar_xml_spin_unavailable"

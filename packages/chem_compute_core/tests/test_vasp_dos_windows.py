"""Equivalent DOS windows may round differently after subtracting E_F."""
import hashlib

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from jsonschema import validate
from test_vasp_dos_xml_identity import spectrum


def _source(root, name, data):
    (root / name).write_bytes(data)
    return dict(id=name, path=name, source_sha256=hashlib.sha256(data).hexdigest())


def _call(root, **options):
    server = load_chem_mcp_server()
    request = {"server": "electronic-post", "tool": "sumo_band_dos_render"}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    args = dict(workdir=str(root), parse_only=True, **options)
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "arguments": args, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_fermi_translation_preserves_projected_moments_and_native_comparison(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    samples = [_source(tmp_path, name, spectrum(["Fe"], [1], ef))
               for name, ef in (("zero.xml", 0), ("shift.xml", .4))]
    batch = dict(samples=samples, window_ev=[-1, 1], near_fermi_ev=1, persistent_cache=True,
                 selections=[dict(site="metal", orbital="s", atoms=[1])], grid_check=True)
    result = _call(tmp_path, dos_batch=batch)
    assert "rows" in result, result
    hot = _call(tmp_path, dos_batch=batch)
    assert hot["rows"] == result["rows"] and hot["disk_hits"] >= 2
    assert len(result["rows"]) == 6
    for row in result["rows"]:
        expected = {"up": 2, "down": 6, "sum": 8}[row["spin"]]
        assert row["states"] == pytest.approx(expected), row
        assert row["near_fermi_states"] == pytest.approx(expected)
        assert row["center_ev"] == pytest.approx(0)
        assert row["width_ev"] == pytest.approx(3**-.5)
        assert row["grid_check"]["delta"] == pytest.approx([0, 0, 0])

    # Same constant total density over five points rather than the XML's three.
    native = ("1 1 0 0\n" + "header\n"*4 + "1.4 -.6 5 .4 1\n"
              "-.6 9 10 0 0\n-.1 9 10 4.5 5\n.4 9 10 9 10\n.9 9 10 13.5 15\n1.4 9 10 18 20\n")
    options = dict(source=_source(tmp_path, "DOSCAR", native.encode()), window_ev=[-1, 1],
                   compare_xml=dict(source=samples[1]), normalization_check=True)
    match = _call(tmp_path, doscar=options)
    assert match["status"] == "ok", match
    assert match["channels"]["sum"]["states"] == pytest.approx(38)
    assert match["xml_comparison"]["channels"]["sum"]["doscar_minus_xml_states"] == pytest.approx(0)
    options["window_ev"] = [-1, 1 + 1e-10]
    short = _call(tmp_path, doscar=options)
    assert short["channels"]["sum"]["reason"] == "window_outside_grid"
    assert short["xml_comparison"]["channels"]["sum"]["reason"] == "common_window_uncovered"


def test_absolute_energies_set_resolution_without_extending_the_spectrum():
    import numpy as np
    from chem_compute_vasp.electronic_descriptors import moments

    axis = np.array([4.1, 4.2, 4.3]) - 4.2
    density = np.ones(3)
    # Cancellation near E_F exceeds an ulp of the relative endpoint.
    assert moments(axis, density, [-.1, .1], reference_ev=4.2)[0] == pytest.approx(.2)
    assert moments(axis, density, [-.100000001, .1], reference_ev=4.2)[0] is None
    assert moments(axis, density, [.1, np.nextafter(.1, 1.)], reference_ev=4.2)[0] is None


def test_site_evidence_tracks_ordinary_dos_calculation_not_finalpos(tmp_path, monkeypatch):
    from copy import deepcopy
    from xml.etree import ElementTree as ET

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    pos = b"Fe2\n1\n4 0 0\n0 4 0\n0 0 4\nFe\n2\nDirect\n0 0 0\n.5 .5 .5\n"
    (tmp_path / "CONTCAR").write_bytes(pos)
    samples = []
    for name in ("shift", "swapped", "missing", "later"):
        xml = ET.fromstring(spectrum(["Fe", "Fe"], [1, 2], 4))
        calc = xml.find("calculation")
        if name == "later":
            tail = deepcopy(calc)
            tail.remove(tail.find("dos"))
            xml.insert(list(xml).index(calc) + 1, tail)
            calc = tail
        xyz = calc.find("structure/varray[@name='positions']")
        if name == "missing":
            calc.remove(calc.find("structure"))
        elif name == "shift":
            xyz[0].text = "1 0 0"
        else:
            xyz[0].text, xyz[1].text = xyz[1].text, xyz[0].text
        sample = _source(tmp_path, name + ".xml", ET.tostring(xml))
        sample["evidence"] = {"structure": {"path": "CONTCAR", "sha256": hashlib.sha256(pos).hexdigest()}}
        samples.append(sample)

    batch = dict(samples=samples, window_ev=[-1, 1], near_fermi_ev=.1, persistent_cache=True,
                 selections=[dict(site="metal", orbital="s", atoms=[1])])
    report = _call(tmp_path, dos_batch=batch)
    checks = report["source_checks"]
    assert checks["swapped.xml"]["structure"]["reason"] == "ordered_positions_mismatch"
    assert checks["missing.xml"]["structure"]["reason"] == "dos_calculation_structure_unavailable"
    assert checks["later.xml"]["status"] == checks["shift.xml"]["status"] == "matched"
    assert all(s["dos_frame"]["calculation_1based"] == 1 for s in report["sources"])
    assert [r["spin"] for r in report["rows"]] == ["up", "down", "sum"] * 4
    assert _call(tmp_path, dos_batch=batch)["source_checks"] == checks

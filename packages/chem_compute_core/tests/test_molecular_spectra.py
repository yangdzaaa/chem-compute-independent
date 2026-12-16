import pytest
from chem_compute_core.molecular_analysis import spectrum


def test_ir():
    doc = dict(analysis_id="case", data=dict(vibfreqs=[-1, 1000], vibirs=[99, 3]))
    s = spectrum(doc, kind="ir", fwhm=10, scale_factor=0.95)
    assert s["sticks"][0]["x"] == 950
    assert s["sticks"][0]["weight"] == 3
    assert len(s["omitted"]) == 1


GAUSS = """#p B3LYP/def2-SVP TD
 Excited State   2: Singlet-A  3.0000 eV  413.28 nm  f=0.1234
  4 -> 5 0.700
 Excited State   3: Singlet-A  4.0000 eV  309.96 nm  f=0.001
  3 -> 5 0.650
 1 H Isotropic = 25.2 Anisotropy = 1.0
 Eigenvalues: 24.2 25.2 26.2
 g tensor [g = g_e + g_RMC + g_DC + g_OZ/SOC]:
 g_e= 2.002319
 g_iso= 2.0030
 Normal termination of Gaussian
"""

ORCA = """Program Version 6.1
 | 1> ! B3LYP def2-SVP
 ELECTRONIC G-MATRIX
 g(tot)  2.001 2.002 2.003 iso= 2.002
 CHEMICAL SHIELDING SUMMARY (ppm)
 Nucleus Element Isotropic Anisotropy
 0 H 25.2 1.0
 ****ORCA TERMINATED NORMALLY****
"""


@pytest.mark.parametrize("engine,text", [("gaussian", GAUSS), ("orca", ORCA)])
def test_magnetic(engine, text):
    import importlib

    from chem_compute_core.molecular_spectra import batch

    m = importlib.import_module("chem_compute_" + engine + ".scientific_reader")

    def read(path):
        return text.encode(), "hash"

    spec = dict(path="x.log", engine=engine, method="B3LYP", basis="def2-SVP", fwhm=0.1)
    refs = dict(
        element="H",
        reference_ppm=31,
        reference_name="TMS",
        reference_method="B3LYP",
        reference_basis="def2-SVP",
    )
    args = dict(
        sources=[
            dict(spec, kind="nmr", **refs),
            dict(spec, kind="epr", microwave_ghz=9.5),
            dict(spec, kind="nmr", **{**refs, "reference_method": "HF"}),
        ]
    )
    a, b, c = batch(args, read, {engine: (m.VERSION, m.read_scientific)})["rows"]
    assert a["sticks"][0]["x"] == pytest.approx(5.8)
    assert 337 < b["sticks"][0]["x"] < 341
    assert c["status"] == "blocked"
    if engine == "gaussian":
        assert a["sticks"][0]["shielding_principal_ppm"] == [24.2, 25.2, 26.2]
    n = dict(atom_index=0, element="H", reference_name="TMS", unit="ppm", source="fixture", value=5)
    e = dict(unit="mT", source="fixture", value=340, microwave_ghz=9.5)
    args["sources"] = [
        dict(args["sources"][i], experimental=[r])
        for i, r in [(0, n), (1, e), (0, dict(n, atom_index=4)), (1, dict(e, unit="T"))]
    ]
    a, b, c, d = batch(args, read, {engine: (m.VERSION, m.read_scientific)})["rows"]
    assert a["sticks"][0]["residual"] == pytest.approx(0.8)
    assert b["sticks"][0]["residual"] == pytest.approx(b["sticks"][0]["x"] - 340)
    assert c["status"] == d["status"] == "blocked"


def test_tracking():
    from chem_compute_core.molecular_spectra import batch
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    s = dict(
        path="one",
        kind="uv_vis",
        method="B3LYP",
        basis="def2-SVP",
        series="test",
        engine="gaussian",
        fwhm=0.2,
    )

    def read(path):
        return (GAUSS if path == "one" else GAUSS.replace("State   2", "State   1")).encode(), path

    rows = batch(
        dict(sources=[s, dict(s, path="two"), dict(s, basis="bad")]),
        read,
        {"gaussian": (VERSION, read_scientific)},
    )["rows"]
    assert rows[1]["sticks"][0]["root"] == 1
    assert rows[1]["sticks"][0]["previous_candidate_root"] == 2
    assert rows[2]["status"] == "blocked"
    repeated = batch(
        dict(sources=[s, s, dict(s, fwhm=0.4)]), read, {"gaussian": (VERSION, read_scientific)}
    )
    assert repeated["parsed_segments"] == 1 and repeated["processed_spectra"] == 2
    assert "previous_candidate_root" not in repeated["rows"][1]["sticks"][0]


def test_epr_directions():
    from chem_compute_core.molecular_spectra import magnetic

    s = dict(kind="epr", microwave_ghz=9.5, directions=[[1, 0, 0], [0, 0, 1]])
    a, b = magnetic(ORCA, s, False)
    assert a["x"] / b["x"] == pytest.approx(2.003 / 2.001)
    with pytest.raises(ValueError):
        magnetic(ORCA.replace("iso= 2.002", "iso= 2.6"), s, False)


def test_sampling():
    from chem_compute_core.molecular_spectra import batch
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    text = "#p HF/STO-3G\nSCF Done: E(RHF) = -1\n Frequencies -- 100\n IR Inten -- 2\nSCF Done: E(RHF) = -2\n Frequencies -- 200\n IR Inten -- 3\nNormal termination of Gaussian\n--Link1--\nError termination\n"
    s = dict(engine="gaussian", path="file", method="HF", basis="STO-3G", kind="ir", fwhm=10)
    a, b, c = batch(
        dict(sources=[s, dict(s, segment_index=0), dict(s, segment_index=0, sample_index=0)]),
        lambda path: (text.encode(), "hash"),
        {"gaussian": (VERSION, read_scientific)},
    )["rows"]
    assert a["status"] == "blocked"
    assert len(b["sticks"]) == 1 and b["sticks"][0]["x"] == 200
    assert c["sticks"][0]["x"] == 100 and c["sample_start_line"] == 2
    assert b["historical_segment"] and b["sample_count"] == 2


def test_batch_comparison_uses_explicit_line_pairs_and_matches_axis():
    from chem_compute_core.molecular_spectra import batch
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    first = dict(
        engine="gaussian", path="first", kind="uv_vis", method="B3LYP", basis="def2-SVP", fwhm=0.2
    )
    second = dict(first, path="second")
    shifted = GAUSS.replace("3.0000 eV  413.28 nm", "3.1000 eV  399.95 nm")

    def read(path):
        return (GAUSS if path == "first" else shifted).encode(), path

    request = dict(
        left=0,
        right=1,
        pairs=[[0, 0]],
        assignment_evidence="independent excitation assignment",
        max_abs_delta=0.05,
    )
    result = batch(
        dict(
            sources=[first, second, dict(second, options={"axis": "nm"})],
            comparisons=[request, dict(request, right=2), dict(request, pairs=[[0, 0], [0, 1]])],
        ),
        read,
        {"gaussian": (VERSION, read_scientific)},
    )
    good, mismatch, duplicate = result["comparisons"]
    assert good["lines"][0]["delta_x"] == pytest.approx(0.1)
    assert not good["lines"][0]["within_limit"] and good["unpaired_right"] == [1]
    assert mismatch["reason"] == "spectral_kind_or_axis_mismatch"
    assert duplicate["reason"] == "spectral_line_pairs_must_be_one_to_one"

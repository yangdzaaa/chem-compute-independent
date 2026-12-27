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

ORCA_HFC = (
    " Nucleus 1H : A:ISTP= 1 I= 0.5\n Raw HFC matrix (all values in MHz):\n"
    " A(Tot) -25.4056 -67.3536 -106.7045 A(iso)= -66.4879\n"
)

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


def test_tracking_checks_expected_roots_and_keeps_electronic_settings_separate():
    from chem_compute_core.molecular_spectra import batch
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    near = GAUSS.replace("4.0000 eV  309.96 nm", "3.0001 eV  413.27 nm")
    logs = {
        "first": near,
        "other_env": near.replace("TD", "TD SCRF=(SMD,Solvent=Water)"),
        "replica": near.replace("State   2", "State   1"),
        "missing": near.split(" Excited State   3:")[0] + "Normal termination of Gaussian\n",
    }
    spec = dict(engine="gaussian", kind="uv_vis", method="B3LYP", basis="def2-SVP",
                series="tracking", fwhm=0.1, expected_roots=[2, 3])
    sources = [dict(spec, path=key) for key in logs]
    sources[2]["expected_roots"] = [1, 3]
    a, b, c, d = batch(
        {"sources": sources}, lambda path: (logs[path].encode(), path),
        {"gaussian": (VERSION, read_scientific)},
    )["rows"]
    assert [row["status"] for row in (a, b, c, d)] == ["available", "available", "available", "blocked"]
    assert "previous_candidate_root" not in b["sticks"][0]
    assert c["sticks"][0]["previous_case"] == 0
    assert d["missing_roots"] == [3]


def test_epr_directions():
    from chem_compute_core.molecular_spectra import magnetic

    s = dict(kind="epr", microwave_ghz=9.5, directions=[[1, 0, 0], [0, 0, 1]])
    a, b = magnetic(ORCA, s, False)
    assert a["x"] / b["x"] == pytest.approx(2.003 / 2.001)
    with pytest.raises(ValueError):
        magnetic(ORCA.replace("iso= 2.002", "iso= 2.6"), s, False)
    tutorial = "g(tot) 2.0022245 2.0028196 2.0028196 iso= 2.0026213"
    isotropic = magnetic(tutorial, dict(kind="epr", microwave_ghz=9.5), False)[0]
    assert isotropic["g_principal"] == [2.0022245, 2.0028196, 2.0028196]
    with pytest.raises(ValueError, match="principal_g_trace_mismatch"):
        magnetic(tutorial.replace("iso= 2.0026213", "iso= 2.1026213"), dict(kind="epr", microwave_ghz=9.5), False)


def test_epr_preserves_printed_hyperfine_units():
    from chem_compute_core.molecular_spectra import magnetic

    text = ORCA.replace(
        " CHEMICAL SHIELDING SUMMARY",
        ORCA_HFC + " CHEMICAL SHIELDING SUMMARY",
    )
    row = magnetic(text, dict(kind="epr", microwave_ghz=9.5), False)[0]
    assert row["hyperfine_couplings"] == [
        dict(printed_nucleus=1, element="H", value=-66.4879,
             principal=[-25.4056, -67.3536, -106.7045], unit="MHz"),
    ]
    with pytest.raises(ValueError, match="orca_hyperfine_trace_mismatch"):
        magnetic(text.replace("-66.4879", "-65"), dict(kind="epr", microwave_ghz=9.5), False)
    missing = magnetic(text.replace("(all values in MHz)", ""),
                       dict(kind="epr", microwave_ghz=9.5), False)[0]
    assert "hyperfine_couplings" not in missing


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


def test_native_spectral_assignment_can_pin_both_source_revisions():
    import hashlib
    import json

    from chem_compute_core.molecular_spectra import batch
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    wave = b"test wavefunction"
    wave_sha = hashlib.sha256(wave).hexdigest()
    native = json.dumps(dict(
        schema_version="molecular.native.v1", status="analyzed", source_sha256=wave_sha,
        analysis_id="test", family="reactivity",
        result={"atoms": [{"sourceIndex": 1, "element": "H", "plus": 0.6}]},
    )).encode()
    native_sha = hashlib.sha256(native).hexdigest()
    data = {"sample.log": GAUSS.encode(), "native.json": native, "sample.fchk": wave}

    def read(path):
        return data[path], hashlib.sha256(data[path]).hexdigest()

    assignment = dict(result_path="native.json", result_sha256=native_sha, index=0, source_index=1)
    source = dict(
        engine="gaussian", path="sample.log", kind="uv_vis", method="B3LYP", basis="def2-SVP",
        fwhm=0.1, wavefunction_path="sample.fchk", wavefunction_sha256=wave_sha,
        assignment_evidence="explicit site assignment", native_assignments=[assignment],
    )
    sources = [source, dict(source, wavefunction_sha256="0" * 64),
               dict(source, native_assignments=[dict(assignment, result_sha256="0" * 64)])]
    a, b, c = batch({"sources": sources}, read, {"gaussian": (VERSION, read_scientific)})["rows"]
    assert a["sticks"][0]["native_links"][0]["native_sha256"] == native_sha
    assert b["reason"] == "native_assignment_wavefunction_revision_mismatch"
    assert c["reason"] == "native_assignment_result_revision_mismatch"


def test_nmr_charge_assignment_skill_checks_all_source_revisions(tmp_path):
    import hashlib
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook

    project = tmp_path / "project"
    project.mkdir()
    source = project / "water-nmr.out"
    source.write_text(ORCA.replace("0 H 25.2", "1 H 25.2"))
    wave = b"fixture wavefunction"
    (project / "water.fchk").write_bytes(wave)
    digest = hashlib.sha256(wave).hexdigest()
    native = json.dumps({
        "schema_version": "molecular.native.v1", "status": "analyzed", "source_sha256": digest,
        "analysis_id": "fixture", "family": "wavefunction",
        "result": {"kind": "charges", "unit": "e", "method": "hirshfeld",
                   "atoms": [{"sourceIndex": 2, "element": "H", "value": 0.16}]},
    })
    report = project / "water-charges.json"
    report.write_text(native)
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-orca", tool, case="pinned_nmr_charge")
    args = request["arguments"]
    args["project_root"] = str(project)
    spec, = args["parameters"]["sources"]
    spec.update(expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), wavefunction_sha256=digest)
    assignment, = spec["native_assignments"]
    assignment["result_sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        validate(args, schema)

        def run(number):
            return call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]["result"]

        document = run(4)
        first, = document["rows"]
        stick, = first["sticks"]
        assert stick["shielding_anisotropy_ppm"] == 1
        linked, = stick["native_links"]
        assert linked["method"] == "hirshfeld" and linked["charge_e"] == 0.16
        export = dict(project_root=str(project), operation="export_data", document=document,
                      output_path="water-nmr.xlsx", format="xlsx")
        validate(export, schema)
        saved = call_mcp_tool(process, "chem_compute_call_tool", dict(request, arguments=export), 8)
        assert saved["result"]["status"] == "exported"
        workbook = load_workbook(project / "water-nmr.xlsx", read_only=True)
        try:
            header, values = workbook["Sticks"].values
            assert values[header.index("shielding_anisotropy_ppm")] == 1
            assert json.loads(values[header.index("native_links")]) == [linked]
        finally:
            workbook.close()
        with source.open("a") as stream:
            stream.write("\n")
        assert run(5)["rows"][0]["reason"] == "spectral_source_revision_mismatch"
        source.write_text(ORCA.replace("0 H 25.2", "1 H 25.2"))
        assignment["source_index"] = 1
        assert run(6)["rows"][0]["reason"] == "native_assignment_atom_mismatch"
        assignment["source_index"] = 2
        assert run(7)["rows"][0] == first
    finally:
        process.terminate()
        process.wait(timeout=10)


ORCA_UV = """Program Version 6.1.1
 | 1> ! B3LYP def2-SVP TDDFT
-----------------------------------------------------------------------------
         ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
-----------------------------------------------------------------------------
  Transition       Energy      Energy   Wavelength     fosc      T2
                    (eV)        (cm-1)     (nm)                  (au**2)
-----------------------------------------------------------------------------
  0-1A -> 1-1A     3.0000      24196.6     413.28    0.123400    0.1000
  0-1A -> 2-1A     4.0000      32262.2     309.96    0.000000    0.0000

 SPIN ORBIT CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
 ****ORCA TERMINATED NORMALLY****
"""


def test_orca_dipole_table_keeps_its_columns_and_ignores_the_soc_title():
    from chem_compute_core.molecular_spectra import transitions

    rows = transitions(ORCA_UV.replace("\n", "\r\n"), False)
    assert [row["f"] for row in rows] == [0.1234, 0.0]
    assert [row["initial_state"] for row in rows] == ["0-1A", "0-1A"]
    assert rows[0]["energy_ev"] == 3.0
    with pytest.raises(ValueError, match="inconsistent_orca_transition_energy_columns"):
        transitions(ORCA_UV.replace("32262.2", "32100.0"), False)
    with pytest.raises(ValueError, match="ambiguous_roots"):
        transitions(ORCA_UV.replace("0-1A -> 2-1A", "1-1A -> 2-1A"), False)
    for reordered in (
        ORCA_UV.replace("Wavelength     fosc", "fosc     Wavelength"),
        ORCA_UV.replace("(eV)        (cm-1)", "(cm-1)        (eV)"),
    ):
        with pytest.raises(ValueError, match="unverified_absorption_columns"):
            transitions(reordered, False)
    legacy = """ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
    State Energy Wavelength fosc
         (cm-1)   (nm)
    1 24196.6 413.28 0.123400
    2 32262.2 309.96 spin forbidden
    """
    assert transitions(legacy, False)[1]["strength_evidence"] == "printed_spin_forbidden"
    triplet = transitions(legacy.replace("spin forbidden", "spin forbidden (mult=3)"), False)[1]
    assert triplet["multiplicity"] == 3 and triplet["f"] == 0
    with pytest.raises(ValueError, match="unverified_orca_transition_row"):
        transitions(legacy.replace("spin forbidden", "missing"), False)


def test_orca_vibration_tables_in_one_energy_step_are_ambiguous():
    from chem_compute_core.molecular_spectra import batch
    from chem_compute_orca.scientific_reader import VERSION, read_scientific

    block = "VIBRATIONAL FREQUENCIES\n1: 101.00 cm**-1\nNORMAL MODES\n"
    text = "! HF def2-SVP\nFINAL SINGLE POINT ENERGY -10\n" + block * 2 + "****ORCA TERMINATED NORMALLY****\n"
    request = dict(sources=[dict(engine="orca", kind="ir", path="mixed.out", method="HF", basis="def2-SVP", fwhm=10)])
    row, = batch(request, lambda _: (text.encode(), "mixed"), {"orca": (VERSION, read_scientific)})["rows"]
    assert row["status"] == "blocked" and row["reason"] == "ambiguous_orca_vibration_blocks"


def test_orca_legacy_spectrum_headers_and_export_through_source_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook

    project = tmp_path / "project"
    project.mkdir()
    # Table layout modeled on the public cclib ORCA 4.2 fixtures.
    body = """|  1> ! rks b3lyp sto-3g numfreq
FINAL SINGLE POINT ENERGY -1
VIBRATIONAL FREQUENCIES
  6: 76.62 cm**-1
  7: 120.35 cm**-1
NORMAL MODES
IR SPECTRUM
-----------

 Mode    freq (cm**-1)   T**2         TX         TY         TZ
-------------------------------------------------------------------
  6: 76.62 0.077434 ( -0.000002 -0.000002 0.278270)
  7: 120.35 0.000000 ( 0 0 0)

RAMAN SPECTRUM
--------------

 Mode    freq (cm**-1)   Activity   Depolarization
-------------------------------------------------------------------
  6:  76.62  0.000000  0.597149
  7: 120.35  2.483069  0.750000

****ORCA TERMINATED NORMALLY****
"""
    source = project / "orca.out"
    source.write_text(body)
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-orca", tool, case="legacy_raman")
    args = request["arguments"]
    args["project_root"] = str(project)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]

        def call(arguments, number):
            validate(arguments, schema)
            return call_mcp_tool(
                process, "chem_compute_call_tool", dict(request, arguments=arguments), number,
            )["result"]

        report = call(args, 4)["result"]
        raman, infrared = report["rows"]
        assert raman["status"] == "available", raman
        assert infrared["reason"] == "orca_ir_reports_transition_moment_squared"
        assert [stick["mode_index"] for stick in raman["sticks"]] == [6, 7]
        assert [stick["activity_angstrom4_dalton"] for stick in raman["sticks"]] == [0, 2.483069]
        assert raman["sticks"][1]["depolarization_ratio"] == 0.75
        assert call(dict(project_root=str(project), operation="export_data", format="xlsx",
                         output_path="raman.xlsx", document=report), 5)["status"] == "exported"
        book = load_workbook(project / "raman.xlsx", read_only=True)
        header, _, row = book["Sticks"].values
        assert row[header.index("activity_angstrom4_dalton")] == 2.483069
        assert row[header.index("depolarization_ratio")] == 0.75
        book.close()
        source.write_text(body.replace("2.483069  0.750000", "2.483069"))
        invalid = call(args, 6)["result"]["rows"][0]
        assert invalid["reason"] == "unverified_orca_raman_row"
        source.write_text(body)
        recovered = call(args, 7)["result"]
        assert recovered["rows"] == report["rows"] and recovered["reused_spectra"] == 1
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_orca_legacy_nmr_separator_allows_blank_lines_but_rejects_partial_sites():
    from chem_compute_core.molecular_spectra import magnetic

    request = dict(kind="nmr", element="C", method="B3LYP", basis="STO-3G",
                   reference_name="TMS", reference_ppm=180, reference_method="B3LYP",
                   reference_basis="STO-3G")
    text = """CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------


 Nucleus  Element    Isotropic     Anisotropy
 -------  -------  ------------   ------------
  0 C 114.054 147.521
  1 C 117.720 132.276

"""
    lines = magnetic(text, request, False)
    assert [line["atom_index"] for line in lines] == [0, 1]
    assert [line["x"] for line in lines] == pytest.approx([65.946, 62.280])
    with pytest.raises(ValueError, match="unverified_orca_shielding_row"):
        magnetic(text.replace("117.720 132.276", "117.720"), request, False)


def test_gaussian_hpmodes_skill_through_source_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate

    path = tmp_path / "minimum.log"
    original = (
        "#p HF/STO-3G Freq=HPModes\n SCF Done: E(RHF) = -74.9659011875\n"
        " Optimization completed.\n -- Stationary point found.\n"
        "       Frequencies ---  2169.8418 4141.3174 4392.4494\n"
        " Frequencies --   2169.8418   4141.3174   4392.4494\n Normal termination of Gaussian 16\n"
    )
    path.write_text(original)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    tool = "gaussian_gate_minimum"
    try:
        initialize_mcp(process)
        assert "gaussian" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "gaussian", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        request = skill_example("chem-gaussian-real-compute-runbook", tool, case="hpmodes")
        request["arguments"]["path"] = str(path)
        validate(request["arguments"], schema)
        gate = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert gate["status"] == "PASS" and gate["parsed"]["frequency_count"] == 3
        path.write_text(original + " SCF Done: E(RHF) = -10.0\n")
        bad = call_mcp_tool(process, "chem_compute_call_tool", request, 5)["result"]
        assert "ambiguous_restart_after_termination" in bad["blockers"]
        path.write_text(original + "--Link1--\n" + original)
        recovered = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert recovered["status"] == "PASS" and recovered["parsed"]["frequency_count"] == 3
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_molecular_skill_spectrum_examples_through_source_stdio(tmp_path):
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook
    from packages.chem_compute_ops.tests.test_molecular_irc import witness

    project = tmp_path / "project"
    project.mkdir()
    gaussian = (
        "#p HF/STO-3G Freq=HPModes\n SCF Done: E(RHF) = -1.0\n"
        "       Frequencies ---  1250.0\n    IR Intensities ---  2.5\n Frequencies -- 1250.0\n"
        " IR Inten -- 2.5\n Normal termination of Gaussian\n"
        "--Link1--\n SCF Done: E(RHF) = -1.2\n Frequencies -- 1500.0\n"
    )
    (project / "run.log").write_text(gaussian, encoding="utf-8")
    (project / "run.out").write_text(ORCA_UV, encoding="utf-8")
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    )
    tool = "visualization_molecular_analysis"
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert "visualization" in servers["servers"]
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {"server": "visualization", "tool": tool, "detail": "full"},
            3,
        )["tools"][0]["inputSchema"]
        hess = skill_example("chem-orca", tool, case="hess_modes")
        hess["arguments"]["project_root"] = str(project)
        validate(hess["arguments"], schema)
        (project / "water.hess").write_text(
            "$act_energy\n0\n$actual_temperature\n0\n$atoms\n3\n"
            "O 15.999 0 0 0\nH 1.008 0 -1.432 -1.2\nH 1.008 0 1.432 -1.2\n"
            "$vibrational_frequencies\n9\n"
            + "".join(f"{n} 0\n" for n in range(6))
            + "6 2.16962d3\n7 4140.94\n8 4392.04\n$ir_spectrum\n9\n"
            + "0 0 0 0 0 0\n" * 6
            + "2169.62 .00143 7.24426 0 0 0\n4140.94 .00876 44.25876 0 0 0\n"
            "4392.04 .00592 29.90640 0 0 0\n$end\n"
        )
        imported = call_mcp_tool(process, "chem_compute_call_tool", hess, 1000)
        data = imported["result"]["document"]["data"]
        assert data["vibfreqs"][6] == 2169.62 and data["vibirs"][6] == 7.24426
        assert data["unverified_hess_scalars"] == {"$actual_temperature": 0, "$act_energy": 0}
        assert "temperature" not in data and "electronic_energy_hartree" not in data
        examples = (("chem-orca", "uv_vis"), ("chem-gaussian-real-compute-runbook", "ir"))
        for number, (skill, case) in enumerate(examples, 4):
            request = skill_example(skill, tool, case=case)
            assert (request["server"], request["tool"]) == ("visualization", tool)
            arguments = request["arguments"]
            assert arguments["operation"] == "spectra_batch"
            arguments["project_root"] = str(project)
            validate(arguments, schema)
            response = call_mcp_tool(process, "chem_compute_call_tool", request, number)
            assert response["handler_executed"]
            document = response["result"]["result"]
            row = document["rows"][0]
            assert row["status"] == "available", row
            if skill == "chem-orca":
                assert row["sticks"][0]["initial_state"] == "0-1A"
                assert row["sticks"][1]["weight"] == 0
                receipt = document
            else:
                assert row["historical_segment"] and row["sticks"][0]["frequency_cm1"] == 1250
                arguments["parameters"]["sources"][0].pop("segment_index")
                response = call_mcp_tool(process, "chem_compute_call_tool", request, 6)
                assert response["result"]["result"]["rows"][0]["status"] == "blocked"
        exported = {
            "project_root": str(project),
            "operation": "export_data",
            "document": receipt,
            "format": "xlsx",
            "output_path": "spectrum.xlsx",
        }
        validate(exported, schema)
        call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(server="visualization", tool=tool, arguments=exported),
            7,
        )
        rows = list(load_workbook(project / "spectrum.xlsx")["Sticks"].values)
        assert rows[1][rows[0].index("initial_state")] == "0-1A"
        poll_sources = []
        for number, (skill, case) in enumerate(examples, 8):
            request = skill_example(skill, tool, case="poll")
            arguments = request["arguments"]
            arguments["project_root"] = str(project)
            validate(arguments, schema)
            sample = arguments["parameters"]["sources"][0]
            if case == "uv_vis":
                complete = witness("orca", "reactant").replace("THE OPTIMIZATION HAS CONVERGED\n", "")
                energy_line = "FINAL SINGLE POINT ENERGY -112.5\n"
                complete = (
                    "Program Version 6.1.1\n With contributions from (in alphabetic order):\n"
                    " Developer : QM/MM\n INPUT FILE\n"
                    + complete.replace(energy_line, "").replace(
                        "VIBRATIONAL FREQUENCIES\n", energy_line + "VIBRATIONAL FREQUENCIES\n",
                    )
                )
                complete = complete.replace(
                    "****ORCA TERMINATED", "Temperature ... 310 K\nPressure ... 1.25 atm\n"
                    "Total Enthalpy ... -112.4 Eh\nTotal enthalpy ... -112.40 Eh\n"
                    "Final Gibbs free energy ... -112.45 Eh\n****ORCA TERMINATED",
                )
            else:
                complete = witness("gaussian", "reactant")
                complete = complete.replace(
                    " Frequencies -- 100 200 300\n Frequencies -- 400\n",
                    "       Frequencies ---  100 200 300 400\n    IR Intensities ---  1 2 3 4\n"
                    " Frequencies -- 100 200 300\n IR Inten -- 1 2 3\n Frequencies -- 400\n IR Inten -- 4\n",
                )
                complete = complete.replace(
                    "Normal termination", "Temperature 310 Kelvin. Pressure 1.25 Atm.\n"
                    "Sum of electronic and thermal Enthalpies= -112.4\n"
                    "Sum of electronic and thermal Free Energies= -112.45\nNormal termination",
                )
            log = project / sample["path"]
            half, end = complete.rsplit("\n", 2)[:2]
            log.write_text(half + "\n", encoding="utf-8")
            blocked = call_mcp_tool(process, "chem_compute_call_tool", request, number * 2)
            assert blocked["result"]["result"]["rows"][0]["status"] == "blocked"
            with log.open("a", encoding="utf-8") as append:
                append.write(end + "\n")
            available = call_mcp_tool(process, "chem_compute_call_tool", request, number * 2 + 1)
            row = available["result"]["result"]["rows"][0]
            assert row["status"] == "available" and row["energy_hartree"] == -112.5
            assert row["io"]["mode"] == "append"
            assert row["io"]["final_review_bytes"] == 0
            assert row["io"]["read_bytes"] == log.stat().st_size
            assert row["io"]["review_passes"] == 1 and row["io"]["progress_chunks"] == 1
            assert row["evidence"]["geometry"]["atom_count"] == 3
            assert row["evidence"]["vibrations"]["frequency_count"] == 4
            if case == "uv_vis":
                assert row["evidence"]["vibrations"]["sample_start_line"] == complete.splitlines().index(energy_line.strip()) + 1
            assert row["evidence"]["thermochemistry"] == {
                "status": "available", "temperature_kelvin": 310, "pressure_atm": 1.25,
                "sum_electronic_thermal_enthalpy_hartree": -112.4,
                "sum_electronic_thermal_gibbs_hartree": -112.45,
            }
            assert "atomnos" not in row["evidence"]["geometry"]
            assert "coordinates_angstrom" not in row["evidence"]["geometry"]
            arguments["parameters"]["detail"] = "full"
            sample["expected_segment_sha256"] = row["reviewed_segment"]["sha256"]
            detail = call_mcp_tool(process, "chem_compute_call_tool", request, number + 100)["result"]["result"]
            assert detail["analysis_id"] == available["result"]["result"]["analysis_id"]
            assert detail["rows"][0]["io"]["read_bytes"] == 0
            assert detail["rows"][0]["evidence"]["geometry"]["coordinates_angstrom"][-1][0] == 1.08
            sample["expected_segment_sha256"] = "f" * 64
            stale = call_mcp_tool(process, "chem_compute_call_tool", request, number + 200)["result"]["result"]["rows"][0]
            assert stale["reason"] == "reviewed_segment_revision_mismatch"
            assert "energy_hartree" not in stale
            sample.pop("expected_segment_sha256")
            poll_sources.append(sample.copy())
            if case == "uv_vis":
                log.write_text(complete.replace("Total enthalpy ... -112.40", "Total enthalpy ... -112.41"))
                conflicting = call_mcp_tool(
                    process, "chem_compute_call_tool", request, 299
                )["result"]["result"]["rows"][0]
                assert conflicting["evidence"]["thermochemistry"]["reason"] == "ambiguous_printed_thermochemistry"
                assert conflicting["energy_hartree"] == -112.5
                scan = """ * RELAXED SURFACE SCAN STEP 1 *
 *
 *   Dihedral ( 11, 10, 3, 4) : 1.80000000D+02 *
FINAL SINGLE POINT ENERGY -1.2D+00
THE OPTIMIZATION HAS CONVERGED
 * RELAXED SURFACE SCAN STEP 2 *
FINAL SINGLE POINT ENERGY -1.1
OPTIMIZATION HAS NOT CONVERGED
****ORCA TERMINATED NORMALLY****
"""
                log.write_text(scan)
                failed = call_mcp_tool(
                    process, "chem_compute_call_tool", request, 298
                )["result"]["result"]["rows"][0]
                assert failed["reason"] == "optimization_or_scan_failed"
                assert failed["progress"]["last_confirmed_scan_point"]["coordinates"] == [{
                    "kind": "dihedral", "printed_atom_indices": [11, 10, 3, 4],
                    "value": 180, "unit": "degree",
                }]
                assert failed["progress"]["last_confirmed_scan_point"]["energy_hartree"] == -1.2
                log.write_text(complete)
            if case == "ir":
                with log.open("a", encoding="utf-8") as append:
                    append.write("--Link1--\n" + witness("gaussian", "forward").rsplit("\n", 2)[0] + "\n")
                pending = call_mcp_tool(process, "chem_compute_call_tool", request, 300)["result"]["result"]["rows"][0]
                assert pending["status"] == "blocked" and "evidence" not in pending
                assert pending["progress"]["irc_forward_point"] == 2
                sample["segment_index"] = 0
                prior = call_mcp_tool(process, "chem_compute_call_tool", request, 301)["result"]["result"]["rows"][0]
                assert prior["reviewed_segment"]["historical"]
                assert prior["evidence"] == detail["rows"][0]["evidence"]
                exported.update(document=detail, output_path="poll.xlsx")
                response = call_mcp_tool(
                    process, "chem_compute_call_tool", dict(request, arguments=exported), 302
                )
                assert response["result"]["status"] == "exported"
                workbook = load_workbook(project / "poll.xlsx", read_only=True)
                outputs = list(workbook["Outputs"].values)
                assert json.loads(outputs[1][outputs[0].index("evidence")])["geometry"]["atom_count"] == 3
                assert list(workbook["Geometry"].values)[-1][:4] == (1, 3, 1, 1.08)
                assert list(workbook["Vibrations"].values)[-1] == (1, 4, None, 400, 4)
                workbook.close()
        arguments["parameters"].update(
            workers=2, sources=[dict(poll_sources[0], read_budget_bytes=0), poll_sources[1]], refresh=True,
        )
        budgeted = call_mcp_tool(process, "chem_compute_call_tool", request, 303)["result"]["result"]["rows"]
        assert budgeted[0]["reason"] == "molecular_read_budget_exhausted"
        assert budgeted[1]["progress"]["irc_forward_point"] == 2
        arguments["parameters"]["sources"][0].pop("read_budget_bytes")
        recovered = call_mcp_tool(process, "chem_compute_call_tool", request, 304)["result"]["result"]["rows"]
        assert recovered[0]["status"] == "available"
        sample = poll_sources[1]
        log = project / sample["path"]
        head = "SCF Done: E(RHF) = -8221.5\n"
        scan = (
            "on scan point 1 out of 2\nOptimization completed.\n"
            "on scan point 2 out of 2\nOptimization completed.\n"
            "Summary of Optimized Potential Surface Scan (add -8221.0 to energies):\n"
            " 1 2\n Eigenvalues -- -0.5 -0.52\n R1 1.0 1.2\n"
            " Alpha occ. eigenvalues -- -0.4 -0.2\n"
        )
        log.write_text(head + scan + "Normal termination of Gaussian\n", encoding="utf-8")
        arguments["parameters"].update(sources=[sample], refresh=False)
        confirmed = call_mcp_tool(process, "chem_compute_call_tool", request, 305)["result"]["result"]
        row = confirmed["rows"][0]
        point = row["progress"]["last_confirmed_scan_point"]
        assert (point["point"], point["coordinates"], point["energy_hartree"]) == (2, {"R1": 1.2}, -8221.52)
        assert row["evidence"]["scan"]["point_count"] == 2
        exported.update(document=confirmed, output_path="scan.xlsx")
        assert call_mcp_tool(
            process, "chem_compute_call_tool", dict(request, arguments=exported), 306
        )["result"]["status"] == "exported"
        book = load_workbook(project / "scan.xlsx", read_only=True)
        assert list(book["Scan points"].values)[-1][-3:] == (-0.52, -8221, -8221.52)
        book.close()
        with log.open("a", encoding="utf-8") as append:
            append.write("--Link1--\n" + head + scan.replace(" 1 2\n", " 1 3\n"))
        partial = call_mcp_tool(process, "chem_compute_call_tool", request, 307)["result"]["result"]["rows"][0]
        assert partial["status"] == "blocked" and "last_confirmed_scan_point" not in partial["progress"]
        with log.open("a", encoding="utf-8") as append:
            append.write("Normal termination of Gaussian\n")
        invalid = call_mcp_tool(process, "chem_compute_call_tool", request, 308)["result"]["result"]["rows"][0]
        assert invalid["reason"] == "incomplete_scan_summary"
        log.write_text(head + scan + "\nOn scan point 1 out of 3\nNormal termination of Gaussian\n")
        invalid = call_mcp_tool(process, "chem_compute_call_tool", request, 309)["result"]["result"]["rows"][0]
        assert invalid["reason"] == "incomplete_scan_summary"
        assert invalid["progress"]["last_confirmed_scan_point"]["point"] == 2
        repeat = scan.replace("Summary of Optimized", "on scan point 2 out of 2\nSummary of Optimized", 1)
        log.write_text(head + repeat + "Normal termination of Gaussian\n")
        unverified = call_mcp_tool(process, "chem_compute_call_tool", request, 310)["result"]["result"]["rows"][0]
        assert unverified["reason"] == "gaussian_relaxed_scan_requires_point_qualification"
        assert "last_confirmed_scan_point" not in unverified["progress"]
        log.write_text(head + scan + "Normal termination of Gaussian\n")
        fixed = call_mcp_tool(process, "chem_compute_call_tool", request, 311)["result"]["result"]["rows"][0]
        assert fixed["progress"]["last_confirmed_scan_point"] == point
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_mixed_output_pages_retry_and_export_through_source_stdio(tmp_path):
    from gzip import compress

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook

    project = tmp_path / "project"
    project.mkdir()
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-gaussian-real-compute-runbook", tool, case="poll_page")
    request["arguments"]["project_root"] = str(project)
    p = request["arguments"]["parameters"]
    p["sources"].append(p["sources"][0].copy())
    (project / "poll.log").write_text("SCF Done: E(RHF) = -2\nNormal termination of Gaussian\n")
    (project / "poll.out").write_text("FINAL SINGLE POINT ENERGY -3\n****ORCA TERMINATED NORMALLY****\n")
    (project / "broken.log").write_bytes(compress(b"SCF Done: E(RHF) = -4\nNormal termination of Gaussian\n"))
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "evidence"))
    prior = {}
    for phase in (0, 1):
        process = start_mcp_server("compute", env_overrides=env)
        try:
            initialize_mcp(process)
            assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
            schema = call_mcp_tool(process, "chem_compute_list_tools", {
                "server": "visualization", "tool": tool, "detail": "full",
            }, 3)["tools"][0]["inputSchema"]

            def call(number, *, process=process, schema=schema):
                validate(request["arguments"], schema)
                return call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]["result"]

            if phase == 0:
                first = call(4)
                assert [row["energy_hartree"] for row in first["rows"]] == [-2, -3]
                assert [row["energy_selection"]["kind"] for row in first["rows"]] == [
                    "scf_reference", "final_electronic",
                ]
                for name, late in (
                    ("poll.log", " Frequencies -- 47\n"),
                    ("poll.out", " E(CCSD(T)) ... -3.5\n"),
                ):
                    path = project / name
                    original = path.read_bytes()
                    with path.open("ab") as writer:
                        writer.write(late.encode())
                    row = next(row for row in call(50)["rows"] if row["path"] == name)
                    assert row["reason"] == "ambiguous_restart_after_termination"
                    assert "energy_hartree" not in row and row["io"]["parsed_bytes"] == len(late)
                    path.write_bytes(original)
                    assert next(row for row in call(51)["rows"] if row["path"] == name)["status"] == "available"
                p["page"]["after"] = first["page"]["next"]
                last = call(5)
                assert last["page"]["next"] is None
                assert [row["status"] for row in last["rows"]] == ["blocked", "available"]
                assert last["rows"][0]["reason"] == "compressed_log_requires_plain_text"
                assert last["rows"][1]["io"]["read_bytes"] == 0
                rows = first["rows"] + last["rows"]
                prior = {row["row_id"]: row["row_revision"] for row in rows}
                assert rows[0]["row_id"] == rows[3]["row_id"]
                assert [row["batch_index"] for row in rows] == list(range(4))
            else:
                repaired = call(4)
                assert repaired["rows"][0]["energy_hartree"] == -4
                assert repaired["rows"][1]["io"]["read_bytes"] == 0
                path = project / "broken.log"
                original = path.read_text()
                path.write_text(original.replace("-4", "-5"))
                p.update(previous_revisions=prior, changed_only=True)
                changed = call(5)
                assert [row["batch_index"] for row in changed["rows"]] == [2]
                row, = changed["rows"]
                assert row["energy_hartree"] == -5
                assert row["io"]["changed_window"] == {
                    "start_byte": 0, "end_byte_exclusive": path.stat().st_size,
                }
                exported = dict(project_root=str(project), operation="export_data", format="xlsx",
                                output_path="changes.xlsx", document=changed)
                validate(exported, schema)
                result = call_mcp_tool(process, "chem_compute_call_tool", dict(request, arguments=exported), 6)
                assert result["result"]["status"] == "exported"
                book = load_workbook(project / "changes.xlsx", read_only=True)
                header, row = book["Outputs"].values
                assert row[header.index("batch_index")] == 2 and row[header.index("changed")] is True
                book.close()
                p["sources"].reverse()
                mismatch = call_mcp_tool(process, "chem_compute_call_tool", request, 7)
                assert "summary_cursor_inventory_mismatch" in str(mismatch)
        finally:
            process.terminate()
            process.wait(timeout=10)
        if phase == 0:
            (project / "broken.log").write_text("SCF Done: E(RHF) = -4\nNormal termination of Gaussian\n")


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_preparation_skill_through_source_stdio(tmp_path, engine):
    import hashlib
    from pathlib import Path

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    project = tmp_path / "project"
    project.mkdir()
    reaction = batch(project, engine)
    path_tool = "visualization_molecular_analysis"
    prepare_tool = "chem_compute_project_prepare"
    collect_tool = "chem_compute_project_collect"
    submit_tool = "chem_compute_project_submit"
    skill = "chem-orca" if engine == "orca" else "chem-gaussian-real-compute-runbook"
    request = skill_example(skill, path_tool, case="irc_prepare")
    args = request["arguments"]
    args["project_root"] = str(project)
    original = (project / "ts.out").read_text()
    settings = args["parameters"]["prepare"]
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        assert "visualization" in servers
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "selections": {
                "visualization": [path_tool],
                "chem-compute": [prepare_tool, collect_tool, submit_tool],
            },
            "detail": "full",
        }, 3)
        schemas = {tool["name"]: tool["inputSchema"] for tool in catalog["tools"]}
        validate(args, schemas[path_tool])

        def run(number):
            return call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]

        (project / "ts.out").write_text(original.replace("-100", "100"))
        assert run(4)["blockers"] == ["irc_seed_requires_one_confirmed_imaginary_frequency"]
        (project / "ts.out").write_text(original)
        result = run(5)["result"]
        assert result["status"] == "inputs_ready" and not result["scientifically_qualified"]
        assert [job["direction"] for job in result["jobs"]] == ["forward", "reverse"]
        original_hash = hashlib.sha256(original.encode()).hexdigest()
        assert result["source"]["sha256"] == original_hash
        texts = [(project / job["input"]["path"]).read_text() for job in result["jobs"]]
        assert all(result["input_origin_marker"] in deck for deck in texts)
        if engine == "orca":
            assert ["Direction forward" in texts[0], "Direction backward" in texts[1]] == [True, True]
            assert all("InitHess calc_numfreq" in deck for deck in texts)
        else:
            assert "IRC=(CalcFC,Forward,MaxPoints=30)" in texts[0] and "%chk=path-forward.chk" in texts[0]
            assert "IRC=(CalcFC,Reverse,MaxPoints=30)" in texts[1] and "%chk=path-reverse.chk" in texts[1]
        assert all(job["input"]["reused"] for job in run(6)["result"]["jobs"])

        resources = {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test", "walltime": "00:01:00"}
        job = result["jobs"][0]
        prepare = {
            "project_root": str(project), "engine": engine, "task_id": job["task_id"],
            "backend": "local", "input_path": job["input"]["path"], "task_family": job["task_family"],
            "resources": resources, "execute": True,
        }
        validate(prepare, schemas[prepare_tool])
        prepared = call_mcp_tool(process, prepare_tool, prepare, 7)
        assert prepared["status"] == "prepared", prepared
        assert prepared["input_identity"][job["input"]["path"]]["sha256"] == job["input"]["sha256"]

        # Local collection binds a simulated output to the sealed task without a scheduler.
        forward = project / "forward.out"
        output_name = Path(job["input"]["path"]).with_suffix(".log" if engine == "gaussian" else ".out").name
        bundle = Path(prepared["preparation_plan"]["local_bundle_dir"])
        (bundle / output_name).write_bytes(forward.read_bytes())
        project_task = {
            "project_root": str(project), "engine": engine, "task_id": job["task_id"],
            "backend": "local", "execute": True,
        }
        collect = {**project_task, "artifact_names": [output_name]}
        validate(collect, schemas[collect_tool])
        collected = call_mcp_tool(process, collect_tool, collect, 8)
        assert collected["status"] == "collected", collected

        settings.update(phase="endpoint", direction="forward")
        args.update(source_path=str((bundle / output_name).relative_to(project)), task_id=job["task_id"])
        endpoint = run(9)["result"]
        assert endpoint["source"]["task_id"] == job["task_id"]
        assert endpoint["source"]["output_origin"] == "local_import"
        assert len(endpoint["jobs"]) == 1 and endpoint["jobs"][0]["task_family"] == "opt_freq"
        deck = (project / endpoint["jobs"][0]["input"]["path"]).read_text()
        assert "Opt Freq" in deck and "H 1.8500000000" in deck
        (bundle / output_name).write_bytes(forward.read_bytes() + b"\n")
        assert run(10)["blockers"] == ["irc_preparation_parent_output_identity_mismatch"]
        (bundle / output_name).write_bytes(forward.read_bytes())
        assert run(11)["result"]["jobs"][0]["input"]["reused"]

        del args["task_id"]
        args.update(source_path="ts.out", output_stem="retry")
        settings.update(phase="paths", directions=["reverse"], expected_sha256=original_hash)
        retry = run(12)["result"]
        assert retry["input_origin_marker"] == result["input_origin_marker"]
        assert [job["task_id"] for job in retry["jobs"]] == ["retry-reverse"]
        settings["expected_sha256"] = "0" * 64
        assert run(13)["blockers"] == ["irc_preparation_source_revision_mismatch"]

        downstream = {"server": "visualization", "tool": path_tool, "arguments": {
            **reaction, "project_root": str(project),
        }}
        rates = call_mcp_tool(process, "chem_compute_call_tool", downstream, 14)["result"]["result"]
        assert rates["status"] == "complete", rates
        assert rates["reactions"][0]["status"] == "complete"
        profile = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "reaction-profile",
            "tool": "reaction_profile_energy_table",
            "arguments": {"nodes": [
                {"label": "reactant", "energy_hartree": -112.46},
                {"label": "ts", "energy_hartree": -112.40},
                {"label": "product", "energy_hartree": -112.47},
            ]},
        }, 15)["result"]
        assert profile["status"] == "ok"
        assert profile["table"][0]["relative_kj_mol"] == pytest.approx(26.255, abs=0.01)
        mixed = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "reaction-profile",
            "tool": "reaction_profile_energy_table",
            "arguments": {"nodes": [
                {"label": "a", "energy_hartree": -1.0, "method": "HF"},
                {"label": "b", "energy_hartree": -0.9, "method": "B3LYP"},
            ]},
        }, 16)["result"]
        assert mixed["status"] == "BLOCK"
        assert "incomparable_reference_data" in mixed["blockers"]

        if engine == "orca":
            convergence = "THE OPTIMIZATION HAS CONVERGED\n"
            frequency_header = "VIBRATIONAL FREQUENCIES\n"
            frequency_route, optimization_route = " Freq\n", " OptTS\n"
        else:
            convergence = "Optimization completed.\nStationary point found.\n"
            frequency_header = " Frequencies --"
            frequency_route, optimization_route = " Freq\n", " Opt=(TS,CalcFC)\n"
        model_end = "def2-SVP\n"
        frequency = original.replace(convergence, "").replace(model_end, "def2-SVP" + frequency_route)
        termination = "FINAL SINGLE POINT ENERGY" if engine == "orca" else "SCF Done:"
        prefix = original.split(frequency_header, 1)[0]
        optimization = prefix.replace(model_end, "def2-SVP" + optimization_route) + termination + original.split(termination, 1)[1]
        (project / "ts-frequency.out").write_text(frequency)
        optimized = project / "ts-optimization.out"
        optimized.write_text(optimization)
        args.update(source_path="ts-frequency.out", output_stem="split")
        settings.update(expected_sha256=hashlib.sha256(frequency.encode()).hexdigest(), optimization={
            "path": optimized.name, "segment_index": 0, "max_rmsd_angstrom": 0.001,
        })
        split = run(17)["result"]
        assert split["source"]["optimization"]["path"] == optimized.name
        assert split["source"]["optimization_frequency_rmsd_angstrom"] == pytest.approx(0.0)
        assert split["input_origin_marker"] != result["input_origin_marker"]
        optimized.write_text(optimization.replace("1.4 0 0", "1.64 0 0"))
        assert run(18)["blockers"] == ["optimization_frequency_geometry_mismatch"]
        optimized.write_text(optimization)
        assert run(19)["result"]["jobs"][0]["input"]["reused"]
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_identity_skill_through_source_stdio(tmp_path, engine):
    import hashlib
    import re

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from packages.chem_compute_ops.tests.test_molecular_irc import witness

    project = tmp_path / "project"
    project.mkdir()
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-gaussian-real-compute-runbook", tool, case="irc_identity")
    args = request["arguments"]
    args.update(engine=engine, project_root=str(project))
    p = args["parameters"]
    for role, source in p["sources"].items():
        raw = witness(engine, role).encode()
        (project / source["path"]).write_bytes(raw)
        source["expected_sha256"] = hashlib.sha256(raw).hexdigest()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        validate(args, schema)

        def run(number):
            return call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]["result"]

        accepted = run(4)
        assert accepted["status"] == "matched" and not accepted["scientifically_qualified"]
        assert accepted["assignment"] == p["expected_assignment"]
        product = p["sources"]["product"]
        product_file = project / product["path"]
        original_product = product_file.read_bytes()
        if engine == "orca":
            ordered = b" C 0 0 0\n O 2.8 0 0\n H 1.85 0 0\n"
            permuted = b" O 2.8 0 0\n H 1.85 0 0\n C 0 0 0\n"
        else:
            ordered = b" 1 6 0 0 0 0\n 2 8 0 2.8 0 0\n 3 1 0 1.85 0 0\n"
            permuted = b" 1 8 0 2.8 0 0\n 2 1 0 1.85 0 0\n 3 6 0 0 0 0\n"
        assert ordered in original_product
        revised_product = original_product.replace(ordered, permuted)
        product_file.write_bytes(revised_product)
        product["expected_sha256"] = hashlib.sha256(revised_product).hexdigest()
        assert run(24)["blockers"] == ["product_atom_map_mismatch"]
        product["atom_map"] = [2, 0, 1]
        mapped = run(25)
        assert mapped["assignment"] == accepted["assignment"]
        assert mapped["records"]["product"]["last_angstrom"] == accepted["records"]["product"]["last_angstrom"]
        product_file.write_bytes(original_product)
        product.update(atom_map=[0, 1, 2], expected_sha256=hashlib.sha256(original_product).hexdigest())
        if engine == "gaussian":
            path = project / p["sources"]["product"]["path"]
            original = path.read_bytes()
            layer = (
                "ONIOM: gridpoint 1 method: low system: model energy: -2.0\n"
                "ONIOM: gridpoint 2 method: high system: model energy: -3.0\n"
                "ONIOM: gridpoint 3 method: low system: real energy: -5.0\n"
                "ONIOM: extrapolated energy = -6.0\n"
            )
            modified = b"#p ONIOM(HF/STO-3G:UFF)\n-----\n" + original.replace(
                b"Normal termination", layer.encode() + b"Normal termination",
            )
            path.write_bytes(modified)
            p["sources"]["product"]["expected_sha256"] = hashlib.sha256(modified).hexdigest()
            blocked = run(23)
            assert blocked["blockers"] == ["irc_energy_scope_mismatch"], blocked
            assert blocked["recovery"][0]["action"] == "verify_shared_energy_scope_and_layer_model"
            path.write_bytes(original)
            p["sources"]["product"]["expected_sha256"] = hashlib.sha256(original).hexdigest()
        p["expected_assignment"] = {"forward": "reactant", "reverse": "product"}
        mismatch = run(5)
        assert mismatch["blockers"] == ["irc_endpoint_assignment_mismatch"]
        assert mismatch["observed_assignment"] == accepted["assignment"]
        assert mismatch["recovery"][0]["action"] == "verify_endpoint_geometries_and_atom_maps"
        p["expected_assignment"] = accepted["assignment"]
        reverse = p["sources"]["reverse"]
        path = project / reverse["path"]
        prior = path.read_bytes()
        path.write_bytes(prior.rsplit(b"\n", 2)[0] + b"\n")
        failed = run(6)
        assert failed["failed_source"]["role"] == "reverse"
        assert "termination" in failed["blockers"][0]
        assert failed["recovery"] == [{
            "action": "check_output_or_prepare_replacement_for_role",
            "roles": ["reverse"], "source": failed["failed_source"],
        }]
        path.write_bytes(prior + b"\n")
        stale = run(7)
        assert stale["blockers"] == ["reverse_source_revision_mismatch"]
        assert stale["failed_source"]["sha256"] != reverse["expected_sha256"]
        path.write_bytes(prior)
        assert run(8) == accepted
        del p["sources"]["reverse"]
        assert run(9)["recovery"] == [{"action": "collect_or_prepare_irc_direction", "roles": ["reverse"]}]
        p["sources"]["reverse"] = reverse
        point = "IRC STEP " if engine == "orca" else "Point Number "
        lines = prior.decode().splitlines(keepends=True)
        starts = [i for i, line in enumerate(lines) if line.startswith(point)]
        step1 = "".join(lines[starts[0] + 1:starts[1]])
        assert len(starts) == 2 and step1.strip()
        # Still prints three geometries in total, but none accompanies point 1.
        damaged = "".join(lines[:starts[0]]) + step1 + lines[starts[0]] + "".join(lines[starts[1]:])
        path.write_text(damaged)
        reverse.pop("expected_sha256")
        assert run(10)["blockers"] == ["reverse_point_geometry_missing"]
        path.write_bytes(prior)
        assert run(11) == accepted
        restarted = prior.replace(b"Number 1", b"Number 51").replace(b"Number 2", b"Number 52")
        if engine == "orca":
            restarted = prior.replace(b"STEP 1", b"STEP 51").replace(b"STEP 2", b"STEP 52")
        path.write_bytes(restarted)
        assert run(21)["blockers"] == ["reverse_incomplete_or_mixed_path"]
        path.write_bytes(prior)
        assert run(22) == accepted
        if engine == "orca":
            same_job = skill_example("chem-orca", tool, case="irc_same_job")
            same_job["arguments"]["project_root"] = str(project)
            validate(same_job["arguments"], schema)
            first = witness("orca", "forward").partition("FINAL SINGLE POINT ENERGY")[0]
            first = first.replace("IRC FORWARD", "* FORWARD IRC *")
            second = prior.decode().split("IRC REVERSE", 1)[1]
            combined = project / "both.out"
            joined = first + "* BACKWARD IRC *" + second
            combined.write_text(joined.replace("IRC HAS CONVERGED\nFINAL", "FINAL"))
            blocked = call_mcp_tool(process, "chem_compute_call_tool", same_job, 31)["result"]["result"]
            assert blocked["blockers"] == ["reverse_incomplete_or_mixed_path"], blocked
            assert blocked["recovery"][0]["roles"] == ["reverse"]
            combined.write_text(joined)
            recovered = call_mcp_tool(process, "chem_compute_call_tool", same_job, 32)["result"]["result"]
            assert recovered["assignment"] == accepted["assignment"]
            for direction in ("forward", "reverse"):
                assert recovered["records"][direction]["path_direction"] == direction
        if engine == "gaussian":
            forward = p["sources"]["forward"]
            full_forward = (project / forward["path"]).read_text()
            first_path = full_forward.split("SCF Done:", 1)[0]
            combined = project / "combined.log"
            combined.write_text(first_path + prior.decode())
            for source in (forward, reverse):
                source.update(path=combined.name, segment_index=0)
                source.pop("expected_sha256", None)
            selected = run(12)
            assert selected["status"] == "matched", selected
            assert selected["assignment"] == accepted["assignment"]
            assert {selected["records"][d]["path_direction"] for d in ("forward", "reverse")} == {
                "forward", "reverse",
            }
            combined.write_text(first_path + prior.decode().replace("Reaction path calculation complete.", ""))
            assert run(13)["status"] == "blocked"
            combined.write_text(first_path + prior.decode())
            assert run(14) == selected

            def progress_path(legacy, direction, path_number):
                mark = rf"Point Number \d+ in {direction} path direction\.\n"
                sections = re.split(mark, legacy.split("Reaction path calculation complete.")[0])
                progress = "".join(
                    section + f"Point Number: {i}  Path Number: {path_number}\n"
                    for i, section in enumerate(sections)
                )
                return progress + f"Calculation of {direction} path complete.\n"

            forward_progress = progress_path(first_path, "FORWARD", 1)
            reverse_progress = progress_path(
                prior.decode().removeprefix("Charge = 0 Multiplicity = 2\n"), "REVERSE", 2,
            )
            ending = "SCF Done:" + prior.decode().split("SCF Done:", 1)[1]
            numbered = forward_progress + reverse_progress + ending
            combined.write_text(numbered)
            selected = run(15)
            assert selected["status"] == "matched", selected
            assert selected["assignment"] == accepted["assignment"]
            for role in ("forward", "reverse"):
                record = selected["records"][role]
                assert record["path_direction"] == role
                assert record["points"] == [1, 2]
                assert record["frame_count"] == 3
                for field in ("first_angstrom", "last_angstrom"):
                    assert record[field] == accepted["records"][role][field]
            combined.write_text(numbered.replace("Calculation of REVERSE path complete.\n", ""))
            assert run(16)["blockers"] == ["forward_incomplete_or_mixed_path"]
            _, reverse_without_origin = reverse_progress.split("Point Number: 0", 1)
            combined.write_text(forward_progress + "Point Number: 0" + reverse_without_origin + ending)
            assert run(17)["blockers"] == ["reverse_point_geometry_missing"]
            combined.write_text(numbered)
            assert run(18) == selected
            late_completion = "Calculation of REVERSE path complete.\n"
            combined.write_text(numbered.replace(late_completion, "") + late_completion)
            assert run(19)["blockers"] == ["forward_gaussian_termination_invalid"]
            combined.write_text(numbered)
            assert run(20) == selected
        else:
            path.write_bytes(prior.replace(b"IRC STEP ", b"IRC POINT "))
            changed = run(12)
            assert changed["status"] == "matched", changed
            assert changed["assignment"] == accepted["assignment"]
            assert changed["records"]["reverse"]["points"] == [1, 2]
            late_completion = b"IRC HAS CONVERGED\n"
            path.write_bytes(prior.replace(late_completion, b"") + late_completion)
            assert run(13)["blockers"] == ["reverse_orca_termination_or_layer_invalid"]
            path.write_bytes(prior)
            assert run(14) == accepted
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_gaussian_qst_skill_through_source_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate

    project = tmp_path / "project"
    project.mkdir()
    tool = "gaussian_render_qst3"
    arguments = skill_example("chem-gaussian-real-compute-runbook", tool, case="mapped_cartesian")
    output = project / "qst3.gjf"
    arguments["output_path"] = str(output)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "gaussian" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "gaussian", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        invalid = {**arguments, "route": "#p HF/STO-3G Opt=(QST3,TS)"}
        for number, payload in enumerate((invalid, arguments), 4):
            validate(payload, schema)
            reply = call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "gaussian", "tool": tool, "arguments": payload,
            }, number)
            if number == 4:
                assert "qst_route_requires_matching_cartesian_optimization" in str(reply)
                assert not output.exists()
            else:
                assert reply["handler_executed"] and output.is_file(), reply
        text = output.read_text()
        assert text.count("\n0 2\n") == 3
        assert "C 0.0 0.0 0.0\nO 2.8 0.0 0.0\nH 1.85 0.0 0.0" in text
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_correlated_evidence_skill_through_source_stdio(tmp_path):
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook
    from packages.chem_compute_ops.tests.test_molecular_summaries import OUT

    project = tmp_path / "project"
    project.mkdir()
    triples = project / "triples.out"
    triples.write_text(OUT)
    casscf = project / "casscf.out"
    cas_log = """Program Version 6.1.0
|  1> ! def2-SVP
|  2> %casscf
|  3>  nel 2
|  4>  norb 2
|  5>  mult 1
|  6>  nroots 1
|  7> end
 E(CAS)= -1.20 Eh DE= 0.10
 ---- THE CAS-SCF ENERGY HAS CONVERGED ----
 ---- DOING ONE FINAL ITERATION FOR PRINTING ----
 N(occ)= 1.87500 0.12500
 CASSCF RESULTS
 CAS-SCF STATES FOR BLOCK 0 MULT= 1 NROOTS= 1
 ROOT 0: E= -1.23400000 Eh
 FINAL SINGLE POINT ENERGY -1.234
 ****ORCA TERMINATED NORMALLY****
"""
    casscf.write_text(cas_log)
    tool = "visualization_molecular_analysis"
    audit = "gaussian_audit_route"
    request = skill_example("chem-orca", tool, case="correlated_totals")
    args = request["arguments"]
    args["project_root"] = str(project)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        discovered = call_mcp_tool(process, "chem_compute_list_servers", {}, 2)
        assert {"visualization", "gaussian"} <= set(discovered["servers"])
        contracts = call_mcp_tool(process, "chem_compute_list_tools", {
            "selections": {"visualization": [tool], "gaussian": [audit]}, "detail": "full",
        }, 3)["tools"]
        schemas = {row["canonical_name"]: row["inputSchema"] for row in contracts}
        validate(args, schemas[tool])

        def read(number):
            return call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]["result"]

        first = read(4)
        assert [row["energy_hartree"] for row in first["rows"]] == [-1.076, -1.234]
        cas = first["rows"][1]["printed_electronic"]["energy_evidence"]
        assert cas["active_space"]["electrons"] == cas["active_space"]["orbitals"] == 2
        assert (cas["root"]["root"], cas["root"]["multiplicity"]) == (0, 1)
        assert first["rows"][1]["printed_electronic"]["multireference"]["active_occupations"]["occupations_e"] == [
            1.875, 0.125,
        ]
        assert first["rows"][1]["printed_electronic"]["multireference"]["root_inventory"] == {
            "status": "matched", "blocks": [{"block": 0, "multiplicity": 1, "root_count": 1}],
        }
        exported = {
            "project_root": str(project), "operation": "export_data",
            "document": first, "output_path": "correlated.xlsx", "format": "xlsx",
        }
        validate(exported, schemas[tool])
        receipt = call_mcp_tool(process, "chem_compute_call_tool", dict(request, arguments=exported), 8)
        assert receipt["result"]["status"] == "exported"
        book = load_workbook(project / "correlated.xlsx", read_only=True)
        header, triples_row, _ = book["Outputs"].values
        assert json.loads(triples_row[header.index("correlated_energy_evidence")])["label"] == "E(CCSD(T))"
        book.close()
        triples.write_text(OUT.replace("E(CCSD(T))", "E(CCSD)"))
        casscf.write_text(cas_log.replace("NROOTS= 1", "NROOTS= 2"))
        broken = read(5)
        assert [row["reason"] for row in broken["rows"]] == [
            "orca_correlated_energy_evidence_missing", "orca_single_root_casscf_evidence_required",
        ]
        root = " ROOT 0: E= -1.23400000 Eh\n"
        casscf.write_text(cas_log.replace(root, "") + root)
        assert read(9)["rows"][1]["reason"] == "orca_single_root_casscf_evidence_required"
        triples.write_text(OUT.replace("! DLPNO-CCSD(T) def2-TZVP", "! HF def2-TZVP # DLPNO-CCSD(T)"))
        assert read(10)["rows"][0]["reason"] == "orca_method_not_confirmed"
        triples.write_text(OUT)
        casscf.write_text(cas_log.replace("0.12500", "0.02500"))
        assert read(12)["rows"][1]["reason"] == "orca_casscf_active_occupation_mismatch"
        casscf.write_text(cas_log)
        assert read(6)["analysis_id"] == first["analysis_id"]
        route_args = skill_example("chem-gaussian-real-compute-runbook", audit, case="casscf_active_space")
        validate(route_args, schemas[audit])
        result = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "gaussian", "tool": audit, "arguments": route_args,
        }, 7)["result"]["electronic_model_request"]
        assert result == {"methods": ["CASSCF"], "active_spaces": [{"electrons": 2, "orbitals": 2}]}
        audit_g4 = skill_example("chem-gaussian-real-compute-runbook", audit, case="g4_composite")
        validate(audit_g4, schemas[audit])
        g4 = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "gaussian", "tool": audit, "arguments": audit_g4,
        }, 11)["result"]["electronic_model_request"]
        assert g4 == {"methods": ["G4"], "active_spaces": []}
        g4_total = skill_example("chem-gaussian-real-compute-runbook", tool, case="g4_total")
        g4_total["arguments"]["project_root"] = str(project)
        validate(g4_total["arguments"], schemas[tool])
        composite = project / "composite.log"
        g4_log = (
            "#p G4 SP\n-----\n Temperature= 298.150000 Pressure= 1.000000\n"
            " G4(0 K)= -1878.384375 G4 Energy= -1878.378656\n"
            " G4 Enthalpy= -1878.377712 G4 Free Energy= -1878.413067\n"
            " Normal termination of Gaussian\n--Link1--\n#p HF/STO-3G SP\n Error termination\n"
        )
        composite.write_text(g4_log)

        def composite_row(number):
            receipt = call_mcp_tool(process, "chem_compute_call_tool", g4_total, number)
            return receipt["result"]["result"]["rows"][0]

        row = composite_row(13)
        assert row["energy_hartree"] == -1878.384375
        assert row["energy_selection"]["kind"] == "composite_0k_with_zpve"
        printed = row["printed_electronic"]["composite_totals"]["G4"]
        assert printed["gibbs_hartree"] == -1878.413067 and printed["temperature_kelvin"] == 298.15
        composite.write_text(g4_log.replace(" G4 Enthalpy", " Temperature= 350 Pressure= 1\n G4 Enthalpy"))
        assert "gibbs_hartree" not in composite_row(16)["printed_electronic"]["composite_totals"]["G4"]
        composite.write_text(g4_log.replace("#p G4 SP", "#p HF/STO-3G SP", 1))
        assert composite_row(14)["reason"] == "gaussian_method_not_confirmed"
        composite.write_text(g4_log)
        assert composite_row(15)["energy_hartree"] == row["energy_hartree"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_xtb_only_skill_previews_without_crest_through_source_stdio(tmp_path):
    import hashlib
    import json
    import sys
    from pathlib import Path

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate

    project = tmp_path / "project"
    project.mkdir()
    xyz = project / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0 0 .95\nH .93 0 -.22\n")
    executable = Path(sys.executable)
    with executable.open("rb") as stream:
        executable_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    handoff = tmp_path / "native.json"
    handoff.write_text(json.dumps({"native_tools": [{
        "name": "xtb", "launcher": str(executable), "binary_path": str(executable),
        "binary_sha256": executable_sha256, "version": "fixture",
    }]}))
    config = tmp_path / "local-models.json"
    config.write_text(json.dumps({"handoff_path": str(handoff)}))
    tool = "gaussian_prepare_conformers"
    args = skill_example("chem-gaussian-real-compute-runbook", tool, case="xtb_only_preview")
    target = project / "preview"
    args.update(structure=str(xyz), project_root=str(project), workdir=str(target))
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_LOCAL_MODELS_CONFIG": str(config),
    })
    try:
        initialize_mcp(process)
        assert "gaussian" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "gaussian", "tool": tool, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        for number, request in enumerate(({**args, "multiplicity": 2}, args), 4):
            validate(request, schema)
            result = call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "gaussian", "tool": tool, "arguments": request,
            }, number)["result"]
            if number == 4:
                assert result["blockers"] == ["charge_multiplicity_electron_parity_mismatch"]
            else:
                assert result["status"] == "preview"
                assert not result["execution_performed"]
                assert len(result["commands"]) == 1 and "--molden" in result["commands"][0]
                assert result["input_sha256"] == hashlib.sha256(xyz.read_bytes()).hexdigest()
            assert not target.exists()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_weighted_spectrum_skill_through_source_stdio(tmp_path):
    import copy
    import hashlib
    import json
    import math

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Boltzmann, physical_constants

    project = tmp_path / "project"
    project.mkdir()
    thermal = batch(project, "gaussian")
    for name, intensity in (("reactant.out", 5), ("second.out", 9)):
        path = project / name
        path.write_text(path.read_text().replace(
            " Frequencies -- 100 200 300\n", f" Frequencies -- 100 200 300\n IR Inten -- {intensity} 0 0\n"
        ).replace(" Frequencies -- 400\n", " Frequencies -- 400\n IR Inten -- 0\n"))
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-gaussian-real-compute-runbook", tool, case="ensemble_ir")
    temperature_request = skill_example("chem-gaussian-real-compute-runbook", tool, case="temperature_ir")
    arguments = request["arguments"]
    arguments["project_root"] = str(project)
    environments = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "evidence"))
    for phase in ("cold", "warm"):
        process = start_mcp_server("compute", env_overrides=environments)
        try:
            initialize_mcp(process)
            assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
            schema = call_mcp_tool(process, "chem_compute_list_tools", {
                "server": "visualization", "tool": tool, "detail": "full",
            }, 3)["tools"][0]["inputSchema"]

            def call(args, number, *, process=process, schema=schema):
                validate(args, schema)
                return call_mcp_tool(process, "chem_compute_call_tool", {**request, "arguments": args}, number)["result"]

            if phase == "cold":
                call({**thermal, "project_root": str(project), "output_path": "thermal.json"}, 4)
                arguments["parameters"]["weighted"][0]["reaction_sha256"] = hashlib.sha256(
                    (project / "thermal.json").read_bytes()
                ).hexdigest()
            report = call(arguments, 5)["result"]
            assert report["reused_spectra"] == (2 if phase == "warm" else 0)
            weighted = report["weighted"][0]
            assert weighted["status"] == "available", weighted
            assert [member["weight"] for member in weighted["members"]] == pytest.approx([0.25, 0.75])
            assert "points" not in report["rows"][0]
            if phase == "warm":
                exported = call(dict(project_root=str(project), operation="export_data", format="xlsx",
                                     output_path="weighted.xlsx", document=report), 6)
                assert exported["status"] == "exported"
                book = load_workbook(project / "weighted.xlsx", read_only=True)
                x, y = weighted["points"][13].values()
                assert list(book["Weighted curves"].values)[14] == pytest.approx((0, x, y))
                book.close()
                path = project / "second.out"
                raw = path.read_text()
                path.write_text(raw.replace("9 0 0", "8 0 0"))
                stale = call(arguments, 7)["result"]
                assert stale["reused_spectra"] == 1
                assert stale["weighted"][0]["reason"] == "spectral_case_does_not_match_conformer_output"
                path.write_text(raw)
                assert call(arguments, 8)["result"]["analysis_id"] == report["analysis_id"]
                binding = arguments["parameters"]["weighted"][0]
                good_binding = binding.copy()
                original_report = json.loads((project / binding["reaction_path"]).read_bytes())
                for conf in original_report["conformers"][:2]:
                    conf["weight"] = 0.5
                forged = project / "tampered-populations.json"
                forged.write_text(json.dumps(original_report))
                binding.update(reaction_path=forged.name, reaction_sha256=hashlib.sha256(forged.read_bytes()).hexdigest())
                assert call(arguments, 26)["result"]["weighted"][0]["reason"] == "spectral_temperature_population_mismatch"
                binding.update(good_binding)
                cache = list((tmp_path / "evidence").rglob("molecular-spectra/*/*.json"))
                assert len(cache) == 3
                for entry in cache:
                    entry.write_text("{broken")
                rebuilt = call(arguments, 9)["result"]
                assert rebuilt["reused_spectra"] == 0
                assert rebuilt["analysis_id"] == report["analysis_id"]

                ambient = copy.deepcopy(thermal["parameters"])
                ambient["species"].pop("ts")
                ambient["reactions"][0].pop("ts")
                for conformers in ambient["species"].values():
                    for conf in conformers["conformers"]:
                        original = project / conf["path"]
                        original.write_text(original.read_text().replace(
                            "Normal termination", " AtmWgt= 12.000000 15.994915 1.007825\n"
                            "Sum of electronic and thermal Enthalpies= -112.42\nNormal termination"
                        ))
                other = copy.deepcopy(ambient)
                other["temperature_k"] = 350
                for conformers in other["species"].values():
                    for conf in conformers["conformers"]:
                        original = project / conf["path"]
                        conf["path"] = "warm-" + original.name
                        modified = original.read_text().replace("298.15", "350.00")
                        if original.name == "second.out":
                            modified = modified.replace("-112.46", "-112.459")
                        (project / conf["path"]).write_text(modified)
                cases = [dict(id="ambient", engine="gaussian", parameters=ambient),
                         dict(id="warm", engine="gaussian", parameters=other),
                         dict(id="replica", engine="gaussian", parameters=ambient)]
                cycle_args = dict(project_root=str(project), operation="reaction_free_energies",
                                  parameters={"cases": cases}, output_path="temperatures.json")
                receipt = call(cycle_args, 10)
                cycles = call({key: value for key, value in cycle_args.items() if key != "output_path"}, 15)["result"]
                assert cycles["parsed_sources"] == 6
                assert receipt["reused_sources"] == 0 and cycles["reused_sources"] == 6
                concurrent = call({**cycle_args, "parameters": {"cases": cases, "workers": 2},
                                   "output_path": "parallel-temperatures.json"}, 25)
                assert concurrent["sha256"] == receipt["sha256"] and concurrent["reused_sources"] == 6
                low, high, replica = cycles["runs"]
                assert low["ensembles"] == replica["ensembles"]
                assert high["ensembles"]["reactant"]["h_hartree"] == pytest.approx(-112.42)
                assert high["ensembles"]["reactant"]["s_j_mol_k"] != low["ensembles"]["reactant"]["s_j_mol_k"]
                temp = temperature_request["arguments"]
                temp["project_root"] = str(project)
                binding = temp["parameters"]["weighted"][0]
                binding["reaction_sha256"] = receipt["sha256"]
                weighted_report = call(temp, 11)["result"]
                selected = weighted_report["weighted"][0]
                assert selected["status"] == "available", selected
                assert selected["temperature_k"] == 350
                ratio = 3 * math.exp(-0.001 * physical_constants["Hartree energy"][0] / (Boltzmann * 350))
                assert selected["members"][1]["weight"] == pytest.approx(ratio / (1 + ratio))
                cache = sorted((tmp_path / "evidence").rglob("molecular-thermochemistry/*/*.json"))
                assert len(cache) == 6
                changed = project / "warm-second.out"
                before = changed.read_text()
                changed.write_text(before.replace("-112.459", "-112.458"))
                revised = call({**cycle_args, "output_path": "single-change.json"}, 21)
                assert revised["reused_sources"] == 5
                binding.update(reaction_path="single-change.json", reaction_sha256=revised["sha256"])
                updated_spectrum = call(temp, 22)["result"]
                assert updated_spectrum["reused_spectra"] == 2
                ratio = 3 * math.exp(-0.002 * physical_constants["Hartree energy"][0] / (Boltzmann * 350))
                assert updated_spectrum["weighted"][0]["members"][1]["weight"] == pytest.approx(ratio / (1 + ratio))
                exported = call(dict(project_root=str(project), operation="export_data", format="xlsx",
                                     output_path="weighted-350.xlsx", document=updated_spectrum), 23)
                assert exported["status"] == "exported"
                book = load_workbook(project / "weighted-350.xlsx", read_only=True)
                x, y = updated_spectrum["weighted"][0]["points"][13].values()
                assert list(book["Weighted curves"].values)[14] == pytest.approx((0, x, y))
                book.close()
                changed.write_text(before)
                binding.update(reaction_path="temperatures.json", reaction_sha256=receipt["sha256"])
                cache[0].write_text("{broken")
                rebuilt = call({**cycle_args, "output_path": "rebuilt-temperatures.json"}, 24)
                assert rebuilt["reused_sources"] == 5 and rebuilt["sha256"] == receipt["sha256"]
                binding["case_id"] = "ambient"
                assert call(temp, 12)["result"]["reused_spectra"] == 2
                other["species"]["reactant"]["conformers"][1]["degeneracy"] = 2
                revised = call({**cycle_args, "output_path": "changed-temperatures.json"}, 13)
                binding.update(case_id="warm", reaction_path="changed-temperatures.json", reaction_sha256=revised["sha256"])
                blocked = call(temp, 14)["result"]["weighted"][0]
                assert blocked["reason"] == "spectral_temperature_conformer_inventory_mismatch"
                other["species"]["reactant"]["conformers"][1]["degeneracy"] = 3
                changed = project / "warm-second.out"
                before = changed.read_text()
                changed.write_text(before.replace("1.007825", "2.014102"))
                revised = call({**cycle_args, "output_path": "isotope-temperatures.json"}, 16)
                binding.update(reaction_path="isotope-temperatures.json", reaction_sha256=revised["sha256"])
                assert call(temp, 17)["result"]["weighted"][0]["reason"] == blocked["reason"]
                changed.write_text(before)
                missing = other["species"]["reactant"]["conformers"].pop()
                revised = call({**cycle_args, "output_path": "missing-temperatures.json"}, 19)
                binding.update(reaction_path="missing-temperatures.json", reaction_sha256=revised["sha256"])
                assert call(temp, 20)["result"]["weighted"][0]["reason"] == blocked["reason"]
                other["species"]["reactant"]["conformers"].append(missing)
                binding.update(reaction_path="temperatures.json", reaction_sha256=receipt["sha256"])
                restored = call(temp, 18)["result"]
                assert restored["analysis_id"] == weighted_report["analysis_id"]
        finally:
            process.terminate()
            process.wait(timeout=10)


def test_five_spectra_skill_checks_source_and_reuses_projections(tmp_path):
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook

    project = tmp_path / "project"
    project.mkdir()
    (project / "vib.log").write_text(
        "#p B3LYP/def2-SVP Freq=Raman\n Frequencies -- 1000 1200\n IR Inten -- 5 7\n"
        " Raman Activ -- 8 9\n Normal termination of Gaussian\n"
    )
    (project / "visible.out").write_text(ORCA_UV)
    (project / "magnetic.log").write_text(GAUSS)
    magnetic_out = project / "magnetic.out"
    magnetic_text = ORCA.replace(" CHEMICAL SHIELDING SUMMARY", ORCA_HFC + " CHEMICAL SHIELDING SUMMARY")
    magnetic_out.write_text(magnetic_text)
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-gaussian-real-compute-runbook", tool, case="five_spectra")
    args = request["arguments"]
    args["project_root"] = str(project)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "evidence"))
    for reused in (0, 5):
        process = start_mcp_server("compute", env_overrides=env)
        try:
            initialize_mcp(process)
            assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
            schema = call_mcp_tool(process, "chem_compute_list_tools", {
                "server": "visualization", "tool": tool, "detail": "full",
            }, 3)["tools"][0]["inputSchema"]
            validate(args, schema)

            def run(number, arguments=args, *, process=process):
                return call_mcp_tool(process, "chem_compute_call_tool", dict(request, arguments=arguments), number)["result"]

            report = run(4)["result"]
            assert report["reused_spectra"] == reused
            assert report["parsed_segments"] == 4
            assert [row["status"] for row in report["rows"]] == ["available"] * 5, report["rows"]
            assert [row["x_unit"] for row in report["rows"]] == ["cm^-1", "cm^-1", "eV", "ppm", "mT"]
            if reused:
                hfc = report["rows"][-1]["sticks"][0]["hyperfine_couplings"]
                assert hfc[0]["unit"] == "MHz" and hfc[0]["value"] == -66.4879
                export = dict(project_root=str(project), operation="export_data", format="xlsx",
                              output_path="five.xlsx", document=report)
                validate(export, schema)
                assert run(5, export)["status"] == "exported"
                book = load_workbook(project / "five.xlsx", read_only=True)
                header, *rows = book["Spectra"].values
                assert [row[header.index("x_unit")] for row in rows] == ["cm^-1", "cm^-1", "eV", "ppm", "mT"]
                header, *sticks = book["Sticks"].values
                assert len(sticks) == sum(len(row["sticks"]) for row in report["rows"])
                for values in sticks:
                    row = dict(zip(header, values, strict=True))
                    stick = report["rows"][row["case"]]["sticks"][row["index"]]
                    if "hyperfine_couplings" in stick:
                        assert json.loads(row["hyperfine_couplings"]) == hfc
                    for key in ("weight", "x", "frequency_cm1", "energy_ev", "printed_wavenumber_cm1", "shielding_ppm", "g_iso"):
                        if stick.get(key) is not None:
                            assert row[key] == pytest.approx(stick[key])
                absorption = [row for row in sticks if row[0] == 2]
                assert all(row[header.index("printed_wavenumber_cm1")] for row in absorption)
                book.close()
                magnetic = project / "magnetic.log"
                before = magnetic.read_text()
                magnetic.write_text(before.replace("Eigenvalues: 24.2 25.2 26.2", "Eigenvalues: 24.2 25.2 27.2"))
                partial = run(6)["result"]
                assert partial["reused_spectra"] == 4
                assert partial["rows"][3]["reason"] == "shielding_trace_mismatch"
                magnetic.write_text(before)
                assert run(7)["result"]["analysis_id"] == report["analysis_id"]
                with magnetic.open("a") as stream:
                    stream.write(" 2 H Isotropic = 23.0 Anisotropy = 0.2\n")
                orca = project / "visible.out"
                original = orca.read_text()
                with orca.open("a") as stream:
                    stream.write("FINAL SINGLE POINT ENERGY -5\n")
                mixed = run(8)["result"]["rows"]
                assert mixed[2]["reason"] == "orca_spectral_data_after_termination"
                assert mixed[3]["reason"] == "gaussian_spectral_data_after_termination"
                magnetic.write_text(before)
                orca.write_text(original)
                assert run(9)["result"]["analysis_id"] == report["analysis_id"]
        finally:
            process.terminate()
            process.wait(timeout=10)


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_molecular_cycle_handoff_from_printed_enthalpies(tmp_path, engine):
    import copy
    import hashlib
    import math

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate
    from openpyxl import load_workbook
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Avogadro, Boltzmann, Planck, R, physical_constants

    project = tmp_path / "project"
    project.mkdir()
    parameters = batch(project, engine)["parameters"]
    parameters["reactions"].append(dict(label="reverse", reactants={"product": 1}, products={"reactant": 1}))
    parameters["include_enthalpy_evidence"] = True
    for name, enthalpy in (("reactant", -112.43), ("second", -112.42), ("product", -112.41), ("ts", -112.38)):
        path = project / f"{name}.out"
        correction = enthalpy + 112.5
        marker, line = (
            ("Normal termination", f"Thermal correction to Enthalpy= {correction:.6f}\n"
             f"Sum of electronic and thermal Enthalpies= {enthalpy}\n")
            if engine == "gaussian"
            else ("****ORCA TERMINATED", "Electronic energy ... -112.5 Eh\n"
                  f"Total thermal energy {enthalpy - 0.001:.8f} Eh\n"
                  "Thermal Enthalpy correction ... 0.00100000 Eh\n"
                  f"Total Enthalpy ... {enthalpy} Eh\n")
        )
        path.write_text(path.read_text().replace(marker, line + marker))

    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    campaign = "chem_compute_campaign_plan_followups"
    tool = "visualization_molecular_analysis"
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        definitions = call_mcp_tool(process, "chem_compute_list_tools", {
            "detail": "full", "selections": {"visualization": [tool], "chem-compute": [campaign]},
        }, 3)["tools"]
        schemas = {item["canonical_name"]: item["inputSchema"] for item in definitions}
        request = skill_example("chem-gaussian-real-compute-runbook", tool, case="thermal_reference")
        args = request["arguments"]
        args["project_root"] = str(project)
        case = args["parameters"]["cases"][0]
        case.update(engine=engine, cycles=[dict(terms={"transfer": 1, "reverse": 1})])
        case["parameters"].update(
            species=parameters["species"], reactions=parameters["reactions"],
        )
        parameters = case["parameters"]
        validate(args, schemas[tool])

        def cycle(number):
            return call_mcp_tool(process, "chem_compute_call_tool",
                                 dict(server="visualization", tool=tool, arguments=args), number)["result"]["result"]

        report = cycle(4)
        run = report["runs"][0]
        assert run["status"] == "complete", run["conformers"]
        assert run["closures"][0]["residual_kj_mol"] == pytest.approx(0)
        assert run["closures"][0]["residual_h_kj_mol"] == pytest.approx(0)
        assert run["closures"][0]["residual_s_j_mol_k"] == pytest.approx(0)
        assert run["enthalpy_evidence_status"] == "complete"
        assert run["conformers"][0]["printed_enthalpy_correction_hartree"] == pytest.approx(0.07)
        handoff = dict(molecular=report, case_id="ambient", time_s=0.25,
                       initial=dict(reactant=1, product=0), enthalpy_evidence=run["enthalpy_evidence"])
        args_bridge = dict(task=dict(task_id="cycle", task_family="microkinetics", gate_status="PASS", handoff=handoff))
        validate(args_bridge, schemas[campaign])
        reply = call_mcp_tool(process, campaign, args_bridge, 5)
        assert reply["status"] == "ok", reply
        followup = reply["required_followups"][0]
        factor = physical_constants["Hartree energy"][0] * Avogadro / 1000
        h = 0.25 * -112.43 + 0.75 * -112.42
        rates, = followup["rates"]
        assert rates["reaction_enthalpy_kj_mol"] == pytest.approx((-112.41 - h) * factor)
        assert rates["forward_activation_enthalpy_kj_mol"] == pytest.approx((-112.38 - h) * factor)
        assert rates["reverse_activation_enthalpy_kj_mol"] == pytest.approx(0.03 * factor)
        assert followup["cycle"]["enthalpy_closure_residuals_kj_mol"] == pytest.approx([0])
        for prefix in ("forward", "reverse"):
            barrier = run["reactions"][0][prefix + "_barrier_kj_mol"]
            t = parameters["temperature_k"]
            assert rates[prefix + "_s_inv"] == pytest.approx(
                Boltzmann * t / Planck * math.exp(-barrier * 1000 / (R * t))
            )
        assert rates["forward_s_inv"] / rates["reverse_s_inv"] == pytest.approx(
            math.exp(-run["reactions"][0]["delta_g_kj_mol"] * 1000 / (R * t))
        )
        export = dict(project_root=str(project), operation="export_data", format="xlsx",
                      output_path="rates.xlsx", document=followup)
        validate(export, schemas[tool])
        saved = call_mcp_tool(process, "chem_compute_call_tool",
                              dict(server="visualization", tool=tool, arguments=export), 11)
        assert saved["result"]["status"] == "exported"
        book = load_workbook(project / "rates.xlsx", read_only=True)
        header, values = book["Rates"].values
        assert values[header.index("forward_s_inv")] == pytest.approx(rates["forward_s_inv"])
        assert values[header.index("reverse_activation_enthalpy_kj_mol")] == pytest.approx(
            rates["reverse_activation_enthalpy_kj_mol"]
        )
        header, values = book["Rate conditions"].values
        assert values[header.index("case_id")] == "ambient"
        assert values[header.index("temperature_k")] == parameters["temperature_k"]
        assert values[header.index("cycle_analysis_id")] == report["analysis_id"]
        book.close()

        for number, (name, old, new) in enumerate((
            ("second.out", "TERMINATED NORMALLY" if engine == "orca" else "Normal termination", "stopped"),
            ("reverse.out", "1.08", "1.85"),
        ), 3):
            path = project / name
            original = path.read_text()
            assert old in original
            path.write_text(original.replace(old, new))
            handoff["molecular"] = cycle(number * 2)
            assert handoff["molecular"]["reused_sources"] > 0
            assert handoff["molecular"]["runs"][0]["status"] != "complete"
            refused = call_mcp_tool(process, campaign, args_bridge, number * 2 + 1)
            assert refused["caveats"] == ["one_complete_molecular_case_required"], refused
            path.write_text(original)
        assert cycle(10)["analysis_id"] == report["analysis_id"]

        parameters["rrho_confirmed"] = True
        alternate = copy.deepcopy(parameters)
        scan = project / "hindered.csv"
        scan.write_text("degree,kj_mol\n0,0\n90,2\n180,4\n270,2\n360,0\n")
        product = project / "product.out"
        member = alternate["species"]["product"]["conformers"][0]
        member["rotor"] = dict(
            stationary_sha256=hashlib.sha256(product.read_bytes()).hexdigest(),
            scan_sha256=hashlib.sha256(scan.read_bytes()).hexdigest(),
            scan_path=scan.name, method="fixture", segment_index=0, mode_index=0, frequency_cm1=100,
            temperature_k=298.15, replacement_minus_rrho_kj_mol=2.0,
        )
        args["parameters"]["cases"].append(dict(id="rotor", engine=engine, parameters=alternate))
        args["parameters"]["compare"] = [["ambient", "rotor"]]
        separate = cycle(12)
        base, corrected = separate["runs"]
        assert base["status"] == corrected["status"] == "complete"
        assert corrected["reactions"][0]["delta_g_kj_mol"] - base["reactions"][0]["delta_g_kj_mol"] == pytest.approx(2.0)
        assert separate["comparisons"][0]["reason"] == "incompatible_ensemble_models"
        member.pop("rotor")
        assert cycle(13)["comparisons"][0]["status"] == "compared"
        original = product.read_text()
        old, new = (
            ("Enthalpy= 0.090000", "Enthalpy= 0.091000")
            if engine == "gaussian" else ("correction ... 0.00100000 Eh", "correction ... 0.00200000 Eh")
        )
        product.write_text(original.replace(old, new))
        incomplete_enthalpy = cycle(14)["runs"][0]
        assert incomplete_enthalpy["status"] == "complete"
        row = next(row for row in incomplete_enthalpy["conformers"] if row["species"] == "product")
        assert row["enthalpy_reason"] == "printed_enthalpy_correction_mismatch"
        assert incomplete_enthalpy["reactions"][0]["delta_h_kj_mol"] is None
        assert incomplete_enthalpy["reactions"][0]["delta_g_kj_mol"] == run["reactions"][0]["delta_g_kj_mol"]
        if engine == "orca":
            modified = original.replace("Electronic energy ... -112.5", "Electronic energy ... -112.4")
            product.write_text(modified)
            conflict = cycle(15)["runs"][0]
            assert "orca_thermal_electronic_reference_mismatch" in {row.get("reason") for row in conflict["conformers"]}
            modified = original.replace(
                "****ORCA TERMINATED",
                "Vibrational entropy computed according to the QRRHO of S. Grimme\n****ORCA TERMINATED",
            )
            product.write_text(modified)
            parameters["qh_cutoff_cm1"] = 150
            corrected = cycle(16)["runs"][0]
            assert "already_quasi_rrho" in {row.get("reason") for row in corrected["conformers"]}
            parameters.pop("qh_cutoff_cm1")
        product.write_text(original)
        assert cycle(17)["runs"][0]["enthalpy_evidence_status"] == "complete"
    finally:
        process.terminate()
        process.wait(timeout=10)

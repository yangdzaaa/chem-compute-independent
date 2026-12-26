"""Post-termination evidence and malformed thermal records through the source router."""

import importlib

import pytest
from _mcp_test_helpers import ROOT, call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from packages.chem_compute_ops.tests.test_molecular_irc import witness

GAUSSIAN = (
    "Temperature 298.15 Kelvin. Pressure 1.0 Atm.\n"
    "Sum of electronic and thermal Enthalpies= -112.43\n"
    "Sum of electronic and thermal Free Energies= -112.46\n"
)
ORCA = (
    "Temperature ... 298.15 K\nPressure ... 1 atm\nTotal Enthalpy ... -112.43 Eh\n"
    "Final Gibbs free energy ... -112.46 Eh\n"
)


@pytest.mark.parametrize(("engine", "skill", "base", "late", "restart"), [
    ("gaussian", "chem-gaussian-real-compute-runbook",
     "SCF Done: E(RHF) = -1.0\nNormal termination of Gaussian 16\n",
     "Temperature 310 Kelvin. Pressure 1 Atm.\n", "--Link1--\n"),
    ("orca", "chem-orca", "FINAL SINGLE POINT ENERGY -1.0\n****ORCA TERMINATED NORMALLY****\n",
     "Pressure ... 2 atm\n", "Program Version 6.1\n"),
])
def test_poll_thermal_tail_and_restart(tmp_path, engine, skill, base, late, restart):
    project = tmp_path / "project"
    project.mkdir()
    tool = "visualization_molecular_analysis"
    request = skill_example(skill, tool, case="poll")
    args = request["arguments"]
    args["project_root"] = str(project)
    source = args["parameters"]["sources"][0]
    assert source["engine"] == engine
    path = project / source["path"]
    path.write_text(base)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "input",
        }, 3)["tools"][0]["inputSchema"]

        def read(number):
            validate(args, schema)
            result = call_mcp_tool(process, "chem_compute_call_tool", request, number)["result"]
            assert result["status"] == "ok", result
            return result["result"]["rows"][0]

        assert read(4)["energy_hartree"] == -1
        with path.open("a") as stream:
            stream.write(late)
        appended = read(5)
        assert appended["io"]["parsed_bytes"] == len(late)
        args["parameters"]["refresh"] = True
        for row in (appended, read(6)):
            assert row["status"] == "blocked" and "energy_hartree" not in row
            assert row["reason"] == "ambiguous_restart_after_termination"
        with path.open("a") as stream:
            stream.write(restart + base.replace("-1.0", "-2.0"))
        args["parameters"]["refresh"] = False
        assert read(7)["energy_hartree"] == -2
    finally:
        process.stdin.close()
        process.wait(timeout=15)


@pytest.mark.parametrize(("engine", "thermal", "end", "invalid"), [
    ("gaussian", GAUSSIAN, "Normal termination of Gaussian", "Temperature **** Kelvin. Pressure 1 Atm."),
    ("gaussian", GAUSSIAN, "Normal termination of Gaussian", "Temperature 1D+999 Kelvin. Pressure 1 Atm."),
    ("gaussian", GAUSSIAN, "Normal termination of Gaussian", "Sum of electronic and thermal Free Energies= *****"),
    ("orca", ORCA, "****ORCA TERMINATED NORMALLY****", "Temperature ... ***** K"),
    ("orca", ORCA, "****ORCA TERMINATED NORMALLY****", "Final Gibbs free energy ... ***** Eh"),
    ("orca", ORCA, "****ORCA TERMINATED NORMALLY****", "Final Gibbs free enthalpy ... ***** Eh"),
])
def test_invalid_final_record_cannot_inherit_valid_gibbs(engine, thermal, end, invalid):
    reader = importlib.import_module(f"chem_compute_{engine}.scientific_reader").read_scientific
    raw = witness(engine, "reactant").replace(end, thermal + end)
    good = reader("run.out", raw.encode(), irc_role="stationary")
    assert good["freeenergy"] == -112.46
    with pytest.raises(ValueError, match="thermal"):
        reader("run.out", raw.replace(end, invalid + "\n" + end).encode(), irc_role="stationary")
    with pytest.raises(ValueError, match="termination"):
        reader("run.out", (raw + invalid + "\n").encode(), irc_role="stationary")


@pytest.mark.parametrize(("engine", "level", "head", "thermal", "end", "bad"), [
    ("gaussian", "SCF", "SCF Done: E(RHF) = -112.5\n", GAUSSIAN,
     "Normal termination of Gaussian\n", "Sum of electronic and thermal Free Energies= ***\n"),
    ("orca", "FINAL", "FINAL SINGLE POINT ENERGY -112.5\n", ORCA,
     "****ORCA TERMINATED NORMALLY****\n", "Final Gibbs free energy ... **** Eh\n"),
])
def test_partial_summary_preserves_electronic_energy(engine, level, head, thermal, end, bad):
    reader = importlib.import_module(f"chem_compute_{engine}.scientific_reader").read_scientific
    raw = (head + thermal + bad + end).encode()
    for options in ({}, {"review_blocks": raw.splitlines(keepends=True)}):
        result = reader("run.out", raw, summary_level=level, summary_evidence=True, **options)
        assert result["energy_hartree"] == -112.5
        printed = result["evidence"]["thermochemistry"]
        assert printed["status"] != "available"
        assert "sum_electronic_thermal_gibbs_hartree" not in printed


def test_gaussian_empty_frequency_line_cannot_shorten_a_spectrum():
    from chem_compute_core.molecular_spectra import vibrational
    from chem_compute_gaussian.scientific_reader import read_scientific

    body = "Frequencies -- 100 200\nIR Inten -- 1 2\nFrequencies --\n"
    text = "SCF Done: E(RHF) = -1\n" + body + "Normal termination of Gaussian 16\n"
    parsed = read_scientific("freq.log", text.encode(), summary_level="SCF", summary_evidence=True)
    assert parsed["evidence"]["vibrations"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="frequency"):
        vibrational(body, {}, "ir", True)


def test_archive_frontier_and_thermal_import_through_stdio(tmp_path):
    archive = ROOT / "packages/chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
    project = tmp_path / "project"
    project.mkdir()
    tool = "visualization_molecular_analysis"
    request = skill_example("chem-gaussian-real-compute-runbook", tool, case="frontier")
    request["arguments"]["project_root"] = str(project)
    source = project / "run.log"
    original = archive.read_text()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert "visualization" in call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "input",
        }, 3)["tools"][0]["inputSchema"]

        def apply(number, args):
            validate(args, schema)
            return call_mcp_tool(process, "chem_compute_call_tool", dict(request, arguments=args), number)["result"]

        def read(number, raw):
            source.write_text(raw)
            return apply(number, dict(operation="import", engine="gaussian", source_path=source.name,
                                      project_root=str(project)))

        def orbitals(number, raw):
            doc = read(number, raw)["document"]
            assert doc["source"]["segment_index"] == 1
            assert doc["data"]["freeenergy"] == pytest.approx(-1.116427)
            args = dict(request["arguments"], document=doc)
            args.pop("path")
            result = apply(number + 1, args)["result"]
            assert result["unit"] == "eV"
            return result["channels"][0]

        # cclib Gaussian parser maps malformed fixed-width energies to NaN.
        broken = original.replace("   0.70064", "**********   0.81000")
        partial = orbitals(4, broken)
        assert partial["lumo"] is None and partial["gap"] is None
        assert partial["missing_energy_indices"] == [1]
        assert partial["homo"]["index"] == 0
        late = read(6, original + " Temperature 310 Kelvin. Pressure 1 Atm.\n")
        assert "ambiguous_restart_after_termination" in late["blockers"]
        assert orbitals(7, original)["gap"] == pytest.approx(35.1260885)
        args = skill_example("chem-gaussian-real-compute-runbook", tool, case="thermal_table")["arguments"]
        args.pop("path")
        args.update(project_root=str(project), document=read(9, original)["document"])
        table = apply(10, args)["result"]["thermochemistry"]
        assert table["freeenergy_correction_hartree"] == pytest.approx(0.001079, abs=1e-6)
        assert "scfenergies" in table["correction_reference"]
        inconsistent = original.replace("0.001079", "0.101079")
        args["document"] = read(11, inconsistent)["document"]
        thermal = apply(12, args)["result"]["thermochemistry"]
        assert "freeenergy_correction_hartree" not in thermal
        assert thermal["freeenergy"] == pytest.approx(-1.116427)
    finally:
        process.stdin.close()
        process.wait(timeout=15)


def test_orbital_evidence_is_independent_by_spin():
    from chem_compute_core.molecular_analysis import frontier_orbitals

    def channels(**data):
        return frontier_orbitals(dict(analysis_id="fixture", data=data))["channels"]

    alpha, beta = channels(moenergies=[[-2, -1, 0], [-3, -2, 1]], homos=[1])
    assert alpha["gap"] == 1 and beta["status"] == "occupation_unavailable"
    assert beta["spin"] == "beta" and beta["gap"] is None
    assert channels(moenergies=[[-2, -1, 1]], homos=[0, 1])[0]["gap"] == 2
    assert channels(moenergies=[[-2, -1, 1]], mooccs=[[2, None, 0]])[0]["gap"] is None


@pytest.mark.parametrize(("engine", "name"), [("gaussian", "run.fchk"), ("orca", "run.hess")])
@pytest.mark.parametrize("index", [1, False, -1])
def test_single_record_files_do_not_alias_historical_segments(engine, name, index):
    reader = importlib.import_module(f"chem_compute_{engine}.scientific_reader").read_scientific
    with pytest.raises(ValueError, match="segment_index_out_of_range"):
        reader(name, b"", segment_index=index)


def test_table_verifies_correlated_thermal_reference_against_printed_correction():
    from cclib.parser.utils import convertor
    from chem_compute_core.molecular_analysis import result_document, tables

    # cclib-data Gaussian16/mp2_avdz_freq_tight.log, Gaussian Skill GQ11.
    scf, mp2 = -549.837499284, -551.55801572117
    data = dict(scfenergies=[convertor(scf, "hartree", "eV")],
                mpenergies=[[convertor(mp2, "hartree", "eV")]], freeenergy=-551.429676)

    def view():
        return tables(result_document(data, engine="gaussian", source={}))["thermochemistry"]

    assert "freeenergy_correction_hartree" not in view()
    data["printed_thermochemistry"] = dict(
        sum_electronic_thermal_gibbs_hartree=data["freeenergy"], thermal_correction_gibbs_hartree=0.128340,
    )
    result = view()
    assert result["electronic_energy_hartree"] == pytest.approx(mp2)
    assert result["freeenergy_correction_hartree"] == pytest.approx(0.128340, abs=1e-6)
    assert "mpenergies" in result["correction_reference"]
    data["freeenergy"] += 0.1
    assert "freeenergy_correction_hartree" not in view()
    data.pop("mpenergies")
    assert "freeenergy_correction_hartree" not in view()


def test_orca_legacy_gibbs_and_optional_correction_with_two_units():
    from chem_compute_orca.scientific_reader import read_scientific

    # cclib-data ORCA4.0/hydrogen_fluoride_usesym_anfreq.out prints both units.
    logs = (
        " 1.2345D-04    0.0    -3.0e+01\nFINAL SINGLE POINT ENERGY -98.572847344359\n"
        "Temperature ... 298.15 K\nPressure ... 1.00 atm\n"
        "Total Enthalpy ... -98.55935040 Eh\nFinal Gibbs free enthalpy ... -98.57847412 Eh\n"
        "G-E(el) ... -0.00562677 Eh     -3.53 kcal/mol\n****ORCA TERMINATED NORMALLY****\n"
    )
    for token in (b"-0.00562677", b"*****"):
        raw = logs.encode().replace(b"-0.00562677", token)
        for opts in ({}, {"review_blocks": raw.splitlines(keepends=True)}):
            parsed = read_scientific("hf.out", raw, summary_level="FINAL", summary_evidence=True, **opts)
            thermal = parsed["evidence"]["thermochemistry"]
            if token == b"*****":
                assert thermal["reason"] == "orca_invalid_thermal_record"
            else:
                assert thermal["status"] == "available"
                assert thermal["thermal_correction_gibbs_hartree"] == -0.00562677


@pytest.mark.parametrize(("engine", "template", "end", "corrupt"), [
    ("gaussian", GAUSSIAN, "Normal termination of Gaussian", "Sum of electronic and thermal Enthalpies= ****"),
    ("orca", ORCA, "****ORCA TERMINATED NORMALLY****", "Total Enthalpy ... **** Eh"),
])
def test_bad_enthalpy_does_not_destroy_independent_gibbs(engine, template, end, corrupt):
    reader = importlib.import_module(f"chem_compute_{engine}.scientific_reader").read_scientific
    raw = witness(engine, "reactant").replace(end, template + corrupt + "\n" + end)
    result = reader("run.out", raw.encode(), irc_role="stationary")
    assert "enthalpy" not in result and result["enthalpy_reason"]
    assert result["freeenergy"] == -112.46

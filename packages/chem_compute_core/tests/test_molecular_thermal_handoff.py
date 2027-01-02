"""Candidate -> independent Opt/Freq/MP2 -> corrected energy -> portable table."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from openpyxl import load_workbook

TOOL = "visualization_molecular_analysis"


def _outputs(engine, candidate):
    """Synthetic OH doublet; the input title comes from the actual writer."""
    if engine == "gaussian":
        geometry = (
            " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
            " Number Number Type X Y Z\n -----\n 1 8 0 0 0 0\n 2 1 0 0.97 0 0\n -----\n"
        )
        prefix = f"\n\n {candidate}\nCharge = 0 Multiplicity = 2\n" + geometry
        scf = " SCF Done: E(UHF) = -75.0\n S**2 before annihilation 0.7540, after 0.7500\n"
        end = " Normal termination of Gaussian 16\n"
        opt = "#p HF/def2-SVP Opt" + prefix + scf + "Optimization completed.\nStationary point found.\n" + end
        freq = (
            "#p HF/def2-SVP Freq" + prefix + scf + " Frequencies -- 3500.00\n"
            "Temperature 298.15 Kelvin. Pressure 1.00 Atm.\n"
            "Sum of electronic and thermal Free Energies= -74.99\n" + end
        )
        sp = "#p MP2/def2-TZVP SP" + prefix + scf + " EUMP2 = -75.2\n" + end
    else:
        geometry = "CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n O 0 0 0\n H 0.97 0 0\n\n"
        prefix = f"\n# {candidate}\nTotal Charge Charge .... 0\nMultiplicity Mult .... 2\n" + geometry
        scf = " *** SCF CONVERGED AFTER 5 CYCLES ***\n Expectation value of <S**2> : 0.7500\n"
        end = "****ORCA TERMINATED NORMALLY****\n"
        opt = (
            "! HF def2-SVP Opt" + prefix + scf + "THE OPTIMIZATION HAS CONVERGED\n"
            "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\nFINAL SINGLE POINT ENERGY -75.0\n"
            "OPTIMIZATION RUN DONE\n" + end
        )
        modes = "".join(f"{i}: {v}.00 cm**-1\n" for i, v in enumerate([0] * 5 + [3500]))
        freq = (
            "! HF def2-SVP Freq" + prefix + scf + "VIBRATIONAL FREQUENCIES\n" + modes
            + "NORMAL MODES\nTemperature ... 298.15 K\nPressure ... 1.00 atm\n"
            "Final Gibbs free energy ... -74.99 Eh\nFINAL SINGLE POINT ENERGY -75.0\n" + end
        )
        sp = "! MP2 def2-TZVP SP" + prefix + scf + "MP2 TOTAL ENERGY: -75.2 Eh\nFINAL SINGLE POINT ENERGY -75.2\n" + end
    return (opt, freq, sp), geometry, end


@pytest.fixture(scope="module")
def analysis(tmp_path_factory):
    root = tmp_path_factory.mktemp("thermal-project")
    evidence = tmp_path_factory.mktemp("thermal-evidence")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
    })
    ids = itertools.count(2)

    def invoke(name, **kw):
        return call_mcp_tool(process, name, kw, next(ids))

    try:
        initialize_mcp(process)
        assert "visualization" in invoke("chem_compute_list_servers", compact=True)["servers"]
        catalog = invoke("chem_compute_list_tools", server="visualization", tool=TOOL, detail="input")
        schemas = {TOOL: catalog["tools"][0]["inputSchema"]}

        def call(*, tool=TOOL, **kw):
            if tool == "chem_compute_list_tools":
                return invoke(tool, **kw)
            if tool in {"chem_compute_project_analyze", "chem_compute_project_tasks", "chem_compute_research_orchestrate"}:
                from _mcp_test_helpers import mcp_request

                response = mcp_request(process, dict(jsonrpc="2.0", id=next(ids), method="tools/list", params={}))
                schema = next(t["inputSchema"] for t in response["result"]["tools"] if t["name"] == tool)
                arguments = dict(kw, project_root=str(root))
                validate(arguments, schema)
                return call_mcp_tool(process, tool, arguments, next(ids))
            if tool == "spectroscopy_broaden_ir":
                return invoke("chem_compute_call_tool", server="spectroscopy", tool=tool, arguments=kw)
            if tool in {"gaussian_render_qst2", "gaussian_gate_transition_state", "gaussian_compare_electronic_states"}:
                return invoke("chem_compute_call_tool", server="gaussian", tool=tool, arguments=kw)
            if tool not in schemas:
                other = invoke("chem_compute_list_tools", server="visualization", tool=tool, detail="input")
                schemas[tool] = other["tools"][0]["inputSchema"]
            args = dict(kw, project_root=str(root))
            validate(args, schemas[tool])
            receipt = invoke("chem_compute_call_tool", server="visualization", tool=tool, arguments=args)
            assert receipt["call_status"] == "ok", receipt
            return receipt["result"].get("result", receipt["result"])

        yield root, call
    finally:
        process.communicate(timeout=20)


def _example(engine, case):
    skill = "chem-gaussian-real-compute-runbook" if engine == "gaussian" else "chem-orca"
    return skill_example(skill, TOOL, case=case)["arguments"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_thermal_source_reused_and_exported_through_stdio(analysis, engine):
    root, call = analysis
    (root / "oh.xyz").write_text("2\nOH\nO 0 0 0\nH 0.97 0 0\n")
    setup = dict(route="# HF/def2-SVP Opt", nprocshared=1, memory="512MB") if engine == "gaussian" else (
        dict(keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512)
    )
    seed, = call(
        operation="conformer_inputs", engine=engine, source_path="oh.xyz", output_stem="oh-" + engine,
        parameters=dict(smiles="[OH]", charge=0, multiplicity=2, rmsd_angstrom=0.01, degeneracies=[1], **setup),
    )["candidates"]
    key = seed["candidate_id"]
    assert key in (root / seed["artifact"]["path"]).read_text()
    review = _example(engine, "thermal_sources")
    sources = review["parameters"]["sources"]
    raw, geometry, end = _outputs(engine, key)
    paths = [root / source["path"] for source in sources]
    for path, text in zip(paths, raw, strict=True):
        path.write_text(text)
    summary = call(**review)
    assert summary["source_counts"] == {"available": 3, "blocked": 0}
    opt, freq, sp = [row["thermal_source"] for row in summary["rows"]]
    assert all(item["candidate_id"] == key for item in (opt, freq, sp))
    request = _example(engine, "thermal_correction")
    conf = request["parameters"]["species"]["OH"]["conformers"][0]
    conf.update(freq)
    conf["optimization"].update(opt)
    conf["single_point"].update(sp)
    result = call(**request)
    row, = result["conformers"]
    assert result["status"] == "complete" and result["parse_count"] == 3
    assert row["optimization"]["spin_check"]["observed"] == 0.75
    assert row["candidate_id"] == row["single_point"]["candidate_id"] == row["optimization"]["candidate_id"] == key
    assert row["electronic_shift_hartree"] == pytest.approx(-0.2)
    assert row["g_hartree"] == pytest.approx(-75.19)
    assert result["reactions"][0]["delta_g_kj_mol"] == pytest.approx(0)
    for fmt in ("json", "xlsx"):
        file = root / f"{engine}-thermal.{fmt}"
        saved = call(operation="export_data", document=result, format=fmt, output_path=file.name)
        assert saved["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert json.loads((root / f"{engine}-thermal.json").read_text())["conformers"] == [row]
    book = load_workbook(root / f"{engine}-thermal.xlsx")
    headings, values = book["Conformers"].values
    exported = dict(zip(headings, values, strict=True))
    assert exported["g_hartree"] == pytest.approx(-75.19)
    assert exported["candidate_id"] == key and sp["expected_sha256"] in exported["single_point"]
    assert opt["expected_sha256"] in exported["optimization"]
    book.close()

    # A changed file must fail even when the same segment and energy remain readable.
    paths[0].write_text(raw[0] + "\n")
    assert call(**request)["conformers"][0]["reason"] == "optimization_source_revision_mismatch"
    pinned = deepcopy(review)
    pinned["parameters"]["sources"][0]["segment_index"] = 0
    pinned["parameters"]["sources"].append(dict(sources[0], **opt))
    reread = call(**pinned)
    assert reread["parsed_source_count"] == 3
    assert reread["rows"][-1]["reason"] == "reviewed_source_revision_mismatch"
    assert "thermal_source" not in reread["rows"][-1]
    paths[0].write_text(raw[0])
    paths[2].write_text(raw[2].replace("0.97", "1.59").replace(end, geometry + end))
    assert call(**request)["conformers"][0]["reason"] == "single_point_source_revision_mismatch"
    conf["single_point"] = call(**review)["rows"][2]["thermal_source"]
    rejected = call(**request)
    assert rejected["conformers"][0]["reason"] == "single_point_geometry_mismatch"
    assert rejected["status"] == "blocked" and "delta_g_kj_mol" not in rejected["reactions"][0]
    paths[2].write_text(raw[2])
    conf["single_point"] = sp
    assert call(**request)["reactions"] == result["reactions"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_thermal_pins_and_spin_are_checked_per_case_even_on_cache_hits(analysis, engine):
    root, call = analysis
    key = "1" * 64
    raw, _, _ = _outputs(engine, key)
    request = _example(engine, "thermal_correction")
    params = request["parameters"]
    member = params["species"]["OH"]["conformers"][0]
    for item, sample in zip((member["optimization"], member, member["single_point"]), raw, strict=True):
        (root / item["path"]).write_text(sample)
    cases = [dict(id="baseline", engine=engine, parameters=params)]
    reasons = []
    for role in ("optimization", "frequency", "single_point"):
        for field, reason in (("expected_sha256", role + "_source_revision_mismatch"),
                              ("expected_segment_sha256", role + "_segment_revision_mismatch"),
                              ("candidate_id", ("" if role == "frequency" else role + "_")
                               + "candidate_title_missing_or_mismatched")):
            model = deepcopy(params)
            candidate = model["species"]["OH"]["conformers"][0]
            source = candidate if role == "frequency" else candidate[role]
            source[field] = "0" * 64
            cases.append(dict(id=f"{role}-{field}", engine=engine, parameters=model))
            reasons.append(reason)
    query = dict(operation="reaction_free_energies", parameters=dict(cases=cases, workers=2))
    panel = call(**query)
    assert panel["parsed_sources"] == 3
    assert panel["runs"][0]["status"] == "complete"
    assert [run["conformers"][0]["reason"] for run in panel["runs"][1:]] == reasons
    assert call(**query)["reused_sources"] == 3
    opt = root / member["optimization"]["path"]
    opt.write_text(raw[0].replace("0.7500", "1.7500"))
    assert call(**request)["conformers"][0]["reason"] == "spin_missing_or_outside_tolerance"
    opt.write_text(raw[0])
    freq = root / member["path"]
    freq.write_text(raw[1].replace("3500.00", "-3500.00"))
    assert call(**request)["conformers"][0]["reason"] == "stationary_point_modes_invalid"
    freq.write_text(raw[1])
    assert call(**request)["status"] == "complete"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_thermal_evidence_belongs_to_selected_job(analysis, engine):
    root, call = analysis
    (opt, freq, sp), geometry, end = _outputs(engine, "2" * 64)
    gaussian = engine == "gaussian"
    spin = (" S**2 before annihilation 0.7540, after 0.7500\n" if gaussian
            else " Expectation value of <S**2> : 0.7500\n")
    failed = (" Convergence criterion not met.\n SCF Done:" if gaussian
              else "*** SCF FAILED TO CONVERGE")
    marker = " SCF Done:" if gaussian else "*** SCF CONVERGED"
    water = " SCRF=(CPCM,Solvent=Water)" if gaussian else " CPCM(Water)"
    cases = []

    def add(case, samples, *, solvent=False, segment=None):
        params = _example(engine, "thermal_correction")["parameters"]
        member = params["species"]["OH"]["conformers"][0]
        if solvent:
            for settings in (params, params["single_point_model"]):
                settings.update(environment="Water", solvation_model="CPCM")
        if segment is not None:
            member["single_point"]["segment_index"] = segment
        for source, text in zip((member["optimization"], member, member["single_point"]), samples, strict=True):
            source["path"] = case + "-" + source["path"]
            (root / source["path"]).write_text(text)
        cases.append(dict(id=case, engine=engine, parameters=params))

    separator = "--Link1--\n" if gaussian else "INPUT FILE\n"
    restart = sp + separator + sp.replace(end, "")
    add("historical", (opt, freq, restart), segment=0)
    add("truncated", (opt, freq, restart))
    add("trailing_spin", (opt, freq, sp.replace(spin, "") + spin))
    add("spoofed_spin", (opt, freq, sp.replace("0.7500", "1.7500") + spin))
    add("late_geometry", (opt, freq, sp.replace(geometry, "").replace(end, geometry + end)))
    add("opt_spin", (opt.replace(spin, "") + spin, freq, sp))
    add("freq_spin", (opt, freq.replace(spin, "") + spin, sp))
    add("freq_failed", (opt, freq.replace(marker, failed), sp))
    add("opt_failed", (opt.replace(marker, failed), freq, sp))
    add("wrong_role", (opt, freq, sp.replace(" SP\n", " Freq\n")))
    if gaussian:
        add("unstable", (opt.replace(end, " The wavefunction has an internal instability.\n" + end), freq, sp))
    hydrated = (opt.replace("SVP", "SVP" + water), freq.replace("SVP", "SVP" + water),
                sp.replace("TZVP", "TZVP" + water))
    add("hydrated", hydrated, solvent=True)
    add("conflicting_solvent", (*hydrated[:2], hydrated[2].replace(water, water + water.replace("Water", "Methanol"))),
        solvent=True)
    panel = call(operation="reaction_free_energies", parameters=dict(cases=cases, workers=2))
    accepted = [case["id"] for case, run in zip(cases, panel["runs"], strict=True) if run["status"] == "complete"]
    assert accepted == ["historical", "hydrated"], accepted
    for run in panel["runs"]:
        if run["status"] != "complete":
            assert run["conformers"][0]["reason"]
            assert "delta_g_kj_mol" not in run["reactions"][0]


def test_generated_frequency_reuses_only_verified_parent_through_stdio(analysis):
    root, call = analysis
    key = "a" * 64
    (opt, freq, sp), _, end = _outputs("gaussian", key)
    opt = "%chk=parent.chk\n" + opt.replace("SVP Opt", "SVP Opt Freq")
    freq = freq.replace(
        "#p HF/def2-SVP Freq",
        " Link1:  Proceeding to internal job step number  2.\n"
        " #P Geom=AllCheck Guess=TCheck SCRF=Check GenChk UHF/def2-SVP Freq",
    ).replace(end, "Optimization completed.\nStationary point found.\n" + end)
    freq = freq.replace(key, 'Structure from the checkpoint file: "parent.chk"')
    cases = []
    for case, parent, child in (
        ("inherited", opt, freq),
        ("spin", opt.replace("0.7500", "1.7500"), freq),
        ("mismatch", opt, freq.replace("Charge =", "b" * 64 + "\nCharge =")),
        ("checkpoint", opt, freq.replace("parent.chk", "other.chk")),
        ("explicit", opt, freq.replace("Charge =", key + "\nCharge =")),
    ):
        params = _example("gaussian", "thermal_correction")["parameters"]
        member = params["species"]["OH"]["conformers"][0]
        del member["optimization"]
        member.update(path=case + ".log", segment_index=1, candidate_id=key)
        (root / member["path"]).write_text(parent + child)
        (root / member["single_point"]["path"]).write_text(sp)
        cases.append(dict(id=case, engine="gaussian", parameters=params))
    panel = call(operation="reaction_free_energies", parameters=dict(cases=cases))
    rows = [run["conformers"][0] for run in panel["runs"]]
    assert [row.get("reason") for row in rows] == [
        None, "spin_missing_or_outside_tolerance", "gaussian_internal_frequency_candidate_mismatch",
        "checkpoint_geometry_source_mismatch", None,
    ]
    for row in (rows[0], rows[-1]):
        assert row["g_hartree"] == pytest.approx(-75.19)
        assert row["candidate_id"] == key
        parent = row["optimization"]
        assert parent["segment"]["segment_index"] == 0
        assert parent["segment"]["segment_sha256"] == hashlib.sha256(opt.encode()).hexdigest()
        assert parent["spin_check"]["observed"] == 0.75
        assert parent["checkpoint_name_matched"] is True


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_reviewed_optimization_generates_independent_thermal_inputs(analysis, engine):
    root, call = analysis
    key = "9" * 64
    (opt, _, _), geometry, end = _outputs(engine, key)
    gaussian = engine == "gaussian"
    # The optimized structure differs from the first frame.
    opt = opt.replace(geometry, geometry.replace("0.97", "1.04") + geometry)
    review = _example(engine, "thermal_sources")
    sources = review["parameters"]["sources"]
    first = deepcopy(review)
    first["parameters"]["sources"] = sources[:1]
    path = root / sources[0]["path"]
    path.write_text(opt)
    request = _example(engine, "optimized_inputs")
    settings = request["parameters"]
    parent = settings["optimization_source"] = call(**first)["rows"][0]["thermal_source"]
    candidate, = call(**request)["candidates"]
    new = candidate["candidate_id"]
    assert new != key and parent["candidate_id"] == key
    assert (candidate["charge"], candidate["multiplicity"]) == (0, 2)
    assert candidate["spin_check"]["observed"] == 0.75
    (_, freq, sp), _, _ = _outputs(engine, new)
    for role, sample, item in zip(("frequency", "single_point"), (freq, sp), sources[1:], strict=True):
        artifact = candidate["artifacts"][role]
        content = (root / artifact["path"]).read_text()
        assert artifact["sha256"] == hashlib.sha256(content.encode()).hexdigest()
        assert new in content and "0.970000" in content and "1.040000" not in content
        assert ("Freq" if role == "frequency" else "SP") in content
        assert ("HF" if role == "frequency" else "MP2") in content
        if gaussian:
            assert "%chk" not in content and "0 2\n" in content
            route = next(line for line in content.splitlines() if line.startswith("#"))
        else:
            assert "NoAutoStart" in content and "* xyz 0 2" in content
            route = content.splitlines()[0]
        (root / item["path"]).write_text(route + "\n" + sample.split("\n", 1)[1])
    opt_source, freq_source, sp_source = [row["thermal_source"] for row in call(**review)["rows"]]
    reaction = _example(engine, "thermal_correction")
    member = reaction["parameters"]["species"]["OH"]["conformers"][0]
    member.update(freq_source)
    member["optimization"].update(opt_source)
    member["single_point"].update(sp_source)
    result = call(**reaction)
    assert result["status"] == "complete"
    assert result["conformers"][0]["g_hartree"] == pytest.approx(-75.19)
    assert result["conformers"][0]["optimization"]["candidate_id"] == key
    assert result["conformers"][0]["candidate_id"] == new
    rejected = deepcopy(request)
    rejected["output_stem"] = "rejected"
    temp = rejected["parameters"]
    temp["single_point_model"]["environment"] = "Water"
    assert call(**rejected)["blockers"] == ["explicit_correlated_model_same_environment_required"]
    del temp["single_point_model"]
    temp["multiplicity"] = 4
    assert call(**rejected)["blockers"] == ["optimization_electronic_state_mismatch"]
    del temp["multiplicity"]
    temp["optimization_source"]["expected_segment_sha256"] = "0" * 64
    assert call(**rejected)["blockers"] == ["optimization_segment_revision_mismatch"]
    temp["optimization_source"] = parent
    del temp["memory" if gaussian else "nprocs"]
    assert call(**rejected)["blockers"] == ["explicit_followup_resources_required"]
    assert not list(root.glob("rejected*"))
    del settings["single_point_model"]
    only, = call(**request)["candidates"]
    assert list(only["artifacts"]) == ["frequency"] and only["artifacts"]["frequency"]["reused"]
    path.write_text(opt.replace(end, ""))
    assert call(**request)["blockers"] == ["optimization_source_revision_mismatch"]
    path.write_text(opt.replace(end, geometry.replace("0.97", "0.99") + end))
    settings["optimization_source"] = call(**first)["rows"][0]["thermal_source"]
    assert call(**request)["blockers"] == ["optimization_unevaluated_geometry"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_footer_cannot_supply_or_override_a_candidate_title(analysis, engine):
    root, call = analysis
    key = "4" * 64
    (opt, freq, sp), _, _ = _outputs(engine, key)
    title = (" " if engine == "gaussian" else "# ") + key + "\n"
    reviewed = _example(engine, "thermal_sources")
    sources = reviewed["parameters"]["sources"]
    paths = [root / item["path"] for item in sources]
    for item, path, sample in zip(sources, paths, (opt, freq, sp), strict=True):
        item["candidate_id"] = key
        path.write_text(sample.replace(title, "") + title)
    request = _example(engine, "thermal_correction")
    member = request["parameters"]["species"]["OH"]["conformers"][0]
    member.update(candidate_id=key)
    member["single_point"].update(candidate_id=key)
    member["optimization"].update(candidate_id=key)
    summary = call(**reviewed)
    result = call(**request)
    assert summary["source_counts"] == {"blocked": 3, "available": 0}
    assert all(row["reason"] == "candidate_title_missing_or_mismatched" for row in summary["rows"])
    assert result["conformers"][0]["reason"] == "candidate_title_missing_or_mismatched"
    for path, sample in zip(paths, (opt, freq, sp), strict=True):
        path.write_text(sample + title.replace(key, "5" * 64))
    assert call(**reviewed)["source_counts"] == {"blocked": 0, "available": 3}
    assert call(**request)["status"] == "complete"


def test_saved_multiple_temperature_ensembles_round_trip_as_reviewable_tables(analysis):
    root, call = analysis
    cases = []
    for engine, temperature in (("gaussian", 298.15), ("orca", 320.0)):
        params = _example(engine, "thermal_correction")["parameters"]
        del params["single_point_model"]
        params["temperature_k"] = temperature
        spec = params["species"].pop("OH")
        for index, (distance, degeneracy, gibbs) in enumerate((
            ("0.97", 1, "-74.9900"), ("0.98", 3, "-74.9700"), ("0.99", 2, "-74.9860"),
            ("1.00", 5, "-74.9880"), ("1.01", 1, "-74.9850"),
        )):
            tag = str(index + 1) * 64
            (opt, freq, _), _, _ = _outputs(engine, tag)
            opt = opt.replace("0.97", distance)
            freq = freq.replace("0.97", distance).replace("-74.99", gibbs).replace("298.15", str(temperature))
            if index == 2:
                freq = freq.replace(tag, "ordinary title")
            if index == 3:
                freq = freq.replace("3500.00", "-3500.00")
            if index == 4:
                freq = freq.replace(str(temperature), "400.00")
            stem = f"{engine}-ensemble-{index}"
            (root / f"{stem}-opt.out").write_text(opt)
            (root / f"{stem}-freq.out").write_text(freq)
            member = dict(path=f"{stem}-freq.out", degeneracy=degeneracy,
                          optimization=dict(path=f"{stem}-opt.out", max_rmsd_angstrom=0.001))
            if index not in (1, 2):  # Unpinned echoed identifier is not a verified candidate.
                member["candidate_id"] = tag
            name = "B" if index == 2 else "A"
            params["species"].setdefault(name, dict(spec, conformers=[]))["conformers"].append(member)
        params["reactions"] = [dict(label="A_to_B", reactants={"A": 1}, products={"B": 1})]
        if engine == "gaussian":
            del params["species"]["A"]["conformers"][2:]
        else:
            failed = deepcopy(member)
            failed["candidate_id"] = "0" * 64
            params["species"]["A"]["conformers"].append(failed)
        cases.append(dict(id=engine, engine=engine, parameters=params))
    invalid = deepcopy(cases[0])
    invalid["id"] = "invalid"
    invalid["parameters"].update(target="bad", temperature_k=345.0)
    request = dict(operation="reaction_free_energies", parameters=dict(
        cases=[*cases, invalid], workers=2, compare=[["gaussian", "orca"]],
    ), output_path="multiple.json")
    saved = call(**request)
    raw = (root / "multiple.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == saved["sha256"]
    panel = json.loads(raw)
    assert [run["status"] for run in panel["runs"]] == ["complete", "partial", "blocked"]
    selection = dict(label="A_to_B", case_id="gaussian")
    graph = dict(request["parameters"], plot_reaction=selection)
    drawn = call(operation="reaction_free_energies", parameters=graph, plot_path="two.plot.json")
    assert drawn["plot"]["status"] == "saved"
    chart = call(tool="visualization_scientific_plot", operation="load", path="two.plot.json")["document"]
    assert len(chart["datasets"]) == 2 and chart["datasets"][1]["points"][0]["y"] == (
        panel["runs"][0]["reactions"][0]["delta_g_kj_mol"])
    for case in ("orca", "unknown", None):
        selection["case_id"] = case
        bad = call(operation="reaction_free_energies", parameters=graph, plot_path="bad-case.plot.json")
        assert bad["plot"]["status"] == "blocked" and not (root / "bad-case.plot.json").exists()
    exported = call(**_example("gaussian", "thermal_export"))
    assert hashlib.sha256((root / "multiple.xlsx").read_bytes()).hexdigest() == exported["sha256"]
    book = load_workbook(root / "multiple.xlsx", read_only=True)

    def rows(sheet):
        stream = book[sheet].values
        columns = next(stream)
        return [dict(zip(columns, values, strict=True)) for values in stream]

    assert book.active.title == "Cycles"
    members, reactions, ensembles = rows("Conformers"), rows("Cycles"), rows("Ensembles")
    assert len(members) == 9
    weight_index = list(members[0]).index("weight") + 1
    assert 0 < members[1]["weight"] < 1e-8
    assert "E+" in book["Conformers"].cell(3, weight_index).number_format
    rejected = rows("Conditions")[-1]
    assert (rejected["id"], rejected["status"], rejected["temperature_k"]) == ("invalid", "blocked", 345.0)
    assert rejected["panel_analysis_id"] == panel["analysis_id"]
    for case, run in zip(cases, panel["runs"][:2], strict=True):
        current = [row for row in members if row["id"] == case["id"] and row["species"] == "A"]
        temperature = case["parameters"]["temperature_k"]
        assert all(row["temperature_k"] == temperature for row in current)
        assert current[0]["candidate_id"] == "1" * 64
        assert current[1]["candidate_id"] is None and current[1]["echoed_candidate_id"] == "2" * 64
        no_title, = [row for row in members if row["id"] == case["id"] and row["species"] == "B"]
        assert no_title["echoed_candidate_id"] is None and no_title["candidate_id"] is None
        assert no_title["status"] == "used" and no_title["printed_g_hartree"] == pytest.approx(-74.986)
        assert no_title["stationary_identity"] == run["conformers"][-1]["stationary_identity"]
        assert [row["degeneracy"] for row in current[:2]] == [1, 3]
        assert sum(row["weight"] for row in current[:2]) == pytest.approx(1)
        assert current[1]["weight"] == pytest.approx(run["conformers"][1]["weight"])
        assert current[0]["printed_g_hartree"] == pytest.approx(-74.99)
        assert current[0]["electronic_hartree"] == pytest.approx(-75.0)
        assert current[0]["thermal_correction_hartree"] == pytest.approx(0.01)
        assert json.loads(current[0]["optimization"])["sha256"] == run["conformers"][0]["optimization"]["sha256"]
        reaction, = [r for r in reactions if r["id"] == case["id"]]
        assert reaction["temperature_k"] == temperature and reaction["status"] == run["status"]
        assert json.loads(reaction["reactants"]) == {"A": 1}
        delta = reaction["delta_g_kj_mol"]
        assert delta == pytest.approx(run["reactions"][0]["delta_g_kj_mol"]) and delta > 0
        ensemble, = [e for e in ensembles if e["id"] == case["id"] and e["species"] == "A"]
        assert ensemble["used"] == 2 and ensemble["requested"] == len(current)
        assert ensemble["minimum_hartree"] == pytest.approx(-74.99)
    imaginary, wrong_temp, mismatch = current[2:]
    assert imaginary["reason"] == "stationary_point_modes_invalid"
    assert json.loads(imaginary["imaginary_cm1"]) == [-3500]
    assert imaginary["printed_g_hartree"] == pytest.approx(-74.988)
    assert wrong_temp["observed_temperature_k"] == 400
    assert wrong_temp["reason"] == "temperature_or_reference_pressure_mismatch"
    assert mismatch["requested_candidate_id"] == "0" * 64 and mismatch["candidate_id"] is None
    assert mismatch["reason"] == "candidate_title_missing_or_mismatched"
    assert all(r["weight"] is None and r["g_hartree"] is None for r in current[2:])
    assert rows("Comparisons")[0]["status"] == "blocked"
    book.close()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_selected_crest_frames_to_optimization_and_ensemble(analysis, engine):
    root, call = analysis
    request = _example("gaussian", "crest_selection")
    request["engine"] = engine
    path = root / request["source_path"]
    frames = [
        f"2\n {-4.20 + i * 0.001:.6f}\n O 0 0 0\n H {distance} 0 0\n"
        for i, distance in enumerate((0.97, 0.97, 1.00, 1.04))
    ]
    path.write_text("".join(frames))
    params = request["parameters"]
    preview = call(**request)
    assert preview["review_only"] and preview["frame_count"] == 4
    assert preview["selection"]["frame_indices"] == [0, 2, 3]
    assert all("artifact" not in row and row["degeneracy"] is None for row in preview["candidates"])
    assert preview["candidates"][1]["duplicate_of_frame_index"] == 0
    assert preview["candidates"][3]["screening_energy"] == {
        "value": -4.197, "printed": "-4.197000", "unit": "hartree", "unit_source": "caller",
    }
    assert preview["candidates"][2]["frame_sha256"] == hashlib.sha256(frames[2].encode()).hexdigest()
    gaussian = engine == "gaussian"
    resources = dict(nprocshared=1, memory="512MB") if gaussian else dict(nprocs=1, maxcore_mb=512)
    params.update(resources, **(dict(route="# HF/def2-SVP Opt") if gaussian else dict(keywords="HF def2-SVP Opt")))
    request["output_stem"] = "crest-" + engine
    assert call(**request)["review_only"] and not list(root.glob("crest-" + engine + "-*"))
    del params["review_only"]
    params["selection"] = preview["selection"]
    for indices in ([1], [2, 2], [3, 999], [False]):
        params["selection"]["frame_indices"] = indices
        assert call(**request)["blockers"] == ["distinct_reviewed_representatives_required"]
    params["selection"]["frame_indices"] = [3, 2]
    path.write_text("".join(reversed(frames)))
    assert call(**request)["blockers"] == ["candidate_review_revision_mismatch"]
    assert not list(root.glob("crest-" + engine + "-*"))
    path.write_text("".join(frames))
    chosen = call(**request)["candidates"]
    assert [row["frame_index"] for row in chosen] == [3, 2]
    assert len(list(root.glob("crest-" + engine + "-*"))) == 2

    therm = _example(engine, "thermal_correction")
    model = therm["parameters"]
    del model["single_point_model"]
    spec = model["species"]["OH"]
    spec.update(charge=1, multiplicity=3, conformers=[], smiles="[OH+]", rmsd_angstrom=0.005)
    for candidate, distance, degeneracy in zip(chosen, ("1.04", "1.00"), (1, 3), strict=True):
        key = candidate["candidate_id"]
        assert key == preview["candidates"][candidate["frame_index"]]["candidate_id"]
        text = (root / candidate["artifact"]["path"]).read_text()
        assert key in text and distance + "000" in text and "1 3\n" in text

        def write_output(role, identifier, *, distance=distance):
            sample = _outputs(engine, identifier)[0][role]
            sample = sample.replace("0.97", distance).replace("0.7540", "2.0040").replace("0.7500", "2.0000")
            sample = sample.replace("Charge = 0 Multiplicity = 2", "Charge = 1 Multiplicity = 3")
            sample = sample.replace("Charge .... 0", "Charge .... 1").replace("Mult .... 2", "Mult .... 3")
            file = root / (identifier + f"-{role}.out")
            file.write_text(sample)
            return {"path": file.name, "candidate_id": identifier, "engine": engine,
                    "level": "SCF" if engine == "gaussian" else "FINAL"}

        def review(item):
            return call(operation="output_summaries", parameters=dict(
                sources=[item], include_thermal_sources=True,
            ))["rows"][0]["thermal_source"]

        opt = review(write_output(0, key))
        freq_request = _example(engine, "optimized_inputs")
        settings = freq_request["parameters"]
        del settings["single_point_model"]
        settings.update(smiles=params["smiles"], optimization_source=opt)
        follow, = call(**freq_request)["candidates"]
        freq, = follow["artifacts"].values()
        assert "1 3\n" in (root / freq["path"]).read_text()
        thermal = review(write_output(1, follow["candidate_id"]))
        spec["conformers"].append(dict(thermal, degeneracy=degeneracy,
                                      optimization=dict(opt, max_rmsd_angstrom=0.001)))
    result = call(**therm)
    assert result["status"] == "complete", result["conformers"]
    assert [row["weight"] for row in result["conformers"]] == pytest.approx([0.25, 0.75])
    assert [row["optimization"]["candidate_id"] for row in result["conformers"]] == [
        candidate["candidate_id"] for candidate in chosen
    ]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_matched_irc_to_openable_structures_and_pinned_barrier(analysis, engine):
    from chem_compute_core.project_structure_io import read_xyz_record
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import physical_constants

    root, call = analysis
    batch(root, engine)
    request = _example(engine, "irc_barrier")
    request["output_stem"] = "profile-" + engine
    settings = request["parameters"]["prepare"]
    paths = settings.pop("paths")
    minima = settings.pop("minima")
    if engine == "orca":
        settings["parent_atom_map"] = [1, 0, 2]
        settings["irc"].update(atomnos=[8, 6, 1], expected_bonds={"reactant": [[1, 2]], "product": [[0, 2]]})
        for item in (*paths.values(), *minima.values()):
            item["atom_map"] = [1, 0, 2]
    first = call(**request)
    assert {job["task_family"] for job in first["jobs"]} == {"irc"}
    for job in first["jobs"]:
        content = (root / job["input"]["path"]).read_text()
        assert first["input_origin_marker"] in content and "IRC" in content
    assert "reaction_request" not in first and "structures" not in first
    settings["paths"] = paths
    endpoints = call(**request)
    assert {job["task_family"] for job in endpoints["jobs"]} == {"opt_freq"}
    for job in endpoints["jobs"]:
        content = (root / job["input"]["path"]).read_text()
        assert "Opt Freq" in content
        assert ("1.850000" if job["expected_endpoint"] == "product" else "1.080000") in content
    # The user declared forward=product, but this branch returned to the reactant.
    # A trajectory label must not turn a second reactant into a product input.
    duplicate = root / "forward.out"
    original = duplicate.read_text()
    duplicate.write_text(original.replace("1.85", "1.08"))
    repeated = deepcopy(request)
    repeated["output_stem"] = "same-end-" + engine
    bad_end = call(**repeated)
    assert [j["direction"] for j in bad_end["jobs"]] == ["reverse"]
    assert bad_end["directions"]["forward"]["reason"] == "irc_terminal_connectivity_mismatch"
    assert bad_end["directions"]["forward"]["terminal_bonds"] == settings["irc"]["expected_bonds"]["reactant"]
    assert not list(root.glob(repeated["output_stem"] + "-forward*"))
    assert "assignment_candidate" not in bad_end
    reverse = root / "reverse.out"
    before = reverse.read_text()
    reverse.write_text(before.replace("1.08", "1.85"))
    repeated["output_stem"] = "swapped-" + engine
    swapped = call(**repeated)
    assert swapped["jobs"] == [] and not list(root.glob(repeated["output_stem"] + "*"))
    assert swapped["assignment_candidate"] == {"forward": "reactant", "reverse": "product"}
    revised = repeated["parameters"]["prepare"]
    revised["irc"]["expected_assignment"] = swapped["assignment_candidate"]
    resumed = call(**repeated)
    assert {j["direction"]: j["expected_endpoint"] for j in resumed["jobs"]} == swapped["assignment_candidate"]
    revised["minima"] = minima
    reviewed = call(**repeated)
    assert reviewed["endpoint_check"]["assignment"] == swapped["assignment_candidate"]
    assert call(**reviewed["reaction_request"])["status"] == "complete"
    reverse.write_text(before)
    duplicate.write_text(original)
    settings["minima"] = minima
    done = call(**request)
    assert done["status"] == "endpoints_matched" and done["jobs"] == []
    assert not done["scientifically_qualified"]
    reaction = done["reaction_request"]
    assert reaction["operation"] == "reaction_free_energies"
    for role, x in (("reactant", 1.08), ("ts", 1.40), ("product", 1.85)):
        source = reaction["parameters"]["species"][role]["conformers"][0]
        raw = (root / source["path"]).read_bytes()
        assert source["expected_sha256"] == hashlib.sha256(raw).hexdigest()
        assert source["atom_map"] == settings.get("parent_atom_map", [0, 1, 2])
        artifact = done["structures"][role]
        xyz = (root / artifact["path"]).read_bytes()
        assert artifact["sha256"] == hashlib.sha256(xyz).hexdigest()
        atoms, _ = read_xyz_record(xyz, 0)
        assert atoms.numbers.tolist() == settings["irc"]["atomnos"]
        assert atoms.positions[2, 0] == pytest.approx(x)
        assert (atoms.info["charge"], atoms.info["multiplicity"]) == (0, 2)
        assert atoms.info["source_sha256"] == "sha256:" + source["expected_sha256"]
    report = call(**reaction)
    assert report["status"] == "complete", report["conformers"]
    delta = report["reactions"][0]
    kj = physical_constants["Hartree energy"][0] * physical_constants["Avogadro constant"][0] / 1000
    assert delta["delta_g_kj_mol"] == pytest.approx(-0.01 * kj)
    assert delta["forward_barrier_kj_mol"] == pytest.approx(0.02 * kj)
    assert delta["reverse_barrier_kj_mol"] == pytest.approx(0.03 * kj)
    assert report["conformers"][-1]["imaginary_cm1"] == [-100]
    tool = "visualization_scientific_plot"
    path = f"{engine}-levels.plot.json"
    reaction["parameters"]["plot_reaction"] = {"label": "transfer"}
    plotted = call(**reaction, plot_path=path, output_path=f"{engine}-energy.json")
    assert plotted["plot"]["status"] == "saved"
    doc = call(tool=tool, operation="load", path=path)["document"]
    assert "298.15 K" in doc["title"] and "1M" in doc["title"]
    assert doc["y_axis"]["unit"] == "kJ/mol" and len(doc["datasets"]) == 3
    for level, expected in zip(doc["datasets"], [0, .02 * kj, -.01 * kj], strict=True):
        assert [p["y"] for p in level["points"]] == pytest.approx([expected, expected])
        assert level["source"]["analysis_id"] == report["analysis_id"]
        member, = level["source"]["point_sources"]["left"]["members"]
        assert member["sha256"] == hashlib.sha256((root / member["path"]).read_bytes()).hexdigest()
    exported = call(tool=tool, operation="export", path=path, output_stem=engine + "-levels", formats=["svg"])
    assert exported["figure_identity"] == call(tool=tool, operation="validate", document=doc)["figure_identity"]
    assert (root / (engine + "-levels.svg")).stat().st_size > 500
    assert call(**request)["structures"]["ts"]["reused"]
    missing = deepcopy(request)
    del missing["parameters"]["prepare"]["thermal"]["degeneracies"]["ts"]
    assert call(**missing)["blockers"] == ["positive_degeneracy_per_stationary_point_required"]
    settings["thermal"]["irc_min_abs_mode_overlap"] = 0.7
    strict = call(**request)["reaction_request"]
    assert strict["parameters"]["irc_min_abs_mode_overlap"] == 0.7
    assert call(**strict)["reactions"][0]["status"] == "blocked"  # No displacement vectors in these logs.
    changed = root / "product.out"
    changed.write_text(changed.read_text() + "\n")
    stale = call(**reaction, plot_path="stale-level.plot.json")
    assert stale["plot"]["status"] == "blocked" and not (root / "stale-level.plot.json").exists()
    assert stale["reactions"][0]["status"] == "blocked"
    assert "forward_barrier_kj_mol" not in stale["reactions"][0]
    settings["minima"]["product"]["expected_sha256"] = "0" * 64
    blocked = call(**request)
    assert blocked["status"] == "blocked"
    assert "reaction_request" not in blocked and "structures" not in blocked


def _check_mode_seeds(root, call, parent, scene, name):
    engine = parent["engine"]
    params = deepcopy(parent["parameters"]["prepare"])
    params.update(phase="mode_seeds", mode_review=scene["source"],
                  expected_sha256=hashlib.sha256((root / parent["source_path"]).read_bytes()).hexdigest())
    for key in ("max_steps", "paths", "thermal", "minima", "write_stationary_xyz"):
        params.pop(key, None)
    request = dict(parent, output_stem=name, parameters=dict(prepare=params))
    result = call(**request)
    assert result["status"] == "inputs_ready", result
    assert set(j["sign"] for j in result["jobs"]) == {-1, 1}
    assert "reaction_request" not in result and not result["scientifically_qualified"]
    for job in result["jobs"]:
        text = (root / job["input"]["path"]).read_text()
        assert job["task_family"] == "opt_freq" and "direction" not in job
        assert "Opt Freq" in text and "IRC" not in text and "0 2\n" in text
        assert job["candidate_id"] in text
        assert job["atom_map"] == params.get("parent_atom_map", [0, 1, 2])
        assert "NoAutoStart" in text if engine == "orca" else "Guess=Read" not in text
        x = float(next(line for line in text.splitlines() if line.startswith("H ")).split()[1])
        assert x == pytest.approx(1.4 + job["sign"] * scene["source"]["amplitude_angstrom"])
    assert all(j["input"]["reused"] for j in call(**request)["jobs"])
    wrong = deepcopy(request)
    wrong["output_stem"] += "-wrong"
    wrong["parameters"]["prepare"]["mode_review"]["frequency_cm1"] = -101
    assert call(**wrong)["status"] == "blocked"
    assert not list(root.glob(wrong["output_stem"] + "*"))
    _review_mode_minima(root, call, parent, result["jobs"], name)


def _review_mode_minima(root, call, parent, jobs, name):
    """The owner assigned each collected minimum; seed signs do not decide the pathway."""
    endpoint_request = deepcopy(parent)
    options = endpoint_request["parameters"]["prepare"]
    options["write_stationary_xyz"] = False
    sources = []
    gaussian = parent["engine"] == "gaussian"
    roles = ("reactant", "product")  # deliberately not assigned by displacement sign
    for role, job in zip(roles, jobs, strict=True):
        sample = (root / (role + ".out")).read_text()
        output = root / (name + "-" + role + ".out")
        route, body = sample.split("\n", 1)
        if not gaussian:
            body = body.replace("VIBRATIONAL FREQUENCIES", "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
                                "*** SCF CONVERGED AFTER 5 CYCLES ***\nFINAL SINGLE POINT ENERGY -112.5\n"
                                "OPTIMIZATION RUN DONE\nVIBRATIONAL FREQUENCIES")
            body = body.replace("FINAL SINGLE POINT ENERGY -112.5\nTemperature", "Temperature")
        title = job["candidate_id"] if gaussian else "# " + job["candidate_id"]
        text = route + " Opt Freq\n" + title + "\n" + body
        if role == "product":
            # Same file and candidate title, different Opt Freq segment.
            separator = "--Link1--\n" if gaussian else "INPUT FILE\n"
            text = text.replace("-112.47", "-112.49") + separator + text
        output.write_text(text)
        sources.append(dict(job["review_source"], path=output.name, segment_index=int(role == "product")))
    review = call(operation="output_summaries", parameters=dict(sources=sources, include_thermal_sources=True))
    assert review["source_counts"]["available"] == 2, [r.get("reason") for r in review["rows"]]
    options["minima"] = minima = {role: row["thermal_source"] for role, row in zip(roles, review["rows"], strict=True)}
    for ref, job in zip(minima.values(), jobs, strict=True):
        assert ref["atom_map"] == job["atom_map"]
    invalid = dict(sources[0], atom_map=[0, 0, 2])
    malformed = call(operation="output_summaries", parameters=dict(sources=[invalid], include_thermal_sources=True))
    assert malformed["rows"][0]["reason"] == "thermal_atom_map_not_bijective"
    prepared = call(**endpoint_request)
    assert prepared["status"] == "endpoints_matched", [d.get("reason") for d in prepared["directions"].values()]
    ref = minima["product"]
    transfer = prepared["reaction_request"]
    report = call(**transfer)
    assert report["status"] == "complete", report["conformers"]
    assert report["conformers"][1].get("candidate_id") == ref["candidate_id"]
    assert report["conformers"][1]["atom_map"] == jobs[1]["atom_map"]
    ref["candidate_id"] = minima["reactant"]["candidate_id"]
    rejected = call(**endpoint_request)
    assert "reaction_request" not in rejected
    assert rejected["directions"]["forward"]["reason"] == "product_candidate_title_missing_or_mismatched"
    ref["candidate_id"] = jobs[1]["candidate_id"]
    assert report["conformers"][1]["printed_g_hartree"] == pytest.approx(-112.47)
    # Reading the handed-off path directly must not bypass preparation's pins.
    direct = deepcopy(prepared["irc"])
    direct["sources"]["product"]["segment_index"] = 0
    changed = call(operation="irc_endpoints", engine=parent["engine"], parameters=direct)
    assert changed["blockers"] == ["product_segment_revision_mismatch"]
    copied = deepcopy(transfer)
    path = copied["parameters"]["species"]["ts"]["conformers"][0]["irc"]
    path["sources"]["product"]["candidate_id"] = minima["reactant"]["candidate_id"]
    rejected = call(**copied)
    assert rejected["conformers"][-1]["irc"]["blockers"] == ["product_candidate_title_missing_or_mismatched"]
    assert rejected["reactions"][0]["status"] == "blocked"
    ref["segment_index"] = 0
    assert call(**endpoint_request)["directions"]["forward"]["reason"] == "product_segment_revision_mismatch"
    # Legacy source selection without optional pins must still resolve the requested segment.
    minima["product"] = {key: ref[key] for key in ("path", "segment_index", "atom_map")}
    old = call(**endpoint_request)
    assert call(**old["reaction_request"])["conformers"][1]["printed_g_hartree"] == pytest.approx(-112.49)


def _direct_mode_review(root, call, engine):
    request = _example(engine, "mode_seeds")
    options = request["parameters"]["prepare"]
    gaussian = engine == "gaussian"
    solvent = "SCRF=(SMD,Solvent=Water)" if gaussian else "CPCM(Water)"
    path = root / request["source_path"]
    path.write_text((root / "ts.out").read_text().replace("def2-SVP", "def2-SVP " + solvent))
    options["expected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    modes = path if gaussian else root / "ts.hess"
    if not gaussian:
        options["irc_mode_source"]["expected_sha256"] = hashlib.sha256(modes.read_bytes()).hexdigest()
    document = call(operation="import", engine=engine, source_path=modes.name, segment_index=0)["document"]
    scene = call(operation="vibration", document=document, parameters=dict(
        mode_index=options["mode_review"]["mode_index"], amplitude_angstrom=.07, frame_count=4))
    options["mode_review"] = scene["source"]
    result = call(**request)
    assert result["status"] == "inputs_ready" and len(result["jobs"]) == 2, result
    for job in result["jobs"]:
        text = (root / job["input"]["path"]).read_text()
        assert solvent in text and "0 2\n" in text and job["atom_map"] == [1, 0, 2]
        x = float(next(line for line in text.splitlines() if line.strip().startswith("H ")).split()[1])
        assert x == pytest.approx(1.4 + job["sign"] * .07)
    if gaussian:
        task = "read-reviewed-ts"
        saved = call(tool="chem_compute_project_analyze", engine=engine, task_id=task, backend="local",
                     log_path=str(path), workdir=str(root), analysis_kind="log", execute=True)
        assert saved["status"] == "ok", saved.get("blockers")
        assert saved["output_origin"] == "local_import"
        linked = call(operation="import", engine=engine, source_path=modes.name, task_id=task, segment_index=0)["document"]
        recovered = call(operation="from_task", task_id=task)
        assert recovered.get("analysis_id") == linked["analysis_id"], recovered.get("blockers")
        assert recovered["data"]["vibdisps"] == linked["data"]["vibdisps"]
        linked_scene = call(operation="vibration", document=recovered, parameters=dict(
            mode_index=options["mode_review"]["mode_index"], amplitude_angstrom=.07, frame_count=4))
        continuation = deepcopy(request)
        continuation.update(task_id=task, output_stem="reviewed-task")
        continuation["parameters"]["prepare"]["mode_review"] = linked_scene["source"]
        planned = call(**continuation)
        assert planned["status"] == "inputs_ready", planned
        assert planned["source"]["task_id"] == planned["mode_source"]["task_id"] == linked_scene["source"]["task_id"] == task
        assert planned["mode_source"]["sha256"] == options["expected_sha256"]
        assert planned["mode_source"]["task_analysis_id"] == linked["source"]["task_analysis_id"]
        assert [job["sign"] for job in planned["jobs"]] == [1, -1]
        bad_binding = deepcopy(continuation)
        bad_binding["parameters"]["prepare"]["mode_review"]["task_id"] = "different"
        assert call(**bad_binding)["blockers"] == ["reviewed_mode_task_mismatch"]
        del continuation["task_id"]
        assert call(**continuation)["blockers"] == ["reviewed_mode_task_mismatch"]
    strict = deepcopy(request)
    strict["output_stem"] += "-spin"
    checks = strict["parameters"]["prepare"]["irc"]
    checks["spin_tolerance"] = .01
    assert call(**strict)["blockers"] == ["spin_missing_or_outside_tolerance"]
    checks["electronic_model"] = {**options["electronic_model"], "environment": "gas"}
    assert call(**strict)["blockers"] == ["irc_preparation_electronic_model_mismatch"]
    assert not list(root.glob(strict["output_stem"] + "*"))
    options["mode_review"]["analysis_id"] = "analysis." + "0" * 64
    assert call(**request)["blockers"] == ["reviewed_mode_source_revision_mismatch"]


def _signed_gaussian_transfer(analysis):
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        MODES,
        STATIONARY,
        TABLE,
        frame,
    )
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, _ = analysis
    batch(root, "gaussian")
    request = _example("gaussian", "irc_barrier")
    request["output_stem"] = "mode"
    settings = request["parameters"]["prepare"]
    settings["thermal"]["irc_min_abs_mode_overlap"] = 0.9
    header = " #p HF/def2-SVP Opt=(TS,CalcFC) Freq\n -----\n Charge = 0 Multiplicity = 2\n"
    (root / "ts.out").write_text(
        header + frame(1.4).replace("2 7 0", "2 8 0")
        + " SCF Done: E(UHF) = -112.5 A.U.\n Step number 1\n" + TABLE + STATIONARY
        + MODES.replace("2   7 ", "2   8 ") + "Temperature 298.15 Kelvin. Pressure 1.00 Atm.\n"
        "Sum of electronic and thermal Free Energies= -112.44\n" + END
    )
    for role, step in (("forward", "1.41"), ("reverse", "1.39")):
        path = root / f"{role}.out"
        path.write_text(path.read_text().replace("1.4 0 0", "1.4 0.2 0").replace("1.5 0 0", step + " 0.2 0"))
    # The product minimum is deliberately offset from the last path point.
    product = root / "product.out"
    product.write_text(product.read_text().replace("1.85", "1.86"))
    return request


def test_isotope_rate_discovery_and_unassigned_logs(analysis):
    root, call = analysis
    _signed_gaussian_transfer(analysis)
    files = {}
    for mass in (2.014, 1.008):
        for role in ("ts", "reverse", "product", "reactant", "forward"):
            path = root / f"source{len(files)}.out"
            path.write_text(f" AtmWgt= 12.000 15.995 {mass}\n" + (root / f"{role}.out").read_text())
            files[path.stem] = path.name

    def preview(question):
        plan = call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources={"local_outputs": files})
        assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
        return plan.get("analysis_handoff", {})

    for question in ("换氘后反应会慢多少,为什么", "氘代后这一步的速率比是多少?", "H/D KIE"):
        tool = call(tool="chem_compute_list_tools", query=question, detail="index")["tools"][0]
        handoff = preview(question)
        assert tool["name"] == handoff["rate_tool"]["tool"] == "reaction_profile_isotope_rates"
        assert handoff["inventory_only"] and not handoff["comparison_performed"]
    rows = call(**handoff["summary_request"])["rows"]
    assert len(rows) == 10 and all(r["thermal_source"]["expected_sha256"] == r["sha256"] for r in rows)
    assert sorted(r["evidence"]["geometry"]["isotope_masses_amu"][2] for r in rows) == pytest.approx(
        [1.008] * 5 + [2.014] * 5
    )
    for question in ("换氘后红外峰移多少", "氘代会使整体反应速率变慢吗", "氘代可以解释整体选择性吗"):
        assert "rate_tool" not in preview(question)


def test_selectivity_review_tracks_extra_minima_and_verifies_only_one_path(analysis):
    root, call = analysis
    prepare = _signed_gaussian_transfer(analysis)["parameters"]["prepare"]
    # Synthetic second minimum: a distinct bent geometry (three real modes).
    extra = root / "second.out"
    extra.write_text(extra.read_text().replace("1.07 0 0", "1.02 0.35 0").replace(" Frequencies -- 400\n", ""))
    files = {k: k + ".out" for k in ("second", "ts", "product", "reverse", "reactant", "forward")}

    def preview(outputs):
        plan = call(tool="chem_compute_research_orchestrate", research_question="这条路径能解释不同选择性吗",
                    available_resources={"local_outputs": outputs}, execute=True)
        assert not plan["plan"]["steps"] and not plan["side_effects_executed"]
        return plan.get("analysis_handoff", {})

    assert not preview({k: v for k, v in files.items() if k != "product"})
    assert not preview(dict(files, product=files["reactant"]))
    partial = preview({k: v for k, v in files.items() if k != "reverse"})
    assert partial["missing_direction_labels"] == ["reverse"] and not partial["comparison_performed"]
    handoff = preview(files)
    assert handoff["unassigned_sources"] == ["second"] and not handoff["comparison_performed"]
    assert "单一路径不能解释选择性" in handoff["next_action"]
    assert "irc_min_abs_mode_overlap" in handoff["next_action"]
    rows = {row["path"]: row for row in call(**handoff["summary_request"])["rows"]}
    mode, = rows["ts.out"]["imaginary_review"]["modes"]
    assert mode["frequency_cm1"] == -100 and mode["leading_atoms"][0]["element"] == "H"
    assert all(rows[files[k]]["imaginary_review"]["negative_count"] == 0 for k in ("reactant", "product", "second"))
    pins = {k: rows[path]["thermal_source"] for k, path in files.items()}

    # The example independently specifies the species, mapping, unit weights,
    # target bond changes and thermal convention. They are not inferred from filenames.
    request = handoff["reaction_template"]
    params = request["parameters"]
    params["reactions"][0].update(reactants={"reactant": 1}, products={"product": 1})
    params.update(prepare["electronic_model"])
    params.update({k: v for k, v in prepare["thermal"].items() if k not in ("label", "degeneracies")})
    species = params["species"] = {
        role: dict(atomnos=[6, 8, 1], charge=0, multiplicity=2, role="ts" if role == "ts" else "minimum",
                   conformers=[dict(pins[role], degeneracy=1)])
        for role in ("reactant", "product", "ts")
    }
    species["reactant"]["conformers"].append(dict(pins["second"], degeneracy=1))
    ts, = species["ts"]["conformers"]
    blocked = call(**request)
    assert blocked["conformers"][-1]["reason"] == "ts_irc_missing"
    assert "forward_barrier_kj_mol" not in blocked["reactions"][0]

    model = dict(prepare["irc"])
    del model["expected_assignment"]  # Resolve by chemistry rather than a direction label.
    ts["irc"] = dict(model, electronic_model=prepare["electronic_model"], sources={
        key: dict(pins[key], atom_map=[0, 1, 2]) for key in (*handoff["path_sources"], "reactant", "product")
    })
    result = call(**request)
    assert result["status"] == "complete", result["conformers"][-1].get("reason")
    overlap = result["conformers"][-1]["irc_mode_alignment"]["signed_overlap"]
    assert overlap == pytest.approx({"forward": 1, "reverse": -1}, abs=1e-4)
    row, = result["reactions"]
    assert row["irc_sides"][0]["reactants"]["direction"] == "reverse"
    assert row["balance"]["terms"][0]["used"] == 2 and row["included_standard_shift_kj_mol"] == 0
    assert row["forward_barrier_kj_mol"] == pytest.approx(54.228275)
    for key, value in (("temperature_k", 320), ("reference", "1M")):
        changed = call(**dict(request, parameters={**params, key: value}))
        assert "forward_barrier_kj_mol" not in changed["reactions"][0]
    reverse = root / files["reverse"]
    reverse.write_text(reverse.read_text().replace("1.39", "1.41"))
    ts["irc"]["sources"]["reverse"].update(
        next(r["thermal_source"] for r in call(**handoff["summary_request"])["rows"] if r["path"] == reverse.name)
    )
    wrong = call(**request)
    assert wrong["conformers"][-1]["reason"] == "irc_initial_displacements_off_imaginary_mode"
    assert "forward_barrier_kj_mol" not in wrong["reactions"][0]


def test_barrier_requires_opposite_initial_steps_when_mode_overlap_requested(analysis):
    root, call = analysis
    request = _signed_gaussian_transfer(analysis)
    # The explicit gate must run before preparing either endpoint, not just
    # after optimizing twice and assembling a thermal barrier.
    pending = deepcopy(request)
    pending["output_stem"] = "preview-mode"
    del pending["parameters"]["prepare"]["minima"]
    reverse = root / "reverse.out"
    valid = reverse.read_text()
    reverse.write_text(valid.replace("1.39", "1.41"))
    failed = call(**pending)
    assert not failed["jobs"] and not list(root.glob("preview-mode*"))
    assert failed["mode_check"]["reason"] == "irc_initial_displacements_off_imaginary_mode"
    reverse.write_text(valid)
    lone = deepcopy(pending)
    del lone["parameters"]["prepare"]["paths"]["reverse"]
    started = call(**lone)
    assert [(j["task_family"], j["direction"]) for j in started["jobs"]] == [("irc", "reverse")]
    assert started["directions"]["forward"]["status"] == "awaiting_opposite_irc"
    prepared = call(**pending)
    assert len(prepared["jobs"]) == 2 and "reaction_request" not in prepared
    assert prepared["mode_check"]["signed_overlap"] == pytest.approx({"forward": 1, "reverse": -1}, abs=1e-4)
    scene = call(**prepared["vibration_request"])
    assert scene["source"]["frequency_cm1"] == -100
    _check_mode_seeds(root, call, request, scene, "signed-gaussian")
    _direct_mode_review(root, call, "gaussian")
    gate = call(**request)
    assert gate["status"] == "endpoints_matched", gate
    assert "1.860000" in (root / gate["structures"]["product"]["path"]).read_text()
    report = call(**gate["reaction_request"])
    assert report["status"] == "complete", report["conformers"][-1]
    vibration = report["conformers"][-1]["vibration_request"]
    assert vibration["parameters"]["mode_index"] == 0
    vibration["parameters"]["frame_count"] = 4
    movie = call(**vibration)
    assert movie["source"]["frequency_cm1"] == -100
    assert [frame[2][0] for frame in movie["frames"]] == pytest.approx([1.4, 1.5, 1.4, 1.3])
    overlap = report["conformers"][-1]["irc_mode_alignment"]["signed_overlap"]
    assert overlap == pytest.approx({"forward": 1, "reverse": -1}, abs=1e-4)
    reverse = root / "reverse.out"
    reverse.write_text(reverse.read_text().replace("1.39", "1.41"))
    wrong = call(**call(**request)["reaction_request"])
    assert wrong["conformers"][-1]["reason"] == "irc_initial_displacements_off_imaginary_mode"
    assert "forward_barrier_kj_mol" not in wrong["reactions"][0]


def _mode_hess(linear):
    from ase.units import Bohr

    mode = 5 if linear else 6
    y = 0 if linear else .2
    lines = [
        "$charge", "0", "$multiplicity", "2", "$act_energy", "-112.5", "$actual_temperature", "298.15",
        "$atoms", "3", "C 12.011 0 0 0", f"O 15.999 {2.8 / Bohr:.10f} 0 0", f"H 1.008 {1.4 / Bohr:.10f} {y / Bohr:.10f} 0",
        "$vibrational_frequencies", "9",
    ]
    lines.extend(f"{i} {f}" for i, f in enumerate([0] * mode + [-100] + ([200] if linear else []) + [300, 400]))
    lines.extend(["$normal_modes", "9 9"])
    for block in (range(5), range(5, 9)):
        lines.append(" ".join(map(str, block)))
        for i in range(9):
            # Synthetic coordinate basis: the negative mode points along the transferring H's x axis.
            row = [int(i == {mode: 6, 6: mode}.get(j, j)) for j in block]
            lines.append(" ".join(map(str, [i, *row])))
    return "\n".join([*lines, "$end", ""])


@pytest.mark.parametrize("linear", [True, False])
def test_orca_companion_supplies_only_the_missing_ts_direction(analysis, linear):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, "orca")
    reverse = root / "reverse.out"
    reverse.write_text(reverse.read_text().replace("1.5", "1.3"))
    output = root / "ts.out"
    masses = (" NO LB ZA FRAG MASS X Y Z\n 0 C 6.0000 0 12.011 0 0 0\n"
              " 1 O 8.0000 0 15.999 0 0 0\n 2 H 1.0000 0 1.008 0 0 0\n\n")
    output.write_text(masses + output.read_text())
    mode = 5 if linear else 6
    if not linear:
        for path in (output, reverse, root / "forward.out"):
            text = path.read_text().replace("5: -100", "5: 0").replace("6: 200", "6: -100")
            for x in ("1.3", "1.4", "1.5"):
                text = text.replace(f"H {x} 0 0", f"H {x} 0.2 0")
            path.write_text(text)
    original = _mode_hess(linear)
    hess = root / "ts.hess"
    hess.write_text(original)
    imported = call(operation="import", engine="orca", source_path=hess.name)
    digest = imported["document"]["source"]["sha256"]
    request = _example("orca", "irc_barrier")
    prepare = request["parameters"]["prepare"]
    prepare["write_stationary_xyz"] = False
    if not linear:
        prepare["parent_atom_map"] = [1, 0, 2]
        prepare["irc"].update(atomnos=[8, 6, 1], expected_bonds={"reactant": [[1, 2]], "product": [[0, 2]]})
        for item in (*prepare["paths"].values(), *prepare["minima"].values()):
            item["atom_map"] = [1, 0, 2]
    prepare["thermal"].update(irc_min_abs_mode_overlap=0.9,
                              irc_mode_source={"path": hess.name, "expected_sha256": digest})
    preview = deepcopy(request)
    preview["output_stem"] = f"preview-{mode}"
    del preview["parameters"]["prepare"]["minima"]
    early = call(**preview)
    assert len(early["jobs"]) == 2 and early["mode_check"]["source_mode_index"] == mode
    assert call(**early["vibration_request"])["atomnos"] == prepare["irc"]["atomnos"]
    bound = call(**request)["reaction_request"]
    report = call(**bound)
    ts = report["conformers"][-1]
    assert report["status"] == "complete", ts
    assert ts["irc_mode_source"] == dict(path=hess.name, sha256=digest, role="displacements_only")
    assert ts["irc_mode_alignment"]["signed_overlap"] == pytest.approx({"forward": 1, "reverse": -1}, abs=.001)
    assert ts["printed_g_hartree"] == -112.44 and ts["electronic_hartree"] == -112.5
    workbook = f"orca-mode-{mode}.xlsx"
    call(operation="export_data", document=report, format="xlsx", output_path=workbook)
    book = load_workbook(root / workbook, read_only=True)
    headings, _, _, values = book["Conformers"].values
    exported = dict(zip(headings, values, strict=True))
    assert json.loads(exported["irc_mode_source"]) == ts["irc_mode_source"]
    vibration = json.loads(exported["vibration_request"])
    book.close()
    assert ts["imaginary_modes"][0]["mode_index"] == 0 and vibration["parameters"]["mode_index"] == mode
    vibration["parameters"]["frame_count"] = 4
    scene = call(**vibration)
    assert scene["source"]["frequency_cm1"] == -100
    assert scene["atomnos"] == prepare["irc"]["atomnos"]
    _check_mode_seeds(root, call, request, scene, f"signed-orca-{mode}")
    if linear:
        _direct_mode_review(root, call, "orca")
    assert [frame[2][0] for frame in scene["frames"]] == pytest.approx([1.4, 1.5, 1.4, 1.3])
    assert all(frame[:2] == scene["frames"][0][:2] for frame in scene["frames"])
    direct = call(operation="vibration", document=imported["document"],
                  parameters=dict(mode_index=0, amplitude_angstrom=.1, frame_count=4))
    assert direct["source"]["frequency_cm1"] == 0
    changed = deepcopy(vibration)
    changed["parameters"]["mode_index"] = 0
    assert call(**changed)["reason"] == "vibration_source_or_mode_mismatch"
    member = bound["parameters"]["species"]["ts"]["conformers"][0]
    text = output.read_text()
    output.write_text("Number of active constraints ... 1\n" + text)
    assert call(**vibration)["reason"] == "vibration_witness_revision_mismatch"
    revised = deepcopy(bound)
    revised["parameters"]["species"]["ts"]["conformers"][0]["expected_sha256"] = hashlib.sha256(
        output.read_bytes()).hexdigest()
    constrained = call(**revised)["conformers"][-1]
    assert constrained["reason"] == "unconstrained_transition_state_required" and "vibration_request" not in constrained
    output.write_text(text)
    hess.write_text(original + "\n")
    assert call(**vibration)["reason"] == "vibration_source_or_mode_mismatch"
    assert call(**bound)["conformers"][-1]["reason"] == "orca_hess_source_revision_mismatch"
    stale = call(**preview)
    assert stale["mode_check"]["reason"] == "orca_hess_source_revision_mismatch" and not stale["jobs"]
    for old, new, reason in [
        ("$multiplicity\n2", "$multiplicity\n4", "orca_hess_electronic_state_unconfirmed"),
        ("C 12.011", "C 13.011", "orca_hess_masses_unconfirmed"),
        ("7 300", "7 310", "orca_hess_frequency_inventory_mismatch"),
        ("-112.5", "-121.5", "orca_hess_electronic_energy_hartree_mismatch"),
        ("298.15", "310.15", "orca_hess_temperature_mismatch"),
        ("C 12.011 0 0 0", "C 12.011 0 0 1", "imaginary_displacement_frame_mismatch"),
    ]:
        hess.write_text(original.replace(old, new))
        member["irc_mode_source"]["expected_sha256"] = hashlib.sha256(hess.read_bytes()).hexdigest()
        blocked = call(**bound)
        assert blocked["conformers"][-1]["reason"] == reason
        assert "forward_barrier_kj_mol" not in blocked["reactions"][0]
    hess.write_text(original)
    output.write_text(output.read_text().replace("Final Gibbs free energy ... -112.44 Eh\n", ""))
    no_thermal = call(**call(**request)["reaction_request"])
    assert no_thermal["status"] == "blocked"
    assert "forward_barrier_kj_mol" not in no_thermal["reactions"][0]


@pytest.fixture(scope="module")
def vibrational_temperatures(analysis):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    ambient = batch(root, "gaussian")["parameters"]
    ambient["species"].pop("ts")
    ambient["reactions"][0].pop("ts")
    warm = deepcopy(ambient)
    warm["temperature_k"] = 350
    for species in warm["species"].values():
        for conf in species["conformers"]:
            path = root / conf["path"]
            intensity = 9 if path.name == "second.out" else 5
            raw = path.read_text().replace(
                " Frequencies -- 100 200 300\n", f" Frequencies -- 100 200 300\n IR Inten -- {intensity} 0 0\n Raman Activ -- 8 0 0\n"
            ).replace(" Frequencies -- 400\n", " Frequencies -- 400\n IR Inten -- 0\n Raman Activ -- 0\n").replace(
                "Normal termination", " AtmWgt= 12.000000 15.994915 1.007825\n"
                "Sum of electronic and thermal Enthalpies= -112.42\nNormal termination"
            )
            path.write_text(raw)
            conf["path"] = "warm-" + path.name
            if path.name == "second.out":
                raw = raw.replace("-112.46", "-112.459")
            (root / conf["path"]).write_text(raw.replace("298.15", "350.00"))
    receipt = call(operation="reaction_free_energies", output_path="temperatures.json", parameters={"cases": [
        dict(id="ambient", engine="gaussian", parameters=ambient),
        dict(id="warm", engine="gaussian", parameters=warm),
    ]})
    return receipt


def test_weighted_ir_plot_matches_thermal_table_and_export(analysis, vibrational_temperatures):
    from scipy.constants import Boltzmann, physical_constants

    root, call = analysis
    receipt = vibrational_temperatures
    args = _example("gaussian", "temperature_ir_plot")
    bindings = args["parameters"]["weighted"]
    for binding in bindings:
        binding["reaction_sha256"] = receipt["sha256"]
    report = call(**args)
    assert all(group["status"] == "available" for group in report["weighted"]), report["weighted"]
    tool = "visualization_scientific_plot"
    plot = call(tool=tool, operation="load", path=args["plot_path"])["document"]
    assert plot["x_axis"]["reverse"] and plot["x_axis"]["unit"] == "cm^-1"
    assert plot["y_axis"]["unit"] == "(km/mol)/(cm^-1)"
    ratio = 3 * math.exp(-.001 * physical_constants["Hartree energy"][0] / (Boltzmann * 350))
    weights = [.75, ratio / (1 + ratio)]
    data = call(operation="export_data", document=report, format="xlsx", output_path="spectral-check.xlsx")
    assert data["sha256"] == hashlib.sha256((root / "spectral-check.xlsx").read_bytes()).hexdigest()
    book = load_workbook(root / "spectral-check.xlsx", read_only=True)
    table = list(book["Weighted curves"].values)[1:]
    headings, *members = book["Weighted members"].values
    evidence = [dict(zip(headings, row, strict=True)) for row in members]
    assert [m["degeneracy"] for m in evidence] == [1, 3, 1, 3]
    assert [m["case_id"] for m in evidence] == ["ambient", "ambient", "warm", "warm"]
    assert evidence[-1]["thermal_path"] == "warm-second.out" and evidence[-1]["source_path"] == "second.out"
    assert evidence[-1]["spectral_case_id"] == "ambient" and evidence[-1]["temperature_k"] == 350
    assert evidence[-1]["g_hartree"] - evidence[-2]["g_hartree"] == pytest.approx(.001)
    assert evidence[-1]["weight"] == pytest.approx(weights[-1])
    book.close()
    assert len(table) == 202
    for i, (group, series) in enumerate(zip(report["weighted"], plot["datasets"], strict=True)):
        assert f"{group['temperature_k']:g} K" in series["label"]
        assert bindings[i]["case_id"] in series["label"]
        meta = series["source"]["spectrum_parameters"]
        assert meta["scale_factor"] == .97 and meta["spectral_case_id"] == "ambient"
        assert meta["temperature_k"] == (298.15, 350)[i]
        assert series["source"]["source_sha256"] == receipt["sha256"]
        assert [m["weight"] for m in meta["members"]] == pytest.approx([1 - weights[i], weights[i]])
        assert [m["path"] for m in meta["members"]] == ["reactant.out", "second.out"]
        assert meta["members"][0]["sticks"][0]["weight"] == 5
        assert series["raw_sticks"][0]["frequency_cm1"] == 100
        assert series["sticks"][0]["x"] == 97
        assert series["sticks"][0]["y"] == pytest.approx((1 - weights[i]) * 5)
        total = 5 + 4 * weights[i]
        assert sum(s["intensity_km_mol"] for s in series["raw_sticks"]) == pytest.approx(total)
        for j, (p, q) in enumerate(zip(series["points"], group["points"], strict=True)):
            x, y = p["x"], p["y"]
            assert (x, y) == (q["x"], q["y"])
            assert table[i * 101 + j] == pytest.approx((i, x, y))
            kernel = math.sqrt(4 * math.log(2) / math.pi) / 15 * math.exp(-4 * math.log(2) * ((x - 97) / 15)**2)
            assert y == pytest.approx(total * kernel, rel=1e-10, abs=1e-14)

    checked = call(tool=tool, operation="validate", document=plot)
    exported = call(tool=tool, operation="export", path=args["plot_path"], output_stem="population", formats=["svg"])
    assert exported["figure_identity"] == checked["figure_identity"]
    _check_svg_curves(root / "population.svg", table)
    # Change only the selected temperature from its unscaled physical sticks.
    path = args["plot_path"]
    current, untouched = plot["datasets"]
    updated = call(tool=tool, operation="process", path=path, dataset_id=current["dataset_id"],
                   processing=dict(fwhm_cm1=20, frequency_scale=.95, samples=121))
    assert updated["status"] == "saved", updated
    reloaded = call(tool=tool, operation="load", path=path)
    altered, second = reloaded["document"]["datasets"]
    assert second == untouched and altered["raw_sticks"] == current["raw_sticks"]
    assert altered["y_unit"] == second["y_unit"] == "(km/mol)/(cm^-1)"
    assert altered["processing"]["peak_shape"] == "lorentzian"
    assert altered["sticks"][0]["x"] == 95 and len(altered["points"]) == 121
    intensity = sum(s["intensity_km_mol"] for s in current["raw_sticks"])
    for point in altered["points"]:
        expected = intensity / (10 * math.pi) / (1 + ((point["x"] - 95) / 10) ** 2)
        assert point["y"] == pytest.approx(expected)
    invalid = call(tool=tool, operation="process", path=path, dataset_id=current["dataset_id"],
                   processing=dict(normalize=True))
    assert invalid["blockers"] == ["normalize_all_overlay_datasets_to_matching_units"]
    assert call(tool=tool, operation="load", path=path)["sha256"] == reloaded["sha256"]
    # Stale populations cannot silently fall back to the unweighted input traces.
    bindings[1]["reaction_sha256"] = "0" * 64
    args["plot_path"] = "stale.plot.json"
    stale = call(**args)
    assert stale["plot"]["status"] == "blocked" and "revision_mismatch" in stale["plot"]["reason"]
    assert not (root / args["plot_path"]).exists()
    args["parameters"]["plot_series"] = "sources"
    args["parameters"]["detail"] = "full"
    args["plot_path"] = "sources.plot.json"
    raw = call(**args)
    original = call(tool=tool, operation="load", path=args["plot_path"])["document"]
    first = original["datasets"][0]
    assert first["points"][12]["y"] == raw["rows"][0]["points"][12]["y"]
    assert first["points"][12]["y"] != report["weighted"][0]["points"][12]["y"]
    assert first["raw_sticks"][0]["frequency_cm1"] == 100 and first["sticks"][0]["x"] == 97

    # A single unweighted spectrum may be processed from the original modes
    # at a fresh scale, not by rescaling the already shifted stick centers.
    single = "single.plot.json"
    call(operation="spectra_batch", parameters={"sources": args["parameters"]["sources"][:1]}, plot_path=single)
    changed = call(tool=tool, operation="process", path=single, dataset_id="ir",
                   processing=dict(frequency_scale=.95, samples=101, fwhm_cm1=15))
    assert changed["status"] == "saved", changed
    updated, = call(tool=tool, operation="load", path=single)["document"]["datasets"]
    assert updated["raw_sticks"][0]["frequency_cm1"] == 100 and updated["sticks"][0]["x"] == 95


def _check_svg_curves(path, table):
    """Recover both polylines in the same SVG axes (including the reversed wavenumber)."""
    import re
    import xml.etree.ElementTree as ET

    paths = ET.parse(path).iter("{http://www.w3.org/2000/svg}path")
    curves = [re.findall(r"[ML]\s+([\d.]+)\s+([\d.]+)", node.get("d", "")) for node in paths]
    curves = [curve for curve in curves if len(curve) == 101]
    assert len(curves) == 2
    right, left = float(curves[0][0][0]), float(curves[0][-1][0])
    bottom, top = float(curves[0][-1][1]), float(curves[0][12][1])
    assert right > left and bottom > top
    for (x, y), (_, freq, signal) in zip(curves[0] + curves[1], table, strict=True):
        assert (right - float(x)) / (right - left) == pytest.approx((freq - 50) / 400, abs=1e-7)
        assert (bottom - float(y)) / (bottom - top) == pytest.approx(signal / table[12][2], abs=1e-7)


def test_pinned_table_selects_only_requested_ensemble_modes(analysis, vibrational_temperatures):
    from scipy.constants import Boltzmann, Planck, c

    root, call = analysis
    request = _example("gaussian", "thermal_table_ir")
    spec = request["parameters"]["ensemble"]
    spec["reaction_sha256"] = vibrational_temperatures["sha256"]
    report = call(**request)
    assert report["processed_spectra"] == report["parsed_segments"] == 2
    assert [row["path"] for row in report["rows"]] == ["reactant.out", "second.out"]
    assert [s["temperature_k"] for s in report["weighted"]] == [350, 298.15]
    doc = call(tool="visualization_scientific_plot", operation="load", path=request["plot_path"])["document"]
    assert ["warm" in d["label"] for d in doc["datasets"]] == [True, False]
    for series, group in zip(doc["datasets"], report["weighted"], strict=True):
        assert [p["y"] for p in series["points"]] == [p["y"] for p in group["points"]]
    table = json.loads((root / "temperatures.json").read_bytes())
    ambient = table["runs"][0]
    for row in report["rows"]:
        conf = ambient["conformers"][row["case"]]
        assert row["request"]["expected_sha256"] == conf["sha256"]
        assert row["request"]["segment_index"] == conf["segment_index"]
    # Raman must reuse parsing but recalculate the Stokes factor per temperature.
    raman = deepcopy(spec)
    raman.update(kind="raman")
    raman["options"].pop("bounds")
    raman["options"].update(laser_wavelength_nm=532, activity_convention="static")
    result = call(operation="spectra_batch", parameters=dict(ensemble=raman), plot_path="thermal-raman.plot.json")
    assert result["parsed_segments"] == 2 and result["processed_spectra"] == 4
    assert result["plot"]["status"] == "saved"
    for row, t in zip(result["rows"], [350, 350, 298.15, 298.15], strict=True):
        assert row["parameters"]["bounds"] == pytest.approx([22, 463])
        factor = -math.expm1(-Planck * c * 100 * 100 / (Boltzmann * t))
        assert row["sticks"][0]["weight"] == pytest.approx((1e7 / 532 - 100)**4 * 8 / (100 * factor))
    assert [s["status"] for s in result["weighted"]] == ["available", "available"]

    single = root / "one-temperature.json"
    single.write_text(json.dumps(ambient))
    one = {k: v for k, v in spec.items() if k not in ("case_ids", "spectral_case_id")}
    one.update(reaction_path=single.name, reaction_sha256=hashlib.sha256(single.read_bytes()).hexdigest())
    item, = call(operation="spectra_batch", parameters=dict(ensemble=one))["weighted"]
    assert item["points"] == report["weighted"][1]["points"]
    ambient["conformers"][0]["status"] = "blocked"
    single.write_text(json.dumps(ambient))
    one["reaction_sha256"] = hashlib.sha256(single.read_bytes()).hexdigest()
    for bad, reason in (
        (dict(spec, reaction_sha256="f" * 64), "revision_mismatch"),
        (dict(spec, case_ids=["missing"]), "explicit_unique"),
        ({k: v for k, v in spec.items() if k != "spectral_case_id"}, "explicit_unique"),
        (one, "complete_thermochemical_ensemble_required"),
    ):
        rejected = call(operation="spectra_batch", parameters=dict(ensemble=bad), plot_path="invalid-thermal.plot.json")
        assert rejected["status"] == "blocked" and reason in rejected["blockers"][0], rejected
    assert not (root / "invalid-thermal.plot.json").exists()
    path = root / "second.out"
    raw = path.read_bytes()
    try:
        path.write_bytes(raw + b"\n")
        stale = call(operation="spectra_batch", parameters=dict(ensemble=spec), plot_path="changed.plot.json")
        assert stale["rows"][1]["reason"] == "spectral_source_revision_mismatch"
        assert stale["plot"]["status"] == "blocked" and not (root / "changed.plot.json").exists()
    finally:
        path.write_bytes(raw)


def test_pinned_orca_table_retains_printed_modes_in_plot(analysis):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    folder = root / "orca-populations"
    folder.mkdir()
    args = batch(folder, "orca")
    model = args["parameters"]
    model["species"].pop("ts")
    model["reactions"][0].pop("ts")
    for species in model["species"].values():
        for conf in species["conformers"]:
            conf["path"] = f"{folder.name}/{conf['path']}"
    for name, signal in (("reactant.out", 5), ("second.out", 9)):
        path = folder / name
        table = """IR SPECTRUM
-----------

Mode   freq       eps      Int      T**2         TX        TY        TZ
      cm**-1   L/(mol*cm) km/mol    a.u.
---------------------------------------------------------------------
""" + "".join(f"{i}: {n}.00 0.0001 {signal if i == 5 else 0}.0 0.1 ( 0.0 0.0 0.0 )\n"
              for i, n in enumerate([100, 200, 300, 400], 5))
        raman = "RAMAN SPECTRUM\nMode freq (cm**-1) Activity Depolarization\n"
        # The thermal modes are complete but one conformer lacks its final Raman activity.
        raman += "".join(f"{i}: {n}.00 {8 if i == 5 else 0}.0 0.5\n"
                         for i, n in enumerate([100, 200, 300, 400], 5) if i != 8 or name != "second.out")
        raw = path.read_text().replace("NORMAL MODES\n", "NORMAL MODES\n" + table + "\n" + raman + "\n")
        path.write_text(raw.replace("400.00", "410.00") if name == "second.out" else raw)
    request = _example("orca", "thermal_table_ir")
    receipt = call(**args, output_path=request["parameters"]["ensemble"]["reaction_path"])
    assert "sha256" in receipt, receipt
    request["parameters"]["ensemble"]["reaction_sha256"] = receipt["sha256"]
    report = call(**request)
    assert report["plot"]["status"] == "saved", report["plot"]
    doc = call(tool="visualization_scientific_plot", operation="load", path=request["plot_path"])["document"]
    series, = doc["datasets"]
    assert (series["points"][0]["x"], series["points"][-1]["x"]) == pytest.approx((22, 472.7))
    members = series["source"]["spectrum_parameters"]["members"]
    assert [m["sticks"][0]["mode_index"] for m in members] == [5, 5]
    assert [m["weight"] for m in members] == pytest.approx([.25, .75])
    assert sum(s["y"] for s in series["sticks"] if s["x"] == 97) == pytest.approx(8)
    # Explicit ranges are display choices, not a request to infer missing peaks.
    request.pop("plot_path")
    request["parameters"]["ensemble"]["options"]["bounds"] = [70, 150]
    explicit = call(**request)
    group, = explicit["weighted"]
    assert (group["points"][0]["x"], group["points"][-1]["x"]) == (70, 150)

    spec = request["parameters"]["ensemble"]
    spec["kind"] = "raman"
    spec["options"].update(bounds=[50, 450], laser_wavelength_nm=532, activity_convention="static")
    partial = call(**request, plot_path="partial-raman.plot.json")
    assert partial["rows"][1]["omitted"] == [
        dict(mode_index=8, frequency_cm1=410, reason="unreported_raman_activity"),
    ]
    group, = partial["weighted"]
    assert group["status"] == "blocked" and group["incomplete_member"] == {"case": 1, "conformer": 1}
    assert partial["plot"]["status"] == "blocked" and not (root / "partial-raman.plot.json").exists()

    # An actual printed zero restores coverage; pin the newly reviewed thermal output.
    path = folder / "second.out"
    path.write_text(path.read_text().replace("7: 300.00 0.0 0.5", "7: 300.00 0.0 0.5\n8: 410.00 0.0 0.5"))
    spec["reaction_path"] = "orca-revised.json"
    spec["reaction_sha256"] = call(**args, output_path=spec["reaction_path"])["sha256"]
    complete = call(**request, plot_path="full-raman.plot.json")
    assert complete["plot"]["status"] == "saved"
    assert complete["rows"][1]["sticks"][-1]["activity_angstrom4_dalton"] == 0
    assert complete["weighted"][0]["status"] == "available"


def test_large_population_xlsx_preserves_all_binding_rows(analysis):
    root, call = analysis
    # Synthetic tabular fixture: the member JSON overflows one Excel cell.
    members = [
        dict(case=i, conformer=i, weight=.01, processing_id=f"{i:064x}",
             source_sha256="b" * 64, segment_index=0, thermal_sha256="c" * 64, thermal_segment_index=1)
        for i in range(100)
    ]
    assert len(json.dumps(members)) > 32767
    doc = {"schema_version": "molecular.spectra.v1", "rows": [], "weighted": [
        dict(status="available", members=members, species="A"),
        dict(status="blocked", reason="unavailable", request=dict(species="B", members=members[:1])),
    ]}
    call(operation="export_data", document=doc, format="xlsx", output_path="many-populations.xlsx")
    book = load_workbook(root / "many-populations.xlsx", read_only=True)
    header, summary, _ = book["Weighted spectra"].values
    assert json.loads(summary[header.index("members")]) == {
        "sheet": "Weighted members", "ensemble": 0, "count": 100,
    }
    header, *records = book["Weighted members"].values
    assert [row[header.index("processing_id")] for row in records[:-1]] == [m["processing_id"] for m in members]
    rejected = dict(zip(header, records[-1], strict=True))
    assert rejected["status"] == "requested_not_applied" and rejected["weight"] is None
    assert rejected["reason"] == "unavailable" and rejected["species"] == "B"
    book.close()


def test_imported_hess_raw_ir_and_raman_are_reusable(analysis):
    root, call = analysis
    hess = root / "spectral.hess"
    frequencies = [0] * 5 + [100]
    hess.write_text("\n".join([
        "$atoms", "2", "O 15.999 0 0 0", "H 1.008 1.8 0 0", "$vibrational_frequencies", "6",
        *(f"{i} {f}" for i, f in enumerate(frequencies)), "$ir_spectrum", "6",
        *(f"{f} 0 {7 if f else 0} 0 0 0" for f in frequencies),
        "$raman_spectrum", "# Wavenumber Activity Depolarization", "6",
        *(f"{f} {8 if f else 0} 0.34" for f in frequencies), "$end", "",
    ]))
    call(operation="import", engine="orca", source_path=hess.name, output_path="spectral.json")
    tool = "visualization_scientific_plot"
    for kind in ("ir", "raman"):
        plot = f"{kind}-single.plot.json"
        options = dict(scale_factor=.97, fwhm=15, samples=101)
        if kind == "raman":
            options.update(laser_wavelength_nm=532, temperature_k=298.15, activity_convention="static")
            assert _example("orca", "hess_raman")["parameters"] == options
        result = call(operation=kind, path="spectral.json", parameters=options, plot_path=plot)
        series, = call(tool=tool, operation="load", path=plot)["document"]["datasets"]
        assert series["source"]["source_sha256"] == hashlib.sha256(hess.read_bytes()).hexdigest()
        assert "partial" not in series["label"]
        assert series["sticks"][0]["point_id"] == "5" and series["sticks"][0]["x"] == 97
        assert [p["y"] for p in series["points"]] == [p["y"] for p in result["points"]]
        if kind == "ir":
            assert series["raw_sticks"] == [dict(mode_index=5, frequency_cm1=100, intensity_km_mol=7)]
            call(tool=tool, operation="process", path=plot, dataset_id=kind,
                 processing=dict(frequency_scale=.95, samples=101, fwhm_cm1=15))
            changed, = call(tool=tool, operation="load", path=plot)["document"]["datasets"]
            assert changed["sticks"][0]["x"] == 95
        else:
            line, = series["source"]["spectrum_parameters"]["raw_sticks"]
            assert (line["frequency_cm1"], line["activity_angstrom4_dalton"], line["depolarization_ratio"]) == (100, 8, .34)
            assert line["weight"] != 8
            call(operation="export_data", document=result, format="xlsx", output_path="single-raman.xlsx")
            book = load_workbook(root / "single-raman.xlsx", read_only=True)
            keys, values = book["Sticks"].values
            assert dict(zip(keys, values, strict=True))["activity_angstrom4_dalton"] == 8
            settings = dict(list(book["Processing"].values)[1:])
            assert json.loads(settings["source"])["path"] == hess.name
            assert settings["stick_unit"] == "relative Stokes intensity"
            book.close()


def test_uv_raw_transitions_survive_density_changes_but_not_ignored_scales(analysis):
    from chem_compute_core.molecular_analysis import EV_NM, WAVENUMBER_EV, result_document, spectrum
    from test_molecular_spectra import GAUSS

    root, call = analysis
    (root / "uv.log").write_text(GAUSS)
    source = dict(path="uv.log", engine="gaussian", method="B3LYP", basis="def2-SVP",
                  kind="uv_vis", fwhm=.2, options=dict(axis="nm", bounds=[250, 500], samples=51))
    args = dict(operation="spectra_batch", parameters=dict(sources=[source], cache_projections=True))
    view = call(**args)["rows"][0]
    source["options"]["wavelength_density"] = True
    result = call(**args, plot_path="density.plot.json")
    ds, = call(tool="visualization_scientific_plot", operation="load", path="density.plot.json")["document"]["datasets"]
    assert ds["y_unit"] == "f/nm" and ds["stick_unit"] == "f"
    assert [s["point_id"] for s in ds["sticks"]] == ["2", "3"]
    raw = ds["source"]["spectrum_parameters"]["raw_sticks"]
    assert raw == view["sticks"] == result["rows"][0]["sticks"]
    assert raw[0]["weight"] == .1234 and raw[0]["energy_cm1"] == pytest.approx(3 / WAVENUMBER_EV)
    assert "printed_wavenumber_cm1" not in raw[0]
    for point, previous in zip(ds["points"], view["points"], strict=True):
        assert point["y"] == pytest.approx(previous["y"] * EV_NM / previous["x"]**2)
    source["options"]["scale_factor"] = .97
    rejected = call(**args, plot_path="invalid-uv.plot.json")
    assert rejected["rows"][0]["reason"] == "uv_vis_vibrational_scale_unsupported"
    assert not (root / "invalid-uv.plot.json").exists()
    doc = result_document({"etenergies": [25000, 30000], "etoscs": [.5]}, engine="orca", source={"path": "td.out"})
    with pytest.raises(ValueError, match="uv_vis_vibrational_scale_unsupported"):
        spectrum(doc, kind="uv_vis", fwhm=.2, scale_factor=.97)
    single = call(operation="uv_vis", document=doc, parameters=dict(fwhm=.2), plot_path="direct-uv.plot.json")
    assert single["sticks"][0]["energy_cm1"] == 25000
    direct, = call(tool="visualization_scientific_plot", operation="load",
                   path="direct-uv.plot.json")["document"]["datasets"]
    assert direct["source"]["data_status"] == "partial"
    assert direct["source"]["spectrum_parameters"]["stick_id_field"] == "index"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_barrier_composite_roundtrip(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import physical_constants

    root, call = analysis
    batch(root, engine)
    request = _example(engine, "irc_composite")
    settings = request["parameters"]["prepare"]
    solvation = " SCRF=(SMD,Solvent=Water)" if engine == "gaussian" else " CPCM(Water)"
    for name in ("ts", "reactant", "product", "forward", "reverse"):
        path = root / (name + ".out")
        path.write_text(path.read_text().replace("def2-SVP", "def2-SVP" + solvation))
    ready = call(**request)
    assert ready["status"] == "endpoints_matched", ready
    assert len(ready["jobs"]) == 3, list(ready)
    levels = {"reactant": (1.08, -112.60), "ts": (1.4, -112.59), "product": (1.85, -112.62)}
    probe = deepcopy(request)
    probe["parameters"]["prepare"]["single_point_model"]["environment"] = "gas"
    invalid = call(**probe)
    assert invalid["single_points"]["status"] == "blocked" and not invalid["jobs"]
    assert "comparison_request" not in ready and "reaction_request" in ready
    review = _example(engine, "thermal_sources")
    sources = review["parameters"]["sources"] = []
    roles = []
    for job in ready["jobs"]:
        role = job["role"]
        roles.append(role)
        x, value = levels[role]
        assert job["task_family"] == "sp" and job["atom_map"] == [1, 0, 2]
        text = (root / job["input"]["path"]).read_text()
        assert f"{x:.6f}" in text and job["candidate_id"] in text and solvation in text
        assert "MP2" in text and "def2-TZVP" in text and "0 2\n" in text
        (_, _, sample), geometry, _ = _outputs(engine, job["candidate_id"])
        if engine == "gaussian":
            assert "%chk" not in text
            frame = geometry.replace("1 8 0 0 0 0", "1 6 0 0 0 0\n 2 8 0 2.8 0 0").replace(
                "2 1 0 0.97", f"3 1 0 {x}")
            route = next(line for line in text.splitlines() if line.startswith("#"))
        else:
            assert "NoAutoStart" in text
            frame = geometry.replace(" O 0 0 0", " C 0 0 0\n O 2.8 0 0").replace("0.97", str(x))
            route = text.splitlines()[0]
        file = root / f"{role}-sp.out"
        sample = sample.replace(geometry, frame).replace("-75.2", str(value)).replace("-75.0", "-112.5")
        file.write_text(route + "\n" + sample.split("\n", 1)[1])
        sources.append(dict(job["review_source"], path=file.name))
    summaries = call(**review)
    assert summaries["source_counts"] == {"available": 3, "blocked": 0}, summaries["rows"]
    refs = settings["single_points"] = {role: row["thermal_source"]
                                         for role, row in zip(roles, summaries["rows"], strict=True)}
    swap = refs.pop("ts")
    missing = call(**request)
    assert [job["role"] for job in missing["jobs"]] == ["ts"] and "comparison_request" not in missing
    assert missing["jobs"][0]["input"]["reused"]
    refs["ts"] = refs["reactant"]
    assert call(**request)["single_points"]["reason"] == "reviewed_stationary_sp_source_required:ts"
    refs["ts"] = swap
    done = call(**request)
    assert done["jobs"] == [] and done["single_points"]["status"] == "ready_for_comparison"
    comparison = done["comparison_request"]
    result = call(**comparison, plot_path=f"{engine}-corrected.plot.json")
    assert result["plot"]["status"] == "blocked"  # cases require explicit selection
    difference, = result["comparisons"]
    assert difference["status"] == "compared", result["runs"][1]["conformers"]
    kj = physical_constants["Hartree energy"][0] * physical_constants["Avogadro constant"][0] / 1000
    for key, change in (("right_minus_left_kj_mol", -.02), ("forward_barrier_shift_kj_mol", .01),
                        ("reverse_barrier_shift_kj_mol", .03)):
        assert difference[key]["transfer"] == pytest.approx(change * kj)
    comparison["parameters"]["plot_reaction"] = dict(label="transfer", case_id="corrected")
    drawn = call(**comparison, plot_path=f"{engine}-corrected.plot.json")
    assert drawn["plot"]["status"] == "saved"
    plot = call(tool="visualization_scientific_plot", operation="load", path=f"{engine}-corrected.plot.json")["document"]
    assert "SP MP2/def2-TZVP" in plot["title"] and "corrected" in plot["title"]
    assert plot["datasets"][1]["points"][0]["y"] == pytest.approx(.03 * kj)
    comparison["parameters"]["plot_reaction"] = dict(label="transfer", compare=["thermal", "corrected"])
    paired_path = f"{engine}-paired.plot.json"
    assert call(**comparison, plot_path=paired_path)["plot"]["status"] == "saved"
    overlay = call(tool="visualization_scientific_plot", operation="load", path=paired_path)["document"]
    assert "SP MP2/def2-TZVP" in overlay["title"]
    assert [overlay["datasets"][i]["points"][0]["y"] for i in (1, 4)] == pytest.approx([.02 * kj, .03 * kj])
    assert overlay["datasets"][4]["source"]["output_identity"]["ts-sp.out"]["sha256"] == refs["ts"]["expected_sha256"]
    witness = overlay["datasets"][4]["source"]
    member, = witness["point_sources"]["left"]["members"]
    assert member["state"] == [0, 2] and member["atom_map"] == [1, 0, 2]
    paths = {row["role"]: row for row in member["irc_witnesses"]}
    assert set(paths) == {"reactant", "product", "forward", "reverse"}
    assert paths["forward"]["match"] == "product" and paths["reverse"]["match"] == "reactant"
    assert paths["forward"]["rmsd_angstrom"]["product"] <= paths["forward"]["max_rmsd_angstrom"]
    assert "first_angstrom" not in paths["forward"]
    for row in paths.values():
        expected = hashlib.sha256((root / row["path"]).read_bytes()).hexdigest()
        assert row["sha256"] == expected == witness["output_identity"][row["path"]]["sha256"]
    workbook = f"{engine}-difference.xlsx"
    call(operation="export_data", document=result, format="xlsx", output_path=workbook)
    book = load_workbook(root / workbook, read_only=True)
    keys, values = book["Comparisons"].values
    summary = dict(zip(keys, values, strict=True))
    assert json.loads(summary["reverse_barrier_shift_kj_mol"]) == difference["reverse_barrier_shift_kj_mol"]
    columns, *records = book["IRC"].values
    assert len(records) == 8
    for record in records:
        proof = dict(zip(columns, record, strict=True))
        expected = paths[proof["role"]]
        assert proof["id"] in ("thermal", "corrected")
        assert proof["status"] == "matched" and proof["temperature_k"] == 298.15
        assert proof["segment_sha256"] == expected["segment_sha256"]
        assert json.loads(proof["atom_map"]) == [1, 0, 2]
        assert proof["match"] == expected.get("match")
        assert proof["ts_path"] == "ts.out"
    book.close()
    altered = deepcopy(comparison)
    altered["parameters"]["cases"][1]["parameters"]["target"] = "1atm"
    assert call(**altered)["comparisons"][0]["reason"] == "single_point_thermal_sources_or_conditions_differ"
    rejected = deepcopy(comparison)
    edited = rejected["parameters"]["cases"][1]["parameters"]["species"]["ts"]["conformers"][0]
    edited["irc"]["sources"]["forward"]["expected_sha256"] = "0" * 64
    incomplete = call(**rejected)
    partial = f"{engine}-rejected.xlsx"
    call(operation="export_data", document=incomplete, format="xlsx", output_path=partial)
    book = load_workbook(root / partial, read_only=True)
    columns, *records = book["IRC"].values
    last = dict(zip(columns, records[-1], strict=True))
    assert last["status"] == "blocked" and last["id"] == "corrected" and last["role"] == "forward"
    assert last["match"] is None and json.loads(last["blockers"]) == ["forward_source_revision_mismatch"]
    book.close()
    ts = root / "ts-sp.out"
    original = ts.read_text()
    ts.write_text(original + "\n")
    stale = call(**comparison)
    assert stale["comparisons"][0]["status"] == "blocked"
    assert stale["runs"][0]["status"] == "complete" and stale["runs"][1]["status"] == "blocked"
    ts.write_text(original.replace("1.4 ", "1.85 "))
    bad = call(**review)["rows"][roles.index("ts")]["thermal_source"]
    refs["ts"] = bad
    wrong = call(**call(**request)["comparison_request"])
    assert wrong["runs"][1]["conformers"][-1]["reason"] == "single_point_geometry_mismatch"
    assert wrong["comparisons"][0]["status"] == "blocked"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_independent_frequency_from_ts_and_endpoint_optimization(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, engine)
    request = _example(engine, "irc_barrier")
    request["output_stem"] = f"split-{engine}"
    settings = request["parameters"]["prepare"]
    settings["parent_atom_map"] = [1, 0, 2]
    settings["irc"].update(atomnos=[8, 6, 1], expected_bonds={"reactant": [[1, 2]], "product": [[0, 2]]})
    for item in (*settings["paths"].values(), *settings["minima"].values()):
        item["atom_map"] = [1, 0, 2]
    settings["write_stationary_xyz"] = False
    reviews = _example(engine, "thermal_sources")
    spec = reviews["parameters"]["sources"][0]
    reviews["parameters"]["sources"] = []
    expected = {}
    for role in ("ts", "product"):
        path = root / f"{role}.out"
        source = path.read_text()
        if engine == "gaussian":
            optimized = source.split(" Frequencies")[0].replace("def2-SVP", "def2-SVP " + (
                "Opt=(TS,CalcFC)" if role == "ts" else "Opt"))
            optimized += " SCF Done: E(UHF) = -112.5\nNormal termination of Gaussian\n"
            frequency = source.replace("Optimization completed.\nStationary point found.\n", "")
        else:
            optimized = source.split("VIBRATIONAL FREQUENCIES")[0].replace(
                "def2-SVP", "def2-SVP " + ("OptTS" if role == "ts" else "Opt"))
            optimized += ("FINAL ENERGY EVALUATION AT THE STATIONARY POINT\nFINAL SINGLE POINT ENERGY -112.5\n"
                          "OPTIMIZATION RUN DONE\n****ORCA TERMINATED NORMALLY****\n")
            frequency = source.replace("THE OPTIMIZATION HAS CONVERGED\n", "")
        opt = root / f"{role}-opt.out"
        opt.write_text(optimized)
        expected[role] = frequency
        reviews["parameters"]["sources"].append(dict(spec, path=opt.name))
    summaries = call(**reviews)
    assert summaries["source_counts"]["available"] == 2, summaries["rows"]
    saddle, product = [dict(row["thermal_source"], max_rmsd_angstrom=.001) for row in summaries["rows"]]
    settings["minima"]["product"] = {"optimization": product, "atom_map": [1, 0, 2]}
    missing = call(**request)
    assert len(missing["jobs"]) == 1, missing["directions"]
    endpoint, = missing["jobs"]
    assert endpoint["task_family"] == "freq" and endpoint["expected_endpoint"] == "product"
    assert "reaction_request" not in missing and "structures" not in missing
    manual = _example(engine, "irc_opt_frequency")
    manual["parameters"]["prepare"]["optimization"] = saddle
    job, = call(**manual)["jobs"]
    assert job["role"] == "ts" and job["task_family"] == "freq"
    assert (job["charge"], job["multiplicity"]) == (0, 2)
    assert job["spin_check"]["observed"] is None
    # Already pinned: no duplicate source path/index needed for this job.
    once = {k: v for k, v in manual.items() if k not in ("source_path", "segment_index")}
    repeated, = call(**once)["jobs"]
    assert repeated["input"]["sha256"] == job["input"]["sha256"]
    assert call(**once, source_path="other.log")["blockers"] == ["optimization_source_selection_mismatch"]
    conflict = deepcopy(once)
    conflict["parameters"]["prepare"]["optimization"]["task_id"] = "old"
    assert call(**conflict, task_id="new")["blockers"] == ["optimization_task_selection_mismatch"]
    changed = deepcopy(manual)
    changed["parameters"]["prepare"]["irc"]["multiplicity"] = 4
    assert call(**changed)["blockers"] == ["optimization_electronic_state_mismatch"]
    wrong = deepcopy(request)
    wrong["parameters"]["prepare"]["minima"]["product"]["optimization"] = saddle
    assert call(**wrong)["directions"]["forward"]["reason"] == "optimized_geometry_does_not_match_irc_endpoint"
    for item in (endpoint, job):
        role = item["role"]
        assert item["atom_map"] == [1, 0, 2]
        content = (root / item["input"]["path"]).read_text()
        assert item["candidate_id"] in content and "Freq" in content and "0 2\n" in content
        assert "Opt" not in content and "IRC" not in content
        assert ("1.850000" if role == "product" else "1.400000") in content
        path = root / f"{role}-freq.out"
        route = next(line for line in content.splitlines() if line.startswith("#" if engine == "gaussian" else "!"))
        title = ("\n " if engine == "gaussian" else "# ") + item["candidate_id"]
        path.write_text(route + "\n" + title + "\n" + expected[role].split("\n", 1)[1])
        reviews["parameters"]["sources"] = [dict(item["review_source"], path=path.name)]
        ref = call(**reviews)["rows"][0]["thermal_source"]
        if role == "ts":
            request["source_path"] = ref.pop("path")
            request["segment_index"] = ref.pop("segment_index")
            settings.update(ref, optimization=saddle)
        else:
            settings["minima"]["product"].update(ref)
    matched = call(**request)
    assert matched["status"] == "endpoints_matched" and matched["jobs"] == [], matched
    handoff = matched["reaction_request"]
    report = call(**handoff)
    assert report["status"] == "complete", report["conformers"]
    assert report["conformers"][-1]["candidate_id"] == job["candidate_id"]
    assert report["conformers"][-1]["optimization"]["path"] == saddle["path"]
    assert report["conformers"][1]["candidate_id"] == endpoint["candidate_id"]
    replay = dict(operation="irc_endpoints", engine=engine, parameters={
        **matched["irc"], "path_scene": dict(direction="forward", path_frame_index=1),
    })
    view = call(**replay)
    assert view["status"] == "matched", view["blockers"]
    assert view["path_scene"]["document"]["source"]["witnesses"]["product"]["optimization"]["path"] == product["path"]
    # Keep the standalone product valid. The TS witness has its own source pins
    # and must be checked even when both requests reuse the same parsed files.
    stale_witness = deepcopy(handoff)
    path_spec = stale_witness["parameters"]["species"]["ts"]["conformers"][0]["irc"]
    path_spec["sources"]["product"]["optimization"]["expected_segment_sha256"] = "0" * 64
    wrong_path = call(operation="irc_endpoints", engine=engine, parameters=path_spec)
    assert wrong_path["blockers"] == ["optimization_segment_revision_mismatch"]
    wrong_barrier = call(**stale_witness)
    assert wrong_barrier["reactions"][0]["status"] == "blocked"
    assert wrong_barrier["conformers"][-1]["irc"]["blockers"] == wrong_path["blockers"]
    path_spec["sources"]["product"]["optimization"] = {**product, "candidate_id": "different-product"}
    wrong_candidate = call(**stale_witness)
    assert wrong_candidate["reactions"][0]["status"] == "blocked"
    assert wrong_candidate["conformers"][-1]["irc"]["blockers"] == ["optimization_candidate_title_missing_or_mismatched"]
    assert call(**handoff)["reactions"][0]["status"] == "complete"
    settings["minima"]["product"]["expected_segment_sha256"] = "0" * 64
    wrong = call(**request)
    assert wrong["directions"]["forward"]["reason"] == "frequency_segment_revision_mismatch"
    assert "reaction_request" not in wrong
    product_opt = root / product["path"]
    product_opt.write_text(product_opt.read_text() + "\n")
    assert call(**handoff)["reactions"][0]["status"] == "blocked"
    changed = call(**replay)
    assert changed["status"] == "blocked" and changed["path_scene"]["status"] == "blocked"
    assert "document" not in changed["path_scene"]


def test_same_endpoints_with_distinct_ts_shift_only_the_barriers(analysis):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import physical_constants

    root, call = analysis
    batch(root, "gaussian")
    search = _example("gaussian", "irc_barrier")
    search["parameters"]["prepare"]["write_stationary_xyz"] = False
    cases = []
    for label in ("first", "second"):
        if label == "second":
            source = root / "ts.out"
            search["source_path"] = "new-ts.out"
            (root / search["source_path"]).write_text(source.read_text().replace("-112.44", "-112.435"))
        request = call(**search)["reaction_request"]
        cases.append(dict(id=label, engine="gaussian", parameters=request["parameters"]))
    pair = ["first", "second"]
    request = dict(operation="reaction_free_energies", plot_path="alternatives.plot.json", parameters=dict(
        cases=cases, compare=[pair], plot_reaction=dict(label="transfer", compare=pair),
    ))
    report = call(**request)
    difference, = report["comparisons"]
    assert difference["right_minus_left_kj_mol"] == {"transfer": 0}
    shift = .005 * physical_constants["Hartree energy"][0] * physical_constants["Avogadro constant"][0] / 1000
    assert difference["forward_barrier_shift_kj_mol"]["transfer"] == pytest.approx(shift)
    assert difference["reverse_barrier_shift_kj_mol"]["transfer"] == pytest.approx(shift)
    assert report["plot"]["status"] == "saved"
    tool = "visualization_scientific_plot"
    plot = call(tool=tool, operation="load", path=request["plot_path"])["document"]
    assert len(plot["datasets"]) == 6
    for i, run in enumerate(report["runs"]):
        levels = plot["datasets"][i*3:i*3+3]
        assert [points["points"][0]["y"] for points in levels] == pytest.approx([
            0, run["reactions"][0]["forward_barrier_kj_mol"], run["reactions"][0]["delta_g_kj_mol"],
        ])
        assert levels[1]["source"]["analysis_id"] == run["analysis_id"]
        assert levels[1]["source"]["point_sources"]["left"]["case_id"] == pair[i]
    assert "first (left) vs second (right)" in plot["title"]
    assert not plot["style"]["show_legend"] and len(plot["annotations"]) == 6
    for level, label in zip(plot["datasets"], plot["annotations"], strict=True):
        point = level["points"][0]
        assert label["dataset_id"] == level["dataset_id"]
        assert label["text"] == f"{point['y']:+.2f}"
        assert label["x"] == point["x"] and point["y"] < label["y"] < plot["y_axis"]["bounds"][1]
    assert plot["datasets"][1]["points"][1]["x"] < plot["datasets"][4]["points"][0]["x"]
    exported = call(tool=tool, operation="export", path=request["plot_path"], output_stem="route-pair", formats=["svg"])
    assert exported["figure_identity"] == call(tool=tool, operation="validate", document=plot)["figure_identity"]
    svg = (root / "route-pair.svg").read_text()
    assert all(label["text"] in svg for label in plot["annotations"])
    reversed_selection = deepcopy(request)
    reversed_selection["parameters"]["plot_reaction"]["compare"] = pair[::-1]
    reversed_selection["plot_path"] = "wrong-pair.plot.json"
    assert call(**reversed_selection)["plot"]["status"] == "blocked"
    # Endpoint identity is a separate requirement from balanced net stoichiometry.
    alternate = root / "alternate-product.out"
    alternate.write_text((root / "product.out").read_text().replace("-112.47", "-112.48"))
    search["parameters"]["prepare"]["minima"]["product"]["path"] = alternate.name
    cases[1]["parameters"] = call(**search)["reaction_request"]["parameters"]
    request["plot_path"] = "other-endpoints.plot.json"
    blocked = call(**request)
    comparison, = blocked["comparisons"]
    assert comparison["status"] == "compared" and "forward_barrier_shift_kj_mol" not in comparison
    assert comparison["skipped_barriers"] == ["transfer"]
    assert comparison["barrier_comparison_reason"] == "different_endpoint_ensembles"
    assert blocked["plot"]["status"] == "blocked" and not (root / request["plot_path"]).exists()


def test_orca_analyzed_output_supplies_task_arrays_only_from_the_saved_revision(analysis):
    root, call = analysis
    engine = "orca"
    task = "orca-task-arrays"
    log = root / "read-oh.out"
    raw = _outputs(engine, "a" * 64)[0][0]
    log.write_text(raw)
    receipt = call(tool="chem_compute_project_analyze", engine=engine, task_id=task, backend="local",
                   log_path=str(log), workdir=str(root), analysis_kind="log", execute=True)
    assert receipt["status"] == "ok", receipt.get("blockers")
    args = dict(operation="from_task", task_id=task)
    document = call(**args)
    assert document.get("data", {}).get("atomnos") == [8, 1], document.get("blockers")
    assert document["source"]["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert document["source"]["task_id"] == task
    assert call(**args, segment_index=1)["blockers"] == ["task_segment_mismatch"]
    assert call(**args, source_path="elsewhere.out")["blockers"] == ["task_output_identity_mismatch"]
    log.write_text(raw.replace("0.97", "1.14"))
    assert call(**args)["blockers"] == ["task_output_identity_mismatch"]


def test_from_task_uses_stored_arrays_but_never_guesses_between_outputs(tmp_path):
    from types import SimpleNamespace

    from chem_compute_ops.project_analysis import ProjectAnalysisService

    saved = {"bytes": 11, "sha256": "a" * 64}
    parsed = dict(segment=0)
    record = dict(context=dict(engine="orca", workdir=str(tmp_path)), output_origin="local_import",
                  operation_results=dict(analyze=dict(analysis_result=parsed)),
                  output_identity={"one.out": saved, "two.out": saved})
    service = ProjectAnalysisService(SimpleNamespace(root=tmp_path), read_task=lambda _: record)
    request = dict(operation="from_task", task_id="reviewed")
    with pytest.raises(ValueError, match="task_complete_scientific_arrays_unavailable"):
        service.execute(request)
    # Pre-existing analyzed arrays are self contained; no filesystem is needed.
    parsed["cclib"] = {"data": {"atomcoords": [[[0., 0., 0.]]], "atomnos": [2]}}
    assert service.execute(request)["result"]["data"]["atomnos"] == [2]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_path_and_minima_recovered_from_analyzed_tasks(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    project = root / ("task-path-" + engine)
    project.mkdir()
    batch(project, engine)
    request = _example(engine, "irc_barrier")
    options = request["parameters"]["prepare"]
    options["write_stationary_xyz"] = False
    del request["source_path"]
    roles = {**options["paths"], **options["minima"]}
    for role in ("ts", *roles):
        log = project / (role + ".out")
        if engine == "orca":
            body = log.read_text().replace("FINAL SINGLE POINT ENERGY -112.5\nTemperature", "Temperature")
            body = body.replace("VIBRATIONAL FREQUENCIES", "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
                                "*** SCF CONVERGED AFTER 5 CYCLES ***\nFINAL SINGLE POINT ENERGY -112.5\n"
                                "OPTIMIZATION RUN DONE\nVIBRATIONAL FREQUENCIES")
            log.write_text(body)
        task = engine + "-path-" + role
        receipt = call(tool="chem_compute_project_analyze", engine=engine, task_id=task, backend="local",
                       log_path=str(log), workdir=str(project), analysis_kind="log", execute=True)
        assert receipt["status"] == "ok", (role, receipt.get("blockers"))
        if role == "ts":
            request["task_id"] = task
        else:
            del roles[role]["path"]
            roles[role]["task_id"] = task
    response = call(**request)
    assert response["status"] == "endpoints_matched", response.get("directions", response)
    assert not response["jobs"]
    assert call(**response["reaction_request"])["status"] == "complete"

    assert response["source"]["task_id"] == request["task_id"]
    assert response["directions"]["forward"]["endpoint_source"]["task_id"] == roles["product"]["task_id"]
    assert response["directions"]["reverse"]["path_source"]["task_id"] == roles["reverse"]["task_id"]
    assert response["source_reads"] == 5
    pending = deepcopy(request)
    del pending["parameters"]["prepare"]["minima"]
    pending["output_stem"] = engine + "-task-review"
    prepared = call(**pending)
    assert {job["expected_endpoint"] for job in prepared["jobs"]} == {"reactant", "product"}
    roles["product"]["segment_index"] = 1
    assert call(**request)["directions"]["forward"]["reason"] == "task_segment_mismatch"
    del roles["product"]["segment_index"]
    revised = project / "product.out"
    revised.write_text(revised.read_text().replace("-112.47", "-112.49"))
    blocked = call(**request)
    assert blocked["directions"]["forward"]["reason"] == "irc_preparation_source_revision_mismatch"
    assert not blocked["jobs"] and "reaction_request" not in blocked


def test_irc_iteration_plot_keeps_displaced_orca_points_separate_from_the_ts(analysis):
    from packages.chem_compute_ops.tests.test_molecular_irc import request
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, "orca")
    comparison = request("orca")
    comparison["parameters"]["electronic_model"] = dict(method="HF", basis="def2-SVP", environment="gas")
    comparison["plot_path"] = "orca-iterations.plot.json"
    trajectories = {}
    values = {}
    for role, letter, label, finish in (("forward", "F", "forward", 1.85), ("reverse", "B", "backward", 1.08)):
        output = root / (role + ".out")
        trajectory = root / f"{role}_IRC_{letter}_trj.xyz"
        values[role] = [-112.499, -112.5] if letter == "F" else [-112.498, -112.505]
        trajectory.write_text("".join(
            f"3\nCoordinates from ORCA-job {role}_IRC_{letter} E {energy-.0000002:.7f}\nC 0 0 0\nO 2.8 0 0\nH {x} 0 0\n"
            for x, energy in zip((1.5 if letter == "F" else 1.3, finish), values[role], strict=True)
        ))
        trajectories[role] = trajectory
        output.write_text(
            output.read_text().split("IRC STEP 1")[0]
            + f"Storing {label} trajectory in .... {trajectory.name}\n"
            + "Iteration   E(Eh) dE(kcal/mol) max(|G|) RMS(G)\n"
            + f"0 {values[role][0]} 0 0.01 0.001\n1 {values[role][1]} -0.6 0.001 0.0003\n"
            + "*** THE IRC HAS CONVERGED ***\n****ORCA TERMINATED NORMALLY****\n"
        )
    report = call(**comparison)
    assert report["status"] == "matched", report
    assert report["plot"]["status"] == "saved"
    tool = "visualization_scientific_plot"
    graph = call(tool=tool, operation="load", path=comparison["plot_path"])["document"]
    assert graph["kind"] == "scatter" and graph["y_axis"]["unit"] == "Eh"
    assert graph["y_axis"]["tick_labels"]
    assert all(float(value) < -112.49 for value in graph["y_axis"]["tick_labels"].values())
    assert len(graph["datasets"]) == 2
    for dataset in graph["datasets"]:
        role = dataset["dataset_id"]
        assert [p["x"] for p in dataset["points"]] == [0, 1]
        assert [p["y"] for p in dataset["points"]] == values[role]
        assert report["assignment"][role] in dataset["label"]
        source = dataset["source"]
        row = source["point_sources"][dataset["points"][0]["point_id"]]
        assert row["xyz_frame_index"] == 0 and row["path_frame_index"] == 1
        assert row["xyz_energy_hartree"] == pytest.approx(values[role][0] - 2e-7, abs=1e-10)
        assert row["energy_hartree"] == values[role][0]
        trajectory = trajectories[role]
        digest = hashlib.sha256(trajectory.read_bytes()).hexdigest()
        assert source["output_identity"][trajectory.name]["sha256"] == digest
    exported = call(tool=tool, operation="export", path=comparison["plot_path"], output_stem="irc-profile", formats=["svg"])
    assert exported["figure_identity"] == call(tool=tool, operation="validate", document=graph)["figure_identity"]
    prepare = _example("orca", "irc_barrier")
    prepare.update(plot_path="orca-verified.plot.json", output_stem="orca-iteration-study")
    prepare["parameters"]["path_scene"] = dict(direction="reverse", path_frame_index=1)
    checked = call(**prepare)
    assert checked["plot"]["status"] == "saved"
    scene = checked["path_scene"]["document"]
    assert [frame[2][0] for frame in scene["frames"]] == [1.4, 1.3, 1.08]
    origin, displaced, last = scene["source"]["path_frames"]
    assert "energy_hartree" not in origin and origin["kind"] == "origin"
    assert displaced["iteration"] == 0 and displaced["path_frame_index"] == scene["frame_index"]
    assert displaced["energy_hartree"] == values["reverse"][0]
    assert last["energy_hartree"] == values["reverse"][1]
    assert scene["source"]["trajectory"]["path"] == trajectories["reverse"].name
    thermal = call(**checked["reaction_request"])
    assert thermal["status"] == "complete"
    workbook = "irc-iterations.xlsx"
    call(operation="export_data", document=thermal, format="xlsx", output_path=workbook)
    book = load_workbook(root / workbook, read_only=True)
    headings, *rows = book["IRC iterations"].values
    assert len(rows) == 4
    for entry in rows:
        point = dict(zip(headings, entry, strict=True))
        assert point["energy_hartree"] == values[point["role"]][point["iteration"]]
        assert point["xyz_path"] == trajectories[point["role"]].name
        assert point["path_frame_index"] == point["xyz_frame_index"] + 1
    book.close()
    comparison["plot_path"] = "unsupported-iterations.plot.json"
    without_model = deepcopy(comparison)
    del without_model["parameters"]["electronic_model"]
    assert call(**without_model)["plot"]["status"] == "blocked"
    raw = trajectories["reverse"].read_text()
    trajectories["reverse"].write_text(raw.replace("-112.4980002", "-115.0000000"))
    mismatch = call(**comparison)
    assert mismatch["blockers"] == ["reverse_trajectory_energy_mismatch"]
    assert mismatch["plot"]["status"] == "blocked"
    batch(root, "orca")
    plain = call(**comparison)
    assert plain["status"] == "matched" and plain["plot"]["status"] == "blocked"
    assert not (root / comparison["plot_path"]).exists()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_matched_irc_scene_reuses_actual_direction_frames_and_mapped_atom_order(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_irc import request
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, engine)
    check = request(engine)
    params = check["parameters"]
    params["electronic_model"] = dict(method="HF", basis="def2-SVP", environment="gas")
    params["atomnos"] = [1, 6, 8]
    params["expected_bonds"] = {"reactant": [[0, 1]], "product": [[0, 2]]}
    for spec in params["sources"].values():
        spec["atom_map"] = [2, 0, 1]
    original = call(**check)
    assert original["status"] == "matched"
    assert "path_scene" not in original
    assert "frames" not in original["records"]["forward"]
    params["path_scene"] = dict(direction="forward", path_frame_index=1)
    report = call(**check)
    scene = report["path_scene"]["document"]
    assert scene["atomnos"] == [1, 6, 8]
    assert scene["frame_index"] == 1
    assert [frame[0][0] for frame in scene["frames"]] == [1.4, 1.5, 1.85]
    assert scene["frames"][-1] == report["records"]["forward"]["last_angstrom"]
    source = scene["source"]
    assert source["endpoint"] == "product"
    assert source["atom_map"] == [2, 0, 1]
    assert source["multiplicity"] == 2 and source["electronic_model"] == params["electronic_model"]
    assert source["path_frames"][0]["kind"] == "origin"
    assert source["path_frames"][1]["printed_point"] == 1
    assert source["sha256"] == original["records"]["forward"]["sha256"]
    path = f"{engine}-branch.scene.json"
    assert call(operation="save", path=path, document=scene)["status"] == "saved"
    assert call(operation="load", path=path)["document"] == scene
    view = call(operation="render", path=path, output_stem=f"{engine}-path-frame", formats=["svg"])
    assert view["scene_identity"] == report["path_scene"]["scene_identity"]
    params["path_scene"]["path_frame_index"] = 3
    assert call(**check)["path_scene"]["status"] == "blocked"
    params["path_scene"]["path_frame_index"] = 1
    params["sources"]["reverse"]["expected_sha256"] = original["records"]["reverse"]["sha256"]
    reverse = root / "reverse.out"
    reverse.write_text(reverse.read_text().replace("1.5", "1.35"))
    stale = call(**check)
    assert stale["status"] == "blocked"
    assert "document" not in stale["path_scene"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_batch_summary_reopens_analyzed_tasks_without_guessing_log_or_segment(analysis, engine):
    root, call = analysis
    project = root / ("summary-" + engine)
    project.mkdir()
    (opt, _, _), _, _ = _outputs(engine, "8" * 64)
    log = project / "opt.out"
    log.write_text(opt)
    task = "summary-" + engine
    receipt = call(tool="chem_compute_project_analyze", engine=engine, task_id=task, backend="local",
                   log_path=str(log), workdir=str(project), analysis_kind="log", execute=True)
    assert receipt["status"] == "ok", receipt.get("blockers")
    review = _example(engine, "thermal_sources")
    level = review["parameters"]["sources"][0]["level"]
    listing = call(tool="chem_compute_project_tasks", view="results", task_ids=[task, task + "-not-found"])
    assert listing["missing_task_ids"] == [task + "-not-found"]
    listed, = listing["tasks"]
    assert listed["task_id"] == task and listed.get("analysis_id"), sorted(listed)
    source = dict(task_id=listed["task_id"], analysis_id=listed["analysis_id"], level=level)
    stale_selection = call(operation="output_summaries", parameters=dict(
        sources=[dict(source, analysis_id="previous-analysis"), dict(source, calculation_id="other")],
        include_thermal_sources=True,
    ))
    assert stale_selection["source_counts"] == {"available": 0, "blocked": 2}
    assert all(row["reason"] == "task_analysis_identity_mismatch" and "thermal_source" not in row
               for row in stale_selection["rows"])
    alternate = project / "other.out"
    alternate.write_text(opt)
    explicit = dict(source, engine=engine, path=alternate.relative_to(root).as_posix())
    review["parameters"].update(workers=2, sources=[
        source, explicit, dict(source, task_id=task+"-absent"),
        dict(source, engine="gaussian" if engine == "orca" else "orca"),
        dict(source, segment_index=2), dict(source, expected_sha256="0"*64),
    ])
    report = call(**review)
    good, wrong_path, absent, wrong_engine, wrong_segment, wrong_hash = report["rows"]
    assert wrong_path["status"] == "blocked", wrong_path
    assert good["status"] == "available", good
    assert good["task_id"] == task and good["engine"] == engine
    assert good["path"] == log.relative_to(root).as_posix()
    assert good["thermal_source"]["expected_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert absent["reason"] == "analyzed_project_task_required"
    assert wrong_engine["reason"] == "task_engine_mismatch"
    assert wrong_segment["reason"] == "task_segment_mismatch"
    assert wrong_hash["reason"] == "task_output_identity_mismatch"
    assert report["source_counts"] == {"available": 1, "blocked": 5}
    followup = _example(engine, "optimized_inputs")
    followup["output_stem"] = task + "-followup"
    followup["parameters"]["optimization_source"] = good["thermal_source"]
    options = dict(followup["parameters"], charge=0, multiplicity=2)
    del options["optimization_source"]
    review["parameters"]["optimization_review"] = {engine: options}
    review["output_stem"] = followup["output_stem"]
    analyzed = call(**review)
    assert analyzed["optimization_counts"] == {"ready": 1, "blocked": 5}
    output = task + "-review.xlsx"
    call(operation="export_data", document=analyzed, format="xlsx", output_path=output)
    book = load_workbook(root / output, read_only=True)
    header, good_row, wrong_row, *_ = book["Optimization review"].values
    assert good_row[header.index("task_id")] == task
    assert wrong_row[header.index("reason")] == "task_output_identity_mismatch"
    assert not wrong_row[header.index("followup_request")]
    book.close()
    verified = analyzed["rows"][0]["optimization"]["followup_request"]
    assert verified["parameters"]["optimization_source"] == good["thermal_source"]
    candidate, = call(**verified)["candidates"]
    assert candidate["multiplicity"] == 2
    saved = call(**review, output_path=task + "-review.json")
    replay = _example(engine, "selected_optimized_inputs")
    replay.update(source_path=saved["path"], output_stem=followup["output_stem"])
    replay["parameters"]["optimization_selection"].update(outputs=[1], expected_sha256=saved["sha256"])
    selected, = call(**replay)["candidates"]
    assert selected["optimization_task_id"] == task
    assert selected["artifacts"]["frequency"]["reused"] is True
    log.write_text(opt.replace("0.97", "0.98"))
    assert call(**replay)["status"] == "blocked"
    review["parameters"]["sources"] = [source]
    stale, = call(**review)["rows"]
    assert stale["status"] == "blocked" and "thermal_source" not in stale
    assert stale["reason"] == "task_output_identity_mismatch"

@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_frequency_preview_from_final_opt_separates_saddle_without_writing(analysis, engine):
    root, call = analysis
    gaussian = engine == "gaussian"
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"], options["single_point_model"]
    options.update(charge=0, multiplicity=2)
    options["electronic_model"].update(environment="Water", solvation_model="CPCM")
    solvent = "SCRF=(CPCM,Solvent=Water)" if gaussian else "CPCM(Water)"
    options.update(dict(nprocshared=2, memory="2GB") if gaussian else dict(nprocs=2, maxcore_mb=1024))
    (opt, _, _), frame, end = _outputs(engine, "anonymous")
    opt = opt.replace(frame, frame.replace("0.97", "1.11") + frame).replace(" Opt", " Opt " + solvent)
    negative = " Frequencies -- -350.00\n" if gaussian else (
        "VIBRATIONAL FREQUENCIES\n" + "".join(f"{i}: {v}.00 cm**-1\n" for i, v in enumerate([0]*5 + [-350]))
        + "NORMAL MODES\n"
    )
    # Matching formula, electronic state and Cartesian coordinates are not a minimum test.
    sources = []
    for i, raw in enumerate((
        opt, opt.replace(" Opt ", " Opt=(TS,CalcFC) " if gaussian else " OptTS "),
        opt.replace(end, negative + end), opt.replace(end, negative.replace("-350", "350") + end),
    )):
        name = f"preview-{engine}-{i}.out"
        (root / name).write_text(raw)
        sources.append(dict(path=name, engine=engine, level="SCF" if gaussian else "FINAL", include_evidence=True))
    stem = "unwritten-" + engine
    request = dict(operation="output_summaries", output_stem=stem, parameters=dict(
        sources=sources, optimization_review={engine: options},
    ))
    rows = call(**request)["rows"]
    item, saddle, imaginary, existing = [row["optimization"]["frequency_preview"] for row in rows]
    assert saddle == imaginary == dict(status="needs_review", reason="review_saddle_or_imaginary_modes_separately")
    assert existing["reason"] == "check_existing_frequency_output"
    assert item["optimization_source"]["expected_sha256"] == rows[0]["sha256"]
    assert not item["minimum_verified"] and not item["execution_performed"]
    text = item["input_text"]
    assert item["input_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert solvent in text and "HF" in text and "def2-SVP" in text and "Freq" in text and "Opt" not in text
    assert "0 2\n" in text and "0.970000" in text and "1.110000" not in text
    assert ("2GB" if gaussian else "1024") in text
    # A later frequency record on a different geometry is not this Opt's Hessian.
    tail = (root / sources[-1]["path"]).read_text().replace("0.97", "1.02")
    linked = root / f"preview-{engine}-linked.out"
    linked.write_text(opt + ("--Link1--\n" if gaussian else "INPUT FILE\n") + tail)
    request["parameters"]["sources"] = [dict(sources[0], path=linked.name, segment_index=i) for i in (0, 1)]
    earlier, later = call(**request)["rows"]
    assert earlier["optimization"]["frequency_preview"]["input_text"] == text
    assert later["optimization"]["frequency_preview"]["reason"] == "check_existing_frequency_output"
    for override in (dict(charge=1), dict(multiplicity=4),
                     dict(electronic_model=dict(options["electronic_model"], environment="Ethanol"))):
        request["parameters"].update(sources=sources[:1], optimization_review={engine: dict(options, **override)})
        rejected = call(**request)["rows"][0]["optimization"]
        assert rejected["status"] == "blocked" and "frequency_preview" not in rejected
    assert not list(root.glob(stem + "*"))


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_frequency_review_pairs_independent_untitled_logs_by_evidence(analysis, engine):
    root, call = analysis
    gaussian = engine == "gaussian"
    settings = _example(engine, "optimized_inputs")["parameters"]
    del settings["single_point_model"], settings["optimization_source"]
    settings.update(charge=0, multiplicity=2)
    settings["electronic_model"].update(environment="Water", solvation_model="CPCM")
    solvent = "SCRF=(CPCM,Solvent=Water)" if gaussian else "CPCM(Water)"
    masses = (" AtmWgt= 15.995 1.008\n" if gaussian else
              " NO LB ZA FRAG MASS X Y Z\n 0 O 8.0000 0 15.995 0 0 0\n 1 H 1.0000 0 1.008 0 0 0\n\n")
    opt, freq, _ = _outputs(engine, "anonymous")[0]
    opt, freq = (masses + s.replace("def2-SVP ", "def2-SVP " + solvent + " ") for s in (opt, freq))
    good = freq.replace("0.97", "1.02")
    spin = "Multiplicity = 2" if gaussian else "Mult .... 2"
    charge = "Charge = 0" if gaussian else "Charge .... 0"
    sources = []
    for i, text in enumerate((
        good, opt, freq.replace("3500.00", "-3500.00"), opt.replace("0.97", "1.02"),
        freq.replace("Water", "Ethanol"), freq.replace("def2-SVP", "def2-TZVP"),
        freq.replace(spin, spin[:-1]+"4"), freq.replace(charge, charge[:-1]+"1"), freq.replace("1.008", "2.014"),
        opt.replace("Opt", "Opt=TS" if gaussian else "OptTS", 1),
    )):
        path = root / f"loose-{engine}-{i}.out"
        path.write_text(text)
        sources.append(dict(path=path.name, engine=engine, level="SCF" if gaussian else "FINAL", include_evidence=True))

    def review(t, files):
        return call(operation="output_summaries", output_stem="loose-preview", parameters=dict(
            sources=files, include_thermal_sources=True, optimization_review={engine: settings},
            frequency_review=dict(temperature_k=t, max_rmsd_angstrom=.001),
        ))["frequency_review"]

    inventory = review(320, sources)
    assert inventory["reusable_modes"] == [dict(optimization_output=4, frequency_output=1)], inventory
    assert inventory["unmatched_optimization_outputs"] == [2]
    assert not inventory["thermal_corrections_credited"]
    match, = [row for row in inventory["checks"] if row["status"] == "compatible"]
    assert match["max_rmsd_angstrom"] == pytest.approx(0)
    assert match["temperature_review"]["matching_table_count"] == 0
    assert "320 K" in match["temperature_review"]["next_action"]
    reversed_pair = review(298.15, [sources[3], sources[0]])
    assert reversed_pair["checks"][0]["temperature_review"]["matching_table_count"] == 1
    for files in ([sources[3], sources[0], sources[0]], [sources[3], sources[0], sources[3]]):
        ambiguous = review(298.15, files)
        assert ambiguous["ambiguous_outputs"] and not ambiguous["reusable_modes"]
    assert not list(root.glob("loose-preview*"))


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_summary_reviews_optimization_before_offering_followup(analysis, engine):
    root, call = analysis
    (opt, _, sp), _, end = _outputs(engine, "7"*64)
    state = "Multiplicity = 2" if engine == "gaussian" else "Mult .... 2"
    wrong = opt.replace(state, state[:-1] + "4").replace("0.75", "3.75")
    contaminated = opt.replace("0.75", "1.75")
    levels = _example(engine, "thermal_sources")["parameters"]["sources"]
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(charge=0, multiplicity=2)
    sources = []
    for i, body in enumerate([opt, wrong, opt.replace(end, ""), sp, contaminated]):
        path = f"review-{engine}-{i}.out"
        (root / path).write_text(body)
        sources.append({**levels[-1 if i == 3 else 0], "path": path})
    stem = f"review-{engine}-result"
    study = dict(operation="output_summaries", output_stem=stem, parameters=dict(
        sources=sources, detail="compact", optimization_review={engine: options},
    ))
    summary = call(**study)
    accepted, mismatched, partial, energy_only, bad_spin = summary["rows"]
    assert mismatched["status"] == "available" and energy_only["status"] == "available"
    assert summary["optimization_counts"] == {"ready": 1, "blocked": 4}
    assert bad_spin["optimization"]["reason"] == "spin_missing_or_outside_tolerance"
    assert mismatched["optimization"]["convergence"] == "confirmed"
    assert mismatched["optimization"]["multiplicity"] == 4
    assert energy_only["optimization"]["convergence"] == "unverified"
    assert mismatched["optimization"]["reason"] == "optimization_electronic_state_mismatch"
    for row in (mismatched, partial, energy_only, bad_spin):
        assert row["optimization"]["status"] == "blocked" and "followup_request" not in row["optimization"]
    assert not list(root.glob(stem+"*"))
    stored = call(**study, output_path=stem + ".json")
    assert stored["optimization_counts"] == summary["optimization_counts"]
    proposal = call(operation="load", path=stem + ".json")["document"]["rows"][0]["optimization"]
    assert proposal == accepted["optimization"]
    from scipy.constants import physical_constants

    more = deepcopy(study)
    alternative = root / f"lower-{engine}.out"
    alternative.write_text(opt.replace("0.97", "0.98").replace("-75.0", "-75.001"))
    more["parameters"]["sources"].extend([{**sources[0], "path": alternative.name}, sources[0]])
    compared = call(**more)
    output = stem + ".xlsx"
    call(operation="export_data", document=compared, format="xlsx", output_path=output)
    book = load_workbook(root / output, read_only=True)
    headings, *entries = book["Optimization review"].values
    reviewed = [dict(zip(headings, values, strict=True)) for values in entries]
    book.close()
    assert reviewed[1]["energy_hartree"] == -75 and reviewed[1]["multiplicity"] == 4
    assert reviewed[1]["expected_multiplicity"] == 2
    assert reviewed[1]["reason"] == "optimization_electronic_state_mismatch"
    assert all(not row["reference_output"] for row in reviewed[1:5])
    assert all(not row["followup_request"] for row in reviewed[1:5])
    assert [row["output"] for row in compared["optimization_comparisons"]] == [1, 6, 7]
    assert json.loads(reviewed[0]["followup_request"]) == proposal["followup_request"]
    eh = physical_constants["Hartree energy"][0] * physical_constants["Avogadro constant"][0] / 1000
    assert reviewed[0]["relative_electronic_kj_mol"] == pytest.approx(.001 * eh)
    assert reviewed[0]["reference_output"] == 6 and reviewed[5]["relative_electronic_kj_mol"] == 0
    assert reviewed[6]["same_geometry_as_output"] == 1
    assert reviewed[6]["optimized_candidate_id"] == reviewed[0]["optimized_candidate_id"]
    more["parameters"]["page"] = {"limit": 7}
    assert "optimization_comparisons" not in call(**more)
    limited = deepcopy(study)
    limited["parameters"]["sources"] = [dict(sources[0], read_budget_bytes=10000)]
    assert call(**limited)["rows"][0]["optimization"]["reason"] == "optimization_review_requires_unbudgeted_read"
    assert proposal["status"] == "ready" and proposal["spin_check"]["observed"] == 0.75
    followup = proposal["followup_request"]
    assert followup["parameters"]["optimization_source"]["expected_sha256"] == accepted["sha256"]
    item, = call(**followup)["candidates"]
    assert item["candidate_id"] == proposal["candidate_id"]
    assert item["charge"] == 0 and item["multiplicity"] == 2
    assert sorted(item["artifacts"]) == ["frequency", "single_point"]
    (root / sources[0]["path"]).write_text(wrong)
    assert call(**followup)["blockers"] == ["optimization_source_revision_mismatch"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_select_saved_optimization_outputs_then_review_child_titles(analysis, engine):
    root, call = analysis
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(charge=0, multiplicity=2)
    specs = _example(engine, "thermal_sources")["parameters"]["sources"]
    files = []
    study = dict(operation="output_summaries", output_stem=f"batch-{engine}", output_path=f"review-{engine}.json",
                 parameters=dict(sources=[], optimization_review={engine: options}))
    for i, distance in enumerate(["0.97", "0.98", "0.97", "0.97"]):
        (opt, freq, _), _, _ = _outputs(engine, str(i) * 64)
        path = root / f"batch-{engine}-{i}.out"
        path.write_text((freq if i == 3 else opt).replace("0.97", distance))
        files.append(path)
        study["parameters"]["sources"].append(dict(specs[0], path=path.name))
    saved = call(**study)
    assert saved["optimization_counts"] == {"ready": 3, "blocked": 1}
    stem = f"chosen-{engine}"
    request = _example(engine, "selected_optimized_inputs")
    request.update(source_path=study["output_path"], output_stem=stem)
    choice = request["parameters"]["optimization_selection"]
    choice["expected_sha256"] = saved["sha256"]
    reviewed = call(**request)
    assert reviewed["status"] == "complete", reviewed
    assert [item["output"] for item in reviewed["candidates"]] == [2, 1]
    assert len(list(root.glob(stem + "-*"))) == 4
    assert all(a["reused"] for item in call(**request)["candidates"] for a in item["artifacts"].values())
    chosen, other = reviewed["candidates"]
    assert chosen["candidate_id"] != other["candidate_id"]
    assert chosen["optimization_source"]["path"] == files[1].name
    child_sources = []
    for role, part in (("frequency", 1), ("single_point", 2)):
        text = (root / chosen["artifacts"][role]["path"]).read_text()
        assert "0.980000" in text and chosen["candidate_id"] in text
        sample = _outputs(engine, chosen["candidate_id"])[0][part].replace("0.97", "0.98")
        line = next(line for line in text.splitlines() if line.startswith("#" if engine == "gaussian" else "!"))
        path = root / f"child-{engine}-{role}.out"
        path.write_text(line + "\n" + sample.split("\n", 1)[1])
        child_sources.append(dict(chosen["review_sources"][role], path=path.name))
    child_sources.append(dict(other["review_sources"]["frequency"], path=child_sources[0]["path"]))
    children = call(operation="output_summaries", parameters=dict(sources=child_sources, include_thermal_sources=True))
    freq_result, sp_result, wrong = children["rows"]
    assert wrong["reason"] == "candidate_title_missing_or_mismatched" and "thermal_source" not in wrong
    thermal = _example(engine, "thermal_correction")
    member = thermal["parameters"]["species"]["OH"]["conformers"][0]
    member.update(freq_result["thermal_source"])
    member["optimization"].update(chosen["optimization_source"])
    member["single_point"].update(sp_result["thermal_source"])
    assert call(**thermal)["status"] == "complete"
    request["output_stem"] = "collision-" + stem
    conflict = root / ("collision-" + other["artifacts"]["single_point"]["path"])
    conflict.write_text("Existing calculation")
    assert call(**request)["status"] == "blocked"
    report = call(operation="load", path=study["output_path"])["document"]
    one = report["rows"][0]["optimization"]["followup_request"]
    single = call(**dict(one, output_stem=request["output_stem"]))
    assert single["blockers"] == ["optimization_followup_path_conflict:" + conflict.name]
    assert conflict.read_text() == "Existing calculation"
    assert list(root.glob("collision-" + stem + "-*")) == [conflict]
    request["output_stem"] = "refuse-" + stem
    for indices in ([1, 1], [1, 3], [1, 4], [1, 0], [1, 5]):
        choice["outputs"] = indices
        assert call(**request)["status"] == "blocked"
    choice["outputs"] = [2, 1]
    files[0].write_text(files[0].read_text() + "\n")
    assert call(**request)["blockers"] == ["optimization_source_revision_mismatch"]
    assert not list(root.glob(request["output_stem"] + "-*"))
    choice["expected_sha256"] = "0" * 64
    assert call(**request)["blockers"] == ["optimization_summary_revision_mismatch"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_review_prior_optimization_without_promoting_failed_last_segment(analysis, engine):
    root, call = analysis
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(charge=0, multiplicity=2)
    source = dict(_example(engine, "thermal_sources")["parameters"]["sources"][0], path=f"multi-{engine}.out")
    first = _outputs(engine, "a"*64)[0][0]
    (other, _, _), _, end = _outputs(engine, "b"*64)
    separator = "--Link1--\n" if engine == "gaussian" else "INPUT FILE\n"
    state = "Multiplicity = 2" if engine == "gaussian" else "Mult .... 2"
    wrong = other.replace(state, state[:-1]+"4").replace("0.75", "3.75")
    log = root / source["path"]
    log.write_text(separator.join((first, wrong, other.replace(end, ""))))
    request = dict(operation="output_summaries", output_stem="previous-" + engine, parameters=dict(
        sources=[source], detail="compact", optimization_review={engine: options},
    ))
    latest, = call(**request)["rows"]
    assert latest["status"] == "blocked" and latest["progress"]["segment"] == 2
    assert "followup_request" not in latest["optimization"]
    earlier = call(**dict(request, parameters={**request["parameters"], "sources":[
        dict(source, segment_index=0), dict(source, segment_index=1),
    ]}))
    assert earlier["optimization_counts"] == {"ready": 1, "blocked": 1}, earlier["rows"]
    assert earlier["rows"][0]["reviewed_segment"]["historical"]
    history = latest["optimization"]["prior_segments_request"]
    assert latest["optimization"]["prior_segments_scope"] == "file_snapshot_only"
    assert latest["optimization"]["earlier_segments_omitted"] == 0
    assert all(item["expected_sha256"] == latest["sha256"] for item in history["parameters"]["sources"])
    stale = dict(request, parameters={**request["parameters"], "sources": [dict(source, expected_sha256="0"*64)]})
    assert "prior_segments_request" not in call(**stale)["rows"][0]["optimization"]
    replay = call(**history)
    assert replay["optimization_counts"] == earlier["optimization_counts"]
    approved, rejected = replay["rows"]
    assert "prior_segments_request" not in rejected["optimization"]
    assert approved["optimization"]["followup_request"]["parameters"]["optimization_source"]["candidate_id"] == "a"*64
    assert call(**approved["optimization"]["followup_request"])["status"] == "complete"
    log.write_text(log.read_text() + end)
    assert call(**history)["optimization_counts"]["ready"] == 0


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_batch_import_result_list_reopens_same_name_logs_in_distinct_folders(analysis, engine):
    root, call = analysis
    files = {}
    for i in (1, 2):
        task = f"import-{engine}-{i}"
        folder = root / task
        folder.mkdir()
        log = folder / "opt.out"
        log.write_text(_outputs(engine, str(i)*64)[0][0])
        files[task] = log.relative_to(root).as_posix()
    receipt = call(tool="chem_compute_project_analyze", engine=engine, backend="local",
                   local_outputs=files, analysis_kind="log", execute=True)
    assert receipt["status"] == "ok", receipt.get("blockers")
    tasks = list(reversed(files))
    listing = call(tool="chem_compute_project_tasks", view="results", task_ids=tasks)
    level = _example(engine, "thermal_sources")["parameters"]["sources"][0]["level"]
    sources = [dict(task_id=t["task_id"], analysis_id=t["analysis_id"], level=level) for t in listing["tasks"]]
    review = dict(operation="output_summaries", parameters=dict(sources=sources, include_thermal_sources=True))
    report = call(**review)
    assert report["source_counts"] == {"available": 2, "blocked": 0}, report["rows"]
    assert [row["path"] for row in report["rows"]] == [files[t] for t in tasks]
    assert [row["thermal_source"]["candidate_id"] for row in report["rows"]] == ["2"*64, "1"*64]
    wrong = dict(sources[0], path=files[tasks[1]])
    review["parameters"]["sources"] = [wrong]
    assert call(**review)["rows"][0]["reason"] == "task_output_identity_mismatch"
    (root / files[tasks[0]]).unlink()
    review["parameters"]["sources"] = sources
    missing, valid = call(**review)["rows"]
    assert missing["status"] == "blocked" and "thermal_source" not in missing
    assert missing["recovery"]["action"] == "reanalyze_or_select_exact_project_log_without_task_binding"
    assert valid["status"] == "available" and valid["path"] == files[tasks[1]]


def test_registered_log_accepts_legacy_directory_only_without_contradictory_source(tmp_path):
    from types import SimpleNamespace

    from chem_compute_ops.molecular_summaries import registered_log

    workdir = tmp_path / "legacy"
    workdir.mkdir()
    output = workdir / "a.out"
    output.write_bytes(b"known")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    service = SimpleNamespace(files=SimpleNamespace(root=tmp_path, open_binary=lambda p: (tmp_path / p).open("rb")))
    record = dict(output_origin="local_import", output_identity={"a.out": dict(bytes=5, sha256=digest)},
                  context=dict(engine="orca", workdir=str(workdir)))
    task = dict(engine="orca", task_analysis_id="verified")
    assert registered_log(service, {}, task, record, {}) == ("legacy/a.out", digest)
    # This fixture opens plain paths, so a missing recorded source must reach
    # FileNotFoundError rather than silently falling back to legacy/a.out.
    with pytest.raises(FileNotFoundError):
        registered_log(service, {}, task, record, dict(analysis_result=dict(source_project_path="other/a.out")))
    for invalid in ("legacy/../legacy/a.out", str(output), "legacy/b.out"):
        wrong = dict(analysis_result=dict(source_project_path=invalid))
        with pytest.raises(ValueError):
            registered_log(service, {}, task, record, wrong)
    with pytest.raises(ValueError, match="task_analysis_identity_mismatch"):
        registered_log(service, {}, task, record, dict(analysis_id="stale"))

@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_reviewed_optimization_atom_map_governs_candidate_identity_and_both_child_decks(analysis, engine):
    root, call = analysis
    (opt, _, _), _, _ = _outputs(engine, "d"*64)
    if engine == "gaussian":
        ordered = " 1 8 0 0 0 0\n 2 1 0 0.97 0 0"
        flipped = " 1 1 0 0.97 0 0\n 2 8 0 0 0 0"
    else:
        ordered = " O 0 0 0\n H 0.97 0 0"
        flipped = " H 0.97 0 0\n O 0 0 0"
    assert ordered in opt
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(charge=0, multiplicity=2)
    selector = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    paths = [f"{engine}-parent-{i}.out" for i in (0, 1)]
    (root / paths[0]).write_text(opt)
    (root / paths[1]).write_text(opt.replace(ordered, flipped))
    specs = [dict(selector, path=name, include_evidence=True, atom_map=mapping)
             for name, mapping in [(paths[0], [0, 1]), (paths[0], [1, 0]), (paths[1], [1, 0])]]
    study = call(operation="output_summaries", output_stem=engine+"-mapped",
                 parameters=dict(sources=specs, include_thermal_sources=True, optimization_review={engine: options}))
    original, incompatible, remapped = (row["optimization"] for row in study["rows"])
    assert original["status"] == "ready", original
    assert incompatible["status"] == "blocked", incompatible
    assert incompatible["reason"] == "candidate_atom_mapping_invalid"
    assert remapped["status"] == "ready", remapped
    assert remapped["candidate_id"] == original["candidate_id"]
    assert study["optimization_comparisons"][-1]["same_geometry_as_output"] == 1
    candidate, = call(**remapped["followup_request"])["candidates"]
    assert candidate["atom_map"] == [1, 0]
    title = candidate["candidate_id"]
    sources = []
    for role, index in (("frequency", 1), ("single_point", 2)):
        text = (root / candidate["artifacts"][role]["path"]).read_text()
        assert text.index("O 0.000000") < text.index("H 0.970000")
        route = next(line for line in text.splitlines() if line.startswith("#" if engine == "gaussian" else "!"))
        path = root / f"{engine}-mapped-{role}.out"
        path.write_text(route + "\n" + _outputs(engine, title)[0][index].split("\n", 1)[1])
        sources.append(dict(candidate["review_sources"][role], path=path.name))
    result = call(operation="output_summaries", parameters=dict(sources=sources, include_thermal_sources=True))
    freq, sp = [row["thermal_source"] for row in result["rows"]]
    reaction = _example(engine, "thermal_correction")
    member = reaction["parameters"]["species"]["OH"]["conformers"][0]
    member.update(freq)
    member["optimization"].update(study["rows"][2]["thermal_source"])
    member["single_point"].update(sp)
    assert call(**reaction)["status"] == "complete"
    member["optimization"]["atom_map"] = [0, 1]
    assert call(**reaction)["status"] == "blocked"


def _hof_output(engine, opt, order):
    _, geometry, _ = _outputs(engine, "a" * 64)
    if engine == "gaussian":
        prefix = geometry.split(" 1 8 0")[0]

        def frame(order):
            rows = ["8 0 0 0 0", "9 0 1.43 0 0", "1 0 -0.26 0.93 0"]
            return (
                prefix + "".join(f" {n} {rows[i]}\n" for n, i in enumerate(order, 1)) + " -----\n"
            )
    else:
        prefix = geometry.split(" O 0 0 0")[0]

        def frame(order):
            rows = ["O 0 0 0", "F 1.43 0 0", "H -0.26 0.93 0"]
            return prefix + "".join(f" {rows[i]}\n" for i in order) + "\n"

    opt = opt.replace("Multiplicity = 2", "Multiplicity = 1").replace("Mult .... 2", "Mult .... 1")
    opt = opt.replace("0.7540", "0.0000").replace("0.7500", "0.0000")
    return opt.replace(geometry, frame(order))


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_optimization_three_cycle_maps_child_rows_to_printed_parent_indices(analysis, engine):
    root, call = analysis
    opt = _outputs(engine, "a"*64)[0][0]
    parent = root / f"{engine}-HOF.out"
    parent.write_text(_hof_output(engine, opt, [2, 0, 1]))
    reference = root / f"{engine}-OFH.out"
    reference.write_text(_hof_output(engine, opt, [0, 1, 2]))
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(smiles="OF", charge=0, multiplicity=1)
    source = dict(_example(engine, "thermal_sources")["parameters"]["sources"][0], include_evidence=True)
    sources = [dict(source, path=reference.name), dict(source, path=parent.name, atom_map=[1, 2, 0]),
               dict(source, path=parent.name, atom_map=[2, 0, 1])]
    report = call(operation="output_summaries", output_stem=engine+"-three",
                  parameters=dict(sources=sources, optimization_review={engine: options}))
    direct, mapped, inverse = (row["optimization"] for row in report["rows"])
    assert direct["status"] == "ready" and mapped["status"] == "ready", report["rows"]
    assert inverse["reason"] == "candidate_atom_mapping_invalid"
    first, = call(**direct["followup_request"])["candidates"]
    second, = call(**mapped["followup_request"])["candidates"]
    assert second["candidate_id"] == first["candidate_id"]
    assert first["atom_map"] == [0, 1, 2] and second["atom_map"] == [1, 2, 0]
    for artifact in second["artifacts"].values():
        assert artifact["reused"]
        text = (root / artifact["path"]).read_text()
        assert text.index("O 0.000000") < text.index("F 1.430000") < text.index("H -0.260000")

    # A point-only child is in deck order, not printed optimization order.
    request = mapped["followup_request"]
    request["parameters"]["followup_kind"] = "single_point"
    (point,) = call(**request)["candidates"]
    point_log = root / f"{engine}-HOF-MP2.out"
    point_log.write_text(
        _hof_output(engine, _outputs(engine, point["candidate_id"])[0][2], [0, 1, 2])
    )
    checked = call(
        operation="output_summaries",
        parameters=dict(
            sources=[dict(point["review_sources"]["single_point"], path=point_log.name)],
            include_thermal_sources=True,
            followup_review=dict(candidates=[point], max_rmsd_angstrom=0.001),
        ),
    )
    assert checked["followup_review"]["status"] == "linked", checked["followup_review"]
    assert checked["followup_review"]["single_point_inventory"][0]["rmsd_angstrom"] < 1e-6


def _only_ensemble(root, engine, temperature=298.15):
    params = _example(engine, "thermal_correction")["parameters"]
    del params["reactions"], params["single_point_model"]
    params.update(ensemble_only=True, temperature_k=temperature)
    species = params["species"]["OH"]
    species.update(smiles="[OH]", rmsd_angstrom=0.001, conformers=[])
    for index, distance in enumerate(("0.97", "1.00")):
        tag = str(index + 1) * 64
        (opt, freq, _), _, _ = _outputs(engine, tag)
        base = f"{engine}-{temperature}-{index}"
        (root / f"{base}-opt.out").write_text(opt.replace("0.97", distance))
        freq = freq.replace("0.97", distance).replace("298.15", str(temperature))
        (root / f"{base}-freq.out").write_text(
            freq.replace("-74.99", "-74.989" if not index else "-74.99")
        )
        species["conformers"].append(
            dict(
                path=f"{base}-freq.out",
                degeneracy=3 if index == 0 else 1,
                candidate_id=tag,
                optimization=dict(
                    path=f"{base}-opt.out", max_rmsd_angstrom=0.0001, candidate_id=tag
                ),
            )
        )
    return params


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_ensemble_only_gibbs_reference_populations_and_source_export(analysis, engine):
    from scipy.constants import R, physical_constants

    root, call = analysis
    params = _only_ensemble(root, engine)
    request = dict(operation="reaction_free_energies", engine=engine, parameters=params)
    result = call(**request)
    assert result["status"] == "complete" and result["reactions"] == [], result
    group = result["ensembles"]["OH"]
    assert group["minimum_conformer_index"] == 1 and group["minimum_hartree"] == pytest.approx(
        -74.99
    )
    first, second = result["conformers"]
    delta = (
        0.001
        * physical_constants["Hartree energy"][0]
        * physical_constants["Avogadro constant"][0]
        / 1000
    )
    ratio = 3 * math.exp(-delta * 1000 / (R * 298.15))
    assert first["relative_g_kj_mol"] == pytest.approx(delta)
    assert second["relative_g_kj_mol"] == 0
    assert first["weight"] == pytest.approx(ratio / (1 + ratio))
    assert first["weight"] + second["weight"] == pytest.approx(1)
    assert group["g_hartree"] < group["minimum_hartree"]
    saved = f"{engine}-only.json"
    receipt = call(**request, output_path=saved)
    assert receipt["sha256"] == hashlib.sha256((root / saved).read_bytes()).hexdigest()
    report = call(operation="load", path=saved)["document"]
    assert report == result
    xlsx = f"{engine}-only.xlsx"
    call(operation="export_data", path=saved, output_path=xlsx, format="xlsx")
    book = load_workbook(root / xlsx, read_only=True)
    assert book.active.title == "Conformers"
    headers, *rows = book.active.values
    for raw, member in zip(rows, result["conformers"], strict=True):
        row = dict(zip(headers, raw, strict=True))
        assert row["relative_g_kj_mol"] == pytest.approx(member["relative_g_kj_mol"])
        assert row["reference_conformer_index"] == 1 and row["temperature_k"] == 298.15
        assert row["weight"] == pytest.approx(member["weight"])
        assert row["sha256"] == hashlib.sha256((root / row["path"]).read_bytes()).hexdigest()
        assert json.loads(row["optimization"])["sha256"] == member["optimization"]["sha256"]
    book.close()
    members = params["species"]["OH"]["conformers"]
    del members[1]["degeneracy"]
    partial = call(**request)
    assert (
        partial["status"] == "partial"
        and partial["ensembles"]["OH"]["weight_scope"] == "accepted_only"
    )
    assert partial["conformers"][1]["reason"] == "positive_integer_degeneracy_required"
    assert "weight" not in partial["conformers"][1]
    members[1]["degeneracy"] = 1
    params["temperature_k"] = 333
    assert call(**request)["status"] == "blocked"
    params["temperature_k"] = 298.15
    params["reactions"] = [{"label": "real", "reactants": {"OH": 1}, "products": {"OH": 1}}]
    assert call(**request)["status"] == "blocked"


def test_ensemble_only_cycle_export_uses_each_declared_temperature(analysis):
    root, call = analysis
    cases = [
        dict(id=f"T{temp}", engine="gaussian", parameters=_only_ensemble(root, "gaussian", temp))
        for temp in (298.15, 400.0)
    ]
    request = dict(operation="reaction_free_energies", parameters=dict(cases=cases, workers=2))
    result = call(**request)
    assert [run["status"] for run in result["runs"]] == ["complete", "complete"]
    assert (
        result["runs"][1]["conformers"][0]["weight"] > result["runs"][0]["conformers"][0]["weight"]
    )
    call(
        operation="export_data",
        document=result,
        output_path="temperatures-only.xlsx",
        format="xlsx",
    )
    book = load_workbook(root / "temperatures-only.xlsx", read_only=True)
    assert book.active.title == "Conformers"
    columns, *values = book.active.values
    assert len(values) == 4
    for i, items in enumerate(values):
        observed = dict(zip(columns, items, strict=True))
        run = result["runs"][i // 2]
        assert observed["temperature_k"] == run["conditions"]["temperature_k"]
        assert observed["relative_g_kj_mol"] == pytest.approx(
            run["conformers"][i % 2]["relative_g_kj_mol"]
        )
        assert observed["weight"] == pytest.approx(run["conformers"][i % 2]["weight"])
    book.close()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_ensemble_only_equivalent_hydrogen_permutation_is_not_population(analysis, engine):
    root, call = analysis
    params = _only_ensemble(root, engine)
    params["species"] = {
        "water": dict(
            smiles="O",
            atomnos=[8, 1, 1],
            charge=0,
            multiplicity=1,
            rmsd_angstrom=0.001,
            role="minimum",
            conformers=[],
        )
    }
    members = params["species"]["water"]["conformers"]
    for i, (x, y, reversed_order) in enumerate(
        ((-0.24, 0.99, False), (-0.24, 0.99, True), (-0.30, 0.99, True))
    ):
        tag = str(i + 1) * 64
        (opt, freq, _), geometry, _ = _outputs(engine, tag)
        coords = ["0.96 0 0", f"{x} {y} 0"]
        if reversed_order:
            coords.reverse()
        if i == 1:
            coords = [f"{-y} {x} 0", "0 0.96 0"]  # Also rotate the relabeled copy.
        if engine == "gaussian":
            block = geometry.replace(" 2 1 0 0.97 0 0", f" 2 1 0 {coords[0]}\n 3 1 0 {coords[1]}")
            freq = freq.replace("3500.00", "1600.00 3500.00 3600.00")
        else:
            block = geometry.replace(" H 0.97 0 0", f" H {coords[0]}\n H {coords[1]}")
            freq = freq.replace(
                "5: 3500.00 cm**-1",
                "5: 0.00 cm**-1\n6: 1600.00 cm**-1\n7: 3500.00 cm**-1\n8: 3600.00 cm**-1",
            )
        name = f"relabel-{engine}-{i}"
        for kind, text in (("opt", opt), ("freq", freq)):
            text = text.replace(geometry, block).replace("Multiplicity = 2", "Multiplicity = 1")
            text = (
                text.replace("Mult .... 2", "Mult .... 1")
                .replace("0.7540", "0.0000")
                .replace("0.7500", "0.0000")
            )
            (root / f"{name}-{kind}.out").write_text(text)
        members.append(
            dict(
                path=f"{name}-freq.out",
                candidate_id=tag,
                degeneracy=[1, 8, 3][i],
                optimization=dict(path=f"{name}-opt.out", max_rmsd_angstrom=1e-4),
            )
        )
    outputs = {str(i): path for i, path in enumerate(
        path for m in members for path in (m["optimization"]["path"], m["path"]))}
    plan = call(tool="chem_compute_research_orchestrate", execute=True, available_resources=dict(local_outputs=outputs),
                research_question="有一组优化结果和频率输出,哪些结构确实不同,哪些只是同一个极小值换了朝向,能否用于布居?")
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    assert "analysis_handoff" in plan, plan["plan"]["research_task_kinds"]
    handoff = plan["analysis_handoff"]
    assert not handoff["comparison_performed"] and "degeneracy" in handoff["next_action"]
    review = handoff["summary_request"]
    pins = {r["path"]: r["thermal_source"] for r in call(**review)["rows"]}
    # Before assigning any multiplicity of wells, screen the three Opt sources only.
    policy = handoff["optimization_settings_template"]
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"], options["single_point_model"]
    policy.update(options, charge=0, multiplicity=1, smiles="O")
    policy["geometry_review"]["rmsd_angstrom"] = 0.001
    sources = [dict(r, **pins[r["path"]]) for r in review["parameters"]["sources"]
               if r["path"] in {m["optimization"]["path"] for m in members}]
    geometry = call(operation=review["operation"], output_stem="review-only",
                    parameters=dict(review["parameters"], sources=sources, optimization_review={engine: policy}))
    assert geometry["geometry_review"][engine]["representative_outputs"] == [1, 3], geometry
    for member in members:
        member.update(pins[member["path"]])
        member["optimization"].update(pins[member["optimization"]["path"]])
    ensemble = handoff["ensemble_template"]
    assert ensemble["parameters"] == dict(ensemble_only=True)
    ensemble["parameters"].update(params)
    response = call(**ensemble, engine=engine)
    first, duplicate, other = response["conformers"]
    assert first["status"] == other["status"] == "used", response
    assert (
        duplicate["status"] == "blocked" and duplicate["reason"] == "duplicate_optimized_geometry"
    )
    assert duplicate["duplicate_of_conformer_index"] == 0
    assert duplicate["duplicate_rmsd_angstrom"] < 0.001
    assert "weight" not in duplicate
    assert response["status"] == "partial" and response["ensembles"]["water"]["used"] == 2
    assert [first["weight"], other["weight"]] == pytest.approx([0.25, 0.75])
    assert duplicate["duplicate_atom_map"] == [0, 2, 1]


def test_ensemble_symmetry_preserves_isotope_sites_and_never_reflects():
    from chem_compute_core.molecular_reactions import _symmetry_alignment

    a = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.99, 0.0]]
    b = [a[0], a[2], a[1]]
    distance, order = _symmetry_alignment("O", [15.99, 1.0, 2.0])(a, b)
    assert distance > 0.01 and order == [0, 1, 2]
    # Four different ligands at carbon, no reflection even for an exact mirror.
    tet = [
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
    ]
    reflected = [[-x, y, z] for x, y, z in tet]
    distance, _ = _symmetry_alignment("F[C@](Cl)(Br)I", None)(tet, reflected)
    assert distance > 0.1


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_population_skill_compares_synthetic_anti_and_gauche_without_reaction(analysis, engine):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    root, call = analysis
    request = _example(engine, "conformer_populations")
    request["output_path"] = f"{engine}-butane.json"
    inventory = request["parameters"]["species"]["butane"]
    model = Chem.AddHs(Chem.MolFromSmiles(inventory["smiles"]))
    assert AllChem.EmbedMolecule(model, randomSeed=572) == 0
    for i, member in enumerate(inventory["conformers"]):
        rdMolTransforms.SetDihedralDeg(model.GetConformer(), 0, 1, 2, 3, 180.0 if i == 0 else 60.0)
        coordinates = model.GetConformer().GetPositions()
        gibbs = (-157.1, -157.099)[i]
        if engine == "gaussian":
            xyz = "".join(
                f" {j} {z} 0 {x:.8f} {y:.8f} {v:.8f}\n"
                for j, (z, (x, y, v)) in enumerate(
                    zip(inventory["atomnos"], coordinates, strict=True), 1
                )
            )
            raw = (
                "#p B3LYP/def2-SVP Opt Freq\nCharge = 0 Multiplicity = 1\n"
                " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
                " Number Number Type X Y Z\n -----\n" + xyz + " -----\n"
                " SCF Done: E(RB3LYP) = -157.2\nOptimization completed.\nStationary point found.\n"
                + " Frequencies -- 100.00 200.00 300.00\n" * 12
                + "Temperature 298.15 Kelvin. Pressure 1.00 Atm.\n"
                + f"Sum of electronic and thermal Free Energies= {gibbs}\n Normal termination of Gaussian 16\n"
            )
        else:
            xyz = "".join(
                f" {a.GetSymbol()} {x:.8f} {y:.8f} {v:.8f}\n"
                for a, (x, y, v) in zip(model.GetAtoms(), coordinates, strict=True)
            )
            raw = (
                "! B3LYP def2-SVP Opt Freq\nTotal Charge Charge .... 0\nMultiplicity Mult .... 1\n"
                "CARTESIAN COORDINATES (ANGSTROEM)\n----\n" + xyz + "\n"
                "THE OPTIMIZATION HAS CONVERGED\nVIBRATIONAL FREQUENCIES\n"
                + "".join(
                    f"{j}: {v}.00 cm**-1\n" for j, v in enumerate([0] * 6 + [100, 200, 300] * 12)
                )
                + "NORMAL MODES\nTemperature ... 298.15 K\nPressure ... 1.00 atm\n"
                + f"Final Gibbs free energy ... {gibbs} Eh\nFINAL SINGLE POINT ENERGY -157.2\n"
                + "****ORCA TERMINATED NORMALLY****\n"
            )
        (root / member["path"]).write_text(raw)
    saved = call(**request)
    assert saved["status"] == "saved", saved
    report = call(operation="load", path=request["output_path"])["document"]
    assert report["status"] == "complete", report["conformers"]
    anti, gauche = report["conformers"]
    assert anti["weight"] > gauche["weight"] > 0
    assert gauche["relative_g_kj_mol"] == pytest.approx(2.6255, abs=0.0001)


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_population_from_analysis_list_checks_parent_and_child_task_identities(analysis, engine):
    root, call = analysis
    params = _only_ensemble(root, engine)
    members = params["species"]["OH"]["conformers"]
    sources = {}
    ids = []
    for i, member in enumerate(members):
        name = f"population-{engine}-{i}"
        ids.append((name + "-opt", name + "-freq", name + "-sp"))
        sp = _outputs(engine, member["candidate_id"])[0][2]
        sources[ids[i][2]] = name + "-sp.out"
        (root / sources[ids[i][2]]).write_text(sp.replace("0.97", "1.00" if i else "0.97"))
        sources[ids[i][0]] = member["optimization"]["path"]
        sources[ids[i][1]] = member["path"]
    imported = call(
        tool="chem_compute_project_analyze",
        local_outputs=sources,
        engine=engine,
        backend="local",
        execute=True,
        analysis_kind="log",
    )
    assert imported["status"] == "ok", imported.get("blockers")
    listing = call(tool="chem_compute_project_tasks", view="results", task_ids=list(sources))
    pins = {
        r["task_id"]: {"task_id": r["task_id"], "analysis_id": r["analysis_id"]}
        for r in listing["tasks"]
    }
    request = dict(operation="reaction_free_energies", engine=engine, parameters=params)
    direct = call(**request)
    mixed = deepcopy(request)
    wrong = mixed["parameters"]["species"]["OH"]["conformers"][0]
    wrong["optimization"].update(pins[ids[1][0]])
    assert call(**mixed)["conformers"][0]["reason"] == "task_output_identity_mismatch"
    for i, member in enumerate(members):
        del member["path"], member["optimization"]["path"]
        member.update(pins[ids[i][1]])
        member["optimization"].update(pins[ids[i][0]])
    reviewed = call(**request)
    assert reviewed["status"] == "complete", reviewed
    assert reviewed["ensembles"] == direct["ensembles"]
    for i, row in enumerate(reviewed["conformers"]):
        assert row["task_id"] == ids[i][1] and row["optimization"]["task_id"] == ids[i][0]
        assert row["task_analysis_id"] == pins[ids[i][1]]["analysis_id"]
        assert (
            row["path"] == sources[ids[i][1]] and row["sha256"] == direct["conformers"][i]["sha256"]
        )
    cases = dict(
        operation="reaction_free_energies",
        parameters=dict(
            cases=[dict(id="from_tasks", engine=engine, parameters=params)],
        ),
    )
    assert call(**cases)["runs"][0]["conformers"] == reviewed["conformers"]
    call(
        operation="export_data",
        document=reviewed,
        output_path=f"{engine}-from-tasks.xlsx",
        format="xlsx",
    )
    book = load_workbook(root / f"{engine}-from-tasks.xlsx", read_only=True)
    heading, first, second = book["Conformers"].values
    assert first[heading.index("task_id")] == ids[0][1]
    assert json.loads(second[heading.index("optimization")])["task_id"] == ids[1][0]
    book.close()
    composite = deepcopy(request)
    model = composite["parameters"]
    model["single_point_model"] = _example(engine, "thermal_correction")["parameters"][
        "single_point_model"
    ]
    for i, item in enumerate(model["species"]["OH"]["conformers"]):
        item["single_point"] = dict(pins[ids[i][2]], candidate_id=item["candidate_id"])
    corrected = call(**composite)
    assert corrected["status"] == "complete", corrected
    for i, item in enumerate(corrected["conformers"]):
        assert item["single_point"]["task_id"] == ids[i][2]
        assert item["g_hartree"] == pytest.approx(reviewed["conformers"][i]["g_hartree"] - 0.2)
    model["species"]["OH"]["conformers"][0]["single_point"] = pins[ids[1][2]]
    mismatch = call(**composite)
    assert mismatch["status"] == "partial"
    assert mismatch["conformers"][0]["reason"] == "single_point_geometry_mismatch"
    members[0]["analysis_id"] = "old"
    stale = call(**request)
    assert stale["status"] == "partial"
    assert stale["conformers"][0]["reason"] == "task_analysis_identity_mismatch"
    assert stale["conformers"][1]["weight"] == 1
    members[0].update(pins[ids[0][1]])
    source = root / sources[ids[0][0]]
    source.write_text(source.read_text().replace("0.97", "0.98"))
    result = call(**request)
    assert result["status"] == "partial" and "weight" not in result["conformers"][0]


def test_population_plot_reopens_only_requested_case_with_member_evidence(analysis):
    root, call = analysis
    model = _only_ensemble(root, "orca")
    request = dict(operation="reaction_free_energies", engine="orca", parameters=model)
    report = call(**request)
    path = "population-bars.plot.json"
    model["plot_ensemble"] = dict(species="OH", quantity="weight")
    saved = call(**request, plot_path=path, output_path="population-bars.json")
    assert saved["plot"]["status"] == "saved", saved
    loaded = call(operation="load", path="population-bars.json")["document"]
    assert loaded["analysis_id"] == report["analysis_id"]
    tool = "visualization_scientific_plot"
    chart = call(tool=tool, operation="load", path=path)["document"]
    assert chart["kind"] == "bar" and "298.15 K" in chart["title"]
    assert chart["y_axis"]["unit"] == "%"
    (dataset,) = chart["datasets"]
    for i, (point, row) in enumerate(zip(dataset["points"], report["conformers"], strict=True)):
        assert point["x"] == i and point["y"] == pytest.approx(100 * row["weight"])
        source = dataset["source"]
        evidence = source["point_sources"][point["point_id"]]
        assert evidence["index"] == i and evidence["weight"] == row["weight"]
        assert evidence["degeneracy"] == row["degeneracy"] and evidence["sha256"] == row["sha256"]
        assert (
            source["output_identity"][row["optimization"]["path"]]["sha256"]
            == row["optimization"]["sha256"]
        )
    call(tool=tool, operation="export", path=path, output_stem="weights", formats=["svg"])
    assert (root / "weights.svg").stat().st_size > 500
    del model["plot_ensemble"]
    hotter = _only_ensemble(root, "orca", 350.0)
    selection = dict(species="OH", quantity="relative_g_kj_mol")
    cases = dict(
        cases=[
            dict(id="room", engine="orca", parameters=model),
            dict(id="hot", engine="orca", parameters=hotter),
        ],
        plot_ensemble=selection,
    )
    request = dict(operation="reaction_free_energies", parameters=cases)
    assert call(**request, plot_path="no-case.plot.json")["plot"]["status"] == "blocked"
    selection["case_id"] = "hot"
    path = "hot-gibbs.plot.json"
    receipt = call(**request, plot_path=path)
    assert receipt["plot"]["status"] == "saved"
    plot = call(tool=tool, operation="load", path=path)["document"]
    assert "350 K" in plot["title"] and plot["y_axis"]["unit"] == "kJ/mol"
    (series,) = plot["datasets"]
    assert series["source"]["analysis_id"] == receipt["runs"][1]["analysis_id"]
    assert [p["y"] for p in series["points"]] == pytest.approx([2.6255, 0], abs=0.0001)
    hotter["species"]["OH"]["conformers"][0]["path"] = "missing.out"
    partial = call(**request, plot_path="partial-bars.plot.json")
    assert partial["plot"]["status"] == "blocked" and not (root / "partial-bars.plot.json").exists()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_population_rejects_mixed_explicit_route_corrections_without_choosing_first(
    analysis, engine
):
    root, call = analysis
    cases = []
    gaussian = engine == "gaussian"
    d3 = "EmpiricalDispersion=GD3BJ" if gaussian else "D3BJ"
    water = "SCRF=(CPCM,Solvent=Water)" if gaussian else "CPCM(Water)"
    smd = "SCRF=(SMD,Solvent=Water)" if gaussian else "SMD(Water)"

    def add(name, variants, *, solvent=False, high=None):
        model = _only_ensemble(root, engine)
        model.update(method="B3LYP", environment="Water" if solvent else "gas")
        if high:
            model["single_point_model"] = _example(engine, "thermal_correction")["parameters"][
                "single_point_model"
            ]
        for i, member in enumerate(model["species"]["OH"]["conformers"]):
            for source, keyword in zip((member["optimization"], member), variants[i], strict=True):
                text = (root / source["path"]).read_text().replace("HF", "B3LYP")
                text = text.replace("def2-SVP", f"def2-SVP {keyword}")
                source["path"] = f"{name}-{source['path']}"
                (root / source["path"]).write_text(text)
            if high:
                sp = _outputs(engine, member["candidate_id"])[0][2].replace(
                    "0.97", "1.00" if i else "0.97"
                )
                member["single_point"] = {"path": f"{name}-{engine}-{i}-sp.out"}
                (root / member["single_point"]["path"]).write_text(
                    sp.replace("def2-TZVP", f"def2-TZVP {high[i]}")
                )
        cases.append(dict(id=name, engine=engine, parameters=model))

    paired = (d3, d3.lower())
    plain = ("", "")
    add("paired", [paired, paired])
    add("mixed", [paired, plain])
    add("reversed", [plain, paired])
    add("dropped", [(d3, ""), plain])
    add("water", [(water, water), (smd, smd)], solvent=True)
    ethanol = water.replace("Water", "Ethanol")
    add("wrong_solvent", [(water, water), (ethanol, ethanol)], solvent=True)
    add("composite", [paired, paired], high=["", ""])
    add("unlike_sp", [paired, paired], high=[d3, ""])
    result = call(operation="reaction_free_energies", parameters=dict(cases=cases))
    runs = {r["id"]: r for r in result["runs"]}
    for name in ("paired", "composite"):
        assert runs[name]["status"] == "complete", runs[name]
    for name in ("mixed", "reversed", "water", "unlike_sp"):
        assert runs[name]["status"] == "blocked", name
        for row in runs[name]["conformers"]:
            assert row["reason"] == "mixed_conformer_route_corrections"
            assert "weight" not in row and "printed_g_hartree" in row
    assert runs["wrong_solvent"]["status"] == "partial"
    assert runs["wrong_solvent"]["conformers"][1]["reason"] == "solvation_keywords_not_confirmed"
    assert runs["dropped"]["status"] == "partial"
    assert (
        runs["dropped"]["conformers"][0]["reason"]
        == "optimization_frequency_route_corrections_mismatch"
    )


def test_orca_populations_from_one_frequency_segment_at_two_printed_temperatures(analysis):
    root, call = analysis
    cold = _only_ensemble(root, "orca")
    cold["select_thermal_by_temperature"] = True
    members = cold["species"]["OH"]["conformers"]
    for i, member in enumerate(members):
        raw = (root / member["path"]).read_text()
        member["path"] = f"two-temperatures-{i}.out"
        head, rest = raw.split("Temperature ...")
        _, tail = rest.split("FINAL SINGLE POINT ENERGY")

        def block(temp, g, h):
            return (
                f"THERMOCHEMISTRY AT {temp}K\nTemperature ... {temp} K\nPressure ... 1.00 atm\n"
                f"Electronic energy ... -75.00 Eh\nTotal enthalpy ... {h} Eh\n"
                f"Final Gibbs free energy ... {g} Eh\nG-E(el) ... {g + 75:.6f} Eh\n"
            )

        tables = [
            block(298.15, -74.99 + i * 0.001, -74.96),
            block(400.0, -74.995 - i * 0.002, -74.955),
        ]
        if i:
            tables.reverse()
        (root / member["path"]).write_text(
            head + "".join(tables) + "FINAL SINGLE POINT ENERGY" + tail
        )
    review = call(
        operation="output_summaries",
        parameters=dict(
            include_thermal_sources=True,
            sources=[
                dict(path=m["path"], engine="orca", level="FINAL", include_evidence=True)
                for m in members
            ],
        ),
    )
    for i, row in enumerate(review["rows"]):
        evidence = row["evidence"]["thermochemistry"]
        assert evidence["status"] == "unavailable" and "temperature_k" not in evidence
        assert evidence["printed_temperatures_k"] == ([400.0, 298.15] if i else [298.15, 400.0])
        members[i].update(row["thermal_source"])
    cases = dict(
        workers=2,
        cases=[
            dict(id=str(temp), engine="orca", parameters=dict(cold, temperature_k=temp))
            for temp in (298.15, 400.0, 330.0)
        ],
    )
    request = dict(operation="reaction_free_energies", parameters=cases)
    result = call(**request)
    low, high, absent = result["runs"]
    assert low["status"] == high["status"] == "complete", low["conformers"]
    for i, run in enumerate((low, high)):
        assert run["ensembles"]["OH"]["minimum_conformer_index"] == i
        for j, row in enumerate(run["conformers"]):
            assert row["thermal_block"]["index"] == (j if not i else 1 - j)
            assert row["thermal_block"]["count"] == 2
            assert row["observed_temperature_k"] == (298.15 if not i else 400.0)
            assert row["printed_h_hartree"] == pytest.approx(-74.96 if not i else -74.955)
    assert absent["status"] == "blocked"
    assert absent["conformers"][0]["reason"] == "orca_unique_matching_thermal_temperature_required"
    assert call(**request)["runs"] == result["runs"]
    summary = call(operation="save", document=result, path="orca-populations-scene.json")
    actions = call(operation="load", path=summary["path"])["ensemble_actions"]
    assert [action["case_id"] for action in actions] == ["298.15","400.0"]
    for action in actions:
        assert action["case_id"] == action["scene_request"]["parameters"]["case_id"]
        spectrum = action["spectra_template"]["parameters"]["ensemble"]
        assert spectrum["case_ids"] == [action["case_id"]] == [spectrum["spectral_case_id"]]

    def inspect(key):
        return call(
            operation="scene",
            path=summary["path"],
            parameters=dict(
                expected_sha256=summary["sha256"], species="OH", case_id=key, conformer_indices=[1]
            ),
        )

    for run in (low, high):
        scene = inspect(run["id"])
        assert scene["source"]["temperature_k"] == run["conditions"]["temperature_k"]
        (entry,) = scene["source"]["frame_sources"]
        assert entry["thermal_block"] == run["conformers"][1]["thermal_block"]
        assert entry["weight"] == run["conformers"][1]["weight"]
    assert inspect(absent["id"])["status"] == "blocked"
    call(
        operation="export_data",
        document=result,
        format="xlsx",
        output_path="orca-temperature-blocks.xlsx",
    )
    book = load_workbook(root / "orca-temperature-blocks.xlsx", read_only=True)
    heading, *rows = book["Conformers"].values
    assert json.loads(rows[2][heading.index("thermal_block")])["index"] == 1
    book.close()
    single = dict(operation="reaction_free_energies", parameters=cold, engine="orca")
    del cold["select_thermal_by_temperature"]
    assert call(**single)["status"] == "blocked"
    cold["select_thermal_by_temperature"] = True
    first = root / members[0]["path"]
    original = first.read_text()
    first.write_text(original + "\n")
    assert call(**single)["status"] == "partial"
    del members[0]["expected_sha256"], members[0]["expected_segment_sha256"]
    for bad in [
        original.replace("400.0", "298.15"),
        original.replace("298.15K", "288.15K"),
        original.replace("0.010000 Eh", "0.100000 Eh"),
        original.replace("298.15 K", "298.15 C"),
        original.replace(
            "THERMOCHEMISTRY AT 400", "FINAL SINGLE POINT ENERGY -74.9\nTHERMOCHEMISTRY AT 400"
        ),
        original.replace(
            "THERMOCHEMISTRY AT 400", "VIBRATIONAL FREQUENCIES\nTHERMOCHEMISTRY AT 400"
        ),
    ]:
        first.write_text(bad)
        blocked = call(**single)
        assert blocked["status"] == "partial" and "weight" not in blocked["conformers"][0]
    first.write_text(original.replace("NORMAL MODES", "NORMAL MODES\nQuasi-RRHO ... true"))
    cold.update(rrho_confirmed=True, qh_cutoff_cm1=100.0)
    assert call(**single)["conformers"][0]["reason"] == "already_quasi_rrho"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_conformer_temperature_comparison_matches_stationary_records_not_index(analysis, engine):
    root, call = analysis
    cold, hot = (_only_ensemble(root, engine, temperature) for temperature in (298.15, 400.0))
    hot["species"]["OH"]["conformers"].reverse()
    changed = deepcopy(hot)
    changed["species"]["OH"]["conformers"][0]["degeneracy"] = 2
    moved = deepcopy(hot)
    member = moved["species"]["OH"]["conformers"][0]
    for row in (member, member["optimization"]):
        source = root / row["path"]
        row["path"] = "other-minimum-" + row["path"]
        (root / row["path"]).write_text(source.read_text().replace("1.00 0 0", "1.02 0 0"))
    cases = [
        dict(id=key, engine=engine, parameters=value)
        for key, value in (("cold", cold), ("hot", hot), ("changed", changed), ("moved", moved))
    ]
    pairs = [["cold", name] for name in ("hot", "changed", "moved")]
    request = dict(operation="reaction_free_energies", parameters=dict(cases=cases, compare=pairs))
    result = call(**request)
    assert all(run["status"] == "complete" for run in result["runs"])
    comparison, changed_g, changed_geometry = result["comparisons"]
    assert comparison["status"] == "compared", comparison
    assert comparison["kind"] == "temperature_populations"
    assert "right_minus_left_kj_mol" not in comparison
    assert [changed_g["status"], changed_geometry["status"]] == ["blocked", "blocked"]
    for i, item in enumerate(comparison["population_changes"]):
        left = result["runs"][0]["conformers"][i]
        right = result["runs"][1]["conformers"][1 - i]
        assert (
            item["stationary_identity"]
            == left["stationary_identity"]
            == right["stationary_identity"]
        )
        assert item["left_index"] == i and item["right_index"] == 1 - i
        assert item["right_minus_left_percentage_points"] == pytest.approx(
            100 * (right["weight"] - left["weight"])
        )
    path = engine + "-temperature-changes.xlsx"
    call(operation="export_data", document=result, output_path=path, format="xlsx")
    book = load_workbook(root / path, read_only=True)
    headers, first, last = book["Population changes"].values
    assert first[headers.index("right_index")] == 1 and last[headers.index("right_index")] == 0
    assert first[headers.index("left_temperature_k")] == 298.15
    assert first[headers.index("right_temperature_k")] == 400.0
    assert first[headers.index("right_minus_left_percentage_points")] > 0
    book.close()
    selection = dict(species="OH", quantity="weight", compare=pairs[0])
    request["parameters"]["plot_ensemble"] = selection
    chart = engine + "-temperature-pair.plot.json"
    receipt = call(**request, plot_path=chart)
    assert receipt["plot"]["status"] == "saved", receipt["plot"]
    tool = "visualization_scientific_plot"
    plot = call(tool=tool, operation="load", path=chart)["document"]
    assert plot["kind"] == "bar" and plot["y_axis"]["unit"] == "%"
    a, b = plot["datasets"]
    assert "298.15 K" in a["label"] and "400 K" in b["label"]
    for i, (left, right) in enumerate(zip(a["points"], b["points"], strict=True)):
        assert left["x"] == right["x"] == i
        matched = comparison["population_changes"][i]
        assert right["y"] - left["y"] == pytest.approx(
            matched["right_minus_left_percentage_points"]
        )
        source = b["source"]["point_sources"][right["point_id"]]
        assert (
            source["index"] == 1 - i
            and source["stationary_identity"] == matched["stationary_identity"]
        )
    call(tool=tool, operation="export", path=chart, output_stem=engine + "-bars", formats=["svg"])
    assert (root / (engine + "-bars.svg")).stat().st_size > 500
    selection["compare"] = pairs[1]
    refused = call(**request, plot_path=engine + "-conflicting.plot.json")
    assert refused["plot"]["status"] == "blocked"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_sp_population_shift_keeps_original_reference_even_if_minimum_changes(analysis, engine):
    root, call = analysis
    base = _only_ensemble(root, engine)
    high = deepcopy(base)
    high["single_point_model"] = _example(engine, "thermal_correction")["parameters"][
        "single_point_model"
    ]
    members = high["species"]["OH"]["conformers"]
    for i, member in enumerate(members):
        text = _outputs(engine, member["candidate_id"])[0][2]
        text = text.replace("0.97", "1.00") if i else text.replace("-75.2", "-75.203")
        path = f"{engine}-reordered-{i}.out"
        (root / path).write_text(text)
        member["single_point"] = dict(path=path, candidate_id=member["candidate_id"])
    members.reverse()
    foreign = deepcopy(high)
    other = foreign["species"]["OH"]["conformers"][0]
    name = engine + "-other-frequency.out"
    (root / name).write_text((root / other["path"]).read_text().replace("-74.99", "-74.988"))
    other["path"] = name
    cases = [
        dict(id=name, engine=engine, parameters=model)
        for name, model in (("thermal", base), ("MP2", high), ("unrelated", foreign))
    ]
    pair = ["thermal", "MP2"]
    request = dict(
        operation="reaction_free_energies",
        parameters=dict(
            cases=cases,
            compare_single_point=[pair, ["thermal", "unrelated"], pair[::-1]],
            plot_ensemble=dict(species="OH", quantity="weight", compare=pair),
        ),
    )
    chart = engine + "-shift.plot.json"
    result = call(**request, plot_path=chart)
    assert all(run["status"] == "complete" for run in result["runs"])
    correction, wrong, reversed_order = result["comparisons"]
    assert correction["status"] == "compared", correction
    assert wrong["status"] == reversed_order["status"] == "blocked"
    assert "population_changes" not in wrong
    shifted, anchor = correction["population_changes"]
    assert shifted["left_index"] == 0 and shifted["right_index"] == 1
    assert shifted["reference_left_index"] == 1 and shifted["reference_right_index"] == 0
    assert shifted["left_relative_g_kj_mol"] == pytest.approx(2.6255, abs=0.0001)
    assert shifted["right_relative_g_same_reference_kj_mol"] == pytest.approx(-5.251, abs=0.0001)
    assert anchor["right_relative_g_same_reference_kj_mol"] == 0
    assert shifted["right_minus_left_percentage_points"] > 0
    assert result["plot"]["status"] == "saved"
    doc = call(tool="visualization_scientific_plot", operation="load", path=chart)["document"]
    assert "MP2" in doc["datasets"][1]["label"]
    assert doc["datasets"][1]["points"][0]["y"] == pytest.approx(100 * shifted["right_weight"])
    bookname = engine + "-shift.xlsx"
    call(operation="export_data", document=result, format="xlsx", output_path=bookname)
    book = load_workbook(root / bookname, read_only=True)
    heading, first, second = book["Population changes"].values
    assert first[heading.index("right_relative_g_same_reference_kj_mol")] == pytest.approx(
        -5.251, abs=0.0001
    )
    assert second[heading.index("reference_right_index")] == 0
    book.close()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_representative_outputs_after_translation_and_rotation_feed_followup(analysis, engine):
    root, call = analysis
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(charge=0, multiplicity=2)
    stem = "aligned-" + engine
    spec = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    request = dict(
        operation="output_summaries",
        output_stem=stem,
        parameters=dict(
            sources=[],
            detail="compact",
            optimization_review={engine: options},
        ),
    )
    # 1 and 2 coincide after a rigid rotation/translation and differ in input title.
    for i, distance in enumerate((0.97, 0.97, 1.04, 1.10)):
        (text, _, _), geometry, end = _outputs(engine, str(i) * 64)
        filename = f"{stem}-{i}.out"
        if i == 1:
            if engine == "gaussian":
                moved = geometry.replace("1 8 0 0 0 0", "1 8 0 2 1 0").replace(
                    "2 1 0 0.97 0 0", "2 1 0 2 1.97 0"
                )
            else:
                moved = geometry.replace("O 0 0 0", "O 2 1 0").replace("H 0.97 0 0", "H 2 1.97 0")
            text = text.replace(geometry, moved)
        if i == 3:
            text = text.replace(end, "")
        (root / filename).write_text(text.replace("0.97", str(distance)))
        request["parameters"]["sources"].append(dict(spec, path=filename))
    legacy = call(**request)
    assert legacy["optimization_counts"] == {"ready": 3, "blocked": 1}
    assert (
        legacy["rows"][0]["optimization"]["candidate_id"]
        != legacy["rows"][1]["optimization"]["candidate_id"]
    )
    assert "same_geometry_as_output" not in legacy["optimization_comparisons"][1]
    options.update(geometry_review={"rmsd_angstrom": 0.001, "symmetry_aware": True})
    saved = call(**request, output_path=stem + ".json")
    assert saved["optimization_counts"] == legacy["optimization_counts"], saved
    selection = saved["representative_selections"][engine]
    assert selection == {"outputs": [1, 3], "expected_sha256": saved["sha256"]}
    reopened = call(operation="load", path=stem + ".json")
    assert reopened["representative_selections"] == saved["representative_selections"]
    selection = reopened["representative_selections"][engine]
    report = reopened["document"]
    assert report["analysis_id"] != legacy["analysis_id"]
    group = report["geometry_review"][engine]
    assert group["status"] == "partial"
    assert group["representative_outputs"] == [1, 3]
    assert group["excluded_outputs"] == [4]
    matching = group["matches"]
    assert [m["representative_output"] for m in matching] == [1, 1, 3]
    assert matching[1]["rmsd_to_representative_angstrom"] < 1e-5
    assert matching[1]["matching_atom_map"] == [0, 1]
    book_path = stem + ".xlsx"
    call(operation="export_data", document=report, output_path=book_path, format="xlsx")
    book = load_workbook(root / book_path, read_only=True)
    headers, *entries = book["Optimization review"].values
    table = [dict(zip(headers, line, strict=True)) for line in entries]
    book.close()
    assert [row["representative_output"] for row in table] == [1, 1, 3, None]
    assert table[1]["rmsd_to_representative_angstrom"] < 1e-5
    assert table[1]["rmsd_threshold_angstrom"] == 0.001
    assert table[3]["reason"] and not list(
        root.glob(stem + ("-*.gjf" if engine == "gaussian" else "-*.inp"))
    )
    generated = call(
        operation="conformer_inputs",
        engine=engine,
        source_path=stem + ".json",
        output_stem=stem + "-chosen",
        parameters={"optimization_selection": selection},
    )
    assert generated["status"] == "complete", generated
    assert [item["output"] for item in generated["candidates"]] == [1, 3]
    for row in generated["candidates"]:
        assert set(row["artifacts"]) == {"single_point", "frequency"}
        assert (
            row["candidate_id"] == report["rows"][row["output"] - 1]["optimization"]["candidate_id"]
        )
    page = call(**{**request, "parameters": {**request["parameters"], "page": {"limit": 2}}})
    assert "geometry_review" not in page
    options["geometry_review"]["rmsd_angstrom"] = -1
    invalid = call(**request)
    assert invalid["optimization_counts"] == legacy["optimization_counts"]
    assert invalid["geometry_review"][engine]["reason"] == "positive_rmsd_required"
    options["geometry_review"] = {"rmsd_angstrom": 0.001}
    first = root / request["parameters"]["sources"][0]["path"]
    first.write_text(
        first.read_text().replace(" Opt", " Opt TightSCF" if engine == "orca" else " Opt NoSymm")
    )
    mixed = call(**request)
    assert mixed["optimization_counts"] == legacy["optimization_counts"], mixed["rows"][0]
    assert mixed["geometry_review"][engine]["reason"] == "same_optimization_route_required"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_optimization_precision_is_not_a_high_level_sp_setting(analysis, engine):
    root, call = analysis
    gaussian = engine == "gaussian"
    extra = "Opt=Tight SCF=Tight NoSymm" if gaussian else "TightOpt TightSCF"
    setting = "SCF=Tight" if gaussian else "TightSCF"
    key = "a" * 64
    (opt, _, _), _, _ = _outputs(engine, key)
    output = root / ("precision-" + engine + ".out")
    review = _example(engine, "thermal_sources")
    review["parameters"]["sources"] = [dict(review["parameters"]["sources"][0], path=output.name)]
    seed = _example(engine, "optimized_inputs")
    seed["output_stem"] = "precision-" + engine

    def follow(words, stem=None):
        output.write_text(opt.replace(" Opt\n", " " + words + "\n", 1))
        pin = call(**review)["rows"][0]["thermal_source"]
        seed["parameters"]["optimization_source"] = pin
        return call(**dict(seed, output_stem=stem or seed["output_stem"]))

    result = follow(extra)
    assert result["status"] == "complete", result
    (row,) = result["candidates"]
    child = {}
    for job, artifact in row["artifacts"].items():
        content = (root / artifact["path"]).read_text()
        assert row["candidate_id"] in content and "0 2\n" in content
        child[job] = next(
            line for line in content.splitlines() if line.startswith("#" if gaussian else "!")
        )
    freq, sp = child["frequency"], child["single_point"]
    assert setting in freq.split() and setting not in sp.split()
    assert "HF" in freq and "MP2" in sp and "Freq" in freq and "SP" in sp
    assert all("opt" not in line.lower() for line in child.values())
    assert all(("NoSymm" if gaussian else "NoAutoStart") in line for line in child.values())
    conflict = follow(extra + (" SCF=Loose" if gaussian else " LooseSCF"), "badprec-" + engine)
    assert conflict["status"] == "blocked"
    assert not list(root.glob("badprec-" + engine + "-*"))
    if not gaussian:
        mixed = follow(extra + " Opt", "badgeom-" + engine)
        assert (
            mixed["status"] == "blocked"
            and "orca_conflicting_optimization_keywords" in mixed["blockers"]
        )
        assert not list(root.glob("badgeom-" + engine + "-*"))
    existing = follow("Opt")
    assert existing["status"] == "blocked" and "path_conflict" in existing["blockers"][0]
    assert freq in (root / row["artifacts"]["frequency"]["path"]).read_text()

    solvent = "SCRF=(CPCM,Solvent=Water)" if gaussian else "CPCM(Water)"
    for model in ("electronic_model", "single_point_model"):
        seed["parameters"][model].update(environment="Water", solvation_model="CPCM")
    standard = follow(f"Opt {setting} {solvent}", "standard-" + engine)
    assert standard["status"] == "complete", standard
    for job, deck in standard["candidates"][0]["artifacts"].items():
        content = (root / deck["path"]).read_text()
        assert solvent in content
        assert (setting in content) == (job == "frequency")


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_optimization_precision_exception_does_not_extend_to_irc(engine):
    from chem_compute_gaussian.irc import render_continuation as gaussian
    from chem_compute_orca.irc import render_continuation as orca

    args = _example(engine, "optimized_inputs")["parameters"]
    args.update(title="test", stems={"forward": "forwards"})
    record = dict(frames=[([8, 1], [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])], state=[0, 2], s2=0.75)
    if engine == "gaussian":
        record["route"] = "#p HF/def2-SVP IRC"
        assert "Opt Freq" in gaussian(record, "forward", args)["forward"]
        record["route"] += " SCF=Tight"
        with pytest.raises(ValueError, match="gaussian_irc_seed_route_contains_additional_options"):
            gaussian(record, "forward", args)
    else:
        record["route"] = "HF def2-SVP IRC TightSCF"
        assert "TightSCF Opt Freq" in orca(record, "forward", args, "")["forward"]
        record["route"] += " TightOpt"
        with pytest.raises(ValueError, match="orca_irc_seed_route_contains_additional_options"):
            orca(record, "forward", args, "")


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_pair_followup_outputs_by_verified_candidate_not_arrival_order(analysis, engine):
    root, call = analysis
    planned = []
    logs = []
    stem = "arrival-" + engine
    template = _example(engine, "thermal_sources")
    spec = template["parameters"]["sources"][0]
    for i, distance in enumerate(("0.97", "1.02")):
        parent = root / f"{stem}-parent-{i}.out"
        opt = _outputs(engine, str(i) * 64)[0][0].replace("0.97", distance)
        parent.write_text(opt)
        template["parameters"]["sources"] = [dict(spec, path=parent.name)]
        pin = call(**template)["rows"][0]["thermal_source"]
        setup = _example(engine, "optimized_inputs")
        setup["output_stem"] = stem
        setup["parameters"]["optimization_source"] = pin
        (candidate,) = call(**setup)["candidates"]
        planned.append(candidate)
        for role, part in (("frequency", 1), ("single_point", 2)):
            title = candidate["candidate_id"]
            content = _outputs(engine, title)[0][part].replace("0.97", distance)
            path = root / f"{stem}-record-{len(logs)}.out"
            path.write_text(content)
            logs.append(dict(candidate["review_sources"][role], path=path.name))
    first, second = (item["candidate_id"] for item in planned)
    options = dict(candidates=planned, degeneracies={first: 1, second: 3}, max_rmsd_angstrom=0.001)
    params = dict(
        sources=[logs[3], logs[0], logs[2], logs[1]], include_thermal_sources=True, detail="compact"
    )

    def inspect(**changes):
        return call(
            operation="output_summaries",
            parameters={**params, "followup_review": options, **changes},
        )

    summary = inspect()
    assert summary["source_counts"] == {"available": 4, "blocked": 0}
    assert "followup_review" in summary
    result = summary["followup_review"]
    assert result["status"] == "linked", result
    # The collector knows which batch is Freq/SP, but not which conformer
    # was returned first. A supplied title, however, must still match.
    by_title = [
        {key: value for key, value in item.items() if key != "candidate_id"}
        for item in params["sources"]
    ]
    automatic = inspect(sources=by_title)["followup_review"]
    assert automatic == result, automatic
    by_title[0]["candidate_id"] = first
    misleading = inspect(sources=by_title)
    assert misleading["followup_review"]["status"] == "blocked"
    assert misleading["rows"][0]["reason"] == "candidate_title_missing_or_mismatched"

    def review_sheet(document, name):
        file = f"{stem}-{name}.xlsx"
        call(operation="export_data", document=document, output_path=file, format="xlsx")
        workbook = load_workbook(root / file, read_only=True)
        columns, *entries = workbook["Followup links"].values
        workbook.close()
        return [dict(zip(columns, values, strict=True)) for values in entries]

    (rejected,) = review_sheet(misleading, "blocked")
    assert (
        rejected["status"] == "blocked"
        and rejected["reason"] == misleading["followup_review"]["reason"]
    )
    assert not rejected["role"] and not rejected["degeneracy"]
    lines = review_sheet(summary, "all")
    assert [line["output"] for line in lines] == [None, 2, 4, None, 3, 1]
    assert [line["degeneracy"] for line in lines] == [1, 1, 1, 3, 3, 3]
    assert [line["role"] for line in lines[:3]] == ["optimization", "frequency", "single_point"]
    assert lines[0]["source_candidate_id"] == "0" * 64 and lines[0]["candidate_id"] == first
    assert lines[0]["max_rmsd_angstrom"] == 0.001 and lines[0]["energy_hartree"] is None
    assert lines[2]["energy_hartree"] == pytest.approx(-75.2)
    assert lines[4]["expected_sha256"] == summary["rows"][2]["sha256"]
    assert all(line["scientifically_qualified"] is False for line in lines)
    members = result["conformers"]
    assert [m["candidate_id"] for m in members] == [first, second]
    assert [m["degeneracy"] for m in members] == [1, 3]
    assert [m["path"] for m in members] == [logs[0]["path"], logs[2]["path"]]
    assert [m["single_point"]["path"] for m in members] == [logs[1]["path"], logs[3]["path"]]
    assert [m["optimization"]["candidate_id"] for m in members] == ["0" * 64, "1" * 64]
    thermal = _example(engine, "thermal_correction")
    model = thermal["parameters"]
    model.update(ensemble_only=True)
    del model["reactions"]
    model["species"]["OH"].update(smiles="[OH]", rmsd_angstrom=0.001, conformers=members)
    checked = call(**thermal)
    assert checked["status"] == "complete", checked
    assert checked["conformers"][1]["weight"] == pytest.approx(0.75)
    report_path = stem + "-linked.json"
    saved = call(
        operation="output_summaries",
        parameters={**params, "followup_review": options},
        output_path=report_path,
    )
    assert saved["source_counts"] == summary["source_counts"]
    assert call(operation="load", path=report_path)["document"]["followup_review"] == result

    # Select a saved batch without typing species, method, titles or digests.
    assert "ensemble_templates" in saved
    loaded = call(operation="load", path=report_path)
    templates = loaded["ensemble_templates"]
    assert templates == saved["ensemble_templates"]
    edited = loaded["document"]
    edited["followup_review"]["electronic_model"]["cases"] = []
    unsafe = stem + "-unexpected-parameter.json"
    (root / unsafe).write_text(json.dumps(edited))
    inspected = call(operation="load", path=unsafe)
    assert inspected["document"] == edited and "ensemble_templates" not in inspected
    assert set(templates) == {"thermal", "corrected"}
    studies = []
    for name in ("thermal", "corrected"):
        case = templates[name]
        assert case["engine"] == engine
        settings = case["parameters"]
        settings.update(reference="1atm", target="1atm", temperature_k=298.15)
        molecule = settings["species"]["molecule"]
        molecule["rmsd_angstrom"] = 0.001
        assert "conformers" not in molecule and molecule["multiplicity"] == 2
        assert (molecule["followup_summary"]["use_single_point"] is True) == (name == "corrected")
        if name == "corrected":
            settings["single_point_model"]["max_rmsd_angstrom"] = 0.0001
        studies.append(dict(id=name, **case))
    request = dict(operation="reaction_free_energies", **templates["corrected"])
    reopened = call(**request)
    assert reopened["status"] == "complete", reopened
    assert reopened["ensembles"]["molecule"]["g_hartree"] == checked["ensembles"]["OH"]["g_hartree"]
    assert reopened["conformers"][0]["followup_summary"]["sha256"] == saved["sha256"]
    multi = call(
        operation="reaction_free_energies",
        parameters=dict(cases=studies, compare_single_point=[["thermal", "corrected"]]),
    )
    assert multi["comparisons"][0]["status"] == "compared", multi["comparisons"]
    assert multi["runs"][0]["conformers"][0]["g_hartree"] == pytest.approx(-74.99)
    assert multi["runs"][1]["conformers"][0]["g_hartree"] == pytest.approx(-75.19)
    assert all("single_point" not in entry for entry in multi["runs"][0]["conformers"])
    for index, document in enumerate((reopened, multi)):
        spreadsheet = f"{stem}-linked-{index}.xlsx"
        call(operation="export_data", document=document, output_path=spreadsheet, format="xlsx")
        workbook = load_workbook(root / spreadsheet, read_only=True)
        headers, *rows = workbook["Conformers"].values
        evidence = [json.loads(row[headers.index("followup_summary")]) for row in rows]
        workbook.close()
        assert all(item["sha256"] == saved["sha256"] for item in evidence)
        assert [item["use_single_point"] for item in evidence] == [False] * (index * 2) + [
            True,
            True,
        ]

    def invalid_summary(**updates):
        changed = deepcopy(request)
        changed["parameters"]["species"]["molecule"]["followup_summary"].update(updates)
        return call(**changed)["blockers"]

    assert invalid_summary(expected_sha256="0" * 64) == ["followup_summary_revision_mismatch"]
    assert invalid_summary(use_single_point=False) == ["followup_single_point_selection_mismatch"]
    mixed = deepcopy(request)
    mixed["parameters"]["species"]["molecule"]["conformers"] = members
    assert call(**mixed)["blockers"] == ["exclusive_ensemble_followup_summary_required"]

    # Missing a requested SP is not the same as explicitly planning Freq only.
    setup = deepcopy(setup)
    del setup["parameters"]["single_point_model"]
    setup["output_stem"] = stem + "-only"
    freq_only = call(**setup)["candidates"]
    review = dict(options, candidates=freq_only, degeneracies={second: 3})
    linked = inspect(sources=[logs[2]], followup_review=review)["followup_review"]
    assert linked["status"] == "linked" and "single_point" not in linked["conformers"][0]

    def refuses(**changes):
        group = inspect(**changes)["followup_review"]
        assert group["status"] == "blocked" and "conformers" not in group, group
        return group["reason"]

    missing_title = root / (stem + "-untitled.out")
    missing_title.write_text(_outputs(engine, "")[0][1])
    absent = dict(by_title[1], path=missing_title.name)
    assert refuses(sources=[absent, *logs[1:]]) == "output_1_requires_followup_title"
    assert refuses(sources=logs[:-1]) == "missing_followup_output"
    assert refuses(sources=[*logs, logs[1]]) == "ambiguous_followup_output"
    assert (
        refuses(followup_review={**options, "degeneracies": {first: 2}})
        == "explicit_candidate_degeneracies_required"
    )
    assert refuses(page={"limit": 2}) == "complete_followup_summary_required"
    wrong = deepcopy(planned)
    wrong[1]["artifacts"]["frequency"]["sha256"] = "0" * 64
    assert (
        refuses(followup_review={**options, "candidates": wrong})
        == "followup_input_revision_mismatch"
    )
    unproven = root / (stem + "-scf.out")
    unproven.write_text(_outputs(engine, first)[0][0])
    assert (
        refuses(sources=[dict(logs[0], path=unproven.name), *logs[1:]])
        == "followup_frequency_evidence_missing"
    )
    parent.write_text(parent.read_text() + "\n")
    assert refuses() == "optimization_source_revision_mismatch"
    assert call(**thermal)["status"] != "complete"
    assert call(**request)["status"] != "complete"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_pair_followup_outputs_from_analyzed_tasks_keep_original_parent_binding(analysis, engine):
    root, call = analysis
    stem = "followup-task-" + engine

    def analyze(files):
        result = call(
            tool="chem_compute_project_analyze",
            engine=engine,
            backend="local",
            local_outputs=files,
            execute=True,
            analysis_kind="log",
        )
        assert result["status"] == "ok", result.get("blockers")
        listing = call(tool="chem_compute_project_tasks", view="results", task_ids=list(files))
        return {r["task_id"]: r["analysis_id"] for r in listing["tasks"]}

    opt = stem + "-parent"
    (root / (opt + ".out")).write_text(_outputs(engine, "7" * 64)[0][0])
    observed = analyze({opt: opt + ".out"})
    params = _example(engine, "optimized_inputs")["parameters"]
    del params["optimization_source"]
    params.update(charge=0, multiplicity=2)
    summary = call(
        operation="output_summaries",
        output_stem=stem,
        output_path=stem + ".json",
        parameters=dict(
            optimization_review={engine: params},
            sources=[
                dict(
                    task_id=opt,
                    analysis_id=observed[opt],
                    level="SCF" if engine == "gaussian" else "FINAL",
                )
            ],
        ),
    )
    (candidate,) = call(
        operation="conformer_inputs",
        engine=engine,
        source_path=summary["path"],
        output_stem=stem,
        parameters=dict(
            optimization_selection=dict(outputs=[1], expected_sha256=summary["sha256"])
        ),
    )["candidates"]
    assert candidate["optimization_task_id"] == opt
    assert candidate.get("optimization_task_analysis_id") == observed[opt]
    key = candidate["candidate_id"]
    ids = {"single_point": stem + "-sp", "frequency": stem + "-freq"}
    for task, text in zip(reversed(ids.values()), _outputs(engine, key)[0][1:], strict=True):
        (root / (task + ".out")).write_text(text)
    confirmed = analyze({task: task + ".out" for task in ids.values()})
    sources = [
        dict(
            task_id=name,
            analysis_id=confirmed[name],
            level=candidate["review_sources"][role]["level"],
        )
        for role, name in ids.items()
    ]

    def collect(parent, **extras):
        return call(
            operation="output_summaries",
            parameters=dict(
                sources=sources,
                include_thermal_sources=True,
                detail="compact",
                followup_review=dict(
                    candidates=[parent], degeneracies={key: 1}, max_rmsd_angstrom=0.001
                ),
            ),
            **extras,
        )

    for field in ("optimization_task_analysis_id", "optimization_calculation_id"):
        stale = collect({**candidate, field: "different"})
        assert stale["followup_review"] == {
            "status": "blocked",
            "reason": "task_analysis_identity_mismatch",
        }
    saved = collect(candidate, output_path=stem + "-linked.json")
    assert saved["followup_status"] == "linked", saved
    linked = call(operation="load", path=saved["path"])["document"]["followup_review"]
    parent = linked["conformers"][0]["optimization"]
    assert parent["task_analysis_id"] == observed[opt]
    assert "calculation_id" not in parent or parent["calculation_id"]
    corrected = saved["ensemble_templates"]["corrected"]
    settings = corrected["parameters"]
    settings.update(temperature_k=298.15, reference="1atm", target="1atm")
    settings["species"]["molecule"]["rmsd_angstrom"] = 0.01
    settings["single_point_model"]["max_rmsd_angstrom"] = 0.0001
    ensemble = call(operation="reaction_free_energies", **corrected)
    assert ensemble["status"] == "complete", ensemble.get("conformers", ensemble)
    (row,) = ensemble["conformers"]
    for task, entry in (
        (opt, row["optimization"]),
        (ids["frequency"], row),
        (ids["single_point"], row["single_point"]),
    ):
        assert entry["task_id"] == task
        assert entry["task_analysis_id"] == {**observed, **confirmed}[task]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_scene_from_pinned_ensemble_keeps_discrete_population_sources(analysis, engine):
    root, call = analysis
    model = _only_ensemble(root, engine)
    # The second log prints H before O. Display order is the declared graph,
    # not whichever orientation the program happened to print.
    flipped = model["species"]["OH"]["conformers"][1]
    flipped["atom_map"] = [1, 0]
    for part in (flipped, flipped["optimization"]):
        log = root / part["path"]
        text = log.read_text()
        if engine == "gaussian":
            original = " 1 8 0 0 0 0\n 2 1 0 1.00 0 0"
            reordered = " 1 1 0 1.00 0 0\n 2 8 0 0 0 0"
        else:
            original = " O 0 0 0\n H 1.00 0 0"
            reordered = " H 1.00 0 0\n O 0 0 0"
        assert original in text
        log.write_text(text.replace(original, reordered))
    for i, member in enumerate(model["species"]["OH"]["conformers"]):
        log = root / member["path"]
        raw = log.read_text()
        if engine == "gaussian":
            raw = raw.replace(
                " Frequencies -- 3500.00\n",
                f" Frequencies -- 3500.00\n IR Inten -- {5 + 2 * i}.0\n",
            )
        else:
            table = (
                "IR SPECTRUM\n-----------\n\n"
                "Mode   freq       eps      Int      T**2         TX        TY        TZ\n"
                "      cm**-1   L/(mol*cm) km/mol    a.u.\n"
                "---------------------------------------------------------------------\n"
                f"5: 3500.00 0.0001 {5 + 2 * i}.0 0.1 ( 0.0 0.0 0.0 )\n\n"
            )
            raw = raw.replace("NORMAL MODES\n", "NORMAL MODES\n" + table)
        log.write_text(raw)
    folder = "population-scene-" + engine
    name = folder + ".json"
    request = dict(operation="reaction_free_energies", engine=engine, parameters=model)
    saved = call(**request, output_path=name)
    loaded = call(operation="load", path=name)
    report = loaded["document"]
    assert "ensemble_actions" in saved
    assert saved["ensemble_actions"] == loaded["ensemble_actions"]
    (action,) = saved["ensemble_actions"]
    assert action["species"] == "OH" and action["temperature_k"] == 298.15
    assert call(**action["scene_request"])["source"]["species"] == "OH"
    spectra = action["spectra_template"]
    spectra["parameters"]["ensemble"].update(kind="ir", fwhm=14, options={"samples": 101})
    projected = call(**spectra)
    assert projected["weighted"][0]["status"] == "available", projected
    assert [item["source_sha256"] for item in projected["weighted"][0]["members"]] == [
        row["sha256"] for row in report["conformers"]
    ]
    opts = dict(action["scene_request"]["parameters"], coordinate=[0, 1], conformer_indices=[1, 0])

    def view(**overrides):
        return call(operation="scene", path=name, parameters={**opts, **overrides})

    scene = view()
    assert scene.get("schema_version") == "chem.compute.molecular-scene.v1", scene
    assert scene["atomnos"] == [8, 1] and scene["measurements"] == [[0, 1]]
    assert "298.15" in scene["title"] and scene["bonds"] == [[0, 1]]
    source = scene["source"]
    assert source["source_sha256"] == saved["sha256"]
    assert source["analysis_id"] == report["analysis_id"]
    assert source["temperature_k"] == 298.15
    assert source["frame_sources"][0]["atom_map"] == [1, 0]
    assert scene["frames"][0][0] == [0.0, 0.0, 0.0]
    assert [row["conformer_index"] for row in source["frame_sources"]] == [1, 0]
    assert [row["coordinate"] for row in source["frame_sources"]] == pytest.approx([1.0, 0.97])
    for row, entry in zip(source["frame_sources"], reversed(report["conformers"]), strict=True):
        assert row["weight"] == entry["weight"] and row["degeneracy"] == entry["degeneracy"]
        assert row["optimized_id"] == entry["optimized_id"] and row["path"] == entry["path"]
    scene_name = folder + ".scene.json"
    stored = call(operation="scene", path=name, parameters=opts, output_path=scene_name)
    assert stored["status"] == "saved"
    assert call(operation="load", path=scene_name)["document"] == scene
    exported = call(
        operation="export_data", path=scene_name, format="xyz", output_path=folder + ".extxyz"
    )
    assert [frame["frame_index"] for frame in exported["frame_origins"]] == [1, 0]
    assert exported["frame_origins"][0]["atom_map"] == [1, 0]
    assert exported["frame_origins"][0]["analysis_id"] == report["analysis_id"]
    assert exported["frame_origins"][0]["temperature_k"] == 298.15
    template = exported["candidate_preview_template"]
    template["parameters"]["rmsd_angstrom"] = 0.001
    reread = call(**template, engine=engine)
    assert [row["candidate_id"] for row in reread["candidates"]] == [
        frame["optimized_id"] for frame in source["frame_sources"]
    ]
    still = call(operation="render", path=scene_name, output_stem=folder, formats=["png"], dpi=90)
    assert (root / still["artifacts"][0]["path"]).read_bytes().startswith(b"\x89PNG")
    assert view(conformer_indices=[0, 0])["status"] == "blocked"
    assert view(expected_sha256="0" * 64)["status"] == "blocked"
    assert view(case_id="other")["status"] == "blocked"
    selected = view(conformer_indices=[0])["source"]["frame_sources"][0]
    assert selected["weight"] == report["conformers"][0]["weight"] < 1
    fake = deepcopy(report)
    for row in fake["conformers"]:
        row["weight"] = 0.5
    (root / name).write_text(json.dumps(fake))
    edited = hashlib.sha256((root / name).read_bytes()).hexdigest()
    assert view(expected_sha256=edited)["blockers"] == ["ensemble_scene_population_mismatch"]
    batch = call(
        operation="reaction_free_energies",
        parameters={"cases": [dict(id="first", engine=engine, parameters=model)]},
        output_path=folder + "-conditions.json",
    )
    name = batch["path"]
    opts["expected_sha256"] = batch["sha256"]
    assert batch["ensemble_actions"] == call(operation="load", path=name)["ensemble_actions"]
    selected_spectrum = batch["ensemble_actions"][0]["spectra_template"]
    selected_spectrum["parameters"]["ensemble"].update(kind="ir", fwhm=14, options={"samples": 101})
    assert call(**selected_spectrum)["weighted"][0]["points"] == projected["weighted"][0]["points"]
    assert view()["status"] == "blocked"
    assert view(case_id="first")["frames"] == scene["frames"]
    stale = root / report["conformers"][0]["path"]
    stale.write_text(stale.read_text() + "\n")
    assert view(case_id="first")["blockers"] == ["ensemble_scene_source_revision_mismatch"]


@pytest.mark.parametrize(
    ("engine", "smiles", "charge", "mult", "wrong"),
    [("gaussian", "[OH]", 0, 2, 4), ("orca", "[OH+]", 1, 3, 1)],
)
def test_selected_molecular_scene_xyz_reenters_quantum_input_review(
    analysis, engine, smiles, charge, mult, wrong
):
    from chem_compute_core.project_structure_io import read_xyz_record

    root, call = analysis
    stem = "roundtrip-" + engine
    digest = "2" * 64
    comment = f"charge={charge} multiplicity={mult} native_ensemble_sha256=sha256:{digest} native_frame_index="
    initial = root / (stem + "-initial.xyz")
    initial.write_text(
        f"2\n{comment}7\nH 0.9712345679 0 0\nO 0 0 0\n2\n{comment}8\nO 0 0 0\nH 1.02 0 0\n"
    )
    preview = call(
        operation="conformer_inputs",
        engine=engine,
        source_path=initial.name,
        parameters=dict(
            smiles=smiles,
            charge=charge,
            multiplicity=mult,
            rmsd_angstrom=0.001,
            review_only=True,
            atom_maps=[[1, 0], [0, 1]],
            preview_scene=dict(frame_indices=[1, 0]),
        ),
    )
    scene = preview["scene"]
    filename = stem + ".scene.json"
    call(operation="save", path=filename, document=scene)
    export = dict(operation="export_data", format="xyz", path=filename)
    saved = call(**export, output_path=stem + ".extxyz")
    payload = (root / saved["path"]).read_bytes()
    assert saved["sha256"] == hashlib.sha256(payload).hexdigest()
    for i, j in enumerate([1, 0]):
        atoms, record = read_xyz_record(payload, i)
        assert atoms.positions.tolist() == scene["frames"][i]
        assert record["charge"]["value"] == charge and record["spin_multiplicity"]["value"] == mult
        assert record["declared_native_frame"] == dict(ensemble_sha256=digest, frame_index=j + 7)
        assert [a["parent_source_index"] for a in record["atom_properties"]] == scene["source"][
            "frame_sources"
        ][i]["atom_map"]
    one = call(**export, output_path=stem + "-selected.xyz", parameters=dict(frame_index=1))
    single = (root / one["path"]).read_bytes()
    assert all(len(line.split()) == 4 for line in single.splitlines()[2:])
    assert read_xyz_record(single, 0)[0].positions.tolist() == scene["frames"][1]
    assert one["frame_origins"] == [saved["frame_origins"][1]]
    assert one["frame_origins"][0]["scene_index"] == 1
    assert one["frame_origins"][0]["frame_index"] == 0
    assert one["frame_origins"][0]["atom_map"] == [1, 0]
    for kind in ("xyz", "extxyz"):
        collision = root / (stem + "-collision." + kind)
        collision.write_text("existing")
        assert call(**export, output_path=collision.name)["status"] == "blocked"
        assert collision.read_text() == "existing"
    legacy = call(
        operation="export_data",
        document={"atomnos": [1, 1], "frames": [[[0, 0, 0], [0.7, 0, 0]]]},
        format="xyz",
        output_path=stem + "-legacy.xyz",
    )
    assert "candidate_preview_template" not in legacy
    assert read_xyz_record((root / legacy["path"]).read_bytes(), 0)[0].numbers.tolist() == [1, 1]

    target = "orca" if engine == "gaussian" else "gaussian"
    request = dict(saved["candidate_preview_template"], engine=target, output_stem=stem + "-new")
    reviewed = call(**request)
    assert [item["candidate_id"] for item in reviewed["candidates"]] == [
        item["candidate_id"] for item in reversed(preview["candidates"])
    ]
    params = request["parameters"]
    assert params["multiplicity"] == mult and params["charge"] == charge
    assert "atom_maps" not in params
    conflict = call(**dict(request, parameters=dict(params, multiplicity=wrong)))
    assert conflict["blockers"] == ["candidate_electronic_state_mismatch"]
    params.update(selection=reviewed["selection"], review_only=False)
    if target == "orca":
        params.update(nprocs=1, maxcore_mb=512, keywords="HF def2-SVP Opt")
    else:
        params.update(nprocshared=1, memory="512MB", route="# HF/def2-SVP Opt")
    generated = call(**request)
    assert generated["status"] == "complete", generated
    for item in generated["candidates"]:
        text = (root / item["artifact"]["path"]).read_text()
        assert item["candidate_id"] in text and f"{charge} {mult}\n" in text
    (root / saved["path"]).write_bytes(payload + b"\n")
    assert call(**request)["blockers"] == ["candidate_source_revision_mismatch"]


def _nmr_log(engine):
    (text, _, _), _, end = _outputs(engine, "6" * 64)
    if engine == "gaussian":
        shielding = " 2 H Isotropic = 25.2 Anisotropy = 1.0\n"
        text = text.replace(" Opt\n", " NMR\n").replace(
            "Optimization completed.\nStationary point found.\n", ""
        )
    else:
        shielding = " CHEMICAL SHIELDING SUMMARY (ppm)\n Nucleus Element Isotropic Anisotropy\n 1 H 25.2 1.0\n"
        text = (
            text.replace(" Opt\n", " NMR\n")
            .replace("THE OPTIMIZATION HAS CONVERGED\n", "")
            .replace("FINAL ENERGY EVALUATION AT THE STATIONARY POINT\n", "")
            .replace("OPTIMIZATION RUN DONE\n", "")
        )
    return text.replace(end, shielding + end)


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_spectra_reopen_analyzed_nmr_task_before_using_cached_file(analysis, engine):
    root, call = analysis
    task = "shielding-" + engine
    name = task + ".out"
    log = root / name
    log.write_text(_nmr_log(engine))
    imported = call(
        tool="chem_compute_project_analyze",
        engine=engine,
        backend="local",
        local_outputs={task: name},
        execute=True,
        analysis_kind="log",
    )
    assert imported["status"] == "ok", imported
    (listed,) = call(tool="chem_compute_project_tasks", view="results", task_ids=[task])["tasks"]
    settings = dict(
        kind="nmr",
        method="HF",
        basis="def2-SVP",
        reference_name="TMS",
        reference_method="HF",
        reference_basis="def2-SVP",
        reference_ppm=31.2,
        element="H",
        fwhm=0.1,
    )
    by_task = dict(settings, task_id=task, analysis_id=listed["analysis_id"])
    manual = dict(settings, engine=engine, path=name, segment_index=0)
    explicit = {**by_task, **manual}
    sources = [
        manual,
        by_task,
        dict(explicit, analysis_id="old"),
        dict(explicit, task_id="absent"),
        dict(explicit, segment_index=1),
        dict(explicit, path="other.out"),
    ]
    options = dict(detail="compact", cache_projections=True)
    result = call(operation="spectra_batch", parameters=dict(options, sources=sources))
    direct, selected, stale, missing, segment, path = result["rows"]
    assert selected["status"] == "available", selected
    assert selected["task_id"] == task and selected["task_analysis_id"] == listed["analysis_id"]
    assert (
        selected["path"] == name
        and selected["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    )
    assert direct["processing_id"] == selected["processing_id"]
    assert selected["sticks"][0]["x"] == pytest.approx(6.0)
    assert selected["sticks"][0]["atom_index"] == 1
    assert stale["reason"] == "task_analysis_identity_mismatch"
    assert missing["reason"] == "analyzed_project_task_required"
    assert segment["reason"] == "task_segment_mismatch"
    assert path["reason"] == "task_output_identity_mismatch"
    assert result["parsed_segments"] == result["processed_spectra"] == 1
    filename = task + ".xlsx"
    call(operation="export_data", document=result, output_path=filename, format="xlsx")
    book = load_workbook(root / filename, read_only=True)
    columns, _, evidence, *_ = book["Spectra"].values
    assert evidence[columns.index("task_analysis_id")] == listed["analysis_id"]
    book.close()
    plot = task + ".plot.json"
    plotted = call(
        operation="spectra_batch", parameters=dict(options, sources=[by_task]), plot_path=plot
    )
    assert plotted["plot"]["status"] == "saved"
    figure = json.loads((root / plot).read_bytes())
    (dataset,) = figure["datasets"]
    assert dataset["source"]["task_id"] == task
    assert dataset["source"]["task_analysis_id"] == listed["analysis_id"]
    assert dataset["source"]["source_sha256"] == selected["sha256"]
    assert dataset["sticks"][0]["x"] == selected["sticks"][0]["x"]
    assert figure["x_axis"]["reverse"] is True
    log.write_text(log.read_text().replace("25.2", "25.3"))
    (changed,) = call(operation="spectra_batch", parameters=dict(options, sources=[by_task]))[
        "rows"
    ]
    assert changed["reason"] == "spectral_source_revision_mismatch"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_calculated_nmr_reference_from_second_task_and_file(analysis, engine):
    root, call = analysis
    base = "nmr-calculated-" + engine
    jobs = {base: base + ".out", base + "-std": base + "-std.out"}
    gaussian = engine == "gaussian"
    water = " SCRF=(PCM,Solvent=Water)" if gaussian else " CPCM(Water)"
    text = _nmr_log(engine).replace(" NMR", " NMR" + water)
    sample, standard = (root / name for name in jobs.values())
    sample.write_text(text)
    standard.write_text(text.replace("25.2", "31.2"))
    result = call(
        tool="chem_compute_project_analyze",
        engine=engine,
        backend="local",
        local_outputs=jobs,
        execute=True,
        analysis_kind="log",
    )
    assert result["status"] == "ok", result
    listed = call(tool="chem_compute_project_tasks", view="results", task_ids=list(jobs))
    tasks = {
        v["task_id"]: dict(task_id=v["task_id"], analysis_id=v["analysis_id"])
        for v in listed["tasks"]
    }
    spec = dict(
        **tasks[base],
        kind="nmr",
        method="HF",
        basis="def2-SVP",
        element="H",
        isotope="1H",
        reference_name="synthetic",
        fwhm=0.1,
        options={"samples": 101},
        environment="Water",
        solvation_model="PCM" if gaussian else "CPCM",
    )
    manual = dict(spec, reference_method="HF", reference_basis="def2-SVP", reference_ppm=31.2)
    reference = dict(tasks[base + "-std"], isotope="1H", atom_index=1)
    measured = dict(
        atom_index=1,
        isotope="1H",
        element="H",
        reference_name="synthetic",
        value=5.75,
        unit="ppm",
        source="synthetic assignment",
    )
    binding = dict(spec, reference_source=reference, experimental=[measured])

    def pinned(log):
        return dict(
            path=log.name,
            expected_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
            segment_index=0,
            isotope="1H",
            atom_index=1,
        )

    def run(*sources, **kwargs):
        return call(
            operation="spectra_batch",
            parameters=dict(sources=list(sources), cache_projections=True),
            **kwargs,
        )

    plot = base + ".plot.json"
    result = run(binding, manual, dict(spec, reference_source=pinned(standard)), plot_path=plot)
    linked, hand, file = result["rows"]
    assert linked["status"] == "available", linked
    assert linked["points"] == hand["points"] == file["points"]
    assert linked["sticks"][0]["x"] == hand["sticks"][0]["x"] == pytest.approx(6.0)
    reference_record = linked["nmr_reference"]
    assert reference_record["task_analysis_id"] == reference["analysis_id"]
    assert reference_record["atom_index"] == 1 and reference_record["shielding_ppm"] == 31.2
    assert reference_record["declared_isotope"] == "1H"
    assert reference_record["environment"] == "Water"
    assert linked["sample_shieldings"][0]["shielding_ppm"] == 25.2
    assert result["parsed_segments"] == 2
    dataset = json.loads((root / plot).read_bytes())["datasets"][0]
    parameters = dataset["source"]["spectrum_parameters"]
    assert parameters["raw_sticks"][0]["experimental"] == measured
    assert parameters["raw_sticks"][0]["residual"] == pytest.approx(0.25)
    assert parameters["nmr_reference"] == reference_record
    assert parameters["raw_sticks"][0]["shielding_ppm"] == 25.2
    assert dataset["source"]["task_id"] == base
    path = base + ".xlsx"
    call(operation="export_data", document=result, output_path=path, format="xlsx")
    book = load_workbook(root / path, read_only=True)
    header, sample_row, ref_row, *_ = book["NMR shielding"].values
    assert sample_row[header.index("shielding_ppm")] == 25.2
    assert ref_row[header.index("shielding_ppm")] == 31.2
    assert ref_row[header.index("task_id")] == base + "-std"
    assert ref_row[header.index("declared_isotope")] == "1H"
    cols, assigned, *_ = book["Sticks"].values
    assert assigned[cols.index("residual")] == pytest.approx(0.25)
    book.close()

    alternate = root / (base + "-other.out")
    alternate.write_text(standard.read_text().replace("Water", "Ethanol"))
    other = root / (base + "-other-method.out")
    other.write_text(standard.read_text().replace("HF", "PBE"))
    conflicts = run(
        dict(manual, reference_source=reference),
        dict(spec, reference_source=dict(reference, isotope="2H")),
        dict(spec, reference_source=dict(reference, atom_index=0)),
        dict(spec, reference_source=dict(reference, analysis_id="old")),
        dict(spec, reference_source=pinned(alternate)),
        dict(spec, reference_source=pinned(other)),
        dict(binding, experimental=[dict(measured, isotope="2H")]),
        dict(binding, experimental=[dict(measured, atom_index=True)]),
    )
    assert [r["reason"] for r in conflicts["rows"]] == [
        "choose_manual_or_calculated_nmr_reference",
        "matching_declared_nmr_isotope_required",
        "declared_nmr_reference_site_missing",
        "task_analysis_identity_mismatch",
        "solvation_keywords_not_confirmed",
        "method_or_basis_not_confirmed",
        "experimental_nmr_isotope_mismatch",
        "experimental_assignment_mismatch",
    ]
    standard.write_text(standard.read_text().replace("31.2", "31.3"))
    stale = run(binding)["rows"][0]
    assert stale["reason"] == "spectral_source_revision_mismatch" and "points" not in stale
    assert stale["sample_shieldings"][0]["shielding_ppm"] == 25.2


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_representative_to_nmr_input_then_recover_selected_spectrum(analysis, engine):
    root, call = analysis
    stem = "optimized-nmr-" + engine
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    high = options.pop("single_point_model")
    options.update(
        followup_kind="nmr",
        smiles="OF",
        charge=0,
        multiplicity=1,
        geometry_review={"rmsd_angstrom": 0.001},
    )
    gaussian = engine == "gaussian"
    water = "SCRF=(PCM,Solvent=Water)" if gaussian else "CPCM(Water)"
    accuracy = "SCF=Tight" if gaussian else "TightSCF"
    options["electronic_model"].update(
        environment="Water", solvation_model="PCM" if gaussian else "CPCM"
    )
    text = _outputs(engine, "b" * 64)[0][0].replace(" Opt\n", f" Opt {water} {accuracy}\n")
    log = root / (stem + ".out")
    log.write_text(_hof_output(engine, text, [2, 0, 1]))
    source = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    source.update(path=log.name, atom_map=[1, 2, 0])
    review = call(
        operation="output_summaries",
        output_path=stem + ".json",
        output_stem=stem,
        parameters=dict(sources=[source], optimization_review={engine: options}),
    )
    assert review["optimization_counts"]["ready"] == 1, review
    chosen = review["representative_selections"][engine]
    prepare = dict(
        operation="conformer_inputs",
        engine=engine,
        output_stem=stem,
        source_path=review["path"],
        parameters=dict(optimization_selection=chosen),
    )
    (candidate,) = call(**prepare)["candidates"]
    assert set(candidate["artifacts"]) == {"nmr"}
    deck = root / candidate["artifacts"]["nmr"]["path"]
    contents = deck.read_text()
    assert water in contents and accuracy in contents and "0 1\n" in contents
    assert "Freq" not in contents and " MP2" not in contents and " Opt" not in contents
    assert "0.930000" in contents and candidate["candidate_id"] in contents
    assert "%chk" not in contents and (gaussian or "NoAutoStart" in contents)
    route = next(
        line for line in contents.splitlines() if line.startswith("#" if gaussian else "!")
    )
    output = root / (stem + "-child.out")
    body = _nmr_log(engine).split("\n", 1)[1].replace("6" * 64, candidate["candidate_id"])
    body = _hof_output(engine, body, [0, 1, 2])
    old_site, new_site = (
        (" 2 H Isotropic", " 3 H Isotropic") if gaussian else (" 1 H 25.2", " 2 H 25.2")
    )
    body = body.replace(old_site, new_site)
    output.write_text(route + "\n" + body)
    spec = dict(
        candidate["review_sources"]["nmr"],
        path=output.name,
        max_rmsd_angstrom=0.001,
        element="H",
        reference_name="synthetic",
        reference_method="HF",
        reference_basis="def2-SVP",
        reference_ppm=31.2,
        fwhm=0.1,
        options={"samples": 101},
    )

    def reread(**changes):
        return call(operation="spectra_batch", parameters=dict(sources=[{**spec, **changes}]))[
            "rows"
        ][0]

    plot = stem + ".plot.json"
    report = call(operation="spectra_batch", parameters=dict(sources=[spec]), plot_path=plot)
    checked = report["rows"][0]
    assert checked["status"] == "available", checked
    assert checked["nmr_followup"]["candidate_id"] == candidate["candidate_id"]
    assert checked["nmr_followup"]["rmsd_angstrom"] < 1e-6
    assert checked["sticks"][0]["x"] == pytest.approx(6)
    assert checked["sticks"][0]["atom_index"] == 2
    assert checked["sticks"][0]["optimization_atom_index"] == 0
    assert checked["nmr_followup"]["atom_map"] == [1, 2, 0]
    (dataset,) = json.loads((root / plot).read_bytes())["datasets"]
    assert dataset["source"]["spectrum_parameters"]["nmr_followup"] == checked["nmr_followup"]
    path = stem + ".xlsx"
    call(operation="export_data", document=report, output_path=path, format="xlsx")
    book = load_workbook(root / path, read_only=True)
    columns, values = book["Sticks"].values
    assert values[columns.index("optimization_atom_index")] == 0
    columns, values = book["Spectra"].values
    assert json.loads(values[columns.index("nmr_followup")]) == checked["nmr_followup"]
    book.close()
    assert reread(max_rmsd_angstrom=0)["reason"] == "positive_nmr_followup_rmsd_required"
    output.write_text(route.replace("Water", "Ethanol") + "\n" + body)
    assert reread()["reason"] == "solvation_keywords_not_confirmed"
    output.write_text(route + "\n" + body.replace(new_site, old_site))
    assert reread()["reason"] == "nmr_followup_shielding_atom_mismatch"
    output.write_text(route + "\n" + body.replace("0.93", "0.88"))
    assert reread()["reason"] == "nmr_followup_geometry_mismatch"
    output.write_text(route + "\n" + body.replace(candidate["candidate_id"], "a" * 64))
    assert reread()["reason"] == "nmr_followup_candidate_mismatch"
    output.write_text(route + "\n" + body)
    direct = dict(candidate["followup_parameters"], single_point_model=high)
    mixed = call(operation="conformer_inputs", engine=engine, output_stem=stem, parameters=direct)
    assert mixed["blockers"] == ["choose_nmr_or_thermal_followup"]
    deck.write_text("different")
    assert reread()["reason"] == "nmr_followup_input_revision_mismatch"
    assert "path_conflict" in call(**prepare)["blockers"][0]
    assert deck.read_text() == "different"


def test_imaginary_review_opens_both_negative_modes_from_compact_summary(analysis):
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        frame,
    )

    root, call = analysis
    text = (
        " #p HF/STO-3G Freq\n -----\n"
        + STATE
        + frame(1.4)
        + ENERGY
        + MODES.replace("200.00", "-20.00")
        + END
    )
    logs = ["negative.log", "positive.log", "uncertain.log", "duplicate-mode.log"]
    for name, data in zip(
        logs,
        (
            text,
            text.replace("-100.00", "100.00").replace("-20.00", "20.00"),
            text.replace(END, ""),
            text.replace("-20.00", "-100.00"),
        ),
        strict=True,
    ):
        (root / name).write_text(data)
    specs = [dict(path=path, engine="gaussian", level="SCF", atom_map=[2, 0, 1]) for path in logs]
    receipt = call(
        operation="output_summaries",
        output_path="reviewed-modes.json",
        parameters=dict(imaginary_review=True, sources=specs, detail="compact"),
    )
    assert receipt["imaginary_review_counts"] == dict(
        available=1, none_printed=1, partial=0, blocked=2
    ), receipt
    report = call(operation="load", path=receipt["path"])["document"]
    matched, none, missing, ambiguous = [r["imaginary_review"] for r in report["rows"]]
    assert none["negative_count"] == 0 and "negative_count" not in missing
    assert ambiguous["negative_count"] == 2
    assert all("vibration_request" not in row for row in ambiguous["modes"])
    assert "frequencies_cm1" not in report["rows"][0]["evidence"]["vibrations"]
    first, second = matched["modes"]
    assert first["leading_atoms"] == [
        dict(atom_index=0, source_atom_index=2, element="H", relative_motion=1)
    ]
    assert second["leading_atoms"][0]["source_atom_index"] == 0
    book_name = "mode-review.xlsx"
    call(operation="export_data", document=report, format="xlsx", output_path=book_name)
    book = load_workbook(root / book_name, read_only=True)
    headers, *rows = book["Imaginary review"].values
    book.close()
    assert [row[headers.index("status")] for row in rows] == [
        "available",
        "available",
        "none_printed",
        "blocked",
        "blocked",
        "blocked",
    ]
    for mode, line, atom in zip([first, second], rows[:2], [0, 1], strict=True):
        request = json.loads(line[headers.index("vibration_request")])
        assert request == mode["vibration_request"]
        request["parameters"].update(frame_count=4, amplitude_angstrom=0.2)
        scene = call(**request)
        assert (
            scene["atomnos"] == [1, 6, 7]
            and scene["source"]["frequency_cm1"] == mode["frequency_cm1"]
        )
        assert scene["frames"][1][atom][0] - scene["frames"][3][atom][0] == pytest.approx(0.4)
        motion = scene["source"]["mode_motion"]["atoms"]
        assert [a["source_atom_index"] for a in motion] == [2, 0, 1]
        assert motion[atom]["positive_displacement_angstrom"] == [.2, 0, 0]
    changed = deepcopy(first["vibration_request"])
    changed["parameters"]["mode_index"] = 1
    assert call(**changed)["reason"] == "vibration_source_or_mode_mismatch"
    (root / logs[0]).write_text(text + "\n")
    assert call(**first["vibration_request"])["reason"] == "vibration_source_or_mode_mismatch"


def test_imaginary_review_uses_only_paired_orca_displacements(analysis):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, "orca")
    masses = (
        " NO LB ZA FRAG MASS X Y Z\n 0 C 6.0000 0 12.011 0 0 0\n"
        " 1 O 8.0000 0 15.999 0 0 0\n 2 H 1.0000 0 1.008 0 0 0\n\n"
    )
    output = root / "ordinary-frequency.out"
    output.write_text(
        masses
        + (root / "ts.out")
        .read_text()
        .replace("THE OPTIMIZATION HAS CONVERGED\n", "")
        .replace("def2-SVP", "def2-SVP Freq")
    )
    mode = root / "ordinary.hess"
    mode.write_text(_mode_hess(True))
    wrong = root / "different.hess"
    wrong.write_text(_mode_hess(True).replace("12.011", "13.003"))

    def pinned(path):
        return dict(path=path.name, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    spec = dict(engine="orca", path=output.name, level="FINAL")
    companion = pinned(mode)
    sources = [
        spec,
        dict(spec, mode_source=companion),
        dict(spec, mode_source=pinned(wrong)),
        dict(spec, mode_source=dict(companion, expected_sha256="0" * 64)),
    ]
    result = call(
        operation="output_summaries", parameters=dict(imaginary_review=True, sources=sources)
    )
    assert result["parsed_source_count"] == 1
    missing, paired, mismatch, stale = [r["imaginary_review"] for r in result["rows"]]
    assert missing["negative_count"] == 1 and "vibration_request" not in missing["modes"][0]
    assert missing["recovery"] == "supply_paired_mode_source_path_and_expected_sha256"
    assert mismatch["reason"] == "orca_hess_masses_unconfirmed"
    assert stale["reason"] == "orca_hess_source_revision_mismatch"
    assert paired["status"] == "available", paired
    (observation,) = paired["modes"]
    request = observation["vibration_request"]
    assert observation["native_index"] == request["parameters"]["mode_index"] == 5
    assert observation["frequency_index"] == 0
    scene = call(**request)
    assert scene["frames"][6][2][0] == pytest.approx(1.5)
    assert scene["source"]["mode_binding"]["thermal_path"] == output.name
    output.write_text(output.read_text() + "\n")
    assert call(**request)["reason"] == "vibration_witness_revision_mismatch"


def test_imaginary_review_task_scene_to_two_adjustable_optimization_candidates(analysis):
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        frame,
    )

    root, call = analysis
    path = root / "distorted-water.log"
    geometry = (
        frame(-0.24)
        .replace("1 6 0 0 0 0", "1 1 0 0.96 0 0")
        .replace("2 7 0 2.8", "2 8 0 0")
        .replace("0.2 0", "0.93 0")
    )
    modes = MODES.replace("1   6 ", "1   1 ").replace("2   7 ", "2   8 ")
    text = " #p HF/STO-3G Freq\n -----\n" + STATE + geometry + ENERGY + modes + END
    path.write_text(text)
    task = "water-review"
    analyzed = call(
        tool="chem_compute_project_analyze",
        engine="gaussian",
        backend="local",
        local_outputs={task: path.name},
        analysis_kind="log",
        execute=True,
    )
    assert analyzed["status"] == "ok", analyzed
    (task_row,) = call(tool="chem_compute_project_tasks", view="results", task_ids=[task])["tasks"]
    spec = dict(task_id=task, analysis_id=task_row["analysis_id"], level="SCF", atom_map=[1, 0, 2])
    result = call(
        operation="output_summaries", parameters=dict(sources=[spec], imaginary_review=True)
    )
    review = result["rows"][0]["imaginary_review"]
    assert review["status"] == "available", review
    request = review["modes"][0]["vibration_request"]
    request["parameters"].update(amplitude_angstrom=0.08)
    saved = call(**request, output_path="water-mode.json")
    scene = call(operation="load", path=saved["path"])["document"]
    assert scene["source"]["extrema_indices"] == [6, 18]
    assert (
        scene["source"]["mode_binding"]["summary_task"]["task_analysis_id"] == spec["analysis_id"]
    )
    export = dict(operation="export_data", format="xyz", parameters=dict(mode_extrema=True))
    xyz = call(**export, path=saved["path"], output_path="water-trials.extxyz")
    assert [item["signed_amplitude_angstrom"] for item in xyz["frame_origins"]] == [0.08, -0.08]
    params = xyz["candidate_preview_template"]["parameters"]
    assert params["charge"] == 0 and params["multiplicity"] == 1 and "atom_maps" not in params
    params.update(smiles="O", rmsd_angstrom=0.001)
    prepare = dict(xyz["candidate_preview_template"], engine="orca", output_stem="water-adjust")
    preview = call(**prepare)
    assert len(preview["candidates"]) == 2, preview
    selection = dict(preview["selection"], frame_indices=[1])
    params.update(
        review_only=False, selection=selection, nprocs=1, maxcore_mb=512, keywords="HF STO-3G Opt"
    )
    chosen = call(**prepare)
    assert chosen["status"] == "complete", chosen
    (candidate,) = chosen["candidates"]
    assert candidate["frame_index"] == 1
    assert "-0.320000" in (root / candidate["artifact"]["path"]).read_text()
    changed = deepcopy(scene)
    changed["frames"][6][0][0] += 0.1
    assert call(**export, document=changed, output_path="wrong.xyz")["status"] == "blocked"
    path.write_text(text + "\n")
    assert call(**export, path=saved["path"], output_path="old.xyz")["status"] == "blocked"
    assert not (root / "wrong.xyz").exists() and not (root / "old.xyz").exists()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_archived_common_reference_with_inverted_order_and_standard_shift(analysis, engine):
    from scipy.constants import R, atm

    root, call = analysis
    stem = engine + "-common"
    direction = 1 if engine == "gaussian" else -1
    cases = []
    files = []
    for label, t in [("cold", 298.15), ("hot", 400.0)]:
        params = _only_ensemble(root, engine, t)
        params.update(
            reference="1atm" if direction == 1 else "1M", target="1M" if direction == 1 else "1atm"
        )
        rows = params["species"]["OH"]["conformers"]
        for i, member in enumerate(rows):
            # Deliberately large absolute offset. Index 1 has lower E at both temperatures.
            energy = ("-100075.000", "-100075.002")[i]
            gibbs = (
                ("-100074.989", "-100074.990")
                if label == "cold"
                else ("-100074.985", "-100074.982")
            )[i]
            for record in (member, member["optimization"]):
                path = root / record["path"]
                text = (
                    path.read_text()
                    .replace("-75.0", energy)
                    .replace(("-74.989", "-74.99")[i], gibbs)
                )
                if direction < 0:
                    text = text.replace("1.00 atm", f"{R * t * 1000 / atm:.8f} atm")
                path.write_text(text)
                files.append(path)
        if label == "hot":
            rows.reverse()
        cases.append(dict(id=label, engine=engine, parameters=params))

    corrected = deepcopy(cases[0]["parameters"])
    corrected["single_point_model"] = _example(engine, "thermal_correction")["parameters"][
        "single_point_model"
    ]
    members = corrected["species"]["OH"]["conformers"]
    for i, member in enumerate(members):
        sp = _outputs(engine, member["candidate_id"])[0][2]
        sp = sp.replace("-75.0", ("-100075.000", "-100075.002")[i]).replace(
            "-75.2", ("-100075.203", "-100075.200")[i]
        )
        path = root / f"{stem}-{i}-sp.out"
        path.write_text(sp.replace("0.97", "1.00") if i else sp)
        member["single_point"] = dict(path=path.name, candidate_id=member["candidate_id"])
        files.append(path)
    members.reverse()
    cases.append(dict(id="MP2", engine=engine, parameters=corrected))
    pair = ["cold", "hot"]
    selection = dict(species="OH", quantity="relative_g_kj_mol", compare=pair)
    request = dict(
        operation="reaction_free_energies",
        parameters=dict(cases=cases, compare=[pair], compare_single_point=[["cold", "MP2"]]),
    )
    saved = call(**request, output_path=stem + ".json")
    report = call(operation="load", path=saved["path"])["document"]
    item = report["comparisons"][0]
    assert item["status"] == "compared", report
    assert "reference_rule" not in item["population_changes"][0]
    request["parameters"]["plot_ensemble"] = selection
    direct = call(**request, plot_path=stem + ".fresh.plot.json")
    assert direct["plot"]["status"] == "saved", direct["plot"]
    common = direct["comparisons"][0]["population_changes"]
    # Change the declared comparison direction, not the order of cases in the panel.
    request["parameters"]["compare"] = [pair[::-1]]
    request["parameters"]["plot_ensemble"] = dict(selection, compare=pair[::-1])
    reversed_result = call(**request, plot_path=stem + ".reversed.plot.json")
    assert reversed_result["plot"]["status"] == "saved"
    other, anchor = reversed_result["comparisons"][0]["population_changes"]
    assert (
        anchor["stationary_identity"]
        == common[0]["stationary_identity"]
        == other["reference_stationary_identity"]
    )
    assert other["left_relative_g_kj_mol"] == pytest.approx(3 * 2.62549964)
    assert other["right_relative_g_same_reference_kj_mol"] == pytest.approx(-2.62549964)
    assert anchor["left_relative_g_kj_mol"] == anchor["right_relative_g_same_reference_kj_mol"] == 0
    for path in files:
        path.rename(path.with_suffix(".archived"))
    options = dict(expected_sha256=saved["sha256"], plot_ensemble=selection)
    replay = dict(
        operation="export_data",
        path=saved["path"],
        format="xlsx",
        parameters=options,
        output_path=stem + ".xlsx",
        plot_path=stem + ".plot.json",
    )
    receipt = call(**replay)
    assert receipt["plot"]["status"] == "saved", receipt
    assert receipt["archive_source"]["sha256"] == saved["sha256"]
    book = load_workbook(root / replay["output_path"], read_only=True)
    assert next(book["Archive"].values)[1] == "sha256"
    heading, first, last, *_ = book["Population changes"].values
    change, zero = [dict(zip(heading, row, strict=True)) for row in (first, last)]
    book.close()
    assert (change["reference_left_index"], change["reference_right_index"]) == (1, 0)
    assert change["reference_stationary_identity"] == zero["stationary_identity"]
    assert change["reference_rule"] == "left_minimum_at_each_condition"
    assert change["degeneracy"] == 3 and change["right_minus_left_percentage_points"] > 0
    for key, delta in {
        "left_relative_g_kj_mol": 1,
        "right_relative_g_same_reference_kj_mol": -3,
        "right_minus_left_relative_g_kj_mol": -4,
        "left_relative_electronic_kj_mol": 2,
        "right_relative_electronic_kj_mol": 2,
        "left_relative_thermal_kj_mol": -1,
        "right_relative_thermal_kj_mol": -5,
    }.items():
        assert change[key] == pytest.approx(delta * 2.62549964, abs=1e-6)
        assert common[0][key] == pytest.approx(change[key])
        assert zero[key] == 0
    for side, t in (("left", 298.15), ("right", 400)):
        expected = direction * R * t / 1000 * math.log(R * t * 1000 / atm)
        assert change[side + "_standard_shift_kj_mol"] == pytest.approx(expected)
        assert zero[side + "_standard_shift_kj_mol"] == pytest.approx(expected)
    tool = "visualization_scientific_plot"
    chart = call(tool=tool, operation="load", path=replay["plot_path"])["document"]
    assert chart["y_axis"]["unit"] == "kJ/mol" and chart["y_axis"]["bounds"][0] < -7.87
    left, right = chart["datasets"]
    assert "zero #1" in left["label"] and "zero #0" in right["label"]
    assert left["points"][1]["y"] == right["points"][1]["y"] == 0
    assert right["points"][0]["y"] == pytest.approx(
        change["right_relative_g_same_reference_kj_mol"]
    )
    evidence = right["source"]["point_sources"]["1"]
    assert evidence["relative_g_kj_mol"] < 0 and evidence["local_relative_g_kj_mol"] == 0
    assert right["source"]["field_parameters"]["archive_source"] == receipt["archive_source"]
    call(tool=tool, operation="export", path=replay["plot_path"], output_stem=stem, formats=["svg"])
    assert (root / (stem + ".svg")).stat().st_size > 500
    corrected_options = dict(options, plot_ensemble=dict(selection, compare=["cold", "MP2"]))
    sp_replay = dict(
        replay,
        parameters=corrected_options,
        plot_path=stem + "-sp.plot.json",
        output_path=stem + "-sp.xlsx",
    )
    assert call(**sp_replay)["plot"]["status"] == "saved"
    book = load_workbook(root / sp_replay["output_path"], read_only=True)
    heading, _, _, changed, _ = book["Population changes"].values
    corrected_data = dict(zip(heading, changed, strict=True))
    assert corrected_data["right_relative_electronic_kj_mol"] == pytest.approx(-3 * 2.62549964)
    assert corrected_data["right_relative_thermal_kj_mol"] == pytest.approx(-2.62549964)
    assert corrected_data["right_relative_g_same_reference_kj_mol"] == pytest.approx(
        -4 * 2.62549964
    )
    assert corrected_data["right_minus_left_relative_g_kj_mol"] == pytest.approx(-5 * 2.62549964)
    book.close()
    locked = (root / replay["plot_path"]).read_bytes()
    conflict = call(**dict(replay, output_path=stem + "-conflict.xlsx", plot_base_sha256="0" * 64))
    assert conflict["plot"] == {"status": "blocked", "reason": "file_revision_conflict"}
    assert (root / conflict["path"]).is_file() and (
        root / replay["plot_path"]
    ).read_bytes() == locked
    replay.update(output_path=stem + "-invalid.xlsx", plot_path=stem + "-invalid.plot.json")
    backward = dict(options, plot_ensemble=dict(selection, compare=pair[::-1]))
    assert call(**dict(replay, parameters=backward))["blockers"] == [
        "plot_requires_unique_compared_populations"
    ]
    path = root / saved["path"]
    report["runs"][1]["conformers"][0]["standard_shift_hartree"] = 0
    path.write_text(json.dumps(report))
    assert call(**replay)["blockers"] == ["archived_ensemble_revision_mismatch"]
    options["expected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert call(**replay)["blockers"] == ["archived_conformer_energy_terms_mismatch"]
    assert not (root / replay["output_path"]).exists() and not (root / replay["plot_path"]).exists()


def _nmr_fast_panel(root, call, engine, *, suffix=""):
    gaussian = engine == "gaussian"
    params = _only_ensemble(root, engine)
    stem = engine + "-fast" + suffix
    members = []
    params["species"] = {
        "pair": dict(
            smiles="O",
            atomnos=[8, 1, 1],
            charge=0,
            multiplicity=1,
            rmsd_angstrom=0.001,
            role="minimum",
            conformers=members,
        )
    }

    def water(text, i, order):
        return (
            _hof_output(engine, text, order)
            .replace("9 0 1.43", "1 0 0.96")
            .replace("F 1.43", "H 0.96")
            .replace("-0.26", ("-0.26", "-0.31")[i])
        )

    for i in range(2):
        tag = str(i + 1) * 64
        (opt, freq, _), _, _ = _outputs(engine, tag)
        if gaussian:
            freq = freq.replace("3500.00", "1600.00 3500.00 3600.00")
        else:
            freq = freq.replace(
                "5: 3500.00 cm**-1",
                "5: 0.00 cm**-1\n6: 1600.00 cm**-1\n7: 3500.00 cm**-1\n8: 3600.00 cm**-1",
            )
        base = f"{stem}-{i}"
        (root / f"{base}-opt.out").write_text(water(opt, i, [2, 0, 1]))
        (root / f"{base}-freq.out").write_text(water(freq, i, [1, 2, 0]))
        members.append(
            dict(
                path=f"{base}-freq.out",
                atom_map=[2, 0, 1],
                candidate_id=tag,
                degeneracy=[1, 3][i],
                optimization=dict(
                    path=f"{base}-opt.out", max_rmsd_angstrom=1e-4, atom_map=[2, 0, 1]
                ),
            )
        )
    saved = call(
        operation="reaction_free_energies",
        engine=engine,
        parameters=params,
        output_path=stem + ".json",
    )
    panel = call(operation="load", path=saved["path"])["document"]
    assert panel["status"] == "complete", [(c.get("reason")) for c in panel["conformers"]]
    sources = []
    for i, c in enumerate(panel["conformers"]):
        opt = c["optimization"]
        pin = dict(
            path=opt["path"],
            expected_sha256=opt["sha256"],
            segment_index=0,
            expected_segment_sha256=opt["segment"]["segment_sha256"],
            atom_map=([1, 0, 2] if i else [1, 2, 0]),
        )
        options = _example(engine, "optimized_inputs")["parameters"]
        del options["single_point_model"]
        options.update(
            followup_kind="nmr", smiles="O", charge=0, multiplicity=1, optimization_source=pin
        )
        prepared = call(
            operation="conformer_inputs",
            engine=engine,
            output_stem=stem,
            source_path=opt["path"],
            parameters=options,
        )
        assert "candidates" in prepared, prepared
        (candidate,) = prepared["candidates"]
        deck = root / candidate["artifacts"]["nmr"]["path"]
        route = next(
            line
            for line in deck.read_text().splitlines()
            if line.startswith("#" if gaussian else "!")
        )
        body = _nmr_log(engine).split("\n", 1)[1].replace("6" * 64, candidate["candidate_id"])
        body = water(body, i, [0, 2, 1] if i else [0, 1, 2])
        a, b = [(26, 25), (21, 28)][i]
        if gaussian:
            body = body.replace(
                " 2 H Isotropic = 25.2",
                f" 2 H Isotropic = {a}.0 Anisotropy = 1.0\n 3 H Isotropic = {b}.0",
            )
        else:
            body = body.replace(" 1 H 25.2", f" 1 H {a}.0 1.0\n 2 H {b}.0")
        path = root / f"{stem}-{i}-nmr.out"
        path.write_text(route + "\n" + body)
        sources.append(
            dict(
                candidate["review_sources"]["nmr"],
                path=path.name,
                max_rmsd_angstrom=0.001,
                element="H",
                isotope="1H",
                reference_name="synthetic",
                reference_method="HF",
                reference_basis="def2-SVP",
                reference_ppm=30.0,
                fwhm=0.2,
                options=dict(samples=301, bounds=[0, 12]),
            )
        )
    binding = dict(
        reaction_path=saved["path"],
        reaction_sha256=saved["sha256"],
        species="pair",
        members=[{"case": 0, "conformer": 1}, {"case": 1, "conformer": 0}],
    )
    return sources[::-1], binding


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_fast_nmr_reuses_thermal_sites_not_printed_rows(analysis, engine):
    root, call = analysis
    stem = engine + "-exchange"
    sources, pair = _nmr_fast_panel(root, call, engine)
    # Two intentionally distorted water fixtures. H labels are declared by the test,
    # not inferred from symmetry. Order is reversed in the second NMR log.
    auto = {k: v for k, v in pair.items() if k != "members"}
    auto.update(
        nmr_exchange="fast",
        confirm_site_order=True,
        experimental=[
            dict(
                reference_name="synthetic",
                element="H",
                isotope="1H",
                atom_index=1,
                unit="ppm",
                value=2.2,
                source="fixture",
            )
        ],
    )
    chart = stem + ".plot.json"
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=sources, weighted=[auto]),
        output_path=stem + ".json",
        plot_path=chart,
    )
    report = call(operation="load", path=saved["path"])["document"]
    (average,) = report["weighted"]
    assert average["status"] == "available", average
    assert saved["plot"]["status"] == "saved"
    assert [m["graph_to_nmr"] for m in average["members"]] == [[0, 2, 1], [0, 1, 2]]
    assert [m["weight"] for m in average["members"]] == pytest.approx([0.75, 0.25])
    first, second = average["sticks"]
    assert (first["atom_index"], second["atom_index"]) == (1, 2)
    assert (first["shielding_ppm"], second["shielding_ppm"]) == pytest.approx([27.5, 22.0])
    assert (first["x"], second["x"]) == pytest.approx([2.5, 8.0])
    assert first["residual"] == pytest.approx(0.3)
    assert [v["nmr_atom_index"] for v in first["contributions"]] == [2, 1]
    assert [v["optimization_atom_index"] for v in first["contributions"]] == [2, 2]
    plot = call(tool="visualization_scientific_plot", operation="load", path=chart)["document"]
    (dataset,) = plot["datasets"]
    assert "fast exchange" in dataset["label"]
    for member in dataset["source"]["spectrum_parameters"]["members"]:
        assert member["route"] == report["rows"][member["case"]]["route"]
        assert member["declared_model"]["method"] == "HF"
    assert [s["x"] for s in dataset["sticks"]] == pytest.approx([2.5, 8.0])
    assert [s["point_id"] for s in dataset["sticks"]] == ["1", "2"]
    assert all(s["y"] == 1 for s in dataset["sticks"])
    assert dataset["source"]["spectrum_parameters"]["raw_sticks"] == average["sticks"]
    peak = max(dataset["points"], key=lambda p: p["y"])
    assert min(abs(peak["x"] - x) for x in (2.5, 8.0)) < 0.03
    call(operation="export_data", format="xlsx", path=saved["path"], output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    header, h1, h2 = book["NMR averages"].values
    assert h1[header.index("calculated_minus_experimental_ppm")] == pytest.approx(0.3)
    assert h2[header.index("chemical_shift_ppm")] == pytest.approx(8.0)
    assert h2[header.index("shielding_ppm")] == pytest.approx(22.0)
    header, one, *_ = book["NMR contributions"].values
    assert one[header.index("atom_index")] == 1 and one[header.index("nmr_atom_index")] == 2
    assert one[header.index("weight")] == pytest.approx(0.75)
    book.close()

    wrong = dict(auto, members=[dict(case=i, conformer=i) for i in range(2)])
    cases = [
        pair,
        wrong,
        dict(auto, confirm_site_order=False),
        dict(auto, reaction_sha256="0" * 64),
    ]
    failed = call(operation="spectra_batch", parameters=dict(sources=sources, weighted=cases))
    assert [g["reason"] for g in failed["weighted"]] == [
        "spectral_case_does_not_match_conformer_output",
        "nmr_followup_requires_same_optimization_segment",
        "confirm_distinct_graph_sites_across_conformers_no_symmetry_inference",
        "spectral_ensemble_revision_mismatch",
    ]
    for change in (dict(reference_ppm=29.0), dict(isotope="2H")):
        changed = [sources[0], dict(sources[1], **change)]
        rejected = call(
            operation="spectra_batch", parameters=dict(sources=changed, weighted=[auto])
        )
        assert all(row["status"] == "available" for row in rejected["rows"])
        assert (
            rejected["weighted"][0]["reason"]
            == "common_nmr_isotope_model_environment_and_reference_required"
        )

    # Even equal shielding numbers are not evidence for an identical reference nucleus.
    standard = root / (stem + "-std.out")
    standard.write_text(
        (root / sources[1]["path"]).read_text().replace("26.0", "30.0").replace("25.0", "30.0")
    )
    ref = dict(
        path=standard.name,
        expected_sha256=hashlib.sha256(standard.read_bytes()).hexdigest(),
        isotope="1H",
        atom_index=1,
    )
    calibrated = deepcopy(sources)
    for spec in calibrated:
        for k in ("reference_method", "reference_basis", "reference_ppm"):
            del spec[k]
        spec["reference_source"] = dict(ref)
    assigned = call(operation="spectra_batch", parameters=dict(sources=calibrated, weighted=[auto]))
    assert [s["x"] for s in assigned["weighted"][0]["sticks"]] == pytest.approx([2.5, 8.0])
    calibrated[1]["reference_source"]["atom_index"] = 2
    mixed = call(operation="spectra_batch", parameters=dict(sources=calibrated, weighted=[auto]))
    assert [s["nmr_reference"]["shielding_ppm"] for s in mixed["rows"]] == [30.0, 30.0]
    assert (
        mixed["weighted"][0]["reason"]
        == "common_nmr_isotope_model_environment_and_reference_required"
    )

    external = deepcopy(sources)
    for spec in external:
        del spec["nmr_followup"]
        spec["expected_sha256"] = hashlib.sha256((root / spec["path"]).read_bytes()).hexdigest()
    manual = dict(
        auto,
        members=[
            dict(m, atom_map=order, max_rmsd_angstrom=0.001)
            for m, order in zip(pair["members"], ([0, 2, 1], [0, 1, 2]), strict=True)
        ],
    )
    swapped = deepcopy(manual)
    swapped["members"][0]["atom_map"] = [0, 1, 2]
    loose = deepcopy(manual)
    loose["members"][0]["max_rmsd_angstrom"] = 0.5
    recovered = call(
        operation="spectra_batch",
        parameters=dict(sources=external, weighted=[manual, swapped, auto, loose]),
    )
    mapped, mismatch, unknown, ambiguous = recovered["weighted"]
    assert ambiguous["reason"] == "external_nmr_conformer_not_unique_at_rmsd_limit"
    assert mapped["status"] == "available", mapped
    assert [s["x"] for s in mapped["sticks"]] == pytest.approx([2.5, 8.0])
    assert mismatch["reason"] == "nmr_followup_geometry_mismatch"
    assert unknown["reason"] == "unique_nmr_followup_or_explicit_mapped_members_required"


def _partial_panel(root, call, engine, suffix="-partial-sp"):
    planned = []
    sources = []
    stem = engine + suffix
    spec = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    parents = []
    for i, distance in enumerate(("0.97", "1.02")):
        path = root / f"{stem}-{i}-opt.out"
        path.write_text(_outputs(engine, str(i) * 64)[0][0].replace("0.97", distance))
        parents.append(dict(spec, path=path.name))
    settings = _example(engine, "optimized_inputs")["parameters"]
    del settings["optimization_source"]
    settings.update(charge=0, multiplicity=2)
    settings["geometry_review"] = dict(rmsd_angstrom=0.001)
    reviewed = call(
        operation="output_summaries",
        parameters=dict(sources=parents, optimization_review={engine: settings}),
        output_stem=stem,
        output_path=stem + "-opt.json",
    )
    selection = reviewed["representative_selections"][engine]
    prepared = call(
        operation="conformer_inputs",
        engine=engine,
        source_path=reviewed["path"],
        output_stem=stem,
        parameters=dict(optimization_selection=selection),
    )
    for c in prepared["candidates"]:
        i = c["output"] - 1
        distance = ("0.97", "1.02")[i]
        planned.append(c)
        for role, part in (("frequency", 1), ("single_point", 2)):
            path = root / f"{stem}-{i}-{role}.out"
            path.write_text(
                _outputs(engine, c["candidate_id"])[0][part]
                .replace("0.97", distance)
                .replace("-75.2", ("-75.2", "-75.201")[i])
            )
            sources.append(dict(c["review_sources"][role], path=path.name))
    policy = dict(
        candidates=planned,
        degeneracies={c["candidate_id"]: i for i, c in enumerate(planned, 1)},
        max_rmsd_angstrom=0.001,
    )
    return planned, sources, policy


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_complete_only_unresolved_single_points(analysis, engine):
    root, call = analysis
    stem = engine + "-refill"
    planned, sources, policy = _partial_panel(root, call, engine)
    complete = dict(policy, single_point_completion=True)

    def inspect(logs, review=complete, **options):
        return call(
            operation="output_summaries",
            parameters=dict(
                sources=logs,
                followup_review=review,
                include_thermal_sources=True,
            ),
            **options,
        )

    # An old title alone cannot link a different single-point geometry.
    forged = dict(sources[3], path=stem + "-forged.out")
    (root / forged["path"]).write_text(
        (root / sources[3]["path"]).read_text().replace("1.02", "1.40")
    )
    mismatched = inspect([*sources[:3], forged], review=policy)["followup_review"]
    assert (
        mismatched["status"] == "blocked"
        and mismatched["reason"] == "single_point_geometry_mismatch"
    )
    review = inspect([*sources[:3], forged])["followup_review"]
    assert review["status"] == "partial" and "conformers" not in review
    good, bad = review["single_point_inventory"]
    assert bad["status"] == "rejected" and bad["reason"] == "single_point_geometry_mismatch"
    assert good["status"] == "retained" and good["energy_selection"]["level"] == "MP2"
    failed = dict(sources[3], path=stem + "-failed.out")
    (root / failed["path"]).write_text("SCF failed; no final energy\n")
    review = inspect([*sources[:3], failed])["followup_review"]
    unavailable = review["single_point_inventory"][1]
    assert unavailable["status"] == "unavailable" and unavailable["reason"]

    failed.pop("candidate_id")
    loose = inspect([*sources[:3], failed])["followup_review"]
    assert loose["unassigned_failed_outputs"][0]["output"] == 4
    assert loose["single_point_inventory"][1]["status"] == "missing"

    # Earlier campaigns may have planned just Freq. Upgrade those same parents,
    # choose one missing SP and leave the other explicitly unresolved.
    frequency_plans = []
    for entry in planned:
        low = deepcopy(entry["followup_parameters"])
        high = low.pop("single_point_model")
        proposal = call(
            operation="conformer_inputs",
            engine=engine,
            source_path=low["optimization_source"]["path"],
            output_stem=stem + "-low",
            parameters=low,
        )
        frequency_plans.extend(proposal["candidates"])
    upgrade = dict(policy, candidates=frequency_plans, single_point_completion=high)
    panel = inspect([sources[2], sources[0]], review=upgrade, output_path=stem + "-low.json")
    assert panel["single_point_selection"]["frequency_outputs"] == [2, 1]
    batch = dict(
        operation="conformer_inputs",
        engine=engine,
        source_path=panel["path"],
        output_stem=stem + "-upgrade",
        parameters=dict(
            single_point_selection=dict(panel["single_point_selection"], frequency_outputs=[1])
        ),
    )
    only = call(**batch)
    assert only["unselected_frequency_outputs"] == [2]
    (chosen,) = only["candidates"]
    assert chosen["candidate_id"] == planned[1]["candidate_id"] and set(chosen["artifacts"]) == {
        "single_point"
    }
    existing = root / chosen["artifacts"]["single_point"]["path"]
    existing.write_text("earlier user edit")
    batch["parameters"]["single_point_selection"]["frequency_outputs"] = [2, 1]
    assert call(**batch)["status"] == "blocked"
    assert (
        existing.read_text() == "earlier user edit"
        and len(list(root.glob(stem + "-upgrade-*"))) == 1
    )

    # Reuse an analyzed task without retyping a path, and collect out of order.
    key = stem + "-old-sp"
    result = call(
        tool="chem_compute_project_analyze",
        engine=engine,
        backend="local",
        local_outputs={key: sources[1]["path"]},
        execute=True,
        analysis_kind="log",
    )
    assert result["status"] == "ok", result
    (task,) = call(tool="chem_compute_project_tasks", view="results", task_ids=[key])["tasks"]
    accepted = dict(task_id=key, analysis_id=task["analysis_id"], level=sources[1]["level"])
    saved = inspect([sources[2], accepted, sources[0]], output_path=stem + ".json")
    assert saved["followup_status"] == "partial" and "ensemble_templates" not in saved, saved
    reopened = call(operation="load", path=saved["path"])
    select = saved["single_point_selection"]
    assert reopened["single_point_selection"] == select and select["frequency_outputs"] == [1]
    first, second = reopened["document"]["followup_review"]["single_point_inventory"]
    assert first["task_id"] == key and first["task_analysis_id"] == task["analysis_id"]
    assert second["status"] == "missing" and second["frequency_output"] == 1
    call(operation="export_data", path=saved["path"], output_path=stem + ".xlsx", format="xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    columns, row1, row2 = book["Single point inventory"].values
    assert row1[columns.index("energy_hartree")] == pytest.approx(-75.2)
    assert (
        row2[columns.index("energy_hartree")] is None and row2[columns.index("status")] == "missing"
    )
    book.close()

    def prepare(**changes):
        return call(
            operation="conformer_inputs",
            source_path=saved["path"],
            engine=engine,
            output_stem=stem,
            parameters=dict(single_point_selection={**select, **changes}),
        )

    assert prepare(frequency_outputs=[3])["blockers"] == [
        "distinct_unresolved_frequency_outputs_required"
    ]
    assert prepare(expected_sha256="0" * 64)["blockers"] == [
        "single_point_summary_revision_mismatch"
    ]
    assert not list(root.glob(stem + "-????????????????-frequency.*"))
    prepared = prepare()
    assert prepared["status"] == "prepared", prepared
    (replacement,) = prepared["candidates"]
    assert replacement["candidate_id"] == planned[1]["candidate_id"]
    assert set(replacement["artifacts"]) == {"single_point"}
    sp = replacement["artifacts"]["single_point"]
    assert sp["sha256"] == planned[1]["artifacts"]["single_point"]["sha256"]
    assert "MP2" in (root / sp["path"]).read_text()
    assert not list(root.glob(stem + "-????????????????-frequency.*"))
    assert prepare()["candidates"][0]["artifacts"]["single_point"]["reused"]
    replay = prepared["resume_template"]
    retained = replay["parameters"]["sources"]
    assert len(retained) == 3 and all(row["expected_sha256"] for row in retained)
    assert len([row for row in retained if row.get("task_id") == key]) == 1
    retained.append(dict(replacement["review_sources"]["single_point"], path=sources[3]["path"]))
    finished = call(**replay, output_path=stem + "-completed.json")
    assert finished["followup_status"] == "linked", finished
    assert "single_point_selection" not in finished
    corrected = finished["ensemble_templates"]["corrected"]
    params = corrected["parameters"]
    params.update(temperature_k=298.15, reference="1atm", target="1atm")
    params["single_point_model"]["max_rmsd_angstrom"] = 0.001
    params["species"]["molecule"]["rmsd_angstrom"] = 0.001
    thermo = call(operation="reaction_free_energies", **corrected)
    assert thermo["status"] == "complete", thermo
    old, new = thermo["conformers"]
    assert old["single_point"]["task_id"] == key
    assert new["single_point"]["path"] == sources[3]["path"]
    assert [old["g_hartree"], new["g_hartree"]] == pytest.approx([-75.19, -75.191])
    path = root / sources[1]["path"]
    path.write_text(path.read_text() + "\n")
    assert prepare()["status"] == "blocked"


def _frequency_plan(call, engine, planned, stem):
    low = []
    for item in planned:
        parameters = deepcopy(item["followup_parameters"])
        model = parameters.pop("single_point_model")
        (freq,) = call(
            operation="conformer_inputs",
            engine=engine,
            source_path=parameters["optimization_source"]["path"],
            output_stem=stem,
            parameters=parameters,
        )["candidates"]
        low.append(freq)
    return low, model, parameters


@pytest.mark.parametrize("engine",["gaussian","orca"])
def test_reopen_frequency_only_summary_for_selected_sp(analysis, engine):
    root, call = analysis
    stem = engine + "-archive-upgrade"
    planned, sources, policy = _partial_panel(root, call, engine, suffix="-frequency-panel")
    low, model, parameters = _frequency_plan(call, engine, planned, stem)
    saved = call(
        operation="output_summaries",
        output_path=stem + ".json",
        parameters=dict(
            sources=sources[2::-2],
            detail="compact",
            include_thermal_sources=True,
            followup_review=dict(policy, candidates=low),
        ),
    )
    assert saved["followup_status"] == "linked"
    original = root / saved["path"]
    before = original.read_bytes()
    loaded = call(operation="load", path=saved["path"])
    assert "candidates" not in loaded["document"]["followup_review"]
    assert "single_point_template" not in loaded["document"]
    request = loaded["single_point_template"]
    assert request == saved["single_point_template"]
    assert call(**request)["blockers"] == [
        "frequency_summary_requires_model_resources_and_rmsd_limit"
    ]
    options = request["parameters"]["followup_review"]
    resources = {
        k: v
        for k, v in parameters.items()
        if k in ("nprocs", "maxcore_mb", "memory", "nprocshared")
    }
    options.update(single_point_completion=model, resources=resources, max_rmsd_angstrom=0.0005)
    assert call(**request, output_path=saved["path"])["status"] == "blocked"
    review = call(**request)["followup_review"]
    assert [s["frequency_output"] for s in review["single_point_inventory"]] == [2, 1]
    assert all(s["status"] == "missing" for s in review["single_point_inventory"])
    request["parameters"]["sources"].append(sources[1])
    partial = call(**request, output_path=stem + "-partial.json")
    selection = partial["single_point_selection"]
    assert selection["frequency_outputs"] == [1]
    response = call(
        operation="conformer_inputs",
        engine=engine,
        source_path=partial["path"],
        output_stem=stem + "-high",
        parameters=dict(single_point_selection=selection),
    )
    (job,) = response["candidates"]
    assert job["candidate_id"] == planned[1]["candidate_id"]
    assert set(job["artifacts"]) == {"single_point"}
    assert (
        job["artifacts"]["single_point"]["sha256"]
        == planned[1]["artifacts"]["single_point"]["sha256"]
    )
    resume = response["resume_template"]
    (old,) = resume["parameters"]["sources"]
    assert old["path"] == sources[1]["path"] and old["expected_sha256"]
    resume["parameters"]["sources"].append(sources[3])
    returned = call(**resume, output_path=stem + "-ready.json")
    assert returned["followup_status"] == "linked"
    result = call(operation="load", path=returned["path"])["document"]["followup_review"]
    assert result["frequency_summary"] == options["frequency_summary"]
    assert result["conformers"][0]["optimization"]["max_rmsd_angstrom"] == 0.001
    assert result["single_point_inventory"][0]["max_rmsd_angstrom"] == 0.0005
    assert [c["degeneracy"] for c in result["conformers"]] == [1, 2]
    assert [c["single_point"]["path"] for c in result["conformers"]] == [
        sources[1]["path"],
        sources[3]["path"],
    ]
    assert original.read_bytes() == before
    # A newly hashed report must still carry the actual original segment bindings.
    bad = json.loads(before)
    del bad["followup_review"]["conformers"][0]["optimization"]["expected_segment_sha256"]
    original.write_text(json.dumps(bad))
    assert call(**request)["blockers"] == ["frequency_summary_revision_mismatch"]
    options["frequency_summary"]["expected_sha256"] = hashlib.sha256(
        original.read_bytes()
    ).hexdigest()
    assert call(**request)["blockers"] == ["pinned_optimization_path_segment_and_digests_required"]
    original.write_bytes(before)
    options["frequency_summary"]["expected_sha256"] = saved["sha256"]
    target = root / sources[0]["path"]
    target.write_text(target.read_text() + "\n")
    blocked = call(**request)["followup_review"]
    assert blocked["status"] == "blocked" and "conformers" not in blocked


def test_uv_archived_mixed_axes_replay_printed_roots_and_components(analysis):
    from chem_compute_core.molecular_analysis import EV_NM
    from test_molecular_spectra import GAUSS, ORCA_UV

    root, call = analysis
    gaussian = GAUSS.replace("  4 -> 5 0.700", "  4 -> 5 -0.600\n  3 -> 6 0.250\n  4 <- 5 -0.010")
    state = (
        " TD-DFT/TDA EXCITED STATES (SINGLETS)\n STATE 1: E= 0.110248 au 3.0000 eV\n"
        "  3a -> 4a : 0.810000 (c= -0.900000)\n  2a -> 5a : 0.090000 (c= 0.300000)\n\n"
    )
    orca = ORCA_UV.replace("TDDFT\n", "TDDFT\n" + state)
    sources = []
    for engine, body, axis in [("gaussian", gaussian, "eV"), ("orca", orca, "nm")]:
        path = root / (engine + "-uv-archive.out")
        path.write_text(body)
        sources.append(
            dict(
                path=path.name,
                engine=engine,
                method="B3LYP",
                basis="def2-SVP",
                kind="uv_vis",
                fwhm=0.22,
                options=dict(axis=axis, samples=201, normalize=True),
            )
        )
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=sources, detail="compact"),
        output_path="archived-uv.json",
        plot_path="unmatched-axes.plot.json",
    )
    assert saved["plot"]["status"] == "blocked"
    template = call(operation="load", path=saved["path"])["uv_template"]
    assert template["parameters"] == {"expected_sha256": saved["sha256"], "cases": [0, 1]}
    archive = root / saved["path"]
    original = archive.read_bytes()
    old = json.loads(original)
    assert all("points" not in row for row in old["rows"])
    for source in sources:
        path = root / source["path"]
        path.rename(path.with_suffix(".moved"))
    options = dict(
        expected_sha256=saved["sha256"],
        cases=[1, 0],
        axis="nm",
        fwhm=0.18,
        bounds=[270.0, 510.0],
        samples=121,
    )
    assign = dict(
        left=0, right=1, root_pairs=[[2, 2]], assignment_evidence="synthetic assigned pair"
    )
    args = dict(template, parameters=options)
    view = call(**args)
    options.update(wavelength_density=True, comparisons=[assign, dict(assign, root_pairs=[[1, 2]])])
    chart = "replayed-uv.plot.json"
    receipt = call(**args, output_path="replayed-uv.json", plot_path=chart)
    assert receipt["plot"]["status"] == "saved", receipt
    replay = call(operation="load", path=receipt["path"])["document"]
    assert replay["parsed_segments"] == 0 and archive.read_bytes() == original
    assert replay["archive_source"]["sha256"] == saved["sha256"]
    checked, wrong = replay["comparisons"]
    assert wrong["reason"] == "two_available_printed_uv_roots_required"
    (line,) = checked["lines"]
    assert (line["left_root"], line["right_root"]) == (2, 2)
    assert (line["left_index"], line["right_index"]) == (0, 1)
    assert line["delta_x"] == pytest.approx(EV_NM / 4 - EV_NM / 3)
    assert line["delta_energy_ev"] == pytest.approx(1)
    assert line["delta_oscillator_strength"] == pytest.approx(-0.1234)
    tool = "visualization_scientific_plot"
    plot = call(tool=tool, operation="load", path=chart)["document"]
    for row, data, previous in zip(replay["rows"], plot["datasets"], view["rows"], strict=True):
        source = old["rows"][row["case"]]
        assert data["y_unit"] == "f/nm" and data["stick_unit"] == "f"
        assert row["fwhm_unit"] == "eV" and row["normalization_divisor"] == 1
        assert (
            row["sha256"] == source["sha256"]
            and row["archive_source"]["processing_id"] == source["processing_id"]
        )
        assert data["source"]["spectrum_parameters"]["archive_source"] == row["archive_source"]
        assert data["source"]["spectrum_parameters"]["raw_sticks"] == row["sticks"]
        assert [v["point_id"] for v in data["sticks"]] == [str(v["root"]) for v in source["sticks"]]
        for point, prior in zip(data["points"], previous["points"], strict=True):
            assert point["y"] == pytest.approx(prior["y"] * EV_NM / point["x"] ** 2)
    orca_row, gau_row = replay["rows"]
    assert orca_row["sticks"][1]["weight"] == 0
    orb = orca_row["sticks"][0]["orbital_components"][0]
    assert (
        orb["printed_weight"] == 0.81 and orb["coefficient"] == -0.9 and orb["from_orbital"] == "3a"
    )
    printed = gau_row["sticks"][0]["orbital_components"]
    assert [s["coefficient"] for s in printed] == [-0.6, 0.25, -0.01] and printed[-1][
        "direction"
    ] == "<-"
    assert "printed_weight" not in printed[0]
    call(operation="export_data", format="xlsx", path=receipt["path"], output_path="uv-pairs.xlsx")
    book = load_workbook(root / "uv-pairs.xlsx", read_only=True)
    headings, first, *_ = book["UV components"].values
    assert (
        first[headings.index("coefficient")] == -0.9
        and first[headings.index("printed_weight")] == 0.81
    )
    assert "3a -> 4a" in orca.splitlines()[first[headings.index("file_line")] - 1]
    headings, entry = book["Aligned lines"].values
    assert entry[headings.index("delta_calculated_wavelength_nm")] == pytest.approx(line["delta_x"])
    book.close()
    old["rows"][0]["sticks"][0]["weight"] = 0.5
    archive.write_text(json.dumps(old))
    assert call(**args)["blockers"] == ["pinned_spectra_batch_required"]
    options["expected_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert call(**args)["blockers"] == ["archived_uv_line_identity_mismatch"]


def test_uv_archived_orca_ambiguous_configuration_does_not_hide_absorption():
    from chem_compute_core.molecular_spectra import transitions
    from test_molecular_spectra import ORCA_UV

    one = " TD-DFT/TDA EXCITED STATES (SINGLETS)\n STATE 1: E= 0.110248 au 3.0000 eV\n  3a -> 4a : 0.810000 (c= -0.900000)\n\n"
    for text in (one + one, one.replace("0.110248 au 3.0000", "0.100000 au 2.72114")):
        root = transitions(ORCA_UV.replace("TDDFT\n", "TDDFT\n" + text), False)[0]
        assert root["f"] == 0.1234 and "orbital_components" not in root
        assert root["component_status"] in {"state_energy_mismatch", "state_not_uniquely_assigned"}


def test_uv_cclib_archive_components_keep_native_indices(analysis):
    from chem_compute_core.molecular_analysis import result_document

    root, call = analysis
    data = {
        "etenergies": [25000, 30000],
        "etoscs": [None, 0.7],
        "etsyms": ["A", "B"],
        "etsecs": [[[[2, 0], [4, 0], 0.38]], [[[1, 1], [5, 1], -0.94]]],
    }
    doc = result_document(data, engine="gaussian", source={"path": "td.out"})
    assert call(operation="save", path="td.json", document=doc)["status"] == "saved"
    table = call(operation="tables", path="td.json")
    assert table["excited_states"][1]["etsecs"] == data["etsecs"][1]
    options = dict(operation="uv_vis", parameters={"fwhm": 0.14, "axis": "nm", "samples": 51})
    curve = call(**options, path="td.json", plot_path="td.plot.json")
    (stick,) = curve["sticks"]
    assert stick["index"] == 1 and stick["etsecs"] == data["etsecs"][1] and "root" not in stick
    (ds,) = call(tool="visualization_scientific_plot", operation="load", path="td.plot.json")[
        "document"
    ]["datasets"]
    assert ds["source"]["spectrum_parameters"]["raw_sticks"] == [stick]
    for label, view in (("states", table), ("spectrum", curve)):
        name = "td-" + label + ".xlsx"
        call(operation="export_data", format="xlsx", document=view, output_path=name)
        book = load_workbook(root / name, read_only=True)
        headers, *rows = book["cclib components"].values
        assert len(rows) == (2 if label == "states" else 1)
        row = dict(zip(headers, rows[-1], strict=True))
        assert row["state_index"] == 1 and row["cclib_coefficient"] == -0.94 and row["f"] == 0.7
        assert row["from_mo_index"] == 1 and row["from_spin_index"] == 1 and row["to_mo_index"] == 5
        assert row["analysis_id"] == doc["analysis_id"]
        book.close()
    data["etsecs"].pop(0)
    data["etoscs"][0] = 0.6
    partial = result_document(data, engine="orca", source={"path": "td2.out"})
    for line in call(**options, document=partial)["sticks"]:
        assert line["etsecs_status"] == "unmatched_state_count" and "etsecs" not in line


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_irc_decks_from_imported_task_outside_its_workdir(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    project = root / ("import-irc-" + engine)
    project.mkdir()
    batch(project, engine)
    ts = project / "ts.out"
    if engine == "orca":
        body = ts.read_text().replace(
            "FINAL SINGLE POINT ENERGY -112.5\nTemperature", "Temperature"
        )
        ts.write_text(
            body.replace(
                "VIBRATIONAL FREQUENCIES",
                "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
                "*** SCF CONVERGED AFTER 5 CYCLES ***\nFINAL SINGLE POINT ENERGY -112.5\n"
                "OPTIMIZATION RUN DONE\nVIBRATIONAL FREQUENCIES",
            )
        )
    for role in ("ts", "reverse"):
        path = project / (role + ".out")
        receipt = call(
            tool="chem_compute_project_analyze",
            engine=engine,
            task_id=project.name + "-" + role,
            backend="local",
            log_path=str(path),
            analysis_kind="log",
            execute=True,
        )
        assert receipt["status"] == "ok", receipt.get("blockers")

    args = _example(engine, "irc_prepare")
    args.update(task_id=project.name + "-ts", output_stem=project.name)
    del args["source_path"], args["segment_index"]
    result = call(**args)
    assert {job["direction"] for job in result["jobs"]} == {"forward", "reverse"}
    source = result["source"]
    assert (source["charge"], source["multiplicity"], source["printed_atomnos"]) == (0, 2, [6, 8, 1])
    guarded = deepcopy(args)
    guarded["output_stem"] += "-state"
    prep = guarded["parameters"]["prepare"]
    prep.update(irc=dict(charge=0, multiplicity=4, atomnos=[8, 6, 1]), parent_atom_map=[1, 0, 2])
    assert call(**guarded)["blockers"] == ["transition_state_state_mismatch"]
    prep["irc"].update(charge=2, multiplicity=2)
    assert call(**guarded)["blockers"] == ["transition_state_state_mismatch"]
    prep["irc"]["charge"] = 0
    prep["parent_atom_map"] = [0, 1, 2]
    assert call(**guarded)["blockers"] == ["transition_state_atom_map_mismatch"]
    assert not list(root.glob(guarded["output_stem"] + "-*"))
    prep["parent_atom_map"] = [1, 0, 2]
    verified = call(**guarded)
    assert verified["source"]["canonical_to_printed"] == [1, 0, 2]
    for job in verified["jobs"]:
        deck = (root / job["input"]["path"]).read_text()
        assert "0 2\nC 0.0000000000" in deck
    assert result["source"]["task_id"] == args["task_id"] and result["source"]["task_analysis_id"]
    assert result["source"]["path"] == ts.relative_to(root).as_posix()
    assert result["source"]["sha256"] == hashlib.sha256(ts.read_bytes()).hexdigest()
    again = call(**args, source_path=result["source"]["path"])
    assert again["source"]["task_segment_index"] == 0 and len(again["jobs"]) == 2
    assert all(job["input"]["reused"] for job in again["jobs"])
    unrelated = root / (project.name + "-other")
    unrelated.mkdir()
    (unrelated / ts.name).write_bytes(ts.read_bytes())
    bad = dict(args, output_stem=project.name + "-conflict")
    assert call(**bad, source_path=unrelated.name + "/ts.out")["blockers"] == [
        "task_output_identity_mismatch"
    ]
    assert call(**bad, segment_index=1)["blockers"] == ["task_segment_mismatch"]
    assert not list(root.glob(bad["output_stem"] + "-*"))

    endpoint = deepcopy(args)
    endpoint.update(task_id=project.name + "-reverse")
    endpoint["parameters"]["prepare"].update(phase="endpoint", direction="reverse")
    minimum = call(**endpoint)
    (job,) = minimum["jobs"]
    assert job["task_family"] == "opt_freq" and job["direction"] == "reverse"
    assert "1.080000" in (root / job["input"]["path"]).read_text()
    assert minimum["source"]["task_id"] == endpoint["task_id"]
    next_step = _example(engine, "irc_next")
    del next_step["source_path"]
    next_step.update(task_id=args["task_id"], output_stem=project.name)
    next_step["parameters"]["prepare"].update(
        directions=["reverse"],
        paths={"reverse": dict(task_id=endpoint["task_id"], atom_map=[0, 1, 2])},
    )
    seeded = call(**next_step)
    assert seeded["jobs"][0]["input"]["reused"]
    assert seeded["jobs"][0]["input"]["sha256"] == job["input"]["sha256"]
    ts.write_text(ts.read_text().replace("1.4", "1.7"))
    assert call(**bad)["blockers"] == ["irc_preparation_source_revision_mismatch"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_selected_failure_evidence_reopens_prior_verified_optimization(analysis, engine):
    root, call = analysis
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(charge=0, multiplicity=2)
    stem = engine + "-selected-failure"
    path = root / (stem + ".out")
    src = dict(_example(engine, "thermal_sources")["parameters"]["sources"][0], path=path.name)
    opt, freq, sp = _outputs(engine, "c" * 64)[0]
    if engine == "gaussian":
        sep, module = "--Link1--\n", "l502.exe"
        basis, memory = "Basis set data is not found.", "galloc: could not allocate memory"
        scf, termination = (
            "Convergence failure -- run terminated.",
            "Error termination via Lnk1e in l502.exe",
        )
    else:
        sep, module = "INPUT FILE\n", "SCF"
        basis, memory = (
            "ERROR: No basis functions assigned to atom 1",
            "ERROR: Not enough memory available",
        )
        scf, termination = "SCF NOT CONVERGED", "ORCA finished by error termination in SCF"
    failed = "\n".join([freq.splitlines()[0], basis, memory, memory, termination, ""])
    path.write_text(sep.join([opt, failed, sp]))
    request = dict(
        operation="output_summaries",
        output_stem=stem,
        parameters=dict(
            sources=[dict(src, segment_index=1), src],
            optimization_review={engine: options},
            detail="compact",
        ),
    )
    report = call(**request)
    middle, latest = report["rows"]
    assert middle["status"] == "blocked" and "followup_request" not in middle["optimization"]
    assert latest["status"] == "available" and "failure_evidence" not in latest
    assert (
        middle["progress_scope"] == "latest_segment_only"
        and middle["progress"]["termination"] == "normal"
    )
    problem = middle["failure_evidence"]
    assert (
        problem["historical"] and problem["segment"] == 1 and problem["requested_steps"] == ["freq"]
    )
    assert problem["reported_module"] == module and problem[
        "termination_byte"
    ] == path.read_bytes().index(termination.encode())
    assert [s["code"] for s in problem["symptoms"]] == ["basis_error", "memory_error"]
    for symptom in problem["symptoms"]:
        assert path.read_bytes()[symptom["start_byte"] :].startswith(symptom["marker"].encode())

    history = middle["optimization"]["prior_segments_request"]
    (earlier,) = call(**history)["rows"]
    draft = earlier["optimization"]["followup_request"]
    assert draft["parameters"]["optimization_source"]["segment_index"] == 0
    assert draft["parameters"]["optimization_source"]["expected_sha256"] == middle["sha256"]
    assert call(**draft)["status"] == "complete"
    book_path = stem + ".xlsx"
    call(operation="export_data", document=report, format="xlsx", output_path=book_path)
    book = load_workbook(root / book_path, read_only=True)
    columns, first, last = book["Failure evidence"].values
    assert first[columns.index("segment")] == 1 and last[columns.index("code")] == "memory_error"
    assert json.loads(first[columns.index("prior_segments_request")]) == history
    columns, first, _ = book["Progress"].values
    assert first[columns.index("segment")] == 2 and first[columns.index("selected_segment")] == 1
    assert first[columns.index("reason")] is None
    book.close()
    request["parameters"]["sources"] = [src]
    with path.open("a") as stream:
        stream.write(sep + sp.splitlines()[0] + "\n" + scf + "\n" + termination)
    (partial,) = call(**request)["rows"]
    assert partial["status"] == "blocked" and "failure_evidence" not in partial
    with path.open("a") as stream:
        stream.write("\n")
    (final,) = call(**request)["rows"]
    evidence = final["failure_evidence"]
    assert (
        not evidence["historical"]
        and evidence["segment"] == 3
        and evidence["requested_steps"] == ["sp"]
    )
    assert [item["code"] for item in evidence["symptoms"]] == ["scf_convergence"]
    assert call(**request)["rows"][0]["failure_evidence"] == evidence
    assert call(**history)["optimization_counts"]["ready"] == 0

    # A failed high-level point must not redefine the prior optimization's energy.
    request["parameters"]["sources"] = [dict(src, level="MP2")]
    path.write_text(sep.join([opt, sp.splitlines()[0] + "\n" + memory + "\n" + termination + "\n"]))
    (failed_sp,) = call(**request)["rows"]
    action = failed_sp["optimization"]["prior_optimization"]
    assert action["requested_level"] == "MP2" and action["review_level"] == src["level"]
    assert action["scope"] == "geometry_review_only_not_requested_energy"
    assert (
        call(**failed_sp["optimization"]["prior_segments_request"])["optimization_counts"]["ready"]
        == 0
    )
    (reviewed,) = call(**action["request"])["rows"]
    assert reviewed["level"] == src["level"] and reviewed["optimization"]["status"] == "ready"
    assert failed_sp["status"] == "blocked" and "energy_hartree" not in failed_sp
    path.write_text(sep.join([opt, sp.splitlines()[0] + "\n" + termination + "\n"]))
    (unknown,) = call(**request)["rows"]
    assert unknown["failure_evidence"]["symptoms"] == []


def test_orca_blocked_project_analysis_offers_verified_file_diagnostic(analysis):
    root, call = analysis
    opt, freq, _ = _outputs("orca", "e" * 64)[0]
    directory = root / "partial-orca"
    directory.mkdir()
    log = directory / "import.out"
    log.write_text(
        opt
        + "INPUT FILE\n"
        + freq.splitlines()[0]
        + "\nERROR: Not enough memory available\nORCA finished by error termination in SCF\n"
    )
    receipt = call(
        tool="chem_compute_project_analyze",
        engine="orca",
        task_id="broken-step",
        backend="local",
        log_path=str(log),
        analysis_kind="log",
        execute=True,
    )
    assert receipt["status"] == "blocked" and receipt["blockers"] == [
        "orca_unambiguous_uncorrected_single_point_required"
    ]
    assert not receipt["execution_performed"] and not receipt.get("analysis_result")
    assert receipt["review_scope"] == "verified_file_not_task_result"
    req = receipt["diagnostic_request"]
    (source,) = req["parameters"]["sources"]
    assert "task_id" not in source and source["path"] == "partial-orca/import.out"
    assert source["expected_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    (row,) = call(**req)["rows"]
    assert row["status"] == "blocked" and row["failure_evidence"]["segment"] == 1
    assert row["failure_evidence"]["symptoms"][0]["code"] == "memory_error"
    settings = _example("orca", "optimized_inputs")["parameters"]
    del settings["optimization_source"]
    settings.update(charge=0, multiplicity=2)
    req["output_stem"] = "recovered-step"
    req["parameters"]["optimization_review"] = {"orca": settings}
    (checked,) = call(**req)["rows"]
    (earlier,) = call(**checked["optimization"]["prior_segments_request"])["rows"]
    assert earlier["optimization"]["status"] == "ready" and earlier["segment"] == 0
    log.write_text(
        log.read_text().replace(
            "Not enough memory available", "No basis functions assigned to atom 1"
        )
    )
    (stale,) = call(**req)["rows"]
    assert (
        stale["reason"] == "reviewed_source_revision_mismatch" and "failure_evidence" not in stale
    )
    assert "prior_segments_request" not in stale["optimization"]


def test_orca_diagnostic_requires_post_parse_file_verification(tmp_path, monkeypatch):
    from pathlib import Path

    from chem_compute_orca import scientific_reader

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_project_analysis import _analyze_orca_output

    path = tmp_path / "changed.out"
    path.write_text("SCF NOT CONVERGED\nORCA finished by error termination in SCF\n")

    def change_on_failure(name, raw, **kwargs):
        path.write_bytes(raw.replace(b"SCF", b"XYZ"))
        raise ValueError("orca_test_failure")

    monkeypatch.setattr(scientific_reader, "read_scientific", change_on_failure)
    receipt = _analyze_orca_output(
        dict(log_path=str(path)), project_root=tmp_path, task_id="changed", workdir=tmp_path,
        backend="local", execute_requested=True,
    )
    assert receipt["blockers"] == ["output_changed_during_parse"]
    assert "diagnostic_request" not in receipt


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_reaction_solvent_footprint_is_scoped_to_equation(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    base = batch(root, engine)["parameters"]
    del base["species"]["ts"], base["reactions"][0]["ts"]
    saved = {key: (root / (key + ".out")).read_text() for key in ("reactant", "second", "product")}
    cases = []

    def add(label, *, solvent="Water", model="CPCM", mixed="", declared=False):
        p = deepcopy(base)
        p["environment"] = solvent
        if declared:
            p["solvation_model"] = model
        for spec in p["species"].values():
            for item in spec["conformers"]:
                key = item["path"][:-4]
                keyword = "SMD" if key == mixed else model
                tag = (
                    f"SCRF=({keyword},Solvent={solvent})"
                    if engine == "gaussian"
                    else f"{keyword}({solvent})"
                )
                item["path"] = f"{engine}-{label}-{key}.out"
                (root / item["path"]).write_text(saved[key].replace("def2-SVP", "def2-SVP " + tag))
        cases.append(dict(id=label, engine=engine, parameters=p))
        return p

    aligned = add("explicit", declared=True)
    add("independent", model="SMD", solvent="Ethanol", declared=True)
    cross = add("cross", mixed="product")
    add("within", mixed="second")
    spectator = add("spectator")
    spectator["species"]["other"] = deepcopy(cross["species"]["product"])
    spectator["reactions"].append(
        dict(label="different", reactants={"reactant": 1}, products={"other": 1})
    )
    redox = add("exchange")
    for role in ("reactant", "product"):
        reduced = deepcopy(redox["species"][role])
        reduced.update(charge=-1, multiplicity=1)
        member = reduced["conformers"][0]
        text = (
            (root / member["path"])
            .read_text()
            .replace("Charge .... 0", "Charge .... -1")
            .replace("Mult .... 2", "Mult .... 1")
            .replace("Charge = 0 Multiplicity = 2", "Charge = -1 Multiplicity = 1")
        )
        if role == "product":
            text = text.replace("CPCM", "SMD")
        member["path"] = "red-" + member["path"]
        (root / member["path"]).write_text(text)
        reduced["conformers"] = [member]
        redox["species"][role + "-reduced"] = reduced
    redox["reactions"] = [
        dict(
            label="redox",
            exchange=dict(
                kind="reduction",
                initial="reactant",
                final="reactant-reduced",
                reference_initial="product",
                reference_final="product-reduced",
                reference_label="synthetic",
                reference_value=0.3,
                electrons=1,
            ),
        )
    ]

    result = call(operation="reaction_free_energies", parameters=dict(cases=cases))
    runs = {r["id"]: r for r in result["runs"]}
    for label in ("explicit", "independent"):
        assert runs[label]["status"] == "complete", runs[label]
    assert runs["explicit"]["conditions"]["solvation_model"] == aligned["solvation_model"]
    assert runs["independent"]["conditions"]["environment"] == "Ethanol"
    for label in ("cross", "exchange"):
        (reaction,) = runs[label]["reactions"]
        assert (
            reaction["reason"] == "mixed_reaction_solvation_keywords"
            and "delta_g_kj_mol" not in reaction
        )
        assert reaction.get("reduction_potential_v") is None
        assert all(row["status"] == "complete" for row in runs[label]["ensembles"].values())
        assert all("printed_g_hartree" in row for row in runs[label]["conformers"])
    assert runs["cross"]["reactions"][0]["solvation_keywords_by_species"] == {
        "reactant": ["CPCM"],
        "product": ["SMD"],
    }
    assert all(
        row["reason"] == "mixed_conformer_solvation_keywords" and "weight" not in row
        for row in runs["within"]["conformers"]
        if row["species"] == "reactant"
    )
    valid, rejected = runs["spectator"]["reactions"]
    assert valid["status"] == "complete" and rejected["status"] == "blocked"
    assert valid["delta_g_kj_mol"] == pytest.approx(
        runs["explicit"]["reactions"][0]["delta_g_kj_mol"]
    )


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_reaction_balance_distinguishes_declarations_and_reservoir_terms(analysis, engine):
    from chem_compute_core.molecular_reactions import KJ
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    request = batch(root, engine)
    p = request["parameters"]
    del p["species"]["ts"]
    # Synthetic nonlinear 2 CHO -> C2H2O2 has one fewer solution particle.
    p["species"]["dimer"] = dict(
        atomnos=[6, 8, 1] * 2,
        charge=0,
        multiplicity=1,
        role="minimum",
        conformers=[dict(path="dimer.out", degeneracy=1)],
    )
    dimer = (
        (root / "reactant.out")
        .read_text()
        .replace("-112.5", "-224.96")
        .replace("-112.46", "-224.91")
    )
    if engine == "gaussian":
        dimer = dimer.replace("Multiplicity = 2", "Multiplicity = 1").replace(
            " 3 1 0 1.08 0 0\n",
            " 3 1 0 1.08 0 0\n 4 6 0 0 1.5 0\n 5 8 0 2.8 1.5 0\n 6 1 0 1.08 1.5 0\n",
        )
        dimer = dimer.replace(
            "Frequencies -- 400",
            "Frequencies -- 400 500 600\n Frequencies -- 700 800 900\n Frequencies -- 1000 1100 1200",
        )
    else:
        dimer = dimer.replace("Mult .... 2", "Mult .... 1").replace(
            " H 1.08 0 0\n", " H 1.08 0 0\n C 0 1.5 0\n O 2.8 1.5 0\n H 1.08 1.5 0\n"
        )
        modes = "".join(f"{i}: {max(0, i - 5) * 100}.00 cm**-1\n" for i in range(18))
        dimer = (
            dimer.split("VIBRATIONAL FREQUENCIES")[0]
            + "VIBRATIONAL FREQUENCIES\n"
            + modes
            + "NORMAL MODES"
            + dimer.split("NORMAL MODES")[1]
        )
    (root / "dimer.out").write_text(dimer)
    broken = deepcopy(p["species"]["product"])
    broken["conformers"][0]["path"] = "missing.out"
    p["species"]["broken"] = broken
    p["reactions"] = [
        dict(label="associate", reactants={"reactant": 2}, products={"dimer": 1}),
        dict(label="unequal", reactants={"reactant": 2}, products={"product": 1}),
        dict(label="missing", reactants={"reactant": 1}, products={"broken": 1}),
        dict(label="unknown", reactants={"reactant": 1}, products={"absent": 1}),
    ]
    stem = "balance-" + engine
    call(**request, output_path=stem + ".json")
    report = json.loads((root / (stem + ".json")).read_text())
    valid, unbalanced, missing, unknown = report["reactions"]
    terms = valid["balance"]["terms"]
    assert valid["status"] == "complete", (valid, report["conformers"][3])
    assert [item["signed_coefficient"] for item in terms] == [-2, 1]
    assert valid["included_standard_shift_kj_mol"] == pytest.approx(
        -report["conformers"][0]["standard_shift_hartree"] * KJ
    )
    assert (
        terms[0]["used"] == 2
        and terms[0]["g_hartree"] == report["ensembles"]["reactant"]["g_hartree"]
    )
    assert math.fsum(item["signed_g_hartree"] for item in terms) * KJ == pytest.approx(
        valid["delta_g_kj_mol"]
    )
    assert terms[0]["included_standard_shift_kj_mol"] == pytest.approx(
        -2 * report["conformers"][0]["standard_shift_hartree"] * KJ
    )
    assert valid["delta_h_kj_mol"] is None and "signed_h_hartree" not in terms[0]
    assert unbalanced["balance"]["declared_atom_count_delta"] == {"6": -1, "8": -1, "1": -1}
    for rejected, original in zip((unbalanced, missing, unknown), p["reactions"][1:], strict=True):
        assert rejected["declared_reaction"] == original and rejected["status"] == "blocked"
        assert "delta_g_kj_mol" not in rejected
        assert all("signed_g_hartree" not in term for term in rejected["balance"]["terms"])
    assert "g_hartree" not in missing["balance"]["terms"][1]
    assert "declared_charge_delta" not in unknown["balance"]
    call(operation="export_data", path=stem + ".json", format="xlsx", output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    columns, *rows = book["Reaction terms"].values
    assert rows[0][columns.index("signed_g_hartree")] == pytest.approx(terms[0]["signed_g_hartree"])
    assert (
        rows[2][columns.index("g_hartree")] is not None
        and rows[2][columns.index("signed_g_hartree")] is None
    )
    assert rows[5][columns.index("g_hartree")] is None
    assert rows[-1][columns.index("ensemble_status")] == "undefined_species"
    book.close()

    p["environment"] = "Water"
    p["solvation_model"] = "CPCM"
    solv = "SCRF=(CPCM,Solvent=Water)" if engine == "gaussian" else "CPCM(Water)"
    for name in ("reactant", "second", "product"):
        path = root / (name + ".out")
        text = path.read_text().replace("def2-SVP", "def2-SVP " + solv)
        if name == "product":
            text = (
                text.replace("Charge .... 0", "Charge .... -1")
                .replace("Mult .... 2", "Mult .... 1")
                .replace("Charge = 0 Multiplicity = 2", "Charge = -1 Multiplicity = 1")
            )
        path.write_text(text)
    del p["species"]["broken"], p["species"]["dimer"]
    p["species"]["product"].update(charge=-1, multiplicity=1)
    ref = dict(
        source="synthetic fixture",
        label="electrode",
        electron_ev_at_zero_v=-4.2,
        temperature_k=298.15,
        standard_state="1M",
        solvent="Water",
    )
    p["reactions"] = [
        dict(
            label="reduce",
            exchange=dict(
                kind="reduction",
                initial="reactant",
                final="product",
                electrons=1,
                protons=0,
                reference=ref,
            ),
        )
    ]
    incomplete = deepcopy(p)
    del incomplete["reactions"][0]["exchange"]["reference"]["electron_ev_at_zero_v"]
    panel = call(
        operation="reaction_free_energies",
        parameters=dict(
            cases=[
                dict(id="model", engine=engine, parameters=p),
                dict(id="missing", engine=engine, parameters=incomplete),
            ]
        ),
    )
    model, absent = [r["reactions"][0] for r in panel["runs"]]
    assert (
        model["balance"]["scope"] == "molecular_exchange_terms_only"
        and model["balance"]["declared_charge_delta"] == -1
    )
    assert model["reduction_potential_v"] is None and model["cycle_delta_g_ev"] is not None
    assert absent["status"] == "blocked" and "cycle_delta_g_ev" not in absent
    call(operation="export_data", document=panel, format="xlsx", output_path=stem + "-cycle.xlsx")
    book = load_workbook(root / (stem + "-cycle.xlsx"), read_only=True)
    columns, available, blocked = book["Cycles"].values
    assert available[columns.index("electrons")] == 1 and available[columns.index("protons")] == 0
    assert available[columns.index("cycle_delta_g_ev")] == pytest.approx(model["cycle_delta_g_ev"])
    assert (
        available[columns.index("reduction_potential_v")] is None
        and blocked[columns.index("cycle_delta_g_ev")] is None
    )
    cols, *items = book["Reaction terms"].values
    assert [(x[cols.index("id")], x[cols.index("role")]) for x in items] == [
        ("model", "initial"),
        ("model", "final"),
        ("missing", "initial"),
        ("missing", "final"),
    ]
    book.close()


def _with_ir_intensity(engine, f, value):
    if engine == "gaussian":
        f = f.replace(
            " Frequencies -- 3500.00\n",
            f" Frequencies -- 3500.00\n IR Inten -- {value}.0\n",
        )
    else:
        table = (
            "IR SPECTRUM\n-----------\n\n"
            "Mode   freq       eps      Int      T**2         TX        TY        TZ\n"
            "      cm**-1   L/(mol*cm) km/mol    a.u.\n"
            "---------------------------------------------------------------------\n"
            f"5: 3500.00 0.0001 {value}.0 0.1 ( 0.0 0.0 0.0 )\n\n"
        )
        f = f.replace("NORMAL MODES\n", "NORMAL MODES\n" + table)
    return f


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_ir_donor_alignment_after_reopening_reversed_populations(analysis, engine):
    root, call = analysis
    stem = engine + "-reordered-spectra"
    cold, hot = (_only_ensemble(root, engine, t) for t in (298.15, 400.0))
    hot["species"]["OH"]["conformers"].reverse()
    for i, member in enumerate(cold["species"]["OH"]["conformers"]):
        p = root / member["path"]
        p.write_text(_with_ir_intensity(engine, p.read_text(), 5 + 2 * i))

    cases = [dict(id=k, engine=engine, parameters=m) for k, m in (("cold", cold), ("hot", hot))]
    receipt = call(
        operation="reaction_free_energies",
        parameters=dict(cases=cases, compare=[["cold", "hot"]]),
        output_path=stem + ".json",
    )
    result = call(operation="load", path=receipt["path"])
    doc = result["document"]
    assert doc["comparisons"][0]["status"] == "compared"
    req = next(i for i in result["ensemble_actions"] if i["case_id"] == "hot")["spectra_template"]
    spec = req["parameters"]["ensemble"]
    spec.update(
        kind="ir",
        fwhm=14,
        options={"samples": 101},
        case_ids=["hot", "cold"],
        spectral_case_id="cold",
    )
    chart = stem + ".plot.json"
    report = call(**req, plot_path=chart)
    warm, original = report["weighted"]
    assert warm["status"] == original["status"] == "available"
    assert [row["conformer"] for row in original["members"]] == [0, 1]
    assert [row["conformer"] for row in warm["members"]] == [1, 0]
    assert warm["spectral_case_temperature_k"] == 298.15 and warm["temperature_k"] == 400
    thermal = doc["runs"][1]["conformers"]
    for i, m in enumerate(warm["members"]):
        assert m["source_conformer"] == i
        assert m["weight"] == thermal[1 - i]["weight"]
        assert m["stationary_identity"] == thermal[1 - i]["stationary_identity"]
        assert m["source_candidate_id"] == m["thermal_candidate_id"]
    plotted = call(tool="visualization_scientific_plot", operation="load", path=chart)["document"][
        "datasets"
    ][0]
    assert plotted["source"]["spectrum_parameters"]["spectral_case_temperature_k"] == 298.15
    expected = sum(
        r["points"][50]["y"] * thermal[1 - i]["weight"] for i, r in enumerate(report["rows"])
    )
    assert expected > 0 and plotted["points"][50]["y"] == pytest.approx(expected)
    call(operation="export_data", document=report, format="xlsx", output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    head, first, *_ = book["Weighted members"].values
    assert first[head.index("conformer")] == 1 and first[head.index("source_conformer")] == 0
    book.close()

    # Manual selections are target indices, not donor row numbers.
    manual = dict(sources=[r["request"] for r in report["rows"]], weighted=[warm["request"]])
    assert (
        call(operation="spectra_batch", parameters=manual)["weighted"][0]["points"]
        == warm["points"]
    )
    for i, m in enumerate(manual["weighted"][0]["members"]):
        m["conformer"] = i
    rejected = call(operation="spectra_batch", parameters=manual)["weighted"][0]
    assert rejected["reason"] == "spectral_case_does_not_match_conformer_output"
    # No guess from order or title when archived identities are ambiguous.
    thermal[1]["stationary_identity"] = thermal[0]["stationary_identity"]
    path = root / (stem + "-ambiguous.json")
    path.write_text(json.dumps(doc))
    spec.update(
        reaction_path=path.name, reaction_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert call(**req)["blockers"] == ["spectral_temperature_conformer_inventory_mismatch"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_cross_case_spectra_distinguish_printed_solvent_models(analysis, engine):
    root, call = analysis
    cases = []
    for label, temperature, model in (("cold", 298.15, "CPCM"), ("hot", 400.0, "SMD")):
        params = _only_ensemble(root, engine, temperature)
        params["environment"] = "Water"
        marker = f"SCRF=({model},Solvent=Water)" if engine == "gaussian" else f"{model}(Water)"
        for item in params["species"]["OH"]["conformers"]:
            for part in (item, item["optimization"]):
                path = root / part["path"]
                text = path.read_text().replace("def2-SVP", "def2-SVP " + marker)
                if part is item:
                    text = _with_ir_intensity(engine, text, 5)
                path.write_text(text)
        cases.append(dict(id=label, engine=engine, parameters=params))
    batch = call(
        operation="reaction_free_energies",
        parameters=dict(cases=cases, compare=[["cold", "hot"]]),
        output_path=engine + "-solvent-spectra.json",
    )
    loaded = call(operation="load", path=batch["path"])
    assert loaded["document"]["comparisons"][0]["reason"] == "incompatible_population_evidence"
    req = next(a for a in loaded["ensemble_actions"] if a["case_id"] == "cold")["spectra_template"]
    req["parameters"]["ensemble"].update(
        kind="ir", fwhm=14, options={"samples": 101}, case_ids=["cold", "hot"]
    )
    path = engine + "-mixed-solvents.plot.json"
    report = call(**req, plot_path=path)
    direct, cross = report["weighted"]
    assert direct["status"] == "available"
    assert (
        cross["status"] == "blocked"
        and cross["reason"] == "spectral_temperature_route_corrections_mismatch"
    )
    assert cross["route_conflict"]["thermal"]["solvation_keywords"] == ["SMD"]
    assert cross["route_conflict"]["spectral"]["solvation_keywords"] == ["CPCM"]
    assert (
        "points" not in cross
        and report["plot"]["status"] == "blocked"
        and not (root / path).exists()
    )
    file = engine + "-mixed-solvents.xlsx"
    call(operation="export_data", document=report, format="xlsx", output_path=file)
    workbook = load_workbook(root / file, read_only=True)
    header, first, second = workbook["Weighted spectra"].values
    assert first[header.index("route_conflict")] is None
    assert json.loads(second[header.index("route_conflict")]) == cross["route_conflict"]
    workbook.close()


def test_stick_motion_reopens_hess_isotopes_and_degenerate_columns(analysis):
    root, call = analysis
    log = root / "atom-motion.hess"
    # Synthetic equal C/D displacement for mode 7; the equal-frequency 8 is along D z.
    rows = _mode_hess(True).replace("H 1.008", "H 2.014").replace("8 400", "8 300")
    rows = rows.replace("0 0 0 0 0\n1 0 0 0 0", "0 0 0 1 0\n1 0 0 0 0")
    freqs = [0] * 5 + [-100, 200, 300, 300]
    ir = "$ir_spectrum\n9\n" + "".join(f"{v} 0 {i + 1} 0 0 0\n" for i, v in enumerate(freqs))
    raman = "$raman_spectrum\n# Wavenumber Activity Depolarization\n9\n" + "".join(
        f"{v} {i + 3} 0.34\n" for i, v in enumerate(freqs)
    )
    log.write_text(rows.replace("$end", ir + raman + "$end"))
    path = "atom-motion.json"
    call(operation="import", engine="orca", source_path=log.name, output_path=path)
    log.unlink()  # All evidence is in the archive, not an inferred filename.
    options = dict(scale_factor=0.97, fwhm=8, samples=101)
    stick = call(operation="ir", path=path, parameters=options)
    assert [s["x"] for s in stick["sticks"]] == [194, 291, 291]
    assert [s["index"] for s in stick["sticks"]] == [6, 7, 8]
    call(operation="export_data", document=stick, format="xlsx", output_path="mode-peaks.xlsx")
    book = load_workbook(root / "mode-peaks.xlsx", read_only=True)
    header, _, selected, other = book["Sticks"].values
    request = json.loads(selected[header.index("vibration_request")])
    alternate = json.loads(other[header.index("vibration_request")])
    book.close()
    raman = call(
        operation="raman",
        path=path,
        parameters=dict(
            options, temperature_k=300, laser_wavelength_nm=532, activity_convention="static"
        ),
    )
    assert request == raman["sticks"][1]["vibration_request"]
    wrong = deepcopy(request)
    wrong["parameters"]["mode_index"] = 8
    assert call(**wrong)["blockers"] == ["spectrum_source_or_mode_mismatch"]
    direct = dict(operation="vibration", path=path)
    assert call(
        **direct,
        parameters=dict(
            mode_index=7, amplitude_angstrom=0.2, displacement_convention="mass_weighted"
        ),
    )["blockers"] == ["mode_displacement_convention_conflict"]
    zero = call(**direct, parameters=dict(mode_index=0, amplitude_angstrom=0.1))
    assert zero["source"]["mode_motion"]["zero_frequency"]
    alternate["parameters"].update(frame_count=2)
    z = call(**alternate)
    assert [f[2][2] for f in z["frames"]] == pytest.approx([0.1, -0.1])
    request["parameters"].update(frame_count=4, amplitude_angstrom=0.2)
    call(**request, output_path="mode-scene.json")
    scene = call(operation="load", path="mode-scene.json")["document"]
    assert scene["source"]["frequency_cm1"] == 300
    motion = scene["source"]["mode_motion"]
    assert motion["native_mode_index"] == 7 and not motion["zero_frequency"]
    atoms = motion["atoms"]
    assert [a["mass_dalton"] for a in atoms] == [12.011, 15.999, 2.014]
    assert [a["cartesian_squared_fraction"] for a in atoms] == pytest.approx([0.5, 0, 0.5])
    assert [a["positive_displacement_angstrom"] for a in atoms] == [
        [0.2, 0, 0],
        [0, 0, 0],
        [0, 0.2, 0],
    ]
    assert [f[2][1] for f in scene["frames"]] == pytest.approx([0, 0.2, 0, -0.2])
    call(
        operation="export_data",
        path="mode-scene.json",
        format="xlsx",
        output_path="atom-motion.xlsx",
    )
    book = load_workbook(root / "atom-motion.xlsx", read_only=True)
    head, *entries = book["Atom motion"].values
    assert entries[-1][head.index("mass_dalton")] == 2.014
    assert entries[-1][head.index("dy_angstrom")] == 0.2
    assert list(book["Mode frames"].values)[-1][-1] == pytest.approx(-0.2)
    book.close()


def test_stick_motion_missing_displacement_is_not_the_next_column(analysis):
    from chem_compute_core.molecular_analysis import result_document

    root, call = analysis
    path = "cropped-modes.json"
    data = dict(
        atomnos=[1, 1],
        atomcoords=[[[0, 0, 0], [0, 0, 1]]],
        atommasses=[1, 2],
        vibfreqs=[100, 100.001],
        vibirs=[1, 2],
        mode_indices=[5, 6],
        vibdisps=[[[1, 0, 0], [0, 1, 0]]],
        displacement_convention="mass_weighted",
    )

    def save():
        doc = result_document(data, engine="gaussian", source=dict(path="source.log"))
        (root / path).write_text(json.dumps(doc))
        return call(operation="ir", path=path, parameters=dict(fwhm=10, samples=101))

    cropped = save()
    assert len(cropped["sticks"]) == 2 and "vibration_request" not in cropped["sticks"][0]
    assert cropped["vibration_unavailable"] == "mode_displacement_inventory_mismatch"
    assert call(
        operation="vibration", path=path, parameters=dict(mode_index=0, amplitude_angstrom=0.1)
    )["blockers"] == ["mode_displacement_inventory_mismatch"]
    data["vibdisps"].insert(0, None)
    partial = save()
    assert partial["sticks"][0]["vibration_unavailable"] == "missing_mode_displacement"
    req = partial["sticks"][1]["vibration_request"]
    assert req["parameters"]["mode_index"] == 1
    mode = call(**req)["source"]["mode_motion"]
    assert mode["native_mode_index"] == 6
    assert [a["cartesian_squared_fraction"] for a in mode["atoms"]] == pytest.approx([2 / 3, 1 / 3])
    data["atommasses"].reverse()
    save()
    assert call(**req)["blockers"] == ["spectrum_source_or_mode_mismatch"]


def test_gaussian_motion_does_not_cross_printed_centers_or_geometry(analysis):
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        frame,
    )

    root, call = analysis
    modes = MODES.replace("  Atom  AN", " IR Inten    -- 10.0 20.0 30.0\n  Atom  AN")
    lines = modes.splitlines(True)
    first = next(i for i, line in enumerate(lines) if "Atom  AN" in line) + 1
    lines[first], lines[first + 2] = lines[first + 2], lines[first]
    for key, body, reason in (
        ("normal", modes, None),
        ("same", modes + frame(1.4), None),
        ("reversed", "".join(lines), "gaussian_displacement_atom_order_mismatch"),
        (
            "wrong-element",
            modes.replace("     1   6 ", "     1   1 "),
            "gaussian_displacement_atom_order_mismatch",
        ),
        ("later", modes + frame(1.8), "gaussian_displacement_geometry_mismatch"),
    ):
        log = root / ("motion-" + key + ".log")
        log.write_text(" #p HF/STO-3G Freq\n -----\n" + STATE + frame(1.4) + ENERGY + body + END)
        path = log.with_suffix(".json").name
        call(operation="import", engine="gaussian", source_path=log.name, output_path=path)
        ir = call(operation="ir", path=path, parameters=dict(fwhm=10, samples=101))
        assert [s["frequency_cm1"] for s in ir["sticks"]] == [200, 300]
        if not reason:
            scene = call(**ir["sticks"][0]["vibration_request"])
            motion = scene["source"]["mode_motion"]["atoms"]
            assert [m["atomic_number"] for m in motion] == [6, 7, 1]
            assert [m["relative_motion"] for m in motion] == pytest.approx([1, 6 / 7, 3 / 7])
        else:
            assert ir["vibration_unavailable"] == reason
            assert all("vibration_request" not in row for row in ir["sticks"])
            blocked = call(
                operation="vibration",
                path=path,
                parameters=dict(mode_index=0, amplitude_angstrom=0.1),
            )
            assert blocked["blockers"] == [reason]
            if key == "reversed":
                output = call(
                    operation="output_summaries",
                    parameters=dict(
                        imaginary_review=True,
                        sources=[dict(path=log.name, engine="gaussian", level="SCF")],
                    ),
                )
                review = output["rows"][0]["imaginary_review"]
                assert review["negative_count"] == 1 and review["reason"] == reason


def test_saved_motion_view_switches_phase_and_selected_atoms(analysis):
    from chem_compute_core.molecular_analysis import result_document

    root, call = analysis
    data = dict(
        atomnos=[6, 1],
        atomcoords=[[[0, 0, 0], [1, 0, 0]]],
        atommasses=[12, 2],
        vibfreqs=[100],
        vibdisps=[[[0, 0, 1], [0, 2, 0]]],
    )
    doc = result_document(data, engine="gaussian", source=dict(path="synthetic.log"))
    saved = call(
        operation="vibration",
        document=doc,
        parameters=dict(mode_index=0, frame_count=4, amplitude_angstrom=0.2),
        output_path="mode-original.json",
    )
    opened = call(operation="load", path=saved["path"])
    request = opened["mode_view"]
    params = request["parameters"]
    params.update(frame_index=3, selected_atoms=[1], measurements=[[0, 1]])
    use = call(**request, output_path="display-mode.json")
    loaded = call(operation="load", path=use["path"])
    view = loaded["document"]
    assert (
        view["frames"] == opened["document"]["frames"]
        and view["source"] == opened["document"]["source"]
    )
    assert view["frame_index"] == 3 and view["frames"][3][1][1] == pytest.approx(-0.2)
    assert view["atoms"]["labels"] == {"1": "H[1] 80.00% |d|²"}
    assert view["measurements"] == [[0, 1]]
    call(operation="export_data", path=use["path"], output_path="display-mode.xlsx", format="xlsx")
    book = load_workbook(root / "display-mode.xlsx", read_only=True)
    columns, mode = book["Mode"].values
    assert mode[columns.index("display_frame_index")] == 3
    columns, carbon, hydrogen = book["Atom motion"].values
    assert hydrogen[columns.index("selected")] and not carbon[columns.index("selected")]
    assert hydrogen[columns.index("display_y_angstrom")] == pytest.approx(-0.2)
    assert hydrogen[columns.index("dy_angstrom")] == pytest.approx(0.2)
    book.close()
    redraw = loaded["mode_view"]
    redraw["parameters"].update(frame_index=1, selected_atoms=[0])
    assert call(**redraw)["atoms"]["labels"] == {"0": "C[0] 20.00% |d|²"}
    call(
        operation="render",
        path=use["path"],
        output_stem="display-selected",
        formats=["png"],
        dpi=90,
    )
    assert (root / "display-selected.png").read_bytes().startswith(b"\x89PNG")
    params.update(frame_index=4)
    assert call(**request)["blockers"] == ["mode_view_frame_out_of_range"]
    params.update(frame_index=2, selected_atoms=[2])
    assert call(**request)["blockers"] == ["distinct_mode_atom_indices_required"]
    params.update(selected_atoms=[1])
    assert call(**request, output_path=saved["path"])["blockers"] == ["use_new_mode_view_path"]
    assert hashlib.sha256((root / saved["path"]).read_bytes()).hexdigest() == saved["sha256"]
    params["expected_sha256"] = use["sha256"]
    assert call(**request)["blockers"] == ["pinned_mode_scene_required"]

    for key, value in (("unit", "bohr"), ("mode_index", 1)):
        changed = deepcopy(view)
        changed["source"][key] = value
        path = root / ("changed-" + key + ".json")
        path.write_text(json.dumps(changed))
        loaded = call(operation="load", path=path.name)
        assert "mode_view" not in loaded
        params["expected_sha256"] = loaded["sha256"]
        assert call(operation="scene", path=path.name, parameters=params)["blockers"] == [
            "identified_angstrom_mode_scene_required"
        ]


def test_paired_mode_extxyz_preserves_mapped_masses_and_selected_frame(analysis):
    from ase.io import read
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, "orca")
    masses = (
        " NO LB ZA FRAG MASS X Y Z\n 0 C 6.0000 0 13.00335 0 0 0\n"
        " 1 O 8.0000 0 15.999 0 0 0\n 2 H 1.0000 0 2.01410177812 0 0 0\n\n"
    )
    log = root / "mapped-frequency.out"
    log.write_text(
        masses
        + (root / "ts.out")
        .read_text()
        .replace("THE OPTIMIZATION HAS CONVERGED\n", "")
        .replace("def2-SVP", "def2-SVP Freq")
    )
    hess = root / "mapped.hess"
    hess.write_text(
        _mode_hess(True).replace("12.011", "13.00335").replace("1.008", "2.01410177812")
    )
    mode_source = dict(
        path=hess.name, expected_sha256=hashlib.sha256(hess.read_bytes()).hexdigest()
    )
    spec = dict(
        engine="orca", path=log.name, level="FINAL", mode_source=mode_source, atom_map=[2, 0, 1]
    )
    result = call(
        operation="output_summaries", parameters=dict(imaginary_review=True, sources=[spec])
    )
    mode = result["rows"][0]["imaginary_review"]
    assert mode["status"] == "available", mode
    req = mode["modes"][0]["vibration_request"]
    req["parameters"].update(frame_count=4, amplitude_angstrom=0.2)
    scene = call(**req)
    assert scene["atomnos"] == [1, 6, 8]
    export = dict(operation="export_data", document=scene, format="xyz")
    call(**export, output_path="motion.extxyz")
    all_frames = read(root / "motion.extxyz", index=":")
    call(**export, parameters=dict(frame_index=3), output_path="motion-one.extxyz")
    selected = read(root / "motion-one.extxyz")
    for i, frame in [*enumerate(all_frames), (3, selected)]:
        assert frame.get_masses().tolist() == [2.01410177812, 13.00335, 15.999]
        assert frame.arrays["source_index"].tolist() == [2, 0, 1]
        assert frame.positions.tolist() == scene["frames"][i]
        assert frame.info["cc_frame_index"] == i and frame.info["cc_mode_index"] == 5
        assert frame.info["cc_frequency_cm1"] == -100
        assert frame.info["cc_interpretation"] == "display_offset_not_trajectory"
    assert selected.info["cc_frame_factor"] == -1
    call(**export, parameters=dict(mode_extrema=True), output_path="labelled-trials.extxyz")
    for trial in read(root / "labelled-trials.extxyz", index=":"):
        assert trial.get_masses().tolist() == selected.get_masses().tolist()
    call(**export, parameters=dict(frame_index=3), output_path="motion-plain.xyz")
    assert "masses" not in read(root / "motion-plain.xyz").arrays


def test_candidate_explicit_mass_handoff_and_printed_defaults(analysis):
    from ase.io import read

    root, call = analysis
    path = root / "oxygen-labelled.extxyz"
    source = (
        "2\nProperties=species:S:1:pos:R:3:masses:R:1\nH .97 0 0 2.01410177812\nO 0 0 0 17.99916\n"
    )
    path.write_text(source)
    p = dict(smiles="[OH]", charge=0, multiplicity=2, rmsd_angstrom=0.001, atom_maps=[[1, 0]])

    def prepare(engine="orca", **extra):
        opts = (
            dict(keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512)
            if engine == "orca"
            else dict(route="# HF/def2-SVP Opt", nprocshared=1, memory="512MB")
        )
        return call(
            operation="conformer_inputs",
            engine=engine,
            source_path=path.name,
            output_stem=engine + "-labelled",
            parameters={**p, **opts, **extra},
        )

    blocked = prepare()
    assert blocked["status"] == "blocked" and blocked["review_only"]
    assert blocked["nondefault_mass_frames"] == [0] and not blocked["geometry_only_confirmed"]
    assert "artifact" not in blocked["candidates"][0]
    assert not list(root.glob("orca-labelled-*.inp"))
    review = prepare(review_only=True, preview_scene={})
    assert review["candidates"][0]["mass_record"]["source_masses_dalton"] == [
        2.01410177812,
        17.99916,
    ]
    exported = call(
        operation="export_data",
        document=review["scene"],
        format="xyz",
        output_path="oxygen-view.extxyz",
    )
    restored = call(**exported["candidate_preview_template"], engine="orca")
    assert restored["nondefault_mass_frames"] == [0]
    assert restored["candidates"][0]["mass_record"]["source_masses_dalton"] == [
        17.99916,
        2.01410177812,
    ]
    assert restored["source_sha256"] != review["source_sha256"]
    assert read(root / "oxygen-view.extxyz").get_masses().tolist() == [17.99916, 2.01410177812]
    for engine in ("orca", "gaussian"):
        result = prepare(
            engine, selection=review["selection"], geometry_only_mass_sha256=review["source_sha256"]
        )
        assert result["status"] == "complete" and result["geometry_only_confirmed"]
        row = result["candidates"][0]
        assert row["mass_record"] == review["candidates"][0]["mass_record"]
        assert "2.014" not in (root / row["artifact"]["path"]).read_text()
    assert path.read_text() == source
    # Rounded H and O, ASE defaults and older atomic weights are ordinary arrays.
    for h, o in (("1.01", "16.00"), ("1.00800000", "15.99900000"), ("1.00794", "15.9994")):
        path.write_text(source.replace("2.01410177812", h).replace("17.99916", o))
        result = prepare()
        assert result["status"] == "complete"
        assert result["candidates"][0]["mass_record"]["nondefault_source_indices"] == []
    assert prepare(geometry_only_mass_sha256=review["source_sha256"])["blockers"] == [
        "candidate_mass_source_revision_mismatch"
    ]

    # A rounded standard O and a precise nominal 16.00000000 have the same
    # float. Preserve the declared precision across the preview round trip.
    path.write_text(source.replace("2.01410177812", "1.008").replace("17.99916", "16.00000000"))
    precise = prepare(review_only=True, preview_scene={})
    exported = call(
        operation="export_data",
        document=precise["scene"],
        format="xyz",
        output_path="precise.extxyz",
    )
    repeated = call(**exported["candidate_preview_template"], engine="orca")
    assert repeated["candidates"][0]["mass_record"]["nondefault_source_indices"] == [0]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_selected_optimization_only_sp_reopens_no_frequency_or_thermal_claim(analysis, engine):
    root, call = analysis
    opts = _example(engine, "optimized_inputs")["parameters"]
    del opts["optimization_source"]
    high = opts.pop("single_point_model")
    opts.update(charge=0, multiplicity=2, geometry_review=dict(rmsd_angstrom=0.001))
    src = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    stem = engine + "-sp-only"
    parent = root / (stem + ".log")
    (opt, freq, sp), _, end = _outputs(engine, "a" * 64)
    start = " Frequencies --" if engine == "gaussian" else "VIBRATIONAL FREQUENCIES"
    tail = freq[freq.index(start) :].replace(
        "Eh\nFINAL SINGLE POINT ENERGY -75.0\n****ORCA", "Eh\n****ORCA"
    )
    combined = opt.replace("SVP Opt", "SVP Opt Freq").removesuffix(end) + tail
    sep = "--Link1--\n" if engine == "gaussian" else "INPUT FILE\n"
    parent.write_text(sep.join([combined, sp.replace("0.97", "1.42")]))
    selections = [dict(src, path=parent.name, segment_index=i) for i in [0, 1]]
    saved = call(
        operation="output_summaries",
        output_path=stem + ".json",
        output_stem=stem,
        parameters=dict(sources=selections, optimization_review={engine: opts}),
    )
    reviewed = call(operation="load", path=saved["path"])
    select = reviewed["representative_selections"][engine]
    assert select["outputs"] == [1]
    args = dict(
        operation="conformer_inputs", engine=engine, source_path=saved["path"], output_stem=stem
    )
    params = dict(
        optimization_selection=select, followup_kind="single_point", single_point_model=high
    )
    result = call(**args, parameters=params)
    (job,) = result["candidates"]
    assert set(job["artifacts"]) == {"single_point"} and job["multiplicity"] == 2
    input_path = root / job["artifacts"]["single_point"]["path"]
    content = input_path.read_text()
    assert "MP2" in content and "0 2" in content and "0.9700" in content and "Freq" not in content
    assert not list(root.glob(stem + "-*-frequency.*"))
    source = job["review_sources"]["single_point"]
    path = root / (stem + "-sp.out")
    output = _outputs(engine, job["candidate_id"])[0][2]
    path.write_text(output)
    review = dict(
        operation="output_summaries",
        parameters=dict(
            sources=[dict(source, path=path.name)],
            include_thermal_sources=True,
            followup_review=dict(candidates=[job], max_rmsd_angstrom=0.001),
        ),
    )
    linked = call(**review, output_path=stem + "-returned.json")
    assert linked["followup_status"] == "linked" and "ensemble_templates" not in linked, linked
    reopened = call(operation="load", path=linked["path"])
    assert "ensemble_templates" not in reopened
    pairing = reopened["document"]["followup_review"]
    assert pairing["scope"] == "electronic_energy_only_not_thermochemistry"
    item = pairing["single_point_inventory"][0]
    assert item["rmsd_angstrom"] == pytest.approx(0) and item["energy_hartree"] == -75.2
    call(operation="export_data", path=linked["path"], format="xlsx", output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    head, first, last = book["Followup links"].values
    assert first[head.index("role")] == "optimization" and first[head.index("segment_index")] == 0
    assert (
        last[head.index("role")] == "single_point" and last[head.index("energy_hartree")] == -75.2
    )
    assert last[head.index("degeneracy")] is None
    book.close()
    joint = deepcopy(review)
    policy = joint["parameters"]["followup_review"]
    policy.update(use_optimization_frequencies=True, degeneracies={})
    assert call(**joint)["followup_review"]["reason"] == "explicit_candidate_degeneracies_required"
    policy["degeneracies"] = {job["candidate_id"]: 1}
    joint_log = call(**joint, output_path=stem + "-joint.json")
    opened = call(operation="load", path=joint_log["path"])
    assert opened["document"]["followup_review"]["scope"] == "combined_optimization_frequency"
    cases = opened["ensemble_templates"]
    for key, energy in (("thermal", -74.99), ("corrected", -75.19)):
        case = cases[key]
        settings = case["parameters"]
        settings.update(reference="1atm", target="1atm", temperature_k=298.15)
        settings["species"]["molecule"]["rmsd_angstrom"] = 0.001
        if key == "corrected":
            settings["single_point_model"]["max_rmsd_angstrom"] = 0.001
        table = call(operation="reaction_free_energies", **case)
        assert table["status"] == "complete", table
        (row,) = table["conformers"]
        assert row["candidate_id"] == "a" * 64 and row["segment_index"] == 0
        assert row["g_hartree"] == pytest.approx(energy)
    assert row["single_point"]["candidate_id"] == row["optimized_id"] == job["candidate_id"]
    wrong = deepcopy(cases["corrected"])
    wrong["parameters"]["temperature_k"] = 333.15
    check = call(operation="reaction_free_energies", **wrong)
    assert check["status"] == "blocked"
    assert check["conformers"][0]["reason"] == "temperature_or_reference_pressure_mismatch"
    assert "g_hartree" not in check["ensembles"]["molecule"]
    call(operation="export_data", path=joint_log["path"], format="xlsx", output_path=stem + "-joint.xlsx")
    book = load_workbook(root / (stem + "-joint.xlsx"), read_only=True)
    head, first, last = book["Followup links"].values
    assert first[head.index("scope")] == "combined_optimization_frequency"
    assert first[head.index("source_candidate_id")] == "a" * 64
    assert last[head.index("source_candidate_id")] == job["candidate_id"]
    book.close()
    path.write_text(output.replace("0.97", "1.42"))
    changed = call(operation="reaction_free_energies", **cases["corrected"])
    assert changed["conformers"][0]["reason"] == "single_point_source_revision_mismatch"
    assert call(**joint)["followup_review"]["reason"] == "single_point_geometry_mismatch"
    assert call(**review)["followup_review"]["reason"] == "single_point_geometry_mismatch"
    path.write_text(output)
    request = reviewed["document"]["rows"][0]["optimization"]["followup_request"]
    request["parameters"].update(followup_kind="single_point", single_point_model=high)
    assert call(**request)["candidates"][0]["artifacts"]["single_point"]["reused"]
    request["parameters"]["multiplicity"] = 4
    assert call(**request)["status"] == "blocked"
    parent.write_text(parent.read_text() + "\n")
    assert call(**review)["followup_review"]["reason"] == "optimization_source_revision_mismatch"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_archived_minima_feed_same_irc_composite_profile(analysis, engine):
    from chem_compute_core.molecular_reactions import KJ
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    stem = "archived-profile-" + engine
    thermal = batch(root, engine)["parameters"]
    high = dict(method="MP2", basis="def2-TZVP", environment="gas")
    corrected = deepcopy(thermal)
    corrected["single_point_model"] = dict(high, max_rmsd_angstrom=0.001)
    review = _example(engine, "thermal_sources")
    parent, _, point = review["parameters"]["sources"]
    archives = {}
    for role, x, energy, smiles in [
        ("reactant", "1.08", -112.60, "[CH].[O]"),
        ("product", "1.85", -112.62, "[C].[OH]"),
        ("ts", "1.4", -112.59, None),
    ]:
        tag = role[0] * 64
        if smiles:
            origin = root / (role + ".out")
            text = origin.read_text().replace("def2-SVP", "def2-SVP Opt Freq")
            if engine == "orca":
                text = text.replace(
                    "FINAL SINGLE POINT ENERGY -112.5\nTemperature", "Temperature"
                ).replace(
                    "VIBRATIONAL FREQUENCIES",
                    "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
                    "*** SCF CONVERGED AFTER 5 CYCLES ***\nFINAL SINGLE POINT ENERGY -112.5\n"
                    "OPTIMIZATION RUN DONE\nVIBRATIONAL FREQUENCIES",
                )
            origin.write_text(text)
            review["parameters"]["sources"] = [dict(parent, path=origin.name)]
            ref = call(**review)["rows"][0]["thermal_source"]
            setup = _example(engine, "optimized_inputs")
            setup["output_stem"] = stem + "-" + role
            opts = setup["parameters"]
            opts.pop("spin_tolerance")
            opts.update(smiles=smiles, optimization_source=ref, followup_kind="single_point")
            job = call(**setup)
            assert job["status"] == "complete", job
            (candidate,) = job["candidates"]
            tag = candidate["candidate_id"]
        (_, _, sample), geometry, _ = _outputs(engine, tag)
        if engine == "gaussian":
            frame = geometry.replace("1 8 0 0 0 0", "1 6 0 0 0 0\n 2 8 0 2.8 0 0").replace(
                "2 1 0 0.97", f"3 1 0 {x}"
            )
        else:
            frame = geometry.replace(" O 0 0 0", " C 0 0 0\n O 2.8 0 0").replace("0.97", x)
        sp = root / f"{stem}-{role}.out"
        sp.write_text(
            sample.replace(geometry, frame).replace("-75.2", str(energy)).replace("-75.0", "-112.5")
        )
        if not smiles:
            review["parameters"]["sources"] = [dict(point, path=sp.name)]
            corrected["species"]["ts"]["conformers"][0]["single_point"] = call(**review)["rows"][0][
                "thermal_source"
            ]
            continue
        saved = call(
            operation="output_summaries",
            output_path=stem + "-" + role + ".json",
            parameters=dict(
                sources=[dict(candidate["review_sources"]["single_point"], path=sp.name)],
                include_thermal_sources=True,
                followup_review=dict(
                    candidates=[candidate],
                    degeneracies={tag: 1},
                    max_rmsd_angstrom=0.001,
                    use_optimization_frequencies=True,
                ),
            ),
        )
        assert saved["followup_status"] == "linked", saved
        archives[role] = saved
        for name, model in (("thermal", thermal), ("corrected", corrected)):
            member = saved["ensemble_templates"][name]["parameters"]["species"]["molecule"]
            model["species"][role] = dict(member, rmsd_angstrom=0.001)
    paired = dict(
        cases=[
            dict(id="thermal", engine=engine, parameters=thermal),
            dict(id="corrected", engine=engine, parameters=corrected),
        ],
        compare_single_point=[["thermal", "corrected"]],
        plot_reaction=dict(label="transfer", compare=["thermal", "corrected"]),
    )
    result = call(
        operation="reaction_free_energies", parameters=paired, plot_path=stem + ".plot.json"
    )
    assert all(r["status"] == "complete" for r in result["runs"]), [
        (
            r.get("reason"),
            [(c["species"], c.get("reason")) for c in r.get("conformers", [])],
            r.get("reactions", [{}])[0].get("reason"),
        )
        for r in result["runs"]
    ]
    (delta,) = result["comparisons"]
    assert delta["forward_barrier_shift_kj_mol"]["transfer"] == pytest.approx(0.01 * KJ)
    assert delta["reverse_barrier_shift_kj_mol"]["transfer"] == pytest.approx(0.03 * KJ)
    graph = call(tool="visualization_scientific_plot", operation="load", path=stem + ".plot.json")[
        "document"
    ]
    assert [item["points"][0]["y"] for item in graph["datasets"]] == pytest.approx(
        [0, 0.02 * KJ, -0.01 * KJ, 0, 0.03 * KJ, -0.03 * KJ]
    )
    source = graph["datasets"][3]["source"]
    witness = archives["reactant"]
    assert source["output_identity"][witness["path"]]["sha256"] == witness["sha256"]
    assert source["point_sources"]["left"]["members"][0]["followup_summary"]["use_single_point"]

    call(operation="export_data", document=result, format="xlsx", output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    headings, base, high = book["Cycles"].values
    assert base[headings.index("delta_g_kj_mol")] == pytest.approx(-0.01 * KJ)
    assert high[headings.index("forward_barrier_kj_mol")] == pytest.approx(0.03 * KJ)
    assert high[headings.index("reverse_barrier_kj_mol")] == pytest.approx(0.06 * KJ)
    assert high[headings.index("included_standard_shift_kj_mol")] == pytest.approx(0)
    headings, *rows = book["Conformers"].values
    entry = dict(zip(headings, rows[3], strict=True))
    assert json.loads(entry["followup_summary"])["sha256"] == witness["sha256"]
    assert json.loads(entry["single_point"])["energy_hartree"] == pytest.approx(-112.60)
    book.close()
    bad = deepcopy(corrected)
    bad["species"]["ts"] = dict(bad["species"]["reactant"], role="ts")
    assert (
        call(operation="reaction_free_energies", engine=engine, parameters=bad)["status"]
        == "blocked"
    )
    # One resolved barrier and a balanced two-equivalent equation on
    # the same sheet. Do not double the barrier or fabricate a TS.
    mixed = deepcopy(paired)
    for case in mixed["cases"]:
        case["parameters"]["reactions"].append(
            dict(label="twice", reactants={"reactant": 2}, products={"product": 2})
        )

    def overlay(label, suffix=""):
        mixed["plot_reaction"]["label"] = label
        graph_path = stem + "-mix-" + label + suffix + ".plot.json"
        report = call(operation="reaction_free_energies", parameters=mixed, plot_path=graph_path)
        assert report["plot"]["status"] == "saved", report["comparisons"]
        figure = call(tool="visualization_scientific_plot", operation="load", path=graph_path)[
            "document"
        ]
        return report, figure["datasets"]

    both, steps = overlay("transfer")
    assert len(steps) == 6
    (difference,) = both["comparisons"]
    assert difference["right_minus_left_kj_mol"] == pytest.approx(
        {"transfer": -0.02 * KJ, "twice": -0.04 * KJ}
    )
    assert difference["forward_barrier_shift_kj_mol"] == pytest.approx({"transfer": 0.01 * KJ})
    assert difference["reverse_barrier_shift_kj_mol"] == pytest.approx({"transfer": 0.03 * KJ})
    _, steps = overlay("twice")
    assert [d["points"][0]["y"] for d in steps] == pytest.approx([0, -0.02 * KJ, 0, -0.06 * KJ])
    assert steps[3]["source"]["point_sources"]["left"]["coefficients"] == {"product": 2}
    for case in mixed["cases"]:
        case["parameters"]["reactions"].pop(0)
        del case["parameters"]["species"]["ts"]
    net, steps = overlay("twice", "-net")
    assert len(steps) == 4 and "forward_barrier_shift_kj_mol" not in net["comparisons"][0]
    call(operation="export_data", document=net, format="xlsx", output_path=stem + "-net.xlsx")
    book = load_workbook(root / (stem + "-net.xlsx"), read_only=True)
    h, left, right = book["Cycles"].values
    assert (
        left[h.index("forward_barrier_kj_mol")] is None
        and right[h.index("reverse_barrier_kj_mol")] is None
    )
    assert right[h.index("delta_g_kj_mol")] == pytest.approx(-0.06 * KJ)
    h, *terms = book["Reaction terms"].values
    assert [v[h.index("signed_coefficient")] for v in terms] == [-2, 2, -2, 2]
    book.close()
    # A different receipt with the same underlying logs may be valid on its
    # own but cannot be silently used as the baseline in this comparison.
    newer = root / (stem + "-new.json")
    newer.write_bytes((root / witness["path"]).read_bytes() + b"\n")
    change = deepcopy(paired)
    change["cases"][0]["parameters"]["species"]["reactant"]["followup_summary"].update(
        path=newer.name, expected_sha256=hashlib.sha256(newer.read_bytes()).hexdigest()
    )
    other = call(
        operation="reaction_free_energies", parameters=change, plot_path=stem + "-other.plot.json"
    )
    assert other["comparisons"][0]["reason"] == "single_point_thermal_sources_or_conditions_differ"
    assert other["plot"]["status"] == "blocked"
    # Any modified source invalidates the linked point and its level.
    sp = root / (stem + "-reactant.out")
    sp.write_text(sp.read_text() + "\n")
    stale = call(
        operation="reaction_free_energies", parameters=paired, plot_path=stem + "-stale.plot.json"
    )
    assert stale["runs"][1]["conformers"][0]["reason"] == "single_point_source_revision_mismatch"
    assert (
        stale["plot"]["status"] == "blocked" and not (root / (stem + "-stale.plot.json")).exists()
    )


@pytest.mark.parametrize("engine",["gaussian","orca"])
def test_edited_archive_frame_keeps_printed_state_and_requires_new_review(analysis, engine):
    from ase.io import read

    root, call = analysis
    stem = engine + "-trial"
    source = root / (stem + ".log")
    opt = _outputs(engine, "e" * 64)[0][0]
    if engine == "gaussian":
        opt = opt.replace("Charge = 0 Multiplicity = 2", "Charge = 1 Multiplicity = 3")
    else:
        opt = opt.replace("Charge .... 0", "Charge .... 1").replace("Mult .... 2", "Mult .... 3")
    source.write_text(opt)
    receipt = call(
        operation="import",
        engine=engine,
        source_path=source.name,
        output_path=stem + "-analysis.json",
    )
    view = call(operation="scene", path=receipt["path"])
    args = dict(
        operation="export_data",
        format="xyz",
        parameters=dict(
            frame_index=0, optimization_candidate=dict(smiles="[OH+]", rmsd_angstrom=0.001)
        ),
    )
    unedited = call(**args, path=receipt["path"], output_path=stem + "-original.extxyz")
    assert unedited["frame_origins"][0]["matches_imported_frame"] is True
    view["frames"][0][1][0] = 1.0123456789
    scene = call(operation="save", document=view, path=stem + "-edited.json")
    output = call(**args, path=scene["path"], output_path=stem + ".extxyz")
    (origin,) = output["frame_origins"]
    assert not origin["matches_imported_frame"] and not origin["matches_printed_final"]
    assert origin["state_source"] == "printed_optimization_segment"
    assert (
        origin["optimization_source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    atoms = read(root / output["path"])
    assert atoms.positions[1, 0] == 1.0123456789
    assert atoms.info["charge"] == 1 and atoms.info["multiplicity"] == 3
    assert atoms.info["cc_parent_segment_index"] == 0
    assert atoms.info["cc_state_source"] == "printed_optimization_segment"
    target = "gaussian" if engine == "orca" else "orca"
    plan = dict(output["candidate_preview_template"], engine=target, output_stem=stem)
    preview = call(**plan)
    params = plan["parameters"]
    params.update(review_only=False, selection=preview["selection"])
    if target == "gaussian":
        params.update(route="# HF/def2-SVP Opt", nprocshared=1, memory="512MB")
    else:
        params.update(keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512)
    (job,) = call(**plan)["candidates"]
    text = (root / job["artifact"]["path"]).read_text()
    assert "1 3\n" in text and "1.0123456789" in text
    blocked = stem + "-blocked.extxyz"
    wrong = deepcopy(args)
    wrong["parameters"]["optimization_candidate"]["multiplicity"] = 1
    assert call(**wrong, path=scene["path"], output_path=blocked)["blockers"] == [
        "optimization_electronic_state_mismatch"
    ]
    assert call(**args, path=scene["path"], output_path=stem + ".xyz")["status"] == "blocked"
    assert not (root / (stem + ".xyz")).exists()
    source.write_text(opt + "\n")
    assert call(**args, path=scene["path"], output_path=blocked)["blockers"] == [
        "optimization_source_revision_mismatch"
    ]
    assert not (root / blocked).exists()
    # The graph is not permission to guess the charge or multiplicity.
    unknown = root / (stem + "-unknown.out")
    unknown.write_text("".join(line for line in opt.splitlines(True) if "Multiplicity" not in line))
    data = call(operation="import", engine=engine, source_path=unknown.name)["document"]
    plain = call(operation="export_data", document=data, output_path=stem + "-ordinary.xyz", format="xyz")
    assert "candidate_preview_template" not in plain
    refusal = call(**args, document=data, output_path=blocked)
    assert refusal["blockers"] == [
        "optimization_ambiguous_state_or_layer" if engine == "gaussian" else "optimization_state_missing_or_mixed"
    ]
    assert not (root / blocked).exists()

    # Custom isotopes can be printed in the input echo without a complete
    # mass table. Do not guess the actual mass from an isotope number.
    if engine == "gaussian":
        tagged = opt.replace("Multiplicity = 3", "Multiplicity = 3\n O(Iso=18) 0.0 0.0 0.0")
        masses = " AtmWgt= 17.99916 1.008\n"
    else:
        tagged = opt.replace("Mult .... 3", "Mult .... 3\n O 0.0 0.0 0.0 M=18")
        masses = (" NO LB ZA FRAG MASS X Y Z\n 0 O 8.0000 0 17.99916 0 0 0\n"
                  " 1 H 1.0000 0 1.008 0 0 0\n\n")
    labelled = root / (stem + "-labelled.log")
    labelled.write_text(tagged)
    raw = call(operation="import", engine=engine, source_path=labelled.name)["document"]
    assert call(**args, document=raw, output_path=blocked)["blockers"] == ["printed_isotope_masses_required"]
    assert not (root / blocked).exists()
    labelled.write_text(masses + tagged)
    raw = call(operation="import", engine=engine, source_path=labelled.name)["document"]
    kept = call(**args, document=raw, output_path=stem + "-labelled.extxyz")
    assert read(root / kept["path"]).get_masses().tolist() == [17.99916, 1.008]
    labelled_review = call(**kept["candidate_preview_template"], engine=target)
    assert labelled_review["candidates"][0]["mass_record"]["nondefault_source_indices"] == [0]


def test_absorbance_overlay_reopens_only_selected_uv_roots_without_resampling_experiment(analysis):
    from chem_compute_core.molecular_analysis import EV_NM
    from test_molecular_spectra import GAUSS, ORCA_UV

    root, call = analysis
    stem = "uv-absorbance"
    spectrum = root / (stem + ".csv")
    observed = [(446.0, -0.02), (411.3, 0.2), (394.5, 0.8), (299.0, 0.32)]
    spectrum.write_text("wavelength_nm,absorbance\n" + "".join(f"{x},{y}\n" for x, y in observed))
    digest = hashlib.sha256(spectrum.read_bytes()).hexdigest()
    trace = dict(label="test solution", path=spectrum.name, expected_sha256=digest)
    sources = []
    for engine, body in (("gaussian", GAUSS), ("orca", ORCA_UV)):
        path = root / (stem + "-" + engine + ".out")
        path.write_text(body)
        sources.append(
            dict(
                path=path.name,
                engine=engine,
                method="B3LYP",
                basis="def2-SVP",
                kind="uv_vis",
                fwhm=0.2,
                options=dict(axis="nm", samples=101, normalize=True, bounds=[290, 480]),
            )
        )
    args = dict(
        operation="spectra_batch",
        parameters=dict(sources=sources, detail="compact", experimental_trace=trace),
    )
    saved = call(**args, output_path=stem + ".json", plot_path=stem + ".plot.json")
    assert saved["experimental_trace"]["source"]["sha256"] == digest
    tool = "visualization_scientific_plot"
    live = call(tool=tool, operation="load", path=stem + ".plot.json")["document"]
    assert len(live["datasets"]) == 3
    measured = live["datasets"][-1]
    assert not measured["sticks"] and measured["source"]["source_sha256"] == digest
    assert [(p["x"], p["y"]) for p in measured["points"]] == [(x, y / 0.8) for x, y in observed]
    assert measured["source"]["point_sources"]["2"]["absorbance"] == -0.02
    assert measured["source"]["spectrum_parameters"]["normalization_divisor"] == 0.8
    opened = call(operation="load", path=saved["path"])
    old = opened["document"]
    assert all("points" not in r for r in old["rows"])
    template = opened["uv_template"]
    params = template["parameters"]
    assert params["experimental_trace"] == {"from_archive": True}
    params.update(fwhm=0.17, axis="eV", samples=141, bounds=[2.5, 4.5], cases=[1])
    for src in sources:
        path = root / src["path"]
        path.rename(path.with_suffix(".old"))
    spectrum.write_text("energy_ev,absorbance\n3,0.2\n4,0.1\n")
    receipt = call(
        **template, output_path=stem + "-again.json", plot_path=stem + "-again.plot.json"
    )
    assert receipt["experimental_trace"]["source"]["sha256"] == digest
    plot = call(tool=tool, operation="load", path=stem + "-again.plot.json")["document"]
    model, experiment = plot["datasets"]
    assert model["source"]["spectrum_parameters"]["archive_source"]["case"] == 1
    replay = experiment["source"]["spectrum_parameters"]
    assert replay["reading_origin"] == "archived_readings" and replay["archive_source"]["sha256"] == saved["sha256"]
    figure = call(tool=tool, operation="export", path=stem + "-again.plot.json", output_stem=stem, formats=["svg"])
    assert figure["figure_identity"] == call(tool=tool, operation="validate", document=plot)["figure_identity"]
    assert "test solution" in (root / (stem + ".svg")).read_text()
    assert len(model["points"]) == 141 and len(experiment["points"]) == len(observed)
    for i, (point, (x, y)) in enumerate(zip(experiment["points"], observed, strict=True), 2):
        assert point["point_id"] == str(i) and point["x"] == pytest.approx(EV_NM / x)
        assert point["y"] == pytest.approx(y / 0.8)
    call(operation="export_data", format="xlsx", path=receipt["path"], output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    head, *entries = book["Absorbance"].values
    for row, (x, y) in zip(entries, observed, strict=True):
        item = dict(zip(head, row, strict=True))
        assert (item["observed_x_unit"], item["display_x_unit"]) == ("nm", "eV")
        assert (item["observed_x"], item["absorbance"]) == (x, y)
        assert item["display_x"] == pytest.approx(EV_NM / x) and item[
            "relative_y"
        ] == pytest.approx(y / 0.8)
    head, *lines = book["Sticks"].values
    assert [r[head.index("weight")] for r in lines] == [s["f"] for s in old["rows"][1]["sticks"]]
    book.close()
    bad = stem + "-invalid.plot.json"

    def check(reason, **change):
        result = call(**dict(template, parameters={**params, **change}), plot_path=bad)
        assert result["rows"][0]["status"] == "available"
        assert result["experimental_trace"]["reason"] == reason
        assert result["plot"]["status"] == "blocked" and not (root / bad).exists()

    check("experimental_trace_revision_mismatch", experimental_trace=trace)
    check("absorbance_requires_normalized_uv_curves_on_common_non_density_axis", normalize=False)
    check(
        "absorbance_requires_normalized_uv_curves_on_common_non_density_axis",
        axis="nm",
        bounds=[290, 480],
        wavelength_density=True,
    )
    unpinned = dict(path=spectrum.name, label="different sample")
    other = call(**dict(template, parameters={**params, "experimental_trace": unpinned}))
    assert [p["x"] for p in other["experimental_trace"]["points"]] == [3, 4]
    spectrum.write_text("energy_ev,absorbance\n3,0.2\n3,0.1\n")
    check("absorbance_axis_requires_one_monotonic_scan", experimental_trace=unpinned)
    old["experimental_trace"]["readings"][0]["absorbance"] = 0
    path = root / saved["path"]
    path.write_text(json.dumps(old))
    check(
        "archived_absorbance_reading_mismatch",
        expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _ir_overlay(analysis, name):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    folder = root / name
    folder.mkdir()
    inputs = batch(folder, "gaussian")
    thermal = inputs["parameters"]
    del thermal["species"]["ts"], thermal["reactions"][0]["ts"]
    for species in thermal["species"].values():
        for conf in species["conformers"]:
            path = folder / conf["path"]
            intensities = "0 9 0" if path.name == "second.out" else "5 0 0"
            raw = (
                path.read_text()
                .replace(
                    "Frequencies -- 100 200 300\n",
                    f"Frequencies -- 100 200 300\n IR Inten -- {intensities}\n",
                )
                .replace("Frequencies -- 400\n", "Frequencies -- 400\n IR Inten -- 0\n")
            )
            path.write_text(raw)
            conf["path"] = path.relative_to(root).as_posix()
    table = call(**inputs, output_path=name + ".json")
    measurement = root / (name + ".csv")
    measurement.write_text("wavenumber_cm1,absorbance\n380,0.01\n202,0.4\n101,0.1\n65,0.01\n")
    spec = dict(
        reaction_path=table["path"],
        reaction_sha256=table["sha256"],
        species="reactant",
        kind="ir",
        fwhm=12,
        options=dict(bounds=[50, 450], samples=201),
    )
    args = dict(
        operation="spectra_batch",
        parameters=dict(
            ensemble=spec,
            detail="compact",
            experimental_trace=dict(
                path=measurement.name, label="reference", normalize_after_weighting=True
            ),
        ),
    )
    return args, measurement


def test_absorbance_overlay_ir_normalizes_only_after_population_weighting(analysis):
    root, call = analysis
    args, measurement = _ir_overlay(analysis, "ir-mixture")
    report = call(**args, plot_path="ir-mixture.plot.json")
    plot = call(
        tool="visualization_scientific_plot", operation="load", path="ir-mixture.plot.json"
    )["document"]
    assert plot["x_axis"]["reverse"] and plot["x_axis"]["unit"] == "cm^-1"
    calculated, experiment = plot["datasets"]
    assert [p["x"] for p in experiment["points"]] == [380, 202, 101, 65]
    assert [p["y"] for p in experiment["points"]] == pytest.approx([0.025, 1, 0.25, 0.025])
    (physical,) = report["weighted"]
    assert [m["weight"] for m in physical["members"]] == pytest.approx([0.25, 0.75])
    assert physical["y_unit"] == "(km/mol)/(cm^-1)" and calculated["y_unit"] == "relative"
    intensity = max(p["y"] for p in physical["points"])
    meta = calculated["source"]["spectrum_parameters"]
    assert (
        meta["normalization_stage"] == "after_weighting"
        and meta["normalization_divisor"] == intensity
    )
    assert [p["y"] for p in calculated["points"]] == pytest.approx(
        [p["y"] / intensity for p in physical["points"]]
    )
    assert calculated["points"][25]["y"] == pytest.approx(0.25 * 5 / (0.75 * 9))
    assert calculated["points"][75]["y"] == pytest.approx(1)
    assert [
        p["intensity_km_mol"] for p in calculated["raw_sticks"] if p["intensity_km_mol"]
    ] == pytest.approx([1.25, 6.75])
    call(operation="export_data", format="xlsx", document=report, output_path="ir-mixture.xlsx")
    book = load_workbook(root / "ir-mixture.xlsx", read_only=True)
    head, *records = book["Weighted curves"].values
    assert records[25][head.index("relative_y")] == pytest.approx(0.25 * 5 / (0.75 * 9))
    assert records[75][head.index("y")] == pytest.approx(intensity)
    book.close()
    for header in ("wavenumber_cm1,transmittance", "wavelength_nm,absorbance"):
        measurement.write_text(header + "\n202,0.4\n101,0.1\n")
        blocked = call(**args, plot_path="ir-mismatch.plot.json")
        assert blocked["experimental_trace"]["reason"] == "absorbance_csv_axis_or_ordinate_mismatch"
        assert blocked["weighted"] == report["weighted"] and blocked["plot"]["status"] == "blocked"
    assert not (root / "ir-mismatch.plot.json").exists()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_nmr_manual_calibrations_retain_sample_conditions(analysis, engine):
    root, call = analysis
    stem = "calibration-review-" + engine
    path = root / (stem + ".out")
    gaussian = engine == "gaussian"
    water = " SCRF=(PCM,Solvent=Water)" if gaussian else " CPCM(Water)"
    path.write_text(_nmr_log(engine).replace(" NMR", " NMR" + water))
    spec = dict(
        path=path.name,
        engine=engine,
        segment_index=0,
        kind="nmr",
        method="HF",
        basis="def2-SVP",
        element="H",
        isotope="1H",
        reference_name="synthetic",
        fwhm=0.1,
        options=dict(samples=101),
        environment="Water",
        solvation_model="PCM" if gaussian else "CPCM",
        reference_method="HF",
        reference_basis="def2-SVP",
        reference_ppm=31.2,
    )
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=[spec, dict(spec, reference_ppm=29.5)]),
        plot_path=stem + ".plot.json",
        output_path=stem + ".json",
    )
    path.rename(path.with_suffix(".moved"))
    figure = call(
        tool="visualization_scientific_plot", operation="load", path=saved["plot"]["path"]
    )["document"]
    for i, dataset in enumerate(figure["datasets"]):
        reference = (31.2, 29.5)[i]
        assert f"manual ref shielding {reference} ppm" in dataset["label"]
        evidence = dataset["source"]["spectrum_parameters"]
        assert evidence["case"] == i and evidence["declared_model"]["environment"] == "Water"
        assert water.strip() in evidence["route"]
        assert dataset["sticks"][0]["point_id"] == "1"
        assert dataset["sticks"][0]["x"] == pytest.approx(reference - 25.2)
    call(operation="export_data", format="xlsx", path=saved["path"], output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    header, first, second = book["NMR shielding"].values
    for i, row in enumerate([first, second]):
        assert row[header.index("case")] == i and row[header.index("role")] == "sample"
        assert (
            row[header.index("declared_isotope")] == "1H" and row[header.index("atom_index")] == 1
        )
        assert row[header.index("shielding_ppm")] == 25.2
        assert row[header.index("environment")] == "Water"
    book.close()


@pytest.mark.parametrize("engine,detail", [("gaussian", "compact"), ("orca", "full")])
def test_nmr_archive_exports_paired_chart_and_workbook_without_logs(analysis, engine, detail):
    root, call = analysis
    stem = "paired-nmr-" + engine
    sources, pair = _nmr_fast_panel(root, call, engine, suffix="-archive")
    pair.update(nmr_exchange="fast", confirm_site_order=True)
    saved = call(
        operation="spectra_batch",
        output_path=stem + ".json",
        parameters=dict(sources=sources, weighted=[pair], detail=detail),
    )
    for path in [pair["reaction_path"], *(s["path"] for s in sources)]:
        log = root / path
        log.rename(log.with_suffix(".removed"))
    loaded = call(operation="load", path=saved["path"])
    request = loaded["nmr_export_template"]
    assert request["parameters"] == dict(expected_sha256=saved["sha256"], plot_series="weighted")
    for mode in ("weighted", "sources"):
        request["parameters"]["plot_series"] = mode
        workbook = stem + mode + ".xlsx"
        chart = stem + mode + ".plot.json"
        result = call(**request, output_path=workbook, plot_path=chart)
        assert result["plot"]["status"] == "saved", result
        plot = call(tool="visualization_scientific_plot", operation="load", path=chart)["document"]
        assert plot["figure_id"] == saved["analysis_id"]
        book = load_workbook(root / workbook, read_only=True)
        header, receipt = book["Archive"].values
        assert receipt[header.index("sha256")] == saved["sha256"]
        assert receipt[header.index("selection")] == mode
        header, sample, *_ = book["Spectra"].values
        assert json.loads(sample[header.index("archive_source")]) == result["archive_source"]
        if mode == "weighted":
            (dataset,) = plot["datasets"]
            header, h1, h2 = book["NMR averages"].values
            for peak, line in zip(dataset["sticks"], [h1, h2], strict=True):
                assert int(peak["point_id"]) == line[header.index("atom_index")]
                assert peak["x"] == pytest.approx(line[header.index("chemical_shift_ppm")])
            parameters = dataset["source"]["spectrum_parameters"]
            assert [v["weight"] for v in parameters["members"]] == pytest.approx([0.75, 0.25])
            assert parameters["raw_sticks"][0]["shielding_ppm"] == pytest.approx(27.5)
        else:
            header, *curves = book["Curves"].values
            assert len(plot["datasets"]) == 2
            for i, dataset in enumerate(plot["datasets"]):
                points = [v[header.index("y")] for v in curves if v[header.index("case")] == i]
                assert len(points) == 301
                assert [p["y"] for p in dataset["points"]] == pytest.approx(points)
        for dataset in plot["datasets"]:
            assert (
                dataset["source"]["spectrum_parameters"]["archive_source"]
                == result["archive_source"]
            )
        book.close()
    archive = root / request["path"]
    raw = loaded["document"]
    raw["weighted"][0]["members"][0]["weight"] = 0
    archive.write_text(json.dumps(raw))
    request.update(output_path=stem + "-invalid.xlsx", plot_path=stem + "-invalid.plot.json")
    assert call(**request)["blockers"] == ["archived_nmr_revision_mismatch"]
    request["parameters"]["expected_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert call(**request)["blockers"] == ["archived_nmr_analysis_identity_mismatch"]
    assert (
        not (root / request["output_path"]).exists() and not (root / request["plot_path"]).exists()
    )


def test_orca_relaxed_scan_reuses_evaluated_interior_point_not_optimizer_cycles(analysis):
    from ase.io import read

    root, call = analysis
    path = root / "path.orca.out"

    def cycle(distance, energy):
        return (
            f"CARTESIAN COORDINATES (ANGSTROEM)\n---------------------\nH 0 0 0\nH 0 0 {distance}\n\n"
            f"*** SCF CONVERGED AFTER 5 CYCLES ***\nFINAL SINGLE POINT ENERGY {energy}\n"
        )

    def step(number, distance, energy):
        return (
            f"* RELAXED SURFACE SCAN STEP {number} *\n* Bond (0, 1) : {distance} *\n"
            + cycle(0.58, -2.0)
            + cycle(distance + 0.0001, energy)
            + "THE OPTIMIZATION HAS CONVERGED\n"
        )

    start = (
        "! RHF STO-3G Opt\nTotal Charge Charge .... 0\nMultiplicity Mult .... 1\n"
        "Number of Electrons NEL .... 2\nHartree-Fock type HFTyp .... RHF\n"
    )
    body = start + step(1, 0.65, -1.08) + step(2, 0.74, -1.1) + step(3, 0.83, -1.06)
    complete = body + "****ORCA TERMINATED NORMALLY****\n"
    path.write_text(complete)
    args = dict(
        operation="import", engine="orca", source_path=path.name, parameters=dict(relaxed_scan=True)
    )
    saved = call(**args, output_path="relaxed.json")
    assert "path" in saved, saved
    result = call(operation="trajectory", path=saved["path"])
    assert [f["energy_hartree"] for f in result["frames"]] == [-1.08, -1.1, -1.06]
    assert [f["lowest_sampled"] for f in result["frames"]] == [False, True, False]
    mid = result["frames"][1]
    assert mid["scan_point"] == 2 and mid["frame_index"] == 1
    assert mid["relative_energy_ev"] == pytest.approx(-0.02 * 27.211385)
    target = mid["constraints"][0]
    assert target["value"] == 0.74 and target["measured"] == pytest.approx(0.7401)
    assert target["unit"] == "angstrom" and target["printed_atom_indices"] == [0, 1]
    rebased = call(
        operation="trajectory",
        path=saved["path"],
        parameters=dict(reference_energy_ev=mid["energy_ev"], coordinate=[0, 1]),
    )
    for label, source, offset in (
        ("first_sample", dict(path=saved["path"]), mid["relative_energy_ev"]),
        ("user_ev", dict(document=rebased), 0),
    ):
        output = label + ".xlsx"
        call(operation="export_data", format="xlsx", output_path=output, **source)
        book = load_workbook(root / output, read_only=True)
        header, origin_row = book["Scan source"].values
        assert origin_row[header.index("sha256")] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert origin_row[header.index("reference_origin")] == label
        header, _, point, _ = book["Scan points"].values
        assert (
            point[header.index("frame_index")] == 1
            and point[header.index("energy_hartree")] == -1.1
        )
        assert point[header.index("relative_energy_ev")] == pytest.approx(offset)
        header, _, measured, _ = book["Scan constraints"].values
        assert measured[header.index("target")] == 0.74 and measured[
            header.index("measured")
        ] == pytest.approx(0.7401)
        header, *xyz = book["Scan structures"].values
        assert xyz[3][:4] == (2, 1, 1, 1) and xyz[3][-1] == pytest.approx(0.7401)
        book.close()
    follow = dict(
        operation="export_data",
        format="xyz",
        parameters=dict(
            frame_index=1, optimization_candidate=dict(smiles="[H][H]", rmsd_angstrom=0.001)
        ),
    )
    chosen = call(**follow, path=saved["path"], output_path="mid.extxyz")
    assert "candidate_preview_template" in chosen, chosen
    (origin,) = chosen["frame_origins"]
    assert origin["scan_sample"]["energy_hartree"] == -1.1
    assert origin["scan_sample"]["constraints"] == mid["constraints"]
    atoms = read(root / chosen["path"])
    assert (
        atoms.info["cc_parent_scan_point"] == 2 and atoms.info["cc_parent_energy_hartree"] == -1.1
    )
    assert atoms.get_distance(0, 1) == pytest.approx(0.7401)
    plan = dict(chosen["candidate_preview_template"], engine="orca", output_stem="new")
    preview = call(**plan)
    assert "selection" in preview, preview
    plan["parameters"].update(
        selection=preview["selection"],
        review_only=False,
        keywords="HF STO-3G Opt",
        nprocs=1,
        maxcore_mb=512,
    )
    (job,) = call(**plan)["candidates"]
    deck = (root / job["artifact"]["path"]).read_text()
    assert "0 1\n" in deck and "0.7401" in deck and "Scan" not in deck
    scene = call(operation="scene", path=saved["path"])
    scene["frames"][1][1][2] = 0.79
    assert call(**follow, document=scene, output_path="edited.extxyz")["blockers"] == [
        "edited_frame_cannot_retain_scan_energy"
    ]
    for damaged in (
        body,
        complete.replace("STEP 2", "STEP 4"),
        complete.replace(cycle(0.7401, -1.1), "FINAL SINGLE POINT ENERGY -1.10\n"),
        complete.replace("Bond (0, 1) : 0.74", "Bond (0, 1) : ****"),
    ):
        assert damaged != complete
        path.write_text(damaged)
        assert call(**args)["status"] == "blocked"
    assert call(**follow, path=saved["path"], output_path="stale.extxyz")["blockers"] == [
        "optimization_source_revision_mismatch"
    ]
    assert not (root / "stale.extxyz").exists()
    path.write_text(complete + body)
    assert call(**args)["status"] == "blocked"
    prior = call(**args, segment_index=0)["document"]
    assert prior["source"]["segment_index"] == 0 and prior["source"]["segment_count"] == 2
    assert prior["source"]["normal_termination"] and prior["data"]["lowest_sampled_points"] == [2]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
@pytest.mark.parametrize("explicit_first", [False, True])
def test_import_last_selector_reuses_exact_segment_without_stale_metadata(
    analysis, engine, explicit_first
):
    import os

    root, call = analysis
    path = root / f"two-{engine}-{explicit_first}.log"
    first = _outputs(engine, "a" * 64)[0][0]
    last = first.replace("0.97", "0.98")
    sep = "--Link1--\n" if engine == "gaussian" else ""
    padding = (" " + " 0.0000000" * 10 + "\n") * (11000 if explicit_first else 1)
    path.write_text(padding + first + sep + last)
    try:
        args = dict(operation="import", engine=engine, source_path=path.name)
        default, explicit = {}, dict(segment_index=1)
        a, b = (explicit, default) if explicit_first else (default, explicit)
        initial = call(**args, **a)
        assert initial["parser_reused"] is False, initial
        target = call(**args, **b)
        assert target["parser_reused"] is True
        one, two = (v["document"] for v in (initial, target))
        assert one["data"] == two["data"]
        if engine == "orca":
            assert one["source"]["selection"] == ("explicit" if explicit_first else "last_job_only")
            assert one["analysis_id"] != two["analysis_id"]
        else:
            assert one == two
        prior = call(**args, segment_index=0)
        assert not prior["parser_reused"], prior
        assert prior["document"]["source"]["segment_index"] == 0
        assert prior["document"]["data"]["atomcoords"] != one["data"]["atomcoords"]
        # Compare alias reuse to the actual, independently parsed target.
        independent = call(**args, **b)
        assert not independent["parser_reused"] and independent["document"] == two
        before = path.stat()
        with path.open("r+b") as stream:
            stream.seek(-len(last), 2)
            stream.write(last.replace("0.98", "0.99").encode())
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        current = call(**args, **a)
        assert not current["parser_reused"]
        assert (
            current["document"]["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert current["document"]["data"]["atomcoords"] != one["data"]["atomcoords"]
    finally:
        path.unlink()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_selected_step_limit_and_unbound_scheduler_notices_are_distinct(analysis, engine):
    root, call = analysis
    path = root / f"limits-{engine}.out"
    src = dict(_example(engine, "thermal_sources")["parameters"]["sources"][0], path=path.name)
    opt = _outputs(engine, "e" * 64)[0][0]
    if engine == "orca":
        sep = "INPUT FILE\n"
        pre = opt.split("THE OPTIMIZATION HAS")[0] + "FINAL SINGLE POINT ENERGY -75.0\n"
        marker = "MAXIMUM NUMBER OF OPTIMIZATION CYCLES REACHED"
        limit = f"*** {marker} ***\n****ORCA TERMINATED NORMALLY****\n"
        electronic = "SCF DID NOT CONVERGE\nORCA finished by error termination in SCF\n"
    else:
        sep = "--Link1--\n"
        pre = opt.split("Optimization completed")[0]
        marker = "Number of steps exceeded"
        limit = f" Optimization stopped.\n    -- {marker}, NStep= 10\n Error termination via Lnk1e in l9999.exe\n"
        electronic = (
            "Convergence failure -- run terminated.\nError termination via Lnk1e in l502.exe\n"
        )

    def review(*sources):
        return call(
            operation="output_summaries", parameters=dict(sources=list(sources), detail="compact")
        )

    path.write_text(sep.join([opt, pre + limit, pre + electronic]))
    pending, prior, scf = review(dict(src, segment_index=1), dict(src, segment_index=0), src)[
        "rows"
    ]
    assert pending["status"] == "blocked" and "energy_hartree" not in pending
    assert prior["status"] == "available" and "failure_evidence" not in prior
    assert [v["code"] for v in scf["failure_evidence"]["symptoms"]] == ["scf_convergence"]
    reason = pending["failure_evidence"]
    assert reason["segment"] == 1 and reason["historical"]
    assert reason["termination"] == ("normal" if engine == "orca" else "error")
    issue = reason["symptoms"][-1]
    assert issue["code"] == "optimization_step_limit"
    assert marker in path.read_text().splitlines()[issue["line"] - 1]
    assert path.read_bytes()[issue["start_byte"] :].startswith(marker.encode())
    wall = "slurmstepd: error: *** JOB 123 ON host CANCELLED AT 2026-01-01T12:00:01 DUE TO TIME LIMIT ***"
    oom = "slurmstepd: error: Detected 1 oom_kill event in StepId=124.batch. Some of the step tasks have been OOM Killed."
    path.write_text(
        opt
        + sep
        + pre
        + "SCF has not yet converged\n"
        + oom.replace("Detected 1", "Detected 0")
        + "\n"
        + wall
    )
    assert "failure_evidence" not in review(src)["rows"][0]
    with path.open("a") as stream:
        stream.write("\n" + wall + "\n" + oom + "\n")
    report = review(src)
    current = report["rows"][0]
    assert current["reason"] == "normal_termination_pending"
    item = current["failure_evidence"]
    assert item["termination"] == "unconfirmed" and not item["symptoms"]
    notices = item["scheduler_notices"]
    assert [(v["job_or_step"], v["code"]) for v in notices] == [
        ("123", "time_limit"),
        ("124.batch", "oom_kill"),
    ]
    for v in notices:
        assert v["task_binding"] == "unverified_log_text"
        assert path.read_text().splitlines()[v["line"] - 1].startswith("slurmstepd:")
    filename = engine + "-limits.xlsx"
    call(operation="export_data", document=report, format="xlsx", output_path=filename)
    book = load_workbook(root / filename, read_only=True)
    header, timeout, memory = book["Scheduler notices"].values
    assert (
        timeout[header.index("line")] == notices[0]["line"]
        and memory[header.index("job_or_step")] == "124.batch"
    )
    book.close()
    path.write_text(opt + wall + "\n")
    row = review(src)["rows"][0]
    assert row["status"] == "available" and "failure_evidence" not in row


def test_vibration_archive_replays_weighted_ir_and_measured_trace_after_move(analysis):
    root, call = analysis
    args, measurement = _ir_overlay(analysis, "ir-travel")
    saved = call(**args, output_path="original-ir.json", plot_path="original-ir.plot.json")
    tool = "visualization_scientific_plot"
    old = call(tool=tool, operation="load", path="original-ir.plot.json")["document"]
    (root / "ir-travel").rename(root / "former-project")
    (root / "ir-travel.json").unlink()
    measurement.write_text("wavenumber_cm1,absorbance\n400,0\n50,1\n")
    moved = root / "new-project"
    moved.mkdir()
    archive = moved / "renamed.json"
    (root / saved["path"]).rename(archive)
    loaded = call(operation="load", path="new-project/renamed.json")
    request = loaded["vibration_export_template"]
    assert request["parameters"] == dict(plot_series="weighted", expected_sha256=saved["sha256"])
    assert "points" not in loaded["document"]["rows"][0]
    result = call(**request, output_path="new-ir.xlsx", plot_path="new-ir.plot.json")
    assert result["plot"]["status"] == "saved", result
    plot = call(tool=tool, operation="load", path="new-ir.plot.json")["document"]
    assert plot["figure_id"] == old["figure_id"]
    for actual, before in zip(plot["datasets"], old["datasets"], strict=True):
        assert actual["points"] == before["points"]
        meta = actual["source"]["spectrum_parameters"]
        assert meta["archive_source"] == result["archive_source"]
        assert meta["archive_source"]["path"] == "new-project/renamed.json"
    book = load_workbook(root / "new-ir.xlsx", read_only=True)
    header, receipt = book["Archive"].values
    assert receipt[header.index("sha256")] == saved["sha256"]
    header, experimental = book["Experimental source"].values
    assert experimental[header.index("reading_origin")] == "archived_readings"
    header, *records = book["Absorbance"].values
    assert [r[header.index("absorbance")] for r in records] == [0.01, 0.4, 0.1, 0.01]
    assert len(list(book["Curves"].values)) == 403
    book.close()
    changed = loaded["document"]
    changed["experimental_trace"]["readings"][0]["absorbance"] = 0.8
    archive.write_text(json.dumps(changed))
    request.update(output_path="bad-ir.xlsx", plot_path="bad-ir.plot.json")
    assert call(**request)["blockers"] == ["archived_vibration_revision_mismatch"]
    request["parameters"]["expected_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert call(**request)["blockers"] == ["archived_vibration_analysis_identity_mismatch"]
    assert not (root / "bad-ir.xlsx").exists() and not (root / "bad-ir.plot.json").exists()


@pytest.mark.parametrize("detail", ["full", "compact"])
def test_vibration_archive_orca_raman_rebuilds_without_reindexing(analysis, detail):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    folder = root / ("raman-travel-" + detail)
    folder.mkdir()
    batch(folder, "orca")
    path = folder / "reactant.out"
    lines = "RAMAN SPECTRUM\nMode freq (cm**-1) Activity Depolarization\n"
    lines += "5: 100.00 3.0 0.5\n6: 200.00 2.0 0.5\n8: 400.00 1.0 0.5\n"
    path.write_text(path.read_text().replace("NORMAL MODES\n", "NORMAL MODES\n" + lines + "\n"))
    options = dict(
        temperature_k=300,
        laser_wavelength_nm=532,
        activity_convention="static",
        samples=101,
        scale_factor=0.95,
    )
    source = dict(
        engine="orca",
        method="HF",
        basis="def2-SVP",
        path=path.relative_to(root).as_posix(),
        kind="raman",
        fwhm=15,
        options=options,
    )
    name = folder.name
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=[source], detail=detail),
        output_path=name + ".json",
        plot_path=name + ".plot.json",
    )
    path.unlink()
    loaded = call(operation="load", path=saved["path"])
    request = loaded["vibration_export_template"]
    assert request["parameters"]["plot_series"] == "sources"
    result = call(**request, output_path=name + ".xlsx", plot_path=name + ".copy.plot.json")
    assert result["plot"]["status"] == "saved", result
    tool = "visualization_scientific_plot"
    old, new = [
        call(tool=tool, operation="load", path=r["plot"]["path"])["document"]["datasets"][0]
        for r in (saved, result)
    ]
    assert new["points"] == old["points"] and new["source"]["data_status"] == "partial"
    sticks = new["source"]["spectrum_parameters"]["raw_sticks"]
    assert [line["mode_index"] for line in sticks] == [5, 6, 8]
    assert [line["activity_angstrom4_dalton"] for line in sticks] == [3, 2, 1]


def test_single_export_pins_moved_archive_not_same_name_replacement(analysis):
    root, call = analysis
    args, _ = _ir_overlay(analysis, "ir-revisions")
    first = call(**args, output_path="ir-results.json")
    args["parameters"]["ensemble"]["fwhm"] = 25
    second = call(**args, output_path="ir-results.json", base_sha256=first["sha256"])
    assert second["analysis_id"] != first["analysis_id"]
    source = dict(path=first["path"], parameters=dict(expected_sha256=first["sha256"]))
    target = dict(operation="export_data", output_path="exported-ir.xlsx", format="xlsx")
    for request in (dict(operation="load"), target):
        assert call(**request, **source)["blockers"] == ["analysis_archive_revision_mismatch"]
    assert not (root / target["output_path"]).exists()
    latest = call(operation="load", path=second["path"])
    assert latest["sha256"] == second["sha256"]
    source["parameters"]["expected_sha256"] = second["sha256"]
    assert call(**target, **source, document=latest["document"])["blockers"] == [
        "pinned_analysis_requires_single_saved_path"
    ]
    assert call(operation="load", **source) == latest
    receipt = call(**target, **source)
    assert receipt["archive_source"] == {
        key: second[key] for key in ("path", "sha256", "analysis_id")
    }
    book = load_workbook(root / target["output_path"], read_only=True)
    header, row, *_ = book["Spectra"].values
    assert json.loads(row[header.index("request")])["fwhm"] == 25
    book.close()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_ready_optimization_review_parses_once_and_rechecks_replacement(
    tmp_path, monkeypatch, engine
):
    from chem_compute_campaign.project_analysis import build_analysis_readers
    from chem_compute_ops.project_analysis import ProjectAnalysisService
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore

    root = tmp_path / "project"
    root.mkdir()
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    application = ProjectApplication(str(root))
    files = ProjectFileStore(root, evidence, durable_store=application.durable_store)
    version, reader = build_analysis_readers()[engine]
    reviews = []

    def instrument(path, raw, **options):
        if options.get("irc_role") == "optimization":
            reviews.append((path, hashlib.sha256(raw).hexdigest(), "irc_prepare" in options))
        return reader(path, raw, **options)

    service = ProjectAnalysisService(files, readers={engine: (version, instrument)})
    text = _outputs(engine, "7" * 64)[0][0]
    settings = _example(engine, "optimized_inputs")["parameters"]
    settings.pop("optimization_source")
    settings.update(charge=0, multiplicity=2)
    source = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    files_to_review = []
    for name, distance in (("a", "0.97"), ("b", "0.98")):
        folder = root / name
        folder.mkdir()
        path = folder / "same.out"
        path.write_text(text.replace("0.97", distance))
        files_to_review.append(
            dict(
                source,
                path=f"{name}/same.out",
                expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    args = dict(
        operation="output_summaries",
        output_stem="review",
        parameters=dict(
            sources=files_to_review,
            detail="compact",
            optimization_review={engine: settings},
        ),
    )
    first = service.execute(args)["result"]
    assert first["optimization_counts"] == {"ready": 2, "blocked": 0}
    assert reviews == [(s["path"], s["expected_sha256"], True) for s in files_to_review]
    assert len({row["optimization"]["candidate_id"] for row in first["rows"]}) == 2
    reviews.clear()
    path.write_text(text.replace("0.97", "0.99"))
    accepted, stale = service.execute(args)["result"]["rows"]
    assert accepted["optimization"] == first["rows"][0]["optimization"]
    assert stale["reason"] == "reviewed_source_revision_mismatch"
    assert "followup_request" not in stale["optimization"]
    assert reviews == [("a/same.out", files_to_review[0]["expected_sha256"], True)]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_minimum_upgrade_does_not_promote_wrong_or_imaginary_frequency(analysis, engine):
    root, call = analysis
    stem = engine + "-minimum-review"
    planned, sources, policy = _partial_panel(root, call, engine, suffix="-minimum-review-source")
    low, high, _ = _frequency_plan(call, engine, planned, stem)
    log = root / sources[0]["path"]
    original = log.read_text()
    review = dict(policy, candidates=low)

    def check(options, **extra):
        return call(
            operation="output_summaries",
            parameters=dict(
                sources=sources[2::-2],
                detail="compact",
                include_thermal_sources=True,
                followup_review=options,
            ),
            **extra,
        )

    if engine == "orca":
        log.write_text(
            original.replace(
                "Temperature ... 298.15 K",
                "THERMOCHEMISTRY AT 400.0K\nTemperature ... 400.0 K\nPressure ... 1.00 atm\n"
                "Final Gibbs free energy ... -74.96 Eh\nTHERMOCHEMISTRY AT 298.15K\nTemperature ... 298.15 K",
            )
        )
        multi = check(review)
        assert multi["followup_review"]["status"] == "linked", multi["followup_review"]
        assert multi["rows"][1]["evidence"]["thermochemistry"]["printed_temperatures_k"] == [
            400,
            298.15,
        ]
    for source, other, reason in (
        ("0.97", "1.30", "optimization_frequency_geometry_mismatch"),
        ("def2-SVP", "def2-TZVP", "method_or_basis_not_confirmed"),
        (
            "def2-SVP",
            "def2-SVP " + ("SCRF=(SMD,Solvent=Water)" if engine == "gaussian" else "CPCM(Water)"),
            "unexpected_solvation",
        ),
        ("3500.00", "-350.00", "followup_minimum_frequency_evidence_invalid"),
    ):
        log.write_text(original.replace(source, other))
        summary = check(review)
        assert summary["source_counts"] == {"available": 2, "blocked": 0}
        assert summary["followup_review"] == {"status": "blocked", "reason": reason}
    other_log = root / sources[2]["path"]
    old = other_log.read_text()
    other_log.write_text(old.replace("3500.00", "-140.00"))
    rejected = check(dict(review, single_point_completion=high), output_path=stem + "-invalid.json")
    assert rejected["followup_status"] == "blocked" and "single_point_selection" not in rejected
    other_log.write_text(old)
    saved = check(dict(review, single_point_completion=high), output_path=stem + ".json")
    assert saved["followup_status"] == "partial" and "ensemble_templates" not in saved
    reopened = call(operation="load", path=saved["path"])
    selection = reopened["single_point_selection"]
    assert selection["frequency_outputs"] == [1]
    links = reopened["document"]["followup_review"]
    bad, good = links["single_point_inventory"]
    assert bad["status"] == "frequency_rejected" and bad["imaginary_cm1"] == [-350.0]
    assert bad["frequency_output"] == 2 and good["status"] == "missing"
    call(operation="export_data", path=saved["path"], format="xlsx", output_path=stem + ".xlsx")
    book = load_workbook(root / (stem + ".xlsx"), read_only=True)
    header, slot, _ = book["Single point inventory"].values
    assert slot[header.index("status")] == "frequency_rejected"
    assert json.loads(slot[header.index("imaginary_cm1")]) == [-350]
    book.close()

    def generate(sel):
        return call(
            operation="conformer_inputs",
            engine=engine,
            source_path=saved["path"],
            output_stem=stem + "-sp",
            parameters=dict(single_point_selection=sel),
        )

    assert generate(dict(selection, frequency_outputs=[2]))["status"] == "blocked"
    prepared = generate(selection)
    (item,) = prepared["candidates"]
    assert item["candidate_id"] == planned[1]["candidate_id"]
    assert (
        item["artifacts"]["single_point"]["sha256"]
        == planned[1]["artifacts"]["single_point"]["sha256"]
    )
    resume = prepared["resume_template"]
    (retained,) = resume["parameters"]["sources"]
    assert retained["path"] == sources[2]["path"]
    log.write_text(original)
    resume["parameters"]["sources"].extend([sources[0], sources[1], sources[3]])
    done = call(**resume, output_path=stem + "-ready.json")
    assert done["followup_status"] == "linked" and "corrected" in done["ensemble_templates"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
@pytest.mark.parametrize("water", [False,True])
def test_frequency_maps_compose_from_deck_then_reopen_for_sp(analysis, engine, water):
    root, call = analysis
    stem = engine + ("-asymmetric-water" if water else "-three-orders")
    spec = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    options.update(smiles="O" if water else "OF", charge=0, multiplicity=1)

    def output(text, order):
        text = _hof_output(engine, text, order)
        if water:
            text = text.replace("9 0 1.43 0 0", "1 0 1.02 0 0").replace("F 1.43 0 0", "H 1.02 0 0")
        return text

    parent = root / (stem + "-parent.out")
    parent.write_text(output(_outputs(engine, "a" * 64)[0][0], [2, 0, 1]))
    report = call(
        operation="output_summaries",
        output_stem=stem,
        parameters=dict(
            sources=[dict(spec, path=parent.name, atom_map=[1, 2, 0], include_evidence=True)],
            optimization_review={engine: options},
        ),
    )
    (item,) = call(**report["rows"][0]["optimization"]["followup_request"])["candidates"]
    tag = item["candidate_id"]
    _, freq, sp = _outputs(engine, tag)[0]
    freq = freq.replace("Frequencies -- 3500.00", "Frequencies -- 870.00 1250.00 3500.00").replace(
        "5: 3500.00 cm**-1",
        "5: 0.00 cm**-1\n6: 870.00 cm**-1\n7: 1250.00 cm**-1\n8: 3500.00 cm**-1",
    )
    spfile = root / (stem + "-sp.out")
    spfile.write_text(output(sp, [2, 0, 1]))
    logfile = root / (stem + "-freq.out")
    logfile.write_text(output(freq, [0, 2, 1] if water else [1, 2, 0]))
    # Deck sites index each file independently. The two H have unequal distances.
    freq_map = [0, 2, 1] if water else [2, 0, 1]
    parent_in_freq_order = [1, 0, 2] if water else [2, 0, 1]
    source = dict(item["review_sources"]["frequency"], path=logfile.name)
    point = dict(item["review_sources"]["single_point"], path=spfile.name, atom_map=[1, 2, 0])
    policy = dict(candidates=[item], degeneracies={tag: 1}, max_rmsd_angstrom=0.001)

    def review(sources, plan=policy, **save):
        return call(
            operation="output_summaries",
            parameters=dict(sources=sources, include_thermal_sources=True, followup_review=plan),
            **save,
        )

    missing = review([source, point])["followup_review"]
    assert missing["reason"] == (
        "optimization_frequency_geometry_mismatch"
        if water
        else "optimization_frequency_atoms_or_geometry_invalid"
    )
    source["atom_map"] = freq_map
    result = review([source, point])["followup_review"]
    assert result["status"] == "linked", result
    (member,) = result["conformers"]
    assert member["optimization"]["atom_map"] == parent_in_freq_order
    assert member["atom_map"] == freq_map and member["single_point"]["atom_map"] == [1, 2, 0]
    low, high, settings = _frequency_plan(call, engine, [item], stem + "-low")
    saved = review([source], dict(policy, candidates=low), output_path=stem + ".json")
    upgrade = call(operation="load", path=saved["path"])["single_point_template"]
    upgrade["parameters"]["followup_review"].update(
        single_point_completion=high,
        max_rmsd_angstrom=0.001,
        resources={
            k: v
            for k, v in settings.items()
            if k in ("memory", "nprocshared", "nprocs", "maxcore_mb")
        },
    )
    partial = call(**upgrade, output_path=stem + "-partial.json")
    prepared = call(
        operation="conformer_inputs",
        engine=engine,
        source_path=partial["path"],
        output_stem=stem + "-new",
        parameters=dict(single_point_selection=partial["single_point_selection"]),
    )
    (job,) = prepared["candidates"]
    assert job["artifacts"]["single_point"]["sha256"] == item["artifacts"]["single_point"]["sha256"]
    resume = prepared["resume_template"]
    resume["parameters"]["sources"].append(point)
    linked = call(**resume, output_path=stem + "-linked.json")
    corrected = linked["ensemble_templates"]["corrected"]
    params = corrected["parameters"]
    params.update(temperature_k=298.15, reference="1atm", target="1atm")
    params["species"]["molecule"]["rmsd_angstrom"] = 0.001
    params["single_point_model"]["max_rmsd_angstrom"] = 0.001
    table = call(operation="reaction_free_energies", **corrected)
    (row,) = table["conformers"]
    assert row["status"] == "used", row
    assert row["g_hartree"] == pytest.approx(-75.19)
    assert row["atom_map"] == freq_map and row["optimization"]["atom_map"] == parent_in_freq_order


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_one_verified_irc_supports_both_equations_and_reopened_reverse_levels(analysis, engine):
    from chem_compute_core.molecular_reactions import KJ
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    batch(root, engine)
    request = _example(engine, "irc_barrier")
    request["output_stem"] = engine + "-reverse"
    settings = request["parameters"]["prepare"]
    # Common order O,H,C -> printed C,O,H. Keep physical branch names independent of the equation.
    settings["parent_atom_map"] = [1, 2, 0]
    settings["irc"].update(
        atomnos=[8, 1, 6], expected_bonds={"reactant": [[1, 2]], "product": [[0, 1]]}
    )
    for item in (*settings["paths"].values(), *settings["minima"].values()):
        item["atom_map"] = [1, 2, 0]
    if engine == "orca":
        for direction, before, after in (("forward", "1.85", "1.08"), ("reverse", "1.08", "1.85")):
            path = root / (direction + ".out")
            path.write_text(path.read_text().replace(before, after))
        settings["irc"]["expected_assignment"] = {"forward": "reactant", "reverse": "product"}
    done = call(**request)
    assert done["status"] == "endpoints_matched" and not done["scientifically_qualified"]
    assignment = done["endpoint_check"]["assignment"]
    reaction = done["reaction_request"]
    p = reaction["parameters"]
    p["reactions"].append(
        dict(label="back", reactants={"product": 1}, products={"reactant": 1}, ts="ts")
    )
    p["plot_reaction"] = dict(label="back")
    chart = engine + "-back.plot.json"
    report = call(**reaction, plot_path=chart)
    outward, back = report["reactions"]
    assert report["status"] == "complete" and report["plot"]["status"] == "saved", back
    assert back["delta_g_kj_mol"] == pytest.approx(-outward["delta_g_kj_mol"])
    assert back["forward_barrier_kj_mol"] == pytest.approx(outward["reverse_barrier_kj_mol"])
    assert back["reverse_barrier_kj_mol"] == pytest.approx(outward["forward_barrier_kj_mol"])
    (binding,) = back["irc_sides"]
    assert binding["reactants"] == outward["irc_sides"][0]["products"]
    assert binding["products"] == outward["irc_sides"][0]["reactants"]
    for side, role in (("reactants", "product"), ("products", "reactant")):
        assert (
            binding[side]["species"]
            == binding[side]["role"]
            == assignment[binding[side]["direction"]]
            == role
        )
    assert report["conformers"][-1]["irc"]["assignment"] == assignment
    doc = call(tool="visualization_scientific_plot", operation="load", path=chart)["document"]
    assert doc["y_axis"]["unit"] == "kJ/mol" and "back" in doc["title"]
    for data, energy, species in zip(
        doc["datasets"], (0, 0.03 * KJ, 0.01 * KJ), ("product", "ts", "reactant"), strict=True
    ):
        assert data["points"][0]["y"] == pytest.approx(energy)
        assert f"{energy:+.2f}" in data["label"]
        point = data["source"]["point_sources"]["left"]
        assert point["reaction"]["irc_sides"] == [binding]
        (member,) = point["members"]
        assert (
            member["species"] == species
            and member["atom_map"] == [1, 2, 0]
            and member["state"] == [0, 2]
        )
    workbook = engine + "-back.xlsx"
    call(operation="export_data", document=report, format="xlsx", output_path=workbook)
    book = load_workbook(root / workbook, read_only=True)
    keys, _, values = book["Reactions"].values
    book.close()
    exported = dict(zip(keys, values, strict=True))
    assert json.loads(exported["irc_sides"]) == [binding]
    for field in ("delta_g_kj_mol", "forward_barrier_kj_mol", "reverse_barrier_kj_mol"):
        assert exported[field] == pytest.approx(back[field])

    # The same atoms and route from a different minimum cannot complete either equation.
    p["species"]["reactant"]["conformers"][0] = dict(
        path="second.out", degeneracy=1, atom_map=[1, 2, 0]
    )
    rejected = call(**reaction, plot_path=engine + "-wrong.plot.json")
    assert rejected["plot"]["status"] == "blocked"
    for row in rejected["reactions"]:
        assert row["reason"] == "irc_endpoint_outside_reaction:reactant"
        assert "forward_barrier_kj_mol" not in row and "irc_sides" not in row


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_stationary_xyz_recovers_printed_frequency_and_parent_optimization_indices(
    analysis, engine
):
    from ase.io import read
    from packages.chem_compute_ops.tests.test_molecular_reactions import (
        batch,
        separate_product_frequency,
    )

    root, call = analysis
    parent = separate_product_frequency(root, engine, batch(root, engine))
    # Printed optimization H,C,O -> printed frequency C,O,H -> shared IRC order O,H,C.
    before, after = (
        (" C 0 0 0\n O 2.8 0 0\n H 1.85 0 0", " H 1.85 0 0\n C 0 0 0\n O 2.8 0 0")
        if engine == "orca"
        else (
            " 1 6 0 0 0 0\n 2 8 0 2.8 0 0\n 3 1 0 1.85 0 0",
            " 1 1 0 1.85 0 0\n 2 6 0 0 0 0\n 3 8 0 2.8 0 0",
        )
    )
    assert before in parent.read_text()
    parent.write_text(parent.read_text().replace(before, after))
    request = _example(engine, "irc_barrier")
    request["output_stem"] = engine + "-indexed"
    settings = request["parameters"]["prepare"]
    settings["parent_atom_map"] = [1, 2, 0]
    settings["irc"].update(
        atomnos=[8, 1, 6], expected_bonds={"reactant": [[1, 2]], "product": [[0, 1]]}
    )
    for item in (*settings["paths"].values(), *settings["minima"].values()):
        item["atom_map"] = [1, 2, 0]
    product = settings["minima"]["product"]
    product["optimization"] = dict(path=parent.name, max_rmsd_angstrom=0.001, atom_map=[1, 2, 0])
    done = call(**request)
    assert done["status"] == "endpoints_matched", done["directions"]
    assert call(**done["reaction_request"])["status"] == "complete"
    for role, item in done["structures"].items():
        atoms = read(root / item["path"])
        assert atoms.numbers.tolist() == [8, 1, 6]
        assert atoms.arrays["source_index"].tolist() == [1, 2, 0]
        if role == "product":
            assert atoms.positions[:, 0] == pytest.approx([2.8, 1.85, 0.0])
            assert atoms.arrays["optimization_index"].tolist() == [2, 0, 1]
            assert (
                atoms.info["optimization_sha256"]
                == "sha256:" + hashlib.sha256(parent.read_bytes()).hexdigest()
            )
            assert atoms.info["optimization_segment_index"] == 0
        else:
            assert "optimization_index" not in atoms.arrays
    product["optimization"]["atom_map"] = [2, 0, 1]
    bad = call(**request)
    assert "reaction_request" not in bad and "structures" not in bad


def _solvent_tasks(root, call, engine, *, swap_sites=False):
    gaussian = engine == "gaussian"
    model = "PCM" if gaussian else "CPCM"
    jobs = {}
    for medium, sigma in (("Water", "25.2"), ("Ethanol", "24.2")):
        task = f"{engine}-nmr-{medium}" if not swap_sites else f"{engine}-reordered-nmr-{medium}"
        jobs[task] = task + ".out"
        route = f" SCRF=(PCM,Solvent={medium})" if gaussian else f" CPCM({medium})"
        log = _nmr_log(engine).replace(" NMR", " NMR" + route).replace("25.2", sigma)
        if swap_sites:
            swapped = medium == "Ethanol"
            log = _hof_output(engine, log, [0, 2, 1] if swapped else [0, 1, 2])
            log = log.replace("9 0 1.43", "1 0 0.96").replace("F 1.43", "H 0.96")
            first, second = ("23.1", sigma) if swapped else (sigma, "22.0")
            if gaussian:
                log = log.replace(
                    f" 2 H Isotropic = {sigma}",
                    f" 2 H Isotropic = {first} Anisotropy = 1.0\n 3 H Isotropic = {second}",
                )
            else:
                log = log.replace(f" 1 H {sigma}", f" 1 H {first} 1.0\n 2 H {second}")
        (root / jobs[task]).write_text(log)
    receipt = call(
        tool="chem_compute_project_analyze",
        engine=engine,
        backend="local",
        local_outputs=jobs,
        execute=True,
        analysis_kind="log",
    )
    assert receipt["status"] == "ok", receipt
    tasks = call(tool="chem_compute_project_tasks", view="results", task_ids=list(jobs))["tasks"]
    ids = {v["task_id"]: v["analysis_id"] for v in tasks}
    return [
        dict(
            task_id=task,
            analysis_id=ids[task],
            kind="nmr",
            method="HF",
            basis="def2-SVP",
            element="H",
            isotope="1H",
            reference_name="synthetic",
            fwhm=0.1,
            options=dict(samples=101),
            environment=task.split("-")[-1],
            solvation_model=model,
            reference_method="HF",
            reference_basis="def2-SVP",
            reference_ppm=31.2,
            reference_environment="Chloroform",
        )
        for task in jobs
    ]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_nmr_sample_medium_is_not_the_external_standard_medium(analysis, engine):
    root, call = analysis
    stem = engine + "-two-solvents"
    sources = _solvent_tasks(root, call, engine)
    first = sources[0]
    undeclared = {k: v for k, v in first.items() if k not in ("environment", "solvation_model")}
    probe = [
        first,
        dict(first, environment="Ethanol"),
        dict(undeclared, environment="gas"),
        undeclared,
    ]
    valid, wrong, gas, unknown = call(
        operation="spectra_batch", parameters=dict(sources=probe, cache_projections=True)
    )["rows"]
    assert valid["status"] == unknown["status"] == "available"
    assert "sample_environment_checked" not in unknown
    assert valid["points"] == unknown["points"]
    for row, reason in [(wrong, "solvation_keywords_not_confirmed"), (gas, "unexpected_solvation")]:
        assert row["status"] == "blocked" and row["reason"] == reason
        assert row["sample_shieldings"][0]["shielding_ppm"] == 25.2
        assert "points" not in row and not row.get("sample_environment_checked")
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=sources, detail="compact"),
        output_path=stem + ".json",
    )
    for source in sources:
        path = root / (source["task_id"] + ".out")
        path.rename(path.with_suffix(".moved"))
    recipe = call(operation="load", path=saved["path"])["nmr_export_template"]
    result = call(**recipe, output_path=stem + ".xlsx", plot_path=stem + ".plot.json")
    assert result["plot"]["status"] == "saved", result
    plot = call(
        tool="visualization_scientific_plot", operation="load", path=result["plot"]["path"]
    )["document"]
    book = load_workbook(root / result["path"], read_only=True)
    header, *rows = book["NMR shielding"].values
    for spec, data, record in zip(sources, plot["datasets"], rows, strict=True):
        evidence = data["source"]["spectrum_parameters"]
        assert (
            evidence["task_analysis_id"]
            == spec["analysis_id"]
            == record[header.index("task_analysis_id")]
        )
        assert (
            evidence["sample_environment_checked"] is True
            and record[header.index("sample_environment_checked")]
        )
        assert (
            "sample " + spec["environment"] in data["label"]
            and "manual ref in Chloroform" in data["label"]
        )
        assert record[header.index("environment")] == spec["environment"]
        assert record[header.index("manual_reference_environment")] == "Chloroform"
    book.close()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_nmr_atom_pairs_follow_task_nuclei_and_resolve_reference_shifts(analysis, engine):
    root, call = analysis
    stem = engine + "-site-pairs"
    sources = _solvent_tasks(root, call, engine, swap_sites=True)
    sources[1].update(reference_environment="Water", reference_ppm=30.8)
    # Assign the synthetic sites explicitly, not by symmetry, shielding or printed line order.
    pair = dict(left=0, right=1, atom_pairs=[[1, 2]], assignment_evidence="synthetic labelled pair")
    checks = [
        pair,
        dict(pair, atom_pairs=[[0, 1]]),
        dict(pair, atom_pairs=[[True, 1]]),
        dict(pair, atom_pairs=[[1, 1], [1, 2]]),
        dict(pair, pairs=[[0, 1]]),
    ]
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=sources, comparisons=checks, detail="compact"),
        output_path=stem + ".json",
    )
    loaded = call(operation="load", path=saved["path"])
    result, *blocked = loaded["document"]["comparisons"]
    assert result["status"] == "compared" and result["x_unit"] == "ppm"
    assert [r["reason"] for r in blocked] == ["two_available_zero_based_nmr_atoms_required"] * 2 + [
        "spectral_line_pairs_must_be_one_to_one",
        "choose_nmr_atom_pairs_or_stick_indices",
    ]
    (line,) = result["lines"]
    assert (line["left_index"], line["right_index"]) == (0, 1)
    assert (line["left_atom_index"], line["right_atom_index"]) == (1, 2)
    assert line["delta_reference_ppm"] == pytest.approx(-0.4)
    assert line["delta_shielding_ppm"] == pytest.approx(-1)
    assert line["delta_chemical_shift_ppm"] == line["delta_x"] == pytest.approx(0.6)
    for spec in sources:
        file = root / (spec["task_id"] + ".out")
        file.rename(file.with_suffix(".moved"))
    replay = call(
        **loaded["nmr_export_template"], output_path=stem + ".xlsx", plot_path=stem + ".plot.json"
    )
    figure = call(
        tool="visualization_scientific_plot", operation="load", path=replay["plot"]["path"]
    )["document"]
    for data, index, key in zip(figure["datasets"], (1, 2), ("left_x", "right_x"), strict=True):
        assert data["source"]["spectrum_parameters"]["nmr_comparisons"] == [result]
        (peak,) = [stick for stick in data["sticks"] if stick["point_id"] == str(index)]
        assert peak["x"] == pytest.approx(line[key])
    book = load_workbook(root / replay["path"], read_only=True)
    keys, row = book["Aligned lines"].values
    book.close()
    exported = dict(zip(keys, row, strict=True))
    assert exported["isotope"] == "1H"
    for key in (
        "left_atom_index",
        "right_atom_index",
        "delta_reference_ppm",
        "delta_shielding_ppm",
        "delta_chemical_shift_ppm",
    ):
        assert exported[key] == pytest.approx(line[key])


def test_uv_same_basename_reopens_with_original_case_and_route(analysis):
    from test_molecular_spectra import GAUSS

    root, call = analysis
    folder = root / "repeated-uv"
    folder.mkdir()
    sources = []
    for solvent, energy, wavelength in [
        ("Water", "3.0000", "413.28"),
        ("Ethanol", "3.1000", "399.95"),
    ]:
        (folder / solvent).mkdir()
        path = folder / solvent / "sample.log"
        path.write_text(
            GAUSS.replace(" TD", f" TD SCRF=(SMD,Solvent={solvent})")
            .replace("3.0000", energy)
            .replace("413.28", wavelength)
        )
        sources.append(
            dict(
                engine="gaussian",
                path=path.relative_to(root).as_posix(),
                kind="uv_vis",
                method="B3LYP",
                basis="def2-SVP",
                fwhm=0.2,
                options=dict(axis="nm", samples=101),
            )
        )
    saved = call(
        operation="spectra_batch",
        parameters=dict(sources=sources, detail="compact"),
        plot_path="first-uv.plot.json",
        output_path="first-uv.json",
    )
    loaded = call(operation="load", path=saved["path"])
    before = loaded["document"]
    assert before["parsed_segments"] == 2 and all("points" not in row for row in before["rows"])
    folder.rename(root / "offline-uv")
    replay = loaded["uv_template"]
    replay["parameters"].update(cases=[1, 0], axis="nm", fwhm=0.25, samples=101)
    report = call(**replay, plot_path="reverse-uv.plot.json", output_path="reverse-uv.json")
    result = call(operation="load", path=report["path"])["document"]
    assert result["parsed_segments"] == 0
    call(operation="export_data", format="xlsx", path=report["path"], output_path="reverse-uv.xlsx")
    book = load_workbook(root / "reverse-uv.xlsx", read_only=True)
    headings, *records = book["Spectra"].values
    assert [r[headings.index("case")] for r in records] == [1, 0]
    labels = {}
    for chart, rows in [
        ("first-uv.plot.json", before["rows"]),
        ("reverse-uv.plot.json", result["rows"]),
    ]:
        doc = call(tool="visualization_scientific_plot", operation="load", path=chart)["document"]
        for row, dataset in zip(rows, doc["datasets"], strict=True):
            case = row["case"]
            label = dataset["label"]
            assert labels.setdefault(case, label) == label
            assert f"case {case}" in label and ("Water", "Ethanol")[case] in label
            assert dataset["source"]["source_sha256"] == before["rows"][case]["sha256"]
            settings = dataset["source"]["spectrum_parameters"]
            assert settings["case"] == case
            assert settings["route"] == records[1 - case][headings.index("route")] == row["route"]
            assert settings["raw_sticks"][0]["energy_ev"] == [3.0, 3.1][case]
    book.close()


def test_repeated_basename_summary_keeps_printed_routes_through_offline_export(analysis):
    root, call = analysis
    folder = root / "repeat-energy"
    sources = []
    expected = []
    for engine in ("gaussian", "orca"):
        for i, solvent in enumerate(("Water", "Ethanol")):
            path = folder / engine / solvent / "same.out"
            path.parent.mkdir(parents=True)
            model = f"SCRF=(SMD,Solvent={solvent})" if engine == "gaussian" else f"CPCM({solvent})"
            expected.append(model)
            text = _outputs(engine, str(i) * 64)[0][0].replace(" Opt", " Opt " + model)
            path.write_text(text)
            sources.append(
                dict(
                    engine=engine,
                    path=path.relative_to(root).as_posix(),
                    level="SCF" if engine == "gaussian" else "FINAL",
                )
            )
    request = dict(operation="output_summaries", parameters=dict(sources=sources, detail="compact"))
    saved = call(**request, output_path="same-energy.json")
    replay = call(**request)
    assert all(row["parser_reused"] for row in replay["rows"])
    folder.rename(root / "former-energy")
    document = call(operation="load", path=saved["path"])["document"]
    call(operation="export_data", path=saved["path"], format="xlsx", output_path="same-energy.xlsx")
    book = load_workbook(root / "same-energy.xlsx", read_only=True)
    header, *values = book["Outputs"].values
    for row, cached, record, target in zip(
        document["rows"], replay["rows"], values, expected, strict=True
    ):
        assert target in row["route"]
        assert row["route"] == cached["route"] == record[header.index("route")]
        assert row["energy_hartree"] == record[header.index("energy_hartree")] == -75.0
        assert row["sha256"] == record[header.index("sha256")]
    book.close()


def test_gaussian_summary_preserves_explicit_scf_failure_beside_normal_exit(analysis):
    root, call = analysis
    path = root / "scf-incomplete.log"
    first = " SCF has not converged"
    second = " Convergence criterion not met."
    point = (
        _outputs("gaussian", "3" * 64)[0][0]
        .replace(" Opt\n", " SP\n")
        .replace("Optimization completed.\nStationary point found.\n", "")
    )

    def marked(notice):
        return point.replace(" SCF Done:", notice + "\n SCF Done:")

    retried = marked(first).replace(
        " Normal termination", " SCF Done: E(UHF) = -75.01\n Normal termination"
    )
    path.write_text(
        "--Link1--\n".join([marked(first), marked(second), retried, point + first + "\n"])
    )
    sources = [
        dict(engine="gaussian", path=path.name, segment_index=i, level="SCF", include_evidence=True)
        for i in range(4)
    ]
    request = dict(
        operation="output_summaries",
        parameters=dict(sources=sources, include_thermal_sources=True, workers=1),
    )
    saved = call(**request, output_path="scf-review.json")
    review = call(operation="load", path=saved["path"])["document"]
    assert review["source_counts"] == dict(available=2, blocked=2), review["rows"]
    for row, marker in zip(review["rows"][:2], (first, second), strict=True):
        assert row["reason"] == "gaussian_scf_not_converged"
        assert row["observed_energy_hartree"] == -75 and "energy_hartree" not in row
        assert "thermal_source" not in row
        assert row["evidence"]["geometry"]["coordinates_angstrom"][1] == [0.97, 0, 0]
        evidence = row["failure_evidence"]
        assert evidence["termination"] == "normal"
        (symptom,) = evidence["symptoms"]
        assert symptom["code"] == "scf_convergence"
        assert path.read_text().splitlines()[symptom["line"] - 1] == marker
    assert [row["energy_hartree"] for row in review["rows"][2:]] == [-75.01, -75]
    assert all(row["parser_reused"] for row in call(**request)["rows"])
    call(operation="export_data", format="xlsx", path=saved["path"], output_path="scf-review.xlsx")
    book = load_workbook(root / "scf-review.xlsx", read_only=True)
    header, failed, _, retry, *_ = book["Outputs"].values
    assert failed[header.index("energy_hartree")] is None
    assert failed[header.index("observed_energy_hartree")] == -75
    assert retry[header.index("energy_hartree")] == -75.01
    book.close()


def test_orca_summary_keeps_scf_retry_separate_from_normal_exit(analysis):
    root, call = analysis
    sources = []
    for index, marker in enumerate(
        (
            "SCF DID NOT CONVERGE",
            "*** SCF FAILED TO CONVERGE ***",
            "SCF DID NOT CONVERGE\n *** SCF CONVERGED AFTER 5 CYCLES ***",
        )
    ):
        path = root / f"orca-scf-{index}.out"
        path.write_text(
            f"! HF STO-3G SP\n{marker}\nFINAL SINGLE POINT ENERGY -1.12\n****ORCA TERMINATED NORMALLY****\n"
        )
        sources.append(dict(engine="orca", level="FINAL", path=path.name))
    request = dict(
        operation="output_summaries",
        parameters=dict(sources=sources, include_thermal_sources=True, workers=1),
    )
    result = call(**request)
    assert result["source_counts"] == dict(available=1, blocked=2)
    for row in result["rows"][:2]:
        assert row["reason"] == "orca_scf_not_converged"
        assert row["progress"]["energy_trend_hartree"] == [-1.12]
        assert "thermal_source" not in row and "energy_hartree" not in row
        assert row["failure_evidence"]["termination"] == "normal"
        assert row["failure_evidence"]["symptoms"][0]["line"] == 2
    retried = result["rows"][2]
    assert retried["energy_hartree"] == -1.12 and retried["thermal_source"]["segment_index"] == 0


@pytest.mark.parametrize("source_engine",["gaussian","orca"])
def test_task_single_point_frame_crosses_engine_without_copying_state(analysis, source_engine):
    from ase.io import read
    from ase.units import Bohr

    root, call = analysis
    target = "orca" if source_engine == "gaussian" else "gaussian"
    task = f"prior-sp-{source_engine}"
    directory = root / task
    directory.mkdir()
    log = directory / "same.out"
    (_, _, sp), geometry, _ = _outputs(source_engine, "8" * 64)
    if source_engine == "gaussian":
        reordered = geometry.replace("1 8 0 0 0 0", "1 1 0 0.97 0 0").replace(
            "2 1 0 0.97 0 0", "2 8 0 0 0 0"
        )
        sp = sp.replace("Charge = 0 Multiplicity = 2", "Charge = 1 Multiplicity = 3")
    else:
        reordered = geometry.replace(" O 0 0 0\n H 0.97 0 0", " H 0.97 0 0\n O 0 0 0")
        sp = sp.replace("Charge .... 0", "Charge .... 1").replace("Mult .... 2", "Mult .... 3")
    sp = sp.replace(geometry, reordered).replace("0.7540", "2.0040").replace("0.7500", "2.0000")
    log.write_text(sp)
    receipt = call(
        tool="chem_compute_project_analyze",
        engine=source_engine,
        task_id=task,
        backend="local",
        log_path=str(log),
        workdir=str(directory),
        analysis_kind="log",
        execute=True,
    )
    assert receipt["status"] == "ok", receipt.get("blockers")
    saved = call(operation="from_task", task_id=task, output_path=task + ".json")
    options = dict(smiles="[OH+]", rmsd_angstrom=0.001, atom_map=[1, 0])
    export = dict(
        operation="export_data",
        path=saved["path"],
        format="xyz",
        output_path=task + ".extxyz",
        parameters=dict(frame_index=0, optimization_candidate=options),
    )
    assert call(**export)["status"] == "blocked"  # Not an optimized parent.
    options["source_role"] = "single_point"
    transfer = call(**export)
    assert "candidate_preview_template" in transfer, transfer
    (origin,) = transfer["frame_origins"]
    assert (
        "optimization_source" not in origin
        and origin["interpretation"] == "fixed_geometry_not_optimization_evidence"
    )
    parent = origin["single_point_source"]
    assert parent["task_id"] == task and parent["task_analysis_id"] == receipt["analysis_id"]
    assert parent["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert parent["path"] == log.relative_to(root).as_posix()
    geometry = read(root / transfer["path"])
    assert list(geometry.symbols) == ["H", "O"] and geometry.info["cc_geometry"] == "single_point"
    assert geometry.info["cc_state_source"] == "printed_single_point_segment"
    plan = dict(transfer["candidate_preview_template"], engine=target, output_stem=task)
    settings = plan["parameters"]
    assert settings["charge"] == 1 and settings["multiplicity"] == 3
    settings.update(review_only=False, selection=call(**plan)["selection"])
    if target == "gaussian":
        settings.update(route="#p UHF/def2-SVP SP Units=Bohr", nprocshared=1, memory="512MB")
    else:
        settings.update(keywords="UHF def2-SVP SP Bohrs", nprocs=1, maxcore_mb=512)
    (job,) = call(**plan)["candidates"]
    assert job["atom_map"] == [1, 0]
    text = (root / job["artifact"]["path"]).read_text()
    assert " SP " in text and "1 3\n" in text
    atoms = [line.split() for line in text.splitlines() if line.startswith(("O ", "H "))]
    assert [a[0] for a in atoms] == ["O", "H"]
    assert float(atoms[1][1]) * Bohr == pytest.approx(0.97, abs=1e-10)
    assert float(atoms[0][1]) == 0.0
    export["output_path"] = task + "-bad.extxyz"
    options["multiplicity"] = 1
    assert call(**export)["blockers"] == ["optimization_electronic_state_mismatch"]
    del options["multiplicity"]
    scene = call(operation="scene", path=saved["path"])
    scene["frames"][0][0][0] = 1.1
    changed = call(operation="save", path=task + "-changed.json", document=scene)
    edited = call(**dict(export, path=changed["path"], engine=source_engine))
    assert edited["blockers"] == ["edited_frame_not_original_single_point"]
    log.write_text(sp.replace("0.97", "1.17"))
    assert call(**export)["status"] == "blocked"
    assert not (root / export["output_path"]).exists()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_single_point_frame_rechecks_mass_echo_on_cached_import(analysis, engine):
    from ase.io import read

    root, call = analysis
    name = engine + "-sp-18o"
    source = root / (name + ".out")
    sp = _outputs(engine, "2" * 64)[0][2]
    if engine == "gaussian":
        tagged = sp.replace("Multiplicity = 2", "Multiplicity = 2\n O(Iso=18) 0 0 0")
        masses = " AtmWgt= 17.99916 1.008\n"
    else:
        tagged = sp.replace("Mult .... 2", "Mult .... 2\n O 0 0 0 M=18")
        masses = (
            " NO LB ZA FRAG MASS X Y Z\n 0 O 8.0000 0 17.99916 0 0 0\n 1 H 1.0000 0 1.008 0 0 0\n\n"
        )
    request = dict(operation="import", engine=engine, source_path=source.name)
    options = dict(smiles="[OH]", rmsd_angstrom=0.001, source_role="single_point")
    export = dict(
        operation="export_data",
        format="xyz",
        parameters=dict(frame_index=0, optimization_candidate=options),
    )
    source.write_text(tagged)
    failed = call(**request)
    assert not failed["parser_reused"]
    blocked = name + "-blocked.extxyz"
    assert call(**export, document=failed["document"], output_path=blocked)["blockers"] == [
        "printed_isotope_masses_required"
    ]
    source.write_text(masses + tagged)
    fresh = call(**request)
    cached = call(**request, output_path=name + ".json")
    assert not fresh["parser_reused"] and cached["parser_reused"]
    first = call(**export, document=fresh["document"], output_path=name + "-a.extxyz")
    second = call(**export, path=cached["path"], output_path=name + "-b.extxyz")
    assert first["frame_origins"] == second["frame_origins"]
    assert (root / first["path"]).read_bytes() == (root / second["path"]).read_bytes()
    assert read(root / second["path"]).get_masses().tolist() == [17.99916, 1.008]
    assert (
        second["frame_origins"][0]["single_point_source"]["sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    source.write_text(tagged)
    assert call(**export, path=cached["path"], output_path=blocked)["blockers"] == [
        "optimization_source_revision_mismatch"
    ]
    assert not (root / blocked).exists()


@pytest.mark.parametrize("source", ["gaussian", "orca"])
def test_cross_engine_oh_candidate_respects_spin_multiplicity_alias(analysis, source):
    root, call = analysis
    stem = source + "-oh-alias"
    log = root / (stem + ".out")
    log.write_text(_outputs(source, "b" * 64)[0][2])
    saved = call(
        operation="import", engine=source, source_path=log.name, output_path=stem + ".json"
    )
    transfer = call(
        operation="export_data",
        path=saved["path"],
        format="xyz",
        output_path=stem + ".extxyz",
        parameters=dict(
            frame_index=0,
            optimization_candidate=dict(
                smiles="[OH]", rmsd_angstrom=0.001, source_role="single_point"
            ),
        ),
    )
    target = "orca" if source == "gaussian" else "gaussian"
    plan = dict(transfer["candidate_preview_template"], engine=target, output_stem=stem)
    params = plan["parameters"]
    review = call(**plan)
    assert params["multiplicity"] == 2 and params["charge"] == 0
    params.update(review_only=False, selection=review["selection"])
    if target == "orca":
        params.update(keywords="UHF def2-SVP SP", nprocs=1, maxcore_mb=512)
    else:
        params.update(route="#p UHF/def2-SVP SP", nprocshared=1, memory="512MB")
    params["spin_multiplicity"] = 4
    refused = call(**plan)
    assert refused.get("blockers") == ["conflicting_spin_multiplicity"], refused
    for invalid in (True, 2.0, "2.1", 0):
        params["spin_multiplicity"] = invalid
        assert call(**plan)["blockers"] == ["invalid_multiplicity"]
    assert not list(root.glob(stem + "-*.inp")) and not list(root.glob(stem + "-*.gjf"))
    params["spin_multiplicity"] = "2"
    (job,) = call(**plan)["candidates"]
    state_line = "* xyz 0 2" if target == "orca" else "0 2"
    assert state_line in (root / job["artifact"]["path"]).read_text().splitlines()
    del params["multiplicity"]
    params["spin_multiplicity"] = 4
    assert call(**plan)["blockers"] == ["candidate_electronic_state_mismatch"]
    params["spin_multiplicity"] = 2
    (again,) = call(**plan)["candidates"]
    assert again["artifact"]["sha256"] == job["artifact"]["sha256"]


@pytest.mark.parametrize("engine", ["orca", "gaussian"])
def test_review_optimization_workload_rechecks_decks_and_outputs_without_dispatch(analysis, engine):
    root, call = analysis
    stem = "inventory-" + engine
    source = root / (stem + ".xyz")
    source.write_text("".join(f"2\nOH\nO 0 0 0\nH {length} 0 0\n" for length in (0.94, 0.97, 1.04)))
    options = _example(engine, "optimized_inputs")["parameters"]
    del options["optimization_source"]
    policy = {key: options.pop(key) for key in ("electronic_model", "single_point_model", "spin_tolerance")}
    policy.update(sources=[], geometry_review={"rmsd_angstrom": 0.001})
    route = "keywords" if engine == "orca" else "route"
    options[route] = "HF def2-SVP Opt" if engine == "orca" else "#p HF/def2-SVP Opt"
    options.update(rmsd_angstrom=0.001, charge=0, multiplicity=2)

    def invoke(**changes):
        return call(operation="conformer_inputs", source_path=source.name, output_stem=stem,
                    engine=engine, parameters={**options, **changes})

    review = invoke(review_only=True)
    options["selection"] = review["selection"]

    def audit():
        result = invoke(review_only=True, workload_review=policy)
        assert result["review_only"] and not result["scientifically_qualified"]
        return result["workload"]

    empty = audit()
    assert empty["identical_input_count"] == 0 and empty["unresolved_optimization_count"] == 3
    assert not list(root.glob(stem + "-*"))
    assert invoke(workload_review=policy)["status"] == "blocked"
    prepared = invoke()
    expected = [row["candidate_id"] for row in prepared["candidates"]]
    assert len(expected) == 3
    spec = _example(engine, "thermal_sources")["parameters"]["sources"][0]
    # Two distinct starting geometries reach the same optimized geometry.
    for i in (1, 0):
        name = f"{stem}-{i}.out"
        (root / name).write_text(_outputs(engine, expected[i])[0][0])
        policy["sources"].append(dict(spec, candidate_id=expected[i], path=name))
    partial = audit()
    assert partial == audit()
    assert partial["identical_input_count"] == 3 and partial["ready_optimization_count"] == 2
    assert partial["reviewed_representative_input_ids"] == [expected[1]]
    assert partial["additional_job_upper_bounds"] == {"optimization": 1, "frequency": 2, "single_point": 2}
    assert partial["candidates"][2]["reason"] == "no_output_supplied"
    assert partial["next_action"] == "check_active_jobs_and_recover_logs_before_submission"
    first = root / policy["sources"][0]["path"]
    first.write_text(_outputs(engine, expected[0])[0][0])
    wrong = audit()
    assert wrong["ready_optimization_count"] == 1
    assert wrong["candidates"][1]["reason"] == "candidate_title_missing_or_mismatched"
    first.write_text(_outputs(engine, expected[1])[0][0])
    name = stem + "-last.out"
    (root / name).write_text(_outputs(engine, expected[2])[0][0].replace("0.97", "1.04"))
    policy["sources"].append(dict(spec, candidate_id=expected[2], path=name))
    complete = audit()
    assert complete["ready_optimization_count"] == 3
    assert complete["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 2, "single_point": 2}
    # Only the first optimized representative has reviewed child evidence.
    proposal = _example(engine, "optimized_inputs")
    proposal["output_stem"] = stem
    proposal["parameters"]["optimization_source"] = complete["candidates"][1]["optimization_source"]
    job, = call(**proposal)["candidates"]
    _, freq, sp = _outputs(engine, job["candidate_id"])[0]
    children = [
        dict(job["review_sources"][kind], input_path=job["artifacts"][kind]["path"], path=f"{stem}-{kind}.out")
        for kind in ("frequency", "single_point")
    ]
    policy["child_review"] = dict(sources=children, max_rmsd_angstrom=0.001)
    assert audit()["additional_job_upper_bounds"] == complete["additional_job_upper_bounds"]
    freq_path, sp_path = [root / item["path"] for item in children]
    if engine == "orca":
        freq = freq.replace("def2-SVP Freq", "def2-SVP Freq NoAutoStart")
        sp = sp.replace("def2-TZVP SP", "def2-TZVP SP NoAutoStart")
    freq_path.write_text(freq)
    assert audit()["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 2}
    sp_path.write_text(sp)
    paired = audit()
    assert paired["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 1}
    assert paired["reusable_child_counts"] == {"frequency": 1, "single_point": 1}
    assert paired == audit()
    # The agent has the original gas Opt request and output-review evidence,
    # but no water model, approximation choice or authorization to submit.
    question = "我有原来的气相构象结果,想改成水溶液算,需要重算哪些?"
    request = dict(tool="chem_compute_research_orchestrate", research_question=question, execute=True)
    logs = {row["candidate_id"]: row["path"] for row in policy["sources"]}
    sparse = call(**request, available_resources=dict(source_path=source.name, local_outputs=logs))
    first = sparse["analysis_handoff"]
    assert "workload_request" not in first
    assert call(**first["summary_request"])["source_counts"]["available"] == 3
    pair = dict(list(logs.items())[:2])
    water = call(tool=request["tool"], research_question="这两种构象放到水里,稳定顺序还一样吗?",
                 available_resources=dict(local_outputs=pair))
    assert not water["plan"]["steps"] and "水中自由能" in water["next_action"]
    assert call(**water["analysis_handoff"]["summary_request"])["source_counts"]["available"] == 2
    previous = {k: v for k, v in policy.items() if k not in {"sources", "child_review"}}
    previous.update(smiles=options["smiles"], charge=0, multiplicity=2)
    resources = dict(source_path=source.name, output_stem=stem, engine=engine, parameters=options,
                     sources=policy["sources"], optimization_review={engine: previous},
                     child_review=policy["child_review"])
    before = {p: p.read_bytes() for p in root.glob(stem + "-*")}
    response = call(**request, available_resources=resources)
    assert response["status"] == "planned" and not response["side_effects_executed"], response
    handoff = response["analysis_handoff"]
    check = handoff["workload_request"]
    assert check["parameters"]["review_only"] is True and check["parameters"]["workload_review"] == policy
    assert call(**check)["workload"] == paired
    assert before == {p: p.read_bytes() for p in root.glob(stem + "-*")}
    assert "初猜" in handoff["next_action"] and "solvent_on_gas_geometry" in handoff["next_action"]
    previous["charge"] = 1
    assert "analysis_handoff" not in call(**request, available_resources=resources)
    previous["charge"] = 0
    # The same evidence can be reviewed after a mixed-output inventory without
    # requesting a solvent change. Keep the second SP despite a truncated Freq.
    second_proposal = deepcopy(proposal)
    second_proposal["parameters"]["optimization_source"] = complete["candidates"][2]["optimization_source"]
    second, = call(**second_proposal)["candidates"]
    extra = []
    for role, output in (("frequency", freq), ("single_point", sp)):
        filename = f"{stem}-second-{role}.out"
        text = output.replace(job["candidate_id"], second["candidate_id"]).replace("0.97", "1.04")
        if role == "frequency":
            text = (" Entering Gaussian System\n" if engine == "gaussian" else " * O R C A *\n") + text.rsplit("\n", 2)[0] + "\n"
        (root / filename).write_text(text)
        extra.append(dict(second["review_sources"][role], input_path=second["artifacts"][role]["path"], path=filename))
    existing = deepcopy(resources)
    existing["child_review"]["sources"].extend(extra)
    existing["optimization_review"][engine]["temperature_k"] = 320
    request = dict(tool=request["tool"], research_question="我有一批以前的分子计算,哪个文件能复用?")
    receipts = existing["sources"] + existing["child_review"]["sources"]
    inventory = call(**request, available_resources=dict(
        local_outputs={str(i): r["path"] for i, r in enumerate(receipts)}))["analysis_handoff"]
    rows = call(**inventory["summary_request"])["rows"]
    hashes = {r["path"]: r["sha256"] for r in rows}
    for receipt in receipts:
        receipt["expected_sha256"] = hashes[receipt["path"]]
    result = call(**request, available_resources=existing, execute=True)
    assert not result["side_effects_executed"] and not result["plan"]["steps"]
    plan = result["analysis_handoff"]
    assert "水中" not in plan["next_action"]
    remaining = call(**plan["workload_request"])["workload"]
    assert remaining["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 0}
    assert remaining["unverified_representative_jobs"] == [
        {"candidate_id": second["candidate_id"], "role": "frequency"}]
    assert remaining["child_inventory"][2]["reason"] == "normal_termination_pending"
    assert remaining["reusable_child_counts"] == {"frequency": 1, "single_point": 2}
    assert not remaining["thermal_corrections_credited"]
    # A branch-comparison goal must recover the same inventory, not infer
    # branch labels, Gibbs corrections or permission to rewrite both children.
    question = "比较两个分支的自由能\uff0c已有的别重算"

    def review_branches(scope, goal=question):
        result = call(tool=request["tool"], research_question=goal, available_resources=scope, execute=True)
        assert not result["side_effects_executed"] and not result["plan"]["steps"]
        return result.get("analysis_handoff", {})

    raw = review_branches(dict(local_outputs={str(i): r["path"] for i, r in enumerate(receipts)}))
    assert raw["inventory_only"] and not raw["comparison_performed"] and "workload_request" not in raw
    before = {p: p.read_bytes() for p in root.glob(stem + "-*")}
    branch_route = review_branches(existing)
    assert branch_route["inventory_only"] and not branch_route["comparison_performed"]
    assert "分支" in branch_route["next_action"]
    checked = call(**branch_route["workload_request"])["workload"]
    preview, = checked["unverified_input_previews"]
    assert preview["candidate_id"] == second["candidate_id"] and preview["role"] == "frequency"
    assert preview["input_text"] == (root / extra[0]["input_path"]).read_text()
    assert preview["input_sha256"] == remaining["child_inventory"][2]["observed_input_sha256"]
    assert preview["optimization_source"] == second_proposal["parameters"]["optimization_source"]
    assert checked["child_inventory"][0]["temperature_review"]["matching_table_count"] == 0
    assert not checked["thermal_corrections_credited"] and not checked["omitted_preview_count"]
    assert before == {p: p.read_bytes() for p in root.glob(stem + "-*")}
    assert "workload_request" not in review_branches(existing, "298.15 K 下" + question)

    full = deepcopy(existing)
    full["optimization_review"][engine]["temperature_k"] = 298.15
    child = full["child_review"]["sources"]
    second_freq = root / child[2]["path"]
    partial_text = second_freq.read_text()
    second_freq.write_text(freq.replace(job["candidate_id"], second["candidate_id"]).replace("0.97", "1.04"))
    child[2]["expected_sha256"] = hashlib.sha256(second_freq.read_bytes()).hexdigest()
    done = call(**review_branches(full)["workload_request"])["workload"]
    assert not done["unverified_input_previews"] and not done["unverified_representative_jobs"]
    assert done["reusable_child_counts"] == {"frequency": 2, "single_point": 2}
    assert not done["thermal_corrections_credited"]
    sp_path.write_text(sp.replace("def2-TZVP", "def2-SVP"))
    child[1]["expected_sha256"] = hashlib.sha256(sp_path.read_bytes()).hexdigest()
    wrong = call(**review_branches(full)["workload_request"])["workload"]
    correction, = wrong["unverified_input_previews"]
    assert correction["role"] == "single_point" and correction["candidate_id"] == job["candidate_id"]
    assert "def2-TZVP" in correction["input_text"] and wrong["reusable_child_counts"]["frequency"] == 2
    sp_path.write_text(sp)
    child[1]["expected_sha256"] = hashlib.sha256(sp_path.read_bytes()).hexdigest()
    parent = root / full["sources"][2]["path"]
    original_opt = parent.read_text()
    spin = "Multiplicity Mult .... 2" if engine == "orca" else "Multiplicity = 2"
    constraint = "Opt\n%geom Constraints { B 0 1 C } end end" if engine == "orca" else "Opt=ModRedundant"
    for altered in (original_opt.replace(spin, spin[:-1] + "4"), original_opt.replace(" Opt", " " + constraint)):
        parent.write_text(altered)
        full["sources"][2]["expected_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
        rejected = call(**review_branches(full)["workload_request"])["workload"]
        assert rejected["candidates"][2]["optimization_status"] == "unresolved"
        assert rejected["reusable_child_counts"] == {"frequency": 1, "single_point": 1}
        assert not rejected["unverified_input_previews"]
    parent.write_text(original_opt)
    second_freq.write_text(partial_text)
    # All starting structures converge to the same representative. Changing T
    # costs no new Opt/Freq/SP, but does not transfer the old Gibbs correction.
    last = root / name
    distinct = last.read_text()
    last.write_text(_outputs(engine, expected[2])[0][0])
    policy["temperature_k"] = 320.0
    shifted = audit()
    assert shifted["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 0, "single_point": 0}
    assert not shifted["thermal_corrections_credited"]
    assert shifted["next_action"] == "recover_target_tables_or_recompute_thermochemistry_from_verified_modes"
    review = shifted["child_inventory"][0]["temperature_review"]
    assert review["printed_temperatures_k"] == [298.15] and review["matching_table_count"] == 0
    assert "320 K" in review["next_action"] and "temperature_review" not in shifted["child_inventory"][1]
    if engine == "orca":
        freq_path.write_text(freq.replace(
            "Temperature ... 298.15 K",
            "THERMOCHEMISTRY AT 320.0K\nTemperature ... 320.0 K\nPressure ... 1.00 atm\n"
            "Final Gibbs free energy ... -74.96 Eh\nTHERMOCHEMISTRY AT 298.15K\nTemperature ... 298.15 K",
        ))
        available = audit()["child_inventory"][0]["temperature_review"]
        assert available["matching_table_count"] == 1
        assert available["parameters_patch"] == {"select_thermal_by_temperature": True}
        freq_path.write_text(freq)
    freq_path.write_text(freq.replace("3500.00", "-2.00"))
    policy["preview_unverified_inputs"] = True
    invalid = audit()
    del policy["preview_unverified_inputs"]
    suspect = invalid["child_inventory"][0]
    assert "temperature_review" not in suspect and suspect["status"] == "unresolved"
    assert suspect["source"]["expected_sha256"] == hashlib.sha256(freq_path.read_bytes()).hexdigest()
    assert suspect["imaginary_cm1"] == [-2.0]
    assert invalid["frequency_mode_review_ids"] == [job["candidate_id"]]
    assert invalid["next_action"] == suspect["next_action"] == "inspect_mode_and_stationarity_before_retry"
    assert not invalid["unverified_input_previews"] and not invalid["unverified_representative_jobs"]
    assert invalid["reusable_child_counts"] == {"frequency": 0, "single_point": 1}
    assert invalid["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 0}
    freq_path.write_text(freq)
    last.write_text(distinct)
    del policy["temperature_k"]
    # One stale optimization route must not erase independently checked Freq/SP receipts.
    stale_path = root / policy["sources"][2]["path"]
    last_opt = stale_path.read_text()
    stale_path.write_text(last_opt.replace("def2-SVP Opt", "def2-SVP Opt NoSymm" if engine == "gaussian"
                                          else "def2-SVP Opt TightSCF"))
    mixed = audit()
    assert mixed["candidates"][2]["reason"] == "optimization_route_mismatch", mixed["candidates"][2]
    assert mixed["ready_optimization_count"] == 2
    assert mixed["reusable_child_counts"] == {"frequency": 1, "single_point": 1}, mixed["geometry_review_blocker"]
    assert mixed["additional_job_upper_bounds"] == {"optimization": 1, "frequency": 1, "single_point": 1}
    stale_path.write_text(last_opt)
    assert paired["unverified_representative_jobs"] == [
        {"candidate_id": complete["candidates"][2]["optimized_candidate_id"], "role": kind}
        for kind in ("frequency", "single_point")
    ]
    children[1]["expected_sha256"] = hashlib.sha256(sp_path.read_bytes()).hexdigest()
    sp_path.write_text(sp + "\n")
    changed_output = audit()
    assert changed_output["child_inventory"][1]["reason"] == "reviewed_source_revision_mismatch"
    assert changed_output["reusable_child_counts"] == {"frequency": 1, "single_point": 0}
    del children[1]["expected_sha256"]
    sp_path.write_text(sp.replace("def2-TZVP", "def2-TZVP CPCM(Water)" if engine == "orca"
                                  else "def2-TZVP SCRF=(CPCM,Solvent=Water)"))
    assert audit()["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 2}
    sp_path.write_text(sp)
    freq_path.write_text(freq.replace("3500.00", "-3500.00"))
    assert audit()["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 2, "single_point": 1}
    freq_path.write_text(freq)
    sp_path.write_text(sp.replace("0.97", "1.08"))
    assert audit()["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 2}
    sp_path.write_text(sp)
    deck = root / children[1]["input_path"]
    original = deck.read_bytes()
    deck.write_bytes(original + b"\n")
    assert audit()["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 2}
    deck.write_bytes(original)

    # Keep the gas-phase minima and vibrations; change only the SP medium.
    high = policy["single_point_model"]
    aqueous = dict(high, environment="Water", solvation_model="CPCM")
    policy["single_point_model"] = aqueous
    assert invoke(review_only=True, workload_review=policy)["status"] == "blocked"
    mode = "solvent_on_gas_geometry"
    policy["single_point_approximation"] = mode
    water = audit()
    assert water["reusable_child_counts"] == {"frequency": 1, "single_point": 0}
    assert water["ready_optimization_count"] == 3
    assert water["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 0, "single_point": 2}
    assert water["required_child_roles"] == ["single_point"]
    assert [row["role"] for row in water["unverified_representative_jobs"]] == ["single_point"] * 2
    assert water["single_point_approximation"] == mode and not water["solution_thermochemistry"]
    assert water["child_inventory"][1]["reason"] == "followup_input_revision_mismatch"

    separate = deepcopy(proposal)
    separate["output_stem"] = stem + "-aqueous"
    separate["parameters"].update(single_point_model=aqueous, single_point_approximation=mode,
                                  charge=0, multiplicity=2, followup_kind="single_point")
    mixed = deepcopy(separate)
    del mixed["parameters"]["followup_kind"]
    assert call(**mixed)["status"] == "blocked"
    wrong_charge = deepcopy(separate)
    wrong_charge["parameters"]["charge"] = 1
    assert call(**wrong_charge)["status"] == "blocked"
    point, = call(**separate)["candidates"]
    assert set(point["artifacts"]) == {"single_point"}
    water_deck = point["artifacts"]["single_point"]["path"]
    expected_route = ("! MP2 def2-TZVP CPCM(Water) SP NoAutoStart" if engine == "orca"
                      else "#p MP2/def2-TZVP SCRF=(CPCM,Solvent=Water) SP")
    assert expected_route in (root / water_deck).read_text().splitlines()
    old_sp = children[1]
    children[1] = dict(point["review_sources"]["single_point"], input_path=water_deck, path=sp_path.name)
    # Valid gas SP at the same geometry and with the same title is not the solvent SP.
    assert audit()["reusable_child_counts"] == {"frequency": 1, "single_point": 0}
    sp_path.write_text(expected_route + "\n" + sp.split("\n", 1)[1])
    assert audit()["reusable_child_counts"] == {"frequency": 1, "single_point": 1}
    # A returned water MP2 and old gas MP2 have the same title and level.
    # Keep both receipts; only the target deck and matching output may count.
    gas_path = root / f"{stem}-old-gas.out"
    gas_path.write_text(sp)
    children.append(dict(old_sp, path=gas_path.name))
    mixed = audit()
    water_path = root / f"{stem}-returned-water.out"
    water_path.write_bytes(sp_path.read_bytes())
    water_receipt = dict(children[1], path=water_path.name)
    assert mixed["reusable_child_counts"] == {"frequency": 1, "single_point": 1}
    assert mixed["child_inventory"][2]["reason"] == "followup_input_revision_mismatch"
    policy["temperature_k"] = 320.0
    changed_temperature = audit()
    assert changed_temperature["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 0, "single_point": 1}
    assert not changed_temperature["solution_thermochemistry"] and not changed_temperature["thermal_corrections_credited"]
    gas_table = changed_temperature["child_inventory"][0]["temperature_review"]
    assert gas_table["scope"] == "gas_frequency_inventory_only"
    assert gas_table["matching_table_count"] == 0 and gas_table["printed_temperatures_k"] == [298.15]
    assert "temperature_review" not in changed_temperature["child_inventory"][1]
    policy["single_point_model"] = high
    del policy["single_point_approximation"]
    original_medium = audit()
    assert original_medium["child_inventory"][2]["status"] == "retained"
    assert original_medium["child_inventory"][1]["reason"] == "followup_input_revision_mismatch"
    assert original_medium["additional_job_upper_bounds"] == {"optimization": 0, "frequency": 1, "single_point": 1}
    children.append(children[-1])
    assert invoke(review_only=True, workload_review=policy)["status"] == "blocked"
    del children[2:], policy["temperature_k"]
    policy.update(single_point_approximation=mode, single_point_model=aqueous)
    pairing = dict(candidates=[point], max_rmsd_angstrom=0.001)
    sources = dict(sources=[children[1]], include_thermal_sources=True, followup_review=pairing)
    linked = call(operation="output_summaries", parameters=sources)["followup_review"]
    assert linked["scope"] == "electronic_energy_only_not_thermochemistry", linked
    pairing.update(use_optimization_frequencies=True, degeneracies={point["candidate_id"]: 1})
    blocked = call(operation="output_summaries", parameters=sources)["followup_review"]
    assert blocked["reason"] == "solvent_on_gas_geometry_electronic_only"
    aqueous["environment"] = "Ethanol"
    assert audit()["reusable_child_counts"] == {"frequency": 1, "single_point": 0}
    aqueous["environment"] = "Water"
    sp_path.write_text(sp_path.read_text().replace("0.97", "1.08"))
    assert audit()["reusable_child_counts"] == {"frequency": 1, "single_point": 0}
    # Same-HF solvent SP and gas frequency print the same summary level.
    hf = dict(aqueous, method="HF", basis="def2-SVP")
    policy["single_point_model"] = hf
    separate["parameters"]["single_point_model"] = hf
    separate["output_stem"] += "-hf"
    fixed, = call(**separate)["candidates"]
    deck = fixed["artifacts"]["single_point"]["path"]
    route_line = next(line for line in (root / deck).read_text().splitlines() if line.startswith(("#", "!")))
    sp_path.write_text(route_line + "\n" + "".join(line for line in sp.splitlines(keepends=True)[1:] if "MP2" not in line))
    children[1] = dict(fixed["review_sources"]["single_point"], input_path=deck, path=sp_path.name)
    assert children[1]["level"] == children[0]["level"]
    assert audit()["reusable_child_counts"] == {"frequency": 1, "single_point": 1}
    children[1] = old_sp
    sp_path.write_text(sp)
    policy["single_point_model"] = high
    del policy["single_point_approximation"]

    before = {path: path.read_bytes() for path in root.glob(stem + "-*")}
    for model in ("electronic_model", "single_point_model"):
        policy[model].update(environment="Water", solvation_model="CPCM")
    options[route] += " CPCM(Water)" if engine == "orca" else " SCRF=(CPCM,Solvent=Water)"
    # Neither SP qualifies after changing the optimization medium as well.
    children.append(water_receipt)
    policy["temperature_k"] = 320.0
    changed = audit()
    assert {item["reason"] for item in changed["child_inventory"]} == {"no_matching_reviewed_representative"}
    assert changed["ready_optimization_count"] == changed["identical_input_count"] == 0
    assert changed["reusable_child_counts"] == {"frequency": 0, "single_point": 0}
    assert changed["additional_job_upper_bounds"] == {"optimization": 3, "frequency": 3, "single_point": 3}
    assert {c["input_status"] for c in changed["candidates"]} == {"conflict"}
    assert before == {path: path.read_bytes() for path in root.glob(stem + "-*")}
    # New, matching solution decks must not rescue the old gas-phase logs.
    stem += "-water"
    assert invoke()["status"] == "complete"
    stale = audit()
    assert stale["identical_input_count"] == 3 and stale["ready_optimization_count"] == 0
    assert {row["reason"] for row in stale["candidates"]} == {"solvation_keywords_not_confirmed"}


def test_gas_conformer_research_task_pins_reject_changed_temperature(analysis):
    """Read two synthetic Opt/Freq files, compare pinned revisions, then invalidate one."""
    from importlib.util import find_spec

    root, call = analysis
    tasks = ["peroxide-a", "peroxide-b"]
    outputs = {}
    for name, hydrogen, gibbs in zip(
        tasks, ["1.76 -0.90 0.00", "1.76 0.30 0.85"], [-151.0, -151.001], strict=True
    ):
        path = root / f"{name}.log"
        path.write_text(
            "#p HF/def2-SVP Opt Freq\nCharge = 0 Multiplicity = 1\n"
            " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
            " Number Number Type X Y Z\n -----\n"
            " 1 8 0 0.00 0.00 0.00\n 2 8 0 1.46 0.00 0.00\n"
            f" 3 1 0 -0.30 0.90 0.00\n 4 1 0 {hydrogen}\n -----\n"
            " SCF Done: E(RHF) = -151.1\nOptimization completed.\nStationary point found.\n"
            " Frequencies -- 300.00 850.00 1250.00\n Frequencies -- 1380.00 3600.00 3660.00\n"
            "Temperature 320.00 Kelvin. Pressure 1.00 Atm.\n"
            f"Sum of electronic and thermal Free Energies= {gibbs}\n Normal termination of Gaussian 16\n"
        )
        outputs[name] = path.name

    params = dict(
        method="HF", basis="def2-SVP", temperature_k=320, reference="1atm", target="1atm",
        environment="gas", species={"peroxide": dict(role="minimum", charge=0, multiplicity=1,
                                                      smiles="OO", atomnos=[8, 8, 1, 1], rmsd_angstrom=0.1)},
    )
    request = dict(tool="chem_compute_research_orchestrate",
                   research_question="比较这两个已有气相构象的 Gaussian 日志在 320 K 的相对稳定性",
                   available_resources={"local_outputs": outputs, "parameters": params})
    preview = call(**request, execute=False)
    assert preview["status"] == "planned" and not preview["side_effects_executed"]
    assert len(preview["plan"]["steps"]) == 2, preview
    assert all(step["tool_name"] == "chem_compute_project_analyze" for step in preview["plan"]["steps"])

    def observe():
        reply = call(**request, execute=True)
        assert reply.get("analysis_status", reply["status"]) == "completed", reply
        listing = call(tool="chem_compute_project_tasks", view="results", task_ids=tasks)
        pins = {item["task_id"]: item["analysis_id"] for item in listing["tasks"]}
        return reply, [dict(task_id=name, analysis_id=pins[name], degeneracy=1) for name in tasks]

    def compare(members):
        return call(
            operation="reaction_free_energies", engine="gaussian",
            parameters=dict(
                ensemble_only=True, method="HF", basis="def2-SVP", temperature_k=320,
                reference="1atm", target="1atm", environment="gas",
                species={"peroxide": dict(role="minimum", charge=0, multiplicity=1,
                                           smiles="OO", atomnos=[8, 8, 1, 1], rmsd_angstrom=0.1,
                                           conformers=members)},
            ),
        )

    def signed_delta(reply):
        # Independently verify the sign from the two pinned files. This is not
        # a duplicate-geometry check or an ensemble population calculation.
        species = {}
        for step in reply["completed_steps"]:
            result = step["result"]
            name = result["task_id"]
            path = name + ".log"
            species[name] = dict(
                role="minimum", charge=0, multiplicity=1, atomnos=[8, 8, 1, 1],
                conformers=[dict(path=path, degeneracy=1, expected_sha256=result["output_identity"][path]["sha256"])],
            )
        report = call(
            operation="reaction_free_energies", engine="gaussian",
            parameters=dict(
                method="HF", basis="def2-SVP", temperature_k=320,
                reference="1atm", target="1atm", environment="gas", species=species,
                reactions=[dict(label="B minus A", reactants={tasks[0]: 1}, products={tasks[1]: 1})],
            ),
        )
        return report["reactions"][0]

    original, members = observe()
    replay = call(**request, execute=True)
    assert replay["reused_analysis_steps"] == tasks
    assert replay["conformer_comparison"] == original["conformer_comparison"]
    delta = signed_delta(original)
    assert delta["status"] == "complete", delta
    assert delta["delta_g_kj_mol"] == pytest.approx(-2.6255, abs=0.0001)
    report = compare(members)
    changed = root / "peroxide-b.log"
    changed.write_text(changed.read_text().replace("320.00", "298.15"))
    refreshed, updated = observe()
    assert refreshed["plan_id"] != original["plan_id"]
    assert refreshed["status"] == "blocked"
    assert refreshed["reused_analysis_steps"] == ["peroxide-a"]
    assert updated[1] != members[1]
    invalid = signed_delta(refreshed)
    assert invalid["status"] == "blocked" and "delta_g_kj_mol" not in invalid
    stale = compare(members)
    assert stale["conformers"][1]["reason"] == "task_analysis_identity_mismatch"
    if find_spec("rdkit") is None:
        assert report["status"] == "blocked" and not report["ensembles"]["peroxide"]["used"]
        for row in report["conformers"]:
            assert row["reason"] == "rdkit_required_for_conformer_geometry"
            assert row["sha256"] and "weight" not in row and "relative_g_kj_mol" not in row
        return
    comparison = original["conformer_comparison"]
    assert comparison["status"] == "complete", comparison
    lower, higher = comparison["ranking"]
    assert [lower["task_id"], higher["task_id"]] == tasks[::-1]
    assert lower["task_analysis_id"] == members[1]["analysis_id"]
    assert higher["relative_g_kj_mol"] == pytest.approx(2.6255, abs=0.0001)
    failed = refreshed["conformer_comparison"]
    assert failed["status"] == "blocked" and "ranking" not in failed
    assert failed["rejected"] == {"peroxide-b": "temperature_or_reference_pressure_mismatch"}
    assert failed["requested_temperature_k"] == 320 and failed["requested_pressure_atm"] == 1
    rejected = failed["source_evidence"]["peroxide-b"]
    assert rejected["observed_temperature_k"] == 298.15 and rejected["observed_pressure_atm"] == 1
    assert rejected["sha256"] == hashlib.sha256(changed.read_bytes()).hexdigest()
    assert "parameters_patch" not in failed and "320 K" in refreshed["next_action"]
    assert report["status"] == "complete", str(report["conformers"])
    first, second = report["conformers"]
    assert report["ensembles"]["peroxide"]["minimum_conformer_index"] == 1
    assert first["relative_g_kj_mol"] == pytest.approx(2.6255, abs=0.0001)
    assert second["relative_g_kj_mol"] == 0
    assert second["weight"] == pytest.approx(0.728455, abs=1e-6)
    assert report["scientifically_qualified"] is False
    partial = compare(updated)
    assert partial["status"] == "partial"
    assert partial["ensembles"]["peroxide"]["weight_scope"] == "accepted_only"
    wrong_temperature = partial["conformers"][1]
    assert wrong_temperature["reason"] == "temperature_or_reference_pressure_mismatch"
    assert "relative_g_kj_mol" not in wrong_temperature and "weight" not in wrong_temperature

    changed.write_text(changed.read_text().replace("298.15", "320.00"))
    restored = call(**request, execute=True)
    assert restored["reused_analysis_steps"] == ["peroxide-a"]
    assert restored["conformer_comparison"]["status"] == "complete"
    assert restored["conformer_comparison"]["ranking"][0]["sha256"] == lower["sha256"]


def test_research_orca_pair_selects_unique_printed_temperature_per_log(analysis):
    root, call = analysis
    outputs = {"rotamer-a": "rotamer-a.out", "rotamer-b": "rotamer-b.out"}
    for i, (path, hydrogen) in enumerate(zip(
        outputs.values(), ("1.76 -0.90 0.00", "1.76 0.30 0.85"), strict=True
    )):
        blocks = [
            f"THERMOCHEMISTRY AT {t}K\nTemperature ... {t} K\nPressure ... 1.00 atm\n"
            f"Final Gibbs free energy ... {g} Eh\n"
            for t, g in ((298.15, -151.005 + i * 0.005), (320.0, -151.0 - i * 0.001))
        ]
        if i:
            blocks.reverse()
        modes = [0] * 6 + [300, 850, 1250, 1380, 3600, 3660]
        (root / path).write_text(
            "! HF def2-SVP Opt Freq\nTotal Charge Charge .... 0\nMultiplicity Mult .... 1\n"
            "CARTESIAN COORDINATES (ANGSTROEM)\n----\n O 0.0 0.0 0.0\n O 1.46 0.0 0.0\n"
            f" H -0.30 0.90 0.00\n H {hydrogen}\n\n *** SCF CONVERGED AFTER 5 CYCLES ***\n"
            "THE OPTIMIZATION HAS CONVERGED\nFINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
            "FINAL SINGLE POINT ENERGY -151.1\nOPTIMIZATION RUN DONE\nVIBRATIONAL FREQUENCIES\n"
            + "".join(f"{j}: {f}.00 cm**-1\n" for j, f in enumerate(modes))
            + "NORMAL MODES\n" + "".join(blocks) + "****ORCA TERMINATED NORMALLY****\n"
        )

    def compare(t, **selection):
        params = dict(
            method="HF", basis="def2-SVP", temperature_k=t, reference="1atm", target="1atm",
            environment="gas", species={"peroxide": dict(role="minimum", charge=0, multiplicity=1,
                                                          smiles="OO", atomnos=[8, 8, 1, 1], rmsd_angstrom=0.1)},
            **selection,
        )
        # A different question has its own task authority over the same log pair.
        sources = {f"{key}-{t}": path for key, path in outputs.items()}
        reply = call(
            tool="chem_compute_research_orchestrate", execute=True,
            research_question=f"比较这两个已有气相构象的 ORCA 日志在 {t} K 的相对稳定性",
            available_resources={"local_outputs": sources, "parameters": params},
        )
        assert "conformer_comparison" in reply, reply.get("blockers")
        comparison = reply["conformer_comparison"]
        if comparison["status"] == "blocked":
            assert comparison["next_action"] == reply["next_action"]
        return comparison

    ambiguous = compare(320)
    assert ambiguous["status"] == "blocked" and "ranking" not in ambiguous
    assert ambiguous["requested_temperature_k"] == 320
    assert ambiguous["parameters_patch"] == {"select_thermal_by_temperature": True}
    assert "parameters_patch" in ambiguous["next_action"]
    for key, path in outputs.items():
        item = ambiguous["source_evidence"][f"{key}-320"]
        assert sorted(item["printed_temperatures_k"]) == [298.15, 320]
        assert item["sha256"] == hashlib.sha256((root / path).read_bytes()).hexdigest()
        assert item["vibrations"]["frequency_count"] == 6
    for t, expected, delta in [(320, "rotamer-b", 2.6255), (298.15, "rotamer-a", 13.1275)]:
        report = compare(t, **ambiguous["parameters_patch"])
        assert report["status"] == "complete", report
        lower, higher = report["ranking"]
        assert lower["task_id"] == f"{expected}-{t}"
        assert higher["relative_g_kj_mol"] == pytest.approx(delta, abs=0.0001)
        for row in report["ranking"]:
            block = row["thermal_block"]
            assert block["count"] == 2 and block["temperatures_k"][block["index"]] == t
            assert row["observed_temperature_k"] == t and row["observed_pressure_atm"] == 1
            assert row["sha256"] == hashlib.sha256((root / row["path"]).read_bytes()).hexdigest()

    path = root / outputs["rotamer-b"]
    original = path.read_text()
    # The second output has only one labelled table, at the requested T.
    single = original.split("THERMOCHEMISTRY AT 298.15K")[0] + "****ORCA TERMINATED NORMALLY****\n"
    path.write_text(single)
    mixed = compare(320)
    assert mixed["parameters_patch"] == {"select_thermal_by_temperature": True}
    assert compare(320, **mixed["parameters_patch"])["status"] == "complete"
    path.write_text(single.replace("1.00 atm", "2.00 atm"))
    wrong_pressure = compare(320, **mixed["parameters_patch"])
    assert wrong_pressure["source_evidence"]["rotamer-b-320"]["observed_pressure_atm"] == 2
    assert "ranking" not in wrong_pressure and "parameters_patch" not in wrong_pressure
    for temperature in ("298.15", "350.0"):
        path.write_text(original.replace("320.0", temperature))
        invalid = compare(320, select_thermal_by_temperature=True)
        assert invalid["status"] == "blocked" and "ranking" not in invalid
        assert invalid["rejected"] == {"rotamer-b-320": "orca_unique_matching_thermal_temperature_required"}

        assert "parameters_patch" not in invalid
        evidence = invalid["source_evidence"]["rotamer-b-320"]
        if temperature == "298.15":
            assert evidence["temperature_inventory_reason"] == "orca_unique_matching_thermal_temperature_required"
            assert "表头" in invalid["next_action"]
        else:
            assert evidence["printed_temperatures_k"] == [350.0, 298.15]
            assert "320 K" in invalid["next_action"] and "已有频率" in invalid["next_action"]

    path.write_text(original.split("VIBRATIONAL FREQUENCIES")[0] + "****ORCA TERMINATED NORMALLY****\n")
    no_modes = compare(320, select_thermal_by_temperature=True)
    assert no_modes["status"] == "blocked" and "parameters_patch" not in no_modes
    assert no_modes["rejected"] == {"rotamer-b-320": "orca_single_vibrational_block_required"}
    assert no_modes["source_evidence"]["rotamer-b-320"]["vibrations"]["status"] == "unavailable"
    assert "完整频率输出" in no_modes["next_action"] and "不要重投优化" in no_modes["next_action"]


def test_gaussian_offset_scan_binds_evaluated_interior_geometry_through_mcp(analysis):
    """Synthetic parser fixture, not a physical H2 energy."""
    from ase.io import read

    root, call = analysis
    path = root / "gaussian-offset-scan.log"
    rows = ["#p HF/STO-3G Opt=ModRedundant", "", "scan fixture", "", "Charge = 0 Multiplicity = 1"]
    values = [-0.54720 - i * 0.001 for i in range(1, 14)]
    values[6] = -0.56220
    for i, value in enumerate(values, 1):
        for distance, energy in [(0.60, -8222.0), (0.67 + i / 100, -8221 + value)]:
            rows.extend([
                " Standard orientation:", " -----", " Center Atomic Atomic Coordinates (Angstroms)",
                " Number Number Type X Y Z", " -----", " 1 1 0 0 0 0", f" 2 1 0 0 0 {distance:.5f}", " -----",
                f" SCF Done: E(RHF) = {energy:.8f} A.U.", f" Step number 1 on scan point {i} out of 13",
            ])
        rows.append(" Optimization completed.")
    rows.append(" Summary of Optimized Potential Surface Scan (add -8221.0 to energies):")
    for start in (1, 6, 11):
        ids = range(start, min(start + 5, 14))
        rows.extend([" ".join(map(str, ids)), " Eigenvalues -- " + "".join(f"{values[i-1]:.5f}" for i in ids),
                     " R1 " + " ".join(f"{0.67+i/100:.5f}" for i in ids)])
    text = "\n".join([*rows, " Normal termination of Gaussian 16", ""])
    path.write_text(text)
    args = dict(operation="import", engine="gaussian", source_path=path.name, parameters={"relaxed_scan": True})
    saved = call(**args, output_path="gaussian-scan.json")
    assert "path" in saved, saved
    result = call(operation="trajectory", path=saved["path"])
    frames = result["frames"]
    assert len(frames) == 13 and frames[-1]["energy_hartree"] == pytest.approx(-8221.56020, abs=1e-10)
    assert result["scan_source"]["offset_hartree"] == -8221
    assert frames[-1]["raw_hartree"] == pytest.approx(-0.56020)
    assert frames[-1]["relative_energy_ev"] == pytest.approx(-0.012 * 27.211385)
    lowest, = [frame for frame in frames if frame["lowest_sampled"]]
    assert (lowest["scan_point"], lowest["frame_index"]) == (7, 6)
    assert lowest["energy_hartree"] == pytest.approx(-8221.56220, abs=1e-10)
    chosen = call(operation="export_data", path=saved["path"], output_path="gaussian-low.extxyz", format="xyz",
                  parameters=dict(frame_index=lowest["frame_index"],
                                  optimization_candidate=dict(smiles="[H][H]", rmsd_angstrom=0.001)))
    assert chosen["frame_origins"][0]["scan_sample"]["scan_point"] == 7
    assert read(root / chosen["path"]).get_distance(0, 1) == pytest.approx(0.74)
    preview = call(**dict(chosen["candidate_preview_template"], engine="gaussian", output_stem="free-opt"))
    assert "selection" in preview and preview["review_only"]
    # No orientation for the final cycle of the minimum: the previous trial must not be used.
    start = text.rindex(" Standard orientation:", 0, text.index("-8221.56220000"))
    absent = text[:start] + text[text.index(" SCF Done:", start):]
    unrelaxed = text.split(" Summary of Optimized")[0] + (
        " Summary of the potential surface scan:\n N R1 Energy\n1 0.7 -1\n2 0.8 -2\n"
        " Normal termination of Gaussian 16\n"
    )
    for bad in (absent, unrelaxed, text.replace("-8221.56220000", "-8221.53000000"),
                text.replace("Optimization completed.", "Optimization stopped.", 1),
                text.replace("0.78000 0.79000 0.80000", "0.78000 0.79000")):
        assert bad != text
        path.write_text(bad)
        rejected = call(**args)
        assert rejected["status"] == "blocked" and "data" not in rejected, rejected


def test_research_mixed_output_inventory_keeps_independent_sources(analysis):
    """Synthetic OH jobs, damaged files and an unrelated archived Gaussian H2 Opt/Freq."""
    from pathlib import Path

    root, call = analysis
    gaussian, _, _ = _outputs("gaussian", "candidate-1")
    orca, _, end = _outputs("orca", "candidate-2")
    archive = Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log"
    logs = {}
    for label, text in {
        "a": gaussian[0], "b": orca[1], "c": gaussian[2], "d": " * O R C A *\n" + orca[0].replace(end, ""),
        "e": archive.read_text(), "f": "unidentified",
    }.items():
        logs[label] = f"old-{label}.log"
        (root / logs[label]).write_text(text)
    logs["g"] = "not-arrived.out"
    ambiguous = call(tool="chem_compute_research_orchestrate", research_question="这份分子计算日志还能复用吗?",
                     available_resources=dict(local_outputs=logs))
    assert "analysis_handoff" not in ambiguous
    plan = call(tool="chem_compute_research_orchestrate", execute=True,
                research_question="我有一批以前的分子计算,哪个文件能复用?", available_resources=dict(local_outputs=logs))
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    handoff = plan["analysis_handoff"]
    assert handoff["inventory_only"] and not handoff["comparison_performed"]
    sources = handoff["independent_sources"]
    assert sources["f"]["reason"] == "engine_unidentified"
    assert sources["g"]["reason"] == "local_log_unreadable"
    rows = {row["path"]: row for row in call(**handoff["summary_request"])["rows"]}
    opt, freq, sp, partial, h2 = (rows[logs[key]] for key in "abcde")
    assert opt["engine"] == "gaussian" and opt["optimization_converged"]
    assert opt["evidence"]["vibrations"]["status"] == "unavailable"
    assert freq["engine"] == "orca" and freq["evidence"]["vibrations"]["frequency_count"] == 1
    assert freq["evidence"]["thermochemistry"]["status"] == "partial"
    assert partial["reason"] == "normal_termination_pending" and "thermal_source" not in partial
    assert h2["segment"] == 1 and h2["evidence"]["geometry"]["state"] == [0, 1]
    assert sp["energy_selection"]["kind"] == "scf_reference" and sp["energy_hartree"] == -75
    correlated = dict(**sp["thermal_source"], engine="gaussian", level="MP2")
    row, = call(operation="output_summaries", parameters=dict(sources=[correlated]))["rows"]
    assert row["energy_hartree"] == -75.2 and row["sha256"] == sp["sha256"]


def test_discover_molecular_research_without_engine(analysis):
    _, call = analysis

    def found(question):
        result = call(tool="chem_compute_list_tools", query=question, detail="index")
        for row in result["tools"]:
            if row["name"] == "chem_compute_research_orchestrate":
                assert "构象" in row["description"] and "红外" in row["description"]
                return True
        return False

    assert found("我算了两个构象,哪个在室温更常见,现有数据够了吗")
    assert found("常温下构象占比怎么算")
    assert found("两份红外谱图的峰位不同,可能是什么原因?")
    assert found("红外光谱的位移怎么解释")
    assert not found("实验室室温怎么设置")
    assert not found("红外遥控器失灵怎么办")


def test_pyscf_anonymous_population_inventories_each_log_without_defaulting_conditions(analysis):
    from pathlib import Path

    root, call = analysis
    folder = Path(__file__).parent / "fixtures" / "pyscf"
    (root / "a.log").write_bytes((folder / "cis.txt").read_bytes())
    second = (folder / "trans.txt").read_text()

    def inventory(text):
        (root / "b.log").write_text(text)
        plan = call(tool="chem_compute_research_orchestrate", research_question="常温下构象占比怎么算?",
                    available_resources=dict(local_outputs={"a": "a.log", "b": "b.log"}))
        result = plan["analysis_handoff"]
        assert not result["comparison_performed"] and "gas_template" not in result
        assert result["reported_conditions"]["a"]["temperature_k"] == 298.15
        return result

    partial = inventory(second.replace("[INPUT] charge = 0", "").replace("temperature 298.1500 [K]", ""))
    assert partial["missing_or_ambiguous"] == ["environment", "charge", "temperature_k"]
    assert partial["reported_conditions"]["b"]["charge"] is None
    assert inventory(second.replace("charge = 0", "charge = 2"))["differing_conditions"] == ["charge"]
    solvent = inventory((folder / "trans-ddcosmo.txt").read_text())
    assert solvent["reported_conditions"]["b"]["method"] == "ddCOSMORHF"


def test_gas_population_and_ir_visibility_review_is_not_a_peak_ratio(analysis):
    from pathlib import Path

    root, call = analysis
    files = {"a": "cis.log", "b": "trans.log"}
    for path in files.values():
        archive = Path(__file__).parent / "fixtures" / "pyscf" / Path(path).with_suffix(".txt")
        (root / path).write_bytes(archive.read_bytes())

    def review(question):
        result = call(tool="chem_compute_research_orchestrate", research_question=question,
                      available_resources=dict(local_outputs=files))
        assert not result["side_effects_executed"]
        return result.get("analysis_handoff", {})

    for question in ("气相构象的平衡比例能预测吗,指纹区两支峰能看到吗?", "气相构象布居和红外峰谁更明显?"):
        route = review(question)
        assert route["gas_template"]["parameters"] == {"ensemble_only": True}
        assert route["missing_or_ambiguous"] == ["environment"] and not route["comparison_performed"]
        assert "spectroscopy_broaden_ir" in route["next_action"] and "热平衡" in route["next_action"]
    for question in ("气相红外指纹区峰强度比例如何?", "气相两个构象的红外峰分布是否不同?",
                     "水溶液中构象比例和气相红外差别大吗?"):
        assert "gas_template" not in review(question)

    question = "两种构象的红外哪一个峰最有区分度,实验上要看哪一段?"
    handoff = review(question)
    assert handoff["broadening_template"]["tool"] == "spectroscopy_broaden_ir"
    assert not handoff["intensities_verified"] and not handoff["comparison_performed"]
    for key, path in files.items():
        assert handoff["independent_sources"][key]["expected_sha256"] == hashlib.sha256((root / path).read_bytes()).hexdigest()
        assert len(handoff["reported_conditions"][key]["raw_cm1"]) == 9
    assert handoff["reported_conditions"]["a"]["raw_cm1"][2] == 1178.4561
    assert not review("不要读取文件," + question)
    log = root / files["a"]
    log.write_bytes(log.read_bytes().replace(b"1178.4561", b"1178.4561i"))
    changed = review(question)["reported_conditions"]
    assert "raw_cm1" not in changed["a"] and "reason" in changed["a"]
    assert changed["b"] == handoff["reported_conditions"]["b"]


def _formic_rrho_inputs(root):
    """PySCF 2.15.1 formic acid excerpts; host paths and iterative SCF chatter removed."""
    from pathlib import Path

    members = []
    for name, xyz in (
        ("trans", [(-0.024607810479, 0.061427649202), (1.294716992866, -0.031508365766),
                   (-0.630434753624, 1.076353448545), (-0.472366974436, -0.924860791220),
                   (1.662692545673, 0.848588059238)]),
        ("cis", [(-0.009921945764, 0.042533564155), (1.316820098298, -0.020388654619),
                 (-0.602601966409, 1.058020583924), (-0.497434662169, -0.932054156970),
                 (1.623138476043, -0.918111336490)]),
    ):
        log = root / (name + ".log")
        raw = (Path(__file__).parent / "fixtures" / "pyscf" / (name + ".txt")).read_bytes()
        log.write_bytes(raw)
        atoms = [[s, [x, y, 0]] for s, (x, y) in zip("COOHH", xyz, strict=True)]
        members.append(dict(path=log.name, expected_sha256=hashlib.sha256(raw).hexdigest(),
                            exit_code=0, degeneracy=1,
                            pyscf_fragment=dict(atom=atoms, unit="Angstrom", charge=0, spin=0)))
    spec = dict(smiles="C(O)=O", charge=0, multiplicity=1, atomnos=[6, 8, 8, 1, 1],
                rmsd_angstrom=0.1, role="minimum", conformers=members)
    return dict(temperature_k=298.15, method="RHF", basis="6-31g*", environment="gas",
                ensemble_only=True, reference="1atm", target="1atm", species=dict(formic=spec))


def test_single_peak_inventory_does_not_count_printed_vectors_as_dipoles(analysis):
    root, call = analysis
    trans, _ = _formic_rrho_inputs(root)["species"]["formic"]["conformers"]

    def inspect(peak):
        plan = call(tool="chem_compute_research_orchestrate", research_question=f"只想看{peak},已有结果够吗?还差几份?",
                    available_resources=dict(log_path=trans["path"]))
        assert not plan["side_effects_executed"]
        return plan["analysis_handoff"]

    unspecified = inspect("某个峰")
    assert not unspecified["spectrum_kind_confirmed"] and "inventory_template" not in unspecified
    handoff = inspect("4024 附近的红外峰")
    assert handoff["missing_single_points"] is None and not handoff["intensities_verified"]
    template = handoff["inventory_template"]
    assert template["sha256"] == {trans["path"]: trans["expected_sha256"]}
    assert template["frequency_source"]["fragment"] == trans["pyscf_fragment"]
    assert template["frequency_source"]["raw_cm1"][-1] == 4024.1557
    assert template["plan_dipoles"]["window_cm1"] == [4023.5, 4024.5]
    wider = inspect("4024 ± 10 cm⁻¹ 附近的红外峰")
    assert wider["inventory_template"]["plan_dipoles"]["window_cm1"] == [4014., 4034.]
    for peak in ("实测4024附近的红外峰", "4024和3320附近的红外峰", "4024 nm 附近的红外峰"):
        assert "plan_dipoles" not in inspect(peak)["inventory_template"]
    log = root / trans["path"]
    log.write_bytes(log.read_bytes().replace(b"4024.1557", b"4024.1557i"))
    assert "inventory_template" not in inspect("红外峰")


def test_gas_ir_temperature_reuse_checks_the_original_symmetry_and_new_weights(analysis):
    root, call = analysis
    params = _formic_rrho_inputs(root)
    a, b = params["species"]["formic"]["conformers"]
    files = {"left": b["path"], "right": a["path"]}

    def review(question="做 350 K 的气相红外预测,已有 298 K 结果,还需补算什么?"):
        plan = call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources=dict(local_outputs=files))
        assert not plan["side_effects_executed"]
        return plan.get("analysis_handoff", {})

    route = review()
    assert not route["comparison_performed"] and "equilibrium_scenario" in route["next_action"]
    assert route["reported_conditions"]["left"]["temperature_k"] == 298.15
    assert route["reported_conditions"]["right"]["rotational_symmetry_number"] == 1
    request = route["gas_template"]
    request["parameters"].update(params)
    old = call(**request)
    request["parameters"].update(temperature_k=350, **route["temperature_change_options"])
    new = call(**request)
    assert new["status"] == "complete" and old["analysis_id"] != new["analysis_id"]
    assert new["conformers"][1]["weight"] > old["conformers"][1]["weight"]
    assert "gas_template" not in review("想沿用气相 298 K 结果在水溶液中预测 350 K 红外峰。")
    log = root / a["path"]
    raw = log.read_bytes()
    log.write_bytes(raw.replace(b"Symmetry number 1", b"Symmetry number 2"))
    a["expected_sha256"] = review()["member_templates"]["right"]["expected_sha256"]
    assert call(**request)["conformers"][0]["reason"] == "pyscf_rrho_cannot_reproduce_source_totals"
    log.write_bytes(raw.replace(b"Symmetry number 1", b""))
    missing = review()
    assert "rotational_symmetry_number" in missing["missing_or_ambiguous"]
    assert "temperature_change_options" not in missing and "gas_template" not in missing


def test_conditional_ir_reopens_population_and_matches_reversed_sticks(analysis):
    root, call = analysis
    params = _formic_rrho_inputs(root)
    members = params["species"]["formic"]["conformers"]
    plan = call(tool="chem_compute_research_orchestrate",
                research_question="甲酸在气相的两个构象,室温下主要看得到哪些红外峰?",
                available_resources=dict(local_outputs={"a": members[1]["path"], "b": members[0]["path"]}))
    assert not plan["side_effects_executed"]
    route = plan["analysis_handoff"]
    assert not route["intensities_verified"] and not route["population_inferred"]
    assert "正负位移偶极" in route["next_action"] and "不是强度" in route["next_action"]
    request = route["gas_template"]
    request["parameters"].update(params)  # 298.15 K and hypothetical unit degeneracies.
    population = call(**request)
    for k, row in zip(("b", "a"), population["conformers"], strict=True):
        assert route["member_templates"][k]["expected_sha256"] == row["sha256"]
        assert route["reported_conditions"][k]["raw_cm1"] == row["frequencies_cm1"]
    sources, sticks = [], []
    # Real thermal excerpts, synthetic mode receipts for the file join only.
    for i, (member, entry) in enumerate(zip(members, population["conformers"], strict=True)):
        path = root / f"mode-{i}.json"
        freq = entry["frequencies_cm1"]
        path.write_text(json.dumps(dict(method="RHF", basis="6-31g*", final=member["pyscf_fragment"],
                                        frequencies_cm1=freq, converged=True)))
        sources.append(path.name)
        stick = root / f"stick-{i}.json"
        area = 4+i
        height = area / (4 * math.sqrt(math.pi / (4 * math.log(2))))
        stick.write_text(json.dumps(dict(
            scope="selected_mode_only", total_modes=len(freq), normalized=False, population_weighted=False,
            area_unit="km/mol", model=dict(method="RHF", basis="6-31g*", charge=0, spin=0),
            sha256={"mode": hashlib.sha256(path.read_bytes()).hexdigest(), **{str(j): str(j)*64 for j in range(3)}},
            lines=[dict(mode_1based=1, frequency=freq[0], km_mol=area)],
            broaden_arguments=dict(fwhm=4, peaks=[dict(frequency=freq[0], intensity=height)]),
        )))
        sticks.append(stick.name)
    broadening = route["broadening_template"]
    scenario = broadening["arguments"]["equilibrium_scenario"]
    scenario.update(parameters=params, analysis_id=population["analysis_id"], mode_sources=sources)

    def preview(**extra):
        return call(tool=broadening["tool"], project_root=str(root), computed_ir_files=sticks[::-1],
                    **broadening["arguments"], x_min=100, x_max=900, fwhm=20, **extra)["result"]

    result = preview()
    assert not result["population_inferred"] and "equal_amounts_preview" not in result
    second, first = result["equilibrium_scenario"]["rows"]
    for line, row, area in zip([first, second], population["conformers"], [4, 5], strict=True):
        assert line["thermal_sha256"] == row["sha256"]
        assert line["weighted_km_mol"] == pytest.approx(area*row["weight"])
    question = "实验红外多出了一个峰,能不能用两套旧构象日志判断哪个构象贡献更大?"
    review = call(tool="chem_compute_research_orchestrate", research_question=question,
                  available_resources=dict(local_outputs={"a": members[1]["path"], "b": members[0]["path"]}))
    handoff = review["analysis_handoff"]
    assert not handoff["intensities_verified"] and "environment" in handoff["missing_or_ambiguous"]
    assert "window_cm1" in handoff["next_action"] and "唯一归属" in handoff["next_action"]
    scenario["window_cm1"] = [second["wavenumber_cm1"] - 10, second["wavenumber_cm1"] + 10]
    band = preview()
    assert "selected_mode_window_not_experimental_assignment" in band["warnings"]
    line = band["equilibrium_scenario"]["rows"][0]
    assert line["window_km_mol"] == pytest.approx(0.76096810855 * second["weighted_km_mol"], rel=1e-8, abs=0)
    assert band["equilibrium_scenario"]["window_cm1"] == scenario["window_cm1"]
    scenario["window_cm1"] = [500, 300]
    assert preview()["blockers"] == ["ascending_window_inside_ir_grid_required"]
    del scenario["window_cm1"]
    assert preview(equal_amounts_preview=True)["status"] == "BLOCK"
    del members[0]["degeneracy"]
    assert preview()["blockers"] == ["two_conformers_with_explicit_degeneracies_required"]
    members[0]["degeneracy"] = 2
    assert preview()["blockers"] == ["complete_population_and_original_analysis_id_required"]
    members[0]["degeneracy"] = 1
    (root / sources[0]).write_bytes((root / sources[1]).read_bytes())
    assert preview()["status"] == "BLOCK"


def test_pyscf_gas_rrho_uses_native_final_geometry_and_modes(analysis):
    root, call = analysis
    params = _formic_rrho_inputs(root)
    spec = params["species"]["formic"]
    members = spec["conformers"]
    log = root / members[1]["path"]
    raw = log.read_bytes()
    atoms = members[1]["pyscf_fragment"]["atom"]

    def review(**changes):
        return call(operation="reaction_free_energies", engine="pyscf", parameters={**params, **changes})

    # Reuse real geometries as candidate data. A repeated frame isn't another
    # independent input or evidence for adding a degeneracy factor.
    xyz_file = root / "formic-starts.xyz"
    xyz_file.write_text("".join(
        "5\nformic\n" + "".join(f"{s} {x} {y} {z}\n" for s, (x, y, z) in m["pyscf_fragment"]["atom"])
        for m in [*members, members[0]]
    ))
    question = dict(tool="chem_compute_research_orchestrate", execute=True,
                    research_question="这两种构象放到水里,稳定顺序还一样吗?")
    logs = {m["path"].split(".")[0]: m["path"] for m in members}
    plan = call(**question, available_resources=dict(source_path=xyz_file.name, local_outputs=logs))
    handoff = plan["analysis_handoff"]
    assert not plan["side_effects_executed"] and not handoff["comparison_performed"]
    assert "1 atm 转 1 M 不是溶剂化" in handoff["next_action"]
    for member in members:
        pin = handoff["independent_sources"][member["path"].split(".")[0]]
        assert pin["expected_sha256"] == member["expected_sha256"] and pin["path"] == member["path"]
    preview = handoff["geometry_template"]
    assert preview.pop("parameters") == {"review_only": True}
    settings = dict(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=0.1, symmetry_aware=True,
                    review_only=True, expected_sha256=hashlib.sha256(xyz_file.read_bytes()).hexdigest())
    geometry = call(**preview, parameters=settings)
    assert geometry["selection"]["frame_indices"] == [0, 1] and geometry["review_only"]
    start, other, duplicate = geometry["candidates"]
    assert start["pyscf_start"]["spin"] == 0 and start["pyscf_start"]["unit"] == "Angstrom"
    assert other["pyscf_start"]["atom"][-1][1][1] == pytest.approx(-0.918111337)
    assert "pyscf_start" not in duplicate and start["degeneracy"] is None
    assert call(**preview, parameters=dict(settings, review_only=False))["status"] == "blocked"
    assert call(**preview, parameters=dict(settings, expected_sha256="f"*64))["status"] == "blocked"

    ambient = call(tool="chem_compute_research_orchestrate", execute=True,
                   research_question="我算了两个构象,哪个在室温更常见,现有数据够了吗",
                   available_resources=dict(local_outputs=logs))
    assert not ambient["side_effects_executed"] and not ambient["plan"]["steps"]
    inventory = ambient["analysis_handoff"]
    assert inventory["independent_sources"] == handoff["independent_sources"]
    assert "recompute_rrho_at_temperature" in inventory["next_action"]
    template = inventory["gas_template"]
    assert template["parameters"] == {"ensemble_only": True}
    assert inventory["reported_conditions"]["cis"] == dict(
        charge=0, spin=0, pressure_pa=101325, temperature_k=298.15, method="RHF", basis="6-31g*", environment=None)
    assert inventory["missing_or_ambiguous"] == ["environment"]
    template["parameters"].update({k: v for k, v in params.items() if k != "environment"})
    assert call(**template)["status"] == "blocked"
    template["parameters"]["environment"] = "gas"
    result = call(**template)
    assert result["status"] == "complete" and not result["scientifically_qualified"], result
    first, second = result["conformers"]
    assert first["weight"] + second["weight"] == pytest.approx(1)
    assert first["relative_g_kj_mol"] == 0 and first["weight"] > .9999
    gas = handoff["gas_template"]
    gas["parameters"].update(params, target="1M")
    assert call(**gas)["conformers"][1]["relative_g_kj_mol"] == pytest.approx(second["relative_g_kj_mol"])
    assert review(environment="Water")["status"] == "blocked"
    # Native dump_thermo rounds each total to 1e-5 Eh. Compare with full precision.
    assert second["relative_g_kj_mol"] == pytest.approx(24.53408246, abs=0.027)
    assert second["segment"]["printed_input_check"] == "matched"
    assert min(second["frequencies_cm1"]) == pytest.approx(517.2204)
    members.append(members[0])
    duplicate = review()
    assert duplicate["ensembles"]["formic"]["used"] == 2
    assert duplicate["conformers"][-1]["reason"] == "duplicate_optimized_geometry"
    members.pop()
    assert review(temperature_k=310)["status"] == "blocked"
    target = dict(temperature_k=320, recompute_rrho_at_temperature=True)
    plan = call(tool="chem_compute_research_orchestrate", execute=True,
                research_question="我手里有两个构象各自完整的同温频率输出,怎样得到气相平衡比例并换温复查?",
                available_resources=dict(local_outputs={"a": members[1]["path"], "b": members[0]["path"]}))
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    route = plan["analysis_handoff"]
    assert not route["comparison_performed"] and route["missing_or_ambiguous"] == ["environment"]
    # Match archived input/exit receipts to the pinned file, not order or label.
    request = route["gas_template"]
    pinned = {m["expected_sha256"]: m for m in route["member_templates"].values()}
    entries = [dict(pinned[m["expected_sha256"]], pyscf_fragment=m["pyscf_fragment"],
                    exit_code=m["exit_code"], degeneracy=m["degeneracy"]) for m in members]
    request["parameters"].update(params, species=dict(formic=dict(spec, conformers=entries)))
    original = call(**request)
    assert original["conformers"][1]["weight"] == pytest.approx(5.05685283e-5, rel=1e-5)
    request["parameters"].update(target)
    warmer = call(**request)
    a, b = warmer["conformers"]
    assert warmer["status"] == "complete" and not warmer["scientifically_qualified"]
    assert b["observed_temperature_k"] == 298.15 and b["printed_g_hartree"] == second["printed_g_hartree"]
    assert b["recomputed_rrho"]["temperature_k"] == 320
    assert b["recomputed_rrho"]["source_g_hartree"] == pytest.approx(-188.738529905, abs=1e-8)
    # Independent PySCF thermo.thermo with the original unrounded freq_au; no new SCF/Hessian.
    assert a["g_hartree"] == pytest.approx(-188.749943119, abs=1e-8)
    assert b["h_hartree"] == pytest.approx(-188.709999388, abs=1e-8)
    assert b["relative_g_kj_mol"] == pytest.approx(24.5126654, abs=2e-5)
    # Independent two-state 1/(1+exp(deltaG/RT)), unit degeneracies.
    assert b["weight"] == pytest.approx(9.97132286e-5, rel=1e-5)
    assert b["sha256"] == second["sha256"] and b["stationary_identity"] == second["stationary_identity"]
    assert review(**target, target="1M")["status"] == "blocked"
    assert review(**target, basis="6-31g")["status"] == "blocked"
    assert review(**target, species=dict(formic=dict(spec, charge=1)))["status"] == "blocked"
    members[1]["degeneracy"] = 2
    x, y = review(**target)["conformers"]
    assert y["weight"] / x["weight"] == pytest.approx(2 * b["weight"] / a["weight"])
    members[1]["degeneracy"] = 1
    # An actual copied minimum and a synthetic imaginary-mode control,
    # not a claim that the latter is a verified TS.
    copy = root / "copy.log"
    copy.write_bytes((root / members[0]["path"]).read_bytes())
    imaginary = root / "imaginary.log"
    imaginary.write_bytes(copy.read_bytes().replace(b"691.7038", b"691.7038i"))
    files = {**logs, "copy": copy.name, "imaginary": imaginary.name}
    plan = call(tool="chem_compute_research_orchestrate", execute=True,
                research_question="一批已收敛的气相频率文件,有一个极小值重复导出,另有一份是过渡态,不同温度下布居如何?",
                available_resources=dict(local_outputs=files))
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    route = plan["analysis_handoff"]
    batch = route["gas_template"]
    inputs = [dict(pin, pyscf_fragment=members[1 if label == "cis" else 0]["pyscf_fragment"],
                   exit_code=0, degeneracy=1) for label, pin in route["member_templates"].items()]
    batch["parameters"].update(params, species=dict(formic=dict(spec, conformers=inputs)))
    for changes, expected in (({}, second), (target, b)):
        batch["parameters"].update(changes)
        partial = call(**batch)
        assert partial["status"] == "partial" and partial["ensembles"]["formic"]["used"] == 2
        rows = {r["path"]: r for r in partial["conformers"]}
        assert rows["cis.log"]["weight"] == pytest.approx(expected["weight"])
        assert rows[copy.name]["reason"] == "duplicate_optimized_geometry"
        assert rows[imaginary.name]["reason"] == "pyscf_imaginary_mode_not_minimum"
        assert all("weight" not in rows[path] for path in (copy.name, imaginary.name))
    # Contradictory declarations for exactly the same calculation cannot
    # be settled by which copy was encountered first.
    next(item for item in inputs if item["path"] == copy.name)["degeneracy"] = 2
    for _ in range(2):
        unresolved = call(**batch)
        assert unresolved["status"] == "blocked"
        assert any(r.get("reason") == "conflicting_duplicate_degeneracy" for r in unresolved["conformers"])
        assert all("weight" not in r for r in unresolved["conformers"])
        inputs.reverse()
    # A tampered rotational symmetry number no longer reproduces the original RRHO totals.
    log.write_bytes(raw.replace(b"Symmetry number 1", b"Symmetry number 2"))
    members[1]["expected_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    assert review(**target)["conformers"][1]["reason"] == "pyscf_rrho_cannot_reproduce_source_totals"
    log.write_bytes(raw)
    members[1]["expected_sha256"] = hashlib.sha256(raw).hexdigest()
    assert review(basis="6-31g")["status"] == "blocked"
    members[1]["pyscf_fragment"] = members[0]["pyscf_fragment"]
    assert review()["conformers"][1]["reason"] == "pyscf_input_geometry_mismatch"
    members[1]["pyscf_fragment"] = dict(atom=atoms, unit="Angstrom", charge=0, spin=0)
    log.write_bytes(raw + b"\n")
    assert review()["conformers"][1]["reason"] == "stationary_source_revision_mismatch"
    text = raw.decode()
    for invalid in (
        text.replace("101325.00", "100000.00"),
        text.replace("alpha-beta = 2S) = 0", "alpha-beta = 2S) = 2"),
        text.replace("method = RHF", "method = UHF"),
        text.split("unit = Eh/Bohr")[0],
        text.split("Mode ")[0] + "temperature " + text.split("temperature ")[1],
    ):
        assert invalid != text
        log.write_text(invalid)
        members[1]["expected_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
        result = review()
        assert result["status"] == "partial" and "weight" not in result["conformers"][1], result


def test_gaussian_scan_peak_candidates_and_interrupted_return(analysis):
    """Synthetic H2 parser fixture with a turnaround, not a barrier or a TS."""
    from ase.io import read

    root, call = analysis
    path = root / "out-and-back.log"
    rows = ["#p HF/STO-3G Opt=ModRedundant", "", "scan fixture", "", "Charge = 0 Multiplicity = 1"]
    axis = [0.69, 0.71, 0.73, 0.75, 0.77, 0.75, 0.73, 0.71, 0.69]
    values = [-1.11, -1.05, -1.13, -1.10, -1.01, -1.10, -1.12, -1.04, -1.14]
    for i, (r, e) in enumerate(zip(axis, values, strict=True), 1):
        for step, (distance, energy) in enumerate([(0.6, -1.5), (r, e)], 1):
            rows.extend([
                " Standard orientation:", " -----", " Center Atomic Atomic Coordinates (Angstroms)",
                " Number Number Type X Y Z", " -----", " 1 1 0 0 0 0", f" 2 1 0 0 0 {distance:.5f}", " -----",
                f" SCF Done: E(RHF) = {energy:.8f} A.U.", f" Step number {step} on scan point {i} out of 9",
            ])
        rows.append(" Optimization completed.")
    partial = "\n".join([*rows[:-1], " Standard orientation:", " ----"])
    rows.extend([" Summary of Optimized Potential Surface Scan", " 1 2 3 4 5 6 7 8 9",
                 " Eigenvalues -- " + " ".join(map(str, values)), " R1 " + " ".join(map(str, axis)),
                 " Normal termination of Gaussian 16", ""])
    args = dict(operation="import", engine="gaussian", source_path=path.name, parameters={"relaxed_scan": True})
    for label, text in (("full", "\n".join(rows)), ("partial", partial)):
        path.write_text(text)
        saved = call(**args, output_path=label+".json")
        assert "path" in saved, saved
        view = call(operation="trajectory", path=saved["path"], parameters={"coordinate": [0, 1]})
        assert "scan_peak_review" in view, view
        review = view["scan_peak_review"]
        assert review["status"] == "sampled_only_not_transition_state_or_minima"
        brackets = review["brackets"]
        if label == "full":
            assert [(b["peak"]["scan_point"], b["direction"]) for b in brackets] == [(2,"increasing"),(8,"decreasing")]
            assert call(operation="trajectory", path=saved["path"])["scan_peak_review"]["brackets"] == brackets
        else:
            assert len(view["frames"]) == 8 and view["scan_source"]["normal_termination"] is False
            assert view["scan_source"]["completed_prefix"] == 8
            assert [b["peak"]["scan_point"] for b in brackets] == [2]
        for side, point in (("before", 1), ("after", 3)):
            sample = brackets[0][side]
            assert sample["scan_point"] == point and sample["frame_index"] == point-1
            chosen = call(operation="export_data", path=saved["path"], output_path=f"{label}-{side}.extxyz",
                          format="xyz", parameters=dict(frame_index=sample["frame_index"],
                          optimization_candidate=dict(smiles="[H][H]", rmsd_angstrom=0.001)))
            assert "path" in chosen, chosen
            assert chosen["frame_origins"][0]["scan_sample"]["scan_point"] == point
            assert read(root / chosen["path"]).get_distance(0, 1) == pytest.approx(axis[point-1])
            if label == "partial":
                assert chosen["frame_origins"][0]["scan_sample"]["normal_termination"] is False
            plan = dict(chosen["candidate_preview_template"], engine="gaussian", output_stem=f"{label}-{side}")
            preview = call(**plan)
            assert preview["review_only"] and "selection" in preview
            plan["parameters"].update(selection=preview["selection"], review_only=False,
                                      route="# HF/STO-3G Opt", nprocshared=1, memory="512MB")
            prepared = call(**plan)
            assert "candidates" in prepared, prepared
            deck = (root / prepared["candidates"][0]["artifact"]["path"]).read_text()
            assert "0 1\n" in deck and str(axis[point-1]) in deck and "ModRedundant" not in deck
    path.write_text(partial.replace("point 2 out", "point 3 out"))
    assert call(**args)["status"] == "blocked"


def test_gaussian_scan_peak_to_orca_optimization_review(analysis):
    """Synthetic E-1,2-difluoroethene scan and ORCA logs, not a physical energy profile."""
    root, call = analysis
    smiles = "F/C=C/F"

    def xyz(d, flip=1):
        return [(-d - 0.67, 1.16, 0), (-d, 0, 0), (d, 0, 0), (d + 0.67, -1.16 * flip, 0),
                (-d - 0.54, -0.935, 0), (d + 0.54, 0.935 * flip, 0)]

    numbers = [9, 6, 6, 9, 1, 1]
    rows = ["#p HF/def2SVP Opt=ModRedundant", "", "scan fixture", "", "Charge = 0 Multiplicity = 1"]
    for i, (d, e) in enumerate([(0.64, -275.111), (0.66, -275.1), (0.68, -275.112)], 1):
        rows.extend([" Standard orientation:", " -----", " Center Atomic Atomic Coordinates (Angstroms)",
                     " Number Number Type X Y Z", " -----"])
        for j, (n, (x, y, z)) in enumerate(zip(numbers, xyz(d), strict=True), 1):
            rows.append(f" {j} {n} 0 {x} {y} {z}")
        rows.extend([" -----", f" SCF Done: E(RHF) = {e:.8f} A.U.", f" Step number 1 on scan point {i} out of 3",
                     " Optimization completed."])
    rows.extend([" Summary of Optimized Potential Surface Scan", " 1 2 3",
                 " Eigenvalues -- -275.11100 -275.10000 -275.11200", " R1 1.28 1.32 1.36",
                 " Normal termination of Gaussian 16", ""])
    (root / "e.log").write_text("\n".join(rows))
    saved = call(operation="import", engine="gaussian", source_path="e.log", output_path="e.json",
                 parameters={"relaxed_scan": True})
    assert "path" in saved, saved
    view = call(operation="trajectory", path=saved["path"], parameters={"coordinate": [1, 2]})
    (bracket,) = view["scan_peak_review"]["brackets"]
    assert [bracket[key]["scan_point"] for key in ("before", "peak", "after")] == [1, 2, 3]
    opts = _example("orca", "optimized_inputs")["parameters"]
    del opts["optimization_source"]
    opts.update(smiles=smiles, charge=0, multiplicity=1, geometry_review={"rmsd_angstrom": 0.01})

    def geometry(flip):
        return "".join(f" {el} {x} {y} {z}\n" for el, (x, y, z) in zip("FCCFHH", xyz(0.665, flip), strict=True))

    sources = []
    for side in ("before", "after"):
        params = dict(
            frame_index=bracket[side]["frame_index"], optimization_candidate=dict(smiles=smiles, rmsd_angstrom=0.001)
        )
        transfer = call(
            operation="export_data", path=saved["path"], format="xyz", output_path=side + ".extxyz", parameters=params
        )
        assert "candidate_preview_template" in transfer, transfer
        plan = dict(transfer["candidate_preview_template"], engine="orca", output_stem=side)
        preview = call(**plan)
        assert "selection" in preview, preview
        plan["parameters"].update(
            review_only=False, selection=preview["selection"], keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512
        )
        jobs = call(**plan)
        assert "candidates" in jobs, jobs
        (job,) = jobs["candidates"]
        deck = (root / job["artifact"]["path"]).read_text()
        assert deck.startswith("! HF def2-SVP Opt\n")
        assert ("C -0.640000" if side == "before" else "C -0.680000") in deck
        assert job["candidate_id"] in deck and "* xyz 0 1" in deck and "Scan" not in deck
        # Both starting guesses collapse to the same E geometry. Only the adversarial
        # isomer record moves the terminal F and H to the opposite side of the bond.
        opt = (
            f"! HF def2-SVP Opt\n# {job['candidate_id']}\nTotal Charge Charge .... 0\nMultiplicity Mult .... 1\n"
            f"CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n{geometry(1)}\n"
            " *** SCF CONVERGED AFTER 5 CYCLES ***\n Expectation value of <S**2> : 0.0000\n"
            "THE OPTIMIZATION HAS CONVERGED\nFINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
            "FINAL SINGLE POINT ENERGY -275.12\nOPTIMIZATION RUN DONE\n****ORCA TERMINATED NORMALLY****\n"
        )
        logs = {side: opt}
        if side == "after":
            logs.update(
                isomer=opt.replace(geometry(1), geometry(-1)),
                spin=opt.replace("Mult .... 1", "Mult .... 3").replace("0.0000", "2.0000"),
                charge=opt.replace("Charge .... 0", "Charge .... 2"),
                swapped=opt.replace(job["candidate_id"], sources[0]["candidate_id"]),
            )
        for name, text in logs.items():
            (root / (name + ".out")).write_text(text)
            sources.append(dict(engine="orca", level="FINAL", candidate_id=job["candidate_id"], path=name + ".out"))
    summary = call(
        operation="output_summaries",
        output_stem="opt-next",
        parameters=dict(sources=sources, detail="compact", optimization_review={"orca": opts}),
    )
    assert summary["optimization_counts"] == dict(ready=2, blocked=4)
    assert summary["geometry_review"]["orca"]["representative_outputs"] == [1]
    assert sources[0]["candidate_id"] != sources[1]["candidate_id"]
    rows = summary["rows"]
    assert [r["status"] for r in rows[2:5]] == ["available"] * 3
    assert [r["optimization"]["reason"] for r in rows[2:]] == [
        "candidate_stereochemistry_changed",
        "optimization_electronic_state_mismatch",
        "optimization_electronic_state_mismatch",
        "candidate_title_missing_or_mismatched",
    ]
    assert all("followup_request" not in r["optimization"] for r in rows[2:])


def test_orca_temperature_review_from_saved_frequency_receipt(analysis):
    """Synthetic two-geometry inventory: no new jobs or inferred thermochemistry."""
    root, call = analysis
    stem = "orca-temp-bridge"
    planned, sources, policy = _partial_panel(root, call, "orca", suffix="-temp-bridge-source")
    low, _, _ = _frequency_plan(call, "orca", planned, stem)

    def archive(label):
        saved = call(operation="output_summaries", output_path=f"{stem}-{label}.json", parameters=dict(
            sources=sources[2::-2], detail="compact", include_thermal_sources=True,
            followup_review=dict(policy, candidates=low)))
        assert saved["followup_status"] == "linked", saved
        study = saved["ensemble_templates"]["thermal"]
        settings = study["parameters"]
        settings.update(reference="1atm", target="1atm", temperature_k=400.0)
        settings["species"]["molecule"]["rmsd_angstrom"] = 0.001
        return study

    first = call(operation="reaction_free_energies", **archive("one"))
    assert first["status"] == "blocked"
    for row in first["conformers"]:
        review = row["temperature_review"]
        assert review["printed_temperatures_k"] == [298.15]
        assert "无需重跑优化" in review["next_action"] and "weight" not in row

    for i, spec in enumerate(sources[::2]):
        path = root / spec["path"]
        t = 400 + 30 * i
        path.write_text(path.read_text().replace(
            "Temperature ... 298.15 K",
            f"THERMOCHEMISTRY AT {t}.0K\nTemperature ... {t}.0 K\nPressure ... 1.00 atm\n"
            "Final Gibbs free energy ... -74.96 Eh\nTHERMOCHEMISTRY AT 298.15K\nTemperature ... 298.15 K",
        ))
    study = archive("two")
    p = study["parameters"]
    p["temperature_k"] = 298.15
    before = call(operation="reaction_free_energies", **study)
    assert before["status"] == "blocked"
    p.update(before["conformers"][0]["temperature_review"]["parameters_patch"])
    assert call(operation="reaction_free_energies", **study)["status"] == "complete"
    p["temperature_k"] = 400.0
    present, missing = call(operation="reaction_free_energies", **study)["conformers"]
    assert present["status"] == "used" and present["observed_temperature_k"] == 400
    assert missing["reason"] == "orca_unique_matching_thermal_temperature_required"
    review = missing["temperature_review"]
    assert review["printed_temperatures_k"] == [430, 298.15] and review["frequency_count"] == 1
    assert "400 K" in review["next_action"] and "parameters_patch" not in review
    assert "weight" not in missing and "g_hartree" not in missing
    parent = root / missing["optimization"]["path"]
    parent.write_text(parent.read_text() + "\n")
    stale = call(operation="reaction_free_energies", **study)["conformers"][1]
    assert stale["reason"] == "optimization_source_revision_mismatch" and "temperature_review" not in stale


def test_research_negative_mode_to_two_trial_optimizations(analysis):
    """Synthetic distorted water for plumbing, not evidence of two water conformers."""
    from packages.chem_compute_gaussian.tests.test_geometry_convergence import TABLE
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        STATIONARY,
        frame,
    )

    root, call = analysis
    outputs = {}
    for i, x in enumerate((-0.24, -0.27)):
        geometry = (frame(x).replace("1 6 0 0 0 0", "1 8 0 0 0 0")
                    .replace("2 7 0 2.8", "2 1 0 0.96").replace("0.2 0", "0.93 0"))
        modes = MODES.replace("1   6 ", "1   8 ").replace("2   7 ", "2   1 ")
        if i:
            modes = modes.replace("-100.00", "100.00")
        text = (" #p HF/STO-3G Opt Freq\n -----\n" + STATE + geometry + ENERGY + " Step number 1\n" + TABLE + STATIONARY + modes
                + "Temperature 320.00 Kelvin. Pressure 1.00 Atm.\nSum of electronic and thermal Free Energies= -91.4\n" + END)
        name = f"mode-water-{i}"
        outputs[name] = name + ".log"
        (root / outputs[name]).write_text(text)

    params = dict(method="HF", basis="STO-3G", temperature_k=320, reference="1atm", target="1atm",
                  environment="gas", species={"water": dict(role="minimum", charge=0, multiplicity=1,
                                                           smiles="O", atomnos=[8, 1, 1], rmsd_angstrom=0.001)})
    result = call(tool="chem_compute_research_orchestrate", execute=True,
                  research_question="比较这两个已有气相构象的 Gaussian 日志在 320 K 的相对稳定性",
                  available_resources={"local_outputs": outputs, "parameters": params})
    comparison = result["conformer_comparison"]
    assert comparison["status"] == "blocked" and "ranking" not in comparison
    assert "虚频" in result["next_action"]
    evidence = comparison["source_evidence"]["mode-water-0"]
    assert evidence["vibrations"]["imaginary_modes"] == [{"mode_index": 0, "frequency_cm1": -100.0}]
    review = comparison["imaginary_review_request"]
    (row,) = call(**review)["rows"]
    assert row["task_analysis_id"] == evidence["analysis_id"]
    (mode,) = row["imaginary_review"]["modes"]
    assert "leading_atoms" in mode, row["imaginary_review"]
    assert mode["leading_atoms"][0]["source_atom_index"] == 2
    motion = mode["vibration_request"]
    motion["parameters"]["amplitude_angstrom"] = 0.08
    scene = call(**motion, output_path="review-water.json")
    trials = call(operation="export_data", path=scene["path"], format="xyz", output_path="both-water.extxyz",
                  parameters={"mode_extrema": True})
    assert [o["signed_amplitude_angstrom"] for o in trials["frame_origins"]] == [0.08, -0.08]
    plan = dict(trials["candidate_preview_template"], engine="gaussian", output_stem="adjust-water")
    plan["parameters"].update(smiles="O", rmsd_angstrom=0.001)
    preview = call(**plan)
    plan["parameters"].update(review_only=False, selection=preview["selection"], route="# HF/STO-3G Opt",
                              nprocshared=1, memory="512MB")
    jobs = call(**plan)["candidates"]
    assert len(jobs) == 2
    for job, x in zip(jobs, ["-0.160000", "-0.320000"], strict=True):
        deck = (root / job["artifact"]["path"]).read_text()
        assert x in deck and "HF/STO-3G Opt" in deck and "0 1\n" in deck
    path = root / outputs["mode-water-0"]
    path.write_text(path.read_text() + "\n")
    assert call(**review)["rows"][0]["imaginary_review"]["status"] == "blocked"


def test_gaussian_incomplete_opt_metadata_preserves_mode_diagnosis(analysis):
    from packages.chem_compute_gaussian.tests.test_geometry_convergence import TABLE
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        STATIONARY,
        frame,
    )

    root, call = analysis
    step = " Step number 1\n"
    text = " #p HF/STO-3G Opt Freq\n -----\n" + STATE + frame(1.4) + ENERGY + step + TABLE + STATIONARY + MODES + END
    paths = ["opt-no-step.log", "opt-no-table.log", "opt-complete.log"]
    for path, raw in zip(paths, [text.replace(step, ""), text.replace(TABLE, ""), text], strict=True):
        (root / path).write_text(raw)
    specs = [dict(engine="gaussian", path=path, level="SCF") for path in paths]
    result = call(operation="output_summaries", parameters=dict(sources=specs, imaginary_review=True))
    no_step, no_table, valid = [r["imaginary_review"] for r in result["rows"]]
    assert valid["status"] == "available" and "vibration_request" in valid["modes"][0]
    for path, review, reason in zip(paths[:2], [no_step, no_table], [
        "gaussian_optimization_step_number_missing", "gaussian_optimization_convergence_table_missing",
    ], strict=True):
        assert review["status"] == "blocked" and review["reason"] == reason, review
        assert review["recovery"] == "recover_original_log_with_optimization_steps_and_convergence_table"
        assert review["modes"] == [{"frequency_index": 0, "frequency_cm1": -100.0}]
        assert review["scientifically_qualified"] is False
        direct = call(operation="import", engine="gaussian", source_path=path, output_path=path + ".json")
        assert direct["status"] == "blocked" and direct["blockers"] == [reason]
        assert not (root / (path + ".json")).exists()


def test_gaussian_final_opt_step_recovery_keeps_complete_frequency_candidate(analysis):
    """An archived H2 Opt/Freq job plus Opt-only and damaged derivatives, not distinct conformers."""
    from pathlib import Path

    root, call = analysis
    archive = Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log"
    original = archive.read_text()
    end = original.index("\n", original.index("Normal termination of Gaussian"))
    opt = original[:end + 1].replace(" Freq=ReadIsotopes", "")
    start = opt.rindex(" Step number")
    table = opt.index("         Item ", start)
    last_row = opt.index(" RMS     Displacement", table)
    completion = opt.index(" Optimization completed.", table)
    sources = []
    for name, raw in {
        "no-step": opt[:start] + opt[opt.index("\n", start):],
        "no-table": opt[:table] + opt[completion:],
        "partial-table": opt[:last_row] + opt[completion:],
        "complete": opt,
        "with-frequency": original,
    }.items():
        path = root / f"review-h2-{name}.log"
        path.write_text(raw)
        sources.append(dict(path=path.name, engine="gaussian", level="SCF"))
    settings = dict(smiles="[H][H]", charge=0, multiplicity=1, nprocshared=1, memory="512MB",
                    electronic_model=dict(method="HF", basis="STO-3G", environment="gas"),
                    geometry_review=dict(rmsd_angstrom=0.001))
    saved = call(operation="output_summaries", output_stem="h2-mixed", output_path="h2-mixed.json",
                 parameters=dict(sources=sources, optimization_review={"gaussian": settings}, imaginary_review=True))
    report = call(operation="load", path=saved["path"])["document"]
    assert report["geometry_review"]["gaussian"]["representative_outputs"] == [4]
    rows = report["rows"]
    assert rows[4]["imaginary_review"]["status"] == "none_printed"
    for row, reason in zip(rows[:3], ["step_number_missing", "convergence_table_missing",
                                      "convergence_table_incomplete"], strict=True):
        assert row["status"] == "available"  # still inspectable; not an accepted Opt parent
        review = row["optimization"]
        assert review["reason"] == "gaussian_optimization_" + reason
        assert review["convergence"] == "unverified" and "followup_request" not in review
        assert review["recovery"] == "recover_original_log_with_optimization_steps_and_convergence_table"
    prepared = call(operation="conformer_inputs", engine="gaussian", source_path=saved["path"],
                    output_stem="h2-missing-freq",
                    parameters=dict(optimization_selection=saved["representative_selections"]["gaussian"]))
    (job,) = prepared["candidates"]
    assert job["output"] == 4 and set(job["artifacts"]) == {"frequency"}
    assert job["optimization_source"]["path"] == sources[3]["path"]


def test_gaussian_archive_explicit_opt_segment_ends_before_internal_link(analysis):
    from pathlib import Path

    from chem_compute_gaussian.scientific_reader import read_scientific

    root, call = analysis
    original = (Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes()
    split = original.index(b" Link1:  Proceeding to internal job step")
    start = original.rindex(b" (Enter ", 0, split)
    opt, entry, freq = original[:start], original[start:split], original[split:]
    assert entry.strip().endswith(b"/l1.exe)")
    path = root / "historical-h2.log"
    source = dict(engine="gaussian", level="SCF", path=path.name, segment_index=0)

    def review():
        payload = call(operation="output_summaries", parameters=dict(
            sources=[source], include_thermal_sources=True))
        return payload["rows"][0]

    # An execution marker alone is still a possible restart, including on an append poll.
    path.write_bytes(opt + entry)
    assert review()["reason"] == "ambiguous_restart_after_termination"
    with path.open("ab") as stream:
        stream.write(freq)
    row = review()
    assert row["status"] == "available", row.get("reason")
    sha = hashlib.sha256(opt).hexdigest()
    assert row["reviewed_segment"]["end_byte_exclusive"] == start
    assert row["thermal_source"]["expected_segment_sha256"] == sha
    assert row["thermal_source"]["expected_sha256"] == hashlib.sha256(original).hexdigest()
    parent = call(operation="import", engine="gaussian", source_path=path.name, segment_index=0)
    assert parent["document"]["source"]["end_line"] == len(opt.splitlines())
    assert "freeenergy" not in parent["document"]["data"]
    for role, index in (("optimization", 0), ("stationary", 1)):
        record = read_scientific(path.name, original, segment_index=index, irc_role=role)
        segment = record["segment"] if index == 0 else record["internal_optimization"]["segment"]
        assert segment["segment_sha256"] == sha

    for extra in (b" SCF Done: E(RHF) = -99.0\n", entry, b" (Enter l101.exe)\n"):
        path.write_bytes(opt + extra + entry + freq)
        assert review()["reason"] == "ambiguous_restart_after_termination"
        rejected = call(operation="import", engine="gaussian", source_path=path.name, segment_index=0)
        assert "ambiguous_restart_after_termination" in rejected["blockers"]


def test_gaussian_archive_ir_tracks_generated_frequency_parent_without_selectors(analysis):
    from pathlib import Path

    root, call = analysis
    raw = (Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes()
    split = raw.index(b" Link1:  Proceeding to internal job step")
    opt = raw[:raw.rindex(b" (Enter ", 0, split)]
    freq = raw[split:]
    path = root / "linked-h2.log"
    path.write_bytes(raw)
    args = dict(operation="import", engine="gaussian", source_path=path.name)
    call(**args, output_path="linked-h2.json")
    cached = call(**args)
    assert cached["parser_reused"]
    doc = cached["document"]
    ir = call(operation="ir", path="linked-h2.json", parameters=dict(fwhm=10, samples=101))
    assert ir["source"] == doc["source"]
    source = ir["source"]
    assert source["segment_index"] == 1 and source["segment_sha256"] == hashlib.sha256(freq).hexdigest()
    parent = source["optimization_link"]
    assert parent["status"] == "matched" and parent["segment_index"] == 0
    assert parent["segment_sha256"] == hashlib.sha256(opt).hexdigest()
    mode, = ir["sticks"]
    assert mode["frequency_cm1"] == 5481.1263 and ir["stick_unit"] == "km/mol"
    assert mode["weight"] == 0 and not any(pt["y"] for pt in ir["points"])

    # Same printed modes, but different geometry, spin or an ordinary adjacent job.
    for child, reason in (
        (freq.replace(b"0.013882", b"0.313882"), "gaussian_internal_frequency_geometry_mismatch"),
        (freq.replace(b"Multiplicity = 1", b"Multiplicity = 3"), "gaussian_internal_frequency_parent_mismatch"),
        (b" --Link1--\n" + freq.partition(b"\n")[2], "gaussian_generated_frequency_link_missing"),
    ):
        path.write_bytes(raw[:split] + child)
        changed = call(**args)["document"]
        assert changed["data"]["vibfreqs"] == [5481.1263]
        assert changed["source"]["optimization_link"] == {"status": "unverified", "reason": reason}


def test_research_local_ir_handoff_uses_one_verified_log_without_submitting(analysis):
    from pathlib import Path

    root, call = analysis
    path = root / "research-ir.log"
    raw = (Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes()
    path.write_bytes(raw)
    request = dict(tool="chem_compute_research_orchestrate", research_question="我要看这次优化对应的红外峰",
                   available_resources={"local_outputs": {"h2": path.name}})
    preview = call(**request, execute=False)
    assert preview["planning_status"] == "ready", preview
    assert not preview["clarification_requests"] and not preview["information_requests"]
    review = call(**request, execute=True)
    assert review["status"] == "planned" and not review["side_effects_executed"]
    assert not review["plan"]["steps"] and not review["resume_token"]
    assert review["plan_persistence"]["status"] == "saved"
    route = preview["analysis_handoff"]
    assert route == review["plan"]["analysis_handoff"] == review["analysis_handoff"]
    assert route["server"] == "visualization" and route["tool"] == TOOL
    doc = call(tool=route["tool"], **route["import_request"])["document"]
    ir = call(tool=route["tool"], document=doc, **route["ir_template"])
    assert ir["source"]["optimization_link"]["status"] == "matched"
    assert ir["source"]["sha256"] == hashlib.sha256(raw).hexdigest()
    mode, = ir["sticks"]
    assert mode["frequency_cm1"] == 5481.1263 and mode["weight"] == 0
    request.update(available_resources={"log_path": path.name}, research_question="看看这个 Gaussian 日志里的红外峰")
    assert call(**request)["analysis_handoff"] == route
    assert call(**{**request, "research_question": "Show the IR peaks in this Gaussian log"})["analysis_handoff"] == route
    assert "analysis_handoff" not in call(**{**request, "research_question": "看看红外和拉曼峰"})
    for scope in (
        {"local_outputs": {"a": path.name, "b": "other.log"}},
        {"log_path": path.name, "local_outputs": {"a": path.name}},
        {"log_path": "../outside.log"},
        {"log_path": path.name, "engine": "orca"},
    ):
        assert "analysis_handoff" not in call(**{**request, "available_resources": scope})
    path.write_bytes(raw + b"\nORCA TERMINATED NORMALLY\n")
    assert "analysis_handoff" not in call(**request)


def test_research_local_ir_handoff_orca_checks_printed_modes_and_completion(analysis):
    from packages.chem_compute_orca.tests.test_results import OUTPUT

    root, call = analysis
    path = root / "research-ir.out"
    # Synthetic ORCA excerpt: include the atom count cclib needs to read
    # frequencies. No displacement vectors, so omit the empty modes header.
    sample = " * O R C A *\n" + OUTPUT.replace("NORMAL MODES\n", "").replace(
        "FINAL SINGLE", "\nNumber of atoms .... 3\nFINAL SINGLE")
    path.write_text(sample)
    request = dict(tool="chem_compute_research_orchestrate", research_question="我想看这份 ORCA 输出的红外光谱",
                   available_resources={"log_path": path.name})
    review = call(**request, execute=True)
    assert not review["information_requests"] and not review["clarification_requests"]
    assert review["status"] == "planned" and not review["side_effects_executed"] and not review["plan"]["steps"]
    route = review["analysis_handoff"]
    assert route["import_request"]["engine"] == "orca"
    assert "optimization_link" not in route["next_action"]
    inferred = call(tool=request["tool"], research_question="看看红外光谱",
                    available_resources={"local_outputs": {"sample": path.name}})
    assert inferred["analysis_handoff"] == route
    assert "analysis_handoff" not in call(**{**request, "research_question": "看这份 Gaussian 日志的红外峰"})
    assert "analysis_handoff" not in call(**{
        **request, "available_resources": {"engine": "gaussian", "log_path": path.name},
    })

    def spectrum(text):
        path.write_text(text)
        doc = call(tool=route["tool"], **route["import_request"])["document"]
        return doc, call(tool=route["tool"], document=doc, **route["ir_template"])

    doc, ir = spectrum(sample)
    assert ir["stick_unit"] == "km/mol"
    assert [(s["frequency_cm1"], s["weight"]) for s in ir["sticks"]] == [(1000, 42), (2000, 0), (3000, 84)]
    assert ir["source"]["vibration_review"] == dict(normal_termination=True, initial_frequencies_only=False,
                                                   failure_detected=False, vibration_table_count=1,
                                                   printed_frequency_scale_factor=1)
    offset = call(**{**request, "research_question": "同一种分子的红外峰算出来整体偏了,还需要重算吗?"})
    assert offset["analysis_handoff"] == route and not offset["plan"]["steps"]
    doc, scaled = spectrum(sample.replace("1.000000000", "0.970000000"))
    assert scaled["source"]["vibration_review"]["printed_frequency_scale_factor"] == .97
    assert scaled["sticks"] == ir["sticks"]
    assert "printed_frequency_scale_factor" in route["next_action"]
    doc, mismatch = spectrum(sample.replace("1000.00 0.", "1010.00 0."))
    assert not mismatch.get("sticks")
    assert doc["data"]["ir_intensity_unavailable_reason"] == "ir_frequency_mode_mapping_mismatch"
    missing = sample.partition("IR SPECTRUM")[0] + "****ORCA TERMINATED NORMALLY****\n"
    doc, unavailable = spectrum(missing)
    assert doc["data"]["ir_intensity_unavailable_reason"] == "ir_intensity_table_not_printed"
    assert unavailable["status"] == "unavailable" and not unavailable.get("sticks")
    _, partial = spectrum(sample.partition("****ORCA TERMINATED")[0])
    assert partial["sticks"] and not partial["source"]["vibration_review"]["normal_termination"]
    _, initial = spectrum(sample.replace("****ORCA TERMINATED", "THE OPTIMIZATION HAS CONVERGED\n****ORCA TERMINATED"))
    assert initial["source"]["vibration_review"]["initial_frequencies_only"]


def _ir_water_sample():
    from packages.chem_compute_orca.tests.test_results import OUTPUT

    # Synthetic ORCA frequency and intensity tables, not an ORCA calculation.
    return " * O R C A *\n" + OUTPUT.replace("NORMAL MODES\n", "").replace(
        "FINAL SINGLE", "\nNumber of atoms .... 3\n! B3LYP def2-SVP Freq\n"
        "CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n"
        " O 0 0 0\n H 0.96 0 0\n H -0.24 0.93 0\n\nFINAL SINGLE")


def test_research_local_ir_handoff_mixed_sources_keep_separate_evidence(analysis):
    from pathlib import Path

    root, call = analysis
    files = {"hydrogen": "mix-h2.log", "water": "mix-water.out", "missing": "mix-no-ir.out", "later": "mix-later.out"}
    raw = (Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes()
    (root / files["hydrogen"]).write_bytes(raw)
    sample = _ir_water_sample()
    (root / files["water"]).write_text(sample)
    (root / files["missing"]).write_text(sample.partition("IR SPECTRUM")[0] + "****ORCA TERMINATED NORMALLY****\n")
    request = dict(tool="chem_compute_research_orchestrate", research_question="分别看看这些日志的红外峰,能直接比较吗?",
                   available_resources={"local_outputs": files}, execute=True)
    review = call(**request)
    assert review["status"] == "planned" and not review["plan"]["steps"] and not review["side_effects_executed"]
    handoff = review["analysis_handoff"]
    assert not handoff["comparison_performed"] and "import_request" not in handoff
    assert "方法/基组" in review["next_action"] and "缺强度" in review["next_action"]
    routes = handoff["independent_sources"]
    assert set(routes) == set(files) and routes["later"] == {"reason": "local_ir_log_unreadable"}
    assert call(**{**request, "research_question": "比较 Gaussian 和 ORCA 输出的红外光谱"})["analysis_handoff"] == handoff

    spectra = {}
    for label in ("water", "missing", "hydrogen"):
        route = routes[label]
        assert route["import_request"]["engine"] == ("gaussian" if label == "hydrogen" else "orca")
        doc = call(tool=route["tool"], **route["import_request"])["document"]
        assert doc["source"]["sha256"] == hashlib.sha256((root / files[label]).read_bytes()).hexdigest()
        assert doc["data"]["atomnos"] == ([1, 1] if label == "hydrogen" else [8, 1, 1])
        if label == "missing":
            assert doc["data"]["ir_intensity_unavailable_reason"] == "ir_intensity_table_not_printed"
        spectra[label] = call(tool=route["tool"], document=doc, **route["ir_template"])
    assert spectra["missing"]["status"] == "unavailable" and "sticks" not in spectra["missing"]
    assert [s["weight"] for s in spectra["water"]["sticks"]] == [42, 0, 84]
    mode, = spectra["hydrogen"]["sticks"]
    assert mode["frequency_cm1"] == 5481.1263 and mode["weight"] == 0
    (root / files["later"]).write_text(sample)
    refreshed = call(**request)
    assert refreshed["plan_id"] != review["plan_id"] and refreshed["plan_persistence"]["status"] == "saved"
    assert refreshed["analysis_handoff"]["independent_sources"]["later"]["import_request"]["engine"] == "orca"


def test_research_local_ir_handoff_overlay_distinguishes_scaled_shifts_from_source_sticks(analysis):
    root, call = analysis
    files = {"left": "water-a.out", "right": "water-b.out"}
    sample = _ir_water_sample()
    (root / files["left"]).write_text(sample)
    (root / files["right"]).write_text(sample.replace("42.0 0.1", "57.0 0.1"))
    preview = call(tool="chem_compute_research_orchestrate", research_question="同一种分子两份 IR 能比较峰位和强度吗,能叠加看吗",
                   available_resources={"local_outputs": files})
    assert "spectra_batch" in preview["next_action"]
    routes = preview["analysis_handoff"]["independent_sources"]
    sources = []
    for label, scale in (("left", 1), ("right", .97)):
        doc = call(**routes[label]["import_request"])["document"]
        sources.append(dict(engine="orca", kind="ir", path=files[label], expected_sha256=doc["source"]["sha256"],
                            method="B3LYP", basis="def2-SVP", fwhm=10,
                            options=dict(scale_factor=scale, normalize=True, samples=501)))
    assignment = dict(left=0, right=1, pairs=[[0, 0], [1, 1]], max_abs_delta=10,
                      assignment_evidence="Synthetic copies of the same modes; only intensity changed")
    params = dict(sources=sources, comparisons=[assignment], detail="compact")
    result = call(operation="spectra_batch", parameters=params, plot_path="paired-ir.plot.json")
    plot = json.loads((root / "paired-ir.plot.json").read_text())
    assert len(plot["datasets"]) == 2
    for dataset in plot["datasets"]:
        assert dataset["y_unit"] == "relative" and dataset["stick_unit"] == "km/mol"
    comparison, = result["comparisons"]
    changed, inactive = comparison["lines"]
    assert changed["delta_x"] == -30 and not changed["within_limit"]
    assert changed["right_scale_factor"] == .97 and changed["delta_frequency_cm1"] == 0
    assert (changed["left_intensity_km_mol"], changed["right_intensity_km_mol"]) == (42, 57)
    assert changed["delta_intensity_km_mol"] == 15 and inactive["delta_intensity_km_mol"] == 0
    call(operation="export_data", document=result, format="xlsx", output_path="ir-pairs.xlsx")
    book = load_workbook(root / "ir-pairs.xlsx", read_only=True)
    header, line, _ = book["Aligned lines"].values
    assert line[header.index("delta_intensity_km_mol")] == 15 and line[header.index("delta_frequency_cm1")] == 0
    book.close()

    sources[1]["options"].update(normalize=False, scale_factor=1)
    mismatch = call(operation="spectra_batch", parameters=params, plot_path="mixed-units.plot.json")
    assert mismatch["plot"]["reason"] == "plot_requires_matching_spectrum_kind_and_units"
    assert mismatch["comparisons"][0]["lines"][0]["delta_x"] == 0
    missing = sample.partition("IR SPECTRUM")[0] + "****ORCA TERMINATED NORMALLY****\n"
    (root / files["right"]).write_text(missing)
    sources[1].pop("expected_sha256")
    partial = call(operation="spectra_batch", parameters=params)
    assert partial["comparisons"][0]["reason"] == "both_spectra_must_be_available"
    assert partial["rows"][0]["status"] == "available" and "sticks" not in partial["rows"][1]


def _gaussian_torsion_fixture(values):
    definition = " ! D1    D(1,2,3,4)           150.0          Scan !"
    rows = ["#p HF/STO-3G Opt=ModRedundant", "", "scan fixture", "", "Charge = 0 Multiplicity = 1",
            " D 1 2 3 4 S 4 30.0", definition]
    for i, final in enumerate(values, 1):
        for step, (angle, energy) in enumerate([(0, -151), final], 1):
            a = math.radians(angle)
            rows.extend([" Standard orientation:", " -----", " Center Atomic Atomic Coordinates (Angstroms)",
                         " Number Number Type X Y Z", " -----", " 1 1 0 -0.20 0.95 0", " 2 8 0 0 0 0", " 3 8 0 1.47 0 0",
                         f" 4 1 0 1.67 {0.95*math.cos(a):.6f} {0.95*math.sin(a):.6f}", " -----",
                         f" SCF Done: E(RHF) = {energy:.8f} A.U.", f" Step number {step} on scan point {i} out of 5"])
        rows.append(" Optimization completed.")
    rows.extend([" Summary of Optimized Potential Surface Scan", " 1 2 3 4 5",
                 " Eigenvalues -- " + " ".join(f"{energy:.5f}" for _, energy in values),
                 " D1 " + " ".join(f"{angle:.2f}" for angle, _ in values), " Normal termination of Gaussian 16", ""])
    return "\n".join(rows), definition


def test_scan_peak_question_reuses_same_branch_as_ts_seed_not_proof(analysis):
    """Synthetic torsion scan: the two visits at 180 degrees are different frames."""
    from ase.io import read

    root, call = analysis
    text, _ = _gaussian_torsion_fixture([
        (150, -150.11), (180, -150.10), (-150, -150.115), (180, -150.09), (150, -150.095),
    ])
    text = text.replace(" 4 1 0 1.67 -0.950000 0.000000", " 4 1 0 1.72 -0.950000 0.000000", 1)
    path = root / "saddle-scan.log"
    path.write_text(text)
    request = dict(tool="chem_compute_research_orchestrate", available_resources={"log_path": path.name},
                   research_question="有一条 Gaussian 二面角扫描,最高点一定是过渡态吗,能不能接着验?")
    plan = call(**request, execute=True)
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    route = plan["analysis_handoff"]
    assert "虚频" in route["next_action"] and "双向 IRC" in route["next_action"]
    assert "analysis_handoff" not in call(**dict(request, research_question="能检查这个过渡态吗?"))
    doc = call(**route["import_request"])["document"]
    view = call(**route["trajectory_template"], document=doc)
    peak = max(view["frames"], key=lambda f: f["energy_hartree"])
    index = peak["frame_index"]
    assert index == view["scan_peak_review"]["brackets"][1]["peak"]["frame_index"] == 3
    seed = call(**route["candidate_export_template"], document=doc, output_path="saddle.extxyz",
                parameters=dict(frame_index=index, optimization_candidate=dict(
                    smiles="OO", atom_map=[1, 2, 0, 3], rmsd_angstrom=.001)))
    origin, = seed["frame_origins"]
    assert origin["matches_imported_frame"] and origin["scan_sample"]["scan_point"] == peak["scan_point"]
    assert read(root / seed["path"]).positions[-1, 0] == pytest.approx(1.67)
    assert view["frames"][1]["coordinates"][-1][0] == pytest.approx(1.72)
    preview = call(**seed["candidate_preview_template"], engine="gaussian", output_stem="peak-review")
    assert preview["review_only"] and preview["selection"]["frame_indices"] == [0]
    check = call(tool=route["stationary_check"]["tool"], path=str(path))
    assert "frequency_data_missing" in check["result"]["blockers"], check


def test_research_rotational_scan_barrier_branch_review_and_plot(analysis):
    from chem_compute_core.molecular_cycles import KJ_PER_HARTREE

    root, call = analysis
    path = root / "rotation.log"
    values = [(150, -150.11), (180, -150.10), (-150, -150.115), (180, -150.09), (150, -150.095)]
    text, _ = _gaussian_torsion_fixture(values)
    path.write_text(text)
    request = dict(tool="chem_compute_research_orchestrate",
                   research_question="我手里有一份扫描日志,这个旋转需要跨过多高的势垒?",
                   available_resources={"log_path": path.name})
    plan = call(**request, execute=True)
    assert plan["status"] == "planned" and not plan["side_effects_executed"]
    route = plan["analysis_handoff"]
    assert "candidate_export_template" not in route
    assert "analysis_handoff" not in call(**dict(request, research_question="我的旋转势垒多高?"))
    doc = call(**route["import_request"])["document"]
    plot = "rotation.plot.json"
    view = call(**route["trajectory_template"], document=doc, plot_path=plot)
    review = view["scan_peak_review"]
    assert review["scope"].endswith("not_ts_or_free_energy")
    assert [b["frame_indices"] for b in review["branches"]] == [[0, 1, 2], [2, 3, 4]]
    out, back = review["brackets"]
    assert out["rise_from_before_kj_mol"] == pytest.approx(.010 * KJ_PER_HARTREE)
    assert out["rise_from_after_kj_mol"] == pytest.approx(.015 * KJ_PER_HARTREE)
    assert back["rise_from_before_kj_mol"] == pytest.approx(.025 * KJ_PER_HARTREE)
    assert back["rise_from_after_kj_mol"] == pytest.approx(.005 * KJ_PER_HARTREE)
    assert out["suggested_midpoints_degree"] == [165, -165]
    assert back["suggested_midpoints_degree"] == [-165, 165]
    assert view["plot"]["status"] == "saved"
    first, second = call(tool="visualization_scientific_plot", operation="load", path=plot)["document"]["datasets"]
    assert [p["x"] for p in first["points"]] == [150, 180, 210]
    assert [p["x"] for p in second["points"]] == [210, 180, 150]
    assert second["points"][1]["y"] == pytest.approx(.025 * KJ_PER_HARTREE)
    assert first["source"]["source_sha256"] == doc["source"]["sha256"]
    exported = call(tool="visualization_scientific_plot", operation="export", path=plot,
                    output_stem="rotation-branches", formats=["svg"])
    assert exported["status"] == "exported" and "<svg" in (root / "rotation-branches.svg").read_text()
    path.write_text(text.replace("D1 150.00 180.00", "D1 150.00 170.00"))
    changed = call(**route["trajectory_template"], document=call(**route["import_request"])["document"],
                   plot_path="bad-angle.plot.json")
    assert not changed["scan_peak_review"]["brackets"] and changed["plot"]["status"] == "blocked"
    rigid = text.replace("Opt=ModRedundant", "Scan").replace(" Optimization completed.", "")
    path.write_text(rigid.replace("Optimized Potential Surface Scan", "the Potential Surface Scan"))
    assert call(**route["import_request"])["status"] == "blocked"


def test_gaussian_scan_dihedral_lowest_frame_retains_axis_on_free_opt(analysis):
    """Synthetic HOOH format witness; neither step energies nor geometry are physical results."""
    from ase.io import read

    root, call = analysis
    path = root / "torsion.log"
    text, definition = _gaussian_torsion_fixture([
        (150, -150.1), (180, -150.15), (-150, -150.16), (-120, -150.22), (-90, -150.2),
    ])
    path.write_text(text)
    request = dict(tool="chem_compute_research_orchestrate",
                   research_question="这份二面角扫描里最低点的结构在哪\uff0c能直接拿来优化吗",
                   available_resources={"log_path": path.name})
    review = call(**request, execute=True)
    assert review["status"] == "planned" and not review["side_effects_executed"] and not review["plan"]["steps"]
    assert review["plan"]["research_task_kind"] == "scan_minimum" and not review["information_requests"]
    route = review["analysis_handoff"]
    assert route["tool"] == TOOL and route["server"] == "visualization" and "ir_template" not in route
    assert "analysis_handoff" not in call(**{**request, "research_question": "这份结构能直接拿来优化吗"})
    assert "analysis_handoff" not in call(**{**request, "available_resources": {
        "local_outputs": {"first": path.name, "second": "other.log"},
    }})
    args = route["import_request"]
    assert args["parameters"] == {"relaxed_scan": True}
    document = call(**args)["document"]
    view = call(**route["trajectory_template"], document=document)
    low, = [row for row in view["frames"] if row["lowest_sampled"]]
    assert (low["scan_point"], low["frame_index"], low["energy_hartree"]) == (4, 3, -150.22)
    assert low["coordinate"] == pytest.approx(240) and view["coordinate_atoms"] == [0, 1, 2, 3]
    axis, = low["constraints"]
    assert axis["printed_atom_indices"] == [1, 2, 3, 4] and axis["value"] == -120
    assert abs(axis["wrapped_delta_degree"]) < 1e-4 and axis["axis_review"] == "within_0.1_degree"
    call(operation="export_data", document=document, format="xlsx", output_path="torsion.xlsx")
    book = load_workbook(root / "torsion.xlsx", read_only=True)
    header, *points = book["Scan constraints"].values
    assert points[3][header.index("target")] == -120 and points[3][header.index("measured")] == pytest.approx(240)
    assert points[3][header.index("axis_review")] == "within_0.1_degree"
    book.close()
    settings = dict(smiles="OO", atom_map=[1, 2, 0, 3], rmsd_angstrom=.001)
    seed = call(**route["candidate_export_template"], document=document, output_path="torsion-low.extxyz",
                parameters=dict(frame_index=low["frame_index"], optimization_candidate=settings))
    assert seed["frame_origins"][0]["scan_sample"]["constraints"] == [axis]
    assert read(root / seed["path"]).get_dihedral(0, 1, 2, 3) == pytest.approx(240)
    plan = dict(seed["candidate_preview_template"], engine="gaussian", output_stem="torsion-free")
    preview = call(**plan)
    plan["parameters"].update(review_only=False, selection=preview["selection"], route="#p HF/STO-3G Opt",
                              memory="512MB", nprocshared=1)
    job, = call(**plan)["candidates"]
    deck = (root / job["artifact"]["path"]).read_text()
    assert "#p HF/STO-3G Opt\n" in deck and "-0.822724" in deck and "ModRedundant" not in deck

    path.write_text(text.replace("-120.00 -90.00", "-110.00 -90.00"))
    changed = call(operation="trajectory", document=call(**args)["document"])
    mismatch, = changed["frames"][3]["constraints"]
    assert mismatch["axis_review"] == "check_geometry" and mismatch["wrapped_delta_degree"] == pytest.approx(-10)
    path.write_text(text.replace(definition, ""))
    unnamed = call(operation="trajectory", document=call(**args)["document"])
    assert unnamed["coordinate_atoms"] is None and not unnamed["frames"][3]["constraints"]
    # A handoff names a parser, not an accepted scan. Do not replace missing
    # evidence with the lowest raw energy, or export a stale reviewed frame.
    path.write_text(text.replace("Optimization completed.", "Optimization stopped.", 1))
    assert call(**args)["status"] == "blocked"
    stale = call(**route["candidate_export_template"], document=document, output_path="torsion-stale.extxyz",
                 parameters=dict(frame_index=low["frame_index"], optimization_candidate=settings))
    assert "optimization_source_revision_mismatch" in stale["blockers"]


def test_mixed_population_query_reviews_native_conditions_and_duplicate_geometry(analysis):
    root, call = analysis
    files = {"a": "first-oh.log", "b": "second-oh.out"}
    combined = {}
    for path, engine in zip(files.values(), ("gaussian", "orca"), strict=True):
        (opt, freq, _), _, end = _outputs(engine, "oh")
        start = " Frequencies --" if engine == "gaussian" else "VIBRATIONAL FREQUENCIES"
        tail = freq[freq.index(start):].replace("Eh\nFINAL SINGLE POINT ENERGY -75.0\n****ORCA", "Eh\n****ORCA")
        combined[path] = opt.replace("SVP Opt", "SVP Opt Freq").removesuffix(end) + tail
        if engine == "orca":
            freq = freq.replace("HF def2-SVP", "B3LYP def2-TZVP").replace("298.15", "320").replace("1.00 atm", "2.00 atm")
        (root / path).write_text(freq)

    def review(question):
        plan = call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources={"local_outputs": files}, execute=True)
        assert not plan["side_effects_executed"]
        return plan.get("analysis_handoff", {})

    question = "ORCA 和 Gaussian 各有一份同分子的日志,能否比较布居,若不能下一步最少补什么?"
    handoff = review(question)
    assert not handoff["comparison_performed"] and handoff["inventory_only"]
    assert "不同引擎名" in handoff["next_action"] and "热项" in handoff["next_action"]
    assert review("气相两个构象的频率日志能比较布居吗?")["summary_request"] == handoff["summary_request"]
    report = call(**handoff["summary_request"])
    a, b = report["rows"]
    assert [a["engine"], b["engine"]] == ["gaussian", "orca"]
    assert "HF/def2-SVP" in a["route"] and "B3LYP def2-TZVP" in b["route"]
    assert all(r["thermal_source"]["expected_sha256"] == r["sha256"] and "weight" not in r for r in (a, b))
    thermo = [r["evidence"]["thermochemistry"] for r in (a, b)]
    assert [(r["temperature_kelvin"], r["pressure_atm"]) for r in thermo] == [(298.15, 1), (320, 2)]
    assert report["conformer_identity_review"]["status"] == "unresolved"
    mixed = report["common_model_review"]
    assert mixed["differing_fields"] == ["method", "basis", "temperature_kelvin", "pressure_atm"]
    assert not mixed["target_selected"] and "optimization_review_template" not in mixed
    assert mixed["printed"]["orca"]["printed_frequency_source"] == b["thermal_source"]
    assert mixed["printed"]["gaussian"]["multiplicity"] == 2
    # Matched settings, but both optimizations refer to the very same OH radical.
    for path, text in combined.items():
        (root / path).write_text(text)
    same = call(**review("比较 Gaussian 与 ORCA 两份构象输出的布居")["summary_request"])
    identity = same["conformer_identity_review"]
    assert not identity["ranking_performed"] and identity["possible_map_rmsd_angstrom"] < 1e-6, identity
    common = same["common_model_review"]
    assert not common["differing_fields"] and "environment" in common["unconfirmed_fields"]
    template = deepcopy(common["optimization_review_template"])
    assert template["operation"] == "output_summaries" and "output_path" not in template
    options = template["parameters"]["optimization_review"]
    for engine in ("gaussian", "orca"):
        settings = options[engine]
        assert settings == dict(charge=0, multiplicity=2, electronic_model=dict(method="HF", basis="def2-SVP"))
        settings["electronic_model"]["environment"] = "gas"
        settings["smiles"] = "[OH]"
    options["gaussian"].update(memory="512MB", nprocshared=1)
    options["orca"].update(maxcore_mb=512, nprocs=1)
    template["output_stem"] = "mixed-check"
    verified = call(**template)
    assert verified["optimization_counts"] == {"ready": 2, "blocked": 0}, verified["rows"]
    assert not list(root.glob("mixed-check*"))
    reuse = review("我有两个重合末态,是不是要全部重算")
    assert "简并度" in reuse["next_action"] and "补频率" in reuse["next_action"]
    pair = call(**reuse["summary_request"])
    assert pair["common_model_review"] == common
    matched = pair["conformer_identity_review"]
    assert matched["geometry_screen"] == "coincident_candidate"
    assert [f["source"] for f in matched["frames"]] == [r["thermal_source"] for r in verified["rows"]]
    assert all(f["minimum_modes"] == dict(status="complete_positive", count=1) for f in matched["frames"])
    (root / files["b"]).write_text(combined[files["b"]].replace("3500.00 cm", "-100.00 cm"))
    flagged = call(**reuse["summary_request"])["conformer_identity_review"]
    assert [f["minimum_modes"]["status"] for f in flagged["frames"]] == ["complete_positive", "review_required"]
    assert not review("不要读取文件,两个末态重合需要重算吗")

    (root / files["b"]).write_text(combined[files["b"]].replace("SVP Opt", "SVP CPCM(Water) Opt"))
    assert call(**template)["rows"][1]["reason"] == "reviewed_source_revision_mismatch"
    changed = call(**handoff["summary_request"])["common_model_review"]
    assert "CPCM(Water)" in changed["printed"]["orca"]["route"]
    assert "method" in changed["unconfirmed_fields"]
    assert "orca" not in changed["optimization_review_template"]["parameters"]["optimization_review"]
    assert not review("不要读取文件," + question)
    assert "summary_request" not in review("Gaussian 和 ORCA 的同分子日志能比较 Mulliken 原子布居吗?")


def test_research_vibration_stability_reviews_conditions_before_choosing_energy(analysis):
    root, call = analysis
    files = {"a": "first-oh.log", "b": "second-oh.out"}
    for name, engine in zip(files.values(), ("gaussian", "orca"), strict=True):
        freq = _outputs(engine, "oh")[0][1]
        if engine == "orca":
            freq = freq.replace("298.15", "320.0").replace("1.00 atm", "2.00 atm")
        (root / name).write_text(freq)
    question = "我有两份不同温度的振动输出，算出来谁更稳定"  # noqa: RUF001
    request = dict(tool="chem_compute_research_orchestrate", execute=True, available_resources={"local_outputs": files})
    for suffix in ("", ",只比较电子能", ",按 320 K 的自由能"):
        response = call(**request, research_question=question + suffix)
        assert response["status"] == "planned" and not response["side_effects_executed"], response
        handoff = response["analysis_handoff"]
        assert not handoff["comparison_performed"] and "ranking" not in handoff
        assert "电子能" in handoff["next_action"] and "自由能" in handoff["next_action"]
    first, second = call(**handoff["summary_request"])["rows"]
    assert [first["engine"], second["engine"]] == ["gaussian", "orca"]
    observed = [row["evidence"]["thermochemistry"] for row in (first, second)]
    assert [(v["temperature_kelvin"], v["pressure_atm"]) for v in observed] == [(298.15, 1), (320, 2)]
    assert "analysis_handoff" not in call(**request, research_question="不要读取文件," + question)


def test_proton_transfer_cannot_hide_inside_composite_rmsd(analysis):
    """Synthetic H2O + HS- and OH- + H2S: same atom order, charge and spin."""
    root, call = analysis

    def sample(moved=False, rotated=False, kind="Opt Freq"):
        xyz = [
            (8, 0, 0, 0),
            (16, 2.95, 0, 0),
            (1, 1.60 if moved else 0.96, 0, 0),
            (1, -0.24, 0.93, 0),
            (1, 3.0, 0, 1.34) if rotated else (1, 3.0, 1.34, 0),
        ]
        geometry = "".join(f" {i} {z} 0 {x} {y} {w}\n" for i, (z, x, y, w) in enumerate(xyz, 1))
        method = "MP2/def2-TZVP" if kind == "SP" else "HF/def2-SVP"
        text = (
            f"#p {method} {kind}\nCharge = -1 Multiplicity = 1\n"
            " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
            " Number Number Type X Y Z\n -----\n" + geometry + " -----\n SCF Done: E(RHF) = -475.1\n"
        )
        if "Opt" in kind:
            text += "Optimization completed.\nStationary point found.\n"
        if "Freq" in kind:
            text += " Frequencies -- 200.00 350.00 400.00\n Frequencies -- 500.00 850.00 1250.00\n Frequencies -- 1380.00 2600.00 3660.00\nTemperature 320.00 Kelvin. Pressure 1.00 Atm.\nSum of electronic and thermal Free Energies= -475.0\n"
        if kind == "SP":
            text += " EUMP2 = -475.3\n"
        return text + " Normal termination of Gaussian 16\n"

    (root / "a.log").write_text(sample())
    (root / "a-sp.log").write_text(sample(kind="SP"))
    (root / "b.log").write_text(sample(rotated=True))
    (root / "b-sp.log").write_text(sample(rotated=True, kind="SP"))
    members = [dict(path=f"{c}.log", degeneracy=1, single_point=dict(path=f"{c}-sp.log")) for c in "ab"]
    p = dict(
        ensemble_only=True,
        method="HF",
        basis="def2-SVP",
        temperature_k=320,
        reference="1atm",
        target="1atm",
        environment="gas",
        species=dict(
            pair=dict(
                role="minimum",
                charge=-1,
                multiplicity=1,
                smiles="O.[SH-]",
                atomnos=[8, 16, 1, 1, 1],
                rmsd_angstrom=0.01,
                conformers=members,
            )
        ),
        single_point_model=dict(method="MP2", basis="def2-TZVP", environment="gas", max_rmsd_angstrom=0.31),
    )

    def review():
        return call(operation="reaction_free_energies", engine="gaussian", parameters=p)

    valid = review()
    assert valid["status"] == "complete"
    assert [row["weight"] for row in valid["conformers"]] == pytest.approx([0.5, 0.5])

    def reject(reason):
        result = review()
        assert result["status"] == "partial", result
        assert result["ensembles"]["pair"]["weight_scope"] == "accepted_only"
        a, b = result["conformers"]
        assert a["weight"] == 1 and b["reason"] == reason and "weight" not in b
        assert "relative_g_kj_mol" not in b and "electronic_shift_hartree" not in b

    # The transferred H moves just 0.64 A; the whole-molecule RMSD is
    # 0.254 A, less than the declared alignment tolerance.
    (root / "b-sp.log").write_text(sample(moved=True, rotated=True, kind="SP"))
    reject("single_point_candidate_connectivity_changed")
    summary = call(
        operation="output_summaries",
        parameters=dict(sources=[dict(engine="gaussian", path="b-sp.log", level="MP2")]),
    )
    assert summary["rows"][0]["energy_hartree"] == pytest.approx(-475.3)
    (root / "b.log").write_text(sample(moved=True, rotated=True))
    reject("candidate_connectivity_changed")
    # With the other graph and an explicit graph-to-print map, these same
    # logs describe a separate species, not a second well in the first pool.
    order = [0, 1, 3, 2, 4]
    transferred = dict(members[1], atom_map=order, single_point=dict(members[1]["single_point"], atom_map=order))
    pair = p["species"]["pair"]
    split = call(
        operation="reaction_free_energies", engine="gaussian",
        parameters=dict(p, species=dict(original=dict(pair, conformers=members[:1]),
                                        transferred=dict(pair, smiles="[OH-].S", conformers=[transferred]))),
    )
    assert split["status"] == "complete", split.get("conformers")
    assert [row["weight"] for row in split["conformers"]] == [1, 1]
    (root / "b-sp.log").write_text(sample(rotated=True, kind="SP"))
    (root / "b.log").write_text(sample(rotated=True, kind="Freq"))
    (root / "b-opt.log").write_text(sample(moved=True, rotated=True, kind="Opt"))
    members[1]["optimization"] = dict(path="b-opt.log", max_rmsd_angstrom=0.31)
    reject("optimization_candidate_connectivity_changed")
    (root / "b-opt.log").write_text(sample(rotated=True, kind="Opt"))
    assert review()["status"] == "complete"
    (root / "b.log").write_text(sample(moved=True, rotated=True, kind="Freq"))
    reject("frequency_candidate_connectivity_changed")


def test_gaussian_archived_stretch_uses_printed_isotope_masses_and_raw_modes(analysis):
    """Real archived H2 vs a synthetic isotope substitution, not a second calculation."""
    from pathlib import Path

    root, call = analysis
    h2 = (Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_text()
    # Keep AtmWgt unchanged: the mass override is in the frequency section.
    mass = "Atom     2 has atomic number  1 and mass   1.00783"
    hd = h2.replace(mass, mass.replace("1.00783", "2.01410")).replace(
        "5481.1263", "4750.0000").replace("0.00   0.00   0.71\n", "0.00   0.00   0.89\n").replace(
        "0.00   0.00  -0.71\n", "0.00   0.00  -0.45\n")
    missing = hd.replace(mass.replace("1.00783", "2.01410"), "")
    for name, content in (("h2", h2), ("hd", hd), ("incomplete", missing)):
        (root / f"{name}.log").write_text(content)
    plan = call(tool="chem_compute_research_orchestrate", research_question="这个峰在两份谱图中为什么位移",
                available_resources={"local_outputs": dict(h2="h2.log", hd="hd.log")}, execute=True)
    handoff = plan["analysis_handoff"]
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    assert not handoff["spectrum_kind_confirmed"] and not handoff["comparison_performed"]
    assert "stretch_comparison" in handoff["next_action"]
    sources = []
    for name, factor in (("h2", 1), ("hd", .97)):
        route = handoff["independent_sources"][name]
        assert "ir_template" not in route
        saved = call(**route["import_request"], output_path=f"{name}.json")
        assert "path" in saved, saved
        sources.append(dict(engine="gaussian", kind="ir", path=f"{name}.log",
                            method="RHF", basis="STO-3G",
                            fwhm=20, options=dict(scale_factor=factor, normalize=False, samples=501)))
    call(operation="import", engine="gaussian", source_path="incomplete.log", output_path="incomplete.json")

    def compare(name, **options):
        return call(operation="ir", path="h2.json", parameters=dict(
            fwhm=20, samples=31, scale_factor=.97,
            stretch_comparison=dict(path=f"{name}.json", bond=[0, 1], **options)))

    result = compare("hd", atom_map=[0, 1])
    review = result["stretch_review"]
    assert review["status"] == "candidate", review
    assert "nearest_gap_cm1" not in review["left"]  # H2 has no other vibration.
    assert review["delta_frequency_cm1"] == pytest.approx(4750 - 5481.1263)
    assert review["mass_changes"] == [dict(left_index=1, right_index=1, element="H",
                                           left_u=1.00783, right_u=2.0141)]
    assert result["sticks"][0]["weight"] == result["right_spectrum"]["sticks"][0]["weight"] == 0
    assert review["analysis_ids"] == [result["analysis_id"], result["right_spectrum"]["analysis_id"]]
    for source, spectrum in zip(sources, (result, result["right_spectrum"]), strict=True):
        source["expected_sha256"] = spectrum["source"]["sha256"]
    assignment = dict(left=0, right=1, pairs=[[review["left"]["index"], review["right"]["index"]]],
                      assignment_evidence="Synthetic substitution; mapped stretch review: " + json.dumps(review))
    batch = call(operation="spectra_batch", parameters=dict(sources=sources, comparisons=[assignment], detail="compact"))
    assert "lines" in batch["comparisons"][0], str(batch)[:1800]
    line, = batch["comparisons"][0]["lines"]
    assert line["delta_frequency_cm1"] == review["delta_frequency_cm1"]
    assert line["delta_x"] == pytest.approx(.97 * 4750 - 5481.1263)
    assert line["delta_intensity_km_mol"] == 0
    for row in (compare("incomplete", atom_map=[0, 1]), compare("hd")):
        assert row["stretch_review"]["status"] == "unassigned"
        assert row["points"] and row["right_spectrum"]["points"]
        assert "delta_frequency_cm1" not in row["stretch_review"]


def test_orca_hess_reweight_mapped_stretch_against_ase(analysis):
    """Synthetic three-spring Cartesian Hessian, no intensities or real ORCA calculation."""
    import numpy as np
    from ase import Atoms, units
    from ase.vibrations.data import VibrationsData

    root, call = analysis
    atoms = Atoms("OHF", positions=[[0, 0, 0], [1, 0, 0], [0, 1.4, 0]], masses=[16, 1, 19])
    hessian = np.zeros((9, 9))
    for i, j, stiffness in [(0, 1, 45), (0, 2, 15), (1, 2, 1)]:
        direction = atoms.positions[j] - atoms.positions[i]
        q = np.zeros((3, 3))
        q[i] = direction / np.linalg.norm(direction)
        q[j] = -q[i]
        hessian += stiffness * np.outer(q, q)
    reference = VibrationsData.from_2d(atoms, hessian)
    target = reference.with_new_masses([16, 2, 19])

    def write(name, vib, *, wrong=False):
        # Keep full native 3N index space and nontrivial column order.
        modes = vib.get_modes().reshape(9, 9).T
        if wrong:
            modes *= np.sqrt(np.repeat([16, 1, 19], 3))[:, None]
        freqs = [0.] * 6 + list(vib.get_frequencies().real[-3:])
        lines = ["$atoms", "3", "O 16 0 0 0", f"H {1 if vib is reference else 2} {1/units.Bohr} 0 0",
                 f"F 19 0 {1.4/units.Bohr} 0", "$vibrational_frequencies", "9",
                 *(f"{i} {f:.8f}" for i, f in enumerate(freqs)), "$normal_modes", "9 9"]
        for columns in ([0, 1, 2, 3, 4], [5, 8, 7, 6]):
            lines.append(" ".join(map(str, columns)))
            for i, row in enumerate(modes):
                lines.append(f"{i} " + " ".join(f"{row[c]:.10e}" for c in columns))
        lines.extend(["$hessian", "9"])
        matrix = hessian * units.Bohr**2 / units.Hartree
        for columns in ([0, 1, 2, 3, 4], [5, 6, 7, 8]):
            lines.append(" ".join(map(str, columns)))
            for i, row in enumerate(matrix):
                lines.append(f"{i} " + " ".join(f"{row[c]:.12e}" for c in columns))
        (root / f"{name}.hess").write_text("\n".join([*lines, "$end", ""]))
        call(operation="import", engine="orca", source_path=f"{name}.hess", output_path=f"{name}.json")

    write("oh", reference)
    write("od", target)
    write("weighted", reference, wrong=True)
    original = (root / "oh.hess").read_text()
    table, matrix = original.split("$hessian")
    for label, body in {
        "missing": table + "$end",
        "constrained": table + "$constraints\n1\n0\n$hessian" + matrix,
        "linear": original.replace(f"F 19 0 {1.4/units.Bohr} 0", "F 19 -3 0 0"),
        "imaginary": original.replace("\n6 ", "\n6 -", 1),
        "mismatch": original.replace(f"{reference.get_frequencies().real[-1]:.8f}", "4000.0"),
    }.items():
        (root / f"{label}.hess").write_text(body)
        call(operation="import", engine="orca", source_path=f"{label}.hess", output_path=f"{label}.json")

    def compare(name="oh", **kwargs):
        return call(operation="ir", path=f"{name}.json", parameters=dict(
            fwhm=20, samples=31, stretch_comparison=dict(bond=[0, 1], **kwargs)))

    both = compare(path="od.json", atom_map=[0, 1, 2])
    assert both["stretch_review"]["status"] == "candidate", both
    single = compare(unconstrained=True, target_masses_u=[16, 2, 19])
    assert single["status"] == "unavailable" and "right_spectrum" not in single
    for result in (single, both):
        review = result["stretch_review"]
        assert review["left"]["index"] == 8
        assert review["right"]["frequency_cm1"] == pytest.approx(target.get_frequencies().real[-1], abs=1e-4)
    assert single["stretch_review"]["method"] == "fixed_cartesian_hessian_mass_reweighting"
    # Independent generalized eigenproblem in SI units, without the ASE frequency converter.
    from scipy.constants import atomic_mass, c, electron_volt
    from scipy.linalg import eigvalsh

    def wavenumber(masses):
        matrix = np.diag(np.repeat(masses, 3)) * atomic_mass
        return np.sqrt(eigvalsh(hessian * electron_volt * 1e20, matrix)[-1]) / (2*np.pi*c*100)

    shift = wavenumber([16, 2, 19]) - wavenumber([16, 1, 19])
    assert single["stretch_review"]["delta_frequency_cm1"] == pytest.approx(shift, abs=.001)
    mismatch = compare("mismatch", unconstrained=True, target_masses_u=[16, 2, 19])
    assert mismatch["stretch_review"]["reason"] == "hessian_printed_frequency_mismatch"
    for row in (
        compare("weighted", path="od.json", atom_map=[0, 1, 2]),
        compare(unconstrained=True, target_masses_u=[16, 2]),
        compare(unconstrained=True, target_masses_u=[16, True, 19]),
        compare(target_masses_u=[16, 2, 19]),
        *(compare(name, unconstrained=True, target_masses_u=[16, 2, 19])
          for name in ("missing", "linear", "imaginary", "constrained")),
    ):
        assert row["stretch_review"]["status"] == "unassigned", row

    # Synthetic second calculation: order of the two high modes is reversed.
    # Not an engine benchmark or a second mass reweighting of the ORCA matrix.
    modes = reference.get_modes()[[-3, -1, -2]].transpose(1, 0, 2)
    displacements = "".join(
        f"     {i}   {z}     " + "  ".join(f"{v:.6f}" for v in row.ravel()) + "\n"
        for i, (z, row) in enumerate(zip(atoms.numbers, modes, strict=True), 1)
    )
    (root / "other.log").write_text(
        "#p HF/def2-SVP Freq\nCharge = 0 Multiplicity = 1\n"
        " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
        " Number Number Type X Y Z\n -----\n 1 8 0 0 0 0\n 2 1 0 1 0 0\n 3 9 0 0 1.4 0\n -----\n"
        " SCF Done: E(RHF) = -173.1 A.U.\n"
        " Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering\n"
        " activities (A**4/AMU), depolarization ratios for plane and unpolarized\n"
        " incident light, reduced masses (AMU), force constants (mDyne/A),\n"
        " and normal coordinates:\n                      1                      2                      3\n"
        "                      A                      A                      A\n"
        " Frequencies --    750.00                 3100.00                3400.00\n"
        "  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z\n"
        + displacements + "\n Atom     1 has atomic number  8 and mass   16.00000\n"
        " Atom     2 has atomic number  1 and mass   1.00000\n"
        " Atom     3 has atomic number  9 and mass   19.00000\n Normal termination of Gaussian 16\n"
    )
    plan = call(tool="chem_compute_research_orchestrate", research_question="这两份计算里的 O-H 是同一个峰吗",
                available_resources={"local_outputs": dict(a="oh.hess", b="other.log")}, execute=True)
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    assert "analysis_handoff" in plan, plan["plan"]["research_task_kinds"]
    handoff = plan["analysis_handoff"]
    assert not handoff["comparison_performed"] and not handoff["spectrum_kind_confirmed"]
    numbers = []
    for label in ("a", "b"):
        route = handoff["independent_sources"][label]
        numbers.append(call(**route["import_request"])["document"]["data"]["atomnos"])
        call(**route["import_request"], output_path=f"pair-{label}.json")
    left, right = numbers
    assert sorted(left) == sorted(right) == [1, 8, 9]  # Only one of each element here.
    template = handoff["mode_template"]
    pair = template["parameters"]["stretch_comparison"]
    assert pair == dict(comparison_kind="mode")  # No guessed atom map, bond or mode numbers.
    pair.update(path="pair-b.json", atom_map=[right.index(z) for z in left],
                bond=[left.index(8), left.index(1)])
    result = call(**template, path="pair-a.json")
    review = result["stretch_review"]
    assert review["status"] == "candidate", review
    assert not review["mass_changes"] and review["absolute_cartesian_overlap"] > .99
    assert (review["left"]["index"], review["right"]["index"]) == (8, 1)
    assert review["delta_frequency_cm1"] == pytest.approx(3100 - reference.get_frequencies().real[-1])
    assert call(**template, path="weighted.json")["stretch_review"]["status"] == "unassigned"
    assert compare(path="pair-b.json", atom_map=[0, 1, 2])["stretch_review"]["status"] == "unassigned"

    # Different molecule: same synthetic springs with Cl replacing F and
    # Cl,O,H order. The closer 3400 line is NOT the local O-H stretch.
    cl_modes = reference.with_new_masses([16, 1, 35]).get_modes()[[-3, -1, -2]].transpose(1, 0, 2)
    cl_rows = "".join(
        f"     {i}   {z}     " + "  ".join(f"{v:.6f}" for v in row.ravel()) + "\n"
        for i, (z, row) in enumerate(zip([17, 8, 1], cl_modes[[2, 0, 1]], strict=True), 1)
    )
    cl = (root / "other.log").read_text().replace(displacements, cl_rows).replace(
        " 1 8 0 0 0 0\n 2 1 0 1 0 0\n 3 9 0 0 1.4 0", " 1 17 0 0 1.4 0\n 2 8 0 0 0 0\n 3 1 0 1 0 0").replace(
        "1 has atomic number  8 and mass   16.00000", "1 has atomic number 17 and mass   35.00000").replace(
        "2 has atomic number  1 and mass   1.00000", "2 has atomic number  8 and mass   16.00000").replace(
        "3 has atomic number  9 and mass   19.00000", "3 has atomic number  1 and mass   1.00000")
    (root / "cl.log").write_text(cl)
    route = call(tool="chem_compute_research_orchestrate", research_question="这两份输出里的 O-H 伸缩峰是同一类振动吗?",
                 available_resources={"local_outputs": dict(a="oh.hess", b="cl.log")})["analysis_handoff"]
    assert "local_bond" in route["next_action"]
    call(**route["independent_sources"]["b"]["import_request"], output_path="cl.json")
    assert compare(path="cl.json", comparison_kind="mode", atom_map=[1, 2, 0])["stretch_review"]["status"] == "unassigned"
    local = dict(path="cl.json", comparison_kind="local_bond")
    assert compare(**local)["stretch_review"]["status"] == "unassigned"
    assert compare(**local, right_bond=[2, 1])["stretch_review"]["status"] == "unassigned"
    pair = compare(**local, right_bond=[1, 2])["stretch_review"]
    assert pair["status"] == "candidate", pair
    assert pair["left"]["index"] == 8 and pair["right"]["index"] == 1
    assert pair["left"]["projection"] > .95 and pair["right"]["projection"] > .95
    assert pair["right"]["bond"] == [1, 2] and pair["right"]["frequency_cm1"] == 3100
    assert abs(pair["left"]["frequency_cm1"] - 3400) < abs(pair["left"]["frequency_cm1"] - 3100)
    assert not {"absolute_cartesian_overlap", "delta_frequency_cm1"} & pair.keys()
    assert pair["left"]["nearest_mode_indices"] == [7]  # ORCA includes rigid columns.
    assert pair["right"]["nearest_gap_cm1"] == 300
    for label, replacement, reason in (
        ("near", "3100.01", None), ("degenerate", "3100.00", "mixed_or_degenerate_stretch"),
        ("imag", "-30.00", "positive_raw_frequencies_required"),
    ):
        (root / f"{label}.log").write_text(cl.replace("3400.00", replacement))
        call(operation="import", engine="gaussian", source_path=f"{label}.log", output_path=f"{label}.json")
        review = compare(path=f"{label}.json", comparison_kind="local_bond", right_bond=[1, 2])["stretch_review"]
        if reason:
            assert review["status"] == "unassigned" and review["reason"] == reason
        else:
            assert review["status"] == "candidate" and "subspace" in review["isolation_review"]
            assert review["right"]["nearest_gap_cm1"] == pytest.approx(.01)
            assert review["right"]["nearest_mode_indices"] == [2]
            assert review["right"]["projection"] == pair["right"]["projection"]
    header = cl[cl.index("  Atom  AN"):cl.index(cl_rows)]
    (root / "novec.log").write_text(cl.replace(header + cl_rows, ""))
    call(operation="import", engine="gaussian", source_path="novec.log", output_path="novec.json")
    missing = compare(path="novec.json", comparison_kind="local_bond", right_bond=[1, 2])
    assert missing.get("stretch_review", {}).get("status") == "unassigned", str(missing)[:350]

    # An existing same-stem .hess above belongs to a different synthetic
    # system. Neither its name nor a 3100 line shared with cl.log is a binding.
    (root / "oh.out").write_text(_outputs("orca", "radical")[0][1].replace("3500.00", "3100.00"))
    plan = call(tool="chem_compute_research_orchestrate",
                research_question="我只有 ORCA .out,没有 .hess,能对上另一份 Gaussian 里同类键的振动吗?",
                available_resources={"local_outputs": dict(a="oh.out", b="cl.log")})
    route = plan["analysis_handoff"]
    assert not plan["side_effects_executed"] and not route["comparison_performed"] and "mode_template" not in route
    output = route["independent_sources"]["a"]
    assert output["mode_review_blocker"] == "same_run_orca_hess_required"
    assert output["import_request"]["source_path"] == "oh.out"
    assert "同名或近频不证明同源" in route["next_action"]
    data = call(**output["import_request"])["document"]["data"]
    assert data["printed_vibrations"]["modes"][-1]["frequency_cm1"] == 3100 and not data.get("vibdisps")
    assert call(**route["independent_sources"]["b"]["import_request"])["document"]["data"]["vibdisps"]

    (root / "empty.hess").write_text("$atoms\n0\n$end\n")
    partial = call(tool="chem_compute_research_orchestrate", research_question="这两份输出里的伸缩峰能对应吗?",
                   available_resources={"local_outputs": dict(a="empty.hess", b="other.log")})["analysis_handoff"]
    assert "mode_template" not in partial
    assert "reason" in partial["independent_sources"]["a"]
    assert "import_request" in partial["independent_sources"]["b"]


def _formamide_endpoint(last, *, reorder=False):
    xyz = [(6, 0, 0), (8, 1.25, 0), (7, -.68, 1.17), (1, -.54, -.93), (1, -1.69, 1.17), (1, *last)]
    if reorder:
        xyz = [(z, -y + 2, x + 3) for z, x, y in reversed(xyz)]
    lines = "".join(f" {i} {z} 0 {x} {y} 0.0\n" for i, (z, x, y) in enumerate(xyz, 1))
    return (
        "#p HF/def2-SVP Opt\nCharge = 0 Multiplicity = 1\n"
        " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
        " Number Number Type X Y Z\n -----\n" + lines + " -----\n SCF Done: E(RHF) = -168.1\n"
        "Optimization completed.\nStationary point found.\n Normal termination of Gaussian 16\n"
    )


def test_research_optimization_pair_checks_hydrogen_sites_before_comparison(analysis):
    """Synthetic formimidic acid OH rotations vs H transfer to formamide."""
    root, call = analysis

    log = _formamide_endpoint
    a, b = root / "imidic.log", root / "other.log"
    a.write_text(log((1.68, .85)))
    b.write_text(log((-.17, 2.04)))
    request = dict(tool="chem_compute_research_orchestrate", research_question="这两个优化结果可不可以当作构象比较",
                   available_resources={"local_outputs": {"a": a.name, "b": b.name}})
    preview = call(**request)
    assert preview["planning_status"] == "ready", preview
    route = preview["analysis_handoff"]
    assert not route["comparison_performed"] and route["tool"] == TOOL

    def inspect_pair():
        result = call(**route["summary_request"])
        assert [r["energy_hartree"] for r in result["rows"]] == [-168.1, -168.1]
        assert "optimization_comparisons" not in result
        return result["conformer_identity_review"]

    change = inspect_pair()
    assert change["reason"] == "hydrogen_attachment_changed", change
    assert [f["hydrogen_sites"][-1]["element"] for f in change["frames"]] == ["O", "N"]
    b.write_text(log((1.68, .85), reorder=True))
    duplicate = inspect_pair()
    assert duplicate["status"] == "same_connectivity_candidate"
    assert duplicate["possible_map_rmsd_angstrom"] < 1e-6
    assert duplicate["geometry_screen"] == "coincident_candidate"
    assert all(f["minimum_modes"]["status"] == "not_seen" for f in duplicate["frames"])
    b.write_text(log((1.68, -.85), reorder=True))
    turn = inspect_pair()
    assert turn["geometry_screen"] == "review_symmetry_and_torsions"
    assert turn["status"] == "same_connectivity_candidate" and turn["possible_map_rmsd_angstrom"] > .1
    b.write_text(b.read_text().replace("Optimization completed.", ""))
    assert inspect_pair()["status"] == "unresolved"


def test_qst2_from_rotated_reordered_optimization_outputs(analysis):
    import numpy as np

    root, call = analysis
    a, b = root / "left-opt.log", root / "right-opt.log"
    a.write_text(_formamide_endpoint((1.68, .85)))
    b.write_text(_formamide_endpoint((-.17, 2.04), reorder=True))
    sources = [dict(path=p.name, engine="gaussian", level="SCF") for p in (a, b)]
    changes = dict(broken_bonds=[[1, 5]], formed_bonds=[[2, 5]])

    def inspect(**policy):
        report = call(operation="output_summaries", parameters=dict(sources=sources, qst2_review=policy))
        assert "optimization_comparisons" not in report
        return report

    sites = inspect()["qst2_review"]
    assert "render_template" not in sites and sites["frames"][0]["hydrogen_sites"][-1]["attached_to"] == 1
    initial = inspect(**changes)
    review = initial["qst2_review"]
    assert review["status"] == "review_mapping" and "render_template" not in review, review
    assert len(review["possible_product_atom_mappings"]) == 2
    order = [5, 4, 3, 2, 1, 0]
    assert order in review["possible_product_atom_mappings"]
    for source, row in zip(sources, initial["rows"], strict=True):
        source.update(row["thermal_source"])
    # Element order alone cannot catch exchanging the carbon-bound H with an N-bound H.
    bad = inspect(**changes, product_atom_mapping=[5, 4, 3, 0, 1, 2])["qst2_review"]
    assert bad["reason"] == "qst2_mapping_conflicts_with_declared_bond_changes"
    assert "render_template" not in bad
    confirmed = inspect(**changes, product_atom_mapping=order)["qst2_review"]
    assert confirmed["heavy_rmsd_angstrom"] < 1e-8, confirmed
    route = confirmed["render_template"]
    assert route["server"] == "gaussian"
    target = root / "03_计算" / "transfer.gjf"
    target.parent.mkdir(exist_ok=True)
    response = call(tool=route["tool"], **route["arguments"], output_path=str(target),
                    route="# HF/def2-SVP Opt=(QST2,CalcFC)")
    assert response["result_status"] == "ok" and target.exists(), str(response)[:1400]
    reactant, product = target.read_text().split("\n0 1\n")[1:]
    xyz = [np.array([line.split()[1:] for line in block.splitlines()[:6]], dtype=float)
           for block in (reactant, product)]
    assert np.allclose(xyz[0][:-1], xyz[1][:-1])
    assert np.allclose(xyz[0][-1], [1.68, .85, 0]) and np.allclose(xyz[1][-1], [-.17, 2.04, 0])
    b.write_text(b.read_text().replace("-168.1", "-168.2"))
    assert "render_template" not in inspect(**changes, product_atom_mapping=order)["qst2_review"]


def test_research_irc_assignment_from_reviewed_reordered_minima(analysis):
    """Synthetic bidirectional H transfer; the forward branch ends at the reactant."""
    root, call = analysis
    left, right = (1.68, .85), (-.17, 2.04)

    def frame(h):
        log = _formamide_endpoint(h)
        return log[log.index(" Standard orientation:"):log.index(" SCF Done:")]

    def path(direction, last):
        marker = f"in {direction.upper()} path direction.\n"
        return (
            "#p HF/def2-SVP IRC\nCharge = 0 Multiplicity = 1\n" + frame((.55, 1.25))
            + "Point Number 1 " + marker + frame((.60, 1.24) if last == left else (.5, 1.26))
            + "Point Number 2 " + marker + frame(last) + "Reaction path calculation complete.\n"
            " SCF Done: E(RHF) = -168.1\nNormal termination of Gaussian 16\n"
        )

    logs = {r: root / ("pair-" + r + ".log") for r in ("product", "reactant", "forward", "reverse")}
    logs["forward"], logs["reverse"] = logs["reverse"], logs["forward"]  # Misleading filenames.
    logs["forward"].write_text(path("forward", left))
    logs["reverse"].write_text(path("reverse", right))
    for role, h in (("reactant", left), ("product", right)):
        opt = _formamide_endpoint(h, reorder=role == "product").replace(" Opt", " Opt Freq", 1)
        logs[role].write_text(opt.replace(" Normal termination", " Frequencies -- 100 200 300\n"*4 + " Normal termination"))

    resources = {"local_outputs": {role: p.name for role, p in logs.items()}}
    request = dict(tool="chem_compute_research_orchestrate", research_question="这个过渡态到底连的是哪两个产物?",
                   available_resources=resources)
    preview = call(**request)
    assert preview["planning_status"] == "ready" and not preview["plan"]["steps"], preview
    assert "analysis_handoff" in preview
    request["research_question"] = "IRC 两边都跑完了\uff0c真的是我这个反应吗\uff1f"
    preview = call(**request)
    assert preview["planning_status"] == "ready" and not preview["plan"]["steps"], preview
    request["research_question"] = "我能确认它连到这两种构型了吗?"
    preview = call(**request, execute=True)
    assert not preview["side_effects_executed"] and not preview["plan"]["steps"]
    assert preview["plan"]["research_task_kinds"] == ["transition_state_irc"]
    route = preview["analysis_handoff"]
    summary = route["summary_request"]
    frames = call(**summary)["qst2_review"]["frames"]
    for spec, frame_data in zip(summary["parameters"]["sources"], frames, strict=True):
        spec.update(frame_data["source"])
    edits = summary["parameters"]["qst2_review"]
    edits.update(broken_bonds=[[1, 5]], formed_bonds=[[2, 5]])
    ambiguous = call(**summary)["qst2_review"]
    assert len(ambiguous["possible_product_atom_mappings"]) == 2 and "irc_endpoint_template" not in ambiguous
    edits["product_atom_mapping"] = [5, 4, 3, 2, 1, 0]
    check = call(**summary)["qst2_review"]["irc_endpoint_template"]
    p = check["parameters"]
    p.update(max_rmsd_angstrom=.10, bond_scale=1.2,
             electronic_model=dict(method="HF", basis="def2-SVP", environment="gas"))
    for role, spec in route["path_sources"].items():
        p["sources"][role] = dict(spec, atom_map=list(range(6)))
    matched = call(**check)
    assert matched.get("assignment") == {"forward": "reactant", "reverse": "product"}, matched
    assert not matched["scientifically_qualified"]
    for role in ("forward", "reverse"):
        original = logs[role].read_text()
        logs[role].write_text(original.split("Reaction path calculation complete.")[0])
        partial = call(**check)
        assert not partial.get("assignment") and partial["failed_source"]["role"] == role
        assert partial["recovery"][0]["roles"] == [role]
        logs[role].write_text(original)
    logs["reverse"].write_text(path("forward", right))
    wrong_direction = call(**check)
    assert wrong_direction["blockers"] and not wrong_direction.get("assignment"), wrong_direction
    logs["reverse"].write_text(path("reverse", right))
    product = p["sources"]["product"]
    product["atom_map"] = [5, 4, 3, 2, 0, 1]
    assert call(**check)["blockers"] == ["reverse_endpoint_not_unique"]
    product["atom_map"] = edits["product_atom_mapping"]
    logs["reverse"].write_text(path("reverse", left))
    assert call(**check)["blockers"] == ["same_or_indistinguishable_endpoints"]
    logs["reverse"].write_text(path("reverse", right))
    logs["product"].write_text(logs["product"].read_text().replace("Optimization completed.\nStationary point found.", ""))
    assert call(**check)["blockers"] == ["product_stationary_point_missing"]
    resources["local_outputs"].pop("product")
    assert "analysis_handoff" not in call(**request)


def test_research_bidirectional_gaussian_irc_requires_reviewed_job_and_minima(analysis):
    from pathlib import Path

    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import linked

    root, call = analysis
    folder = root / "linked-irc"
    folder.mkdir()
    case = linked.__wrapped__(folder)
    path = Path(case["path"])
    original = path.read_text()
    relative = path.relative_to(root).as_posix()
    question = dict(tool="chem_compute_research_orchestrate",
                    research_question="有一份包含两个方向的 IRC 日志,它连接目标两端了吗?")
    preview = call(**question, available_resources={"log_path": relative})
    assert preview["planning_status"] == "ready" and not preview["plan"]["steps"], preview
    request = preview["analysis_handoff"]["path_request"]
    # Two possible IRC jobs: even a perfectly matching final one must not be selected silently.
    path.write_text(original.replace("1.85", "1.55") + original)
    review = call(**request)
    assert review["status"] == "select_segment" and "path_sources" not in review, review
    assert [c["segment_index"] for c in review["path_candidates"]] == [1, 3]
    request["segment_index"] = 3
    request["parameters"]["expected_sha256"] = review["sha256"]
    observed = call(**request)
    assert observed["status"] == "path_only" and not observed["scientifically_qualified"], observed
    assert "assignment" not in observed and observed["origin_rmsd_angstrom"] < 1e-8
    params = case["irc"]
    sources = params.pop("minima")
    for spec in sources.values():
        spec["path"] = Path(spec["path"]).relative_to(root).as_posix()
    files = {"irc": relative, **{role: spec["path"] for role, spec in sources.items()}}
    route = call(**question, available_resources={"local_outputs": files})["analysis_handoff"]
    assert "summary_request" in route and route["path_request"]["source_path"] == relative
    for role, x in (("forward", 1.08), ("reverse", 1.85)):
        assert observed["branches"][role]["last_angstrom"][2][0] == pytest.approx(x)
        sources[role] = dict(observed["path_sources"][role], atom_map=[0, 1, 2])
    params.update(sources=sources, atomnos=[6, 7, 1], charge=0, multiplicity=1)
    check = dict(operation="irc_endpoints", engine="gaussian", parameters=params)
    assert call(**check)["assignment"] == params["expected_assignment"]
    sources["forward"]["segment_index"] = 1
    assert call(**check)["blockers"] == ["bidirectional_irc_segment_mismatch"]
    del sources["forward"]["segment_index"]
    assert call(**check)["blockers"] == ["bidirectional_irc_segment_index_required"]
    path.write_text(original.split(" Initial command:")[1])
    assert call(**request)["reason"] == "irc_source_revision_mismatch"
    assert call(**route["path_request"])["status"] == "path_only"
    path.write_text(path.read_text().replace("Calculation of REVERSE path complete.", ""))
    assert call(**route["path_request"])["status"] == "blocked"


def test_research_small_imaginary_mode_preserves_motion_not_a_cutoff(analysis):
    """Same synthetic printed value, contrasting internal motion and rigid translation."""
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        STATIONARY,
        TABLE,
        frame,
    )

    root, call = analysis
    log = root / "soft-mode.log"
    geometry = (frame(-.24).replace("1 6 0 0 0 0", "1 8 0 0 0 0")
                .replace("2 7 0 2.8", "2 1 0 0.96").replace("0.2 0", "0.93 0"))
    header = " #p HF/STO-3G Opt Freq\n -----\n" + STATE + geometry + ENERGY + " Step number 1\n" + TABLE + STATIONARY
    modes = MODES.replace("1   6 ", "1   8 ").replace("2   7 ", "2   1 ").replace("-100.00", "-4.21")
    log.write_text(header + modes + END)
    request = dict(tool="chem_compute_research_orchestrate", execute=True,
                   research_question="这份频率计算有一个很小的虚频,需要重新优化吗?",
                   available_resources={"log_path": log.name})
    preview = call(**request)
    assert preview["planning_status"] == "ready" and not preview["plan"]["steps"]
    handoff = preview["analysis_handoff"]
    assert "固定频率阈值" in handoff["next_action"]

    def inspect():
        row, = call(**handoff["summary_request"])["rows"]
        review = row["imaginary_review"]
        assert not review["scientifically_qualified"]
        mode, = review["modes"]
        assert mode["frequency_cm1"] == -4.21
        return mode

    def span(mode):
        motion = mode["vibration_request"]
        motion["parameters"].update(frame_count=4, amplitude_angstrom=.05)
        frames = call(**motion)["frames"]
        return abs(math.dist(frames[1][1], frames[1][2]) - math.dist(frames[3][1], frames[3][2]))

    local = inspect()
    assert local["leading_atoms"][0]["source_atom_index"] == 2 and span(local) > .05
    translated = modes.replace("     0.00   0.00   0.00", "     1.00   0.00   0.00", 2)
    log.write_text(header + translated + END)
    assert span(inspect()) < 1e-8
    log.write_text(header + " Frequencies -- -4.21 200 300\n" + END)
    assert "vibration_request" not in inspect()


def test_research_pyscf_water_missing_single_point_reuses_one_receipt(analysis):
    """Replay PySCF 2.15.1 ddCOSMO excerpts (input/model and last SCF result), no new SCF."""
    from pathlib import Path

    root, call = analysis
    xyz, receipts = root / "water-review-formic.xyz", []
    with xyz.open("w") as stream:
        for name in ("trans", "cis"):
            log = root / (name + "-ddcosmo.log")
            raw = (Path(__file__).parent / "fixtures" / "pyscf" / (name + "-ddcosmo.txt")).read_bytes()
            log.write_bytes(raw)
            receipts.append(dict(path=log.name, expected_sha256=hashlib.sha256(raw).hexdigest(), exit_code=0))
            print(5, name, sep="\n", file=stream)
            for line in raw.decode().splitlines():
                if " AA " in line and " Bohr " in line:
                    print(*line.split()[2:6], file=stream)
    question = dict(tool="chem_compute_research_orchestrate", execute=True,
                    research_question="原来甲酸的两种构象,现在只差一个水相单点,哪些能复用?")

    def propose(logs):
        sparse = call(**question, available_resources=dict(source_path=xyz.name, local_outputs=logs))
        assert not sparse["side_effects_executed"] and not sparse["plan"]["steps"]
        args = sparse["analysis_handoff"]["geometry_template"]
        args["parameters"].update(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, symmetry_aware=True)
        return args, call(**args)["single_point_review"]

    # The filename labels and order deliberately disagree with the actual geometries.
    _, both = propose({"trans": receipts[1]["path"], "cis": receipts[0]["path"]})
    assert {m["path"]: m["candidates"][0]["frame_index"] for m in both["matches"]} == {
        receipts[1]["path"]: 1, receipts[0]["path"]: 0,
    }
    assert "observations" not in both and "second_minus_first_kj_mol" not in both
    copy = root / "another-water.log"
    copy.write_bytes((root / receipts[0]["path"]).read_bytes())
    _, duplicate = propose({"a": receipts[0]["path"], "b": copy.name})
    assert "review_template" not in duplicate and duplicate["status"] == "unresolved"
    args, single = propose({"unknown": receipts[0]["path"]})
    candidate = single["review_template"]
    a, = candidate["sources"]
    b, = set(both["review_template"]["sources"]) - {a}
    assert candidate["electronic_model"] == dict(method="RHF", basis="6-31g*", solvation_model="ddCOSMO", epsilon=78.4)
    assert "exit_code" not in candidate["sources"][a]
    # A different, explicit screening basis requires two independent inputs;
    # the old 6-31G* observation cannot satisfy either 3-21G request.
    small = dict(candidate["electronic_model"], basis="3-21g")
    review = dict(selection=candidate["selection"], electronic_model=small)
    args["parameters"]["single_point_review"] = review
    pending = call(**args)["single_point_review"]
    assert pending["status"] == "awaiting_outputs" and not pending["thermal_corrections_applied"]
    assert not pending["population_inferred"] and "second_minus_first_kj_mol" not in pending
    assert len(pending["observations"]) == 2
    assert len({o["fragment_sha256"] for o in pending["observations"]}) == 2
    for obs in pending["observations"]:
        assert json.loads(obs["run_template"]["arguments"]["args"][1]) == small
    review["sources"] = {a: dict(candidate["sources"][a], exit_code=0)}
    assert call(**args)["blockers"] == ["pyscf_single_point_input_or_model_mismatch"]
    args["parameters"]["single_point_review"] = candidate
    assert call(**args)["blockers"] == ["pyscf_actual_exit_code_required"]
    candidate["sources"][a]["exit_code"] = receipts[0]["exit_code"]
    scope = {k: v for k, v in args.items() if k != "operation"}
    plan = call(**question, available_resources=scope)
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"] and "水相自由能" in plan["next_action"]
    request = plan["analysis_handoff"]["workload_request"]
    partial = call(**request)["single_point_review"]
    assert partial["status"] == "awaiting_outputs" and "second_minus_first_kj_mol" not in partial
    ready, missing = partial["observations"]
    assert ready["candidate_id"] == a and ready["sha256"] == receipts[0]["expected_sha256"]
    assert "run_template" not in ready and missing["candidate_id"] == b and "run_template" in missing
    policy = request["parameters"]["single_point_review"]
    policy["sources"][b] = receipts[1]
    complete = call(**request)["single_point_review"]
    assert complete["second_minus_first_kj_mol"] == pytest.approx(9.81104, abs=.001)
    assert not any("run_template" in row for row in complete["observations"])
    policy["electronic_model"]["epsilon"] = 40
    assert call(**request)["blockers"] == ["pyscf_ddcosmo_settings_unconfirmed"]
    policy["electronic_model"]["epsilon"] = 78.4
    policy["sources"] = {a: receipts[1], b: receipts[0]}
    assert call(**request)["blockers"] == ["pyscf_input_geometry_mismatch"]
    policy["sources"] = {a: receipts[0]}
    request["parameters"].update(charge=1, multiplicity=2)
    assert call(**request)["blockers"] == ["smiles_charge_or_multiplicity_mismatch"]


def test_research_formic_gas_and_ddcosmo_gaps_share_frames_and_sign(analysis):
    """Archived gas RRHO logs supply only their SCF energies in this comparison."""
    from pathlib import Path

    root, call = analysis
    xyz = root / "both-media.xyz"
    for name in ("trans", "cis", "cis-ddcosmo", "trans-ddcosmo"):
        raw = (Path(__file__).parent / "fixtures" / "pyscf" / (name + ".txt")).read_bytes()
        (root / (name + ".log")).write_bytes(raw)
    with xyz.open("w") as stream:
        for name in ("trans", "cis"):
            print(5, name, sep="\n", file=stream)
            for line in (root / (name + ".log")).read_text().splitlines():
                if " AA " in line and " Bohr " in line:
                    print(*line.split()[2:6], file=stream)
    logs = dict(a="cis-ddcosmo.log", b="trans.log", c="cis.log", d="trans-ddcosmo.log")
    question = "我有一份水中单点和一份气相频率,能否直接比较不同构象在溶液中的比例?"
    pair = dict(a=logs["a"], b=logs["b"])

    def mixed(sources, **extra):
        plan = call(tool="chem_compute_research_orchestrate", research_question=question, execute=True,
                    available_resources=dict(local_outputs=sources, **extra))
        assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
        route = plan["analysis_handoff"]
        assert not route["comparison_performed"] and not route["population_inferred"]
        assert route["reported_conditions"]["a"]["method"] == "ddCOSMORHF"
        assert route["reported_conditions"]["b"]["temperature_k"] == 298.15
        assert "gas_template" not in route
        return route

    assert "geometry_template" not in mixed(pair)
    for sources in (pair, dict(pair, d=logs["d"])):
        request = mixed(sources, source_path=xyz.name)["geometry_template"]
        settings = request["parameters"]
        settings.update(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, symmetry_aware=True)
        pinned = settings["single_point_review"]["unassigned_outputs"]
        assert {p["path"] for p in pinned} == set(sources.values()) - {"trans.log"}
        policy = call(**request)["single_point_review"]["review_template"]
        assert "gas_sources" not in policy
        for receipt in policy["sources"].values():
            receipt["exit_code"] = 0
        settings["single_point_review"] = policy
        report = call(**request)["single_point_review"]
        assert report["quantity"] == "fixed_geometry_electronic_energy_only"
        assert not report["population_inferred"] and not report["thermal_corrections_applied"]
        if len(sources) == 2:
            assert report["status"] == "awaiting_outputs" and "second_minus_first_kj_mol" not in report
            assert ["run_template" in item for item in report["observations"]] == [True, False]
        else:
            assert report["second_minus_first_kj_mol"] == pytest.approx(9.811042)
            assert "gas_comparison" not in report
    # Deliberately damage one basis tag. Neither the remaining gas record nor
    # the common atom order can rescue the solvent comparison.
    different = root / "wrong-basis.log"
    different.write_text((root / logs["d"]).read_text().replace("basis = 6-31g*", "basis = sto-3g"))
    bad = mixed(dict(pair, d=different.name), source_path=xyz.name)["geometry_template"]
    bad["parameters"].update(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, symmetry_aware=True)
    refused = call(**bad)["single_point_review"]
    assert refused["status"] == "unresolved" and "review_template" not in refused
    # The gas population question must retain the independent solvent inventory,
    # not turn the two extra SCF logs into members of the thermal ensemble.
    question = "旧频率能不能估气相含量,水中还差哪一步?"
    plan = call(tool="chem_compute_research_orchestrate", research_question=question,
                available_resources=dict(source_path=xyz.name, local_outputs=logs), execute=True)
    route = plan["analysis_handoff"]
    assert not plan["side_effects_executed"] and not route["population_inferred"]
    assert set(route["solvent_candidates"]) == {"a", "d"} and set(route["member_templates"]) == {"b", "c"}
    assert "水中单点不能直接加气相热修正" in route["next_action"]
    assert "转动对称数不是构象简并度" in route["next_action"]
    frame_review = route["geometry_template"]
    frame_review["parameters"].update(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, symmetry_aware=True)
    geometry = call(**frame_review)
    policy = geometry["single_point_review"]["review_template"]
    gas = route["gas_template"]
    members = []
    for candidate in geometry["candidates"]:
        pin = policy["gas_sources"][candidate["candidate_id"]]
        assert pin in route["member_templates"].values() and candidate["degeneracy"] is None
        members.append(dict(**pin, exit_code=0, pyscf_fragment=candidate["pyscf_start"]))
    gas["parameters"].update(
        temperature_k=298.15, method="RHF", basis="6-31g*", environment="gas", reference="1atm", target="1atm",
        species=dict(formic=dict(smiles="C(O)=O", charge=0, multiplicity=1, atomnos=[6, 8, 8, 1, 1],
                                 rmsd_angstrom=.1, role="minimum", conformers=members)),
    )
    assert call(**gas)["status"] == "blocked"
    for m in members:
        m["degeneracy"] = 1  # Conditional unit-weight scenario only.
    trans, cis = call(**gas)["conformers"]
    gap = (-188.73853 + 188.74787) * 2625.49964
    assert trans["relative_g_kj_mol"] == 0 and cis["relative_g_kj_mol"] == pytest.approx(gap)
    assert cis["weight"] == pytest.approx(1 / (1 + math.exp(gap * 1000 / (8.314462618 * 298.15))))
    short = call(tool="chem_compute_research_orchestrate", research_question=question,
                 available_resources=dict(local_outputs=pair))
    assert "gas_template" not in short["analysis_handoff"]
    question = "水里甲酸的两个构象还和气相一样稳定吗?"
    pending = mixed(dict(pair, c=logs["c"]), source_path=xyz.name)["geometry_template"]
    settings = pending["parameters"]
    settings.update(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, symmetry_aware=True)
    partial = settings["single_point_review"] = call(**pending)["single_point_review"]["review_template"]
    assert len(partial["gas_sources"]) == 2 and len(partial["sources"]) == 1
    for receipt in (*partial["sources"].values(), *partial["gas_sources"].values()):
        receipt["exit_code"] = 0
    preview = call(**pending)["single_point_review"]
    assert preview["status"] == "awaiting_outputs"
    assert preview["gas_second_minus_first_kj_mol"] == pytest.approx(25.648858)
    assert "gas_comparison" not in preview and "second_minus_first_kj_mol" not in preview
    missing, present = preview["observations"]
    assert missing["gas_point"]["path"] == "trans.log" and "run_template" in missing
    assert present["gas_point"]["path"] == "cis.log" and "run_template" not in present
    assert not preview["population_inferred"] and not preview["thermal_corrections_applied"]
    # The pending trans point must still have an independently matched gas reference.
    partial["gas_sources"][missing["candidate_id"]] = partial["gas_sources"][present["candidate_id"]]
    assert call(**pending)["blockers"] == ["pyscf_input_geometry_mismatch"]
    for query in ("气相还是水里哪个构象更稳定?", "气相频率和水中单点能能否用于构象布居?",
                  "只有气相优化和频率,水相有几个单点,能不能直接算水中构象比例?", question):
        plan = call(tool="chem_compute_research_orchestrate", research_question=query,
                    available_resources=dict(source_path=xyz.name, local_outputs=logs), execute=True)
        assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
        assert plan["plan"]["research_task_kinds"] == ["conformer_reuse"]
        assert "不能直接从单点能差" in plan["analysis_handoff"]["next_action"]
    args = plan["analysis_handoff"]["geometry_template"]
    args["parameters"].update(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, symmetry_aware=True)
    proposed = call(**args)["single_point_review"]
    assert "gas_comparison" not in proposed
    policy = args["parameters"]["single_point_review"] = proposed["review_template"]
    gas = policy["gas_sources"]
    for source in (*policy["sources"].values(), *gas.values()):
        source["exit_code"] = 0
    for sign in (1, -1):
        report = call(**args)["single_point_review"]
        assert all("run_template" not in row for row in report["observations"])
        gaps = report["gas_comparison"]
        assert gaps["gas_second_minus_first_kj_mol"] == pytest.approx(sign * 25.648858)
        assert gaps["solvent_second_minus_first_kj_mol"] == pytest.approx(sign * 9.811042)
        assert gaps["solvent_minus_gas_gap_kj_mol"] == pytest.approx(sign * -15.837815)
        assert not gaps["population_inferred"]
        policy["selection"]["frame_indices"].reverse()
    a, b = gas
    gas[a], gas[b] = gas[b], gas[a]
    assert call(**args)["blockers"] == ["pyscf_input_geometry_mismatch"]
    gas[a], gas[b] = gas[b], gas[a]
    path = root / gas[a]["path"]
    path.write_text(path.read_text().replace("basis = 6-31g*", "basis = sto-3g"))
    gas[a]["expected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert call(**args)["blockers"] == ["pyscf_printed_gas_rhf_model_required"]

@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_candidate_electronic_differences_do_not_promote_a_missing_path(analysis, engine):
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch

    root, call = analysis
    params = batch(root, engine)["parameters"]
    params.pop("reactions")
    species = params["species"]
    species["reactant"]["conformers"].pop()
    del species["ts"]["conformers"][0]["irc"]
    files = {role: role + ".out" for role in species}
    for role, energy in {"reactant": "-112.50", "product": "-112.51", "ts": "-112.47"}.items():
        path = root / files[role]
        text = path.read_text().replace("-112.5\n", energy + "\n")
        if engine == "orca":
            text = text.replace("THE OPTIMIZATION", "*** SCF CONVERGED AFTER 6 CYCLES ***\nTHE OPTIMIZATION")
            text = text.replace(f"FINAL SINGLE POINT ENERGY {energy}\n", "").replace(
                "VIBRATIONAL FREQUENCIES", "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
                f"FINAL SINGLE POINT ENERGY {energy}\nOPTIMIZATION RUN DONE\nVIBRATIONAL FREQUENCIES")
            text = text.replace("def2-SVP\n", "def2-SVP OptTS Freq\n" if role == "ts" else "def2-SVP Opt Freq\n")
        path.write_text(text)
    plan = call(tool="chem_compute_research_orchestrate", research_question="两个极小值和一个候选过渡态,没做 IRC,能先看电子能垒吗?",
                available_resources={"local_outputs": files}, execute=True)
    handoff = plan["analysis_handoff"]
    assert not plan["side_effects_executed"] and "双向" in handoff["next_action"]
    preview = call(tool="chem_compute_research_orchestrate", available_resources={"local_outputs": files},
                   research_question="有反应物、产物和候选过渡态的三份输出,怎样准备双向 IRC 验证?", execute=True)
    assert not preview["side_effects_executed"] and preview["analysis_handoff"] == handoff
    request = handoff["reaction_template"]
    request["parameters"].update(params)

    def review():
        report = call(**handoff["summary_request"])
        assert all("thermal_source" in r for r in report["rows"]), [r.get("reason") for r in report["rows"]]
        sources = {r["path"]: r["thermal_source"] for r in report["rows"]}
        for role, name in files.items():
            species[role]["conformers"][0].update(sources[name])
        result = call(**request)
        reaction, = result["reactions"]
        assert result["status"] == reaction["status"] == "blocked"
        assert "forward_barrier_kj_mol" not in reaction and "reverse_barrier_kj_mol" not in reaction
        return reaction, result["conformers"][-1]

    row, ts = review()
    assert ts["reason"] == "ts_irc_missing" and "IRC" in ts["next_action"]
    gap = row["candidate_electronic_differences"]
    assert gap["imaginary_cm1"] == [-100] and not gap["connectivity_verified"]
    assert gap["sources"]["ts"]["sha256"] == ts["sha256"]
    # Differences of printed E, not the different 0.02/0.03 Ha Gibbs gaps.
    assert gap["ts_minus_minimum_kj_mol"] == pytest.approx({"reactant": 78.76499, "product": 105.01999})
    prep = gap["irc_prepare_template"]
    stem = prep["output_stem"] = "verify-" + engine
    options = prep["parameters"]["prepare"]
    assert options["expected_sha256"] == ts["sha256"]
    assert options["irc"] == dict(atomnos=[6, 8, 1], charge=0, multiplicity=2)
    resources = dict(nprocshared=1, memory="1GB") if engine == "gaussian" else dict(nprocs=1, maxcore_mb=250)
    options.update(max_steps=30, min_imaginary_cm1=50, **resources)
    suffix = ".chk" if engine == "gaussian" else ".gbw"
    old = root / (stem + "-forward" + suffix)
    old.write_bytes(b"previous wavefunction")
    partial = call(**prep)
    assert partial["status"] == "partial" and partial["held_directions"]["forward"]["path"] == old.name
    job, = partial["jobs"]
    assert job["direction"] == "reverse" and not list(root.glob(stem + "-forward.*[fp]"))
    deck = (root / job["input"]["path"]).read_text()
    assert "1.400000" in deck and "def2-SVP" in deck
    if engine == "gaussian":
        assert f"%chk={stem}-reverse.chk" in deck and "CalcFC,Reverse" in deck
    assert old.read_bytes() == b"previous wavefunction"
    prep["output_stem"] += "-new"
    assert [j["direction"] for j in call(**prep)["jobs"]] == ["forward", "reverse"]
    path = root / "ts.out"
    original = path.read_text()
    for bad in (original.replace("-100", "100"), original.replace("def2-SVP", "def2-TZVP")):
        path.write_text(bad)
        assert "candidate_electronic_differences" not in review()[0]
    assert call(**prep)["blockers"] == ["irc_preparation_source_revision_mismatch"]


def test_research_single_gas_geometry_to_water_sp_is_a_pinned_preview(analysis):
    from pathlib import Path

    root, call = analysis
    trans, cis = _formic_rrho_inputs(root)["species"]["formic"]["conformers"]

    def inspect(log, **options):
        plan = call(tool="chem_compute_research_orchestrate", execute=True,
                    research_question="拿一份气相计算的分子结构和振动信息,改成水溶液做单点,哪些东西应该复用,哪些不能?",
                    available_resources=dict(log_path=log, **options))
        assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
        assert "热修正不是水相结果" in plan["next_action"]
        preview = plan["analysis_handoff"]["single_point_preview"]
        assert plan["analysis_handoff"]["comparison_performed"] == ("electronic_comparison" in preview)
        if "electronic_comparison" in preview:
            assert "无需重算" in plan["next_action"] and "不是溶剂化自由能" in plan["next_action"]
        return preview

    first = inspect(trans["path"])
    assert first["pyscf_fragment"] == trans["pyscf_fragment"] and first["atom_map"] == list(range(5))
    assert first["mode_count"] == 9 and first["thermal_correction_reused"] is False
    assert "run_template" not in first
    params = first["parameters_template"]
    assert params["expected_sha256"] == trans["expected_sha256"] and params["exit_code"] is None
    assert params["electronic_model"]["epsilon"] is None
    params["exit_code"] = trans["exit_code"]
    assert "run_template" not in inspect(trans["path"], parameters=params)
    params["electronic_model"]["epsilon"] = 78.4
    assert "run_template" not in inspect(trans["path"], parameters=params)
    params["electronic_model"]["solvation_model"] = "ddCOSMO"
    result = inspect(trans["path"], parameters=params)
    fragment, model = map(json.loads, result["run_template"]["arguments"]["args"])
    assert fragment == trans["pyscf_fragment"]
    assert model == dict(method="RHF", basis="6-31g*", solvation_model="ddCOSMO", epsilon=78.4)
    # Cross-check against the independently archived solvent SCF, without executing any submitted code.
    old = (Path(__file__).parent / "fixtures/pyscf/trans-ddcosmo.txt").read_text()
    (root / "solvent.log").write_text(old)
    probe = dict(params, solvent_source={"path": "solvent.log"})
    lookup = inspect(trans["path"], parameters=probe)
    assert "run_template" not in lookup and "electronic_comparison" not in lookup
    pinned = lookup["solvent_source_template"]
    assert pinned == dict(path="solvent.log", expected_sha256=hashlib.sha256(old.encode()).hexdigest(), exit_code=None)
    assert result["solvent_source_template"]["path"] is None
    pinned["exit_code"] = 0
    probe["solvent_source"] = pinned
    matched = inspect(trans["path"], parameters=probe)
    assert "run_template" not in matched and matched["thermal_correction_reused"] is False
    delta = matched["electronic_comparison"]
    assert delta["quantity"] == "fixed_geometry_electronic_energy_only"
    assert delta["water_point"]["sha256"] == pinned["expected_sha256"]
    assert delta["water_point"]["energy_hartree"] == pytest.approx(-188.769286617769, abs=1e-10)
    assert delta["gas_point"]["energy_hartree"] == pytest.approx(-188.760879155342, abs=1e-10)
    assert delta["water_minus_gas_kj_mol"] == pytest.approx((-188.769286617769+188.760879155342)*2625.49964)
    assert not delta["population_inferred"] and not delta["scientifically_qualified"]

    def blocked(reason):
        review = inspect(trans["path"], parameters=probe)
        assert review["reason"] == reason
        assert "run_template" not in review and "electronic_comparison" not in review

    probe["solvent_source"] = {"path": "missing.log"}
    blocked("local_solvent_log_unreadable")
    probe["solvent_source"] = {"path": "solvent.log", "exit_code": 1}
    blocked("pyscf_single_point_failed")
    probe["solvent_source"] = pinned
    pinned["exit_code"] = 1
    blocked("pyscf_single_point_failed")
    pinned["exit_code"] = 0
    params["electronic_model"]["epsilon"] = 40
    blocked("pyscf_ddcosmo_settings_unconfirmed")
    params["electronic_model"]["epsilon"] = 78.4
    other = (Path(__file__).parent / "fixtures/pyscf/cis-ddcosmo.txt").read_bytes()
    (root / "solvent.log").write_bytes(other)
    blocked("pyscf_single_point_revision_mismatch")
    pinned["expected_sha256"] = hashlib.sha256(other).hexdigest()
    blocked("pyscf_input_geometry_mismatch")
    assert "run_template" not in inspect(cis["path"], parameters=params)
    params["electronic_model"]["basis"] = "def2-svp"
    assert "run_template" not in inspect(trans["path"], parameters=params)
    (root / "solvent.log").write_text(old)
    assert "parameters_template" not in inspect("solvent.log")


def test_gaussian_endpoint_to_independent_orca_single_point_preview(analysis):
    root, call = analysis
    (opt, _, _), frame, end = _outputs("gaussian", "anonymous")
    log = root / "prior.log"
    log.write_text(opt.replace(frame, frame.replace("0.97", "1.12") + " SCF Done: E(UHF) = -74.9\n" + frame))

    def ask(question="在 ORCA 里算同一构型的单点,别重做优化"):
        return call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources=dict(log_path=log.name))

    plan = ask()
    assert not plan["side_effects_executed"] and plan["execution_skipped_reason"] == "analysis_handoff"
    handoff = plan["analysis_handoff"]
    assert handoff["target_engine"] == "orca" and not handoff["execution_performed"]
    switch = "这份 Gaussian 优化结果,换 ORCA 做单点,不再优化。"
    switched = ask(switch)
    assert not switched["side_effects_executed"] and switched["analysis_handoff"] == handoff
    assert ask("Gaussian 优化日志改用 ORCA 单点")["analysis_handoff"] == handoff
    for other in ("ORCA 优化结果换 Gaussian 做单点", "Gaussian 优化结果不要换 ORCA 做单点",
                  "Gaussian 优化结果换 ORCA 做单点,再优化", "Gaussian 和 ORCA 都做单点"):
        assert "analysis_handoff" not in ask(other)
    doc = call(**handoff["import_request"])["document"]
    source = handoff["independent_sources"]["optimization"]
    assert source["sha256"] == doc["source"]["sha256"] and source["frame_index"] == 1
    assert source["atomnos"] == [8, 1] and source["unit"] == "angstrom"
    export = handoff["export_template"]
    export["parameters"]["optimization_candidate"].update(smiles="[OH]", rmsd_angstrom=.001)
    record = call(**export, document=doc, output_path="prior-final.extxyz")
    origin, = record["frame_origins"]
    assert origin["matches_printed_final"] and origin["matches_imported_frame"]
    preview = dict(record["candidate_preview_template"], engine=handoff["target_engine"])
    assert preview["parameters"]["charge"] == 0 and preview["parameters"]["multiplicity"] == 2
    selection = call(**preview)["selection"]
    assert selection["frame_indices"] == [0]
    preview["parameters"].update(review_only=False, selection=selection, nprocs=2, maxcore_mb=1024,
                                 keywords="UHF def2-TZVP SP TightSCF NoAutoStart")
    job, = call(**preview, output_stem="independent")["candidates"]
    deck = (root / job["artifact"]["path"]).read_text()
    assert deck.startswith("! UHF def2-TZVP SP TightSCF NoAutoStart\n%pal nprocs 2 end\n%maxcore 1024\n")
    assert "* xyz 0 2\nO 0.0000000000 0.0000000000 0.0000000000\nH 0.9700000000 " in deck
    assert "analysis_handoff" not in ask("在 ORCA 里重新优化这个构型")
    assert "analysis_handoff" not in ask("不要在 ORCA 里算同一构型的单点")
    log.write_text(opt.replace("Optimization completed.\nStationary point found.", "Optimization stopped."))
    failed = ask(switch)["analysis_handoff"]
    assert "export_template" not in failed and failed["reason"]
    assert call(**failed["summary_request"])["rows"][0]["status"] == "blocked"
    log.write_text(opt.removesuffix(end))
    assert "export_template" not in ask()["analysis_handoff"]
    log.write_text(opt + "--Link1--\n" + opt)
    assert ask()["analysis_handoff"]["reason"] == "select_gaussian_optimization_segment"


def test_existing_single_point_geometry_audit(analysis):
    from pathlib import Path

    root, call = analysis
    log = root / "first.log"
    log.write_bytes((Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes())
    # Synthetic rotated H2 SP for the public two-segment Gaussian archive.
    point = root / "second.out"
    point.write_text("""! HF STO-3G SP TightSCF NoAutoStart
Total Charge Charge .... 0
Multiplicity Mult .... 1
Number of Electrons NEL .... 2
Hartree-Fock type HFTyp .... RHF
CARTESIAN COORDINATES (ANGSTROEM)
--------------------------------
H 1 0 0
H 1.712236 0 0

*** SCF CONVERGED AFTER 5 CYCLES ***
FINAL SINGLE POINT ENERGY -1.10
****ORCA TERMINATED NORMALLY****
""")

    def ask(question):
        return call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources=dict(local_outputs={"B": point.name, "A": log.name}))

    result = ask("第二份单点用的是第一份优化后的结构吗?")
    assert not result["side_effects_executed"]
    h = result["analysis_handoff"]
    assert not h["comparison_performed"]
    request = h["summary_request"]
    initial = call(**request)
    assert initial["single_point_geometry_review"]["reason"] == "select_geometry_segment_explicitly"
    rows = {r["path"]: r for r in initial["rows"]}
    assert rows[log.name]["segment"] == 1 and "Freq" in rows[log.name]["route"]
    inventory = initial["single_point_geometry_review"]["segment_inventory"]
    request["parameters"]["sources"] = [i["source"] for i in inventory if "candidate_role" in i]
    rows = {r["path"]: r for r in call(**request)["rows"]}
    assert rows[log.name]["optimization_converged"] and "Opt" in rows[log.name]["route"]
    assert "SP" in rows[point.name]["route"]
    doc = call(**h["import_template"], engine="gaussian", source_path=log.name, segment_index=0)["document"]
    assert doc["source"]["sha256"] == rows[log.name]["sha256"]
    xyz = call(**h["export_template"], document=doc, output_path="reference-h2.xyz",
               parameters=dict(frame_index=len(doc["data"]["atomcoords"]) - 1))
    check = h["verification_template"]
    for item in check["arguments"]["candidates"]:
        source = item["source"]
        row = rows[source["path"]]
        assert source["engine"] == row["engine"] and "role" not in source
        item.update(charge=0, multiplicity=1)
        source.update(role="optimization" if source["path"] == log.name else "single_point",
                      sha256=row["sha256"], segment_index=row["segment"])
    report = call(tool=check["tool"], project_root=str(root), **check["arguments"],
                  geometry_path=xyz["path"], geometry_sha256=xyz["sha256"],
                  model=dict(method="HF", basis="STO-3G", environment="gas", reference="RHF"),
                  max_rmsd_angstrom=.0001, spin_tolerance=.05)
    assert report["call_status"] == "ok", report
    report = report["result"]
    assert all(c["status"] == "verified" and c["source"]["rmsd_angstrom"] < 1e-8 for c in report["candidates"])
    assert not report["comparable_pairs"]
    assert "verification_template" not in ask("换 ORCA 做单点,不再优化").get("analysis_handoff", {})

    point.write_text(point.read_text().replace("HF STO-3G", "B3LYP def2-SVP"))
    geometry = ask("两份日志只想核对单点几何,两种方法本来就不同")["analysis_handoff"]["summary_request"]
    for source in geometry["parameters"]["sources"]:
        if source["path"] == log.name:
            source["segment_index"] = 0
    review = call(**geometry)["single_point_geometry_review"]
    assert review["status"] == "measured" and review["max_rmsd_angstrom"] < 1e-8
    assert not review["ranking_performed"] and not review["isotope_identity_verified"]
    assert review["single_point"]["source"]["expected_sha256"] == hashlib.sha256(point.read_bytes()).hexdigest()
    assert review["optimization"]["source"]["segment_index"] == 0
    point.write_text(point.read_text().replace("****ORCA", "CARTESIAN COORDINATES (ANGSTROEM)\n"
                                               "------------------\nH 1 0 0\nH 2.1 0 0\n\n****ORCA"))
    changed = call(**geometry)["single_point_geometry_review"]
    assert changed["max_rmsd_angstrom"] == pytest.approx(.193882)
    assert changed["sp_internal_max_rmsd_angstrom"] == pytest.approx(.193882)

    # Both logs have multiple jobs, with opposite ordering of their frequency segments.
    sp = point.read_text().split("FINAL SINGLE POINT ENERGY")[0] + (
        "FINAL SINGLE POINT ENERGY -1.10\n****ORCA TERMINATED NORMALLY****\n"
    )
    freq = sp.replace(" SP ", " Freq ").replace("****ORCA", "VIBRATIONAL FREQUENCIES\n"
                                             "5: 4200.00 cm**-1\nNORMAL MODES\n****ORCA")
    point.write_text(freq + sp)
    unselected = ask("第二份单点用的是第一份优化后的结构吗?")["analysis_handoff"]["summary_request"]
    entries = call(**unselected)["single_point_geometry_review"]["segment_inventory"]
    candidates = {item["candidate_role"]: item["source"] for item in entries if "candidate_role" in item}
    assert len(entries) == 4 and sum("candidate_role" in item for item in entries) == 2
    assert candidates["optimization"]["segment_index"] == 0 and candidates["single_point"]["segment_index"] == 1
    selected = deepcopy(unselected)
    selected["parameters"]["sources"] = list(candidates.values())
    assert call(**selected)["single_point_geometry_review"]["max_rmsd_angstrom"] < 1e-8

    # Controlled concatenation of two complete optimizations. A previous
    # selection cannot follow the changed bytes and neither job wins by default.
    raw = log.read_bytes()
    end = raw.index(b"\n", raw.index(b" Normal termination of Gaussian")) + 1
    log.write_bytes(raw[:end] + raw)
    assert call(**selected)["single_point_geometry_review"]["status"] == "unresolved"
    multiple = call(**unselected)["single_point_geometry_review"]
    assert multiple["status"] == "unresolved" and "max_rmsd_angstrom" not in multiple
    assert [r["source"]["segment_index"] for r in multiple["segment_inventory"]
            if r.get("candidate_role") == "optimization"] == [0, 1]


def test_sp_geometry_review_reverse_engine_roles(analysis):
    root, call = analysis
    (opt, _, _), _, _ = _outputs("orca", "opt")
    (_, _, sp), _, _ = _outputs("gaussian", "sp")
    (root / "first-out.out").write_text(opt)
    (root / "other-method.log").write_text(sp)
    params = dict(single_point_geometry_review=True, sources=[
        dict(path="first-out.out", engine="orca", level="FINAL"),
        dict(path="other-method.log", engine="gaussian", level="SCF"),
    ])
    review = call(operation="output_summaries", parameters=params)["single_point_geometry_review"]
    assert review["status"] == "measured", review
    assert review["max_rmsd_angstrom"] < 1e-8
    assert review["single_point"]["engine"] == "gaussian" and review["optimization"]["engine"] == "orca"


def test_archived_media_directories_recover_gas_frames_without_xyz(analysis):
    from pathlib import Path

    root, call = analysis
    fixtures = Path(__file__).parent / "fixtures" / "pyscf"
    dirs = dict(a="phase-a", b="phase-b")
    for folder, names in zip(dirs.values(), [("trans", "cis"), ("cis-ddcosmo", "trans-ddcosmo")], strict=True):
        (root / folder).mkdir()
        for i, name in enumerate(names):
            (root / folder / f"{i}.log").write_bytes((fixtures / f"{name}.txt").read_bytes())

    def ask(outputs):
        result = call(tool="chem_compute_research_orchestrate", execute=True,
                      research_question="我之前算的那两份水中的结果,和气相相比顺序变了吗?",
                      available_resources=dict(local_outputs=outputs))
        assert not result["side_effects_executed"]
        return result.get("analysis_handoff", {})

    route = ask(dirs)
    assert route["reported_conditions"]["log2"]["printed_epsilon"] == "78.4"
    assert not route["comparison_performed"] and not route["population_inferred"]
    template = route["geometry_template"]
    settings = template["parameters"]
    settings.update(smiles="C(O)=O", rmsd_angstrom=.1, symmetry_aware=True)
    preview = call(**template)
    assert preview["review_only"] and preview["selection"]["frame_indices"] == [0, 1]
    policy = preview["single_point_review"]["review_template"]
    settings["single_point_review"] = policy
    assert call(**template)["blockers"] == ["pyscf_actual_exit_code_required"]
    for group in ("sources", "gas_sources"):
        for pin in policy[group].values():
            pin["exit_code"] = 0
    report = call(**template)["single_point_review"]
    assert report["gas_second_minus_first_kj_mol"] == pytest.approx(25.648858)
    assert report["second_minus_first_kj_mol"] == pytest.approx(9.811042)
    assert not report["thermal_corrections_applied"] and not report["population_inferred"]
    x, y = policy["sources"]
    policy["sources"][x], policy["sources"][y] = policy["sources"][y], policy["sources"][x]
    assert call(**template)["blockers"] == ["pyscf_input_geometry_mismatch"]
    first = root / "phase-a/0.log"
    first.write_bytes(first.read_bytes() + b"\n")
    assert call(**template)["blockers"] == ["pyscf_single_point_revision_mismatch"]
    (root / "phase-a/extra.log").write_bytes(first.read_bytes())
    assert not ask(dirs) and not ask(dict(a="../phase-a", b="phase-b"))


def test_research_candidate_saddle_review_checks_direction_before_connectivity(analysis):
    from packages.chem_compute_gaussian.tests.test_linked_irc_gate import (
        END,
        ENERGY,
        MODES,
        STATE,
        STATIONARY,
        TABLE,
        frame,
    )

    root, call = analysis
    log = root / "transfer-candidate.log"
    header = (" #p HF/STO-3G Opt=(TS,CalcFC) Freq\n -----\n" + STATE + frame(1.4) + ENERGY
              + " Step number 1\n" + TABLE + STATIONARY)
    log.write_text(header + MODES + END)
    plan = call(tool="chem_compute_research_orchestrate", execute=True,
                research_question="这条反应的过渡态算出来了,怎么确认是想要的那个?",
                available_resources={"log_path": log.name})
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    route = plan["analysis_handoff"]
    assert "双向 IRC" in route["next_action"] and "预期成断键" in route["next_action"]

    def diagnose(modes):
        log.write_text(header + modes + END)
        row, = call(**route["summary_request"])["rows"]
        review = row["imaginary_review"]
        assert not review["scientifically_qualified"]
        return review

    def motion(review):
        assert review["negative_count"] == 1
        mode, = review["modes"]
        assert mode["frequency_cm1"] == -100 and mode["leading_atoms"][0]["source_atom_index"] == 2
        request = mode["vibration_request"]
        request["parameters"].update(frame_count=4, amplitude_angstrom=.05)
        frames = call(**request)["frames"]
        return [math.dist(frames[1][i], frames[1][2]) - math.dist(frames[3][i], frames[3][2]) for i in (0, 1)]

    a, b = motion(diagnose(MODES))
    assert a*b < 0  # Hydrogen transfer: one bond shortens while the other lengthens.
    a, b = motion(diagnose(MODES.replace("1.00   0.00   0.00", "0.00   1.00   0.00", 1)))
    assert a*b > 0  # Same leading atom and imaginary frequency, different direction.
    assert diagnose(MODES.replace("200.00", "-200.00"))["negative_count"] == 2


def test_gas_reference_can_be_inspected_before_adsorption_models_exist(analysis):
    from pathlib import Path

    root, call = analysis
    log = root / "reference.log"
    fixture = Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log"
    log.write_bytes(fixture.read_bytes())

    def ask(question):
        return call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources={"log_path": log.name})

    plan = ask("氢分子做气相参照,只有一份旧量化输出,能直接拿来和表面吸附能一起算吗?")
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    route = plan["analysis_handoff"]
    assert route["inventory_only"] and not route["comparison_performed"]
    assert route["reference_compatibility"] == "unverified"
    assert "不同方法" in route["next_action"] and "1/2 E(H2)" in route["next_action"]
    row, = call(**route["summary_request"])["rows"]
    assert "RHF/STO-3G" in row["route"] and row["segment"] == 1
    assert row["thermal_source"]["expected_sha256"] == hashlib.sha256(fixture.read_bytes()).hexdigest()
    geometry = row["evidence"]["geometry"]
    assert geometry["atomnos"] == [1, 1] and geometry["state"] == [0, 1]
    assert row["energy_hartree"] == pytest.approx(-1.11750588511, abs=1e-10)
    table = row["evidence"]["thermochemistry"]
    assert table["temperature_kelvin"] == 298.15 and table["pressure_atm"] == 1
    assert table["zero_point_correction_hartree"] == .012487
    assert table["thermal_correction_gibbs_hartree"] == .001079
    assert table["sum_electronic_thermal_gibbs_hartree"] == -1.116427
    log.write_bytes(fixture.read_bytes() + b"\n")
    assert call(**route["summary_request"])["rows"][0]["reason"] == "reviewed_source_revision_mismatch"
    assert "analysis_handoff" not in ask("不要读取这份气相参考,怎么计算表面吸附能?")
    assert "analysis_handoff" not in ask("这份表面吸附能结果对吗?")


def test_reference_energy_review_keeps_linked_frequency_and_correlated_sp_separate(analysis):
    root, call = analysis
    log = root / "reference-linked.log"
    (opt, freq, point), _, _ = _outputs("gaussian", "synthetic-OH")
    log.write_text(" Entering Gaussian System, Link 0=g16\n" + opt
                   + " Link1:  Proceeding to internal job step number  2.\n" + freq
                   + " Link1:  Proceeding to internal job step number  3.\n" + point.replace("-75.0", "-75.1"))

    def ask(question):
        return call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources={"log_path": log.name})

    plan = ask("我的参照能量是哪个值?")
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    route = plan["analysis_handoff"]
    assert route["inventory_only"] and route["reference_compatibility"] == "unverified"
    assert "segment_review_request" in route["next_action"] and "组合方案" in route["next_action"]
    result = call(**route["summary_request"])
    replay = result["segment_review_request"]
    segments = call(**replay)
    a, b, c = segments["rows"]
    assert [row["segment"] for row in (a, b, c)] == [0, 1, 2]
    assert a["optimization_converged"] and "Freq" in b["route"] and "MP2" in c["route"]
    assert b["energy_hartree"] == -75
    assert b["evidence"]["thermochemistry"]["sum_electronic_thermal_gibbs_hartree"] == -74.99
    assert c["evidence"]["thermochemistry"]["status"] == "unavailable"
    assert c["energy_selection"]["kind"] == "scf_reference" and c["energy_hartree"] == -75.1
    assert c["printed_electronic"]["correlated_total_hartree"] == {"MP2": -75.2}
    first, _, last = replay["parameters"]["sources"]
    audit = call(operation="output_summaries", parameters=dict(
        sources=[first, last], single_point_geometry_review=True,
    ))["single_point_geometry_review"]
    assert audit.get("max_rmsd_angstrom", 1) < 1e-8 and not audit["ranking_performed"], audit
    selected, = call(operation="output_summaries", parameters=dict(sources=[dict(last, level="MP2")]))["rows"]
    assert selected["energy_selection"]["kind"] == "correlated_electronic"
    assert selected["energy_hartree"] == -75.2 and not selected["scientifically_qualified"]
    assert "analysis_handoff" not in ask("别读文件,我的参照能量是哪个值?")
    log.write_text(log.read_text() + "\n")
    assert all(row["reason"] == "reviewed_source_revision_mismatch" for row in call(**replay)["rows"])


def test_surface_reference_pair_reports_segment_specific_masses_and_conditions(analysis):
    from pathlib import Path

    root, call = analysis
    fixture = Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log"
    old, new = root / "earlier.log", root / "latest.log"
    old.write_bytes(fixture.read_bytes())
    # Synthetic conflict probe only: changed isotope/pressure fields, not a calculated D2 spectrum.
    new.write_text(fixture.read_text().replace("mass   1.00783", "mass   2.01410")
                   .replace("Pressure   1.00000", "Pressure   2.00000") +
                   " Link1:  Proceeding to internal job step number  3.\n"
                   "#p MP2/def2-TZVP SP\n\n synthetic\nCharge = 0 Multiplicity = 1\n"
                   " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
                   " Number Number Type X Y Z\n -----\n 1 1 0 0 0 0.013882\n 2 1 0 0 0 0.726118\n -----\n"
                   " SCF Done: E(RHF) = -1.12\n EUMP2 = -1.15\n Normal termination of Gaussian 16\n")

    def ask(question, a, b):
        return call(tool="chem_compute_research_orchestrate", research_question=question,
                    available_resources={"local_outputs": {"a": a.name, "b": b.name}})

    question = "我发现两个气相 H₂ 文件,哪一个适合作表面计算的参照?"
    preview = ask(question, new, old)
    route = preview["analysis_handoff"]
    assert not preview["side_effects_executed"] and not route["comparison_performed"]
    assert route["reference_compatibility"] == "unverified" and "isotope_masses_amu" in route["next_action"]
    last = call(**route["summary_request"])
    replay = last["segment_review_request"]
    rows = {(r["path"], r["segment"]): r for r in call(**replay)["rows"]}
    assert len(rows) == 5
    h, d, sp = rows[old.name, 1], rows[new.name, 1], rows[new.name, 2]
    assert h["route"] == d["route"] and "RHF/STO-3G" in h["route"]
    gh, gd = (r["evidence"]["geometry"] for r in (h, d))
    assert gh["coordinates_angstrom"] == gd["coordinates_angstrom"]
    assert gh["isotope_masses_amu"] == [1.00783] * 2 and gd["isotope_masses_amu"] == [2.01410] * 2
    assert [r["evidence"]["thermochemistry"]["pressure_atm"] for r in (h, d)] == [1, 2]
    assert "MP2" in sp["route"] and sp["energy_hartree"] == -1.12
    assert sp["printed_electronic"]["correlated_total_hartree"] == {"MP2": -1.15}
    assert sp["evidence"]["thermochemistry"]["status"] == "unavailable"
    reverse = ask("两个气相参照哪个能用于表面吸附能?", old, new)["analysis_handoff"]
    assert reverse["independent_sources"]["a"] == route["independent_sources"]["b"]
    assert "analysis_handoff" not in ask(question, old, old)
    assert "analysis_handoff" not in ask("不要读文件。" + question, new, old)
    new.write_text(new.read_text() + "\n")
    stale = call(**route["summary_request"])["rows"]
    assert stale[0]["reason"] == "reviewed_source_revision_mismatch" and stale[1]["status"] == "available"


def test_ideal_gas_hydrogen_atm_to_bar_shift_uses_original_frequency_table(analysis):
    from pathlib import Path

    from scipy.constants import Avogadro, R, elementary_charge, physical_constants

    root, call = analysis
    path = root / "h2-pressure.log"
    path.write_bytes((Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes())
    preview = call(tool="chem_compute_research_orchestrate",
                   research_question="氢气压力由 1 atm 到 1 bar,298.15 K 下每个 H 的气相参考修正差多少?",
                   available_resources=dict(log_path=path.name))
    route = preview["analysis_handoff"]
    assert "standard_shift_hartree" in route["next_action"] and not preview["side_effects_executed"]
    segments = call(**call(**route["summary_request"])["segment_review_request"])
    opt, freq = segments["rows"]
    assert opt["optimization_converged"] and "RHF/STO-3G" in freq["route"]
    geometry = freq["evidence"]["geometry"]
    assert geometry["atomnos"] == [1, 1] and geometry["state"] == [0, 1]
    member = dict(freq["thermal_source"], degeneracy=1, expected_rotational_symmetry_number=2)
    spec = dict(smiles="[H][H]", rmsd_angstrom=.001, role="minimum", charge=0, multiplicity=1,
                atomnos=geometry["atomnos"], conformers=[member])
    params = dict(ensemble_only=True, environment="gas", method="HF", basis="STO-3G", species={"H2": spec},
                  temperature_k=298.15, reference="1atm", target="1bar")

    def evaluate(**overrides):
        return call(operation="reaction_free_energies", engine="gaussian", parameters=dict(params, **overrides))

    original, = evaluate(target="1atm")["conformers"]
    changed, = evaluate()["conformers"]
    assert changed["status"] == "used" and original["standard_shift_hartree"] == 0
    for key in ("electronic_hartree", "printed_g_hartree", "thermal_correction_hartree", "observed_pressure_atm"):
        assert changed[key] == original[key]
    delta = changed["standard_shift_hartree"]
    assert changed["g_hartree"] - original["g_hartree"] == pytest.approx(delta, abs=1e-15)
    joules_per_h = delta * physical_constants["Hartree energy"][0] / 2
    assert joules_per_h * Avogadro == pytest.approx(R * 298.15 * math.log(100000 / 101325) / 2)
    assert joules_per_h / elementary_charge == pytest.approx(-0.0001690955364)
    assert evaluate(temperature_k=350)["conformers"][0]["reason"] == "temperature_or_reference_pressure_mismatch"
    for override in (dict(reference="1M"), dict(environment="water")):
        assert evaluate(**override)["status"] == "blocked"


def test_research_composite_review_requires_explicit_single_point_and_model(analysis):
    from pathlib import Path

    root, call = analysis
    freq, point = root / "linked-h2.log", root / "synthetic-mp2.log"
    freq.write_bytes((Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes())
    point.write_text(
        " Entering Gaussian System, Link 0=g16\n#p MP2/def2-TZVP SP\n\n synthetic\nCharge = 0 Multiplicity = 1\n"
        " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
        " Number Number Type X Y Z\n -----\n 1 1 0 0 0 0.013882\n 2 1 0 0 0 0.726118\n -----\n"
        " SCF Done: E(RHF) = -1.12\n EUMP2 = -1.15\n Normal termination of Gaussian 16\n"
    )

    def inspect():
        preview = call(tool="chem_compute_research_orchestrate",
                       research_question="我有一个频率结果和一个电子单点结果,方法不同,可以组合自由能吗?",
                       available_resources=dict(local_outputs={"a": point.name, "b": freq.name}))
        route = preview["analysis_handoff"]
        assert not preview["side_effects_executed"] and not route["comparison_performed"]
        assert route["inventory_only"] and "single_point_model" in route["next_action"]
        report = call(**route["summary_request"])
        rows = call(**report["segment_review_request"])["rows"]
        return {(r["path"], r["segment"]): r for r in rows}

    rows = inspect()
    assert rows[freq.name, 0]["optimization_converged"]
    f, s = rows[freq.name, 1], rows[point.name, 0]
    assert f["evidence"]["thermochemistry"]["temperature_kelvin"] == 298.15
    assert s["printed_electronic"]["correlated_total_hartree"]["MP2"] == -1.15
    member = dict(f["thermal_source"], degeneracy=1)
    species = dict(smiles="[H][H]", rmsd_angstrom=.001, role="minimum", charge=0, multiplicity=1,
                   atomnos=[1, 1], conformers=[member])
    params = dict(ensemble_only=True, environment="gas", method="HF", basis="STO-3G", species={"H2": species},
                  temperature_k=298.15, reference="1atm", target="1atm")

    def review(**options):
        result = call(operation="reaction_free_energies", engine="gaussian", parameters=dict(params, **options))
        return result["conformers"][0]

    assert review()["g_hartree"] == -1.116427
    model = dict(method="MP2", basis="def2-TZVP", environment="gas", max_rmsd_angstrom=.0001)
    assert review(single_point_model=model)["reason"] == "explicit_single_point_source_required"
    member["single_point"] = s["thermal_source"]
    assert review()["reason"] == "explicit_single_point_model_required"
    params["single_point_model"] = model
    result = review()
    assert result["status"] == "used" and result["single_point_rmsd_angstrom"] < 1e-8
    assert result["single_point"]["energy_selection"]["label"] == "EUMP2"
    assert result["thermal_correction_hartree"] == pytest.approx(-1.116427 - f["energy_hartree"])
    assert result["g_hartree"] == pytest.approx(-1.15 + result["thermal_correction_hartree"])
    assert review(temperature_k=320)["reason"] == "temperature_or_reference_pressure_mismatch"
    point.write_text(point.read_text().replace("0.726118", "0.826118"))
    assert review()["reason"] == "single_point_source_revision_mismatch"
    member["single_point"] = inspect()[point.name, 0]["thermal_source"]
    assert review()["reason"] == "single_point_geometry_mismatch"


def test_single_media_folder_reviews_printed_gaps_without_inventing_exit_codes(analysis):
    from pathlib import Path

    root, call = analysis
    folder = root / "archived"
    folder.mkdir()
    fixtures = Path(__file__).parent / "fixtures/pyscf"
    # Neither lexicographic pairing nor reading the names gives the gas/solution correspondence.
    for i, key in enumerate(("cis-ddcosmo", "trans", "cis", "trans-ddcosmo")):
        (folder / f"{i}.txt").write_bytes((fixtures / f"{key}.txt").read_bytes())
    (folder / "notes.txt").write_text("unrelated text\n")
    (folder / "older").mkdir()
    (folder / "older/extra.txt").write_bytes((folder / "0.txt").read_bytes())

    def ask():
        result = call(tool="chem_compute_research_orchestrate", research_question="水里会改变两个构象的稳定顺序吗?",
                      available_resources=dict(local_outputs={"folder": folder.name}))
        assert not result["side_effects_executed"] and not result["plan"]["steps"]
        return result.get("analysis_handoff", {})

    handoff = ask()
    assert not handoff["population_inferred"] and "优化与频率" in handoff["next_action"]
    assert {p["path"] for p in handoff["independent_sources"].values()} == {f"archived/{i}.txt" for i in range(4)}
    args = handoff["geometry_template"]
    args["parameters"].update(smiles="C(O)=O", rmsd_angstrom=.1, symmetry_aware=True)
    proposal = call(**args)["single_point_review"]
    assert proposal["status"] == "review_source_candidates" and "gas_comparison" not in proposal
    printed = proposal["printed_gap_preview"]
    assert not printed["exit_codes_verified"] and not printed["scientifically_qualified"]
    assert not printed["thermal_corrections_applied"] and not printed["population_inferred"]
    assert printed["electronic_model"]["epsilon"] == 78.4
    assert printed["gas_second_minus_first_kj_mol"] == pytest.approx(25.648858)
    assert printed["solvent_second_minus_first_kj_mol"] == pytest.approx(9.811042)
    assert printed["solvent_minus_gas_gap_kj_mol"] == pytest.approx(-15.837815)
    pairs = [(r["gas_point"]["path"], r["path"]) for r in printed["observations"]]
    assert pairs == [("archived/1.txt", "archived/3.txt"), ("archived/2.txt", "archived/0.txt")]
    args["parameters"]["single_point_review"] = proposal["review_template"]
    assert call(**args)["blockers"] == ["pyscf_actual_exit_code_required"]

    # One different dielectric is not a second point on a common solvent model.
    source = folder / "0.txt"
    source.write_text(source.read_text().replace("eps = 78.4", "eps = 40.0"))
    args = ask()["geometry_template"]
    args["parameters"].update(smiles="C(O)=O", rmsd_angstrom=.1, symmetry_aware=True)
    mismatch = call(**args)["single_point_review"]
    assert mismatch["status"] == "unresolved" and "printed_gap_preview" not in mismatch
    (folder / "extra.txt").write_bytes(source.read_bytes())
    assert not ask()


def test_one_solvent_output_identifies_unmatched_gas_frame_from_folder(analysis):
    from pathlib import Path

    root, call = analysis
    fixtures = Path(__file__).parent / "fixtures/pyscf"
    folder = root / "partial-media"
    folder.mkdir()
    for index, name in enumerate(("trans", "cis")):
        (folder / f"{index}.txt").write_bytes((fixtures / f"{name}.txt").read_bytes())

    def inspect(question):
        result = call(tool="chem_compute_research_orchestrate", research_question=question,
                      available_resources=dict(local_outputs={"archive": folder.name}))
        assert not result["side_effects_executed"] and not result["plan"]["steps"]
        route = result["analysis_handoff"]
        assert not route["comparison_performed"] and "missing_solvent_candidate" in route["next_action"]
        args = route["geometry_template"]
        args["parameters"].update(smiles="C(O)=O", rmsd_angstrom=.1, symmetry_aware=True)
        return args, call(**args)["single_point_review"]

    point = folder / "other.txt"
    for missing, name in enumerate(("cis", "trans")):
        point.write_bytes((fixtures / f"{name}-ddcosmo.txt").read_bytes())
        args, review = inspect("现有几何能不能只生成缺失的水中单点输入?" if missing else "够比较吗?没算的那个是哪一个?")
        assert review["status"] == "review_source_candidates" and not review["scientifically_qualified"]
        assert not {"printed_gap_preview", "gas_comparison", "run_template"} & review.keys()
        gap = review["missing_solvent_candidate"]
        assert gap["scope"] == "unmatched_in_supplied_outputs_only" and not gap["exit_codes_verified"]
        assert gap["frame_index"] == missing and gap["gas_source"]["path"] == f"partial-media/{missing}.txt"
        assert gap["printed_model"]["epsilon"] == 78.4
        policy = review["review_template"]
        assert policy["gas_sources"][gap["candidate_id"]] == gap["gas_source"]
        assert gap["candidate_id"] not in policy["sources"]
        args["parameters"]["single_point_review"] = policy
        assert call(**args)["blockers"] == ["pyscf_actual_exit_code_required"]

        # Synthetic success receipts exercise the replay path only; never execute the template.
        for pin in (*policy["gas_sources"].values(), *policy["sources"].values()):
            pin["exit_code"] = 0
        replay = call(**args)
        report = replay["single_point_review"]
        assert report["status"] == "awaiting_outputs" and "gas_comparison" not in report
        pending, = (row for row in report["observations"] if "run_template" in row)
        assert pending["candidate_id"] == gap["candidate_id"] and pending["frame_index"] == missing
        fragment, model = map(json.loads, pending["run_template"]["arguments"]["args"])
        assert fragment == replay["candidates"][missing]["pyscf_start"] and model == gap["printed_model"]

    # Unmatched coordinates do not establish which other calculation is missing.
    point.write_text(point.read_text().replace("-0.024607810500", "-0.224607810500"))
    _, review = inspect("水里会改变两个构象的稳定顺序吗?")
    assert review["status"] == "unresolved" and "missing_solvent_candidate" not in review


def test_two_reactants_activation_inventory_without_product_or_path(analysis):
    """Synthetic H2 + OH inventory, not an electronic structure calculation."""
    from chem_compute_core.molecular_reactions import KJ, standard_shift_hartree

    root, call = analysis
    def log(rows, mult, freq, energy, g):
        geometry = "".join(f" {i} {z} 0 {x} {y} 0\n" for i, (z, x, y) in enumerate(rows, 1))
        return (f"#p HF/def2-SVP Opt Freq\nCharge = 0 Multiplicity = {mult}\n"
                " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
                " Number Number Type X Y Z\n -----\n" + geometry + " -----\n"
                f"SCF Done: E({'RHF' if mult == 1 else 'UHF'}) = {energy}\n"
                "Optimization completed.\nStationary point found.\n Frequencies -- " + freq
                + "\nTemperature 298.15 Kelvin. Pressure 1.00 Atm.\n"
                f"Sum of electronic and thermal Free Energies= {g}\nNormal termination of Gaussian\n")

    oh = [(8, 0, 0), (1, 0, .97)]
    h2 = [(1, 0, 0), (1, .74, 0)]
    ts = log([*oh, (1, 1.3, 0), (1, 2.3, 0)], 2, "-600 200 300\n Frequencies -- 400 2300 3400", -76.08, -76.05)
    (root / "a.log").write_text(ts.replace("Opt Freq", "Opt=(TS,CalcFC) Freq"))
    (root / "b.log").write_text(log(h2, 1, "4400", -1.11, -1.10))
    (root / "c.log").write_text(log(oh, 2, "3500", -75.0, -74.99))
    plan = call(tool="chem_compute_research_orchestrate", execute=True,
                research_question="我只有两个反应物和一个过渡态的 Gaussian 输出,能不能算活化自由能?",
                available_resources={"local_outputs": dict(a="a.log", b="b.log", c="c.log")})
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    review = plan["analysis_handoff"]
    assert review["inventory_only"] and not review["comparison_performed"] and "reaction_template" not in review
    assert "G(TS)-G(A)-G(B)" in review["next_action"] and "双向 IRC" in review["next_action"]
    rows = call(**review["summary_request"])["rows"]
    assert [r["imaginary_review"]["negative_count"] for r in rows] == [1, 0, 0]
    assert rows[0]["imaginary_review"]["status"] == "blocked"  # No printed directions.
    assert all(r["thermal_source"]["path"] == r["path"] for r in rows)
    tables = [r["evidence"]["thermochemistry"] for r in rows]
    assert all(t["pressure_atm"] == 1 and t["temperature_kelvin"] == 298.15 for t in tables)
    saddle, first, second = [t["sum_electronic_thermal_gibbs_hartree"] for t in tables]
    assert saddle - first - second == pytest.approx(.04)
    assert -standard_shift_hartree(298.15, "1atm", "1M") * KJ == pytest.approx(-7.9259, abs=.001)
    request = review["candidate_template"]
    params = request["parameters"]
    params.update(method="HF", basis="def2-SVP", environment="gas", temperature_k=298.15,
                  reference="1atm", target="1M", species={})
    reaction, = params["reactions"]
    reaction.update(reactants={"OH": 1, "H2": 1}, ts="candidate")

    def replay():
        names = {"a.log": "candidate", "b.log": "H2", "c.log": "OH"}
        for row in rows:
            geo = row["evidence"]["geometry"]
            name = names[row["path"]]
            params["species"][name] = dict(
                role="ts" if name == "candidate" else "minimum", atomnos=geo["atomnos"],
                charge=geo["state"][0], multiplicity=geo["state"][1],
                conformers=[dict(**row["thermal_source"], degeneracy=1)])
        result = call(**request)
        entry, = result["reactions"]
        assert result["status"] == entry["status"] == "blocked"
        assert not {"delta_g_kj_mol", "forward_barrier_kj_mol", "reverse_barrier_kj_mol"} & entry.keys()
        return entry

    checked = replay()
    assert checked["reason"] == "ts_irc_missing", checked
    difference = checked["candidate_gibbs_difference"]
    assert not difference["connectivity_verified"] and not difference["mode_direction_verified"]
    assert difference["molecule_count_change"] == -1
    assert difference["temperature_k"] == 298.15 and difference["reference"] == "1atm" and difference["target"] == "1M"
    assert difference["candidate_minus_reactants_kj_mol"] == pytest.approx(.04 * KJ - 7.92587)
    assert {r["sha256"] for r in rows} == {t["sha256"] for t in difference["terms"]}
    params["target"] = "1atm"
    assert replay()["candidate_gibbs_difference"]["candidate_minus_reactants_kj_mol"] == pytest.approx(.04 * KJ)
    reaction["reactants"] = {"H2": 2}
    assert "candidate_gibbs_difference" not in replay()
    reaction["reactants"] = {"H2": 1, "OH": 1}
    (root / "b.log").write_text(log(h2, 1, "4400", -1.11, -1.10).replace("298.15", "320.00"))
    rows = call(**review["summary_request"])["rows"]
    assert [r["evidence"]["thermochemistry"]["temperature_kelvin"] for r in rows] == [298.15, 320, 298.15]
    assert "candidate_gibbs_difference" not in replay()


def test_pyscf_archived_gas_pair_printed_g_without_job_receipts(analysis):
    from pathlib import Path

    from ase import Atoms

    root, call = analysis
    files = {"x": "one.txt", "y": "two.txt"}
    for name, path in zip(("cis", "trans"), files.values(), strict=True):
        (root / path).write_bytes((Path(__file__).parent / "fixtures/pyscf" / f"{name}.txt").read_bytes())

    def audit():
        result = call(tool="chem_compute_research_orchestrate",
                      research_question="没保存当时的任务号,能否看已有能量及条件并比较两个构象,哪些还差运行回执?",
                      available_resources=dict(local_outputs=files))
        assert not result["side_effects_executed"] and not result["can_promote_to_success"]
        assert not result["plan"]["steps"] and result["plan"]["research_task_kind"] == "quantum_output_analysis"
        return result["analysis_handoff"]

    archive = audit()
    assert not archive["exit_codes_verified"] and not archive["scientifically_qualified"]
    assert not archive["comparison_performed"] and not archive["population_inferred"]
    for key, energy in (("x", -188.75111002133), ("y", -188.760879155342)):
        condition = archive["reported_conditions"][key]
        assert condition["exit_code"] is None and condition["environment"] is None
        assert condition["printed_electronic_hartree"] == pytest.approx(energy, abs=1e-10)
        assert condition["temperature_k"] == 298.15 and condition["pressure_pa"] == 101325

    def inspect():
        return call(tool="chem_compute_research_orchestrate",
                    research_question="甲酸两个构象有气相优化和频率旧结果,298.15 K 下哪个更稳定?",
                    available_resources=dict(local_outputs=files))

    plan = inspect()
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    handoff = plan["analysis_handoff"]
    assert handoff["missing_or_ambiguous"] == ["environment"]
    request = archive["geometry_template"]
    assert request == handoff["geometry_template"]
    params = request["parameters"]
    params.update(smiles="C(O)=O", rmsd_angstrom=.1, symmetry_aware=True)
    assert not {"printed_gibbs_preview", "printed_electronic_preview"} & call(**request).keys()
    params.update(temperature_k=298.15, environment="gas")
    result = call(**request)
    electronic = result["printed_electronic_preview"]
    assert not electronic["exit_codes_verified"] and not electronic["scientifically_qualified"]
    assert electronic["second_minus_first_kj_mol"] == pytest.approx((-188.760879155342 + 188.75111002133)*2625.49964)
    assert all(o["exit_code"] is None for o in electronic["observations"])
    preview = result["printed_gibbs_preview"]
    assert not preview["exit_codes_verified"] and not preview["population_inferred"]
    assert preview["second_minus_first_kj_mol"] == pytest.approx((-188.74787 + 188.73853) * 2625.49964)
    assert preview["model"] == dict(method="RHF", basis="6-31g*")
    for i, (obs, row) in enumerate(zip(preview["observations"], result["candidates"], strict=True)):
        assert obs["candidate_id"] == row["candidate_id"] and obs["mode_count"] == 9
        assert obs["expected_sha256"] == hashlib.sha256((root / obs["path"]).read_bytes()).hexdigest()
        symbols, xyz = zip(*row["pyscf_start"]["atom"], strict=True)
        angle = Atoms(symbols=symbols, positions=xyz).get_dihedral(3, 0, 1, 4)
        assert math.cos(math.radians(angle)) == pytest.approx(1 if i == 0 else -1)
    params["temperature_k"] = 320
    assert "printed_gibbs_preview" not in call(**request)
    params["temperature_k"] = 298.15
    path = root / "one.txt"
    path.write_text(path.read_text().replace("basis = 6-31g*", "basis = 3-21g"))
    different = audit()
    assert different["differing_conditions"] == ["basis"] and "geometry_template" not in different
    (root / "one.txt").write_bytes((root / "two.txt").read_bytes())
    assert "printed_gibbs_preview" not in call(**request)
    fresh = inspect()["analysis_handoff"]["geometry_template"]
    fresh["parameters"].update(smiles="C(O)=O", rmsd_angstrom=.1, environment="gas", temperature_k=298.15)
    assert "printed_gibbs_preview" not in call(**fresh)
    (root / "one.txt").write_text("not a PySCF record")
    assert "analysis_handoff" not in inspect()


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_fixed_gas_conformer_pair_same_hf_solvent_point(analysis, engine):
    root, call = analysis
    opts = _example(engine, "optimized_inputs")["parameters"]
    del opts["optimization_source"], opts["spin_tolerance"]
    opts.update(
        smiles="OO",
        charge=0,
        multiplicity=1,
        followup_kind="single_point",
        single_point_approximation="solvent_on_gas_geometry",
    )
    opts["single_point_model"] = dict(
        opts["electronic_model"], environment="Water", solvation_model="CPCM"
    )
    files = []

    def frame(h):
        if engine == "gaussian":
            return (
                " Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n"
                " Number Number Type X Y Z\n -----\n"
                " 1 8 0 0.00 0.00 0.00\n 2 8 0 1.46 0.00 0.00\n"
                f" 3 1 0 -0.30 0.90 0.00\n 4 1 0 {h}\n -----\n"
            )
        return f"CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n O 0 0 0\n O 1.46 0 0\n H -0.30 0.90 0\n H {h}\n\n"

    # Format-only HOOH fixtures; the two optimizations share a starting frame.
    hydrogens = ["1.76 -0.90 0.00", "1.76 0.30 0.85"]

    def sample(title, h, route=None):
        (opt, _, sp), initial, _ = _outputs(engine, title)
        if route:
            text = route + "\n" + "".join(line for line in sp.splitlines(keepends=True)[1:] if "MP2" not in line)
            geometry = frame(h)
        else:
            text = opt.replace(" Opt", " Opt SCF=Tight" if engine == "gaussian" else " Opt TightSCF")
            geometry = frame("1.77 0.4 0.7") + frame(h)
        return (text.replace(initial, geometry).replace("Multiplicity = 2", "Multiplicity = 1")
                .replace("Multiplicity Mult .... 2", "Multiplicity Mult .... 1").replace("E(UHF)", "E(RHF)")
                .replace("-75.0", "-151.1").replace("-75.2", "-151.2")
                .replace("0.7540", "0.0000").replace("0.7500", "0.0000"))

    for i, h in enumerate(hydrogens):
        opt = sample("anonymous", h)
        path = root / f"{engine}-{i}.log"
        path.write_text(opt)
        files.append(
            dict(
                path=path.name,
                engine=engine,
                level="SCF" if engine == "gaussian" else "FINAL",
                include_evidence=True,
            )
        )

    def ask():
        return call(
            operation="output_summaries",
            output_stem=engine + "-aq",
            parameters=dict(sources=files, optimization_review={engine: opts}),
        )["rows"]

    out = ask()
    children = []
    outputs = []
    for i, row in enumerate(out):
        parent = row["optimization"]
        assert parent["status"] == "ready", parent
        pin = parent["followup_request"]["parameters"]["optimization_source"]
        assert (
            pin["expected_sha256"]
            == hashlib.sha256((root / files[i]["path"]).read_bytes()).hexdigest()
        )
        (child,) = call(**parent["followup_request"])["candidates"]
        assert set(child["artifacts"]) == {"single_point"} and not child["solution_thermochemistry"]
        deck = (root / child["artifacts"]["single_point"]["path"]).read_text()
        route = next(line for line in deck.splitlines() if line.startswith(("!", "#")))
        assert "HF" in route and "def2-SVP" in route and "SP" in route and "Opt" not in route
        assert ("SCF=Tight" if engine == "gaussian" else "TightSCF") in route and "CPCM" in route
        assert "Water" in route and "0 1\n" in deck and "1.770000" not in deck
        assert child["atomnos"] == [8, 8, 1, 1] and child["atom_map"] == [0, 1, 2, 3]
        assert ("0.850000" if i else "-0.900000") in deck
        # Synthetic returned energies verify level, parent frame, graph and echo.
        text = sample(child["candidate_id"], hydrogens[i], route)
        path = root / f"{engine}-solvent-{i}.log"
        path.write_text(text)
        children.append(child)
        outputs.append(dict(child["review_sources"]["single_point"], path=path.name))
    assert len({c["candidate_id"] for c in children}) == 2
    report = call(
        operation="output_summaries",
        parameters=dict(
            sources=outputs[::-1],
            include_thermal_sources=True,
            followup_review=dict(candidates=children, max_rmsd_angstrom=0.001),
        ),
    )["followup_review"]
    assert report.get("scope") == "electronic_energy_only_not_thermochemistry", report
    opts["single_point_model"]["basis"] = "def2-TZVP"
    assert all(r["optimization"]["status"] == "blocked" for r in ask())

import hashlib
import importlib
import math

import pytest
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore
from packages.chem_compute_ops.tests.test_molecular_irc import request, witness
from scipy.constants import Boltzmann, Planck, R, atomic_mass, c

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def batch(root, engine):
    paths = request(engine)["parameters"]
    for role in paths["sources"]:
        text = witness(engine, role)
        header = "! HF def2-SVP\n" if engine == "orca" else "#p HF/def2-SVP\n"
        if role in ("reactant", "product"):
            g = -112.46 if role == "reactant" else -112.47
            thermal = (
                "Temperature ... 298.15 K\nPressure ... 1.00 atm\nFinal Gibbs free energy ... GVALUE Eh\n"
                if engine == "orca"
                else "Temperature 298.15 Kelvin. Pressure 1.00 Atm.\nSum of electronic and thermal Free Energies= GVALUE\n"
            )
            text = (
                text.replace("****ORCA", thermal.replace("GVALUE", str(g)) + "****ORCA")
                if engine == "orca"
                else text.replace(
                    "Normal termination", thermal.replace("GVALUE", str(g)) + "Normal termination"
                )
            )
            if role == "reactant":
                (root / "ts.out").write_text(
                    header
                    + text.replace("1.08", "1.4")
                    .replace("100", "-100")
                    .replace("-112.46", "-112.44")
                )
                (root / "second.out").write_text(header + text.replace("1.08", "1.07"))
        (root / (role + ".out")).write_text(header + text)
    species = {}
    for name in ["reactant", "product", "ts"]:
        species[name] = dict(
            atomnos=[6, 8, 1],
            charge=0,
            multiplicity=2,
            role="ts" if name == "ts" else "minimum",
            conformers=[dict(path=name + ".out", degeneracy=1)],
        )
    species["reactant"]["conformers"].append(dict(path="second.out", degeneracy=3))
    species["ts"]["conformers"][0]["irc"] = paths
    return dict(
        operation="reaction_free_energies",
        engine=engine,
        parameters=dict(
            method="HF",
            basis="def2-SVP",
            environment="gas",
            temperature_k=298.15,
            reference="1atm",
            target="1M",
            species=species,
            reactions=[
                dict(label="transfer", reactants={"reactant": 1}, products={"product": 1}, ts="ts")
            ],
        ),
    )


def test_orca_trajectory_revision_propagates_through_parallel_cached_cycles(application):
    from chem_compute_orca import scientific_reader

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"orca": (scientific_reader.VERSION, scientific_reader.read_scientific)},
    )
    args = batch(root, "orca")
    out = root / "forward.out"
    out.write_text(
        out.read_text().split("IRC STEP 1")[0]
        + "Storing forward trajectory in .... forward_IRC_F_trj.xyz\n"
        + "Iteration   E(Eh) dE(kcal/mol) max(|G|) RMS(G)\n"
        + "0 -112.499 0 0.01 0.001\n1 -112.500 -0.6 0.001 0.0003\n"
        + "*** THE IRC HAS CONVERGED ***\n****ORCA TERMINATED NORMALLY****\n"
    )
    trajectory = root / "forward_IRC_F_trj.xyz"
    data = "".join(
        f"3\nCoordinates from ORCA-job forward_IRC_F E {energy}\nC 0 0 0\nO 2.8 0 0\nH {x} 0 0\n"
        for energy, x in [(-112.499, 1.5), (-112.500, 1.85)]
    )
    trajectory.write_text(data)
    expected = hashlib.sha256(data.encode()).hexdigest()
    forward = args["parameters"]["species"]["ts"]["conformers"][0]["irc"]["sources"]["forward"]
    forward["expected_trajectory_sha256"] = expected
    cases = [dict(id=name, engine="orca", parameters=args["parameters"]) for name in ("a", "b")]
    request = dict(operation="reaction_free_energies", parameters=dict(cases=cases, workers=2))
    result = service.execute(request)["result"]
    assert all(row["status"] == "complete" for row in result["runs"]), result["runs"][0]["conformers"][-1]
    assert service.execute(request)["result"]["reused_sources"] == result["parsed_sources"]
    trajectory.write_text(data.replace("1.85", "1.86"))
    revised = service.execute(request)["result"]
    # A failed forward identity check returns before reading the reverse.
    assert revised["reused_sources"] == revised["parsed_sources"] - 1
    assert revised["parsed_sources"] == result["parsed_sources"] - 1
    assert all(row["status"] != "complete" for row in revised["runs"])
    assert "trajectory_revision_mismatch" in str(revised["runs"][0])
    trajectory.unlink()
    assert all(row["status"] != "complete" for row in service.execute(request)["result"]["runs"])


def separate_product_frequency(root, engine, args):
    p = args["parameters"]
    source = root / "product.out"
    original = source.read_text()
    optimization = root / "product-opt.out"
    if engine == "gaussian":
        marker = "Optimization completed.\nStationary point found.\n"
        term = "SCF Done: E(UHF) = -112.5\nNormal termination of Gaussian\n"
        optimization.write_text(
            original.split(" Frequencies")[0].replace("HF/def2-SVP", "HF/def2-SVP Opt") + term
        )
        source.write_text(original.replace(marker, "").replace("HF/def2-SVP", "HF/def2-SVP Freq"))
    else:
        term = "FINAL SINGLE POINT ENERGY -112.5\n****ORCA TERMINATED NORMALLY****\n"
        optimization.write_text(
            original.split("VIBRATIONAL FREQUENCIES")[0].replace("HF def2-SVP", "HF def2-SVP Opt")
            + term
        )
        source.write_text(
            original.replace("THE OPTIMIZATION HAS CONVERGED\n", "").replace(
                "HF def2-SVP", "HF def2-SVP Freq"
            )
        )
    reference = dict(path=optimization.name, max_rmsd_angstrom=0.001)
    p["species"]["product"]["conformers"][0]["optimization"] = reference
    p["species"]["ts"]["conformers"][0]["irc"]["sources"]["product"]["optimization"] = reference
    return optimization


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_independent_optimized_geometry_and_frequency_assemble_one_qualified_term(
    application, engine
):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    standard = service.execute(args)["result"]
    reference = separate_product_frequency(root, engine, args)
    result = service.execute(args)["result"]
    assert result["status"] == "complete", result["conformers"]
    assert result["reactions"] == standard["reactions"]
    product = next(item for item in result["conformers"] if item["species"] == "product")
    assert product["optimization"]["max_rmsd_angstrom"] == pytest.approx(0)
    original = reference.read_text()
    for bad in (
        original.replace("1.85", "2.2"),
        original.replace("def2-SVP", "STO-3G"),
        original.replace("Normal termination", "Error termination").replace(
            "ORCA TERMINATED NORMALLY", "ORCA TERMINATED ABNORMALLY"
        ),
    ):
        reference.write_text(bad)
        assert service.execute(args)["result"]["status"] == "blocked"
    reference.write_text(original)
    assert service.execute(args)["result"]["reactions"] == standard["reactions"]
    ts_path = args["parameters"]["species"]["ts"]["conformers"][0]["irc"]
    ts_path["sources"]["product"]["optimization"]["expected_sha256"] = hashlib.sha256(
        original.encode()
    ).hexdigest()
    assert service.execute(args)["result"]["status"] == "complete"
    reference.write_text(original + "\n")
    revised = service.execute(args)["result"]
    assert revised["status"] == "blocked"
    assert revised["conformers"][-1]["irc"]["blockers"] == ["product_optimization_revision_mismatch"]
    reference.write_text(original)
    assert service.execute(args)["result"]["reactions"] == standard["reactions"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_isotope_evidence_must_match_across_both_irc_directions(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    for species in args["parameters"]["species"].values():
        species["isotope_masses_amu"] = [12.0, 15.995, 2.014]
    if engine == "gaussian":
        masses = " AtmWgt= 12.0000000 15.9949146 2.0141018\n"
    else:
        masses = (
            " NO LB ZA FRAG MASS X Y Z\n"
            " 0 C 6.0000 0 12.000 0 0 0\n"
            " 1 O 8.0000 0 15.999 0 0 0\n"
            " 2 H 1.0000 0 2.014 0 0 0\n\n"
        )
    for source in root.glob("*.out"):
        original = source.read_text()
        source.write_text(masses + original)
    report = service.execute(args)["result"]
    assert report["status"] == "complete", report["conformers"]
    assert report["conformers"][-1]["isotope_masses_amu"][-1] == pytest.approx(2.014, abs=0.001)
    reverse = root / "reverse.out"
    original = reverse.read_text()
    reverse.write_text(original.replace("2.014", "1.008"))
    failed = service.execute(args)["result"]
    assert failed["conformers"][-1]["reason"] == "mapped_isotope_masses_mismatch"
    assert failed["conformers"][-1]["irc"]["failed_source"]["role"] == "reverse"
    assert failed["reactions"][0]["status"] == "blocked"
    reverse.write_text(original[len(masses) :])
    missing = service.execute(args)["result"]
    assert missing["conformers"][-1]["reason"] == "printed_isotope_masses_required"

    if engine == "gaussian":
        table = (
            " Atom 1 has atomic number 6 and mass 12.0000000\n"
            " Atom 2 has atomic number 8 and mass 15.9949146\n"
            " Atom 3 has atomic number 1 and mass 2.0141018\n"
        )
        for repeated in (masses + masses, masses + table + "\n" + table):
            reverse.write_text(repeated + original[len(masses) :])
            assert service.execute(args)["result"]["status"] == "complete"
        for bad in (
            table.replace("2.0141018", "1.008"),
            table.splitlines(keepends=True)[0],
            table.replace("2.0141018", "2.014broken"),
        ):
            reverse.write_text(masses + table + "\n" + bad + original[len(masses) :])
            conflict = service.execute(args)["result"]
            assert conflict["conformers"][-1]["reason"] == "printed_isotope_masses_required"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_concentration_reference_requires_the_printed_equivalent_pressure(application, engine):
    from scipy.constants import R, atm

    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    p = args["parameters"]
    p["reference"] = "1M"
    rejected = service.execute(args)["result"]
    assert {row["reason"] for row in rejected["conformers"]} == {
        "temperature_or_reference_pressure_mismatch"
    }
    pressure = R * p["temperature_k"] * 1000 / atm
    for path in root.glob("*.out"):
        text = path.read_text()
        path.write_text(
            text.replace("Pressure ... 1.00", f"Pressure ... {pressure:.2f}").replace(
                "Pressure 1.00", f"Pressure {pressure:.2f}"
            )
        )
    result = service.execute(args)["result"]
    assert result["status"] == "complete", result["conformers"]
    assert all(row["standard_shift_hartree"] == 0 for row in result["conformers"])
    assert all(row["observed_pressure_atm"] == round(pressure, 2) for row in result["conformers"])


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_printed_gibbs_correction_binds_the_selected_electronic_energy(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    path = root / "product.out"
    original = path.read_text()
    if engine == "gaussian":
        terminator = "Normal termination"
        correction = " Thermal correction to Gibbs Free Energy= 0.030000\n"
    else:
        terminator = "****ORCA"
        correction = "G-E(el) ... 0.03000000 Eh\n"
    path.write_text(original.replace(terminator, correction + terminator))
    result = service.execute(args)["result"]
    assert result["status"] == "complete", result["conformers"]
    product = next(row for row in result["conformers"] if row["species"] == "product")
    assert product["printed_gibbs_correction_hartree"] == 0.03
    path.write_text(original.replace(terminator, correction.replace("0.03", "0.04") + terminator))
    rejected = service.execute(args)["result"]
    assert rejected["status"] == "blocked"
    assert "printed_gibbs_correction_mismatch" in {
        row.get("reason") for row in rejected["conformers"]
    }


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_composite_barrier(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    p = args["parameters"]
    p["single_point_model"] = dict(
        method="MP2", basis="def2-TZVP", environment="gas", max_rmsd_angstrom=0.0001
    )
    for species in p["species"].values():
        for conf in species["conformers"]:
            text = (
                (root / conf["path"])
                .read_text()
                .replace("HF", "MP2")
                .replace("def2-SVP", "def2-TZVP")
            )
            value = "-112.8" if conf["path"] == "ts.out" else "-112.7"
            if engine == "gaussian":
                text = (
                    text.split("Optimization completed")[0]
                    + f"EUMP2 = {value}\nNormal termination of Gaussian\n"
                )
            else:
                text = (
                    text.split("THE OPTIMIZATION")[0]
                    + f"MP2 TOTAL ENERGY: {value} Eh\n"
                    + f"FINAL SINGLE POINT ENERGY {value}\n****ORCA TERMINATED NORMALLY****\n"
                )
            name = "sp-" + conf["path"]
            (root / name).write_text(text)
            conf["single_point"] = dict(path=name)
    result = service.execute(args)["result"]
    assert result["status"] == "complete", result["conformers"]
    assert result["conformers"][-1]["electronic_shift_hartree"] == pytest.approx(-0.3)
    if engine == "gaussian":
        point = root / "sp-ts.out"
        original = point.read_text()
        point.write_text("#p MP2/def2-TZVP SP\n-----\n" + original.replace("def2-TZVP", "STO-3G"))
        wrong_basis = service.execute(args)["result"]
        assert wrong_basis["conformers"][-1]["reason"] == "method_or_basis_not_confirmed"
        point.write_text(original)
    spin = (
        " S**2 before annihilation     0.7600, after     0.7500\n"
        if engine == "gaussian"
        else " Expectation value of <S**2>     :     0.7500\n"
    )
    for file in root.glob("*.out"):
        text = file.read_text()
        term = "Normal termination" if engine == "gaussian" else "****ORCA TERMINATED"
        file.write_text(text.replace(term, spin + term))
    p["spin_tolerance"] = 0.05
    checked = service.execute(args)["result"]
    assert checked["status"] == "complete", [r.get("reason") for r in checked["conformers"]]
    assert checked["conformers"][-1]["single_point"]["spin_check"]["observed"] == pytest.approx(0.75)
    bad_spin = root / "sp-ts.out"
    spin_text = bad_spin.read_text()
    if engine == "gaussian":
        assert checked["conformers"][-1]["single_point"]["spin_check"]["before_annihilation"] == 0.76
        bad_spin.write_text(spin_text.replace("0.7600", "1.3500"))
        assert service.execute(args)["result"]["conformers"][-1]["reason"] == "spin_missing_or_outside_tolerance"
    bad_spin.write_text(spin_text.replace("0.7500", "1.3500"))
    blocked_spin = service.execute(args)["result"]
    assert blocked_spin["conformers"][-1]["reason"] == "spin_missing_or_outside_tolerance"
    bad_spin.write_text(spin_text)
    p.pop("spin_tolerance")
    from chem_compute_campaign.molecular_kinetics import molecular_transient

    transient = dict(molecular=result, initial={"reactant": 1, "product": 0}, time_s=1e-6)
    with pytest.raises(ValueError, match="negative_free_energy_barrier"):
        molecular_transient(transient)
    ts = root / "sp-ts.out"
    original = ts.read_text()
    ts.write_text(original.replace("-112.8", "-112.7"))
    transient["molecular"] = service.execute(args)["result"]
    prediction = molecular_transient(transient)
    assert sum(prediction["fractions"].values()) == pytest.approx(1)
    transient["molecular"]["conformers"][-1]["single_point"]["energy_hartree"] += 0.1
    with pytest.raises(ValueError, match="inconsistent_single_point"):
        molecular_transient(transient)
    ts.write_text(original)
    ts_member = p["species"]["ts"]["conformers"][0]
    before, after = (
        (" C 0 0 0\n O 2.8 0 0\n", " O 2.8 0 0\n C 0 0 0\n")
        if engine == "orca"
        else (" 1 6 0 0 0 0\n 2 8 0 2.8 0 0\n", " 1 8 0 2.8 0 0\n 2 6 0 0 0 0\n")
    )
    ts.write_text(original.replace(before, after))
    assert service.execute(args)["result"]["reactions"][0]["status"] == "blocked"
    ts_member["single_point"]["atom_map"] = [1, 0, 2]
    mapped = service.execute(args)["result"]
    assert mapped["reactions"] == result["reactions"]
    assert mapped["conformers"][-1]["single_point"]["atom_map"] == [1, 0, 2]
    ts_member["single_point"].pop("atom_map")
    for bad in [
        original.replace("MP2", "HF"),
        original.replace("1.4", "1.8"),
        original.replace("def2-TZVP", "def2-SVP"),
    ]:
        ts.write_text(bad)
        assert service.execute(args)["result"]["reactions"][0]["status"] == "blocked"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_parallel_molecular_paths_reject_uncovered_conformers(application, engine):
    from chem_compute_campaign.molecular_kinetics import molecular_transient

    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    p = args["parameters"]
    original = p["species"]["ts"]
    candidate = {**original["conformers"][0], "path": "ts-parallel.out"}
    p["species"]["ts-parallel"] = {**original, "conformers": [candidate]}
    p["reactions"].append({**p["reactions"][0], "label": "parallel", "ts": "ts-parallel"})
    (root / candidate["path"]).write_text((root / "ts.out").read_text().replace("-112.44", "-112.439"))
    report = service.execute(args)["result"]
    task = dict(molecular=report, initial={"reactant": 1, "product": 0}, time_s=1e-6)
    result = molecular_transient(task)
    forward = sum(rate["forward_s_inv"] for rate in result["rates"])
    reverse = sum(rate["reverse_s_inv"] for rate in result["rates"])
    assert len(result["rates"]) == 2
    assert result["fractions"]["product"] == pytest.approx(
        -forward / (forward + reverse) * math.expm1(-(forward + reverse) * task["time_s"])
    )
    p["species"]["reactant"]["conformers"].append(dict(path="missing.out", degeneracy=1))
    partial = service.execute(args)["result"]
    assert all(row["status"] == "partial" for row in partial["reactions"])
    with pytest.raises(ValueError, match="complete_molecular_analysis_required"):
        molecular_transient({**task, "molecular": partial})


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_molecular_batch(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    result = service.execute(args)["result"]
    assert result["status"] == "complete", result["conformers"]
    assert result["parse_count"] == 6
    saddle = result["conformers"][-1]
    assert saddle["imaginary_modes"] == [{"mode_index": 0, "frequency_cm1": -100}]
    assert saddle["expected_mode_count"] == 4
    args["parameters"]["ts_min_abs_imaginary_cm1"] = 101
    blocked = service.execute(args)["result"]
    assert blocked["conformers"][-1]["reason"] == "ts_imaginary_frequency_below_threshold"
    args["parameters"].pop("ts_min_abs_imaginary_cm1")
    compound = args["parameters"]["species"]["product"]["conformers"][0]
    product = root / compound["path"]
    original_product = product.read_text()
    compound["candidate_id"] = "c" * 64
    missing = service.execute(args)["result"]
    assert missing["status"] == "blocked"
    assert "candidate_title_missing_or_mismatched" in {
        row.get("reason") for row in missing["conformers"]
    }
    marker = (" | 8> # " if engine == "orca" else " ") + compound["candidate_id"] + "\n"
    product.write_text(marker + original_product)
    tagged = service.execute(args)["result"]
    assert tagged["status"] == "complete", tagged["conformers"]
    assert tagged["reactions"] == result["reactions"]
    compound.pop("candidate_id")
    product.write_text(original_product)
    scan = root / "torsion.csv"
    scan.write_text("degree,kj_mol\n0,0\n90,2\n180,4\n270,2\n360,0\n")
    params = args["parameters"]
    params["rrho_confirmed"] = True
    member = params["species"]["product"]["conformers"][0]
    member["rotor"] = dict(
        mode_index=0,
        frequency_cm1=100,
        stationary_sha256=hashlib.sha256((root / member["path"]).read_bytes()).hexdigest(),
        segment_index=0,
        temperature_k=298.15,
        scan_path=scan.name,
        scan_sha256=hashlib.sha256(scan.read_bytes()).hexdigest(),
        method="fixture",
        replacement_minus_rrho_kj_mol=2,
    )
    assert service.execute(args)["result"]["reactions"][0]["delta_g_kj_mol"] == pytest.approx(
        result["reactions"][0]["delta_g_kj_mol"] + 2
    )
    scan.write_text("changed")
    assert service.execute(args)["result"]["status"] == "blocked"
    member["rotor"]["scan_sha256"] = hashlib.sha256(scan.read_bytes()).hexdigest()
    assert service.execute(args)["result"]["status"] == "blocked"
    scan.write_text("degree,kj_mol\n" + "".join(f"{angle},42\n" for angle in range(0, 361, 15)))
    rotor = member["rotor"]
    rotor.pop("replacement_minus_rrho_kj_mol")
    rotor.update(
        model="classical_1d_v1",
        method="HF",
        basis="def2-SVP",
        environment="gas",
        scan_sha256=hashlib.sha256(scan.read_bytes()).hexdigest(),
        moment_amu_angstrom2=12.0,
        symmetry_number=2,
        separate_conformer_wells=False,
    )
    integrated = service.execute(args)["result"]
    t = params["temperature_k"]
    x = Planck * c * 100 * rotor["frequency_cm1"] / (Boltzmann * t)
    q_vibration = math.exp(-x / 2) / (1 - math.exp(-x))
    q_free = math.sqrt(8 * math.pi**3 * Boltzmann * t * 12.0 * atomic_mass * 1e-20) / (2 * Planck)
    correction = -(R * t / 1000) * math.log(q_free / q_vibration)
    assert integrated["reactions"][0]["delta_g_kj_mol"] == pytest.approx(
        result["reactions"][0]["delta_g_kj_mol"] + correction
    )
    rotor["method"] = "MP2"
    assert service.execute(args)["result"]["status"] == "blocked"
    rotor["method"] = "HF"
    scan.write_text(scan.read_text().replace("360,42", "360,45"))
    rotor["scan_sha256"] = hashlib.sha256(scan.read_bytes()).hexdigest()
    assert service.execute(args)["result"]["status"] == "blocked"
    member.pop("rotor")
    params.pop("rrho_confirmed")
    import copy

    model = copy.deepcopy(args["parameters"])
    model["reactions"].append(
        dict(label="reverse", reactants={"product": 1}, products={"reactant": 1})
    )
    case = dict(
        id="one",
        engine=engine,
        parameters=model,
        independent_sigma_kj_mol=dict(reactant=3, product=4),
        cycles=[dict(terms={"transfer": 1, "reverse": 1})],
    )
    report = service.execute(
        dict(operation="reaction_free_energies", parameters=dict(cases=[case]))
    )["result"]["runs"][0]
    assert report["closures"][0]["residual_kj_mol"] == pytest.approx(0)
    assert report["reactions"][0]["species_sigma_kj_mol"] == 5
    assert result["ensembles"]["reactant"]["relative_partition"] == pytest.approx(4)
    assert result["ensembles"]["reactant"]["missing_weight_upper"] == 0
    if engine == "gaussian":
        layered = copy.deepcopy(args)
        model = "oniom(HF/def2-SVP:UFF)"
        layered["parameters"].update(energy_scope="oniom", layer_model=model)
        layers = """ONIOM: gridpoint 1 method: low system: model energy: -2.0
ONIOM: gridpoint 2 method: high system: model energy: -3.0
ONIOM: gridpoint 3 method: low system: real energy: -111.5
ONIOM: extrapolated energy = -112.5
"""
        for f in root.glob("*.out"):
            text = (
                f.read_text()
                .replace("HF/def2-SVP", model)
                .replace("SCF Done:", layers + "SCF Done:")
            )
            if "Free Energies=" in text:
                g = float(text.split("Free Energies=")[1].split()[0])
                text = text.replace(
                    "Temperature",
                    f"Thermal correction to Gibbs Free Energy= {g + 112.5:.6f}\nTemperature",
                )
            (root / ("layer-" + f.name)).write_text(text)
        for species in layered["parameters"]["species"].values():
            for conf in species["conformers"]:
                conf["path"] = "layer-" + conf["path"]
                for s in conf.get("irc", {}).get("sources", {}).values():
                    s["path"] = "layer-" + s["path"]
        res = service.execute(layered)["result"]
        assert res["status"] == "complete", res["conformers"]
        layered["parameters"]["layer_model"] = "other"
        assert service.execute(layered)["result"]["status"] != "complete"
    from openpyxl import load_workbook

    service.execute(
        {
            "operation": "export_data",
            "document": result,
            "format": "xlsx",
            "output_path": "check.xlsx",
        }
    )
    book = load_workbook(root / "check.xlsx")
    assert book.active.title == "Reactions"
    assert book["Conformers"]["E3"].value == pytest.approx(0.75)
    assert book["Reactions"]["F2"].value == pytest.approx(-22.8184, abs=0.01)
    assert book["IRC"].max_row == 5
    assert result["conformers"][0]["energy_scope"] == "molecular"
    assert result["conformers"][1]["weight"] == pytest.approx(0.75)
    reaction = result["reactions"][0]
    assert reaction["delta_g_kj_mol"] == pytest.approx(-22.8184, abs=0.01)
    assert reaction["forward_barrier_kj_mol"] - reaction["reverse_barrier_kj_mol"] == pytest.approx(
        reaction["delta_g_kj_mol"]
    )
    (root / "second.out").unlink()
    result = service.execute(args)["result"]
    assert result["status"] == "partial" and result["conformers"][1]["status"] == "blocked"
    assert result["reactions"][0]["status"] == "partial"
    (root / "reverse.out").unlink()
    result = service.execute(args)["result"]
    assert "forward_barrier_kj_mol" not in result["reactions"][0]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_conformer_ensemble_enthalpy_and_entropy(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    args["parameters"].update(qh_cutoff_cm1=150, rrho_confirmed=True, include_enthalpy_evidence=True)
    for name, enthalpy in (("reactant", -112.43), ("second", -112.42), ("product", -112.41), ("ts", -112.38)):
        source = root / (name + ".out")
        marker, line = (
            ("Normal termination", f"Sum of electronic and thermal Enthalpies= {enthalpy}\n")
            if engine == "gaussian"
            else ("****ORCA TERMINATED", f"Total Enthalpy ... {enthalpy} Eh\n")
        )
        source.write_text(source.read_text().replace(marker, line + marker))
    report = service.execute(args)["result"]
    result = report["ensembles"]["reactant"]
    from chem_compute_core.molecular_reactions import KJ
    from scipy.constants import physical_constants

    rt = Boltzmann * 298.15 / physical_constants["Hartree energy"][0]
    a, b = report["conformers"][:2]
    assert result["g_hartree"] == pytest.approx(a["g_hartree"] - rt * math.log(4), abs=1e-10)
    assert result["h_hartree"] == pytest.approx(0.25 * -112.43 + 0.75 * -112.42, abs=1e-10)
    assert result["s_j_mol_k"] == pytest.approx(
        (result["h_hartree"] - result["g_hartree"]) * KJ * 1000 / 298.15
    )
    assert (a["weight"], b["weight"]) == pytest.approx((0.25, 0.75))
    assert report["reactions"][0]["delta_h_kj_mol"] == pytest.approx(
        (-112.41 - result["h_hartree"]) * KJ
    )
    assert report["enthalpy_evidence_status"] == "complete"
    assert report["enthalpy_evidence"][a["sha256"]]["0"]["value"] == a["h_hartree"]
    assert report["enthalpy_evidence"][b["sha256"]]["0"]["temperature_k"] == 298.15
    source = root / "second.out"
    before = source.read_text()
    source.write_text("".join(line for line in before.splitlines(keepends=True) if "nthalp" not in line))
    missing = service.execute(args)["result"]
    assert missing["ensembles"]["reactant"]["g_hartree"] == result["g_hartree"]
    assert missing["ensembles"]["reactant"]["h_hartree"] is None
    assert missing["reactions"][0]["delta_h_kj_mol"] is None
    assert missing["enthalpy_evidence_status"] == "insufficient"
    assert missing["enthalpy_evidence"] is None


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_model_and_frequency_failures(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    params = args["parameters"]
    params.update(qh_cutoff_cm1=150, rrho_confirmed=True)
    rows = service.execute(args)["result"]["conformers"]
    assert rows[0]["qh_shift_hartree"] > 0
    assert rows[0]["standard_shift_hartree"] == pytest.approx(0.0030188, abs=1e-6)
    params["environment"] = "CPCM(water)"
    assert service.execute(args)["result"]["status"] == "blocked"
    params["environment"] = "gas"
    params["species"]["reactant"]["conformers"].append({"path": "reactant.out", "degeneracy": 1})
    (root / "ts.out").write_text((root / "ts.out").read_text().replace("-100", "100"))
    result = service.execute(args)["result"]
    assert result["parse_count"] == 4
    assert result["conformers"][2]["reason"] == "duplicate_conformer_use_degeneracy"
    assert result["conformers"][-1]["reason"] == "stationary_point_modes_invalid"
    assert result["reactions"][0]["status"] == "blocked"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_solution_ensemble_reduction(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    p = args["parameters"]
    p["environment"] = "CPCM(water)"
    p["species"].pop("ts")
    for name in ("reactant", "product"):
        spec = p["species"][name]
        spec["conformers"] = spec["conformers"][:1]
        filename = root / (name + ".out")
        text = (
            filename.read_text()
            .replace("! HF", "! CPCM(water) HF")
            .replace("#p HF", "#p CPCM(water) HF")
        )
        filename.write_text(text)
        reduced = name + "-reduced"
        (root / (reduced + ".out")).write_text(
            text.replace("Charge .... 0", "Charge .... -1")
            .replace("Mult .... 2", "Mult .... 1")
            .replace("Charge = 0 Multiplicity = 2", "Charge = -1 Multiplicity = 1")
        )
        p["species"][reduced] = {
            **spec,
            "charge": -1,
            "multiplicity": 1,
            "conformers": [{"path": reduced + ".out", "degeneracy": 1}],
        }
    p["reactions"] = [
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
    relative = p["reactions"][0]["exchange"]
    relative["reference_conditions"] = dict(
        temperature_k=298.15, solvent=p["environment"], standard_state="1M",
    )
    result = service.execute(args)["result"]["reactions"][0]
    assert result["reduction_potential_v"] == pytest.approx(0.3)
    assert result["reference_conditions"] == relative["reference_conditions"]
    for field, incompatible in (
        ("temperature_k", 350), ("solvent", "methanol"), ("standard_state", "1atm"),
    ):
        valid = relative["reference_conditions"][field]
        relative["reference_conditions"][field] = incompatible
        rejected = service.execute(args)["result"]["reactions"][0]
        assert rejected["reason"] == "relative_reference_mismatch:" + field
        assert rejected["reduction_potential_v"] is None
        relative["reference_conditions"][field] = valid
    reduced = p["species"]["reactant-reduced"]
    reduced["conformers"].append({"path": "missing.out", "degeneracy": 2, "lower_bound_kj_mol": 0})
    result = service.execute(args)["result"]
    assert result["ensembles"]["reactant-reduced"]["missing_weight_upper"] == pytest.approx(2 / 3)
    assert result["reactions"][0]["status"] == "partial"
    reduced["conformers"].pop()
    ref = dict(
        label="synthetic",
        source="analytic fixture",
        experimental_source="fixture electrode evidence",
        electron_ev_at_zero_v=-4.2,
        standard_state="1M",
        temperature_k=298.15,
        solvent=p["environment"],
    )
    p["reactions"].append(
        dict(
            label="absolute",
            exchange=dict(
                kind="reduction",
                electrons=1,
                protons=0,
                initial="reactant",
                final="reactant-reduced",
                reference=ref,
            ),
        )
    )
    assert service.execute(args)["result"]["reactions"][1][
        "reduction_potential_v"
    ] == pytest.approx(-4.2)
    ref["solvent"] = "other"
    assert service.execute(args)["result"]["reactions"][1]["status"] == "blocked"
    p["target"] = "1atm"
    assert service.execute(args)["result"]["status"] == "blocked"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_proton_reservoir_uncertainty_and_missing_reference(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    params = batch(root, engine)["parameters"]
    params.update(environment="water")
    acid = params["species"]["reactant"]
    acid["conformers"] = acid["conformers"][:1]
    source = root / "reactant.out"
    text = source.read_text()
    if engine == "gaussian":
        text = text.replace("#p HF/def2-SVP", "#p HF/def2-SVP SCRF=(SMD,Solvent=Water)")
        base = text.replace("Charge = 0", "Charge = -1").replace(" 3 1 0 1.08 0 0\n", "")
        base = base.replace(" Frequencies -- 100 200 300\n Frequencies -- 400", " Frequencies -- 100")
    else:
        text = text.replace("! HF def2-SVP", "! HF def2-SVP CPCM(water)")
        base = text.replace("Charge .... 0", "Charge .... -1").replace(" H 1.08 0 0\n", "")
        base = "".join(line for line in base.splitlines(keepends=True) if not line.startswith(("6:", "7:", "8:")))
    source.write_text(text)
    (root / "base.out").write_text(base)
    params["species"] = dict(acid=acid, base={**acid, "atomnos": [6, 8], "charge": -1,
                                               "conformers": [dict(path="base.out", degeneracy=1)]})
    ref = dict(label="fixture proton reservoir", source="analytic fixture", standard_state="1M",
               experimental_source="fixture proton evidence",
               temperature_k=298.15, solvent="water", proton_ev_at_ph_zero=0.4, proton_sigma_ev=0.02)
    params["reactions"] = [dict(label="deprotonation", exchange=dict(
        kind="pka", electrons=0, protons=-1, initial="acid", final="base", reference=ref,
    ))]
    case = dict(id="pka", engine=engine, parameters=params, independent_sigma_kj_mol={"acid": 3, "base": 4})
    request = dict(operation="reaction_free_energies", parameters=dict(cases=[case]))
    report = service.execute(request)["result"]["runs"][0]["reactions"][0]
    from scipy.constants import elementary_charge, physical_constants

    slope = Boltzmann * 298.15 * math.log(10) / elementary_charge
    faraday = physical_constants["Faraday constant"][0] / 1000
    assert report["pka"] == pytest.approx(0.4 / slope)
    assert report["combined_sigma_pka"] == pytest.approx(math.hypot(5 / faraday, 0.02) / slope)
    ref.pop("proton_sigma_ev")
    report = service.execute(request)["result"]["runs"][0]["reactions"][0]
    assert report["reference_sigma_ev"] is None and "combined_sigma_pka" not in report
    ref.pop("experimental_source")
    report = service.execute(request)["result"]["runs"][0]["reactions"][0]
    assert report["pka"] is None and report["cycle_delta_g_ev"] == pytest.approx(0.4)
    assert report["observable_reason"] == "experimental_absolute_reference_unavailable"
    ref.pop("proton_ev_at_ph_zero")
    report = service.execute(request)["result"]["runs"][0]["reactions"][0]
    assert report["pka"] is None and report["reason"] == "required_reservoir_chemical_potential_unavailable"

    ref.update(experimental_source="fixture common reservoir", proton_ev_at_ph_zero=0.4,
               electron_ev_at_zero_v=-4.2, proton_sigma_ev=0.02, electron_sigma_ev=0.03)
    reduced = (
        text.replace("Charge = 0 Multiplicity = 2", "Charge = -1 Multiplicity = 1")
        if engine == "gaussian"
        else text.replace("Charge .... 0", "Charge .... -1").replace("Mult .... 2", "Mult .... 1")
    )
    (root / "reduced.out").write_text(reduced)
    params["species"]["reduced"] = {**acid, "charge": -1, "multiplicity": 1,
                                   "conformers": [dict(path="reduced.out", degeneracy=1)]}
    case["independent_sigma_kj_mol"]["reduced"] = 1
    pcet = dict(kind="pcet", initial="base", final="reduced", electrons=1, protons=1,
                ph=0, reference={**ref})
    params["reactions"].extend([dict(label="pcet", exchange=pcet), dict(label="reduction", exchange=dict(
        kind="reduction", initial="acid", final="reduced", electrons=1, protons=0, reference=ref,
    ))])
    case["cycles"] = [dict(scope="absolute_reservoir", terms=dict(deprotonation=1, pcet=1, reduction=-1))]
    run = service.execute(request)["result"]["runs"][0]
    assert run["closures"][0]["status"] == "closed", run["closures"]
    assert run["closures"][0]["residual_kj_mol"] == pytest.approx(0, abs=1e-12)
    assert run["reactions"][1]["reference_sigma_ev"] == pytest.approx(math.hypot(0.02, 0.03))
    pcet["ph"] = 1
    degraded = service.execute(request)["result"]["runs"][0]
    assert degraded["status"] == "partial"
    assert degraded["closures"][0]["reason"] == "nonclosing_reservoir_conditions_or_stoichiometry"
    assert all(row["status"] == "complete" for row in degraded["reactions"])


def fragment_example():
    z = [6, 8, 1]
    xyz = [[0, 0, 0], [2.8, 0, 0], [1.85, 0, 0]]

    def record(ids, energy, name, ghosts=()):
        return dict(
            source=name,
            method="HF",
            basis="def2-SVP",
            environment="gas",
            charge=0,
            multiplicity=2 if 2 in ids else 1,
            energy=energy,
            unit="hartree",
            atom_indices=ids,
            atomnos=[z[i] for i in ids],
            xyz_angstrom=[xyz[i] for i in ids],
            ghost_indices=list(ghosts),
        )

    fragments = []
    for label, ids, others, e in [("CO", [0, 1], [2], -111.98), ("H", [2], [0, 1], -0.5)]:
        fragments.append(
            dict(
                label=label,
                frozen=record(ids, e, label),
                ghost=record(ids, e - 0.001, label + "-ghost", others),
                relaxed={
                    **record(ids, e - 0.003 if label == "CO" else e, label + "-opt"),
                    "optimized": True,
                },
            )
        )
    return dict(
        complex_energy_kind="uncorrected_electronic",
        complex=record([0, 1, 2], -112.5, "product"),
        fragments=fragments,
    )


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_reaction_cp_once(application, engine):
    app, _, root, evidence = application
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = batch(root, engine)
    product = args["parameters"]["species"]["product"]["conformers"][0]
    product["fragments"] = fragment_example()
    if engine == "gaussian":
        (root / "cp.log").write_text(
            "Counterpoise corrected energy = -112.498\nBSSE energy = 0.002\nsum of fragments = -112.48\nNormal termination of Gaussian\n"
        )
        product["counterpoise"] = {"path": "cp.log"}
    result = service.execute(args)["result"]
    row = result["conformers"][2]
    assert row["fragments"]["binding_cp"]["hartree"] == pytest.approx(-0.015)
    assert row["g_hartree"] == pytest.approx(-112.47 + 0.002 + row["standard_shift_hartree"])
    assert result["reactions"][0]["delta_g_kj_mol"] == pytest.approx(-17.5674, abs=0.01)
    product["fragments"]["complex"]["energy"] = -112.498
    assert service.execute(args)["result"]["status"] == "blocked"

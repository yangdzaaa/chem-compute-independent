import pytest
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_irc_initial_displacements_preserve_opposite_mode_direction():
    from chem_compute_core.molecular_irc import check_initial_direction

    numbers = [6, 8, 1]
    coords = [[0, 0, 0], [2.8, 0, 0], [1.4, 0.2, 0]]
    vector = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
    data = dict(atomnos=numbers, atomcoords=[coords], vibfreqs=[-100, 200], vibdisps=[vector, vector])
    path = dict(records={})
    for role, x in (("forward", 1.41), ("reverse", 1.39)):
        path["records"][role] = dict(first_angstrom=coords, second_angstrom=[*coords[:2], [x, 0.2, 0]])
    result = check_initial_direction(data, -100, (numbers, coords), [0, 1, 2], path, 0.9)
    assert result["signed_overlap"] == pytest.approx({"forward": 1, "reverse": -1}, abs=1e-4)
    path["records"]["reverse"]["second_angstrom"] = path["records"]["forward"]["second_angstrom"]
    with pytest.raises(ValueError, match="off_imaginary_mode"):
        check_initial_direction(data, -100, (numbers, coords), [0, 1, 2], path, 0.9)
    data["vibfreqs"] = [200, -100]
    data["vibdisps"] = [vector]
    with pytest.raises(ValueError, match="printed_imaginary_displacement_unavailable"):
        check_initial_direction(data, -100, (numbers, coords), [0, 1, 2], path, 0.9)


def witness(engine, role):
    direction = role in ("forward", "reverse")
    product = role in ("forward", "product")

    def frame(x):
        if engine == "orca":
            return f"CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n C 0 0 0\n O 2.8 0 0\n H {x} 0 0\n\n"
        return f" Standard orientation:\n -----\n Center Atomic Atomic Coordinates (Angstroms)\n Number Number Type X Y Z\n -----\n 1 6 0 0 0 0\n 2 8 0 2.8 0 0\n 3 1 0 {x} 0 0\n -----\n"

    end = frame(1.85 if product else 1.08)
    if engine == "orca":
        text = "Total Charge Charge .... 0\nMultiplicity Mult .... 2\n"
        if direction:
            text += (
                f"IRC {role.upper()}\n"
                + frame(1.4)
                + "IRC STEP 1\n"
                + frame(1.5)
                + "IRC STEP 2\n"
                + end
                + "IRC HAS CONVERGED\n"
            )
        else:
            text += (
                end
                + "THE OPTIMIZATION HAS CONVERGED\nVIBRATIONAL FREQUENCIES\n"
                + "".join(
                    f"{i}: {v}.00 cm**-1\n" for i, v in enumerate([0] * 5 + [100, 200, 300, 400])
                )
                + "NORMAL MODES\n"
            )
        return text + "FINAL SINGLE POINT ENERGY -112.5\n****ORCA TERMINATED NORMALLY****\n"
    text = "Charge = 0 Multiplicity = 2\n"
    if direction:
        text += (
            frame(1.4)
            + f"Point Number 1 in {role.upper()} path direction.\n"
            + frame(1.5)
            + f"Point Number 2 in {role.upper()} path direction.\n"
            + end
            + "Reaction path calculation complete.\n"
        )
    else:
        text += (
            end
            + "Optimization completed.\nStationary point found.\n Frequencies -- 100 200 300\n Frequencies -- 400\n"
        )
    return text + "SCF Done: E(UHF) = -112.5\nNormal termination of Gaussian\n"


def request(engine):
    return {
        "operation": "irc_endpoints",
        "engine": engine,
        "parameters": {
            "charge": 0,
            "multiplicity": 2,
            "atomnos": [6, 8, 1],
            "bond_scale": 1.2,
            "max_rmsd_angstrom": 0.1,
            "sources": {
                role: {"path": role + ".out", "atom_map": [0, 1, 2]}
                for role in ("forward", "reverse", "reactant", "product")
            },
            "expected_bonds": {"reactant": [[0, 2]], "product": [[1, 2]]},
        },
    }


@pytest.mark.parametrize("engine", ["orca", "gaussian"])
def test_path(application, engine):
    app, _, root, evidence = application
    reader = __import__(
        "chem_compute_" + engine + ".scientific_reader", fromlist=["read_scientific"]
    )
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = request(engine)
    header = "! HF def2-SVP\n" if engine == "orca" else "#p HF/def2-SVP\n"
    for role in args["parameters"]["sources"]:
        (root / (role + ".out")).write_text(header + witness(engine, role))
    result = service.execute(args)["result"]
    assert result["status"] == "matched" and result["assignment"]["forward"] == "product"
    assert not result["scientifically_qualified"]
    args["parameters"]["spin_tolerance"] = 0.05
    assert service.execute(args)["result"]["status"] == "blocked"
    args["parameters"].pop("spin_tolerance")
    args["parameters"]["electronic_model"] = dict(method="HF", basis="def2-SVP", environment="gas")
    assert service.execute(args)["result"]["status"] == "matched"
    reverse = root / "reverse.out"
    reverse.write_text(header.replace("def2-SVP", "STO-3G") + witness(engine, "reverse"))
    mismatch = service.execute(args)["result"]
    assert mismatch["blockers"] == ["reverse_method_or_basis_not_confirmed"]
    reverse.write_text(header + witness(engine, "reverse"))
    assert service.execute(args)["result"]["status"] == "matched"

    joined = request(engine)
    boundary = "--Link1--\n" if engine == "gaussian" else "JOB NUMBER 2\n"
    (root / "both.out").write_text(
        witness(engine, "forward") + boundary + witness(engine, "reverse")
    )
    for i, d in enumerate(("forward", "reverse")):
        joined["parameters"]["sources"][d].update(path="both.out", segment_index=i)
    assert service.execute(joined)["result"]["status"] == "matched"
    joined["parameters"]["sources"]["reverse"]["segment_index"] = 0
    assert service.execute(joined)["result"]["status"] == "blocked"
    for role, old, new in [
        ("forward", "1.85", "1.08"),
        ("forward", "2.8", "5.8"),
        ("reactant", "100", "-100"),
        (
            "product",
            "FINAL SINGLE POINT ENERGY -112.5"
            if engine == "orca"
            else "SCF Done: E(UHF) = -112.5",
            "FINAL SINGLE POINT ENERGY"
            if engine == "orca"
            else "SCF Done: E(UHF) =",
        ),
        ("product", "Multiplicity Mult .... 2" if engine == "orca" else "Multiplicity = 2", "Multiplicity Mult .... 4" if engine == "orca" else "Multiplicity = 4"),
        (
            "reverse",
            "IRC HAS CONVERGED" if engine == "orca" else "Reaction path calculation complete.",
            "",
        ),
    ]:
        path = root / (role + ".out")
        initial = path.read_text()
        path.write_text(initial.replace(old, new))
        assert service.execute(args)["result"]["status"] == "blocked"
        path.write_text(initial)
    args["parameters"]["sources"]["reverse"]["atom_map"] = [0, 1, 1]
    assert service.execute(args)["result"]["status"] == "blocked"
    del args["parameters"]["sources"]["reverse"]
    assert service.execute(args)["result"]["status"] == "blocked"


@pytest.mark.parametrize("engine", ["orca", "gaussian"])
def test_path_source_revision_expected_assignment_and_constraints(application, engine):
    import hashlib

    app, _, root, evidence = application
    reader = __import__("chem_compute_" + engine + ".scientific_reader", fromlist=["read_scientific"])
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = request(engine)
    header = "! HF def2-SVP\n" if engine == "orca" else "#p HF/def2-SVP\n"
    for role in args["parameters"]["sources"]:
        path = root / (role + ".out")
        path.write_text(header + witness(engine, role))
        args["parameters"]["sources"][role]["expected_sha256"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    args["parameters"]["expected_assignment"] = {"forward": "product", "reverse": "reactant"}
    assert service.execute(args)["result"]["status"] == "matched"
    reverse = root / "reverse.out"
    initial = reverse.read_text()
    constrained = (
        initial.replace("IRC REVERSE\n", "IRC REVERSE\nConstraints\n")
        if engine == "orca"
        else initial.replace("#p HF/def2-SVP", "#p HF/def2-SVP ModRedundant")
    )
    reverse.write_text(constrained)
    assert "unconstrained_irc_required" in service.execute(args)["result"]["blockers"][0]
    reverse.write_text(initial)
    args["parameters"]["sources"]["reverse"]["expected_sha256"] = "0" * 64
    assert "reverse_source_revision_mismatch" in service.execute(args)["result"]["blockers"][0]
    args["parameters"]["sources"]["reverse"]["expected_sha256"] = hashlib.sha256(
        reverse.read_bytes()
    ).hexdigest()
    args["parameters"]["expected_assignment"] = {"forward": "reactant", "reverse": "product"}
    assert service.execute(args)["result"]["blockers"] == ["irc_endpoint_assignment_mismatch"]


def test_orca_same_job_direction_boundaries(application):
    from chem_compute_orca import scientific_reader

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"orca": (scientific_reader.VERSION, scientific_reader.read_scientific)},
    )
    args = request("orca")
    sources = args["parameters"]["sources"]
    normal = "FINAL SINGLE POINT ENERGY -112.5\n****ORCA TERMINATED NORMALLY****\n"
    forward = witness("orca", "forward").removesuffix(normal).replace(
        "IRC FORWARD", "         *                          FORWARD IRC                      *",
    )
    state, _, reverse = witness("orca", "reverse").partition("IRC REVERSE\n")
    reverse_header = "         *                          BACKWARD IRC                     *\n"
    original_atoms = " C 0 0 0\n O 2.8 0 0\n"
    reverse = reverse.removesuffix(normal).replace(original_atoms, " O 2.8 0 0\n C 0 0 0\n")
    for direction in ("forward", "reverse"):
        sources[direction].update(path="both.out", segment_index=0)
    sources["reverse"]["atom_map"] = [1, 0, 2]
    for role in ("reactant", "product"):
        (root / sources[role]["path"]).write_text(witness("orca", role))

    combined = root / "both.out"
    joined = forward + reverse_header + reverse
    combined.write_text(joined)
    assert service.execute(args)["result"]["blockers"] == ["forward_orca_termination_or_layer_invalid"]

    combined.write_text(joined + normal)
    accepted = service.execute(args)["result"]
    assert accepted["status"] == "matched", accepted
    assert accepted["assignment"] == {"forward": "product", "reverse": "reactant"}
    assert [accepted["records"][role]["path_direction"] for role in ("forward", "reverse")] == [
        "forward", "reverse",
    ]
    assert accepted["records"]["reactant"]["energy_evidence"]["value_hartree"] == pytest.approx(-112.5)
    assert accepted["records"]["reactant"]["frequency_evidence"]["unit"] == "cm^-1"
    assert accepted["origin_rmsd_angstrom"] == pytest.approx(0.0)
    assert not accepted["scientifically_qualified"]

    combined.write_text(joined.replace("IRC HAS CONVERGED", "", 1) + normal)
    assert service.execute(args)["result"]["blockers"] == ["forward_incomplete_or_mixed_path"]
    combined.write_text(forward + reverse_header + reverse[reverse.index("IRC STEP 1"):] + normal)
    assert service.execute(args)["result"]["blockers"] == ["reverse_point_geometry_missing"]
    combined.write_text(joined + reverse_header + reverse + normal)
    assert service.execute(args)["result"]["blockers"] == ["forward_incomplete_or_mixed_path"]
    combined.write_text(state + reverse_header + reverse + forward.removeprefix(state) + normal)
    assert service.execute(args)["result"]["assignment"] == accepted["assignment"]

    model = {"method": "HF", "basis": "def2-SVP", "environment": "gas"}
    header = "! HF def2-SVP\n"
    combined.write_text(header + joined + normal)
    for role in ("reactant", "product"):
        (root / sources[role]["path"]).write_text(header + witness("orca", role))
    (root / "ts.out").write_text(header + witness("orca", "reactant").replace("1.08", "1.4").replace("100.00", "-100.00"))
    irc = {**args["parameters"], "expected_assignment": accepted["assignment"]}
    prior_sources = irc.pop("sources")
    settings = {
        "phase": "next", "irc": irc, "electronic_model": model, "min_imaginary_cm1": 50,
        "max_steps": 30, "nprocs": 1, "maxcore_mb": 250,
        "paths": {role: prior_sources[role] for role in ("forward", "reverse")},
        "minima": {role: prior_sources[role] for role in ("reactant", "product")},
    }
    request_next = {"engine": "orca", "operation": "irc_endpoints", "source_path": "ts.out",
                    "output_stem": "next", "parameters": {"prepare": settings}}
    complete = service.execute(request_next)["result"]
    assert complete["status"] == "endpoints_matched" and not complete["jobs"]
    assert complete["source_reads"] == 4  # The shared two-direction file is opened once.
    assert complete["irc"]["sources"]["reverse"]["atom_map"] == [1, 0, 2]

    product = witness("orca", "product")
    minimum_opt = root / "minimum-opt.out"
    minimum_opt.write_text("! HF def2-SVP Opt\n" + product.split("VIBRATIONAL FREQUENCIES", 1)[0] + normal)
    minimum_freq = root / "minimum-freq.out"
    thermal = "Temperature ... 298.15 K\nPressure ... 1.00 atm\nFinal Gibbs free energy ... -112.47 Eh\n"
    minimum_freq.write_text("! HF def2-SVP Freq\n" + product.replace(
        "THE OPTIMIZATION HAS CONVERGED\n", ""
    ).replace("****ORCA", thermal + "****ORCA"))
    settings["minima"]["product"].update(path=minimum_freq.name, optimization={
        "path": minimum_opt.name, "segment_index": 0, "max_rmsd_angstrom": 0.001,
    })
    separate = service.execute(request_next)["result"]
    assert separate["status"] == "endpoints_matched"
    assert separate["irc"]["sources"]["product"]["optimization"]["path"] == minimum_opt.name
    assert separate["source_reads"] == 5
    minimum_opt.write_text(minimum_opt.read_text().replace("1.85", "1.90"))
    unbound = service.execute(request_next)["result"]
    assert unbound["directions"]["forward"]["reason"] == "optimization_frequency_geometry_mismatch"
    settings["retry_minima"] = ["product"]
    assert service.execute(request_next)["result"]["jobs"] == []
    minimum_freq.write_text(minimum_freq.read_text().split("****ORCA", 1)[0])
    rebuilt = service.execute(request_next)["result"]
    assert [(job["direction"], job["task_family"]) for job in rebuilt["jobs"]] == [("forward", "opt_freq")]
    assert service.execute(request_next)["result"]["jobs"][0]["input"]["reused"]

    # ORCA's default numeric iteration table does not carry Cartesian frames.
    energy_table = (
        "Iteration    E(Eh)      dE(kcal/mol)  max(|G|)   RMS(G)\n"
        "Convergence thresholds                0.002000  0.000500\n"
        "    0     -112.401   -0.809101    0.020193  0.004018\n"
        "    1     -112.410   -1.108245    0.014077  0.003383\n"
    )
    combined.write_text(
        header + state + "* FORWARD IRC *\n" + energy_table
        + "* BACKWARD IRC *\n" + energy_table + "IRC PATH SUMMARY\n" + normal
    )
    settings["retry_directions"] = ["forward", "reverse"]
    limited = service.execute(request_next)["result"]
    assert limited["status"] == "blocked" and not limited["jobs"]
    for direction in ("forward", "reverse"):
        row = limited["directions"][direction]
        assert row["reason"] == direction + "_orca_trajectory_evidence_required"
        assert row["next_action"] == "collect_or_review_orca_direction_trajectory"


def test_orca_native_iteration_labels_are_segmented(application):
    app, _, root, evidence = application
    from chem_compute_orca import scientific_reader

    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"orca": (scientific_reader.VERSION, scientific_reader.read_scientific)},
    )
    args = request("orca")
    header = "! HF def2-SVP\n"
    normal = "FINAL SINGLE POINT ENERGY -112.5\n****ORCA TERMINATED NORMALLY****\n"
    forward = witness("orca", "forward").removesuffix(normal).replace(
        "IRC FORWARD", "* FORWARD IRC *"
    )
    forward = forward.replace("IRC STEP ", "Iteration ")
    reverse = witness("orca", "reverse").removesuffix(normal).replace(
        "IRC REVERSE", "* BACKWARD IRC *"
    )
    reverse = reverse.replace("IRC STEP ", "Iteration ")
    (root / "native.out").write_text(forward + reverse + normal)
    for direction in ("forward", "reverse"):
        args["parameters"]["sources"][direction].update(path="native.out", segment_index=0)
    for role in ("reactant", "product"):
        (root / (role + ".out")).write_text(header + witness("orca", role))
    result = service.execute(args)["result"]
    assert result["status"] == "matched", result
    assert result["records"]["forward"]["points"] == [1, 2]
    assert result["records"]["reverse"]["points"] == [1, 2]
    (root / "native.out").write_text((forward + reverse + normal).replace("IRC HAS CONVERGED", "", 1))
    assert service.execute(args)["result"]["blockers"] == ["forward_incomplete_or_mixed_path"]
    (root / "native.out").write_text((forward + reverse + normal).replace("Iteration 2", "Iteration 4", 1))
    assert service.execute(args)["result"]["blockers"] == ["forward_incomplete_or_mixed_path"]


@pytest.mark.parametrize("engine", ["orca", "gaussian"])
def test_endpoint_requires_energy_and_all_positive_frequency_evidence(application, engine):
    app, _, root, evidence = application
    reader = __import__(
        "chem_compute_" + engine + ".scientific_reader", fromlist=["read_scientific"]
    )
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    args = request(engine)
    header = "! HF def2-SVP\n" if engine == "orca" else "#p HF/def2-SVP\n"
    for role in args["parameters"]["sources"]:
        (root / (role + ".out")).write_text(header + witness(engine, role))
    product = root / "product.out"
    original = product.read_text()
    product.write_text(original.replace(
        "FINAL SINGLE POINT ENERGY -112.5" if engine == "orca" else "SCF Done: E(UHF) = -112.5",
        "FINAL SINGLE POINT ENERGY" if engine == "orca" else "SCF Done: E(UHF) =",
    ))
    result = service.execute(args)["result"]
    assert result["blockers"] == [
        "orca_final_energy_missing" if engine == "orca"
        else "gaussian_unambiguous_scf_reference_required"
    ]
    product.write_text(original.replace("100.00" if engine == "orca" else "100", "-100.00" if engine == "orca" else "-100"))
    result = service.execute(args)["result"]
    assert result["blockers"] == ["product_minimum_frequency_evidence_invalid"]

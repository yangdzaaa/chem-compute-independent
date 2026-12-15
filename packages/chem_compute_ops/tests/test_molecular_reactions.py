import importlib

import pytest
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore
from packages.chem_compute_ops.tests.test_molecular_irc import request, witness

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

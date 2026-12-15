import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module


def _check_ml_handoff(tmp_path, matrix, blocked):
    router = load_chem_mcp_server()

    def invoke(features, **request):
        return router.chem_compute_call_tool(
            dict(
                server="ml-train",
                tool="ml_train_evaluate_predictions",
                arguments=dict(
                    project_root=str(tmp_path),
                    request=dict(feature_matrix=features, **request),
                ),
                execution_mode="assist",
            )
        )

    training = dict(
        operation="matrix_regression_v1",
        labels=[
            dict(
                sample_id=row["id"],
                source_sha256=row["source_sha256"],
                material_id=row["id"],
                parent_id=row["id"],
                rotation_group=row["id"],
                label=float(row["id"]),
            )
            for row in reversed(matrix["provenance"])
        ],
        target=dict(name="gap", source="synthetic:v1", unit="eV"),
        seed=7,
        trees=5,
        folds=2,
        export_model=True,
    )
    trained = invoke(matrix, **training)
    assert trained["result_status"] == "ok", trained
    receipt = trained["result"]["receipt"]
    prediction = dict(
        operation="predict_grouped_v1",
        artifact=receipt["artifact"],
        expected_sha256=receipt["artifact_sha256"],
    )
    replay = invoke(matrix, **prediction)
    assert replay["result"]["receipt"]["predictions"] == receipt["export_check"]
    for request in (training, prediction):
        rejected = invoke(blocked, **request)
        assert rejected["result_status"] != "ok"
        assert "receipt" not in rejected["result"]


def test_mixed_materials(tmp_path, monkeypatch):
    from pymatgen.core import Lattice, Structure
    from pymatgen.electronic_structure.core import Orbital, Spin

    from chem_compute_vasp import dos

    runs = {}
    samples = []
    for n, ef, symbols in [(1, 5, ["Fe", "O"]), (2, -2, ["O", "Ni"])]:
        path = tmp_path / f"{n}.xml"
        path.write_text(str(n))
        samples.append(
            dict(
                id=str(n),
                path=path.name,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                task_id=f"task-{n}",
                site_atoms={"metal": [n]},
            )
        )
        channels = {Spin.up: [1, 1, 1]}
        if n == 2:
            channels[Spin.down] = [2, 2, 2]
        runs[path] = SimpleNamespace(
            parameters={"ISPIN": n},
            efermi=ef,
            atomic_symbols=symbols,
            final_structure=Structure(Lattice.cubic(4), symbols, [[0] * 3, [0.5] * 3]),
            tdos=SimpleNamespace(energies=[ef - 1, ef, ef + 1], densities=channels),
            pdos=[{Orbital.s: channels} if i == n else {} for i in (1, 2)],
        )
    monkeypatch.setattr(dos, "_load_vasprun", runs.__getitem__)
    router = load_chem_mcp_server()
    options = dict(
        samples=samples,
        selections=[dict(site="metal", orbital="s", mapped=True)],
        feature_matrix=True,
        window_ev=[-1, 1],
        near_fermi_ev=0.25,
    )

    def analyze():
        response = router.chem_compute_call_tool(
            dict(
                server="electronic-post",
                tool="sumo_band_dos_render",
                arguments=dict(workdir=str(tmp_path), parse_only=True, dos_batch=options),
                execution_mode="assist",
            )
        )
        assert "feature_matrix" in response["result"], response
        return response["result"]

    result = analyze()
    assert result["status"] == "ok"
    matrix = result["feature_matrix"]
    assert matrix["columns"][1]["unit"] == "eV"
    assert matrix["values"][0][:2] == [2, pytest.approx(0, abs=1e-12)]
    assert matrix["values"][1][-4:-2] == [6, pytest.approx(0, abs=1e-12)]
    assert matrix["missing_reasons"][1][0] == "spin_not_applicable"
    assert matrix["provenance"][1]["task_id"] == "task-2"
    assert matrix["provenance"][1]["fermi_ev"] == -2
    assert result["rows"][-1]["atoms"] == [2]
    assert result["rows"][-1]["species"] == ["Ni"]
    options["matrix_spin"] = "combined"
    combined = analyze()["feature_matrix"]
    assert [row[0] for row in combined["values"]] == [2, 6]
    assert combined["provenance"][1]["resolved_sites"][0]["species"] == ["Ni"]
    assert combined["provenance"][0]["matrix_channel"] == "unpolarized"
    assert combined["provenance"][1]["matrix_channel"] == "sum"
    assert "ISPIN" in result["compatibility"]["mismatches"]
    assert not matrix["method_compatibility_verified"]
    for r in runs.values():
        r.parameters.update(
            ENMAX=450,
            GGA="Pe",
            LORBIT=11,
            ISMEAR=1,
            SIGMA=0.2,
            LDAU=False,
            LHFCALC=False,
            LMETAGGA=False,
            LSORBIT=False,
            LNONCOLLINEAR=False,
            LASPH=False,
            LUSE_VDW=False,
            NEDOS=3,
            ICHARG=2,
            PREC="A",
            EDIFF=1e-5,
        )
        r.incar = {"IVDW": 11}
        r.vasp_version = "6.2.1"
        r.potcar_symbols = [f"PAW_PBE {s} 2005" for s in r.atomic_symbols]
        r.kpoints = SimpleNamespace(style="Gamma", kpts=[(2, 2, 1)], kpts_shift=(0, 0, 0))
        r.converged_electronic = r.converged_ionic = True
        r.tdos.efermi = r.efermi
    second = list(runs.values())[1]
    second.parameters["ISPIN"] = 1
    del second.tdos.densities[Spin.down]
    good = analyze()
    assert good["feature_matrix"]["method_compatibility_verified"]
    assert good["sources"][0]["method"]["ENCUT"] == 450
    from chem_compute_ml.dataset_ops import _read_csv_rows
    from chem_compute_ml.training_manifest import _numeric

    export = good["feature_matrix"]["ml_export"]
    assert export["status"] == "features_only"
    assert not export["training_ready"]
    content = export["csv"].encode()
    assert hashlib.sha256(content).hexdigest() == export["sha256"]
    records, headers = _read_csv_rows(content)
    assert list(headers[3:]) == export["feature_columns"]
    assert records[1]["sample_id"] == "2"
    assert _numeric(records[0][headers[3]]) == 2
    assert export["feature_units"][headers[4]] == "eV"
    second.converged_electronic = False
    blocked = analyze()["feature_matrix"]
    assert blocked["ml_export"]["csv"] is None
    _check_ml_handoff(tmp_path, good["feature_matrix"], blocked)
    second.converged_electronic = True
    for key, bad in [("ENMAX", 500), ("GGA", "PS"), ("LORBIT", 10), ("SIGMA", 0.05)]:
        old = second.parameters[key]
        second.parameters[key] = bad
        assert analyze()["compatibility"]["status"] == "incompatible"
        second.parameters[key] = old
    second.tdos.efermi += 1
    assert "fermi_reference_conflict" in analyze()["compatibility"]["issues"]["2"]
    second.tdos.efermi -= 1
    samples[1]["task_id"] = "task-1"
    assert "task_id_conflict" in analyze()["compatibility"]["issues"]["1"]
    assert analyze()["feature_matrix"]["ml_export"]["csv"] is None
    samples[1]["task_id"] = "task-2"
    del second.parameters["SIGMA"]
    assert analyze()["compatibility"]["status"] == "unknown"
    del samples[1]["site_atoms"]
    assert analyze()["feature_matrix"]["missing_reasons"][1][-1] == "site_map_missing"


def test_descriptor_batch(tmp_path, monkeypatch):
    from pymatgen.core import Lattice, Structure
    from pymatgen.electronic_structure.core import Orbital, Spin

    from chem_compute_vasp import dos

    assert Path(dos.__file__).resolve().is_relative_to(Path.cwd())
    module = load_mcp_module("servers.electronic_post")
    spec = next(t for t in module.tools() if t.name == "sumo_band_dos_render")
    assert "dos_batch" in spec.input_schema["properties"]
    path = tmp_path / "vasprun.xml"
    path.write_bytes(b"fixture")
    channels = {Spin.up: [1, 1, 1], Spin.down: [2, 2, 2]}
    structure = Structure(Lattice.cubic(4), ["Fe", "O"], [[0] * 3, [0.5] * 3])
    run = SimpleNamespace(
        parameters={"ISPIN": 2},
        efermi=4,
        final_structure=structure,
        atomic_symbols=["Fe", "O"],
        tdos=SimpleNamespace(energies=[3, 4, 5], densities=channels),
        pdos=[{o: channels for o in Orbital if o.name.startswith("d")}, {Orbital.px: channels}],
    )
    monkeypatch.setattr(dos, "_load_vasprun", lambda _: run)
    sample = {
        "id": "A",
        "path": "vasprun.xml",
        "source_sha256": hashlib.sha256(b"fixture").hexdigest(),
    }
    args = {
        "workdir": str(tmp_path),
        "parse_only": True,
        "dos_batch": {
            "samples": [sample, dict(sample, id="B", source_sha256="0" * 64)],
            "window_ev": [-1, 1],
            "near_fermi_ev": 0.25,
            "selections": [
                {"site": "metal", "element": "Fe", "orbital": "d"},
                {"site": "ads", "atoms": [2], "orbital": "px"},
                {"site": "absent", "atoms": [1], "orbital": "p"},
            ],
        },
    }
    result = spec.handler(args)
    assert result["status"] == "partial"
    assert result["errors"][0]["id"] == "B"
    rows = result["rows"]
    assert [r["spin"] for r in rows[:3]] == ["up", "down", "sum"]
    assert rows[2]["near_fermi_states"] == pytest.approx(7.5)
    assert rows[2]["center_ev"] == pytest.approx(0)
    assert rows[2]["width_ev"] == pytest.approx(3**-0.5)
    assert rows[4]["states"] == pytest.approx(4)
    assert rows[-1]["center_ev"] is None
    assert rows[-1]["missing"]
    batch = args["dos_batch"]
    batch.update(curves=True, feature_matrix=True)
    batch["selections"].append({"site": "metal", "atoms": [1], "orbital": "ldos"})
    result = spec.handler(args)
    assert result["rows"][-1]["density_states_per_ev"] == [15] * 3
    matrix = result["feature_matrix"]
    assert matrix["samples"] == ["A", "B"]
    assert all(v is None for v in matrix["values"][1])
    assert matrix["values"][0][0] == pytest.approx(10)
    batch["window_ev"] = [-2, 1]
    assert "window_outside_grid" in spec.handler(args)["rows"][0]["missing"]
    batch["window_ev"] = [2, 1]
    assert spec.handler(args)["status"] == "blocked"


def observe(tmp_path, name, content, **options):
    (tmp_path / name).write_text(content)
    module = load_mcp_module("servers.electronic_post")
    tool = module.pyprocar_band_dos_render if name == "PROCAR" else module.critic2_run_and_parse
    return tool(
        {
            "workdir": str(tmp_path),
            "parse_only": True,
            "observation": {
                "source": {
                    "path": name,
                    "id": "A",
                    "source_sha256": hashlib.sha256(content.encode()).hexdigest(),
                },
                **options,
            },
        }
    )


def test_projections(tmp_path):
    procar = """PROCAR lm decomposed
 # of k-points:  1         # of bands:  1         # of ions:    1

 k-point    1 :    0.00000000 0.00000000 0.00000000     weight = 1.00000000

band   1 # energy  2.500000 # occ.  1.000000

 ion      s     p     d   tot
   1  0.100 0.200 0.600 0.900
tot  0.100 0.200 0.600 0.900
"""
    result = observe(tmp_path, "PROCAR", procar, atom=1, orbital="d", fermi_ev=2.0)
    assert result["status"] == "ok", result
    assert result["channels"]["unpolarized"]["weight"] == [[0.6]]
    assert result["channels"]["unpolarized"]["energy_ev"] == [[0.5]]


def test_charge_fields(tmp_path):
    grid = "test\n1\n2 0 0\n0 2 0\n0 0 4\nH\n1\nDirect\n0 0 0\n\n1 1 4\n"
    potential = observe(
        tmp_path, "LOCPOT", grid + "1 2 6 6\n", fermi_ev=2.0, vacuum_fraction=[0.5, 1.0]
    )
    assert potential["work_function_ev"] == 4
    assert observe(tmp_path, "CHGDIFF", grid + "-1 0 0 1\n")["integral_e"] == 0
    assert observe(tmp_path, "ELFCAR", grid + "0 .1 .2 .3\n")["planar_average"] == [
        0,
        0.1,
        0.2,
        0.3,
    ]
    ddec = observe(
        tmp_path, "DDEC6_even_tempered_net_atomic_charges.xyz", "1\ncomment\nH 0 0 0 -0.2\n"
    )
    assert ddec["atoms"][0]["net_charge_e"] == -0.2


@pytest.mark.parametrize("kind", ["cohp", "coop"])
def test_bond_curve(tmp_path, kind):
    module = load_mcp_module("servers.electronic_post")
    (tmp_path / "lobsterout").write_text(
        "not finished\nTotal spilling: 1.3 %\nTotal spilling: 2.0 %\n"
    )
    (tmp_path / (kind.upper() + "CAR.lobster")).write_text(
        "title\n2 1 2 -1 0 4\naverage\nNo.1:Fe1->O2(2.0)\n-1 0 0 -2 -1\n0 0 0 -1 -3\n"
    )
    (tmp_path / ("I" + kind.upper() + "LIST.lobster")).write_text(
        "label atom1 atom2 distance translation value\n1 Fe1 O2 2.0 0 1 0 -3\n"
    )
    summary = module.lobster_run_and_parse(
        {"workdir": str(tmp_path), "parse_only": True, kind + "_label": "1"}
    )["summary"]
    assert not summary["finished"]
    curve = summary[kind]
    assert curve["status"] == "parsed", curve
    channel = curve["channels"]["up"]
    assert channel["integrated_raw"] == [-1, -3]
    assert channel["bonding"][0] == (2 if kind == "cohp" else 0)
    assert curve["list_record"]["translation"] == [0, 1, 0]


def test_bader_population(tmp_path):
    module = load_mcp_module("servers.electronic_post")
    path = tmp_path / "ACF.dat"
    path.write_text("1 0 0 0 7.5 1 1\nVACUUM CHARGE: 0.5\n")
    assert module.parse_bader_acf(path)["vacuum_e"] == 0.5
    path.write_text("2 0 0 0 7.5 1 1\n")
    assert (
        module.bader_run_and_parse({"workdir": str(tmp_path), "parse_only": True})["status"]
        == "partial"
    )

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


def test_local_evidence(tmp_path, monkeypatch):
    import json

    from pymatgen.core import Lattice, Structure
    from pymatgen.electronic_structure.core import Orbital, Spin

    from chem_compute_vasp import electronic_bands

    structure = Structure(Lattice.cubic(4), ["Ag", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    channels = {Spin.up: [1, 1, 1]}
    run = SimpleNamespace(
        parameters={"ISPIN": 1},
        final_structure=structure,
        atomic_symbols=["Ag", "O"],
        efermi=0,
        tdos=SimpleNamespace(energies=[-1, 0, 1], densities=channels),
        pdos=[{Orbital.s: channels}] * 2,
    )
    monkeypatch.setattr(electronic_bands, "read_site_dos", lambda *_: run)

    def local(name, content):
        (tmp_path / name).write_text(content)
        return dict(path=name, sha256=hashlib.sha256(content.encode()).hexdigest())

    digest = local("vasprun.xml", "xml")["sha256"]
    sample = dict(
        id="a", task_id="t", path="vasprun.xml", source_sha256=digest, site_atoms={"top": [1]}
    )
    args = dict(
        workdir=str(tmp_path),
        parse_only=True,
        dos_batch=dict(
            samples=[sample],
            selections=[dict(site="top", mapped=True, orbital="s")],
            window_ev=[-1, 1],
            near_fermi_ev=0.1,
            feature_matrix=True,
        ),
    )
    parse = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    baseline = parse(args)
    pos = "Ag O\n1\n4 0 0\n0 4 0\n0 0 4\nAg O\n1 1\nDirect\n1 0 0\n.5 .5 .5\n"
    evidence = {"structure": local("CONTCAR", pos), "potcar_sha256": "f" * 64}
    sample["evidence"] = evidence
    result = parse(args)
    assert result["feature_matrix"] == baseline["feature_matrix"]
    report = result["source_checks"]["a"]
    assert report["structure"]["status"] == "matched"
    assert report["structure"]["site_atoms"] == {"top": [1]}
    assert not report["task_identity_verified"]
    assert report["potcar"]["status"] == "declared_only"
    for changed in (
        pos.replace("Ag O", "O Ag"),
        pos.replace("1 0 0", "0.1 0 0"),
        pos.replace("4 0 0", "5 0 0"),
    ):
        evidence["structure"] = local("CONTCAR", changed)
        assert parse(args)["source_checks"]["a"]["structure"]["status"] == "conflict"
    evidence["structure"] = local("CONTCAR", pos)
    receipt = dict(
        artifact_receipt_id="r",
        uri=str(tmp_path / "vasprun.xml"),
        sha256=digest,
        byte_size=3,
        media_type="application/xml",
        artifact_role="output",
        producer_ref="p",
        metadata={"task_id": "t"},
    )
    evidence["receipt"] = local("task.json", json.dumps(receipt))
    report = parse(args)["source_checks"]["a"]
    assert report["receipt"]["status"] == "matched"
    assert not report["task_identity_verified"]
    receipt["metadata"]["site_atoms"] = {"top": [2]}
    evidence["receipt"] = local("task.json", json.dumps(receipt))
    assert parse(args)["source_checks"]["a"]["receipt"]["reason"] == "receipt_site_mapping_mismatch"
    receipt["metadata"]["site_atoms"] = {"top": [1]}
    receipt["metadata"]["potcar_sha256"] = "a" * 64
    evidence["receipt"] = local("task.json", json.dumps(receipt))
    assert parse(args)["source_checks"]["a"]["receipt"]["reason"] == "potcar_digest_claim_mismatch"
    del receipt["metadata"]["potcar_sha256"]
    receipt["metadata"]["task_id"] = "other"
    evidence["receipt"] = local("task.json", json.dumps(receipt))
    assert parse(args)["source_checks"]["a"]["receipt"]["status"] == "conflict"
    evidence["receipt"]["sha256"] = "0" * 64
    assert parse(args)["source_checks"]["a"]["receipt"]["reason"] == "digest_mismatch"
    from test_collected_artifact_identity import _attempt, _identity

    attempt = _attempt(collected_artifacts=(_identity(sha256=digest, byte_size=3),))
    sample["task_id"] = attempt.task_ref.ref_id
    evidence["receipt"] = local("attempt.json", attempt.model_dump_json())
    assert parse(args)["source_checks"]["a"]["receipt"]["status"] == "matched"
    sample["site_atoms"]["top"] = [3]
    assert parse(args)["source_checks"]["a"]["structure"]["reason"] == "unresolved_site"


def test_mixed_materials(tmp_path, monkeypatch):
    from pymatgen.core import Lattice, Structure
    from pymatgen.electronic_structure.core import Orbital, Spin

    from chem_compute_vasp import electronic_bands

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
    monkeypatch.setattr(electronic_bands, "read_site_dos", lambda path, *_: runs[path])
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
    check_dataset(tmp_path, load_mcp_module("servers.electronic_post"), options)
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


def check_dataset(tmp_path, module, options):
    from chem_compute_ml.dataset_ops import _read_csv_rows
    from chem_compute_ml.training_manifest import _numeric

    config = {
        "components": ["locpot", "bader", "ddec"],
        "windows": {"lower": [0, 0.25], "upper": [0.75, 1]},
        "max_range_ev": 0.05,
        "files": {},
    }
    for item, first, second in zip(options["samples"], ["Fe", "O"], ["O", "Ni"], strict=True):
        sub = tmp_path / item["id"]
        sub.mkdir()
        pos = f"test\n1\n4 0 0\n0 4 0\n0 0 4\n{first} {second}\n1 1\nDirect\n0 0 0\n.5 .5 .5\n"
        (sub / "CONTCAR").write_text(pos)
        (sub / "LOCPOT").write_text(pos + "\n1 1 8\n8 8 4 4 3 3 9 9\n")
        (sub / "ACF.dat").write_text("1 0 0 0 6.5 0 0\n2 2 2 2 7.5 0 0\n")
        (sub / "DDEC6_even_tempered_net_atomic_charges.xyz").write_text(
            f"2\ncomment\n{first} 0 0 0 -0.2\n{second} 2 2 2 0.2\n"
        )
        config["files"][item["id"]] = {"directory": item["id"], "valence_e": [7, 7]}
    batch = {
        **options,
        "samples": [
            dict(i, evidence={"structure": {"path": i["id"] + "/CONTCAR"}})
            for i in options["samples"]
        ],
    }

    def analyze():
        return module.sumo_band_dos_render(
            dict(workdir=str(tmp_path), parse_only=True, dos_batch=batch, dataset=config)
        )

    summary = analyze()
    assert "dataset_summary" in summary
    assert "rows" not in summary
    config["detail"] = True
    full = analyze()
    assert full["dataset_summary"]["reused_dos"] == 2
    assert full["dataset_summary"]["reused_components"] == 6
    dataset = full["dataset"]
    assert dataset["rows"][0]["work_function.upper"] == 4
    assert dataset["rows"][1]["metal.bader_net"] == -0.5
    assert dataset["rows"][1]["metal.ddec_net"] == 0.2
    rows, _ = _read_csv_rows(dataset["csv"].encode())
    assert _numeric(rows[0]["metal.bader_net"]) == 0.5
    config["files"]["1"]["adsorption"] = {
        "parent_id": "parent",
        "substrate_id": "Fe",
        "site_label": "metal",
        "atoms": [2],
        "species": ["O"],
    }
    tagged = analyze()
    assert tagged["feature_matrix"] == full["feature_matrix"]
    assert tagged["dataset"]["sample_metadata"]["1"]["ordered_elements"] == ["O"]
    assert tagged["dataset_summary"]["groups"]["parent"]["samples"] == 1
    assert "parent_id" in tagged["dataset"]["observations_csv"]
    config["files"]["1"]["adsorption"]["species"] = ["C"]
    assert analyze()["dataset"]["csv"] is None
    del config["files"]["1"]["adsorption"]
    for i in ("1", "2"):
        sub = tmp_path / i
        pos = (sub / "CONTCAR").read_text()
        (sub / "ELFCAR").write_text(pos + "\n1 1 2\n0.2 0.6\n")
        (sub / "CHGDIFF").write_text(pos + "\n1 1 4\n-1 -1 1 1\n")
    config["components"] += ["elf", "chgdiff", "occupied"]
    extended = analyze()["dataset"]
    assert extended["rows"][0]["metal.elf"] == pytest.approx(0.2)
    assert extended["rows"][1]["metal.chgdiff"] == pytest.approx(1 / 64)
    assert extended["rows"][0]["dos.metal.s.combined.occupied_states"] == pytest.approx(1)
    assert extended["sources"]["1"]["elf"]["grid"] == [1, 1, 2]
    config["components"] = config["components"][:3]
    (tmp_path / "1" / "ACF.dat").write_text("1 2 2 2 6.5 0 0\n2 0 0 0 7.5 0 0\n")
    partial = analyze()
    assert partial["status"] == "partial"
    assert partial["dataset"]["csv"] is None
    assert partial["dataset"]["rows"][1]["metal.bader_net"] == -0.5
    assert partial["dataset"]["rows"][0]["metal.bader_net"] is None
    index = dataset["feature_columns"].index("metal.bader_net")
    assert partial["dataset"]["missing_reasons"][0][index] == "ordered_positions_mismatch"
    assert len(partial["dataset"]["missing_reasons"][0]) == len(dataset["feature_columns"])
    assert partial["dataset_summary"]["reused_components"] == 5
    config["max_range_ev"] = 0.1
    assert analyze()["dataset_summary"]["reused_components"] == 3
    config["files"]["2"]["sha256"] = {"LOCPOT": "0" * 64}
    assert analyze()["dataset_summary"]["issues"]["2"]["locpot"] == "digest_mismatch"


def test_descriptor_batch(tmp_path, monkeypatch):
    from pymatgen.core import Lattice, Structure
    from pymatgen.electronic_structure.core import Orbital, Spin

    from chem_compute_vasp import electronic_bands

    assert Path(electronic_bands.__file__).resolve().is_relative_to(Path.cwd())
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
    monkeypatch.setattr(electronic_bands, "read_site_dos", lambda *_: run)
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


@pytest.mark.parametrize(
    ("tool", "case", "field", "filename"),
    [
        ("sumo_band_dos_render", "native_doscar", "doscar", "DOSCAR.gz"),
        ("pyprocar_band_dos_render", "native_procar_selection", "observation", "PROCAR.gz"),
    ],
)
def test_native_spectrum_skill_example(tmp_path, tool, case, field, filename):
    import gzip

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    def write(path, payload):
        path.write_bytes(payload)
        return {"id": path.stem, "path": path.name, "source_sha256": hashlib.sha256(payload).hexdigest()}

    args = skill_example("chem-vasp-real-compute-runbook", tool, case=case)
    args["workdir"] = str(tmp_path)
    options = args[field]
    if field == "doscar":
        text = "2 2 1 0\n64.0 4e-10 4e-10 4e-10 1e-15\n300\nCAR\nAg H\n"
        text += "4 0 3 2 1\n"
        text += "1 2 3 0 0\n2 2 3 1 1.5\n3 2 3 2 3\n"
        for weights in ("1 2 5 7", "20 30 60 90"):
            text += "4 0 3 2 1\n" + "".join(f"{energy} {weights}\n" for energy in (1, 2, 3))
        options["structure"] = write(
            tmp_path / "CONTCAR", b"test\n1\n4 0 0\n0 4 0\n0 0 4\nAg H\n1 1\nDirect\n0 0 0\n.5 .5 .5\n",
        )
    else:
        text = "PROCAR lm decomposed\n"
        for energy in (3.0, 4.0):
            text += "# of k-points: 2 # of bands: 1 # of ions: 2\n"
            for index in (1, 2):
                text += (
                    f"k-point {index} : 0.00000000-0.50000000 0.0 weight = 0.5\n"
                    f"band 1 # energy {energy + index} # occ. 0.25\n"
                    "ion s d tot\n1 0.1 0.6 0.7\n2 0.2 0.1 0.3\ntot 0.3 0.7 1.0\n"
                )
    path = tmp_path / filename
    payload = gzip.compress(text.encode())
    options["source"] = write(path, payload)
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        routes = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)
        assert "electronic-post" in routes["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": tool, "detail": "full",
        }, 3)
        assert field in schema["tools"][0]["inputSchema"]["properties"]

        def run(index):
            response = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": tool, "arguments": args,
            }, index)
            assert response["handler_executed"], response.get("error")
            return response["result"]

        result = run(4)
        assert result["status"] == "ok", result
        assert result["disk_hits"] == 0
        if field == "doscar":
            assert result["atoms_1based"] == [1]
            assert result["channels"]["sum"]["states"] == pytest.approx(12)
            assert result["channels"]["down"]["near_fermi_states"] == pytest.approx(3.5)
            assert result["channels"]["down"]["below_fermi_window_states"] == pytest.approx(3.5)
            assert result["channels"]["sum"]["center_ev"] == pytest.approx(0)
            assert result["channels"]["sum"]["width_ev"] == pytest.approx(1 / (12 ** 0.5))
            options["window_ev"] = [-0.25, 0.25]
            updated = run(5)
            assert updated["channels"]["sum"]["states"] == pytest.approx(6)
        else:
            assert result["kpoints_1based"] == [2]
            assert result["kpoints_fractional"] == [[0, -0.5, 0]]
            assert result["channels"]["down"]["weight"] == [[0.6]]
            assert result["channels"]["down"]["energy_ev"] == [[4.0]]
            options["fermi_ev"] = 3
            updated = run(5)
            assert updated["channels"]["down"]["energy_ev"] == [[3.0]]
        assert updated["disk_hits"] == 1
        path.write_bytes(payload[:-2])
        assert run(6)["reason"] == "source_hash_mismatch"
        options["source"] = write(path, payload[:-2])
        assert run(7)["reason"] == "compressed_grid_corrupt_or_truncated"
        options["source"] = write(path, payload)
        assert run(8) == updated
        if field == "doscar":
            projection = options.pop("projection")
            options["source"] = write(path, gzip.compress(text.rsplit("\n", 2)[0].encode()))
            assert run(9)["reason"] == "doscar_truncated"
            projection["spin_mode"] = "noncollinear"
            options["projection"] = projection
            noncollinear = text.replace("1 2 3 0 0\n2 2 3 1 1.5\n3 2 3 2 3", "1 3 0\n2 3 1\n3 3 2")
            noncollinear = noncollinear.replace("5 7", "5 -3 0 1").replace("1 2 5", "1 2 0 0 5").replace("20 30 60 90", "20 30 0 0 60 90 0 0")
            options["source"] = write(path, gzip.compress(noncollinear.encode()))
            vector = run(10)
            assert vector["status"] == "ok", vector
            assert vector["channels"]["mx"]["states"] == pytest.approx(-1.5)
            assert vector["channels"]["mx"]["center_ev"] is None
            assert vector["channels"]["mx"]["below_fermi_window_states"] is None
            assert not vector["spin_axes_verified"]
        else:
            noncollinear = skill_example(
                "chem-vasp-real-compute-runbook", tool, case="native_procar_noncollinear",
            )
            options.clear()
            options.update(noncollinear[field])
            first_spin = text.split("# of k-points:")
            block = first_spin[0] + "# of k-points:" + first_spin[1]
            table = "tot 0.3 0.7 1.0\n"
            signed_components = (
                "1 0.01 -0.20 0\n2 0 -0.10 0\ntot 0.01 -0.30 0\n"
                "1 0.01 0.30 0\n2 0 0.10 0\ntot 0.01 0.40 0\n"
                "1 0.01 0.40 0\n2 0 0.10 0\ntot 0.01 0.50 0\n"
            )
            spinor = gzip.compress(block.replace(table, table + signed_components).encode())
            options["source"] = write(path, spinor)
            result = run(9)
            assert result["status"] == "ok", result
            channel = result["channels"]["noncollinear"]
            assert channel["weight"] == [[0.6]]
            assert channel["projected_magnetization"] == {"mx": [[-0.2]], "my": [[0.3]], "mz": [[0.4]]}
            assert not result["spin_axes_verified"]
            options["source"] = write(path, gzip.compress(block.encode()))
            assert run(10)["status"] == "blocked"
            options["source"] = write(path, spinor)
            assert run(11)["channels"] == result["channels"]
            from test_electronic_adsorption import xml

            options.update(skill_example(
                "chem-vasp-real-compute-runbook", tool, case="procar_xml_spinor_comparison",
            )[field])
            assert "compare_xml" in schema["tools"][0]["inputSchema"]["properties"][field]["properties"]
            content = xml(["Ag", "H"], -12, 1).replace('name="efermi">0', 'name="efermi">2')
            content = content.replace('name="LSORBIT">F', 'name="LSORBIT">T').replace(
                "</parameters>", '<i name="NBANDS" type="int">1</i><v name="SAXIS">1 0 0</v></parameters>',
            ).replace('<v>0 0 0</v></varray><varray name="weights"><v>1</v>',
                      '<v>0 .5 0</v><v>0 .5 0</v></varray><varray name="weights"><v>.5</v><v>.5</v>').replace(
                "</dos>", '</dos><dos comment="kpoints_opt"><i name="efermi">1.9</i></dos>',
            )
            eigen = (
                '<eigenvalues><array><set><set comment="spin 1">'
                '<set comment="kpoint 1"><r>4 .25</r></set>'
                '<set comment="kpoint 2"><r>5 .25</r></set></set></set></array></eigenvalues>'
            )
            projected = '<projected><array><field>s</field><field>d</field><set>'
            for component, value in enumerate((0.6, -0.2, 0.3, 0.4), 1):
                projected += f'<set comment="spin{component}">'
                for kpoint in range(1, 3):
                    projected += (
                        f'<set comment="kpoint {kpoint}"><set comment="band 1">'
                        f'<r>0 {value}</r><r>0 .1</r></set></set>'
                    )
                projected += '</set>'
            projected += '</set></array></projected>'
            xml_path = tmp_path / "vasprun.xml"

            def bind(body):
                options["compare_xml"]["source"] = write(xml_path, body.encode())

            bind(content.replace("</calculation>", eigen + projected + "</calculation>"))
            comparison = run(12)["xml_comparison"]
            assert comparison["saxis_xml"] == [1, 0, 0]
            assert all(v["status"] == "matched" for v in comparison["channels"]["noncollinear"].values())
            assert comparison["cartesian_magnetization"]["values"][0][0] == pytest.approx([0.4, 0.3, 0.2])
            assert comparison["native_cartesian_magnetization"]["values"][0][0] == pytest.approx([0.4, 0.3, 0.2])
            assert comparison["native_cartesian_magnetization"]["max_vector_difference"] == 0
            assert not comparison["same_run_verified"]
            bind(content.replace("</calculation>", eigen + "</calculation>"))
            missing = run(13)
            assert missing["status"] == "partial"
            assert missing["xml_comparison"]["channels"]["noncollinear"]["mz"]["reason"] == "xml_projection_unavailable"
            assert missing["xml_comparison"]["cartesian_magnetization"]["reason"] == "xml_spinor_components_missing"
            bind(content.replace('name="efermi">2', 'name="efermi">3').replace("</calculation>", eigen + projected + "</calculation>"))
            assert run(14)["reason"] == "procar_xml_fermi_mismatch"
            duplicate_fermi = content.replace('<dos><i name="efermi">2</i>', '<dos><i name="efermi">2</i><i name="efermi">1.9</i>')
            bind(duplicate_fermi.replace("</calculation>", eigen + projected + "</calculation>"))
            assert run(15)["reason"] == "conflicting_band_fermi"
            bind(content.replace("</calculation>", eigen + projected + "</calculation>"))
            assert run(16)["xml_comparison"] == comparison
            absent_saxis = content.replace('<v name="SAXIS">1 0 0</v>', "")
            bind(absent_saxis.replace("</calculation>", eigen + projected + "</calculation>"))
            axis_missing = run(17)
            assert axis_missing["status"] == "partial"
            assert axis_missing["xml_comparison"]["cartesian_magnetization"]["reason"] == "xml_saxis_missing"
            # Some XML writers put the explicit spinor direction only in INCAR.
            def with_axis(source, xyz):
                return source.replace("<incar/>", f'<incar><v name="SAXIS">{xyz}</v></incar>')

            basis = absent_saxis.replace("</calculation>", eigen + projected + "</calculation>")
            bind(with_axis(basis, "2 0 0"))
            rotated = run(24)["xml_comparison"]
            assert rotated["saxis_xml"] == [2, 0, 0]
            assert rotated["cartesian_magnetization"] == comparison["cartesian_magnetization"]
            body = content.replace("</calculation>", eigen + projected + "</calculation>")
            bind(with_axis(body, "0 0 1"))
            assert run(25)["reason"] == "procar_xml_conflicting_saxis"
            changed_spin = body.replace("<r>0 -0.2</r>", "<r>0 -0.5</r>")
            bind(changed_spin)
            mismatch = run(18)["xml_comparison"]
            assert mismatch["native_cartesian_magnetization"]["reason"] == "native_xml_selection_mismatch"
            fixed = body.replace('name="ICHARG">2', 'name="ICHARG">11')
            bind(fixed)
            partial = run(19)
            assert partial["status"] == "partial"
            assert partial["xml_comparison"]["fermi_reference_status"] == "fixed_density_fermi_unverified"
            parent = tmp_path / "scf.xml"
            options["compare_xml"]["scf"] = write(parent, content.replace('name="efermi">2', 'name="efermi">2.2').encode())
            assert run(20)["reason"] == "procar_xml_fermi_mismatch"
            options["fermi_ev"] = 2.2
            matched = run(21)
            assert matched["status"] == "ok", matched
            assert matched["xml_comparison"]["fermi_reference_status"] == "matched_static_scf"
            assert matched["xml_comparison"]["xml_fermi_ev"] == 2
            assert matched["channels"]["noncollinear"]["energy_ev"][0][0] == pytest.approx(2.8)
            options["compare_xml"]["scf"] = write(parent, parent.read_text().replace('name="ENMAX">450', 'name="ENMAX">460').encode())
            assert run(22)["reason"] == "scf_method_mismatch"
            options["compare_xml"]["scf"] = write(parent, content.replace('name="efermi">2', 'name="efermi">2.2').encode())
            assert run(23)["channels"] == matched["channels"]
            spinor_parent = absent_saxis.replace('name="efermi">2', 'name="efermi">2.2')
            for i, xyz in enumerate(("0 0 1", "-1 0 0"), 26):
                options["compare_xml"]["scf"] = write(parent, with_axis(spinor_parent, xyz).encode())
                assert run(i)["reason"] == "scf_method_mismatch"
            options["compare_xml"]["scf"] = write(parent, with_axis(spinor_parent, "2 0 0").encode())
            assert run(28)["xml_comparison"]["fermi_reference_status"] == "matched_static_scf"
    finally:
        server.kill()
        server.wait()


def test_doscar_xml_comparison_skill_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_electronic_adsorption import xml

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="doscar_xml_comparison")
    args["workdir"] = str(tmp_path)

    def source(name, content):
        (tmp_path / name).write_text(content)
        return {"id": name, "path": name, "source_sha256": hashlib.sha256(content.encode()).hexdigest()}

    doscar = "1 1 0 0\n64 4e-10 4e-10 4e-10 1e-15\n300\nCAR\nAg\n1 -1 3 0 1\n-1 1 0\n0 1 1\n1 1 2\n"
    args["doscar"]["source"] = source("DOSCAR", doscar)
    content = xml(["Ag"], -10, 1)
    args["doscar"]["compare_xml"] = {"source": source("vasprun.xml", content)}
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        assert "compare_xml" in schema["tools"][0]["inputSchema"]["properties"]["doscar"]["properties"]

        def run(index):
            reply = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        result = run(4)
        assert result["xml_comparison"]["channels"]["scalar"]["doscar_minus_xml_states"] == pytest.approx(0)
        norm = result["normalization_check"]
        assert norm["channels"]["scalar"]["total_states"] == pytest.approx(1)
        assert norm["channels"]["scalar"]["tabulated_total_delta_states"] == pytest.approx(1)
        assert norm["channels"]["scalar"]["dos_minus_tabulated_states"] == pytest.approx(0)
        assert not result["same_run_verified"]
        args["doscar"]["source"] = source("DOSCAR", doscar.replace("3 0 1", "3 0.1 1"))
        assert run(5)["reason"] == "doscar_xml_fermi_mismatch"
        args["doscar"]["source"] = source("DOSCAR", doscar)
        assert run(6)["xml_comparison"] == result["xml_comparison"]
        options = args["doscar"]
        options["structure"] = source("CONTCAR", "Ag\n1\n4 0 0\n0 4 0\n0 0 4\nAg\n1\nDirect\n0 0 0\n")
        options["source"] = source("DOSCAR", doscar.replace("1 1 0 0", "1 1 1 0", 1) + "1 -1 3 0 1\n-1 0\n0 0\n1 0\n")
        options["projection"] = {"atoms": [1], "orbital_columns": ["s"], "orbitals": ["s"], "spin_mode": "scalar"}
        missing = run(7)
        assert missing["channels"]["scalar"]["states"] == 0
        assert missing["status"] == "partial"
        assert missing["xml_comparison"]["channels"]["scalar"]["reason"] == "xml_projection_unavailable"
        nonuniform = content.replace("<r>0 1 1</r>", "<r>0.25 1 1</r>")
        partial = (
            '<partial><array><field>energy</field><field>s</field><set><set comment="ion 1">'
            '<set comment="spin 1"><r>-1 0</r><r>0.25 0</r><r>1 0</r></set></set></set></array></partial>'
        )
        options["compare_xml"]["source"] = source("vasprun.xml", nonuniform.replace("</dos>", partial + "</dos>"))
        zero = run(8)
        assert zero["status"] == "ok", zero
        assert zero["xml_comparison"]["channels"]["scalar"] == {
            "status": "compared", "reason": None, "xml_states": 0, "doscar_states": 0, "doscar_minus_xml_states": 0,
        }
        norm = zero["normalization_check"]["channels"]["scalar"]
        assert norm["selected_states"] == 0
        assert norm["selected_fraction_of_total"] == 0
        options["window_ev"] = [-2, .5]
        uncovered = run(81)
        assert uncovered["normalization_check"]["channels"]["scalar"]["reason"] == "window_outside_grid"
        options["window_ev"] = [-.5, .5]
        options["compare_xml"]["source"] = source("vasprun.xml", content.replace('name="LSORBIT">F', 'name="LSORBIT">T'))
        assert run(9)["reason"] == "noncollinear_not_supported"
        options.pop("compare_xml")
        options["source"] = source("DOSCAR", doscar.replace("1 1 0 0", "1 1 1 0", 1) + "1 -1 3 0 1\n-1 1 1\n0 1 1\n1 1 1\n")
        options["projection"].update(orbital_columns=["d", "dxy"], orbitals=["d", "dxy"])
        assert run(10)["reason"] == "doscar_overlapping_orbital_selections"
        options["projection"]["orbitals"] = ["dxy"]
        assert run(11)["normalization_check"]["channels"]["scalar"]["selected_fraction_of_total"] == pytest.approx(1)
    finally:
        server.kill()
        server.wait()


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
    if kind == "cohp":
        dataset = load_mcp_module("servers.electronic_dataset")
        (tmp_path / "lobsterout").write_text("finished successfully\nTotal spilling: 1.3 %\n")
        source = dict(
            symbols=["Fe", "O"],
            lattice_angstrom=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
            fractional=[[0, 0.5, 0], [0, 0, 0]],
            method={"ISPIN": 1},
        )
        values, _ = dataset.bond(tmp_path, source, {"bond_label": "1"}, {"metal": [1]})
        assert values == {"cohp_at_ef.unpolarized": -1, "icohp.unpolarized": -3}
        with pytest.raises(ValueError, match=r"^integral_mismatch:unpolarized$"):
            listed = tmp_path / "ICOHPLIST.lobster"
            listed.write_text(listed.read_text().replace("0 -3", "0 -4"))
            dataset.bond(
                tmp_path, source, {"bond_label": "1", "integral_tolerance": 0.01}, {"metal": [1]}
            )
        source["method"]["ISPIN"] = 2
        with pytest.raises(ValueError, match="bond_spin"):
            dataset.bond(tmp_path, source, {"bond_label": "1"}, {"metal": [1]})


def test_magnetic_site_sign(tmp_path):
    dataset = load_mcp_module("servers.electronic_dataset")
    source = dict(
        symbols=["Fe", "O"],
        lattice_angstrom=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        fractional=[[0, 0.5, 0], [0, 0, 0]],
        method={"ISPIN": 2},
        fermi_ev=4,
    )
    path = tmp_path / "OUTCAR"
    text = (
        "Iteration 1( 1)\n E-fermi : 4.0000\n"
        "magnetization (x)\n # of ion s p d tot\n----\n"
        "1 0 0 -2 -2\n2 0 0 1 1\n---\ntot 0 0 -1 -1\n"
        "POSITION TOTAL-FORCE\n------\n0 2 0 0 0 0\n0 0 0 0 0 0\n------\n"
    )
    path.write_text(text)
    assert dataset.site_properties("moments", path, source, {}, {"metal": [1]}) == {
        "metal.moment": -2
    }
    source["fermi_ev"] = 5
    with pytest.raises(ValueError, match="fermi_mismatch"):
        dataset.moments(path, source)
    source["fermi_ev"] = 4
    path.write_text(text + "Iteration 2( 1)\n E-fermi : 4\nmagnetization (x)\n1 0 0 0 -1\n")
    with pytest.raises(ValueError, match="complete_final"):
        dataset.moments(path, source)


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

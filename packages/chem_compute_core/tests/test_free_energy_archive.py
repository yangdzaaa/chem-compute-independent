"""Map synthetic retained and directory VASP calculations to one traceable CHE path."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_project_execution_flow import project as project
from test_project_vasp_science_source import _collect

FREE = "chem_compute_project_free_energy"
LATTICE = "direct lattice vectors     reciprocal lattice vectors\n10 0 0\n0 10 0\n0 0 10\nposition of ions in fractional coordinates (direct lattice)\n"


def create(root, name, species, energy):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "INCAR").write_text("NSW = 0\nIBRION = -1\n")
    n = sum(species.values())
    (d / "POSCAR").write_text(
        "fixture\n1.0\n10 0 0\n0 10 0\n0 0 10\n"
        + " ".join(species)
        + "\n"
        + " ".join(map(str, species.values()))
        + "\nCartesian\n"
        + "".join(f"{i} 0 0\n" for i in range(n))
    )
    (d / "OUTCAR").write_text(
        LATTICE
        + "".join(f"{i / 10} 0 0\n" for i in range(n))
        + "\nIBRION = -1\nNSW = 0\nIteration 1( 1)\nEDIFF is reached\nTOTAL-FORCE (eV/Angst)\n---\n"
        + "".join(f"{i} 0 0 0 0 0\n" for i in range(n))
        + f"\nFREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = {energy - 0.02} eV\nenergy(sigma->0) = {energy}\nGeneral timing and accounting informations\n"
    )


def example(root):
    for key, formula, value in [
        ("clean", {"Pt": 2}, -100.0),
        ("H2", {"H": 2}, -10.0),
        ("one", {"Pt": 2, "H": 1}, -105.2),
        ("two", {"Pt": 2, "H": 2}, -110.6),
    ]:
        create(root, key, formula, value)
    data = skill_example("chem-electrocatalysis", FREE, case="archived-static-path")
    return dict(data, project_root=str(root))


def retain(project, monkeypatch, name, spec):
    import project_tasks

    server, args, _ = project
    root = Path(args["project_root"])
    label, remote = ("静态", "static") if name == "one" else ("频率", "frequency")
    run = root / f"03_计算/Pt2_H_{label}_01"
    run.parent.mkdir()
    (root / name).rename(run)
    args.update(
        display_name=f"Pt2_H_{label}",
        remote_name=f"Pt2_H_{remote}",
        remote_workdir=f"/scratch/project/calculations/Pt2_H_{remote}_01",
        workdir=str(run),
        scientific_spec=dict(method_profile="test", method_version="1", **spec),
    )
    project_tasks.save_task_event(
        args, action="submit_intent", result={"status": "submitted", "job_id": "123"}
    )
    raw = (run / "OUTCAR").read_bytes()
    (run / "OUTCAR").unlink()

    def transfer(values):
        dest = Path(values["local_path"])
        assert dest.name == "OUTCAR"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return {
            "status": "completed",
            "local_path": str(dest),
            "resolved_remote_path": values["remote_path"],
        }

    results = load_mcp_module("mcp_project_results")
    monkeypatch.setattr(
        results,
        "resolve_remote_transfer_source",
        lambda target, path, **kw: dict(status="completed", path=path),
    )
    monkeypatch.setattr(results, "remote_transfer_get", transfer)
    monkeypatch.setattr(
        results,
        "remote_checksum",
        lambda values: dict(
            status="completed", stdout=f"{sha256(raw).hexdigest()}  {values['path']}\n"
        ),
    )
    case = SimpleNamespace(
        arguments=args,
        server=server,
        mode="assist",
        collected_directory=run,
        payloads={"OUTCAR": raw},
    )
    _collect(case, monkeypatch)
    return run, raw


def test_archive_and_retained_sources_through_free_energy_and_editable_plot(project, monkeypatch):
    _, args, evidence = project
    import project_tasks

    root = Path(args["project_root"])
    data = example(root)
    run, raw = retain(
        project, monkeypatch, "one", data["states"][0]["vasp_static"]["scientific_spec"]
    )
    data["states"][0]["vasp_static"] = {"task_id": args["task_id"]}
    env = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(root),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(evidence),
        CHEM_COMPUTE_EXECUTION_MODE="assist",
    )
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="compute", tool=FREE, detail="full"), 3
        )
        assert "vasp_sources" in listing["tools"][0]["inputSchema"]["properties"]
        result = call_mcp_tool(process, FREE, data, 4)
        assert result["status"] == "ok", (result.get("unavailable_states"), result.get("blockers"))
        first, second = result["rows"]
        assert [first["delta_static_ev"], second["delta_static_ev"]] == pytest.approx([-0.2, -0.6])
        assert [first["delta_g_ev"], second["delta_g_ev"]] == pytest.approx([-0.09, -0.38])
        sources = first["static_sources"]
        assert sources["support"] == second["static_sources"]["support"]
        assert sources["adsorbed"]["origin"]["task_id"] == args["task_id"]
        assert sources["adsorbed"]["artifact_sha256"] == sha256(raw).hexdigest()
        assert sources["adsorbed"]["energy_kind"] == "e_0_energy"
        profile = result["che_profile"]
        assert profile["path_plot"]["series"][1]["energies_ev"] == pytest.approx([0, -0.14])
        document = profile["document"]
        origins = document["datasets"][1]["source"]["analysis_input_identity"]["H*"][
            "static_origins"
        ]
        assert [o["role"] for o in origins] == ["adsorbed", "support", "reference:H2"]
        assert (
            origins[0]["origin"]["calculation_id"]
            == project_tasks.latest_task(args)["calculation_id"]
        )
        assert origins[-1]["source_dir"] == "H2" and origins[-1]["energy_ev"] == -10
        validated = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(
                server="visualization",
                tool="visualization_scientific_plot",
                arguments=dict(operation="validate", document=document),
            ),
            40,
        )
        assert validated["result"]["figure_identity"] == profile["figure_identity"]
        for i, patch in enumerate(
            [
                {"unit": "Ha"},
                {"delta_static_ev": 0},
                {"delta_frequency_ev": None},
                {"vasp_static": {"task_id": "two"}},
                {"vasp_static": data["vasp_sources"]["supports"]["surface"]},
            ],
            5,
        ):
            invalid = deepcopy(data)
            invalid["states"][1].update(patch)
            issue = call_mcp_tool(process, FREE, invalid, i)
            assert issue["status"] == "partial" and "H2*" in issue["unavailable_states"]
            assert "document" not in issue["che_profile"]
        stale = run / "OUTCAR"
        stale.write_bytes(raw + b"\n")
        issue = call_mcp_tool(process, FREE, data, 10)
        assert issue["status"] == "partial" and "H*" in issue["unavailable_states"]
        stale.write_bytes(raw)
        assert call_mcp_tool(process, FREE, data, 11)["status"] == "ok"
        conflict = deepcopy(data)
        conflict["states"][1]["vasp_static"]["scientific_spec"]["energy_reference"] = "other"
        result = call_mcp_tool(process, FREE, conflict, 12)
        assert (
            result["status"] == "partial"
            and "energy_reference" in result["unavailable_states"]["H2*"]
        )
        create(root, "clean", {"Pt": 3}, -150.0)
        thickness = call_mcp_tool(process, FREE, data, 13)
        assert thickness["status"] == "blocked"
        assert set(thickness["unavailable_states"].values()) == {
            "vasp_static_support_or_adsorbate_composition_mismatch"
        }
        create(root, "clean", {"Pt": 2}, -100.0)
        create(root, "H2", {"H": 2}, -10.2)
        refreshed = call_mcp_tool(process, FREE, data, 14)
        assert [r["delta_static_ev"] for r in refreshed["rows"]] == pytest.approx([-0.1, -0.4])
        assert refreshed["che_profile"]["figure_identity"] != profile["figure_identity"]


def frequency(root, label, count, *, move=False, imaginary=False, partial=False):
    source_dir = root / (label + "-freq")
    source_dir.mkdir(exist_ok=True)
    (source_dir / "INCAR").write_text("IBRION = 5\nNSW = 1\nNFREE = 2\n")
    start = (root / label / "POSCAR").read_text().split("Cartesian")[0]
    coords = [i + (0.05 if move and i == 2 else 0) for i in range(2 + count)]
    flags = ["F F F"] * 2 + ["T T T"] * count
    if partial:
        flags[-1] = "T F T"
    (source_dir / "POSCAR").write_text(
        start
        + "Selective dynamics\nCartesian\n"
        + "".join(f"{x} 0 0 {flag}\n" for x, flag in zip(coords, flags, strict=True))
    )
    modes = 3 * count - int(partial)
    (source_dir / "OUTCAR").write_text(
        LATTICE
        + "".join(f"{x / 10} 0 0\n" for x in coords)
        + "\nIBRION = 5\nNSW = 1\nNFREE = 2\n"
        + "".join(f"Iteration {j + 1}( 1)\nEDIFF is reached\n" for j in range(1 + 2 * modes))
        + "TOTAL-FORCE (eV/Angst)\n---\n"
        + "".join(f"{x} 0 0 0 0 0\n" for x in coords)
        + "\nFREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = -9.9 eV\nenergy(sigma->0) = -9.8\n"
        + "".join(
            f"{j + 1} {'f/i' if imaginary and j == 0 else 'f'} = 12.09 THz 75.96 2PiTHz 403.28 cm-1 50 meV\n"
            for j in range(modes)
        )
        + "General timing and accounting informations\n"
    )


def test_local_harmonics_to_path(project, monkeypatch):
    import math

    from ase.units import kB

    _, args, evidence = project
    root = Path(args["project_root"])
    data = example(root)
    for i, label in enumerate(("one", "two"), 1):
        frequency(root, label, i)
        state = data["states"][i - 1]
        del state["delta_frequency_ev"], state["imaginary_modes"]
        state.update(
            vasp_adsorbate_harmonics={"source_dir": label + "-freq"},
            adsorbate_indices_1based=list(range(3, 3 + i)),
        )
    run, raw = retain(
        project,
        monkeypatch,
        "two-freq",
        {
            "temperature_k": 300,
            "small_imaginary_policy": "reject",
            "small_imaginary_threshold_cm1": 0,
        },
    )
    data["states"][1]["vasp_adsorbate_harmonics"] = {"task_id": args["task_id"]}
    env = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(root),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(evidence),
        CHEM_COMPUTE_EXECUTION_MODE="assist",
    )
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        result = call_mcp_tool(process, FREE, data, 3)
        assert result["status"] == "ok", (result.get("unavailable_states"), result.get("blockers"))
        retained = result["rows"][1]["adsorbate_harmonics"]
        assert retained["origin"]["task_id"] == args["task_id"]
        assert retained["artifact_sha256"] == sha256(raw).hexdigest()
        kt = 300 * kB
        per_h = 3 * (0.025 + kt * math.log1p(-math.exp(-0.05 / kt)))
        assert [x["delta_frequency_ev"] for x in result["rows"]] == pytest.approx(
            [per_h, 2 * per_h]
        )
        assert [x["delta_g_ev"] for x in result["rows"]] == pytest.approx(
            [-0.19 + per_h, -0.58 + 2 * per_h]
        )
        profile = result["che_profile"]
        assert profile["path_plot"]["series"][1]["energies_ev"] == pytest.approx([0, -0.24 + per_h])
        source_row = profile["document"]["datasets"][1]["source"]["analysis_input_identity"]["H*"]
        term = source_row["adsorbate_harmonics"]
        assert term["zero_point_energy_ev"] == pytest.approx(0.075)
        assert term["minimum_frequency_cm1"] == pytest.approx(403.28)
        assert term["correction_term"]["evidence_ref"] in source_row["evidence"]
        assert term["geometry_hash"] != term["static_geometry_hash"]
        assert term["static_geometry_hash"] == source_row["static_origins"][0]["geometry_hash"]
        for i, patch in enumerate(
            [
                dict(delta_frequency_ev=0),
                dict(adsorbate_indices_1based=[1]),
                dict(imaginary_modes=1),
                dict(vasp_adsorbate_harmonics={"source_dir": "one"}),
                dict(
                    vasp_adsorbate_harmonics={
                        "source_dir": "one-freq",
                        "scientific_spec": {"temperature_k": 301},
                    }
                ),
                dict(
                    vasp_adsorbate_harmonics={
                        "source_dir": "one-freq",
                        "scientific_spec": {"energy_reference": "other"},
                    }
                ),
                dict(delta_reference_ev=None),
            ],
            4,
        ):
            invalid = deepcopy(data)
            invalid["states"][0].update(patch)
            failed = call_mcp_tool(process, FREE, invalid, i)
            assert failed["status"] == "partial" and "H*" in failed["unavailable_states"]
            assert "document" not in failed["che_profile"]
        for i, (option, reason) in enumerate(
            [
                ("move", "geometry_mismatch"),
                ("imaginary", "imaginary_mode_rejected"),
                ("partial", "adsorbate_only_3n"),
            ],
            11,
        ):
            frequency(root, "one", 1, **{option: True})
            failed = call_mcp_tool(process, FREE, data, i)
            assert failed["status"] == "partial" and reason in failed["unavailable_states"]["H*"]
        frequency(root, "one", 1)
        assert (
            call_mcp_tool(process, FREE, data, 14)["che_profile"]["figure_identity"]
            == profile["figure_identity"]
        )
        (run / "OUTCAR").write_bytes(raw + b"\n")
        stale = call_mcp_tool(process, FREE, data, 15)
        assert stale["status"] == "partial" and "H2*" in stale["unavailable_states"]


def test_archived_che_surface_interface_not_inferred_from_profile_name(tmp_path):
    data = example(tmp_path)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    files = {name: (tmp_path / name / "INCAR").read_text() for name in ("clean", "one", "two")}

    def declare(name, text):
        (tmp_path / name / "INCAR").write_text(files[name] + text + "\n")

    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        for name, nelect in (("clean", 20), ("one", 21), ("two", 22)):
            declare(name, f"LSOL=.TRUE.; EB_K=78.4; NELECT={nelect}")
        good = call_mcp_tool(process, FREE, data, 2)
        assert good["status"] == "ok"
        assert good["che_profile"]["series"][0]["pathways"][0]["steps"][0]["delta_g_ev"] == pytest.approx(-.14)
        for n, (text, reason) in enumerate((
            ("LSOL=F", "che_surface_solvent_mismatch:LSOL"),
            ("LSOL=T; EB_K=10", "che_surface_solvent_mismatch:EB_K"),
            ("LSOL=T; EFERMI_REF=-4.5", "constant_potential_control_in_fixed_charge_che"),
        ), 3):
            declare("two", text)
            response = call_mcp_tool(process, FREE, data, n)
            assert response["unavailable_states"]["H2*"] == reason
            assert [row["state_id"] for row in response["rows"]] == ["H*"]
            step = response["che_profile"]["series"][0]["pathways"][0]["steps"][0]
            assert step["status"] == "unresolved" and step.get("delta_g_ev") is None

        declare("clean", "")
        declare("two", "LSOL=F")
        split = call_mcp_tool(process, FREE, data, 6)
        assert len(split["rows"]) == 2
        step = split["che_profile"]["series"][0]["pathways"][0]["steps"][0]
        assert step["status"] == "unresolved" and step["blockers"] == ["che_surface_solvent_mismatch:LSOL"]
        declare("two", "")
        unknown = call_mcp_tool(process, FREE, data, 7)
        assert unknown["status"] == "ok"
        assert not unknown["rows"][1]["static_sources"]["adsorbed"]["vasp_interface"]["INCAR"]

        outcar = tmp_path / "two" / "OUTCAR"
        outcar.write_text("EFERMI_REF = -4.45\n" + outcar.read_text())
        output_only = call_mcp_tool(process, FREE, data, 8)
        assert output_only["unavailable_states"]["H2*"] == "constant_potential_control_in_fixed_charge_che"


def test_archived_che_surface_settings_require_review_within_cell(tmp_path):
    data = example(tmp_path)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    original = {name: (tmp_path / name / "OUTCAR").read_text() for name in ("clean", "one", "two", "H2")}

    def output(name, mesh="3 3 1", spin=2, encut="450.0", count=3):
        header = f" generate k-points for: {mesh}\n NKPTS = {count}\n ISPIN = {spin}\n ENCUT = {encut}\n"
        (tmp_path / name / "OUTCAR").write_text(header + original[name])

    output("clean")
    output("one", count=5)
    output("two", encut="450")
    output("H2", mesh="1 1 1", spin=1, count=1)
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        good = call_mcp_tool(proc, FREE, data, 2)
        assert good["status"] == "ok"
        point = good["rows"][1]["static_sources"]["adsorbed"]
        assert point["surface_settings"]["OUTCAR"]["mesh"] == "3 3 1"
        for n, (kwargs, tag) in enumerate((
            (dict(mesh="5 5 1"), "mesh"), (dict(spin=1), "ISPIN"), (dict(encut="400"), "ENCUT"),
        ), 3):
            output("two", **kwargs)
            result = call_mcp_tool(proc, FREE, data, n)
            assert result["unavailable_states"] == {"H2*": "che_surface_settings_review_required:" + tag}
            step = result["che_profile"]["series"][0]["pathways"][0]["steps"][0]
            assert step["status"] == "unresolved" and "delta_g_ev" not in step

        (tmp_path / "clean" / "OUTCAR").write_text(original["clean"])
        split = call_mcp_tool(proc, FREE, data, 6)
        assert len(split["rows"]) == 2
        step = split["che_profile"]["series"][0]["pathways"][0]["steps"][0]
        assert step["blockers"] == ["che_surface_settings_review_required:ENCUT"]
        (tmp_path / "two" / "OUTCAR").write_text(" NKPTS = 1\n" + original["two"])
        unknown = call_mcp_tool(proc, FREE, data, 7)
        assert unknown["status"] == "ok"
        assert not unknown["rows"][1]["static_sources"]["adsorbed"]["surface_settings"]["OUTCAR"]


def test_archived_che_surface_review_bound_static_preview(tmp_path):
    data = example(tmp_path)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    for label in ("clean", "one", "two"):
        d = tmp_path / label
        tags = "ENCUT=450\nISPIN=2\nISMEAR=0\nSIGMA=0.05\nGGA=PE\nLSOL=T\nEB_K="
        tags += ("5.4" if label == "two" else "78.4") + "\n"
        for filename in ("INCAR", "OUTCAR"):
            f = d / filename
            prefix = "generate k-points for: 3 3 1\n" if filename == "OUTCAR" else ""
            f.write_text(prefix + tags + f.read_text())

    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        original = call_mcp_tool(proc, FREE, data, 2)
        assert "surface_review" not in original
        table = data["vasp_sources"]
        table["surface_review"] = {}
        read = call_mcp_tool(proc, FREE, data, 3)
        assert read["unavailable_states"] == original["unavailable_states"]
        state = read["surface_review"]["states"]["H2*"]
        assert state["status"] == "review_only" and "preview_arguments" not in state
        assert state["outcar_sha256"] == sha256((tmp_path / "two/OUTCAR").read_bytes()).hexdigest()
        table["surface_review"] = dict(
            periodic_boundary_flags=[True, True, False], shift=[0, 0, 0], kpoints_strategy="gamma", kpoints=[3, 3, 1],
            incar_overrides=dict(GGA="PE", ENCUT=450, ISPIN=2, ISMEAR=0, SIGMA=.05, LSOL=".TRUE.", EB_K=78.4),
        )
        missing = call_mcp_tool(proc, FREE, data, 4)["surface_review"]["states"]["H2*"]
        assert "preview_arguments" not in missing
        assert {"MAGMOM", "explicit_neutral_target_required"} <= set(missing["needs_review"])
        table["surface_review"].update(neutral=True, state_magmom={"H2*": "1 1 0 0"})
        planned = call_mcp_tool(proc, FREE, data, 5)
        assert planned["unavailable_states"] == original["unavailable_states"]
        review = planned["surface_review"]
        assert list(review["supports"]) == ["surface"]
        assert review["supports"]["surface"]["status"] == review["states"]["H*"]["status"] == "reuse_candidate"
        redo = review["states"]["H2*"]
        assert redo["differences"] == {"EB_K": {"target": 78.4, "archive": "5.4"}}
        args = redo["preview_arguments"]
        assert args["expected_structure_sha256"] == redo["poscar_sha256"]
        call = dict(server="vasp", tool="vasp_input_bundle_compile", execution_mode="assist", arguments=args)
        preview = call_mcp_tool(proc, "chem_compute_call_tool", call, 6)["result"]
        assert preview["status"] == "preview" and not preview["local_potcar_read"]
        assert preview["structure_identity"]["planned_sha256"] == redo["poscar_sha256"]
        assert "MAGMOM = 1 1 0 0" in preview["files"]["INCAR"]["content"]
        assert not Path(args["workdir"]).exists()
        p = tmp_path / "two/POSCAR"
        p.write_text("changed " + p.read_text())
        changed = call_mcp_tool(proc, "chem_compute_call_tool", call, 7)["result"]
        assert changed["status"] == "BLOCK" and not Path(args["workdir"]).exists()


def test_archive_replay_checks_plot_origins_by_role_without_refreshing_changed_sources(tmp_path):
    data = example(tmp_path)
    data["vasp_sources"]["surface_review"] = {}
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        old = call_mcp_tool(proc, FREE, data, 2)["che_profile"]
        plotted = old["document"]["datasets"][1]["source"]["analysis_input_identity"]
        replay = deepcopy(data)
        for row in replay["states"]:
            row["expected_static_origins"] = list(reversed(plotted[row["state_id"]]["static_origins"]))
        checked = call_mcp_tool(proc, FREE, replay, 3)
        assert checked["che_profile"]["figure_identity"] == old["figure_identity"]
        for n, issue in enumerate(("missing", "duplicate", "state", "geometry", "origin"), 4):
            invalid = deepcopy(replay)
            state = invalid["states"][1]
            pins = state["expected_static_origins"]
            if issue == "missing":
                pins.pop(0)
            elif issue == "duplicate":
                pins.append(pins[0])
            elif issue == "state":
                del state["expected_static_origins"]
            elif issue == "geometry":
                pins[-1]["geometry_hash"] = "a" * 64
            else:
                pins[-1]["origin"] = {"task_id": "other"}
            result = call_mcp_tool(proc, FREE, invalid, n)
            assert result["status"] == "partial" and list(result["unavailable_states"]) == ["H2*"]
            assert "document" not in result["che_profile"]
            assert result["surface_review"]["states"]["H2*"]["status"] == "not_assessed"

        create(tmp_path, "H2", {"H": 2}, -11.0)
        stale = call_mcp_tool(proc, FREE, replay, 9)
        assert stale["status"] == "blocked" and "che_profile" not in stale
        assert stale["unavailable_states"] == dict.fromkeys(
            ["H*", "H2*"], "static_origin_changed:reference:H2:artifact_sha256"
        )
        fresh = call_mcp_tool(proc, FREE, data, 10)
        assert fresh["che_profile"]["figure_identity"] != old["figure_identity"]
        assert [r["delta_static_ev"] for r in fresh["rows"]] == pytest.approx([.3, .4])

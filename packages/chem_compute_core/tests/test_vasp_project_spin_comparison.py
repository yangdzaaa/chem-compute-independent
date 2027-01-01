"""Remote POTCAR evidence requires a current, independently retained collection."""

import hashlib
import json
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module

OUTPUTS = ("OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml")


def _identity(path):
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def record_spin_run(project, path, task, job, potential, *, omit=None, stale=False,
                    terminal=True, mismatched_plan=False, conflicting_output=False, partial=False):
    load_chem_mcp_server()
    import project_tasks

    args = dict(project_root=str(project), task_id=task, engine="vasp", backend="remote",
                task_family="static", execution_mode="assist", target="cluster.fixture",
                remote_root="/validation", remote_workdir="/validation/" + task, workdir=str(path))
    inputs = {name: _identity(path / name) for name in ("INCAR", "KPOINTS", "POSCAR")}
    inputs["POTCAR"] = potential
    hashes = {name: x["sha256"] for name, x in inputs.items() if name != omit}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode())
    plan = dict(target=args["target"], workdir=args["remote_workdir"], local_bundle_dir=str(path),
                local_hashes=hashes, input_sha256=digest.hexdigest())
    if stale:
        plan["source_input_observations"] = {"original/POSCAR": {}}
    if mismatched_plan:
        plan["input_sha256"] = "0" * 64
    project_tasks.save_task_event(args, action="prepare", result={
        "status": "planned", "preparation_plan": plan, "input_identity": inputs,
        "prepare_stages": {"readback_verified": True, "local_bundle_dir": str(path)},
    })
    project_tasks.save_task_event(args, action="submit", result={"status": "submitted", "job_id": job})
    artifacts = []
    for name in OUTPUTS:
        if name == omit:
            continue
        item = _identity(path / name)
        artifacts.append(dict(name=name, local_path=str(path / name), local_sha256=item["sha256"],
                              remote_sha256=item["sha256"], size=item["bytes"]))
    identity = {a["name"]: _identity(path / a["name"]) for a in artifacts}
    if conflicting_output:
        identity["OUTCAR"]["sha256"] = "a" * 64
    project_tasks.save_task_event(args, action="collect", result={
        "status": "completed", "scheduler_terminal_confirmed": terminal,
        "output_origin": "collected", "output_identity": identity, "collection_status": "completed",
        "vasp_collection": dict(collection_status="completed", expected=[a["name"] for a in artifacts],
                                artifacts=artifacts, missing=[], hash_verification="sha256",
                                local_dir=str(path), remote_workdir=args["remote_workdir"]),
    })
    if partial:
        project_tasks.save_task_event(args, action="collect", result={
            "status": "blocked", "collection_status": "partial", "output_origin": "collected",
            "output_identity": {"OUTCAR": identity["OUTCAR"]},
        })
    record = project_tasks.latest_task(args)
    assert record["retained_vasp_collection"]["calculation_id"] == record["calculation_id"]
    return dict(task_id=task, calculation_id=record["calculation_id"], job_id=job,
                input_revision=record["input_revision"])


def _static(path, sign):
    path.mkdir()
    for name in ("POSCAR", "CONTCAR"):
        (path / name).write_text("Fe\n1\n10 0 0\n0 10 0\n0 0 10\nFe\n2\nCartesian\n0 0 0\n1 0 0\n")
    (path / "INCAR").write_text(
        f"NSW=0\nIBRION=-1\nISPIN=2\nMAGMOM={sign} {-sign}\nISTART=0\nICHARG=2\n"
    )
    (path / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
    (path / "OUTCAR").write_text(
        " ISPIN = 2\ngenerate k-points for: 1 1 1\n"
        "k-points in reciprocal lattice and weights:\n0 0 0 1\n\n"
        "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        f"number of electron 2 magnetization 0\nmagnetization (x)\n 1 {sign}\n 2 {-sign}\n"
        "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 .8 0 0\n1 0 0 .04 0 0\n\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = -11.0 eV\n"
        "energy(sigma->0) = -10.5\nreached required accuracy\nGeneral timing and accounting informations\n"
    )
    (path / "OSZICAR").write_text(" 1 F= -11 E0= -10.5\n")
    (path / "vasprun.xml").write_text(
        '<modeling><generator><i name="version">5.4.4</i></generator>'
        f'<parameters><v name="MAGMOM">{sign} {-sign}</v><i name="NSW">0</i>'
        '<i name="ISTART">0</i><i name="ICHARG">2</i><i name="IBRION">-1</i></parameters><calculation>'
        '<energy><i name="e_fr_energy">-11</i><i name="e_wo_entrp">-10.1</i>'
        '<i name="e_0_energy">-10.5</i></energy></calculation></modeling>'
    )


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    project = tmp_path.resolve() / "project"
    project.mkdir()
    (tmp_path / "evidence").mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    monkeypatch.setenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", "")
    monkeypatch.delenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", raising=False)
    a, b = project / "up", project / "down"
    _static(a, 1)
    _static(b, -1)
    potential = dict(sha256=hashlib.sha256(b"mock").hexdigest(), bytes=4)

    def request(*, edit=None, **options):
        if edit:
            edit(a, b)
        tasks = [record_spin_run(project, a, "first", "123", potential),
                 record_spin_run(project, b, "second", "124", options.pop("other", potential), **options)]
        return dict(workdir=str(a), spin_comparison=dict(
            other_workdirs=[str(b)], fragment_indices_1based=[1, 2], near_degeneracy_ev=0.002,
            project_binding=dict(project_root=str(project), tasks=tasks),
        ))
    return request


def compare(args):
    return load_mcp_module("servers.vasp_charge_post").vasp_soc_magnetism_check(args)


def blocked(args):
    result = compare(args)
    assert result["status"] == "not_evaluated" and result["blockers"]
    assert all(r["delta_energy_ev"] is None and r["near_degenerate"] is None for r in result["runs"])
    return result


def test_bound_remote_spin_keeps_both_local_solutions(fixture):
    args = fixture()
    result = compare(args)
    assert result["status"] == "compared", result.get("blockers")
    assert result["wavefunction_stability"] == "not_evaluated"
    assert result["sites_in_run_order"]["1"]["final_projected_mu_b"] == [1, -1]
    assert result["sites_in_run_order"]["2"]["seed_mu_b"] == [-1, 1]
    for row in result["runs"]:
        assert row["near_degenerate"] and row["cell_moment_mu_b"] == 0
        assert row["potential_source"] == "retained_remote_preparation"
        assert row["project_task"]["input_revision"] == 1
    args["spin_comparison"].pop("project_binding")
    assert "input_identity_incomplete" in blocked(args)["blockers"]
    for path in (args["workdir"], *args["spin_comparison"]["other_workdirs"]):
        (Path(path) / "POTCAR").write_bytes(b"mock")
    assert compare(args)["status"] == "compared"


@pytest.mark.parametrize("name", ["INCAR", "KPOINTS", "POSCAR", *OUTPUTS])
def test_changed_then_restored_inputs_and_collection(fixture, name):
    args = fixture()
    path = Path(args["workdir"]) / name
    data = path.read_bytes()
    path.write_bytes(data[:-1] + b" ")
    blocked(args)
    path.write_bytes(data)
    assert compare(args)["status"] == "compared"
    path.unlink()
    blocked(args)
    copy = path.with_suffix(".copy")
    copy.write_bytes(data)
    path.symlink_to(copy)
    blocked(args)


@pytest.mark.parametrize("options, reason", [
    ({"omit": "POTCAR"}, "project_spin_preparation_incomplete"),
    ({"omit": "vasprun.xml"}, "project_spin_collection_incomplete"),
    ({"omit": "OUTCAR"}, "project_spin_collection_incomplete"),
    ({"stale": True}, "project_spin_preparation_stale"),
    ({"mismatched_plan": True}, "project_spin_preparation_incomplete"),
    ({"terminal": False}, "project_spin_task_mismatch"),
    ({"conflicting_output": True}, "project_spin_output_version_mismatch"),
    ({"partial": True}, "project_spin_output_version_mismatch"),
])
def test_incomplete_preparation_or_collection_cannot_rank(fixture, options, reason):
    assert reason in blocked(fixture(**options))["blockers"]


def test_distinct_authoritative_potentials_not_a_seed_control(fixture):
    args = fixture(other=dict(sha256="a" * 64, bytes=4))
    assert "input_sha256.POTCAR" in blocked(args)["differences_in_run_order"]


def test_local_potential_cannot_override_verified_remote(fixture):
    args = fixture()
    file = Path(args["workdir"]) / "POTCAR"
    file.write_bytes(b"edit")
    assert blocked(args)["runs"][0]["reason"] == "project_spin_input_mismatch"
    file.write_bytes(b"mock")
    result = compare(args)
    assert result["status"] == "compared"
    assert result["runs"][0]["potential_source"] == "verified_local_file"
    file.unlink()
    file.symlink_to(file.with_suffix(".missing"))
    blocked(args)


def test_task_binding_not_an_unverified_hash_or_directory(fixture):
    from copy import deepcopy

    args = fixture()
    spin = args["spin_comparison"]
    original = spin["project_binding"]
    tasks = original["tasks"]
    for directory in [args["workdir"], *spin["other_workdirs"]]:
        (Path(directory) / "POTCAR").write_bytes(b"mock")
    for invalid in (
        None, {}, {**original, "POTCAR": "a" * 64},
        {**original, "tasks": tasks[::-1]}, {**original, "tasks": tasks[:1]},
        {**original, "tasks": [tasks[0], tasks[0]]},
        {**original, "project_root": str(Path(args["workdir"]).parent.parent)},
    ):
        spin["project_binding"] = invalid
        blocked(args)
    for key, value in (("job_id", "999"), ("calculation_id", tasks[1]["calculation_id"]),
                       ("task_id", "absent"), ("input_revision", 2), ("potcar_sha256", "f" * 64)):
        spin["project_binding"] = deepcopy(original)
        spin["project_binding"]["tasks"][0][key] = value
        blocked(args)
    spin["project_binding"] = original
    link = Path(args["workdir"]).parent / "alias"
    link.symlink_to(args["workdir"], target_is_directory=True)
    blocked({**args, "workdir": str(link)})


@pytest.mark.parametrize("different_dispersion", [False, True])
def test_project_seeds_live_schema_and_project_readback(fixture, tmp_path, different_dispersion):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import Draft202012Validator

    def dispersion(a, b):
        for directory, value in ((a, 0), (b, 12 if different_dispersion else 0)):
            xml = directory / "vasprun.xml"
            xml.write_text(xml.read_text().replace("<parameters>", f'<parameters><i name="IVDW">{value}</i>'))

    args = fixture(edit=dispersion)
    tool = "vasp_soc_magnetism_check"
    request = skill_example("chem-vasp-real-compute-runbook", tool, case="project_seeds")
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_AUTHORITY_DB": str(tmp_path / "external.sqlite3"),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path.resolve() / "project"),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
    }) as server:
        initialize_mcp(server)
        catalog = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "vasp", "tool": tool, "detail": "full",
        }, 3)
        schema = Draft202012Validator(catalog["tools"][0]["inputSchema"])
        schema.validate(request["arguments"])
        request["arguments"].update(args)
        schema.validate(args)
        result = call_mcp_tool(server, "chem_compute_call_tool", request, 4)["result"]
        if different_dispersion:
            assert result["status"] == "not_evaluated"
            assert result["differences_in_run_order"]["executed_method.IVDW"] == ["0", "12"]
            for row in result["runs"]:
                assert row["near_degenerate"] is row["delta_energy_ev"] is None
                assert row["scf_status"] == "converged" and row["opposite_site_signs"]
            return
        assert result["status"] == "compared"
        assert result["sites_in_run_order"]["1"]["final_projected_mu_b"] == [1, -1]
        assert [r["printed_projection_group"] for r in result["runs"]] == [1, 2]
        for row in result["runs"]:
            assert row["state_change"] == "retained" and row["opposite_site_signs"]
            assert row["scf_status"] == "converged" and row["seed_evidence"] == "parameters_matched"
        task = args["spin_comparison"]["project_binding"]["tasks"][0]
        task["job_id"] = "321"
        refused = call_mcp_tool(server, "chem_compute_call_tool", request, 5)["result"]
        assert refused["status"] == "not_evaluated" and not refused["runs"]
        task["potcar_sha256"] = "b" * 64
        assert not schema.is_valid(args)
        local = skill_example("chem-vasp-real-compute-runbook", tool, case="paired_seeds")
        local["arguments"]["workdir"] = args["workdir"]
        local["arguments"]["spin_comparison"]["other_workdirs"] = [args["workdir"]]
        schema.validate(local["arguments"])
        duplicate = call_mcp_tool(server, "chem_compute_call_tool", local, 6)
        assert duplicate["call_status"] == "ok" and duplicate["result_status"] == "blocked"
        assert duplicate["result"]["blockers"] == ["duplicate_spin_directory"]



@pytest.mark.parametrize("change", ["task", "file"])
def test_evidence_must_stay_bound_through_parsing(fixture, monkeypatch, change):
    args = fixture()
    binding = args["spin_comparison"]["project_binding"]
    module = load_mcp_module("servers.vasp_spin_binding")
    original = module._compare_spin_seeds

    def changed(*a, **kw):
        result = original(*a, **kw)
        assert result["status"] == "compared"
        if change == "task":
            import project_tasks

            project_tasks.save_task_event(
                {"project_root": binding["project_root"], "task_id": "second"},
                action="status", result={"status": "completed"},
            )
        else:
            (Path(args["workdir"]) / "INCAR").write_text("ISPIN=1")
        return result

    monkeypatch.setattr(module, "_compare_spin_seeds", changed)
    assert "project_spin_evidence_changed" in blocked(args)["blockers"]


@pytest.mark.parametrize("case", ["seed", "mesh", "xml", "echo", "restart", "same_output", "energy"])
def test_verified_bytes_do_not_replace_scientific_evidence(fixture, case):
    def edit(a, b):
        def replace(path, old, new):
            data = path.read_text()
            assert old in data
            path.write_text(data.replace(old, new))

        if case == "same_output":
            (b / "OUTCAR").write_bytes((a / "OUTCAR").read_bytes())
        elif case == "seed":
            (b / "vasprun.xml").write_bytes((a / "vasprun.xml").read_bytes())
        elif case == "xml":
            replace(b / "vasprun.xml", "</modeling>", "")
        elif case == "energy":
            replace(b / "vasprun.xml", '<i name="e_0_energy">-10.5</i>', "")
        elif case == "mesh":
            replace(b / "OUTCAR", "generate k-points for: 1 1 1", "")
        elif case == "restart":
            for path in (a, b):
                replace(path / "INCAR", "ISTART=0", "ISTART=1")
                replace(path / "vasprun.xml", 'name="ISTART">0', 'name="ISTART">1')
        elif case == "echo":
            replace(b / "vasprun.xml", '<v name="MAGMOM">-1 1</v>', "")

    result = blocked(fixture(edit=edit))
    if case == "same_output":
        assert "project_spin_duplicate_run" in result["blockers"]
    else:
        assert len(result["runs"]) == 2
        assert result["runs"][1]["energy_sigma0_ev"] == -10.5

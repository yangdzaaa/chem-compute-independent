"""Qualified local image to native selective finite differences and mode signature."""

import hashlib
from itertools import count
from pathlib import Path

from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint

from .test_neb_barrier_qualification import _input_evidence, _observation, _request


def _request_for_band(band, flags, *, support="F F F"):
    (band / "01").mkdir(parents=True, exist_ok=True)
    (band / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
    (band / "POTCAR").write_text("TITEL = PAW_PBE H 2005\nVRHFIN = H: s1\nEnd of Dataset\n")
    incar = band / "INCAR"
    incar.write_text(
        "ISIF=2\nIMAGES=1\nSPRING=-5\nLCLIMB=.TRUE.\nIBRION=3\nIOPT=3\nEDIFFG=-0.03\nPOTIM=0\nENCUT=500\nEDIFF=1E-7\nLCHARG=F\nLWAVE=F\n"
    )
    obs = _observation()
    images = []
    for row, x in zip(obs.images, [0, 0.2, 0.4], strict=True):
        text = f"H2\n1\n10 1 0\n0 10 0\n0 0 10\nH\n2\nSelective dynamics\nCartesian\n{x} 0 0 {flags}\n5 5 5 {support}\n"
        if row.role == "internal":
            (band / "01/CONTCAR").write_text(text)
        fp = parse_neb_structure_fingerprint(text, source_file=row.structure.source_file)
        images.append(row.model_copy(update={"structure": fp}))
    inp = _input_evidence()
    values = inp.model_dump(exclude={"evidence_id", "content_sha256", "incar_sha256"})
    evidence = inp.issue(incar_sha256=hashlib.sha256(incar.read_bytes()).hexdigest(), **values)
    return _request(
        observation=obs.model_copy(update={"images": tuple(images)}), input_evidence=evidence
    ).model_dump(mode="json")


def test_transition_hessian_round_trip(tmp_path, monkeypatch):
    from pymatgen.io.vasp.inputs import Incar, Poscar

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    root = tmp_path / "project"
    band = root / "03_计算/band"
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    ids = count(2)
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)

        def call(payload):
            reply = call_mcp_tool(proc, "chem_compute_call_tool", payload, next(ids))
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        def stage(flags):
            payload = skill_example(
                "chem-vasp-real-compute-runbook",
                "vasp_neb_qualify_barrier",
                case="transition_hessian",
                reference="vasp-mcp-workflows.md",
            )
            payload["arguments"]["prepare_ts_frequency"]["neb_workdir"] = str(band)
            payload["arguments"]["request"] = _request_for_band(band, flags)
            return call(payload)["ts_frequency_input"]

        dest = band / "transition-fd"
        assert stage("F F F")["reason"] == "no_active_displacements"
        assert stage("T F F")["reason"] == "cartesian_hessian_differs_from_relaxation_subspace"
        assert not dest.exists()
        result = stage("T T T")
        assert result["status"] == "inputs_prepared" and not result["saddle_verified"]
        assert not result["submission_performed"] and "VRHFIN" not in str(result)
        assert (dest / "POSCAR").read_bytes() == (band / "01/CONTCAR").read_bytes()
        poscar = Poscar.from_file(dest / "POSCAR", check_for_potcar=False)
        assert [list(row) for row in poscar.selective_dynamics] == [[True] * 3, [False] * 3]
        incar = Incar.from_file(dest / "INCAR")
        assert (incar["IBRION"], incar["NSW"], incar["POTIM"], incar["ENCUT"]) == (5, 1, 0.015, 500)
        assert not set(incar) & {"LCLIMB", "IMAGES", "SPRING", "IOPT", "EDIFFG"}
        recipe = result["project_prepare_arguments"]

        def preview(name, **changes):
            args = dict(recipe, project_root=str(root), task_id=name, **changes)
            return call_mcp_tool(proc, "chem_compute_project_prepare", args, next(ids))

        native = preview("ts-fd")
        assert native["status"] == "planned", native.get("blockers")
        assert (
            native["prepared_task_family"] == "ts_frequency"
            and native["expected_frequency_modes"] == 3
        )
        assert native["parent_geometry"]["sha256"] == result["source_contcar_sha256"]
        assert not native["execute_requested"]
        assert preview("auto", scientific_spec={})["expected_frequency_modes"] == 3
        wrong = preview("wrong", scientific_spec={"expected_frequency_modes": 2})
        assert "frequency_expected_mode_count_inconsistent_with_structure" in wrong["blockers"]
        outcar = dest / "OUTCAR"
        text = (
            "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            "1 f/i = 2 THz 66.7 cm-1 8.3 meV\n2 f = 3 THz 100 cm-1 12.4 meV\n"
            "3 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
        )
        query = result["frequency_readback"]
        (dest / "band.yaml").write_text("frequency: 1.0\n")
        outcar.write_text(text)
        report = call(query)
        mode = report["state_mode_review"]
        assert report["frequency_source"] == "band.yaml"
        assert mode["status"] == "counts_match" and mode["imaginary_modes_cm1"] == [-66.7]
        assert not mode["mode_direction_verified"] and not mode["saddle_verified"]
        for bad, reason in [
            (text.replace("f/i", "f"), "unexpected_imaginary_mode_count"),
            (text.replace("2 f =", "2 f/i ="), "unexpected_imaginary_mode_count"),
            (text.replace("3 f = 3 THz 100 cm-1 12.4 meV\n", ""), "frequency_mode_count_mismatch"),
            (text.split("General timing")[0], "frequency_outcar_incomplete_changed_or_unconverged"),
        ]:
            outcar.write_text(bad)
            read = call(query)
            assert read["status"] == "partial" and reason in read["state_mode_review"]["blockers"]


def test_selective_hessian_mode_count_and_parent_subspace(tmp_path):
    from chem_compute_vasp.project_engine import VaspProjectEngine

    engine = VaspProjectEngine(None)
    _request_for_band(tmp_path, "T F F")
    poscar = (tmp_path / "01/CONTCAR").read_bytes()
    files = {name: (tmp_path / name).read_bytes() for name in ("KPOINTS", "POTCAR")}
    args = dict(
        task_id="test",
        task_family="ts_frequency",
        workdir=str(tmp_path),
        remote_workdir="/scratch/test",
        resources=dict(nodes=1, ntasks=2, mem="2G", partition="cpu", walltime="00:05:00"),
    )

    def check(text, method=5, **spec):
        incar = f"NSW=1\nIBRION={method}\nNFREE=2\nPOTIM=0.015\n".encode()
        return engine.check(dict(files, POSCAR=text, INCAR=incar), dict(args, scientific_spec=spec))

    standalone = check(poscar)
    assert standalone["expected_frequency_modes"] == 1
    issue = "cartesian_hessian_differs_from_relaxation_subspace"
    assert issue in standalone["warnings"] and not standalone["blockers"]
    parent = dict(sha256=hashlib.sha256(poscar).hexdigest(), bytes=len(poscar))
    assert issue in check(poscar, vasp_parent_geometry=parent)["blockers"]
    compatible = poscar.replace(b"T F F", b"T T F")
    assert check(compatible)["expected_frequency_modes"] == 2
    assert "selective_displacements_require_ibrion5" in check(compatible, 6)["blockers"]
    assert "no_active_displacements" in check(poscar.replace(b"T F F", b"F F F"))["blockers"]


def test_policy_materialized_before_counting_selected_transition_modes(tmp_path, monkeypatch):
    from importlib import import_module

    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server
    from pymatgen.io.vasp.inputs import Poscar

    from .test_neb_endpoint_binding import _call

    load_chem_mcp_server()
    compiler = import_module("servers.vasp_input_compiler")
    band = tmp_path / "band"
    source = band / "01/CONTCAR"
    support = dict(name="support", role="support", indices=[1], constraint="fixed")
    active = dict(name="mobile", role="active_site", indices=[0], constraint="mobile")
    settings = dict(neb_workdir=str(band), potim_angstrom=.015)

    def stage(name, request, *groups):
        options = dict(settings, output_directory=name, selective_dynamics_policy={"groups": list(groups)})
        return _call(dict(request=request, prepare_ts_frequency=options), "vasp_neb_qualify_barrier")["ts_frequency_input"]

    def unexpected(**kwargs):
        raise AssertionError("unchanged or fully frozen masks do not need an external tool")

    monkeypatch.setattr(compiler, "run_local_vaspkit", unexpected)
    req = _request_for_band(band, "T T F")
    inherited = stage("keep", req, support, active)
    assert inherited["selective_dynamics_policy"]["generation_source"] == "inherited_constraints"
    assert (band / "keep/POSCAR").read_bytes() == source.read_bytes()
    assert inherited["displacement_review"]["requested_components"] == 2
    frozen = stage("frozen", req, support, dict(active, constraint="fixed"))
    assert frozen["reason"] == "no_active_displacements" and not (band / "frozen").exists()

    req = _request_for_band(band, "T T F", support="T T T")
    original = source.read_text()
    behavior = "missing"

    def task402(*, workdir, stdin_text, expected_outputs, **kwargs):
        folder = Path(workdir)
        assert folder != source.parent and (folder / "POSCAR").read_text() == original
        assert stdin_text.splitlines() == ["04", "402", "1", "1", "2", "all"]
        if behavior == "missing":
            return dict(status="blocked", blockers=["vaspkit_missing"])
        content = original if behavior == "ignored" else original.replace("5 5 5 T T T", "5 5 5 F F F")
        (folder / expected_outputs[0]).write_text(content)
        return dict(status="completed", version="1.5.0")

    monkeypatch.setattr(compiler, "run_local_vaspkit", task402)
    assert stage("fd", req, support, active)["reason"] == "vaspkit_missing"
    behavior = "ignored"
    assert stage("fd", req, support, active)["reason"] == "vaspkit_constraint_mask_mismatch"
    assert not (band / "fd").exists()
    behavior = "apply"
    child = stage("fd", req, support, active)
    assert source.read_text() == original
    assert child["selective_dynamics_policy"]["fixed_indices_0based"] == [1]
    assert child["selective_dynamics_policy"]["generation_source"] == "vaspkit_402_verified"
    assert child["project_prepare_arguments"]["scientific_spec"]["expected_frequency_modes"] == 2
    poscar = Poscar.from_file(band / "fd/POSCAR", check_for_potcar=False)
    assert [list(row) for row in poscar.selective_dynamics] == [[True, True, False], [False] * 3]
    query = child["frequency_readback"]
    text = ("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            "1 f/i = 2 THz 66.7 cm-1 8.3 meV\n2 f = 3 THz 100 cm-1 12.4 meV\n"
            "General timing and accounting informations\n")
    (band / "fd/OUTCAR").write_text(text)
    state = _call(query["arguments"], query["tool"])["state_mode_review"]
    assert state["status"] == "counts_match" and state["imaginary_modes_cm1"] == [-66.7]
    (band / "fd/OUTCAR").write_text(text.replace("2 f = 3 THz 100 cm-1 12.4 meV\n", ""))
    state = _call(query["arguments"], query["tool"])["state_mode_review"]
    assert "frequency_expected_modes_do_not_match_active_dof" in state["blockers"]

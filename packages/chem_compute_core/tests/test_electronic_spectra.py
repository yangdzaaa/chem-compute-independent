import pytest
from _mcp_router_helpers import load_mcp_module


def test_band_evidence():
    from chem_compute_vasp.electronic_bands import edges

    k = [[0, 0, 0], [0.5, 0, 0]]
    a = [[[-1, 1], [2, 0]], [[-2, 1], [1, 0]]]
    result = edges(a, k, 0)
    assert result["type"] == "indirect" and result["gap_ev"] == 2
    assert result["minimum_direct_ev"] == 3
    assert edges(a, [[0, 0, 0], [1, 0, 0]], 0)["type"] == "direct"
    a[1][0][1] = 0.6
    assert edges(a, k, 0)["gap_ev"] is None
    a[1][0] = [0.3, 0]
    assert edges(a, k, 0)["type"] == "metal"
    assert edges(a, k, None)["type"] == "unknown"


def test_followup_preserves_spin_and_path():
    from types import SimpleNamespace

    from chem_compute_vasp.electronic_bands import preview
    from pymatgen.core import Lattice, Structure

    run = SimpleNamespace(
        incar={"ISPIN": 2, "LSORBIT": True, "EDIFFG": -0.02},
        parameters={"NSW": 0, "ICHARG": 2},
        converged_ionic=True,
        converged_electronic=True,
        final_structure=Structure(Lattice.cubic(3), ["Fe"], [[0, 0, 0]]),
    )
    path = "line\n10\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"
    result = preview(run, dict(target="bands", kpath=path))
    assert "LSORBIT = True" in result["inputs"]["INCAR"]
    assert "ICHARG = 11" in result["inputs"]["INCAR"]
    assert "EDIFFG" not in result["inputs"]["INCAR"]
    run.converged_electronic = False
    assert preview(run, dict(target="dos", mesh=[4, 4, 1], nedos=500))["inputs"] is None


def test_preparation_bridge(tmp_path):
    from types import SimpleNamespace

    from chem_compute_vasp.electronic_bands import preview
    from pymatgen.core import Lattice, Structure

    prepare_followup = load_mcp_module("servers.electronic_post").prepare_followup

    run = SimpleNamespace(
        incar={"ISPIN": 1, "ENCUT": 450, "ISMEAR": 0},
        parameters={"NSW": 0, "ICHARG": 2, "ISPIN": 1, "ENMAX": 450, "NELECT": 1},
        converged_ionic=True,
        converged_electronic=True,
        final_structure=Structure(Lattice.cubic(3), ["H"], [[0, 0, 0]]),
    )
    path = "line\n10\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"
    request = dict(target="bands", kpath=path, directory="new")
    record = {"next": request, "preview": preview(run, request)}
    assert "matching_chgcar_missing" in prepare_followup(tmp_path, record)["blockers"]
    import hashlib

    charge = tmp_path / "CHGCAR"
    charge.write_text("H\n1\n3 0 0\n0 3 0\n0 0 3\nH\n1\nDirect\n0 0 0\n\n1 1 2\n1 1\n")
    request["charge"] = {
        "path": "CHGCAR",
        "source_sha256": hashlib.sha256(charge.read_bytes()).hexdigest(),
    }
    ready = prepare_followup(tmp_path, record)
    assert ready["compiler_status"] == "preview", ready
    assert ready["kpoints_verified"] and not ready["blockers"]
    assert ready["arguments"]["write"] is False
    assert not (tmp_path / "new").exists()
    (tmp_path / "new").mkdir()
    assert "destination_exists" in prepare_followup(tmp_path, record)["blockers"]


def test_source_mcp_prepares_and_reuses_followups(tmp_path):
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from pymatgen.io.vasp.inputs import Incar, Kpoints
    from test_electronic_adsorption import xml

    def source(name, content):
        path = tmp_path / name
        path.write_text(content)
        return {
            "id": name,
            "path": name,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    parent = source("parent.xml", xml(["H"], -2, 1))
    potential = source("POTCAR", "TITEL = PAW_PBE H 2005\nVRHFIN = H: s1\nEnd of Dataset\n")
    charge = source("CHGCAR", "H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n1\nDirect\n0 0 0\n\n1 1 2\n1 1\n")
    charge.pop("id")
    band_path = "line\n10\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"
    calculations = tmp_path / "03_计算"
    items = [
        dict(
            parent,
            id="scf",
            next=dict(
                target="scf",
                mesh=[2, 2, 1],
                directory="03_计算/scf",
                potcar=potential,
                scf_outputs=["all_electron_density", "local_potential", "elf", "lobster"],
            ),
        ),
        dict(
            parent,
            id="bands",
            next=dict(
                target="bands", kpath=band_path, directory="03_计算/bands", potcar=potential, charge=charge
            ),
        ),
        dict(
            parent,
            id="dos",
            next=dict(target="dos", mesh=[4, 4, 1], nedos=101, directory="03_计算/dos", potcar=potential),
        ),
    ]
    args = {"workdir": str(tmp_path), "analysis_batch": {"samples": items}}

    def invoke(execute):
        server = start_mcp_server(
            "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
        )
        try:
            initialize_mcp(server)
            selection = call_mcp_tool(
                server,
                "chem_compute_list_tools",
                {
                    "server": "electronic-post",
                    "tool": "electronic_prepare_followup",
                    "detail": "full",
                },
                2,
            )
            assert selection["tools"][0]["inputSchema"]["properties"]["execute"]["default"] is False
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "electronic-post",
                    "tool": "electronic_prepare_followup",
                    "arguments": dict(args, execute=execute),
                },
                3,
            )
            assert response["result"] is not None, repr(response.get("error"))
            return {r["id"]: r["preparation"] for r in response["result"]["records"]}
        finally:
            server.kill()
            server.wait()

    preview = invoke(False)
    assert all(not record["blockers"] for record in preview.values()), preview
    assert not calculations.exists()
    assert {"AECCAR0", "AECCAR2", "LOCPOT", "ELFCAR", "WAVECAR"} <= set(
        preview["scf"]["expected_artifacts"]
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(invoke, (True, True)))
    for item in preview:
        assert not first[item]["blockers"] and not second[item]["blockers"], (
            first[item],
            second[item],
        )
        for name, digest in preview[item]["input_sha256"].items():
            assert hashlib.sha256((calculations / item / name).read_bytes()).hexdigest() == digest
    assert Incar.from_file(calculations / "dos" / "INCAR")["NEDOS"] == 101
    assert Incar.from_file(calculations / "bands" / "INCAR")["ICHARG"] == 11
    assert Kpoints.from_file(calculations / "bands" / "KPOINTS").kpts == [(0, 0, 0), (0.5, 0, 0)]
    assert first["bands"]["additional_project_inputs"] == ["CHGCAR"]
    (calculations / "scf" / "INCAR").unlink()
    (calculations / "dos" / "INCAR").write_text("conflict\n")
    recovered = invoke(True)
    assert recovered["scf"]["publication"]["written_files"] == ["INCAR"]
    assert recovered["dos"]["blockers"] == ["destination_input_conflict"]
    assert (calculations / "dos" / "INCAR").read_text() == "conflict\n"
    handoff = first["scf"]["project_prepare"]
    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        project = call_mcp_tool(
            server,
            "chem_compute_project_prepare",
            {**handoff, "project_root": str(tmp_path), "task_id": "scf-readback"},
            2,
        )
        assert project["status"] in {"ok", "planned"}, repr(project)[:3500]
        assert project["execute_requested"] is False
    finally:
        server.kill()
        server.wait()


def test_fixed_density_needs_matching_scf(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np
    from pymatgen.core import Lattice, Structure

    from chem_compute_vasp import electronic_bands as bands

    params = dict(
        ICHARG=11,
        NSW=0,
        ISPIN=1,
        NBANDS=2,
        LSORBIT=False,
        LNONCOLLINEAR=False,
        GGA="PE",
        ENMAX=400,
        LDAU=False,
        NELECT=2,
        LHFCALC=False,
        LMETAGGA=False,
    )
    run = SimpleNamespace(
        parameters=params,
        efermi=7,
        actual_kpoints=[[0, 0, 0], [0.5, 0, 0]],
        actual_kpoints_weights=[0.5, 0.5],
        eigenvalues={1: np.array([[[1.0, 1], [3, 0]], [[0, 1], [4, 0]]])},
        converged_electronic=True,
        converged_ionic=True,
        vasp_version="6.2.1",
        potcar_symbols=["PAW_PBE Fe"],
        final_structure=Structure(Lattice.cubic(3), ["Fe"], [[0, 0, 0]]),
    )
    scf = SimpleNamespace(**{**vars(run), "parameters": dict(params, ICHARG=2), "efermi": 2})
    monkeypatch.setattr(bands, "read_band_run", lambda path, **kw: scf if path.name == "scf.xml" else run)
    path = tmp_path / "bands.xml"
    assert bands.bands(path, {})["edges"]["type"] == "unknown"
    item = {"scf": {"path": str(tmp_path / "scf.xml")}}
    assert bands.bands(path, item)["edges"]["gap_ev"] == 2
    _verify_scf_cache(tmp_path, scf)
    run.parameters["ICHARG"] = 2
    with pytest.raises(ValueError, match="scf_reference_fermi_mismatch"):
        bands.bands(path, item)
    run.parameters["ICHARG"] = 11
    scf.parameters["ENMAX"] = 500
    with pytest.raises(ValueError, match="scf_method"):
        bands.bands(path, item)


def _verify_scf_cache(tmp_path, scf):
    import hashlib
    import os

    from _mcp_router_helpers import load_chem_mcp_server

    def source(name, content):
        (tmp_path / name).write_bytes(content)
        return dict(id=name, path=name, source_sha256=hashlib.sha256(content).hexdigest())

    sample = source("bands.xml", b"bands")
    sample["scf"] = source("scf.xml", b"2.0")
    router = load_chem_mcp_server()

    def query():
        response = router.chem_compute_call_tool(
            dict(
                server="electronic-post",
                tool="sumo_band_dos_render",
                arguments=dict(
                    workdir=str(tmp_path), parse_only=True, analysis_batch=dict(samples=[sample])
                ),
                execution_mode="assist",
            )
        )
        return response["result"]

    cold = query()
    assert cold["records"][0]["fermi_ev"] == 2
    warm = query()
    assert warm["reused"] == 1 and warm["records"] == cold["records"]
    # Only the SCF reference changes, with identical file size and mtime.
    path = tmp_path / "scf.xml"
    original = path.stat()
    refreshed = source("scf.xml", b"1.5")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    scf.efermi = 1.5
    stale = query()
    assert not stale["records"] and stale["errors"][0]["reason"] == "source_hash_mismatch"
    sample["scf"] = refreshed
    fresh = query()
    assert fresh["reused"] == 0 and fresh["records"][0]["fermi_ev"] == 1.5


def test_disk_reuse(tmp_path, monkeypatch):
    import hashlib

    from chem_compute_vasp.electronic_bands import parsed

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    module = load_mcp_module("servers.electronic_post")
    path = tmp_path / "a.eig"
    path.write_text("1 1 1.0\n")
    item = dict(
        id="one",
        kind="wannier_eig",
        path=path.name,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    args = dict(
        workdir=str(tmp_path),
        parse_only=True,
        analysis_batch=dict(samples=[item], detail=True, persistent_cache=True),
    )
    first = module.sumo_band_dos_render(args)
    parsed.cache_clear()
    second = module.sumo_band_dos_render(args)
    assert first["records"] == second["records"]
    assert second["disk_hits"] == 1
    path.write_text("1 1 2.0\n")
    assert module.sumo_band_dos_render(args)["status"] == "blocked"
    item["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    changed = module.sumo_band_dos_render(args)
    assert changed["disk_hits"] == 0
    assert changed["records"][0]["eigenvalues_ev"] == [[2.0]]


def test_spectroscopy_batch(tmp_path):
    import hashlib

    module = load_mcp_module("servers.electronic_post")
    samples = []

    def add(name, kind, content, **extra):
        path = tmp_path / name
        path.write_text(content)
        samples.append(
            dict(
                id=name,
                path=name,
                kind=kind,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                **extra,
            )
        )

    rows = "<array><set><r>0 1 1 1 0 0 0</r><r>2 3 1 1 0 0 0</r></set></array>"
    xml = f'<modeling><i name="ALGO">BSE</i><dielectricfunction comment="density"><real>{rows}</real><imag>{rows.replace("2 3", "2 4")}</imag></dielectricfunction></modeling>'
    add("spec.xml", "optics", xml, polarization=[1, 0, 0])
    add("bad.xml", "optics", xml.replace("2 4", "3 4"), polarization=[1, 0, 0])
    add(
        "OUTCAR",
        "gw",
        " k-point  1 : 0.0 0.0 0.0\n band No. KS-energies QP-energies sigma(KS) V_xc(KS) V^pw_x(r,r') Z occupation\n 1 -2 -2.2 -5 -4 -3 0.8 2.0\n\n",
    )
    add("w.eig", "wannier_eig", "1 1 -1\n2 1 2\n1 2 0\n2 2 4\n")
    args = dict(
        workdir=str(tmp_path), parse_only=True, analysis_batch=dict(samples=samples, detail=True)
    )
    result = module.sumo_band_dos_render(args)
    assert result["status"] == "partial", result
    assert result["errors"][0]["id"] == "bad.xml"
    spec, gw, eig = result["records"]
    assert spec["absorption_cm_inverse"][1] == pytest.approx(202709.23, rel=1e-5)
    assert spec["algorithm"] == "BSE"
    assert gw["quasiparticles"][0]["correction_ev"] == pytest.approx(-0.2)
    assert eig["eigenvalues_ev"] == [[-1, 2], [0, 4]]
    assert module.sumo_band_dos_render(args)["reused"] == 3
    (tmp_path / "w.eig").write_text("1 1 -3\n")
    assert len(module.sumo_band_dos_render(args)["errors"]) == 2


def test_wannier_timing_is_not_spread(tmp_path):
    module = load_mcp_module("servers.electronic_post")
    (tmp_path / "wannier90.win").write_text("num_wann = 2")
    (tmp_path / "wannier90.wout").write_text("Omega Total = 3.5\nTotal time 999.2\n")
    assert module.wannier90_postprocess_check(dict(workdir=str(tmp_path)))["summary"][
        "total_spread"
    ] == pytest.approx(3.5)


def test_wannier_input_validation(tmp_path):
    module = load_mcp_module("servers.electronic_post")
    args = {"workdir": str(tmp_path), "seed": "seed", "check_inputs": True}
    files = {
        "win": "num_wann = 1\nnum_bands = 2\n",
        "eig": "1 1 -1\n2 1 1\n",
        "amn": "projection\n2 1 1\n1 1 1 0.5 0.0\n2 1 1 0.5 0.0\n",
        "mmn": "overlap\n2 1 1\n1 1 0 0 1\n1 0\n0 0\n0 0\n1 0\n",
    }
    for ext, text in files.items():
        (tmp_path / ("seed." + ext)).write_text(text)
    result = module.wannier90_postprocess_check(args)
    assert result["status"] == "ok"
    assert set(result["inputs"]["source_sha256"]) == {"seed." + ext for ext in files}
    assert result["inputs"]["neighbors"] == 1
    mmn = tmp_path / "seed.mmn"
    mmn.write_text(files["mmn"][:-4])
    assert (
        module.wannier90_postprocess_check(args)["inputs"]["reason"]
        == "invalid_or_incomplete_wannier_overlap"
    )
    mmn.write_text(files["mmn"])
    assert module.wannier90_postprocess_check(args) == result


def test_bse_transitions_and_qp_blocks(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    bse = '<modeling><i name="ALGO">BSE</i><varray name="opticaltransitions"><v>3.0 0</v><v>3.1 2</v></varray></modeling>'
    qp = "k-point 1 : 0 0 0\n band No. KS-energies QP-energies Z\n 4 -2.0D+0 -1.8 0.8\n 5 1.0 1.9 0.9\n"
    samples = []
    for filename, kind, content in (
        ("bse.xml", "bse", bse),
        ("ip.xml", "bse", bse.replace(">BSE<", ">Normal<")),
        ("gw.out", "gw", qp + qp.replace("k-point 1", "k-point 2")),
        ("repeat.out", "gw", qp + qp),
        ("truncated.out", "gw", qp + qp.replace("k-point 1", "k-point 2").rsplit(" 5", 1)[0]),
    ):
        (tmp_path / filename).write_text(content)
        samples.append(
            {
                "id": filename,
                "kind": kind,
                "path": filename,
                "source_sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
        )
    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        schemas = call_mcp_tool(
            server,
            "chem_compute_list_tools",
            {
                "server": "electronic-post",
                "detail": "full",
            },
            2,
        )
        schema = next(
            tool["inputSchema"]
            for tool in schemas["tools"]
            if tool["name"] == "sumo_band_dos_render"
        )
        assert (
            "bse"
            in schema["properties"]["analysis_batch"]["properties"]["samples"]["items"][
                "properties"
            ]["kind"]["enum"]
        )
        for detail in (True, False):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "electronic-post",
                    "tool": "sumo_band_dos_render",
                    "arguments": {
                        "workdir": str(tmp_path),
                        "parse_only": True,
                        "analysis_batch": {"samples": samples, "detail": detail},
                    },
                },
                3 + int(detail),
            )
            result = response["result"]
            assert [e["reason"] for e in result["errors"]] == [
                "bse_or_time_dependent_algorithm_not_verified",
                "repeated_qp_table_select_one_run",
                "incomplete_qp_blocks",
            ]
            bse_record, gw_record = result["records"]
            assert bse_record["lowest_reported_transition_ev"] == 3.0
            assert bse_record["optical_gap_ev"] is None
            assert gw_record["parsed_blocks"] == 2 and not gw_record["coverage_verified"]
            if detail:
                assert bse_record["transitions"][1]["oscillator_strength_as_stored"] == 2.0
                assert gw_record["quasiparticles"][0]["correction_ev"] == pytest.approx(0.2)
            else:
                assert "transitions" not in bse_record and "quasiparticles" not in gw_record
    finally:
        server.kill()
        server.wait()

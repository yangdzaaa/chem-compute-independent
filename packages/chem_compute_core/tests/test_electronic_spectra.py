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
    assert result["policy"] == "static.reciprocal_line.v1"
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


def test_aimd_scf_preview_uses_observed_geometry_not_restart(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from pymatgen.io.vasp.inputs import Incar, Poscar
    from test_electronic_adsorption import xml

    content = (xml(["H"], -2, 1)
               .replace('name="NSW">0', 'name="NSW">1')
               .replace('name="IBRION">-1', 'name="IBRION">0')
               .replace('<incar/>', '<incar><i type="int" name="MDALGO">0</i>'
                        '<i type="int" name="NBLOCK">2</i><i name="TEBEG">200</i></incar>'))
    head, tail = content.split('<structure name="finalpos">')
    final = tail.replace("<v>0 0 0</v>", "<v>.125 0 0</v>")
    path = tmp_path / "vasprun.xml"
    path.write_text(head + '<structure name="finalpos">' + final)
    call = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="aimd_last_scf")
    call["arguments"]["workdir"] = str(tmp_path)
    item = call["arguments"]["analysis_batch"]["samples"][0]
    item["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    }) as process:
        initialize_mcp(process)
        assert "electronic-post" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True})["servers"]
        tools = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": call["server"], "tools": [call["tool"]], "detail": "index",
        })
        assert tools["tools"][0]["name"] == call["tool"]
        response = call_mcp_tool(process, "chem_compute_call_tool", call)["result"]
        assert response["records"], response
        record = response["records"][0]
        assert record["ionic_converged"] is None and record["md_step_count_matches"]
        preview = record["preview"]
        assert preview["geometry_source"] == "last_calculation_structure"
        poscar = Poscar.from_str(preview["inputs"]["POSCAR"])
        assert poscar.structure.frac_coords[0].tolist() == [0.0, 0.0, 0.0]
        incar = Incar.from_str(preview["inputs"]["INCAR"])
        assert not {"TEBEG", "NBLOCK", "MDALGO"}.intersection(incar)
        assert incar["IBRION"] == -1 and incar["NSW"] == 0


def test_source_mcp_prepares_and_reuses_followups(tmp_path):
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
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

    evidence = tmp_path / "evidence"
    tmp_path = tmp_path / "project"
    tmp_path.mkdir()
    parent = source("parent.xml", xml(["H"], -2, 1))
    potential = source("POTCAR", "TITEL = PAW_PBE H 2005\nVRHFIN = H: s1\nEnd of Dataset\n")
    charge = source("CHGCAR", "H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n1\nDirect\n0 0 0\n\n1 1 2\n1 1\n")
    charge.pop("id")
    sample = skill_example("chem-vasp-real-compute-runbook", "electronic_prepare_followup", case="band_from_scf")
    band = sample["arguments"]["analysis_batch"]["samples"][0]
    band.update(path=parent["path"], source_sha256=parent["source_sha256"])
    band["next"].update(potcar=potential, charge=charge)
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
        band,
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
    assert first["bands"]["arguments"]["periodic_boundary_flags"] == [True, True, False]
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence)}
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        for i, (item, family) in enumerate((("scf", "static"), ("dos", "dos"), ("bands", "band")), 2):
            handoff = first[item]["project_prepare"]
            request = dict(handoff, project_root=str(tmp_path), task_id=f"{item}-readback")
            project = call_mcp_tool(server, "chem_compute_project_prepare", request, i)
            assert project["status"] in {"ok", "planned"}, repr(project)[:3500]
            assert project["execute_requested"] is False
            assert project["prepared_task_family"] == family
            if item == "bands":
                assert project["parent_artifact_inputs"]["CHGCAR"]["sha256"] == charge["source_sha256"]
                assert not first[item]["charge"]["same_run_verified"]
                (calculations / item / "CHGCAR").write_bytes(b"replaced")
                refused = call_mcp_tool(server, "chem_compute_project_prepare", request, 5)
                assert "vasp_parent_artifact_hash_mismatch:CHGCAR" in refused["blockers"]
                (calculations / item / "CHGCAR").write_bytes((tmp_path / "CHGCAR").read_bytes())
    (calculations / "scf" / "INCAR").unlink()
    (calculations / "dos" / "INCAR").write_text("conflict\n")
    recovered = invoke(True)
    assert recovered["scf"]["publication"]["written_files"] == ["INCAR"]
    assert recovered["dos"]["blockers"] == ["destination_input_conflict"]
    assert (calculations / "dos" / "INCAR").read_text() == "conflict\n"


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
    run.parameters.update(ISPIN=2, NUPDOWN=3)
    scf.parameters.update(ISPIN=2, NUPDOWN=1)
    with pytest.raises(ValueError, match="scf_method_mismatch"):
        bands.scf_reference(run, item["scf"])
    for settings in (scf.parameters, run.parameters):
        settings.update(NUPDOWN=1, LDAU=True, LDAUTYPE=2, LDAUL=[2], LDAUU=[4], LDAUJ=[0], LMAXMIX=4)
    assert bands.scf_reference(run, item["scf"]) == scf.efermi
    run.parameters["LMAXMIX"] = 2
    with pytest.raises(ValueError, match="scf_method_mismatch"):
        bands.scf_reference(run, item["scf"])
    run.parameters["LMAXMIX"] = 4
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


def test_optical_window_skill_example_stdio(tmp_path):
    import gzip
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="optical_window")
    args["workdir"] = str(tmp_path)
    sample = args["analysis_batch"]["samples"][0]
    path = tmp_path / "optics.xml.gz"
    real = "<r>0 1 1 1 0 0 0</r><r>.6 1 1 1 0 0 0</r><r>2 1 1 1 0 0 0</r>"
    imag = "<r>0 0 0 0 0 0 0</r><r>.6 .6 .6 0 .6 0 0</r><r>2 2 2 0 2 0 0</r>"
    xml = (
        '<modeling><i name="ALGO">Normal</i><i name="LOPTICS">T</i><dielectricfunction comment="density">'
        f"<real><array><set>{real}</set></array></real>"
        f"<imag><array><set>{imag}</set></array></imag>"
        "</dielectricfunction></modeling>"
    )
    payload = gzip.compress(xml.encode())

    def write(data):
        path.write_bytes(data)
        sample.update(id="optical", path=path.name, source_sha256=hashlib.sha256(data).hexdigest())

    write(payload)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    server = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        properties = schema["tools"][0]["inputSchema"]["properties"]
        assert "photon_window_ev" in properties["analysis_batch"]["properties"]["samples"]["items"]["properties"]

        def run(index):
            reply = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        record = run(4)["records"][0]
        assert record["convergence_status"] == {"electronic": "not_assessed", "ionic": "not_assessed"}
        assert record["scientific_qualification"] == "not_established"
        assert record["photon_ev"] == [.6]
        assert record["epsilon_imag"] == pytest.approx([1.2])
        assert record["longitudinal_loss"] == pytest.approx([1.2 / (1 + 1.2**2)])
        assert record["static_limit"]["status"] == "zero_frequency_sample"
        assert record["static_limit"]["projected_real"] == pytest.approx(1)
        assert record["energy_grid"]["maximum_step_in_window_ev"] == pytest.approx(1.4)
        assert record["method_evidence"] == {"response_family": "independent_particle", "flags": {"LOPTICS": True}}
        assert record["spectral_weight"]["loss_integral_ev"] == pytest.approx(1.5**2 - .25**2)
        sample["photon_window_ev"] = [0, 3]
        assert run(5)["errors"][0]["reason"] == "dielectric_window_outside_grid"
        sample["photon_window_ev"] = [.25, 1.5]
        write(payload[:-4])
        assert run(6)["errors"][0]["reason"] == "compressed_xml_corrupt_or_truncated"
        write(payload)
        assert run(7)["records"][0] == record
        write(gzip.compress(xml.replace("Normal", "G0W0").encode()))
        assert run(8)["records"][0]["method_evidence"]["response_family"] == "gw_run_response_unspecified"
        write(gzip.compress(xml.replace("Normal", "BSE").encode()))
        assert run(9)["records"][0]["method_evidence"]["response_family"] == "bethe_salpeter"
        write(gzip.compress(xml.replace("</modeling>", '<i name="LOPTICS">F</i></modeling>').encode()))
        assert run(10)["errors"][0]["reason"] == "conflicting_optical_flag:LOPTICS"
        write(payload)
        other = start_mcp_server("compute", env_overrides=env)
        try:
            initialize_mcp(other)
            assert "electronic-post" in call_mcp_tool(other, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            assert call_mcp_tool(other, "chem_compute_list_tools", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
            }, 3)["tools"]
            sample["photon_window_ev"] = [0.1, 0.4]
            reply = call_mcp_tool(other, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, 11)["result"]
            assert reply["disk_hits"] == 1
            assert reply["records"][0]["photon_ev"] == []
            assert reply["records"][0]["spectral_weight"]["loss_integral_ev"] == pytest.approx(0.15)
        finally:
            other.kill()
            other.wait()
        sample["photon_window_ev"] = [.25, 1.5]
        columns = "".join(f"<field>{field}</field>" for field in ("energy", "XX", "YY", "ZZ", "YX", "ZY", "XZ"))
        annotated = xml.replace("<array><set>", f"<array>{columns}<set>").replace("Normal", "Normal ! title")
        write(gzip.compress(annotated.encode()))
        checked = run(12)["records"][0]
        assert checked["algorithm"] == "Normal"
        assert checked["epsilon_imag"] == record["epsilon_imag"]
        assert checked["method_evidence"] == record["method_evidence"]
        write(gzip.compress(annotated.replace("<field>YX</field>", "<field>YQ</field>").encode()))
        assert run(13)["errors"][0]["reason"] == "invalid_dielectric_tensor_columns"
        write(payload)
        assert run(14)["records"][0] == record
        sample["max_photon_step_ev"] = 1.3
        assert run(15)["errors"][0]["reason"] == "dielectric_frequency_segment_exceeds_requested_step"
        sample["max_photon_step_ev"] = 1.5
        sample["optical_regime"] = "metal"
        metal = run(16)["records"][0]
        assert metal["static_limit"] == {"status": "unavailable", "projected_real": None}
        assert metal["longitudinal_loss"] == record["longitudinal_loss"]
        structure = (
            '<atominfo><array name="atoms"><set><rc><c>Si</c></rc></set></array></atominfo>'
            '<structure name="finalpos"><crystal><varray name="basis">'
            '<v>3 0 0</v><v>0 4 0</v><v>0 0 5</v></varray></crystal>'
            '<varray name="positions"><v>0 0 0</v></varray></structure>'
        )
        bse = xml.replace('>Normal<', '>BSE<').replace("</modeling>", structure + "</modeling>")
        ip = xml.replace("<r>.6 .6 .6 0 .6 0 0</r>", "<r>1 1 1 0 1 0 0</r>").replace(
            "<r>.6 1 1 1 0 0 0</r>", "<r>1 1 1 1 0 0 0</r>",
        )
        ip = ip.replace("</modeling>", structure.replace("<v>0 0 0</v>", "<v>1 0 0</v>") + "</modeling>")
        ip = ip.replace(
            "</modeling>",
            '<parameters><i name="CSHIFT">0.2</i>'
            '<separator name="linear response parameters"><i name="OMEGAMAX">20</i></separator>'
            '<separator name="response functions"><i name="OMEGAMAX">-30</i></separator>'
            '</parameters></modeling>',
        )
        ref = tmp_path / "ip.xml.gz"

        def bind_reference(text):
            payload = gzip.compress(text.encode(), mtime=0)
            ref.write_bytes(payload)
            sample["optical_reference"] = {
                "id": "ip", "path": ref.name, "source_sha256": hashlib.sha256(payload).hexdigest(),
                "response": "density",
            }

        write(gzip.compress(bse.encode(), mtime=0))
        sample.pop("optical_regime")
        bind_reference(ip)
        report = run(17)
        assert not report["errors"], report
        paired = report["records"][0]["independent_particle_comparison"]
        assert paired["same_ordered_geometry"] and not paired["matched_convergence_verified"]
        assert paired["difference_integral_ev"] == pytest.approx(0, abs=1e-14)
        assert paired["effective_parameter_differences"]["CSHIFT"] == [None, "0.2"]
        assert paired["effective_parameter_differences"]["response functions/OMEGAMAX"] == [None, "-30"]
        spin_bse = bse.replace("</modeling>", '<parameters><i name="ISPIN">2</i></parameters></modeling>')
        write(gzip.compress(spin_bse.encode(), mtime=0))
        assert run(171)["errors"][0]["reason"] == "optical_pair_spin_setting_unverified"
        write(gzip.compress(bse.encode(), mtime=0))
        bind_reference(ip.replace("<v>1 0 0</v>", "<v>.25 0 0</v>"))
        assert run(18)["errors"][0]["reason"] == "optical_pair_positions_mismatch"
        bind_reference(ip)
        assert run(19)["records"][0]["independent_particle_comparison"] == paired
        sample.pop("optical_reference")
        write(gzip.compress(xml.replace("modeling", "unrelated").encode()))
        assert run(20)["errors"][0]["reason"] == "vasp_modeling_xml_required"
        write(payload)
        assert run(21)["records"][0]["spectral_weight"] == record["spectral_weight"]
    finally:
        server.kill()
        server.wait()


def test_optical_constants_bulk_sheet_and_mcp_boundaries(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="optical_window")
    args["workdir"] = str(tmp_path)
    sample = args["analysis_batch"]["samples"][0]
    xml = (
        '<modeling><i name="ALGO">Normal</i><structure name="finalpos"><crystal>'
        '<varray name="basis"><v>3 0 0</v><v>0 4 0</v><v>0 0 10</v></varray></crystal>'
        '<varray name="positions"><v>0 0 0</v></varray></structure>'
        '<dielectricfunction comment="density"><real><array><set>'
        '<r>0 4 4 4 0 0 0</r><r>1 4 4 4 0 0 0</r>'
        '</set></array></real><imag><array><set>'
        '<r>0 0 0 0 0 0 0</r><r>1 0 0 0 0 0 0</r>'
        '</set></array></imag></dielectricfunction></modeling>'
    )
    path = tmp_path / "optics.xml"
    path.write_text(xml)
    sample.update(
        id="analytic-optics", path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        photon_window_ev=[0.2, 0.8], optical_constants={
            "model": "bulk", "surface_normal": [0, 0, 1],
        },
    )
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        response = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        }, 3)
        assert response["handler_executed"] and response["result"]["records"], response["result"]
        record = response["result"]["records"][0]
        constants = record["optical_constants"]
        assert constants["values"]["refractive_index"] == pytest.approx([2, 2])
        assert constants["values"]["reflectance"] == pytest.approx([1 / 9, 1 / 9])
        assert constants["values"]["absorption_cm_inverse"] == pytest.approx([0, 0])
        assert constants["integral"] == {"quantity": "absorption_cm_inverse", "value": 0.0}
        sample["optical_constants"] = {"model": "sheet", "surface_normal": [0, 0, 1], "vacuum_axis_1based": 3}
        sheet = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        }, 4)["result"]["records"][0]["optical_constants"]
        assert sheet["cell_height_angstrom"] == pytest.approx(10)
        assert sheet["values"]["sheet_conductivity_real_s"] == pytest.approx([0, 0])
        assert sheet["values"]["sheet_conductivity_imag_s"][1] < 0
        sample["optical_constants"]["surface_normal"] = [1, 0, 0]
        blocked = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        }, 5)["result"]
        assert blocked["errors"][0]["reason"] == "optical_polarization_not_transverse_to_surface_normal"
    finally:
        server.kill()
        server.wait()


def test_native_lattice_tensor_uses_full_cartesian_direction():
    from chem_compute_vasp.electronic_transport_tensors import transport_page

    axes = ["xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"]
    tables = {
        "conductivity": {"axes": axes, "values": [[2, 0, 0, 0, 3, 0, 0, 0, 4]]},
        "seebeck": {"axes": axes, "values": [[0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001]]},
        "heat_current_coefficient": {"axes": axes, "values": [[1, 0, 0, 0, 1, 0, 0, 0, 1]]},
    }
    artifact = {
        "source_sha256": "a" * 64,
        "temperatures_k": [300],
        "tensors_w_m_k": [[[2, 0, 0], [0, 3, 0], [0, 0, 4]]],
        "mesh": [2, 2, 2], "dataset": "kappa", "solver_evidence": "review",
    }
    page = transport_page(
        tables, [{"chemical_potential_ev": 0.0, "temperature_k": 300}], None,
        {"direction": [2, -1, 0], "lattice_phono3py": {
            "material_id": "analytic", "source": {"id": "kappa", "path": "kappa.hdf5", "source_sha256": "a" * 64},
            "unit": "W/m/K", "electronic_source_sha256": "b" * 64,
        }},
        artifact=artifact,
    )
    row = page["rows"][0]
    assert row["lattice_thermal_conductivity_w_m_k"] == pytest.approx(2.2)
    assert row["total_zt"] is not None


def test_carrier_dos_inverts_temperature_and_doping(tmp_path):
    import hashlib

    from chem_compute_vasp.electronic_carrier_dos import carrier_reference_from_dos

    path = tmp_path / "dos.csv"
    path.write_text("energy_ev,density_states_per_ev\n-2,1\n-1,1\n0,1\n1,1\n2,1\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = carrier_reference_from_dos(tmp_path, {
        "source": {"id": "dos", "path": path.name, "source_sha256": digest},
        "volume_angstrom3": 10,
        "fermi_ev": 0,
        "spin_degeneracy": 2,
        "targets": [
            {"temperature_k": 300, "carrier_type": "electron", "concentration_cm3": 1e21},
            {"temperature_k": 300, "carrier_type": "hole", "concentration_cm3": 1e21},
        ],
    })
    assert result["energy_reference"] == "relative_to_fermi"
    assert result["values"][0]["chemical_potential_ev"] > result["values"][1]["chemical_potential_ev"]
    assert result["normalization"]["volume_angstrom3"] == 10


def test_transport_reference_failures_are_explicit():
    from chem_compute_vasp.electronic_transport_references import (
        CarrierReference,
        lattice_series,
    )

    with pytest.raises(ValueError, match="carrier_reference_invalid"):
        CarrierReference({"values": []})
    assert lattice_series(
        {"lattice_thermal_conductivity": {"temperatures_k": [300], "unit": "W/m/K"}},
        None, None, None,
    ) == ((), (), "lattice_thermal_conductivity_reference_invalid")


def test_static_response_skill_example_stdio(tmp_path):
    import gzip
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="static_electric_response")
    args["workdir"] = str(tmp_path)
    options = args["analysis_batch"]
    sample = options["samples"][0]
    path = tmp_path / sample["path"]
    born = '<array name="born_charges"><dimension dim="1">ion</dimension>'
    plus = "<set><v>2 .1 0</v><v>0 2 0</v><v>0 0 2</v></set>"
    minus = "<set><v>-2 -.1 0</v><v>0 -2 0</v><v>0 0 -2</v></set>"
    born += plus + minus + "</array>"
    epsilon = '<varray name="epsilon"><v>4 0 0</v><v>0 5 0</v><v>0 0 6</v></varray>'
    ionic = '<varray name="epsilon_ion"><v>1 0 0</v><v>0 2 0</v><v>0 0 3</v></varray>'
    xml = (
        '<modeling><generator><i name="version">6.3.2</i></generator>'
        '<incar><i name="IBRION">0</i></incar>'
        '<parameters><separator><i name="LEPSILON">T</i><i name="IBRION">8</i>'
        '<i name="LRPA">F</i></separator></parameters>'
        '<atominfo><atoms>2</atoms><array name="atoms"><set>'
        '<rc><c>Na</c></rc><rc><c>Cl</c></rc></set></array></atominfo>'
        f'<calculation>{epsilon}</calculation><calculation>{epsilon}{ionic}{born}</calculation></modeling>'
    )

    def write(contents):
        path.write_bytes(contents)
        sample["source_sha256"] = hashlib.sha256(contents).hexdigest()

    payload = gzip.compress(xml.encode(), mtime=0)
    write(payload)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    server = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        assert "dfpt" in schema["properties"]["analysis_batch"]["properties"]["samples"]["items"]["properties"]["kind"]["enum"]

        def run(index):
            reply = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        record = run(4)["records"][0]
        assert record["calculation_1based"] == 2
        assert record["convergence_status"] == {"electronic": "not_assessed", "ionic": "not_assessed"}
        assert record["scientific_qualification"] == "not_established"
        assert record["vasp_version"] == "6.3.2"
        assert record["method_evidence"]["effective_flags"] == {"LEPSILON": True, "IBRION": 8, "LRPA": False}
        assert record["dielectric"]["ion_clamped"]["tensor"][2][2] == 6
        assert record["dielectric"]["ionic_contribution"]["tensor"][2][2] == 3
        assert record["dielectric"]["relaxed_ion_sum"]["tensor"][2][2] == 9
        charges = record["born_effective_charges"]
        assert charges["acoustic_sum_residual"] == [[0] * 3] * 3
        assert [atom["symbol"] for atom in charges["atoms"]] == ["Na", "Cl"]
        assert charges["atoms"][0]["tensor"][0][1] == 0.1
        assert charges["atoms"][0]["tensor"][1][0] == 0
        options["detail"] = False
        compact = run(5)
        assert compact["disk_hits"] == 1
        assert "atoms" not in compact["records"][0]["born_effective_charges"]
        options["detail"] = True
        write(gzip.compress(xml.replace(minus, "").encode()))
        partial = run(6)
        assert partial["status"] == "partial"
        assert partial["records"][0]["issues"]["born"] == "born_atom_count_or_order_unverified"
        assert partial["records"][0]["dielectric"] == record["dielectric"]
        write(gzip.compress(xml.replace(f"{epsilon}{ionic}{born}", born).encode()))
        assert run(7)["records"][0]["dielectric"] == {}
        write(payload[:-4])
        assert run(8)["errors"][0]["reason"] == "compressed_xml_corrupt_or_truncated"
        write(payload)
        assert run(9)["records"][0] == record
    finally:
        server.kill()
        server.wait()


def test_piezoelectric_skill_example_stdio(tmp_path):
    import gzip
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="piezoelectric_outcar")
    args["workdir"] = str(tmp_path)
    sample = args["analysis_batch"]["samples"][0]
    table = (
        "vasp.6.4.3\n"
        "PIEZOELECTRIC TENSOR for field in x, y, z (C/m^2)\n"
        "XX YY ZZ XY YZ XZ\n----\nx 1 2 3 4 5 6\ny 2 3 4 5 6 7\nz 3 4 5 6 7 8\n"
        "PIEZOELECTRIC TENSOR IONIC CONTR for field in x, y, z (C/m^2)\n"
        "XX YY ZZ XY YZ XZ\n----\nx 0 0 0 0 0 1\ny 0 0 0 0 1 0\nz 0 0 0 1 0 0\n"
    )
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    proc = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(proc)
        assert "electronic-post" in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(proc, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        assert sample["kind"] in schema["properties"]["analysis_batch"]["properties"]["samples"]["items"]["properties"]["kind"]["enum"]

        def run(index, contents):
            data = gzip.compress(contents.encode(), mtime=0)
            (tmp_path / sample["path"]).write_bytes(data)
            sample["source_sha256"] = hashlib.sha256(data).hexdigest()
            return call_mcp_tool(proc, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)["result"]

        valid = run(4, table)["records"][0]
        assert valid["piezoelectric"]["ion_clamped"][0] == [1, 2, 3, 4, 5, 6]
        assert valid["convergence_status"] == {"electronic": "not_assessed", "ionic": "not_assessed"}
        assert valid["scientific_qualification"] == "not_established"
        assert valid["piezoelectric"]["ionic"][0][-1] == 1
        partial = run(5, table.rsplit("\nz ", 1)[0])
        assert partial["status"] == "partial"
        assert partial["records"][0]["issues"]["ionic"] == "incomplete_piezoelectric_tensor"
        legacy = run(6, table.replace("6.4.3", "5.4.4"))
        assert "sign" in legacy["records"][0]["issues"]
        assert run(7, table)["records"][0] == valid
    finally:
        proc.kill()
        proc.wait()


def test_boltzwann_skill_example_stdio(tmp_path):
    import hashlib
    from csv import DictReader
    from io import StringIO

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="boltzwann_tables")
    args["workdir"] = str(tmp_path)
    sample = args["analysis_batch"]["samples"][0]
    sample.pop("transport_analysis", None)

    def bind(reference, content):
        data = content.encode()
        (tmp_path / reference["path"]).write_bytes(data)
        reference["source_sha256"] = hashlib.sha256(data).hexdigest()

    bind(sample, """| Relaxation Time (fs) : 10 |
  k-grid used for band interpolation in BoltzWann: 20x30x40
  > NOTE! Using the 2D version for the Seebeck coefficient,
  >       where the non-periodic direction is z.
| Minimum Value of Chemical Potential (eV) : 1 |
| Maximum Value of Chemical Potential (eV) : 1.3 |
| Step size for Chemical Potential (eV) : .2 |
| Minimum Value of Temperature (K) : 300 |
| Maximum Value of Temperature (K) : 350 |
| Step size for Temperature (K) : 50 |
Number of electrons per state: 2
Transport properties calculated.
""")
    tables = sample["transport_tables"]
    sigma = "# Mu(eV) Temp(K) ElCond_xx ElCond_xy ElCond_yy ElCond_xz ElCond_yz ElCond_zz\n"
    seebeck = "# Mu(eV) Temp(K) Seebeck_xx Seebeck_xy Seebeck_xz Seebeck_yx Seebeck_yy Seebeck_yz Seebeck_zx Seebeck_zy Seebeck_zz\n"
    heat = "# Mu(eV) Temp(K) Kappa_xx Kappa_xy Kappa_yy Kappa_xz Kappa_yz Kappa_zz\n"
    rows = "1 300 1 2 3 4 5 6\n1 350 7 8 9 10 11 12\n1.2 300 13 14 15 16 17 18\n1.2 350 19 20 21 22 23 24\n"
    bind(tables["conductivity"], sigma + rows)
    bind(tables["seebeck"], seebeck + "1 300 1 2 3 4 5 6 7 8 9\n1 350 9 8 7 6 5 4 3 2 1\n1.2 300 2 3 4 5 6 7 8 9 10\n1.2 350 10 9 8 7 6 5 4 3 2\n")
    bind(tables["heat_current_coefficient"], heat + rows)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    args["analysis_batch"]["persistent_cache"] = True
    proc = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(proc)
        assert "electronic-post" in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(proc, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        fields = schema["properties"]["analysis_batch"]["properties"]["samples"]["items"]["properties"]
        assert "transport_tables" in fields
        assert fields["transport_analysis"]["properties"]["encoding"]["enum"] == ["json", "csv"]

        def run(index):
            return call_mcp_tool(proc, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)["result"]

        good = run(4)["records"][0]
        assert good["transport"]["conductivity"]["values"][1] == [7, 8, 9, 10, 11, 12]
        assert good["conductivity_dissipation"]["row_counts"]["indefinite"] >= 1
        assert good["relaxation_time_fs"] == 10
        assert good["completion_reported"]
        assert good["interpolated_k_grid_as_reported"] == [20, 30, 40]
        assert good["two_dimensional_nonperiodic_axis_as_reported"] == "z"
        assert good["periodicity_mode"] == "two_dimensional_axis_printed"
        assert good["convergence_status"] == "not_assessed"
        assert good["scientific_qualification"] == "not_established"
        assert good["electrons_per_state_as_reported"] == 2
        assert good["same_seed_names"] and not good["same_run_verified"]
        assert good["carrier_concentration"] is None
        assert good["coordinates"][1] == {"chemical_potential_ev": 1, "temperature_k": 350}
        assert good["coordinates"][2:] == [
            {"chemical_potential_ev": 1.2, "temperature_k": 300},
            {"chemical_potential_ev": 1.2, "temperature_k": 350},
        ]
        bind(tables["seebeck"], seebeck + "1.01 300 1 2 3 4 5 6 7 8 9\n1 350 9 8 7 6 5 4 3 2 1\n1.2 300 2 3 4 5 6 7 8 9 10\n1.2 350 10 9 8 7 6 5 4 3 2\n")
        shifted = run(4)
        assert shifted["status"] == "partial"
        assert shifted["records"][0]["issues"]["seebeck"] == "boltzwann_grid_incomplete_or_inconsistent"
        bind(tables["seebeck"], seebeck + "1 300 1 2 3 4 5 6 7 8 9\n1 350 9 8 7 6 5 4 3 2 1\n1.2 300 2 3 4 5 6 7 8 9 10\n1.2 350 10 9 8 7 6 5 4 3 2\n")
        bind(tables["conductivity"], sigma + rows.splitlines()[0])
        partial = run(5)
        assert partial["status"] == "partial"
        assert "conductivity" in partial["records"][0]["issues"]
        assert partial["records"][0]["transport"]["seebeck"] == good["transport"]["seebeck"]
        bind(tables["conductivity"], sigma + rows)
        assert run(6)["records"][0] == good
        args["analysis_batch"]["detail"] = False
        assert "values" not in run(7)["records"][0]["transport"]["conductivity"]
        args["analysis_batch"]["detail"] = True
        original_log = (tmp_path / sample["path"]).read_text()
        bind(sample, original_log.replace("Transport properties calculated.", ""))
        incomplete = run(8)
        assert incomplete["status"] == "partial"
        assert incomplete["records"][0]["issues"]["completion"] == "boltzwann_calculation_completion_unverified"
        missing_tau = run(81)
        assert missing_tau["records"][0]["relaxation_time_fs"] == 10
        tau_missing_log = original_log.replace("| Relaxation Time (fs) : 10 |\n", "")
        bind(sample, tau_missing_log)
        missing_tau = run(82)
        assert missing_tau["status"] == "partial"
        assert missing_tau["records"][0]["relaxation_time_fs"] is None
        assert missing_tau["records"][0]["issues"]["relaxation_time"] == "boltzwann_relaxation_time_missing"
        bind(sample, original_log.replace("350 |", "390 |"))
        assert run(9)["records"][0]["table_rows"] == 4
        bind(sample, original_log)
        assert run(10)["records"][0] == good
        second_server = start_mcp_server("compute", env_overrides=env)
        try:
            initialize_mcp(second_server)
            assert "electronic-post" in call_mcp_tool(
                second_server, "chem_compute_list_servers", {"compact": True}, 2,
            )["servers"]
            call_mcp_tool(second_server, "chem_compute_list_tools", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
            }, 3)

            def run_second(index):
                return call_mcp_tool(second_server, "chem_compute_call_tool", {
                    "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
                }, index)["result"]

            warm = run_second(4)
            assert warm["disk_hits"] == 1 and warm["records"][0] == good
            changed_rows = rows.replace("1 300 1 2 3 4 5 6", "1 300 91 2 3 4 5 6")
            bind(tables["conductivity"], sigma + changed_rows)
            changed = run_second(5)
            assert changed["disk_hits"] == 3
            assert changed["records"][0]["transport"]["conductivity"]["values"][0][0] == 91
            assert changed["records"][0]["transport"]["seebeck"] == good["transport"]["seebeck"]
            bind(tables["conductivity"], sigma + rows)
            assert run_second(6)["records"][0] == good
        finally:
            second_server.kill()
            second_server.wait()
        (tmp_path / "renamed.wpout").write_text(original_log)
        sample["path"] = "renamed.wpout"
        assert not run(11)["records"][0]["same_seed_names"]
        sample["path"] = "Si.wpout"
        assert run(12)["records"][0] == good
        analysis = {"direction": [2, -1, 0], "temperature_window_k": [300, 300], "limit": 1}
        sample["transport_analysis"] = analysis
        args["analysis_batch"]["detail"] = False
        negative = run(13)
        assert negative["status"] == "partial"
        assert negative["disk_hits"] == 1
        negative_row = negative["records"][0]["transport_analysis"]["rows"][0]
        assert negative_row["conductivity_s_m"] is None
        assert negative_row["raw_directional_conductivity_s_m"] == pytest.approx(-0.2)
        assert negative_row["conductivity_dissipation"] == "indefinite"
        assert negative_row["open_circuit_kappa_w_m_k"] is None
        analysis["direction"] = [0, 0, 1]
        assert run(14)["errors"][0]["reason"] == "transport_direction_must_lie_in_periodic_plane"

        coordinates = ("1 300", "1 350", "1.2 300", "1.2 350")
        for table, header, values in (
            ("conductivity", sigma, "2 0 4 0 0 0"),
            ("seebeck", seebeck, ".001 .002 0 .001 .003 0 0 0 0"),
            ("heat_current_coefficient", heat, ".5 .02 .6 0 0 0"),
        ):
            bind(tables[table], header + "".join(f"{coordinate} {values}\n" for coordinate in coordinates))

        analysis["direction"] = [2, -1, 0]
        positive = run(15)
        assert positive["status"] == "ok"
        record = positive["records"][0]
        assert "values" not in record["transport"]["seebeck"]
        assert record["open_circuit_thermal_conductivity_computed"]
        page = record["transport_analysis"]
        assert page["next_offset"] == 1
        assert page["total_zt"] is None
        assert page["rows"][0]["conductivity_s_m"] == pytest.approx(2.4)
        assert page["rows"][0]["power_factor_w_m_k2"] == pytest.approx(0.8e-6)
        assert page["rows"][0]["open_circuit_kappa_w_m_k"] == pytest.approx(0.50376)
        carrier_dos = tmp_path / "carrier-dos.csv"
        carrier_dos.write_text(
            "energy_ev,density_states_per_ev\n-2,1\n-1,1\n0,1\n1,1\n2,1\n"
        )
        analysis["carrier_dos"] = {
            "source": {
                "id": "carrier-dos", "path": carrier_dos.name,
                "source_sha256": hashlib.sha256(carrier_dos.read_bytes()).hexdigest(),
            },
            "volume_angstrom3": 10,
            "fermi_ev": 0,
            "spin_degeneracy": 2,
            "targets": [{
                "temperature_k": 300, "carrier_type": "electron", "concentration_cm3": 2e23,
            }],
        }
        dos_carrier = run(151)["records"][0]["transport_analysis"]["rows"][0]
        assert dos_carrier["carrier_type"] == "electron"
        assert dos_carrier["carrier_match_method"] == "exact"
        analysis.pop("carrier_dos")
        analysis.update(
            lattice_thermal_conductivity={
                "temperatures_k": [300, 350],
                "values_w_m_k": [2.0, 1.5],
                "unit": "W/m/K",
                "source": "phono3py:kappa.hdf5",
                "source_sha256": "a" * 64,
            },
            carrier_reference={
                "unit": "cm^-3",
                "source": "dos:Si_boltzdos.dat",
                "source_sha256": "b" * 64,
                "values": [
                    {
                        "chemical_potential_ev": 1,
                        "temperature_k": 300,
                        "carrier_type": "electron",
                        "concentration_cm3": 1e19,
                    },
                ],
            },
        )
        matched = run(15)["records"][0]["transport_analysis"]["rows"][0]
        assert matched["carrier_type"] == "electron"
        assert matched["carrier_concentration_cm3"] == pytest.approx(1e19)
        assert matched["total_zt"] is not None
        assert run(15)["records"][0]["transport_analysis"]["total_zt"] is None
        analysis.pop("lattice_thermal_conductivity")
        analysis.pop("carrier_reference")
        analysis.update(offset=1, encoding="csv")
        exported = run(16)
        assert exported["disk_hits"] == 1
        exported_page = exported["records"][0]["transport_analysis"]
        assert exported_page["next_offset"] is None
        (export_row,) = DictReader(StringIO(exported_page["csv"]))
        assert float(export_row["chemical_potential_ev"]) == 1.2
        assert float(export_row["open_circuit_kappa_w_m_k"]) == pytest.approx(0.50376)
        analysis.pop("direction")
        analysis.update(offset=0, encoding="json")
        row = run(17)["records"][0]["transport_analysis"]["rows"][0]
        assert row["open_circuit_kappa_tensor_w_m_k"][0] == pytest.approx([0.4982, 0.0152])
        assert row["open_circuit_kappa_tensor_w_m_k"][1] == pytest.approx([0.0152, 0.5868])
        positive_conductivity = (tmp_path / tables["conductivity"]["path"]).read_text()
        full_sigma = sigma.replace(
            "ElCond_xx ElCond_xy ElCond_yy ElCond_xz ElCond_yz ElCond_zz",
            "ElCond_xx ElCond_xy ElCond_xz ElCond_yx ElCond_yy ElCond_yz ElCond_zx ElCond_zy ElCond_zz",
        )
        bind(tables["conductivity"], full_sigma + "".join(
            f"{coordinate} 2 1 0 -1 4 0 0 0 0\n" for coordinate in coordinates
        ))
        args["analysis_batch"]["detail"] = True
        hall = run(18)["records"][0]
        assert hall["conductivity_dissipation"]["antisymmetric_rows"] == 4
        assert hall["conductivity_dissipation"]["row_counts"] == {"positive_definite": 4}
        assert hall["transport"]["conductivity"]["values"][0][1:4] == [1, 0, -1]
        assert hall["transport_analysis"]["rows"][0]["reduction_issue"] == "reciprocal_transport_coupling_unverified"
        bind(tables["conductivity"], positive_conductivity)
        args["analysis_batch"]["detail"] = False
        assert run(19)["records"][0]["transport_analysis"]["rows"][0] == row

        original_heat = (tmp_path / tables["heat_current_coefficient"]["path"]).read_text()
        saved_heat = tables.pop("heat_current_coefficient")
        missing = run(20)["records"][0]["transport_analysis"]["rows"][0]
        assert missing["reduction_issue"] == "heat_current_coefficient_unavailable"
        assert missing["power_factor_tensor_w_m_k2"] == row["power_factor_tensor_w_m_k2"]
        assert missing["open_circuit_kappa_tensor_w_m_k"] is None
        tables["heat_current_coefficient"] = saved_heat
        bind(saved_heat, heat + "".join(f"{coordinate} 0 0 0 0 0 0\n" for coordinate in coordinates))
        indefinite = run(21)["records"][0]["transport_analysis"]["rows"][0]
        assert indefinite["reduction_issue"] == "indefinite_open_circuit_thermal_dissipation"
        assert indefinite["open_circuit_kappa_tensor_w_m_k"] is None
        bind(saved_heat, original_heat)
        assert run(22)["records"][0]["transport_analysis"]["rows"][0] == row
        (tmp_path / saved_heat["path"]).write_text(original_heat.replace(".5 .02", ".9 .02"))
        corrupted = run(23)["records"][0]
        assert corrupted["response_status"] == "partial"
        assert corrupted["issues"]["heat_current_coefficient"] == "source_hash_mismatch"
        assert corrupted["transport_tables"]["heat_current_coefficient"] == saved_heat
        assert corrupted["transport_analysis"]["rows"][0] == missing
        bind(saved_heat, original_heat)
        assert run(24)["records"][0]["transport_analysis"]["rows"][0] == row
        args["analysis_batch"]["persistent_cache"] = False
        assert run(25)["records"][0]["transport_analysis"]["rows"][0] == row
    finally:
        proc.kill()
        proc.wait()


def test_boltzwann_rotated_tensors_and_degenerate_dissipation():
    import numpy as np
    from chem_compute_vasp.electronic_transport_tensors import dissipation, reciprocal_reduction

    sigma = np.diag([2., 4., 3.])
    coupling = np.array([[.002, .004, 0], [.004, .012, .001], [0, .001, .006]])
    seebeck = np.linalg.solve(sigma, coupling)
    heat = np.diag([.5, .6, .7])
    rotation = np.array([[.6, 0, -.8], [0, 1, 0], [.8, 0, .6]])
    power, kappa, issue = reciprocal_reduction(sigma, seebeck, heat, 300.)
    rotated_power, rotated_kappa, rotated_issue = reciprocal_reduction(
        *(rotation @ tensor @ rotation.T for tensor in (sigma, seebeck, heat)), 300.,
    )
    assert issue is None and rotated_issue is None
    np.testing.assert_allclose(rotated_power, rotation @ power @ rotation.T, atol=1e-18)
    np.testing.assert_allclose(rotated_kappa, rotation @ kappa @ rotation.T, atol=1e-15)
    direction = np.array([2., -1., 3.]) / np.sqrt(14)
    rotated = rotation @ direction
    assert rotated @ rotated_kappa @ rotated == pytest.approx(direction @ kappa @ direction)
    for smallest, expected in (
        (-.1, "indefinite"), (-1e-10, "negative_within_roundoff"),
        (0, "singular_or_unresolved"), (1e-4, "positive_definite"),
    ):
        tensor = rotation @ np.diag([1, 1, smallest]) @ rotation.T
        np.testing.assert_allclose(dissipation(tensor)[1], smallest / abs(tensor).max(), atol=1e-15)
        assert dissipation(tensor)[0].item() == expected


def test_boltzwann_selective_cache_and_concurrent_recovery(tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256

    from chem_compute_vasp.electronic_bands import batch

    from chem_compute_vasp import electronic_transport

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    cache = load_mcp_module("servers.electronic_cache").ElectronicCache()

    def bind(name, text):
        path = tmp_path / name
        path.write_text(text)
        return {"id": name, "path": name, "source_sha256": sha256(path.read_bytes()).hexdigest()}

    sample = bind("Si.wpout", """| Relaxation Time (fs) : 10 |
  k-grid used for band interpolation in BoltzWann: 14x14x14
  > NOTE! Using the 2D version for the Seebeck coefficient,
  >       where the non-periodic direction is y.
| Minimum Value of Chemical Potential (eV) : 1 |
| Maximum Value of Chemical Potential (eV) : 1 |
| Step size for Chemical Potential (eV) : .2 |
| Minimum Value of Temperature (K) : 300 |
| Maximum Value of Temperature (K) : 300 |
| Step size for Temperature (K) : 50 |
Number of electrons per state: 2
Transport properties calculated.
""")
    sample["kind"] = "boltzwann"
    sample["transport_tables"] = {}
    previous_log_cache = ["boltzwann_log.v2", sample["source_sha256"], ".wpout"]
    cache.get(previous_log_cache, lambda: json.dumps({"tau_fs_precise": 10, "mu_min": 1, "mu_max": 1,
                                                       "mu_step": .2, "temperature_min": 300,
                                                       "temperature_max": 300, "temperature_step": 50,
                                                       "completed": True}))
    for quantity, (prefix, axes, _) in electronic_transport._TABLES.items():
        text = "# Mu(eV) Temp(K) " + " ".join(f"{prefix}_{axis}" for axis in axes) + "\n"
        text += "1 300 " + " ".join(str(i) for i in range(len(axes))) + "\n"
        sample["transport_tables"][quantity] = bind("Si" + electronic_transport._SUFFIX[quantity], text)
    counts = []
    original = electronic_transport.output_table

    def tracked(path, quantity):
        counts.append(quantity)
        return original(path, quantity)

    monkeypatch.setattr(electronic_transport, "output_table", tracked)
    options = {"samples": [sample], "detail": True}

    def run(_=None):
        return batch(tmp_path, options, cache=cache)

    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = list(pool.map(run, range(2)))
    assert one["records"] == two["records"]
    assert one["records"][0]["interpolated_k_grid_as_reported"] == [14, 14, 14]
    assert one["records"][0]["two_dimensional_nonperiodic_axis_as_reported"] == "y"
    assert sorted(counts) == sorted(electronic_transport._TABLES)
    counts.clear()
    assert run()["records"] == one["records"] and counts == []
    sigma = sample["transport_tables"]["conductivity"]
    text = (tmp_path / sigma["path"]).read_text()
    sigma.update(bind(sigma["path"], text.replace("1 300 0 1", "1 300 9 1")))
    changed = run()
    assert counts == ["conductivity"]
    assert changed["records"][0]["transport"]["conductivity"]["values"][0][0] == 9
    assert changed["records"][0]["transport"]["seebeck"] == one["records"][0]["transport"]["seebeck"]
    counts.clear()
    table_key = ["boltzwann_table.v2", "seebeck", sample["transport_tables"]["seebeck"]["source_sha256"], ".dat"]
    (cache.directory / (cache.key_digest(table_key) + ".json")).write_text("{interrupted")
    # A renamed log invalidates the outer record while preserving table identities.
    sample.update(bind("other.wpout", (tmp_path / "Si.wpout").read_text()))
    recovered = run()
    assert counts == ["seebeck"]
    assert not recovered["records"][0]["same_seed_names"]
    assert recovered["records"][0]["transport"] == changed["records"][0]["transport"]
    assert all(json.loads(path.read_text()) for path in cache.directory.glob("*.json"))


def test_boltzwann_long_grid_shift_is_rejected_through_mcp(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="boltzwann_tables")
    args["workdir"] = str(tmp_path)
    args["analysis_batch"].pop("persistent_cache", None)
    sample = args["analysis_batch"]["samples"][0]
    sample.pop("transport_analysis", None)
    controls = """| Relaxation Time (fs) : 10 |
| Minimum Value of Chemical Potential (eV) : 0 |
| Maximum Value of Chemical Potential (eV) : 1001 |
| Step size for Chemical Potential (eV) : 1 |
| Minimum Value of Temperature (K) : 300 |
| Maximum Value of Temperature (K) : 300 |
| Step size for Temperature (K) : 50 |
Number of electrons per state: 2
Transport properties calculated.
"""

    def write(reference, content):
        data = content.encode()
        (tmp_path / reference["path"]).write_bytes(data)
        reference["source_sha256"] = hashlib.sha256(data).hexdigest()

    write(sample, controls)
    for quantity, (prefix, axes, _) in {
        "conductivity": ("ElCond", ("xx", "xy", "yy", "xz", "yz", "zz"), ""),
        "seebeck": ("Seebeck", ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"), ""),
        "heat_current_coefficient": ("Kappa", ("xx", "xy", "yy", "xz", "yz", "zz"), ""),
    }.items():
        reference = sample["transport_tables"][quantity]
        header = "# Mu(eV) Temp(K) " + " ".join(f"{prefix}_{axis}" for axis in axes) + "\n"
        zeros = (
            "2 0 3 0 0 4"
            if quantity == "conductivity"
            else "0.001 0 0 0 0.001 0 0 0 0.001"
            if quantity == "seebeck"
            else "1 0 1 0 0 1"
        )
        rows = [f"{mu} 300 {zeros}" for mu in range(1002)]
        write(reference, header + "\n".join(rows) + "\n")

    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)

        def run(index):
            return call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)["result"]

        accepted = run(4)
        assert accepted["status"] == "ok", accepted["errors"]
        assert accepted["records"][0]["table_rows"] == 1002
        reference = sample["transport_tables"]["conductivity"]
        content = (tmp_path / reference["path"]).read_text()
        rows = content.splitlines()
        rows[1001] = rows[1001].replace("1000 300", "1000.1 300")
        write(reference, "\n".join(rows) + "\n")
        rejected = run(5)
        assert rejected["status"] == "partial"
        assert rejected["records"][0]["issues"]["conductivity"] == "boltzwann_grid_incomplete_or_inconsistent"
        write(reference, content)
        recovered = run(6)
        assert recovered["records"][0] == accepted["records"][0]
    finally:
        server.kill()
        server.wait()


def test_boltzwann_large_log_controls_are_streamed(tmp_path):
    import tracemalloc

    from chem_compute_vasp.electronic_transport import run_controls

    path = tmp_path / "large.wpout"
    filler = "unrelated iterative diagnostic value 123.456789\n"
    content = filler * 100_000 + """| Relaxation Time (fs) : 10 |
| Minimum Value of Chemical Potential (eV) : 1 |
| Maximum Value of Chemical Potential (eV) : 1 |
| Step size for Chemical Potential (eV) : .2 |
| Minimum Value of Temperature (K) : 300 |
| Maximum Value of Temperature (K) : 300 |
| Step size for Temperature (K) : 50 |
Transport properties calculated.
"""
    path.write_text(content)
    tracemalloc.start()
    controls = run_controls(path)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert controls["tau_fs"] == 10
    assert controls["completed"]
    assert peak < len(content.encode()) // 2


def test_many_body_input_skill_example_stdio(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="many_body_input_review")
    args["workdir"] = str(tmp_path)
    sample = args["analysis_batch"]["samples"][0]
    context = sample["input_context"]

    def source(name, data):
        (tmp_path / name).write_bytes(data)
        return {"id": name, "path": name, "source_sha256": hashlib.sha256(data).hexdigest()}

    sample.update(source("INCAR", b"ALGO=BSE\nNBANDSO=4\nNBANDSV=8\nOMEGAMAX=18\n"))
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        properties = schema["properties"]["analysis_batch"]["properties"]["samples"]["items"]["properties"]
        assert "many_body_input" in properties["kind"]["enum"]
        assert properties["input_context"]["properties"]["vasp_version"]["type"] == "string"

        def run(index):
            receipt = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)
            assert receipt["handler_executed"], receipt.get("error")
            return receipt["result"]

        absent = run(4)["records"][0]
        assert absent["required_artifact_roles"] == ["wavecar", "waveder", "screened_kernel"]
        assert absent["issues"]["screened_kernel"] == "required_input_evidence_missing"
        assert absent["incar_controls"]["NBANDSO"] == 4
        context["artifacts"] = {
            "wavecar": source("WAVECAR", b"wave fixture"),
            "waveder": source("WAVEDER", b"derivative fixture"),
            "screened_kernel": source("W0001.tmp", b"diagonal fixture"),
        }
        diagonal = run(5)["records"][0]
        assert diagonal["issues"]["screened_kernel"] == "full_screened_kernel_required_for_nonbulk"
        context["artifacts"]["screened_kernel"] = source("WFULL0001.tmp", b"full fixture")
        restored = run(6)["records"][0]
        assert restored["issues"] == {"kernel_coverage": "screened_kernel_qpoint_coverage_unverified"}
        assert restored["artifact_compatibility"] == "unverified"
        (tmp_path / "WAVECAR").write_bytes(b"bad revision")
        assert run(7)["errors"][0]["reason"] == "source_hash_mismatch"
        source("WAVECAR", b"wave fixture")
        assert run(8)["records"][0] == restored
        context.pop("artifacts")
        context["system"] = "insulator"
        sample.update(source("INCAR", b"ALGO=EVGW0\nNELMGW=4\n"))
        current = run(9)["records"][0]
        assert current["method_evidence"]["route"] == "single_step_available"
        assert current["iteration_control_tag"] == "NELMGW"
        context["vasp_version"] = "6.2"
        old = run(10)["records"][0]
        assert old["method_evidence"]["route"] == "two_step_review"
        assert old["iteration_control_tag"] == "NELM"
        assert "iteration_control" in old["issues"]
    finally:
        server.kill()
        server.wait()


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

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    bse = (
        '<modeling><generator><i name="version">6.4.3</i></generator>'
        '<parameters><i name="ALGO">BSE</i><i name="NBANDSO">4</i><i name="NBANDSV">8</i></parameters>'
        '<varray name="opticaltransitions"><v>3.0 0</v><v>3.1 2</v></varray></modeling>'
    )
    qp = (
        "k-point 1 : 0 0 0\n band No. KS-energies QP-energies sigma(KS) V_xc(KS) V^pw_x(r,r') Z occupation Imag(sigma)\n\n"
        " 4 -2.0D+0 -1.8 -2.6 -1.5 -3.7 0.8 2.0 0.07\n 5 1.0 1.9 0.1 0.3 0.4 0.9 0.0 0.01\n"
    )
    method = (
        " vasp.6.4.3 05Jul24\n ALGO = EVGW0\n NELMGW = 2\nQP shifts <psi_nk| G(iteration)W_0 |psi_nk>: iteration 1\n"
        "for sc-GW calculations column KS-energies equals QP-energies in previous step\n"
    )
    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="gw_bse_readback")
    args["workdir"] = str(tmp_path)
    assert [entry["kind"] for entry in args["analysis_batch"]["samples"]] == ["bse", "gw"]
    iteration = args["analysis_batch"]["samples"][1]["gw_iteration"]
    second_iteration = method.replace("iteration 1", "iteration 2") + qp.replace("KS-energies", "old QP-enery")
    samples = []
    for filename, kind, content in (
        ("bse.xml", "bse", bse),
        ("ip.xml", "bse", bse.replace(">BSE<", ">Normal<")),
        ("gw.out", "gw", method + qp + qp.replace("k-point 1 : 0 0 0", "k-point 2 : .5 0 0")),
        ("repeat.out", "gw", qp + qp),
        ("truncated.out", "gw", qp + qp.replace("k-point 1", "k-point 2").rsplit(" 5", 1)[0]),
        ("mixed.out", "gw", method + qp + method.replace("iteration 1", "iteration 2") + qp.replace("k-point 1", "k-point 2")),
        ("selected.out", "gw", method + qp + second_iteration),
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
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 20)["servers"]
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
            args["analysis_batch"].update(samples=samples[:6], detail=detail)
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "electronic-post",
                    "tool": "sumo_band_dos_render",
                    "arguments": args,
                },
                3 + int(detail),
            )
            result = response["result"]
            assert [e["reason"] for e in result["errors"]] == [
                "bse_or_time_dependent_algorithm_not_verified",
                "repeated_qp_table_select_one_run",
                "incomplete_qp_blocks",
                "mixed_gw_iterations",
            ]
            bse_record, gw_record = result["records"]
            assert bse_record["lowest_reported_transition_ev"] == 3.0
            assert bse_record["convergence_status"] == {"electronic": "not_assessed", "optical_basis": "not_assessed"}
            assert bse_record["scientific_qualification"] == "not_established"
            assert bse_record["energy_reference"] == "excitation_energy"
            assert bse_record["vasp_version"] == "6.4.3"
            assert bse_record["method_evidence"]["effective_parameters_as_stored"]["NBANDSO"] == "4"
            assert bse_record["optical_gap_ev"] is None
            assert gw_record["convergence_status"] == {"electronic": "not_assessed", "qp_coverage": "not_assessed"}
            assert gw_record["scientific_qualification"] == "not_established"
            assert gw_record["parsed_blocks"] == 2 and not gw_record["coverage_verified"]
            assert gw_record["method_evidence"] == {"algorithm": "EVGW0", "family": "gw", "iteration": 1}
            if detail:
                assert bse_record["transitions"][1]["oscillator_strength_as_stored"] == 2.0
                assert gw_record["quasiparticles"][0]["correction_ev"] == pytest.approx(0.2)
                assert gw_record["quasiparticles"][0]["renormalization_factor"] == 0.8
                assert gw_record["quasiparticles"][1]["occupation_as_stored"] == 0
                assert gw_record["kpoint_blocks"][1]["coordinate_as_stored"] == [0.5, 0, 0]
            else:
                assert "transitions" not in bse_record and "quasiparticles" not in gw_record and "kpoint_blocks" not in gw_record
        selected = dict(samples[6], gw_iteration=iteration)
        args["analysis_batch"].update(samples=[samples[0], selected], detail=True)

        def replay(index):
            return call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)["result"]

        recovered = replay(23)
        assert not recovered["errors"]
        gw_record = recovered["records"][1]
        assert gw_record["vasp_version"] == "6.4.3"
        assert gw_record["reported_controls"]["NELMGW"] == 2
        assert gw_record["correction_reference"] == "reported_ks_column"
        selected["gw_iteration"] = 2
        second = replay(24)["records"][1]
        assert second["correction_reference"] == "previous_qp"
        assert second["quasiparticles"][0]["ks_ev"] is None
        assert second["quasiparticles"][0]["baseline_energy_ev"] == -2
        selected["gw_iteration"] = 3
        assert replay(25)["errors"][0]["reason"] == "requested_gw_iteration_missing"
        selected["gw_iteration"] = iteration
        assert replay(26)["records"] == recovered["records"]
        name = "polarized.OUTCAR"
        spin_up = " spin component 1\n" + qp
        spin_down = " spin component 2\n" + qp
        spin_control = method + " ISPIN = 2; NKPTS = 1\n"

        def bind_spin(payload):
            (tmp_path / name).write_text(payload)
            args["analysis_batch"]["samples"] = [{
                "id": name, "kind": "gw", "path": name,
                "source_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "gw_iteration": iteration,
            }]

        bind_spin(spin_control + spin_up + spin_down)
        channels = replay(27)["records"][0]["spin_evidence"]
        assert channels["printed_channels"] == [1, 2] and channels["issues"] == []
        bind_spin(spin_control + spin_up + spin_down.replace("1 : 0 0 0", "1 : .5 0 0"))
        assert replay(28)["records"][0]["spin_evidence"]["issues"] == ["collinear_qp_kpoint_grids_unmatched"]
        bind_spin(spin_control + spin_up)
        assert replay(29)["records"][0]["spin_evidence"]["issues"] == ["collinear_qp_spin_coverage_incomplete"]
        bind_spin(spin_control + spin_up + spin_down)
        assert replay(30)["records"][0]["spin_evidence"] == channels
        matched_bse = dict(samples[0], direct_gap_ev=3.5, direct_gap_source="bands:direct-gap")
        args["analysis_batch"].update(samples=[matched_bse], detail=True)
        matched_record = replay(31)["records"][0]
        assert matched_record["optical_gap_ev"] == pytest.approx(3.5)
        assert matched_record["binding_energy_ev"] == pytest.approx(0.5)
        invalid = dict(samples[0], direct_gap_ev=2.5, direct_gap_source="bands:direct-gap")
        args["analysis_batch"]["samples"] = [invalid]
        assert replay(32)["errors"][0]["reason"] == "bse_transition_above_direct_gap_required"
        bound_args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render",
                                   case="bse_with_gw_direct_gap")
        sample = bound_args["analysis_batch"]["samples"][0]
        companion = sample["direct_gap_gw"]
        flags = '<i name="ISPIN">1</i><i name="LSORBIT">F</i><i name="LNONCOLLINEAR">F</i>'
        kpoints = '<kpoints><varray name="kpointlist"><v>0 0 0</v></varray></kpoints>'
        revised_bse = bse.replace("</parameters>", flags + "</parameters>" + kpoints)
        revised_gw = method + " ISPIN = 1; NKPTS = 1; LSORBIT = F; LNONCOLLINEAR = F\n" + qp

        def bind(ref, content):
            (tmp_path / ref["path"]).write_text(content)
            ref["source_sha256"] = hashlib.sha256(content.encode()).hexdigest()

        bind(sample, revised_bse)
        bind(companion, revised_gw)
        args["analysis_batch"] = bound_args["analysis_batch"]
        record = replay(33)["records"][0]
        assert record["direct_gap_evidence"]["direct_gap_ev"] == pytest.approx(3.7)
        assert record["binding_energy_ev"] == pytest.approx(.7)
        assert record["bright_binding_energy_ev"] == pytest.approx(.6)
        assert record["binding_energy_status"] == "sampled_qp_gap_difference"
        bind(companion, revised_gw.replace("1 : 0 0 0", "1 : .5 0 0"))
        mismatch = replay(34)["records"][0]
        assert mismatch["transitions"] == record["transitions"]
        assert mismatch["binding_energy_ev"] is None
        assert mismatch["issues"] == {"direct_gap_gw": "bse_gw_pair_kpoint_mismatch"}
        companion["source_sha256"] = "0" * 64
        corrupted = replay(35)["records"][0]
        assert corrupted["issues"] == {"direct_gap_gw": "source_hash_mismatch"}
        assert corrupted["lowest_bright_transition_ev"] == 3.1
        bind(companion, revised_gw)
        assert replay(36)["records"][0] == record
    finally:
        server.kill()
        server.wait()


def test_spin_constraints_and_mesh_from_xml_followup(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar
    from test_electronic_adsorption import xml

    def source(name, content):
        path = tmp_path / name
        path.write_text(content)
        return dict(id=name, path=name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    spin = (
        '<incar><v name="MAGMOM">4 -1</v><v type="int" name="LDAUL">2 -1</v>'
        '<v name="LDAUU">4.0 0.0</v><v name="LDAUJ">0.0 0.0</v>'
        '<i type="logical" name="LDAU">T</i></incar>'
    )
    selective = '<varray type="logical" name="selective"><v>F T F</v><v>T T T</v></varray>'
    raw = (
        xml(["Fe", "O"], -3, 1)
        .replace("<incar/>", spin)
        .replace('name="ISPIN">1', 'name="ISPIN">2')
        .replace('name="LDAU">F', 'name="LDAU">T')
        .replace("</structure>", selective + "</structure>", 1)
        .replace("<v>.5 .5 .5</v>", "<v>.5 .2 .5</v>", 1)
    )
    parent = source("relaxed.xml", raw)
    potential = source(
        "POTCAR",
        "".join(f"TITEL = PAW_PBE {s} 2005\nVRHFIN = {s}: s1\nEnd of Dataset\n" for s in ["Fe", "O"]),
    )
    request = dict(
        target="scf", mesh=[1, 4, 4], directory="03_计算/spin",
        periodic_boundary_flags=[False, True, True], potcar=potential,
    )
    samples = [
        dict(parent, next=request),
        dict(parent, id="bad-mesh", next=dict(request, directory="03_计算/bad", mesh=[4, 4, 1])),
    ]
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as server:
        initialize_mcp(server)
        response = call_mcp_tool(
            server, "chem_compute_call_tool",
            dict(server="electronic-post", tool="electronic_prepare_followup",
                 arguments=dict(workdir=str(tmp_path), execute=True, analysis_batch=dict(samples=samples))),
            3,
        )["result"]
    assert response["ready_inputs"] == 1, response
    records = {row["id"]: row["preparation"] for row in response["records"]}
    assert "vacuum_axis_a_requires_one_point_zero_shift" in records["bad-mesh"]["blockers"]
    assert not (tmp_path / "03_计算/bad").exists()
    dest = tmp_path / request["directory"]
    structure = Poscar.from_file(dest / "POSCAR", check_for_potcar=False)
    assert structure.site_symbols == ["Fe", "O"]
    assert [list(row) for row in structure.selective_dynamics] == [[False, True, False], [True] * 3]
    assert structure.structure.frac_coords[1].tolist() == [.5, .5, .5]
    assert Kpoints.from_file(dest / "KPOINTS").kpts == [(1, 4, 4)]
    incar = Incar.from_file(dest / "INCAR")
    assert incar["MAGMOM"] == [4, -1] and incar["ISPIN"] == 2
    assert incar["LDAUU"] == [4, 0] and incar["LDAUL"] == [2, -1]
    assert incar["IVDW"] == 11


def test_fixed_density_scf_reference_through_compute(tmp_path):
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_electronic_adsorption import xml

    def source(name, content):
        path = tmp_path / name
        path.write_text(content)
        return dict(id=name, path=name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    base = xml(["H", "H"], -2, 1)
    eigen = (
        '<eigenvalues><array><set><set comment="spin 1">'
        '<set comment="kpoint 1"><r>1 1</r><r>3 0</r></set>'
        '<set comment="kpoint 2"><r>0 1</r><r>4 0</r></set>'
        '</set></set></array></eigenvalues>'
    )
    parent = base.replace('name="efermi">0', 'name="efermi">2')
    band = (
        base.replace('name="efermi">0', 'name="efermi">7')
        .replace('name="ICHARG">2', 'name="ICHARG">11')
        .replace("</parameters>", '<i type="int" name="NBANDS">2</i></parameters>')
        .replace('name="kpointlist"><v>0 0 0</v>', 'name="kpointlist"><v>0 0 0</v><v>.5 0 0</v>')
        .replace('name="weights"><v>1</v>', 'name="weights"><v>.5</v><v>.5</v>')
        .replace("</calculation>", eigen + "</calculation>")
    )

    def field(text, value):
        return text.replace(
            "<incar/>",
            '<incar><i type="logical" name="LDIPOL">T</i><i type="int" name="IDIPOL">3</i>'
            f'<i name="EFIELD">{value}</i></incar>',
        )

    sample = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="scf_fermi")
    args = sample["arguments"]
    args["workdir"] = str(tmp_path)
    samples = args["analysis_batch"]["samples"]
    row = samples[0]
    row.update(source("bands.xml", band), scf=source("scf.xml", parent))
    samples.extend([
        dict(source("atomic", band.replace('name="ICHARG">11', 'name="ICHARG">12')), scf=row["scf"]),
        dict(source("field", field(band, 0.2)), scf=source("field-scf", field(parent, 0.1))),
        dict(source("alias", band), scf=source("alt-scf", parent.replace('name="ENMAX"', 'name="ENCUT"'))),
        source("unmatched", band),
    ])
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as server:
        initialize_mcp(server)
        result = call_mcp_tool(server, "chem_compute_call_tool", sample, 3)["result"]
    observed = {r["id"]: r for r in result["records"]}
    assert observed["bands.xml"]["path_verified"]
    for key in ("bands.xml", "alias"):
        assert observed[key]["fermi_ev"] == 2 and observed[key]["edges"]["gap_ev"] == 2
    assert observed["unmatched"]["edges"]["type"] == "unknown"
    assert {r["id"]: r["reason"] for r in result["errors"]} == {
        "atomic": "atomic_superposition_not_scf_charge", "field": "scf_method_mismatch",
    }

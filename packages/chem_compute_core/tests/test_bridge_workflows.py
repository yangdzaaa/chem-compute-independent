from copy import deepcopy

import numpy as np
import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_bridge_snapshots import item as observation
from test_campaign_periodic_handoff import assessment, linked, request
from test_kinetics_inference import problem as problem
from test_periodic_neb_handoff import receipt as neb_receipt


def task(key, handoff, family="microkinetics", **fields):
    return dict(task_id=key, task_family=family, gate_status="PASS", handoff=handoff, **fields)


def test_fit_pause_review_and_forward_replay(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    call = "chem_compute_campaign_plan_followups"
    options = dict(
        task_family="bridge_batch",
        changes_only=True,
        batch_ref="fit",
        project_id="test",
        source_ref="analytical",
        detail_ids=["fit", "predict"],
    )

    def batch(**parts):
        process = start_mcp_server("compute")
        try:
            initialize_mcp(process)
            assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
            schema = call_mcp_tool(
                process,
                "chem_compute_list_tools",
                dict(
                    server="chem-compute",
                    tool=call,
                    detail="full",
                ),
                2,
            )
            assert schema["tools"][0]["inputSchema"]
            return call_mcp_tool(process, call, dict(task=options | parts), 3)
        finally:
            process.terminate()
            process.communicate(timeout=10)

    parent = task("fit", dict(model="fit_kinetics", document=problem, max_forward_solves=1))
    child = task(
        "predict",
        dict(model="open", time_s=0.02),
        depends_on=["fit"],
        fit_from_task=dict(
            task_id="fit", condition_id="withheld", max_validation_weighted_rmse=1e-4
        ),
    )
    paused = batch(items=[child, parent, observation("other")])
    assert paused["pending"] == 1
    assert paused["details"]["predict"]["status"] == "BLOCK"
    assert paused["details"]["predict"]["caveats"] == [
        "dependency_failed_or_missing:['fit'] pending:['fit']"
    ]
    token = paused["snapshot_token"]
    warm = batch(since_token=token, changes=[])
    assert "details" in warm, warm
    assert warm["details"]["fit"] == paused["details"]["fit"]
    assert warm["solver_invocations"] == 0
    fixed = deepcopy(parent)
    fixed["handoff"]["max_forward_solves"] = 20000
    result = batch(since_token=token, changes=[fixed], resume_ids=["fit"])
    assert result["status"] == "ok", result["details"]["predict"]
    out = result["details"]["predict"]["required_followups"][0]
    assert out["fit_evidence"]["condition_id"] == "withheld"
    assert (
        out["fit_evidence"]["parameters_ev"]
        == result["details"]["fit"]["required_followups"][0]["parameter_values_ev"]
    )
    condition = next(row["network"] for row in problem["conditions"] if row["id"] == "withheld")
    assert out["species"]["X*"]["g_ev"] == pytest.approx(
        condition["species"]["X*"]["g_ev"] + out["fit_evidence"]["parameters_ev"]["surface_g"]
    )
    assert result["solver_invocations"] == 2 and result["reused"] == 1
    bad = deepcopy(child)
    bad["fit_from_task"]["max_validation_weighted_rmse"] = -1.0
    rejected = batch(since_token=result["snapshot_token"], changes=[bad])
    assert rejected["failed"] == 1 and rejected["reused"] == 2


def _md_receipt(process, workdir):
    mdtraj = pytest.importorskip("mdtraj")
    top = workdir / "top.gro"
    top.write_text(
        "sample\n3\n    1ELE     PT    1   0.000   0.000   0.000\n"
        "    2MOL      C    2   0.100   0.100   0.100\n"
        "    2MOL      N    3   0.200   0.100   0.100\n 5 5 5\n"
    )
    path = workdir / "samples.xtc"
    times = np.arange(6, dtype=np.float32)
    coords = np.zeros((6, 3, 3), np.float32)
    coords[:, 1, 2] = np.where(times % 3 == 0, 0.4, 0.1)
    coords[:, 2, 2] = 0.15
    with mdtraj.open(str(path), "w") as stream:
        stream.write(
            coords,
            time=times,
            step=times.astype(np.int32),
            box=np.repeat((5 * np.eye(3, dtype=np.float32))[None], len(times), axis=0),
        )
    named = dict(server="md-analysis", tool="md_analysis_interface")
    listing = call_mcp_tool(process, "chem_compute_list_tools", dict(named, detail="full"), 3)
    assert listing["tools"][0]["inputSchema"]
    payload = call_mcp_tool(
        process,
        "chem_compute_call_tool",
        dict(
            named,
            arguments=dict(
                topology=str(top),
                paths=[str(path)],
                seed=1,
                discard_ps=0,
                stride=1,
                block_frames=2,
                extract=list(range(6)),
                surface=[0],
                carbon=[1],
                nitrogen=[2],
                edges_nm=[0.0, 0.25, 0.5],
                joint_blocks=True,
            ),
        ),
        4,
    )
    assert payload["status"] == "ok", payload
    return dict(
        result=payload["result"],
        paths=[str(path)],
        topology=str(top),
        sampling_ref="fixture",
        temperature_k=300.0,
        symbols=["Pt", "C", "N"],
        particle_ids=[1, 2, 3],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
    )


def _spatial_task(predictor, frame):
    rates = [
        ("tsC", "*", "C*"),
        ("tsN", "*", "N*"),
        ("COout", "C*", "*"),
        ("NH3out", "N*", "*"),
        ("C_hop", "C*", "C_bridge*"),
    ]
    doc = dict(
        network=dict(site_type_pools={"top": "M"}, evidence_kind="synthetic"),
        lattice=dict(
            mode="explicit", source=frame, sites=[dict(id="L", site_type="top", initial="*")]
        ),
        site_types={"top": ["*", "C*", "N*", "C_bridge*"]},
        rules=[
            dict(
                id=ts,
                roles=[dict(site_type="top", before=left, after=right)],
                rate=dict(
                    mode="open_network",
                    ts=ts,
                    factor_per_assignment=1.0,
                    mapping_source="one site per assignment",
                ),
            )
            for ts, left, right in rates
        ],
        seeds=[1, 2, 3, 4],
        equilibration_s=2.0,
        end_time_s=20.0,
    )
    return task(
        "spatial",
        dict(model="lattice_kmc", document=doc, options=dict(event_budget=10000)),
        depends_on=[predictor],
        spatial_from_task=dict(
            task_id=predictor,
            frame_ref=frame,
            site_particle_ids={"L": 1},
            mapping_ref="fixture",
        ),
    )


def test_source_joint_MD_to_mean_field_and_spatial(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    call = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                server="chem-compute",
                tool=call,
            ),
            2,
        )["tools"]
        md = _md_receipt(process, tmp_path)
        parent = task("frame", request(md), "md_interface")
        view = call_mcp_tool(process, call, dict(task=parent), 5)
        assert view["status"] == "ok", view
        vasp = view["required_followups"][0]["vasp"]
        parent["handoff"]["vasp_result"] = assessment(vasp)
        net = linked(md, vasp)
        report = neb_receipt()
        net["species"]["C_bridge*"] = dict(net["species"]["C*"], g_ev=0.21)
        net["initial"]["C_bridge*"] = 0.0
        hop = dict(
            net["steps"][0],
            ts="C_hop",
            connectivity_evidence=report["qualification_id"],
            reactants={"C*": 1},
            products={"C_bridge*": 1},
            neb=dict(
                report=report,
                method_version="1",
                reference_state="solution-1M",
                tolerance_ev=1e-5,
                initial="C*",
                final="C_bridge*",
            ),
        )
        del hop["forward_barrier_ev"]
        net["steps"].append(hop)
        net["sample_times_s"] = [2.0]
        del net["md_analysis"]
        del net["periodic_state"]["selection"], net["periodic_state"]["assessment"]
        mean = task("mean", net, depends_on=["frame"], md_from_task_id="frame")
        spatial = _spatial_task("mean", vasp["frame_ref"])
        options = dict(
            task_family="bridge_batch",
            items=[spatial, mean, parent],
            detail_ids=["mean", "spatial"],
        )
        result = call_mcp_tool(process, call, dict(task=options), 6)
        assert result["status"] == "ok", result["details"]["spatial"].get("caveats")
        compared = result["details"]["spatial"]["required_followups"][0]["mean_field_comparison"]
        assert compared["window_s"] == [2.0, 20.0]
        assert set(compared["kmc_flux_per_site_s"]) == {"Cout", "Nout"}
        assert compared["joint_exposure"]["occupied_fraction"] == pytest.approx(2 / 3)
        assert compared["neb_qualifications"] == {"C_hop": report["qualification_id"]}
        solved = result["details"]["mean"]["required_followups"][0]
        mapped_rate = next(row for row in solved["rates"] if row["ts"] == "C_hop")
        assert mapped_rate["neb_evidence"]["qualification_id"] == report["qualification_id"]
        by_rule = {
            row["rule_id"]: row
            for row in result["details"]["spatial"]["required_followups"][0]["rates"]
        }
        assert by_rule["C_hop"]["forward_s_inv"] == pytest.approx(mapped_rate["forward_s_inv"])
        missing = deepcopy(options)
        missing["items"][0]["spatial_from_task"]["site_particle_ids"]["L"] = 2
        blocked = call_mcp_tool(process, call, dict(task=missing), 7)
        assert blocked["details"]["spatial"]["caveats"] == [
            "spatial_site_particle_mapping_mismatch"
        ]
        changed_window = deepcopy(options)
        changed_window["items"][0]["handoff"]["document"]["equilibration_s"] = 3.0
        mismatch = call_mcp_tool(process, call, dict(task=changed_window), 8)
        assert mismatch["details"]["spatial"]["caveats"] == [
            "spatial_bridge_requires_MKM_sample_at_window_start"
        ]
        changed_window["items"][1]["handoff"]["sample_times_s"] = [3.0]
        matched = call_mcp_tool(process, call, dict(task=changed_window), 9)
        assert matched["status"] == "ok", matched["details"]["spatial"].get("caveats")

        durable = dict(
            options, batch_ref="spatial", project_id="fixture", source_ref="XTC", changes_only=True
        )
        short = deepcopy(spatial)
        short["handoff"]["options"]["event_budget"] = 1
        durable["items"] = [short, mean, parent]
        paused = call_mcp_tool(process, call, dict(task=durable), 10)
        assert paused["pending"] == 1 and paused["failed"] == 0
        token = paused["snapshot_token"]
        del durable["items"]
        resumed = call_mcp_tool(
            process,
            call,
            dict(task=dict(durable, since_token=token, changes=[spatial], resume_ids=["spatial"])),
            11,
        )
        assert resumed["status"] == "ok", resumed["details"]["spatial"].get("caveats")
        assert (
            resumed["details"]["spatial"]["required_followups"][0]["mean_field_comparison"]
            == compared
        )
        md["result"]["joint_blocks"]["blocks"][0]["last_step"] += 1
        broken = call_mcp_tool(process, call, dict(task=options), 12)
        assert broken["failed"] == 3
    finally:
        process.terminate()
        process.communicate(timeout=10)

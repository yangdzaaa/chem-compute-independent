"""Archived multi-product endpoints, not a fitted crossing between samples."""

import csv
import math
from copy import deepcopy

import pytest
from _mcp_router_helpers import load_mcp_module
from scipy.constants import Boltzmann, elementary_charge
from test_kinetic_conditions import redox


def test_overlay_matches_weighted_split_and_native_conditions(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "data"))
    run = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    plot = load_mcp_module("servers.visualization").visualization_scientific_plot
    net = redox(voltage=0.)
    for name, barrier in [("B", .69), ("C", .72)]:
        net["species"][name] = dict(net["species"]["H+"], formula="H2", charge=0, activity=0.)
        net["steps"].append(dict(net["steps"][0], ts=name, reactants={"H*": 2}, products={name: 1, "*": 2},
                                 forward_barrier_ev=barrier, connectivity_evidence=f"synthetic {name}"))
    net["condition_sweep"] = dict(potentials_v=[.01, -.03], ph_values=[1., 2.])
    grid = deepcopy(net)
    grid["condition_sweep"]["temperatures"] = [
        dict(temperature_k=t, species_g_ev=dict.fromkeys(net["species"], 0.),
             forward_barriers_ev=dict(tsC=.65, B=b, C=c), evidence=f"synthetic {t} K")
        for t, b, c in [(350., .72, .69), (300., .69, .72)]
    ]
    variant = deepcopy(net)
    variant["condition_sweep"]["potentials_v"] = [-.03, .02]
    variant["steps"][1]["forward_barrier_ev"] = .76

    def item(name, model):
        return dict(task_id=name, task_family="microkinetics", handoff=model, gate_status="PASS")

    scope = dict(task_family="bridge_batch", project_id="test", batch_ref="curves",
                 source_ref="synthetic", changes_only=True)
    saved = run(dict(task=dict(scope, items=[item("grid", grid), item("base", net), item("variant", variant)])))
    assert saved["status"] == "ok", saved.get("rows")
    scope["since_token"] = saved["snapshot_token"]
    params = dict(metric="net_product_selectivity", axis="potential_v", species="B",
                  potential_scale="RHE", products=["B", "C"], include_table=True, include_plot=True)

    def request(name, **options):
        selection = dict(task_id=name, kinetic_sweep=params | options)
        return dict(task=dict(scope, snapshot_page=dict(inspect=selection)))

    def inspect(args):
        result = run(args)
        assert result["status"] == "ok", result.get("caveats")
        assert result["solver_invocations"] == result["snapshot_io"]["written_bytes"] == 0
        return result["kinetic_sweep"]

    single = inspect(request("grid"))
    assert len(single["plot"]["document"]["datasets"]) == 4
    job = request("grid", overlay_products=True, electron_equivalents={"B": 1., "C": 2.})
    report = inspect(job)
    doc = report["plot"]["document"]
    assert doc["kind"] == "scatter" and "RHE" in doc["x_axis"]["label"]
    assert "electron-equivalent" in doc["y_axis"]["label"]
    assert len(doc["datasets"]) == 8
    for curve in doc["datasets"]:
        name = curve["source"]["source_ref"]["species"]
        assert name in curve["label"] and len(curve["points"]) == 2
        conditions = set()
        for point in curve["points"]:
            row = report["table"][int(point["point_id"])]
            temp = row["temperature_k"]
            conditions.add((temp, row["ph"]))
            kt = Boltzmann * temp / elementary_charge
            assert point["x"] == pytest.approx(row["native_potential_v"] + math.log(10) * kt * row["ph"])
            b = 1 / (1 + 2 * math.exp((.03 if temp == 350 else -.03) / kt))
            assert point["y"] == pytest.approx(b if name == "B" else 1-b)
            assert row["split"]["leader"] == ("B" if temp == 300 else "C")
        assert len(conditions) == 1

    def export(job, filename, fmt):
        answer = plot(dict(project_root=str(project), path=filename, operation="from_kinetic_sweep",
                           task=job["task"], format=fmt))
        assert answer["status"] == "saved" and answer["kinetic_sweep"]["solver_invocations"] == 0
        if fmt == "csv":
            with (project / filename).open() as stream:
                return list(csv.DictReader(stream))
        return plot(dict(project_root=str(project), path=filename, operation="load"))["document"]

    assert export(job, "all.plot.json", "json") == doc
    rows = export(job, "all.csv", "csv")
    for row in rows:
        assert float(row["fraction:B"]) == float(row["value"])
        assert float(row["fraction:B"]) + float(row["fraction:C"]) == pytest.approx(1.)
    # A temperature axis at fixed SHE separates pH and potential. A converted
    # RHE abscissa varies with T at fixed SHE and nonzero pH.
    thermal = inspect(request("grid", axis="temperature_k", overlay_products=True, potential_scale="SHE"))
    assert all(len(ds["points"]) == 2 for ds in thermal["plot"]["document"]["datasets"])
    converted = inspect(request("grid", axis="temperature_k", overlay_products=True))
    assert all(len(ds["points"]) == 1 for ds in converted["plot"]["document"]["datasets"])
    assert run(request("grid", metric="coverage", products=None, overlay_products=True))["status"] == "BLOCK"
    paired = request("base", overlay_products=True, barrier_variant=dict(task_id="variant"))
    match = inspect(paired)
    assert match["usable_conditions"] == 2 and match["status"] == "partial"
    curves = match["plot"]["document"]["datasets"]
    assert len(curves) == 8
    for curve in curves:
        ref = curve["source"]["source_ref"]
        point, = curve["points"]
        member = ref["model_role"]
        assert member in curve["label"] and "hypothesis" in curve["label"]
        assert ref["grid_sha256"] == (match["grid_sha256"] if member == "baseline"
                                      else match["barrier_contrast"]["variant_grid_sha256"])
        row, = [r[member] for r in match["table"] if r["status"] == "paired"
                and r[member]["index"] == int(point["point_id"])]
        assert row["native_potential_v"] == -.03
        assert point["y"] == row["split"]["fractions"][ref["species"]]
    for row in export(paired, "paired.csv", "csv"):
        if row["status"] == "paired":
            assert float(row["variant_fraction:B"]) - float(row["baseline_fraction:B"]) == float(row["value"])
        else:
            assert not row["value"]

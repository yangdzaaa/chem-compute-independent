"""The short Chinese entry path must distinguish stored evidence from synthetic examples."""

import csv
import json
import math
import runpy
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import jsonschema
import pytest
from _mcp_router_helpers import load_mcp_module
from scipy.constants import Boltzmann, elementary_charge
from test_free_energy_archive import example


def lookup(monkeypatch, question):
    entry = Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/guide.py"

    def cli(*args):
        with monkeypatch.context() as env, redirect_stdout(StringIO()) as stream:
            env.setattr(sys, "argv", [str(entry), *args, "--json"])
            env.setattr(sys, "path", sys.path[:])
            runpy.run_path(str(entry), run_name="__main__")
        return json.loads(stream.getvalue())

    (hit,) = cli("--examples", question, "--limit", "1")
    assert "template" not in hit
    return cli("--example", hit["id"])


def test_chinese_comparison_points_to_saved_schema_not_a_new_run(monkeypatch):
    task = lookup(monkeypatch, "不同催化剂的选择性怎么比")
    assert task["template_kind"] == "recorded"
    call = task["schema_call"]
    run = getattr(load_mcp_module("mcp_campaign_tools"), call["tool"])
    result = run(call["arguments"])
    assert result["status"] == "ok" and "snapshot_token" not in result
    selection = task["template"]
    for key in task["schema_path"]:
        selection = selection[key]
    jsonschema.validate(selection, result["schema"])
    assert selection["candidate_pages"] and not selection.get("include_plot")
    generic = lookup(monkeypatch, "电位下的自由能")
    assert generic["template_kind"] == "fixture" and "合成" in generic["usage"]


@pytest.mark.parametrize("question", ["分压影响", "已经有吸附能图,换个电位看看"])
def test_chinese_replay_keeps_original_per_cell_basis(tmp_path, monkeypatch, question):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    detail = lookup(monkeypatch, question)
    assert detail["template_kind"] == "recorded"
    request = detail["template"]
    assert request["tool"] == detail["tool"] and request["server"] == detail["server"]
    plot = getattr(load_mcp_module("servers." + request["server"]), request["tool"])
    args = dict(request["arguments"], project_root=str(project))
    assert set(args["task"]) == {
        "source_plot",
        "partial_pressures_bar" if question == "分压影响" else "conditions",
    }

    data = example(project)
    profile = data["che_profile"]
    profile.pop("pathways")
    profile.pop("plot_path_id")
    settings = dict(
        unit_formula="H",
        sites_per_cell=4,
        sites_per_adsorbate=1,
        site_basis_ref="synthetic",
        adsorbate_counts={"H*": 1, "H2*": 2},
        plot="cell_g_ev",
    )
    profile["coverage_series"] = settings
    if question == "分压影响":
        for row in data["states"]:
            profile["counts"][row["state_id"]] = dict(electrons=0, protons=0)
            del row["delta_reference_ev"]
        data["vasp_sources"]["references"]["H2"]["thermal_correction"] = dict(
            kind="standard_gibbs_minus_electronic",
            formula="H2",
            temperature_k=300,
            value=-0.02,
            unit="eV",
            standard_state="gas",
            standard_pressure_bar=2.0,
            reference_state="CHE",
            evidence_ref="synthetic",
        )
        settings["ideal_gas_sweep"] = dict(reference_id="H2", partial_pressures_bar=[2.0])
        expected = -0.38 - Boltzmann * 300 / elementary_charge * math.log(10)
    else:
        expected = -0.38 + 2 * 0.15
    source = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy(data)
    doc = source["che_profile"]["coverage_energy_table"]["plot"]["document"]
    saved = plot(
        dict(
            operation="save",
            project_root=str(project),
            path=args["task"]["source_plot"],
            document=doc,
        )
    )
    assert saved["status"] == "saved"
    replay = plot(args)
    assert replay["status"] == "saved", replay
    assert (
        replay["source_revision"] == saved["sha256"]
        and replay["source_figure_identity"] == saved["figure_identity"]
    )
    assert "document" not in replay and "document" not in args
    assert len(json.dumps(args)) + len(json.dumps(replay)) < len(json.dumps(doc))
    with (project / replay["path"]).open() as stream:
        rows = list(csv.DictReader(stream))
    final = [row for row in rows if row["point_id"] == "H2*"][-1]
    assert final["source.metric"] == "cell_g_ev" and float(final["y"]) == pytest.approx(expected)
    assert final["source_revision"] == saved["sha256"]

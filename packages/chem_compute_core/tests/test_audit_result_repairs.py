from __future__ import annotations

import importlib

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)


def test_metrics_and_spectral_evidence_via_router(tmp_path):
    metrics = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_inspect_metrics", case="finite_metrics"
    )
    spectrum = skill_example(
        "chem-scientific-analysis", "spectroscopy_compare_experiment", case="exact_peaks"
    )
    path = tmp_path / "metrics.json"
    metrics["arguments"]["path"] = str(path)
    with start_mcp_server("compute") as proc:
        initialize_mcp(proc)
        path.write_text('{"metrics":{"rmse":0,"mae":0.0}}')
        reply = call_mcp_tool(proc, "chem_compute_call_tool", metrics, 3)
        assert reply["result_status"] == "ok"
        assert reply["result"]["metrics"] == {"rmse": 0, "mae": 0.0}
        for index, data in enumerate((
            '{"rmse":true}', '{"rmse":1e999}', '{"rmse":NaN}', '{"rmse":1,"rmse":0}',
            '{"metrics":[]}', '[]', '{"loss":0.5}', '{"metrics":{}}', '{"rmse":',
        ), 4):
            path.write_text(data)
            reply = call_mcp_tool(proc, "chem_compute_call_tool", metrics, index)
            assert reply["call_status"] == "ok"
            assert reply["result_status"] == "failed"
            assert reply["result"]["status"] == "invalid"
        reply = call_mcp_tool(proc, "chem_compute_call_tool", spectrum, 20)
        assert [row["matched"] for row in reply["result"]["matches"]] == [True, False]


def test_spectroscopy_respects_zero_and_missing_data():
    import_vasp_server()
    module = importlib.import_module("tools.mcp.servers.spectroscopy")
    peaks = module.spectroscopy_parse_gaussian_freq(
        {"text": "Frequencies -- 100 200\n IR Inten -- 0.0 ******\nFrequencies -- 300\n"}
    )["peaks"]
    assert [p["intensity"] for p in peaks] == [0, None, None]
    signed = module.spectroscopy_parse_gaussian_freq(
        {"text": " Frequencies ---  -1.2D+02  ***  20\n IR Inten    ---     2.0  ***  0\n"}
    )["peaks"]
    assert [p["frequency"] for p in signed] == [-120, None, 20]
    assert [p["intensity"] for p in signed] == [2, None, 0]
    assert module.spectroscopy_broaden_ir({"peaks": peaks})["status"] == "BLOCK"
    for peak in ({"frequency": True}, {"intensity": 2}, {"frequency": float("inf")}):
        assert module.spectroscopy_broaden_ir({"peaks": [peak]})["status"] == "BLOCK"
        assert module.spectroscopy_compare_experiment(
            {"computed_peaks": [peak], "experimental_peaks": [1]}
        )["status"] == "BLOCK"
    assert module.spectroscopy_compare_experiment(
        {"computed_peaks": [{"frequency": 100}], "experimental_peaks": [101], "tolerance": 0}
    )["matches"][0]["matched"] is False


def test_command_siblings_without_shell_path(tmp_path, monkeypatch):
    from chem_compute_core import runtime_support as runtime

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(runtime, "B_DRIVE_MAIN_SCRIPTS", tmp_path)
    monkeypatch.setattr(runtime, "B_DRIVE_DEFECTS_PYTHON", tmp_path / "python")
    for tool in ("dvc", "pydefect", "shakenbreak", "vise"):
        monkeypatch.delenv("CHEM_COMPUTE_COMMAND_" + tool.upper(), raising=False)
        command = tmp_path / (tool + (".exe" if runtime.os.name == "nt" else ""))
        command.touch(mode=0o755)
        assert runtime.local_command_path(tool) == str(command)
    monkeypatch.setenv("CHEM_COMPUTE_COMMAND_DVC", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="configured_command_not_found"):
        runtime.local_command_path("dvc")


def test_vasp_wrapped_iteration_warning_and_final_large_log(tmp_path):
    vasp = import_vasp_server()
    path = tmp_path / "OUTCAR"
    path.write_text(
        "vasp.6\n"
        + "padding\n" * 1000
        + "The electronic self-consistency was not achieved in the given\nnumber of steps (NELM).\nfree  energy   TOTEN  = -2.0 eV\nGeneral timing and accounting informations\n"
    )
    summary = vasp.vasp_parse_outcar_summary({"path": str(path), "max_bytes": 512})
    assert summary["nelm_reached"]
    assert summary["total_energy_ev"] == -2.0
    assert not summary["truncated"]
    assert summary["consumed_bytes"] == path.stat().st_size
    result = vasp.classify_vasp_convergence(
        task_type="static",
        incar={},
        oszicar_summary={},
        outcar_summary={**summary, "reached_required_accuracy": True},
    )
    assert result["status"] != "converged"


def test_vasp_stream_keeps_middle_errors_and_last_force(tmp_path):
    vasp = import_vasp_server()
    path = tmp_path / "OUTCAR"
    path.write_text(
        "vasp.6\nTOTAL-FORCE (eV/Angst)\n---\n0 0 0 3 4 0\n\n"
        + "padding\n" * 100
        + "BRMIX: very serious problems\n"
        + "padding\n" * 100
        + "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0.03 0.04 0\n\n"
        + "General timing and accounting informations\n"
    )
    summary = vasp.vasp_parse_outcar_summary({"path": str(path), "max_bytes": 128})
    assert "brmix_serious" in summary["error_markers"]
    assert summary["max_force_ev_per_ang"] == pytest.approx(0.05)
    assert not summary["truncated"]


@pytest.mark.parametrize(
    "arguments",
    [
        {"step": -1},
        {"step": 0},
        {"step": 1e-12},
        {"fwhm": -2},
        {"x_max": float("inf")},
        {"x_min": 4, "x_max": 2},
    ],
)
def test_spectrum_invalid_grid_is_bounded(arguments):
    import_vasp_server()
    module = importlib.import_module("tools.mcp.servers.spectroscopy")
    assert module.spectroscopy_broaden_ir(arguments)["status"] == "BLOCK"


def test_reaction_missing_and_zero_energies():
    import_vasp_server()
    module = importlib.import_module("tools.mcp.servers.reaction_profile")
    assert module.reaction_profile_energy_table({"nodes": [{"label": "a"}]})["status"] == "BLOCK"
    result = module.reaction_profile_energy_table(
        {"nodes": [{"label": "a", "energy_hartree": 0}, {"label": "b", "energy_hartree": 1}]}
    )
    assert result["reference_energy_hartree"] == 0


def test_vasprun_stream_counts_all_calculations_and_rejects_incomplete_xml(tmp_path):
    from chem_compute_vasp.text_output import stream_vasprun_summary

    path = tmp_path / "vasprun.xml"
    text = (
        '<modeling><generator><i name="version">6.4.3</i></generator>'
        + "<calculation><energy/></calculation>" * 1000
    )
    path.write_text(text + "</modeling>")
    parsed = stream_vasprun_summary(path, 128)
    assert parsed["calculation_count"] == 1000
    assert parsed["generator_version"] == "6.4.3"
    assert parsed["xml_well_formed"] and not parsed["truncated"]
    path.write_text(text)
    assert stream_vasprun_summary(path, 128)["status"] == "BLOCK"


def test_spectroscopy_preview_never_pairs_across_gaussian_jobs():
    with start_mcp_server("spectroscopy") as proc:
        initialize_mcp(proc)
        text = (" Frequencies -- 1122\n Normal termination of Gaussian 16\n --Link1--\n"
                " IR Inten -- 99\n Frequencies -- 3456\n IR Inten -- 7\n")
        result = call_mcp_tool(proc, "spectroscopy_parse_gaussian_freq", {"text": text}, 3)
        assert result["segment_count"] == 2 and result["segment_index"] == 1
        assert result["warnings"] and result["peaks"] == [{"frequency": 3456, "intensity": 7}]
        pending = call_mcp_tool(proc, "spectroscopy_parse_gaussian_freq", {
            "text": text + " Normal termination of Gaussian 16\n # HF/STO-3G Opt\n",
        }, 4)
        assert pending["segment_index"] == 2 and pending["peaks"] == []

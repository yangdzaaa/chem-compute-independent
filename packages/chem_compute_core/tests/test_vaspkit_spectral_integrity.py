"""VASPKIT may exit successfully on a truncated band table."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module

local = load_mcp_module("mcp_vaspkit_analysis")
cluster = load_mcp_module("vaspkit_remote")
GAP = """Band Gap (eV): 1.0000
Eigenvalue of VBM (eV): 2.0
Eigenvalue of CBM (eV): 3.0
"""


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()
    (directory / "DOSCAR").write_text("h\n" * 5 + "4 -1 2 2.5 1\n0 1 2\n1 2 3\n")
    (directory / "EIGENVAL").write_text(
        "1 1 1 1\n" + "h\n" * 4 + "2 1 2\n\n0 0 0 1\n1 2 1\n2 3 0\n"
    )
    (directory / "INCAR").write_text("ISPIN = 1\n")
    (directory / "OUTCAR").write_text("Iteration 1( 1)\nVoluntary context switches: 2\n")
    return directory


def analyze(source, task="911"):
    return local._run_small_local_vaspkit_analysis(
        task_id=task, source=source, destination=source.parent / "result",
        args=["-task", task], timeout_seconds=10, expected_outputs=[],
    )


@pytest.mark.parametrize("name,damage,reason", [
    ("EIGENVAL", lambda data: data.rsplit("2 3 0", 1)[0], "eigenval_incomplete"),
    ("DOSCAR", lambda data: data.replace("1 2 3", "1 NaN 3"), "doscar_incomplete"),
    ("OUTCAR", lambda data: data + "vasp.6.3\nIteration 1( 1)\n", "outcar_incomplete"),
])
def test_native_table_validated_before_running(source, monkeypatch, name, damage, reason):
    path = source / name
    path.write_text(damage(path.read_text()))
    monkeypatch.setattr(local, "run_local_vaspkit", lambda **kw: pytest.fail("invalid source dispatched"))
    report = analyze(source)
    assert report["status"] == "blocked"
    assert report["blockers"] == ["vaspkit_" + reason]
    assert report["exit_code"] is None and not report["artifacts"]
    assert "analysis_summary" not in report


@pytest.mark.parametrize("printed", [True, False])
def test_summary_bound_to_native_doscar(source, monkeypatch, printed):
    def binary(**kwargs):
        return dict(workdir=kwargs["workdir"], status="completed", exit_code=0,
                    stdout=GAP + ("Fermi Energy (eV): 2.5\n" if printed else ""))
    monkeypatch.setattr(local, "run_local_vaspkit", binary)
    result = analyze(source)
    assert result["status"] == "completed"
    summary = result["analysis_summary"]
    assert summary["fermi_energy_ev"] == 2.5 and summary["band_gap_ev"] == 1.0
    assert summary["fermi_energy_source"] == ("VASPKIT" if printed else "DOSCAR")
    assert result["input_identity"]["DOSCAR"]["sha256"]
    assert not result["files_written"]


@pytest.mark.parametrize("rows", ["0 1\n", "0 1\n1 NaN\n", "0 1\n1 2 3\n", "0 1\n0 2\n"])
def test_exit_zero_does_not_publish_incomplete_dos(source, monkeypatch, rows):
    def binary(**kwargs):
        folder = Path(kwargs["workdir"])
        (folder / "TDOS.dat").write_text("# Energy TDOS\n0 1\n1 2\n")
        (folder / "ITDOS.dat").write_text("# Energy TDOS\n" + rows)
        return dict(workdir=str(folder), status="completed", exit_code=0)
    monkeypatch.setattr(local, "run_local_vaspkit", binary)
    report = analyze(source, "111")
    assert report["status"] == "failed" and report["exit_code"] == 0
    assert not report["artifacts"] and not report["files_written"]
    assert not (source.parent / "result").exists()


def test_pdos_spin_contract_obeys_last_assignment_on_a_line(source):
    (source / "INCAR").write_text("ISPIN=1; ISPIN = 2; MAGMOM=3 ! ISPIN=1\n")
    assert local.local_vaspkit_spin_output_names("116", source) == (
        "PDOS_ELEMENTS_UP.dat", "PDOS_ELEMENTS_DW.dat",
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cluster wrapper on a local fixture")
@pytest.mark.parametrize("truncated", [False, True])
def test_verified_script_uses_same_band_table_gate(source, truncated):
    root = source.parent.resolve()
    binary = root / "vaspkit"
    binary.write_text("#!/bin/sh\ncat <<'END'\nVASPKIT Version: 1.3.1\n" + GAP + "END\n")
    binary.chmod(0o700)
    if truncated:
        path = source / "EIGENVAL"
        path.write_text(path.read_text().split("2 3 0")[0])
    command = cluster.analysis_script(
        root=str(root), workdir=str(source.resolve()), task="911",
        inputs=["DOSCAR", "INCAR", "EIGENVAL", "OUTCAR"], outputs=[], timeout=5,
        analysis_dir=str(root / "analyses" / "gap_01"),
    )
    run = subprocess.run(
        ["bash", "-c", command], check=True, text=True, capture_output=True,
        env={**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]}, timeout=15,
    )
    report = json.loads(run.stdout)
    if truncated:
        assert report["blockers"] == ["vaspkit_eigenval_incomplete"]
        assert report["status"] == "failed"
        assert not report["artifacts"] and "analysis_summary" not in report
    else:
        assert report["status"] == "completed"
        assert report["analysis_summary"]["fermi_energy_ev"] == 2.5
        assert report["analysis_summary"]["fermi_energy_source"] == "DOSCAR"


def test_cluster_dos_conflicts_checked_before_publication(source, monkeypatch):
    def run(folder, *args, **kwargs):
        for name in ("TDOS.dat", "ITDOS.dat"):
            (folder / name).write_text("0 1\n1 2\n")
        return "VASPKIT Version 1.5.0"

    monkeypatch.setattr(cluster, "_run_vaspkit", run)
    destination = source.parent / "analyses" / "dos_01"
    destination.mkdir(parents=True)
    (destination / "ITDOS.dat").write_text("earlier")
    config = dict(
        root=str(source.parent.resolve()), workdir=str(source.resolve()), task="111",
        inputs=["DOSCAR", "INCAR"], outputs=["TDOS.dat", "ITDOS.dat"], timeout=5,
        analysis_dir=str(destination.resolve()),
    )
    result = cluster.analyze_on_cluster(config)
    assert result["blockers"] == ["remote_vaspkit_analysis_destination_conflict"]
    assert not (destination / "TDOS.dat").exists()
    assert (destination / "ITDOS.dat").read_text() == "earlier"
    (destination / "ITDOS.dat").write_text("0 1\n1 2\n")
    assert cluster.analyze_on_cluster(config)["files_written"]
    reused = cluster.analyze_on_cluster(config)
    assert reused["status"] == "completed" and not reused["files_written"]
    assert all(item["reused"] for item in reused["artifacts"])

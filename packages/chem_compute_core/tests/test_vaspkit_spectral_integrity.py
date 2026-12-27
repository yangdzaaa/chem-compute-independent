"""VASPKIT may exit successfully on a truncated band table."""

import ast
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
    ("OUTCAR", lambda data: "k-points NKPTS = 2 number of bands NBANDS= 2\n" + data,
     "outcar_spectrum_mismatch:NKPTS"),
    ("OUTCAR", lambda data: "k-points NKPTS = 1 number of bands NBANDS= 3\n" + data,
     "outcar_spectrum_mismatch:NBANDS"),
    ("OUTCAR", lambda data: "number of dos NEDOS = 123 number of ions NIONS = 1\n" + data,
     "outcar_spectrum_mismatch:NEDOS"),
    ("OUTCAR", lambda data: "IBRION = 6 ionic relax: 0-MD\n" + data,
     "response_not_static_spectrum"),
    ("OUTCAR", lambda data: "vasp.6.2\n" + data + "vasp.6.4\n" + data, "multiple_outcar_runs"),
    ("OUTCAR", lambda data: "ISPIN = 2 spin polarized calculation?\n" + data, "spin_channels_mismatch"),
    ("INCAR", lambda data: data + "ENCUT=400; ISPIN = 2 ! ISPIN = 1\n", "spin_channels_mismatch"),
    ("INCAR", lambda data: data + "#" * 1048576, "incar_size_limit"),
    ("OUTCAR", lambda data: data + "x" * 65537, "outcar_line_too_long"),
    ("OUTCAR", lambda data: "vasp.6.2\n" + "\n" * (1048576 - 11) + "vasp.6.3\n" + data,
     "multiple_outcar_runs"),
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


def test_ionic_mode_echo_mismatch_and_single_spinor_channel(source):
    (source / "INCAR").write_text("ISPIN=2; IBRION=2; LSORBIT=.TRUE.\n")
    (source / "OUTCAR").write_text(
        " ISPIN = 2 spin polarized calculation?\n IBRION = -1 ionic relax: 0-MD\n"
        "Iteration 1( 1)\nVoluntary context switches: 2\n"
    )
    with pytest.raises(ValueError, match="vaspkit_outcar_spectrum_mismatch:IBRION"):
        cluster.vaspkit_source_tables(source, "911")
    (source / "INCAR").write_text("ISPIN=2; IBRION=-1; LSORBIT=.TRUE.\n")
    assert cluster.vaspkit_source_tables(source, "911")["total_dos_columns"] == 3


def test_paired_truncation_compared_to_nedos_without_restricting_band_grids(source):
    dos = cluster.vaspkit_source_tables(source, "111")
    check = dict(input_dir=source, input_identity={}, dos=dos)
    blocker = local.validate_local_vaspkit_artifacts(
        **check, task_id="111", generated={"TDOS.dat": b"0 1\n", "ITDOS.dat": b"0 0\n"},
    )
    assert blocker == "vaspkit_dos_output_length_mismatch"
    bands = {
        "BAND.dat": b"0 1\n1 2\n\n0 3\n1 4\n", "REFORMATTED_BAND.dat": b"0 1 3\n1 2 4\n",
        "KLINES.dat": b"0 -1\n0 2\n", "KLABELS": b"K-Label Distance\nG 0\nX 1\n",
    }
    assert local.validate_local_vaspkit_artifacts(**check, task_id="211", generated=bands) is None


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


@pytest.mark.parametrize("rows", [
    "0 1\n", "0 1\n1 NaN\n", "0 1\n1 2 3\n", "0 1\n0 2\n",
    "0 1\n2 2\n", "0 1 2\n1 2 3\n",
])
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


def test_legacy_dos_reports_procar_and_uses_only_explicit_legacy_snapshot(source, monkeypatch):
    from chem_compute_vasp.vaspkit_runtime import vaspkit_task_error

    assert vaspkit_task_error(" Error: The PROCAR File NOT Exist.\n") == "vaspkit_procar_required"
    (source / "PROCAR").write_text("fixture")
    observed = []

    def binary(**kwargs):
        folder = Path(kwargs["workdir"])
        observed.append((folder / "PROCAR").is_file())
        return dict(status="failed", workdir=str(folder), exit_code=0)

    monkeypatch.setattr(local, "run_local_vaspkit", binary)
    assert "PROCAR" not in analyze(source, "111")["input_identity"]
    report = local._run_small_local_vaspkit_analysis(
        task_id="111", source=source, destination=source.parent / "result",
        args=["-task", "111"], timeout_seconds=10, expected_outputs=[],
        executable="/opt/vaspkit-1.3.1",
    )
    assert "PROCAR" in report["input_identity"]
    assert observed == [False, True]


def test_paired_dos_grid_checked_before_cluster_publication(source, monkeypatch):
    def run(folder, *args, **kwargs):
        (folder / "TDOS.dat").write_text("0 1\n1 2\n2 3\n")
        (folder / "ITDOS.dat").write_text("0 1\n1.1 2\n2 4\n")
        return "VASPKIT Version 1.5.0"

    monkeypatch.setattr(cluster, "_run_vaspkit", run)
    dest = source.parent / "analyses" / "dos_01"
    result = cluster.analyze_on_cluster(dict(
        root=str(source.parent.resolve()), workdir=str(source.resolve()), task="111",
        inputs=["DOSCAR", "INCAR"], outputs=["TDOS.dat", "ITDOS.dat"], timeout=5,
        analysis_dir=str(dest.resolve()),
    ))
    assert result["status"] == "failed"
    assert result["blockers"] == ["vaspkit_dos_output_grid_mismatch"]
    assert not dest.exists()


@pytest.mark.parametrize("kind", ["missing", "linked", "present", "not_needed", "changed"])
def test_procar_probe_is_bound_only_on_demand(source, monkeypatch, kind):
    procar = source / "PROCAR"
    if kind == "linked":
        procar.symlink_to(source / "INCAR")
    elif kind != "missing":
        procar.write_text("orbital fixture")
    seen = []

    def run(folder, *args, **kwargs):
        seen.append((folder / "PROCAR").is_file())
        if kind != "not_needed" and not seen[-1]:
            (folder / "ITDOS.dat").write_text("partial\n")
            raise ValueError("vaspkit_procar_required")
        assert not (folder / "ITDOS.dat").exists()
        if kind == "changed":
            procar.write_text("changed provenance")
        for name in ("TDOS.dat", "ITDOS.dat"):
            (folder / name).write_text("0 1\n1 2\n")
        return "VASPKIT Version: 1.3.0"

    monkeypatch.setattr(cluster, "_run_vaspkit", run)
    dest = source.parent / "analyses" / "dos_01"
    result = cluster.analyze_on_cluster(dict(
        root=str(source.parent.resolve()), workdir=str(source.resolve()), task="111",
        inputs=["DOSCAR", "INCAR"], outputs=["TDOS.dat", "ITDOS.dat"], timeout=5,
        analysis_dir=str(dest.resolve()),
    ))
    if kind in {"missing", "linked", "changed"}:
        assert result["status"] == "failed" and not dest.exists()
        assert "PROCAR" in result["blockers"][0].upper()
    else:
        assert result["status"] == "completed"
        assert ("PROCAR" in result["input_identity"]) == (kind == "present")
    assert seen == ([False, True] if kind in {"present", "changed"} else [False])


def test_pdos_spin_contract_obeys_last_assignment_on_a_line(source):
    (source / "INCAR").write_text("ISPIN=1; ISPIN = 2; MAGMOM=3 ! ISPIN=1\n")
    assert local.local_vaspkit_spin_output_names("116", source) == (
        "PDOS_ELEMENTS_UP.dat", "PDOS_ELEMENTS_DW.dat",
    )


@pytest.mark.parametrize("task", ["111", "116", "211", "252", "911"])
def test_cluster_uses_python36_compatible_source_readers(task):
    script = cluster.analysis_script(
        root="/tmp/job", workdir="/tmp/job/static", task=task, timeout=5,
        inputs=list(local.LOCAL_VASPKIT_ANALYSIS_INPUTS[task]), outputs=[],
        analysis_dir="/tmp/job/analyses/test_01",
    )
    source = script.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    ast.parse(source, feature_version=(3, 6))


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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cluster wrapper on a local fixture")
@pytest.mark.parametrize("task,damage,blocker", [
    ("111", "input", "vaspkit_doscar_incomplete"),
    ("111", "zeros", "vaspkit_doscar_incomplete"),
    ("116", "input", "vaspkit_doscar_incomplete"),
    ("111", "short", "vaspkit_dos_output_length_mismatch"),
    ("111", "width", "vaspkit_dos_output_columns_mismatch"),
    ("111", "none", None),
])
def test_cluster_dos_script_matches_local_source_and_output_gate(source, task, damage, blocker):
    root = source.parent.resolve()
    binary = root / "vaspkit"
    table = {"short": "0 1", "width": "0 1 2\n1 2 3"}.get(damage, "0 1\n1 2")
    binary.write_text(
        f"#!/bin/sh\necho 'VASPKIT Version: 1.5.0'\necho '{table}' > TDOS.dat\n"
        "cp TDOS.dat ITDOS.dat\ncp TDOS.dat PDOS_ELEMENTS.dat\n"
    )
    binary.chmod(0o700)
    if damage == "input":
        path = source / "DOSCAR"
        path.write_text(path.read_text().split("1 2 3")[0])
    if damage == "zeros":
        with (source / "DOSCAR").open("wb") as raw:
            raw.truncate(40 * 1024 * 1024)
    dest = root / "analyses" / "dos_01"
    script = cluster.analysis_script(
        root=str(root), workdir=str(source.resolve()), task=task, timeout=5,
        inputs=["DOSCAR", "INCAR"], outputs=["TDOS.dat", "ITDOS.dat"], analysis_dir=str(dest),
    )
    run = subprocess.run(
        ["bash", "-c", script], check=True, text=True, capture_output=True,
        env={**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]}, timeout=15,
    )
    report = json.loads(run.stdout)
    if blocker:
        assert report["status"] == "failed" and report["blockers"] == [blocker]
        assert not report["files_written"] and not dest.exists()
    else:
        assert report["status"] == "completed"
        assert all(item["summary"]["rows"] == 2 for item in report["artifacts"])

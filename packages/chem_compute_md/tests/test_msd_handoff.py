"""Pass GROMACS analysis provenance through the router without deriving replica IDs."""

import hashlib
from pathlib import Path

import pytest
from packages.chem_compute_md.tests.test_msd_profile import settings

from chem_compute_md import gromacs_runtime


def test_msd_input_hash_prevents_replaying_one_trajectory_as_two(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_REMOTE_SSH_TARGET", "md-fixture")
    from mcp_router_call import chem_compute_call_tool

    def generate(name, trajectory, start, slope, group="System"):
        path = tmp_path / name
        rows = "".join(f"{t} {t * slope}\n" for t in range(0, 51, 10))
        path.write_text(
            '@ xaxis label "Time (ps)"\n@ yaxis label "MSD (nm^2)"\n'
            + f'@ s0 legend "D[{group}] = 99"\n'
            + rows
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        def transport(**request):
            assert request["tool_id"] == "md-gromacs-analyze"
            command = request["remote_command"]
            assert "-beginfit 10.0 -endfit 40.0" in command
            stdout = ["CHEM_MD_MSD_VERSION 2025.1"]
            for phase in ["before", "after"]:
                for role, sha in (("source", trajectory), ("tpr", "b" * 64)):
                    stdout.append(f"CHEM_MD_INPUT {phase} {role} {sha} 12")
            stdout.append(f"{digest}  {name}")
            return dict(status="completed", stdout="\n".join(stdout), exit_code=0)

        monkeypatch.setattr(gromacs_runtime, "run_remote_process", transport)
        args = dict(
            remote_root=str(tmp_path),
            remote_workdir=str(tmp_path / "inputs"),
            operation="analyze",
            analysis_source_path="prod.xtc",
            analysis_kind="msd",
            analysis_output_name=name,
            tpr_path="md.tpr",
            execute=True,
            **settings(analysis_start_ps=start, analysis_end_ps=start + 100),
        )
        reply = chem_compute_call_tool(
            dict(server="md-engine", tool="md_engine_gromacs_run", arguments=args)
        )
        assert reply["status"] == "ok", str(reply)[:650]
        fragment = reply["result"]["analysis_result"]["msd_inputs"]
        assert (
            fragment["dimensions"] == 3
            and fragment["fit_start"] == 10
            and fragment["fit_end"] == 40
        )
        (file,) = fragment["xvg_files"]
        assert file["expected_sha256"] == digest and "trajectory_ref" not in file
        assert file["gromacs_source"]["analysis_start_ps"] == start
        return fragment

    first = generate("first.xvg", "a" * 64, 100.0, 0.006)
    second = generate("later.xvg", "a" * 64, 200.0, 0.012)
    other = generate("other.xvg", "c" * 64, 100.0, 0.012)
    wrong_group = generate("wrong.xvg", "d" * 64, 100.0, 0.018, "Water")

    def fit(files, **changes):
        args = first | dict(project_root=str(tmp_path), xvg_files=files) | changes
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_diffusion_from_msd", arguments=args)
        )

    a, b, c = [
        s["xvg_files"][0] | dict(replica_id=f"run-{i}", trajectory_ref=f"parent-{i}")
        for i, s in enumerate([first, second, other])
    ]
    single = fit(first["xvg_files"])["result"]["replicas"][0]
    assert single["fit_count"] == 4 and single["fit_bounds_ps"] == [10, 40]
    assert single["signed_slope_nm2_ps"] == pytest.approx(0.006)
    assert single["gromacs_source"]["tpr_sha256"] == "b" * 64
    split = fit([a, b])["result"]
    assert split["replica_summary_status"] == "reused_gromacs_trajectory"
    assert "replica_summary" not in split and len(split["replicas"]) == 2
    valid = fit([a, c])["result"]["replica_summary"]
    assert valid["signed_slope_nm2_ps"] == pytest.approx(0.009)
    assert valid["slope_sem_nm2_ps"] == pytest.approx(0.003)
    assert fit([a], dimensions=2)["status"] == "error"
    assert fit(wrong_group["xvg_files"])["status"] == "error"
    (tmp_path / "first.xvg").write_text("0 0\n1 0.2\n")
    assert fit([a])["status"] == "error"

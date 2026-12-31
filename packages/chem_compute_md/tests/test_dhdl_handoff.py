"""Collect production-bound alchemical windows, not just filenames from replayed plans."""

import hashlib
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.gromacs_request_plan import _gromacs_run_plan
from packages.chem_compute_md.tests.test_gromacs_dhdl import _write
from packages.chem_compute_md.tests.test_gromacs_pipeline_submit import request
from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import _project_collect

from chem_compute_md import gromacs_runtime


def test_collect_native_windows_and_read_schedule(tmp_path, monkeypatch):
    pytest.importorskip("pymbar")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def local(**kwargs):
        assert kwargs["tool_id"] == "md-gromacs-collect"
        command = shlex.split(kwargs["remote_command"])[-1]
        done = subprocess.run(
            ["bash", "-ec", command], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", local)
    states = [[1.0], [0.5], [0.0]]
    windows = []
    for i in [2, 0, 1]:
        work = tmp_path / "project" / f"state-{i}"
        work.mkdir(parents=True)
        args = request(tmp_path, work)
        args["pipeline"]["seeds"] = [7]
        args.update(operation="collect", execute=True, execution_mode="assist", deffnm="fixed")
        mdp = args["pipeline"]["mdp"]
        mdp["production"] += (
            f"\nref-t=300\nfree-energy=yes\nfep-lambdas=1 0.5 0\ninit-lambda-state={i}\nnstdhdl=10\ncalc-lambda-neighbors=-1\n"
        )
        plan, blockers = _gromacs_run_plan(args, run_id="fixture")
        assert not blockers
        replica = plan["pipeline"]["replicas"][0]
        base = replica["production_prefix"]
        for file in [*plan["artifact_names"], "system.top", "r7_npt.gro", f"{base}.processed.top"]:
            (work / file).write_text(f"{file}-{i}\n")
        (work / "fixed.replicas.tsv").write_text("seed\texit_code\n7\t0\n")
        (work / f"{base}.mdp").write_text(mdp["production"])
        xvg = work / replica["dhdl_path"]
        potential = np.arange(3)[:, None] + np.arange(11)[None, :] / 10
        _write(xvg, i, states, potential, times=np.arange(11) / 50)
        # H(lambda) = H0 + 2(1-lambda), so all estimators must yield +2 kJ/mol.
        lines = []
        for line in xvg.read_text().splitlines():
            if not line.startswith("@"):
                fields = line.split()
                fields[2] = "-2"
                line = " ".join(fields)
            lines.append(line)
        xvg.write_text("\n".join(lines) + "\n")
        # Execute only the two real hash stamps, never gmx, submit, or remote transport.
        lines = replica["bash"].splitlines()
        args["expected_input_identity"]["input.gro"]["sha256"] = hashlib.sha256(
            (work / "input.gro").read_bytes()
        ).hexdigest()
        for stage in ("em", "nvt"):
            prefix = f"r7_{stage}"
            for ext in ("tpr", "gro", "processed.top"):
                (work / f"{prefix}.{ext}").write_text(prefix)
            text = mdp[stage].rstrip() + "\n"
            if stage == "nvt":
                text += "gen-seed = 7\n"
            (work / f"{prefix}.mdp").write_text(text)
            command = next(s for s in lines if s.endswith(f" > {prefix}.sha256"))
            subprocess.run(["bash", "-ec", command], cwd=work, check=True)
        stamp = next(s for s in lines if s.endswith(f" > {base}.sha256"))
        for command in [stamp, lines[-1]]:
            subprocess.run(["bash", "-ec", command], cwd=work, check=True)
        collected = gromacs_runtime.md_engine_gromacs_run(args)
        assert collected["collection_performed"], collected.get("blockers")
        project = _project_collect(args, work)
        assert project["status"] == "collected"
        fragment = project["dhdl_inputs"]
        assert fragment == collected["dhdl_inputs"]
        assert fragment["gromacs_lambda_states"] == states
        (window,) = fragment["gromacs_dhdl_windows"]
        assert window["production"]["seed"] == 7 and window["state_index"] == i
        assert "replica_id" not in window
        windows.append(window | dict(path=str(xvg.relative_to(tmp_path))))
        # Files still match their trajectory manifest. Replaying another input deck
        # or substituting a TPR must not attach the wrong thermodynamic state.
        original = mdp["production"]
        mdp["production"] = original.replace("1 0.5 0", "1 0.4 0")
        assert "dhdl_inputs" not in gromacs_runtime.md_engine_gromacs_run(args)
        assert "dhdl_inputs" not in _project_collect(args, work)
        mdp["production"] = original
        original_xvg = xvg.read_bytes()
        xvg.write_bytes(original_xvg + b"\n")
        assert "dhdl_inputs" not in _project_collect(args, work)
        xvg.write_bytes(original_xvg)
        (work / f"{base}.tpr").write_text("changed")
        assert "dhdl_inputs" not in _project_collect(args, work)
        assert "dhdl_inputs" not in gromacs_runtime.md_engine_gromacs_run(args)

    def call(method, **changes):
        args = (
            dict(
                project_root=str(tmp_path),
                method=method,
                temperature_k=300,
                gromacs_lambda_states=states,
                gromacs_dhdl_windows=windows,
            )
            | changes
        )
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_free_energy", arguments=args)
        )

    ti = call("ti")
    assert ti["status"] == "ok", str(ti)[:600]
    assert ti["result"]["delta_kj_mol"] == pytest.approx(2)
    assert call("bar")["result"]["delta_kj_mol"] == pytest.approx(2)
    mbar = call("mbar")["result"]
    assert mbar["free_energy_differences_kj_mol"][0][-1] == pytest.approx(2)
    assert [s["production"] for s in mbar["gromacs_dhdl"]["windows"]] == [
        w["production"] for w in sorted(windows, key=lambda w: w["state_index"])
    ]
    # The endpoint files alone cannot expose the wrong interior path.
    bad = call("ti", gromacs_lambda_states=[[1], [0.4], [0]])
    assert bad["status"] == "blocked" and "binding" in str(bad)
    xvg.write_text(xvg.read_text() + "\n")
    assert call("ti")["status"] == "blocked"

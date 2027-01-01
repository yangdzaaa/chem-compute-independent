"""Collect production-bound alchemical windows, not just filenames from replayed plans."""

import copy
import csv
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
    collections = []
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
        collections.append(dict(workdir=project["workdir"], dhdl_inputs=fragment))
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
        nvt = work / "r7_nvt.sha256"
        original_nvt = nvt.read_bytes()
        nvt.write_bytes(original_nvt.replace(b"r7_nvt", b"r9_nvt"))
        assert "dhdl_inputs" not in _project_collect(args, work)
        assert "dhdl_inputs" not in gromacs_runtime.md_engine_gromacs_run(args)
        nvt.write_bytes(original_nvt)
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

    def batch(entries, method="ti", **options):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_free_energy",
                arguments=dict(
                    method=method,
                    project_root=str(tmp_path),
                    temperature_k=300,
                    gromacs_dhdl_collections=entries,
                    **options,
                ),
            )
        )

    assembled = batch(collections)
    assert assembled["status"] == "ok", str(assembled)[:500]
    assert assembled["result"]["delta_kj_mol"] == pytest.approx(2)
    assert batch(collections, "bar")["result"]["delta_kj_mol"] == pytest.approx(2)
    assembled = batch(collections, "mbar", execute=True, dhdl_report=dict(destination="combined"))
    assert assembled["result"]["free_energy_differences_kj_mol"][0][-1] == pytest.approx(2)
    assert [r["state_index"] for r in assembled["result"]["gromacs_dhdl"]["windows"]] == [0, 1, 2]
    with (tmp_path / "combined/windows.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["production_seed"]) for row in rows] == [7, 7, 7]
    assert [row["production_binding_sha256"] for row in rows] == [
        row["production_binding_sha256"] for row in sorted(windows, key=lambda w: w["state_index"])
    ]
    with (tmp_path / "combined/state-pairs.csv").open() as handle:
        energies = {
            (int(r["from_state"]), int(r["to_state"])): float(r["delta_kj_mol"])
            for r in csv.DictReader(handle)
        }
    assert energies[0, 2] == pytest.approx(2)
    assert energies[2, 0] == pytest.approx(-2)
    cut = [
        entry
        | dict(time_range_ps=[0.055, 0.135], max_sample_gap_ps=0.02, expected_last_time_ps=0.2)
        for entry in collections
    ]
    cropped = batch(cut, "mbar", include_sample_indices=True)
    assert cropped["status"] == "ok", str(cropped)[:400]
    assert cropped["result"]["free_energy_differences_kj_mol"][0][-1] == pytest.approx(2)
    for item in cropped["result"]["gromacs_dhdl"]["windows"]:
        assert item["selected_xvg_rows"] == [3, 4, 5, 6]
        assert item["recorded_time_range_ps"] == [0, 0.2]
        assert item["observed_time_range_ps"] == [0.06, 0.12]
        assert item["time_range_ps"] == [0.055, 0.135]
    for field, value in (("expected_last_time_ps", 0.135), ("max_sample_gap_ps", 0.01)):
        invalid = batch([cut[0] | {field: value}, *cut[1:]])
        assert invalid["status"] == "blocked"
        assert field in invalid["result"]["diagnostic"]
    changed = copy.deepcopy(collections)
    changed[0]["dhdl_inputs"]["gromacs_lambda_states"].reverse()
    assert batch(changed)["status"] == "blocked"
    assert batch([*collections, collections[0]], "mbar")["status"] == "blocked"
    wrong = copy.deepcopy(collections)
    wrong[0]["workdir"] = wrong[1]["workdir"]
    assert batch(wrong)["status"] == "blocked"
    multiple = copy.deepcopy(collections)
    candidates = multiple[0]["dhdl_inputs"]["gromacs_dhdl_windows"]
    candidates.append(copy.deepcopy(candidates[0]))
    candidates[1]["production"]["seed"] = 9
    assert batch(multiple)["status"] == "blocked"
    multiple[0]["seed"] = 7
    assert batch(multiple)["result"]["delta_kj_mol"] == pytest.approx(2)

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


def test_partial_dhdl_collections_require_explicit_survivor(tmp_path, monkeypatch):
    import json

    from packages.chem_compute_md.tests.test_gromacs_thermo_pipeline import STUB

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    from mcp_router_call import chem_compute_call_tool

    def local(**kwargs):
        assert kwargs["tool_id"] == "md-gromacs-collect"
        done = subprocess.run(
            ["bash", "-ec", shlex.split(kwargs["remote_command"])[-1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        return dict(status="completed", stdout=done.stdout, stderr=done.stderr, exit_code=0)

    monkeypatch.setattr(gromacs_runtime, "run_remote_process", local)
    states = [[0], [1]]
    entries = []
    for i in range(2):
        work = tmp_path / "project" / f"state-{i}"
        work.mkdir(parents=True)
        args = request(tmp_path, work)
        args.update(operation="collect", execute=True, execution_mode="assist", deffnm="fixed")
        args["pipeline"]["mdp"]["production"] += (
            f"\nref-t=300\nfree-energy=yes\nfep-lambdas=0 1\ninit-lambda-state={i}\nnstdhdl=10\n"
        )
        plan, blockers = _gromacs_run_plan(args, run_id="fixture")
        assert not blockers
        for name in args["expected_input_identity"]:
            (work / name).write_text("input\n")
        stub = STUB.replace("-o) file=", '-dhdl) cp native.xvg "$2" ;;\n            -o) file=')
        # Linear slope: dH/dlambda = 1 + lambda + 100(t-0.1), with t in ps.
        # Full-window time average is unchanged; a cut tests TI boundary integration.
        xvg = work / "native.xvg"
        _write(xvg, i, states, np.zeros((2, 11)), times=np.arange(11) / 50)
        lines = xvg.read_text().splitlines()
        for n, line in enumerate(lines):
            if not line.startswith("@"):
                fields = line.split()
                fields[2] = str(1 + i + 100 * (float(fields[0]) - 0.1))
                lines[n] = " ".join(fields)
        xvg.write_text("\n".join(lines) + "\n")
        for replica in plan["pipeline"]["replicas"]:
            subprocess.run(["bash", "-ec", stub + replica["bash"]], cwd=work, check=True)
        (work / "fixed.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t69\n")
        failed = gromacs_runtime.md_engine_gromacs_run(args)
        assert failed["status"] == "BLOCK" and not failed["collection_performed"]
        project = _project_collect(args, work)
        fragment = failed["dhdl_inputs"]
        assert fragment == project["dhdl_inputs"]
        assert fragment["excluded_seeds"] == [dict(seed=9, reason="incomplete_seed")]
        assert [w["production"]["seed"] for w in fragment["gromacs_dhdl_windows"]] == [7]
        entries.append(dict(workdir=project["workdir"], dhdl_inputs=fragment))

        (work / "fixed.replicas.tsv").write_text("seed\texit_code\n7\t0\n9\t0\n")
        (work / "r9_production.dhdl.xvg").write_text("changed\n")
        changed = gromacs_runtime.md_engine_gromacs_run(args)
        assert "gromacs_production_artifact_mismatch" in changed["blockers"]
        assert changed["dhdl_inputs"] == _project_collect(args, work)["dhdl_inputs"]
        assert changed["dhdl_inputs"]["excluded_seeds"] == [
            dict(seed=9, reason="unverified_dhdl_file")
        ]

    def estimate(**options):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_free_energy",
                arguments=dict(
                    project_root=str(tmp_path),
                    gromacs_dhdl_collections=entries,
                    temperature_k=300,
                    method="ti",
                    **options,
                ),
            )
        )

    assert estimate()["status"] == "blocked"
    for entry in entries:
        entry["seed"] = 9
    assert estimate()["status"] == "blocked"
    for entry in entries:
        entry["seed"] = 7
    result = estimate(execute=True, dhdl_report=dict(destination="surviving", compact=True))
    assert result["status"] == "ok", str(result)[:400]
    assert result["result"]["delta_kj_mol"] == pytest.approx(1.5)
    excluded = [dict(state_index=i, seed=9, reason="incomplete_seed") for i in range(2)]
    assert result["result"]["dhdl_exclusions"] == excluded
    saved = json.loads((tmp_path / "surviving" / "analysis.json").read_text())
    assert saved["result"]["dhdl_exclusions"] == excluded
    assert all(w["sample_count"] == 11 for w in saved["result"]["gromacs_dhdl"]["windows"])
    for entry in entries:
        entry["time_range_ps"] = [0.055, 0.135]
    cut = estimate(execute=True, dhdl_report=dict(destination="cut"))
    # Time midpoint 0.095 ps; substituting the measured midpoint 0.09 would give 0.5.
    assert cut["result"]["delta_kj_mol"] == pytest.approx(1)
    with (tmp_path / "cut/windows.csv").open() as handle:
        sources = list(csv.DictReader(handle))
    for r in sources:
        assert int(r["sample_count"]) == 4
        assert (float(r["start_ps"]), float(r["stop_ps"])) == (0.055, 0.135)
        assert (float(r["first_observation_ps"]), float(r["last_observation_ps"])) == (0.06, 0.12)
        assert (float(r["recorded_first_ps"]), float(r["recorded_last_ps"])) == (0, 0.2)

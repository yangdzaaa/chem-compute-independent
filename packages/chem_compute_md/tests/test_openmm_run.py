import asyncio
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)


def test_openmm_resume_advice_preserves_original_target(monkeypatch):
    from chem_compute_md.openmm_run import _production_action

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_delivery import _md_observations

    row = dict(seed=19, last_step=30, complete=True, reused_segments=3, new_segments=0,
               checkpoint_chain=dict(status="verified_parents"))

    def summary(**updates):
        runs = [row | updates]
        result = dict(
            source_mode="real.local", replicas=runs, next_action=_production_action(runs, 30, 8),
        )
        return _md_observations("md_engine_openmm_run", result)

    cached = summary()
    assert "no new production" in cached["next_action"] and cached["replicas"][0]["new_segments"] == 0
    assert "Reached original target" in summary(new_segments=1)["next_action"]
    advice = summary(last_step=22, complete=False)["next_action"]
    assert "22 of 30" in advice and "max_segments=1" in advice
    assert "max_segments=1" not in summary(error="mismatch", complete=False)["next_action"]
    assert "unverified" in summary(checkpoint_chain=dict(status="unrecorded_parents"))["next_action"]
    assert not _md_observations("md_engine_openmm_run", dict(source_mode="preview"))


def test_openmm_extension_recovery_distinguishes_child_and_snapshots(tmp_path):
    from types import SimpleNamespace

    from chem_compute_md.openmm_run import _missing_warmup_hint, _read_record

    protocol = SimpleNamespace(nvt_steps=4, npt_steps=4, production_steps=16, segment_steps=8)
    segment = tmp_path / "production-000000032"
    segment.mkdir()
    (segment / "trajectory.trr").touch()
    assert "snapshots cannot restore" in _missing_warmup_hint(tmp_path, protocol)
    record = dict(
        identity={}, start_step=24, end_step=32, extension_parent={"step": 24},
        files={"state.chk": "absent", "trajectory.trr": "", "thermo.tsv": ""},
    )
    (segment / "record.json").write_text(json.dumps(record))
    hint = _missing_warmup_hint(tmp_path, protocol)
    assert "unverified extension" in hint and "next_extend_from" in hint
    assert "execute=true, max_segments=0" in hint
    with pytest.raises(ValueError, match=r"production-000000032/state\.chk") as missing:
        _read_record(segment, {}, 24, 32)
    assert str(tmp_path) not in str(missing.value)


def test_reopen_extension_recovers_pins_only_for_zero_budget(tmp_path, monkeypatch):
    from chem_compute_md import openmm_run

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    protocol = skill_example(
        "chem-md-real-compute-runbook", "md_engine_openmm_run", case="local_checkpoint"
    )["protocol"]
    parent, child, last = [tmp_path / name for name in ("parent", "child", "last")]
    for directory, step, pin in ((child, 32, "a"), (last, 40, "b")):
        segment = directory / "seed-11" / f"production-{step:09}"
        segment.mkdir(parents=True)
        (segment / "record.json").write_text(json.dumps(dict(
            identity=dict(seed=11, protocol=protocol), start_step=step-8, end_step=step,
            parent_checkpoint_sha256=pin*64, extension_parent={},
        )))
    request = dict(output_dir=str(last))
    incomplete = openmm_run.reopen_extension(request)
    assert incomplete["status"] == "BLOCK" and incomplete["expected_parent_count"] == 2
    assert not incomplete["recorded_window"]["verified"] and "thermo_inputs" not in incomplete
    request.update(coordinate="water.gro", topology="water.top", parent_dirs=[str(parent), str(child)])
    monkeypatch.setattr(openmm_run, "run_openmm", lambda args: args)
    verification = openmm_run.reopen_extension(request)
    assert verification["max_segments"] == 0 and verification["execute"]
    assert verification["extend_from"] == dict(
        output_dir=str(parent), checkpoint_sha256="a"*64,
        history=[dict(output_dir=str(child), checkpoint_sha256="b"*64)],
    )


def _check_final_frame(replica, symbols):
    import mdtraj as md
    import numpy as np
    from ase.io import read

    exported = replica["final_frame"]
    assert exported["status"] == "verified"
    path = Path(exported["path"])
    assert path.suffix == ".extxyz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == exported["sha256"]
    atoms = read(path, format="extxyz")
    assert atoms.get_chemical_symbols() == symbols
    assert atoms.pbc.all()
    assert not atoms.has("momenta") and atoms.calc is None
    segment = replica["segments"][-1]
    assert atoms.info["source_trr_sha256"] == segment["files"]["trajectory.trr"]
    assert atoms.info["seed"] == replica["seed"]
    with md.open(segment["path"]) as reader:
        xyz, times, steps, boxes = reader.read()[:4]
    assert atoms.info["md_step"] == exported["step"] == steps[-1] == replica["last_step"]
    assert atoms.info["md_time_ps"] == pytest.approx(times[-1])
    np.testing.assert_allclose(atoms.positions, xyz[-1].astype(float) * 10, atol=6e-9, rtol=0)
    np.testing.assert_allclose(atoms.cell.array, boxes[-1].astype(float) * 10, atol=1e-12, rtol=0)
    return atoms


def test_openmm_engine_stdio(tmp_path):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    import numpy as np
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    gro = tmp_path / "input.gro"
    gro.write_text(
        "test\n3\n    1ARG     AR    1   0.100   0.100   0.100\n    2ARG     AR    2   0.900   0.900   0.900\n    3ARG     AR    3   1.500   1.500   1.500\n 2 2 2\n"
    )
    top = tmp_path / "test.top"
    ff_dir = tmp_path / "params"
    ff_dir.mkdir()
    main_parameters = ff_dir / "main.itp"
    main_parameters.write_text('#include "argon.itp"\n')
    force_field = ff_dir / "argon.itp"
    field = "[ atomtypes ]\nAR 18 39.95 0.0 A 0.34 0.99\n"
    force_field.write_text(field)
    top.write_text(
        '[ defaults ]\n1 2 yes 0.5 0.5\n#include "params/main.itp"\n[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0 39.95\n[ system ]\nArgon test\n[ molecules ]\nARG 3\n'
    )
    arguments = skill_example(
        "chem-md-real-compute-runbook", "md_engine_openmm_run", case="local_checkpoint"
    )
    for key in ("coordinate", "topology", "output_dir"):
        arguments[key] = str(tmp_path / arguments[key])
    run = Path(arguments["output_dir"])
    arguments["protocol"]["platform"] = "CPU"

    async def invoke():
        server = router_stdio_parameters(tmp_path, OPENMM_CPU_THREADS="1")
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            profile = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-engine", tool="md_engine_profile", arguments={}),
            )
            assert "CPU" in profile.structuredContent["result"]["local"]["openmm_platforms"]
            assert set(profile.structuredContent["result"]["local"]["executables"]) == {
                "gromacs", "lammps", "cp2k", "qe", "plumed"
            }
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-engine", tool="md_engine_openmm_run", detail="full"),
            )
            assert schema.structuredContent["tool_count"] == 1
            fields = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert fields["export_final_frame"]["default"] is False

            async def engine(args):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool="md_engine_openmm_run", arguments=args),
                )
                assert reply.structuredContent["result"] is not None, str(reply.structuredContent)
                value = reply.structuredContent["result"]
                if value["status"] in {"planned", "partial", "ok"}:
                    stage = reply.structuredContent["stage_response"]
                    # Reopening verifies real archives without an execute switch.
                    local = "reopen" in args or args["execute"]
                    assert stage["source_mode"] == value["source_mode"] == ("real.local" if local else "preview")
                    if "reopen" in args:
                        assert not stage["execution_performed"] and not stage["files_written"]
                    assert stage["execution_performed"] == value["execution_performed"]
                    assert stage["execution_completed"] == value["execution_completed"]
                    assert stage["files_written"] == value["files_written"]
                    assert not stage["scientific_qualification_passed"]
                    assert "probe only" not in value["qualification_boundary"]
                return value

            preview = await engine(arguments | dict(execute=False))
            assert preview["status"] == "planned", str(preview)
            assert preview["export_final_frame"] is True
            force_field.write_text(field.replace("AR 18 ", "AR "))
            missing = await engine(arguments)
            assert missing["status"] == "BLOCK" and "atomic numbers" in missing["diagnostic"]
            force_field.write_text(field)
            assert not run.exists()
            assert preview["topology"]["topology_sources"] == [
                dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                for path in (top, main_parameters, force_field)
            ]
            locked_seed = run / "seed-11"
            locked_seed.mkdir(parents=True)
            fd = os.open(locked_seed, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = await engine(arguments | dict(seeds=[11]))
                assert locked["status"] == "partial"
                assert not locked["execution_performed"] and not locked["files_written"]
                assert "OpenMM seed 11 is active" in locked["replicas"][0]["error"]
                assert not list(locked_seed.iterdir())
            finally:
                os.close(fd)
            started = await engine(arguments)
            assert started["status"] == "partial", str(started)
            assert started["execution_performed"] and not started["execution_completed"]
            assert [r["last_step"] for r in started["replicas"]] == [16, 16]
            assert not list(run.glob("*/final.extxyz"))
            result = await engine(dict(arguments, execute=True))
            assert result["status"] == "ok", str(result)
            assert result["execution_performed"] and result["execution_completed"]
            assert result["topology_sources"] == preview["topology"]["topology_sources"]
            assert all(row["input_identity"]["platform"] == "CPU" for row in result["replicas"])
            for row in result["replicas"]:
                _check_final_frame(row, ["Ar"] * 3)
                assert row["last_step"] == 24
                assert row["new_segments"] == row["reused_segments"] == 1
                assert row["temperature"]["degrees_of_freedom"] == 6
                assert row["interface_inputs"]["expected_last_step"] == 24
                assert row["interface_inputs"]["step_clock"]["first_step"] == 10
                assert row["checkpoint_chain"]["status"] == "verified_parents"
            # Extend only a completed seed. No re-equilibration, parent copies or overwritten files.
            child = tmp_path / "one-more"
            parent = result["replicas"][0]
            pin = parent["checkpoint_chain"]["last_checkpoint_sha256"]
            extra = dict(
                arguments, execute=False, seeds=[11], export_final_frame=False,
                output_dir=str(child), extend_from=dict(output_dir=str(run), checkpoint_sha256=pin),
            )
            wrong = extra | dict(extend_from=extra["extend_from"] | dict(checkpoint_sha256="0"*64))
            assert (await engine(wrong | dict(execute=True)))["status"] == "BLOCK"
            plan = await engine(extra)
            assert plan["status"] == "planned" and not child.exists()
            assert plan["extension_parent"]["first_new_step"] == 26
            assert plan["extension_parent"]["target_step"] == 32
            assert plan["extension_parent"]["independent_replica"] is False
            extra["execute"] = True
            extended = await engine(extra)
            branch = extended["replicas"][0]
            assert branch["extension_parent"] == plan["extension_parent"]
            assert branch["segments"][:-1] == parent["segments"]
            assert branch["segments"][-1]["parent_checkpoint_sha256"] == pin
            assert branch["last_step"] == 32 and branch["new_segments"] == 1
            assert not (child / "seed-11" / "equilibrated").exists()
            assert (await engine(extra))["status"] == "BLOCK"
            checked = await engine(extra | dict(max_segments=0))
            assert not checked["execution_performed"] and not checked["files_written"]
            assert checked["replicas"][0]["interface_inputs"] == branch["interface_inputs"]
            handoff = checked["thermo_inputs"]
            assert handoff == extended["thermo_inputs"]
            assert handoff["path"] == str(child)
            assert handoff["openmm_production"]["parent_output_dir"] == str(run)
            chain = checked["next_extend_from"]
            assert chain == extended["next_extend_from"]
            assert chain["history"] == [dict(
                output_dir=str(child),
                checkpoint_sha256=branch["checkpoint_chain"]["last_checkpoint_sha256"],
            )]
            again = extra | dict(
                execute=False, output_dir=str(tmp_path / "two-more"), extend_from=chain,
            )
            planned = await engine(again)
            assert planned["extension_parent"]["step"] == 32
            assert planned["extension_parent"]["target_step"] == 40
            assert not Path(again["output_dir"]).exists()
            stale = chain["history"][0] | dict(checkpoint_sha256=pin)
            for bad in ([stale], chain["history"] * 2):
                invalid = again | dict(extend_from=chain | dict(history=bad))
                assert (await engine(invalid))["status"] == "BLOCK"
            continued = await engine(again | dict(execute=True))
            recovered = await engine(again | dict(execute=True, max_segments=0))
            assert not recovered["execution_performed"] and not recovered["files_written"]
            assert continued["thermo_inputs"] == recovered["thermo_inputs"]
            assert recovered["thermo_inputs"]["openmm_production"]["extension_history"] == chain["history"]
            second = recovered["replicas"][0]
            reopened = await engine(dict(reopen=dict(
                output_dir=again["output_dir"], parent_dirs=[str(run), str(child)],
                coordinate=str(gro), topology=str(top),
            )))
            assert reopened["thermo_inputs"] == recovered["thermo_inputs"]
            assert reopened["reopen_inputs"]["max_segments"] == 0
            assert reopened["verification_only"] and not reopened["files_written"]
            # Only the explicitly pinned final child may be exported into a separate folder.
            folder = tmp_path / "gromacs-input"
            folder.mkdir()
            pin40 = reopened["gro_export_pin"]
            assert pin40["step"] == 40 and checked["gro_export_pin"]["step"] == 32

            async def export_gro(pin, directory):
                return await engine(reopened["reopen_inputs"] | dict(
                    export_verified_gro=dict(pin=pin, directory=str(directory)),
                ))

            assert (await export_gro(checked["gro_export_pin"], folder))["status"] == "BLOCK"
            assert (await export_gro(pin40, child))["status"] == "BLOCK"
            assert not list(folder.iterdir())
            exported = await export_gro(pin40, folder)
            assert exported["export_only"] and not exported["execution_performed"]
            assert exported["files_written"] and not exported["verification_only"]
            gro40 = exported["replicas"][0]["final_gro"]
            assert gro40["step"] == 40 and gro40["source_checkpoint_sha256"] == pin40["checkpoint_sha256"]
            assert Path(gro40["path"]).parent == folder
            existing = await export_gro(pin40, folder)
            assert existing["replicas"][0]["final_gro"]["status"] == "blocked"
            assert not existing["files_written"] and not existing["execution_performed"]
            assert second["segments"][:-1] == branch["segments"]
            assert second["last_step"] == 40 and second["new_segments"] == 0
            assert second["segments"][-1]["parent_checkpoint_sha256"] == chain["history"][0]["checkpoint_sha256"]
            assert handoff["openmm_production"]["seeds"] == [11]
            segments = [[s["path"] for s in row["segments"]] for row in result["replicas"]]
            whole = await engine(
                dict(
                    arguments,
                    execute=True,
                    max_segments=2,
                    output_dir=str(tmp_path / "whole"),
                    export_final_frame=False,
                )
            )
            assert whole["status"] == "ok"
            assert all("final_frame" not in row for row in whole["replicas"])
            exported = await engine(dict(arguments, output_dir=str(tmp_path / "whole")))
            assert not exported["execution_performed"] and exported["files_written"]
            for row in exported["replicas"]:
                assert row["new_segments"] == 0
                _check_final_frame(row, ["Ar"] * 3)
            # The last write contains one frame after the first 256.
            batch = await engine(
                arguments
                | dict(
                    seeds=[11],
                    output_dir=str(tmp_path / "batch"),
                    protocol=arguments["protocol"]
                    | dict(production_steps=514, segment_steps=514, platform="Reference"),
                )
            )
            assert batch["status"] == "ok", batch
            batched = batch["replicas"][0]
            _check_final_frame(batched, ["Ar"] * 3)
            with md.open(batched["segments"][0]["path"]) as reader:
                _, times, steps, _ = reader.read()[:4]
            np.testing.assert_array_equal(steps, np.arange(10, 523, 2))
            np.testing.assert_allclose(times, steps * 0.001)
            for resumed, uninterrupted in zip(result["replicas"], whole["replicas"], strict=True):
                for a, b in zip(resumed["segments"], uninterrupted["segments"], strict=True):
                    with md.open(a["path"]) as reader:
                        xyz, times, steps, boxes = reader.read()[:4]
                    with md.open(b["path"]) as reader:
                        reference = reader.read()
                    for actual, expected in zip(
                        (xyz, times, steps, boxes), reference[:4], strict=True
                    ):
                        np.testing.assert_array_equal(actual, expected)
                    with Path(a["thermo_path"]).open() as thermo:
                        rows = list(csv.DictReader(thermo, delimiter="\t"))
                    assert [int(row["step"]) for row in rows] == steps.tolist()
                    assert [float(row["time_ps"]) for row in rows] == pytest.approx(times)
                    assert [float(row["volume_nm3"]) for row in rows] == pytest.approx(
                        np.linalg.det(boxes)
                    )
                    assert all(float(row["kinetic_kj_mol"]) > 0 for row in rows)
                    assert all(np.isfinite(float(row["pressure_bar"])) for row in rows)
                    assert Path(a["checkpoint_path"]).is_file()
            analysis = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=result["replicas"][0]["interface_inputs"]
                    | dict(
                        replicas=[dict(seed=19, paths=segments[1])],
                        carbon=[1],
                        nitrogen=[2],
                        surface=[0],
                        edges_nm=[-0.9, 0, 0.9],
                        block_frames=4,
                        joint_blocks=True,
                    ),
                ),
            )
            observed = analysis.structuredContent["result"]
            truncated = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=result["replicas"][0]["interface_inputs"]
                    | dict(
                        paths=segments[0][1:],
                        carbon=[1],
                        nitrogen=[2],
                        surface=[0],
                        edges_nm=[-0.9, 0, 0.9],
                        block_frames=2,
                    ),
                ),
            )
            assert truncated.structuredContent["status"] == "error"
            assert "first integrator step" in str(truncated.structuredContent["error"])
            evidence = observed["replicas"][0]["joint_blocks"]
            assert evidence["seed"] == 11
            assert evidence["blocks"][1]["first_step"] == 18
            assert evidence["blocks"][1]["last_step"] == 24
            assert evidence["blocks"][1]["C_mean_mol_L"] == pytest.approx(
                observed["replicas"][0]["C"]["block_means_mol_L"][1]
            )
            assert len(evidence["segments"][0]["sha256"]) == 64
            assert observed is not None, str(analysis.structuredContent)
            assert observed["replicas"][0]["time_ps"] == pytest.approx(
                [0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.022, 0.024]
            )
            directional = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=result["replicas"][0]["interface_inputs"]
                    | dict(
                        replicas=[dict(seed=19, paths=segments[1])],
                        carbon=[1],
                        nitrogen=[2],
                        surface=[0],
                        edges_nm=[-0.9, 0.9],
                        detail="density",
                        block_frames=4,
                        msd_block_max_lag_frames=3,
                        msd_directional=dict(drift_atoms=[0]),
                    ),
                ),
            )
            for run_result, paths in zip(
                directional.structuredContent["result"]["replicas"], segments, strict=True
            ):
                observed = run_result["block_msd"]["directional"]["nonaffine"]
                components = []
                for path in paths:
                    with md.open(path) as reader:
                        coords, _, _, box = reader.read()[:4]
                    lengths = np.diagonal(box, axis1=1, axis2=2)
                    df = np.diff(coords / lengths[:, None, :], axis=0)
                    increments = (df - np.rint(df)) * lengths[1:, None, :]
                    reference = (increments[:, 1:] - increments[:, :1]).cumsum(axis=0)
                    reference = np.concatenate((np.zeros((1, 2, 3)), reference))
                    components.append(
                        [
                            np.mean((reference[lag:] - reference[:-lag]) ** 2, axis=(0, 1))
                            for lag in (1, 2, 3)
                        ]
                    )
                expected = np.mean(components, axis=0)
                assert observed["parallel"]["msd_nm2"] == pytest.approx(
                    expected[:, :2].sum(axis=1), abs=5e-9
                )
                assert observed["normal"]["msd_nm2"] == pytest.approx(expected[:, 2], abs=5e-9)
            force_field.write_text(field.replace("0.99", "0.98"))
            incompatible = await engine(arguments)
            assert incompatible["status"] == "partial"
            assert [row["complete"] for row in incompatible["replicas"]] == [False, False]
            assert all("checkpoint identity" in row["error"] for row in incompatible["replicas"])
            force_field.write_text(field + "; provenance only\n")
            compatible = await engine(arguments)
            assert compatible["status"] == "ok"
            assert not compatible["execution_performed"] and not compatible["files_written"]
            assert compatible["execution_completed"]
            assert (
                compatible["topology_sources"][-1]["sha256"]
                != result["topology_sources"][-1]["sha256"]
            )
            assert [row["new_segments"] for row in compatible["replicas"]] == [0, 0]
            assert all(r["final_frame"]["reused"] for r in compatible["replicas"])
            collision = run / "seed-23"
            collision.symlink_to(locked_seed, target_is_directory=True)
            isolated = await engine(arguments | dict(seeds=[11, 23, 19]))
            assert isolated["status"] == "partial"
            assert "symlink" in isolated["replicas"][1]["error"]
            assert isolated["replicas"][2]["complete"] is True
            assert not isolated["files_written"] and not isolated["execution_performed"]
            final = Path(compatible["replicas"][0]["final_frame"]["path"])
            final.write_bytes(b"unrelated")
            conflict = await engine(arguments)
            assert conflict["status"] == "partial"
            assert conflict["replicas"][0]["complete"] is True
            assert conflict["replicas"][0]["final_frame"]["status"] == "blocked"
            assert conflict["replicas"][1]["final_frame"]["reused"]
            assert final.read_bytes() == b"unrelated"
            final.unlink()
            # A wrong seed's TRR can have the same grid and a matching file
            # receipt. The checkpoint must still agree with its positions.
            last = Path(segments[0][-1])
            receipt = last.with_name("record.json")
            original_trr, original_record = last.read_bytes(), receipt.read_bytes()
            last.write_bytes(Path(segments[1][-1]).read_bytes())
            swapped = json.loads(original_record)
            swapped["files"]["trajectory.trr"] = hashlib.sha256(last.read_bytes()).hexdigest()
            receipt.write_text(json.dumps(swapped))
            mismatch = await engine(arguments)
            assert mismatch["status"] == "partial"
            assert "disagrees" in mismatch["replicas"][0]["final_frame"]["diagnostic"]
            assert not final.exists() and not mismatch["execution_performed"]
            last.write_bytes(original_trr)
            receipt.write_bytes(original_record)
            warmup = locked_seed / "equilibrated" / "record.json"
            previous = warmup.read_bytes()
            incomplete = json.loads(previous)
            del incomplete["equilibration"]
            warmup.write_text(json.dumps(incomplete))
            damaged = await engine(arguments)
            assert damaged["status"] == "partial"
            assert "equilibration" in damaged["replicas"][0]["error"]
            assert damaged["replicas"][1]["complete"]
            warmup.write_bytes(previous)
            recovered = await engine(arguments)
            assert recovered["replicas"][0]["new_segments"] == 0
            _check_final_frame(recovered["replicas"][0], ["Ar"] * 3)
            Path(segments[0][-1]).write_bytes(b"truncated")
            retry = await engine(dict(arguments, execute=True))
            assert retry["status"] == "partial"
            assert "identity changed" in retry["replicas"][0]["error"]
            assert retry["replicas"][1]["new_segments"] == 0

    asyncio.run(invoke())


@pytest.mark.parametrize("case", ["distance_umbrella", "ideal_distance", "ideal_grid"])
def test_openmm_distance_umbrella_stdio(tmp_path, case):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    import numpy as np
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    tool = "md_engine_openmm_run"
    args = skill_example("chem-md-real-compute-runbook", tool, case=case)
    side, epsilon = (4, 0) if case.startswith("ideal_") else (2, 0.99)
    (tmp_path / args["coordinate"]).write_text(
        "Argon\n2\n    1ARG     AR    1   0.100   0.100   0.100\n"
        f"    2ARG     AR    2{side - 0.3:8.3f}   0.100   0.100\n {side} {side} {side}\n"
    )
    (tmp_path / args["topology"]).write_text(
        f"[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\nAR 18 39.95 0.0 A 0.34 {epsilon}\n"
        "[ moleculetype ]\nARG 1\n[ atoms ]\n1 AR 1 ARG AR 1 0 39.95\n"
        "[ system ]\nPair\n[ molecules ]\nARG 2\n"
    )

    async def invoke():
        server = router_stdio_parameters(tmp_path, OPENMM_CPU_THREADS="1")
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=tool, detail="input")
            )
            props = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert "distance_umbrella" in props
            analysis_schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tool="md_analysis_bias", detail="input"),
            )
            props = analysis_schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            window = props["trajectory_windows"]["items"]["properties"]
            assert {"step_clock", "segment_sha256", "distance_pair"} <= window.keys()

            async def call(options, name=tool, *, error=None):
                server = "md-engine" if name == tool else "md-analysis"
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(server=server, tool=name, arguments=options)
                )
                payload = response.structuredContent
                if error is not None:
                    assert payload["status"] == "error" and error in str(payload["error"])
                    return None
                assert payload["result"] is not None, str(payload["error"])
                assert not payload["stage_response"]["scientific_qualification_passed"]
                return payload["result"]

            if case == "ideal_grid":
                await _check_ideal_grid(tmp_path, args, call)
                return
            if case == "ideal_distance":
                await _check_ideal_distance(args, call)
                return

            assert "distance_umbrella_grid" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            await _check_grid_resume(tmp_path, call)
            settings = args["distance_umbrella"]
            for pair in [[0, 0], [0, 2]]:
                bad = await call(args | dict(distance_umbrella=settings | dict(distance_pair=pair)))
                assert bad["status"] == "BLOCK", bad
            windows = []
            segment_hashes = []
            all_distances = []
            for folder, seed, center in [("window-a", 11, 0.40), ("window-b", 19, 0.42)]:
                options = args | dict(
                    distance_umbrella=settings | dict(center=center),
                    output_dir=folder,
                    seeds=[seed],
                )
                preview = await call(options | dict(execute=False))
                assert preview["status"] == "planned" and not (tmp_path / folder).exists()
                first = await call(options)
                assert first["status"] == "partial", first
                assert "bias_window" not in first["replicas"][0]
                incompatible = await call(options | dict(distance_umbrella=settings | dict(k=200)))
                assert "checkpoint identity" in incompatible["replicas"][0]["error"]
                result = await call(options)
                assert result["status"] == "ok", result
                row = result["replicas"][0]
                assert row["new_segments"] == row["reused_segments"] == 1
                _check_final_frame(row, ["Ar"] * 2)
                windows.append(row["bias_window"])
                segment_hashes.append([s["files"]["trajectory.trr"] for s in row["segments"]])
                endpoint = row["umbrella_endpoint"]
                assert endpoint["molecules"] == 2
                for item in row["segments"]:
                    with md.open(item["path"]) as reader:
                        xyz, _, _, box = reader.read()[:4]
                    d = xyz[:, 1].astype(float) - xyz[:, 0]
                    lengths = box.diagonal(axis1=1, axis2=2)
                    assert np.all(d[:, 0] > lengths[:, 0] / 2)
                    d -= lengths * np.rint(d / lengths)
                    all_distances.extend(np.linalg.norm(d, axis=1))
                assert endpoint["distance_nm"] == pytest.approx(all_distances[-1], abs=3e-7)
                assert endpoint["bias_kj_mol"] == pytest.approx(
                    0.5 * settings["k"] * (all_distances[-1] - center) ** 2, abs=2e-6
                )
            edges = np.linspace(0, 1, 51).tolist()
            request = dict(
                edges=edges,
                trajectory_windows=windows,
                distance_pair=settings["distance_pair"],
                topology=row["interface_inputs"]["topology"],
                temperature_k=300,
                cv_unit="nm",
                time_range_ps=[0.026, 0.536],
            )
            support = await call(request | dict(overlap_only=True), "md_analysis_bias")
            # These 0.512 ps traces can be disjoint across OpenMM builds.
            # The ordered TRR histograms, not the PRNG seed, decide support.
            raw = [np.histogram(v, edges)[0] for v in np.split(np.array(all_distances), 2)]
            connected = bool(np.any((raw[0] > 0) & (raw[1] > 0)))
            assert support["overlap_diagnostics"][0]["status"] == (
                "connected" if connected else "disconnected"
            )
            assert not support["pmf_computed"]
            for bins in (50, 100, 200):
                grid = np.linspace(0, 1, bins + 1).tolist()
                hist = [np.histogram(v, grid)[0] for v in np.split(np.array(all_distances), 2)]
                overlap = 1 - np.abs(hist[0] - hist[1]).sum() / (2 * 256)
                diagnosis = await call(
                    request | dict(edges=grid, min_overlap=0.1, overlap_only=True),
                    "md_analysis_bias",
                )
                report = diagnosis["overlap_diagnostics"][0]
                assert report["neighbor_overlap"] == pytest.approx([overlap])
                assert bool(report["weak_pairs"]) == (overlap < 0.1)
                assert (report["status"] == "disconnected") == (overlap == 0)
                assert not diagnosis["pmf_computed"]
            for method in ("wham", "mbar"):
                if not connected:
                    await call(
                        request | dict(estimator=method),
                        "md_analysis_bias",
                        error="disconnected histogram overlap",
                    )
                    continue
                await call(
                    request | dict(estimator=method, min_overlap=1.0),
                    "md_analysis_bias",
                    error="neighbor overlap below",
                )
                analysis = await call(request | dict(estimator=method), "md_analysis_bias")
                assert analysis["counts"] == np.histogram(all_distances, edges)[0].tolist()
                assert sum(analysis["probability_mass"]) == pytest.approx(1)
                assert [item["samples"] for item in analysis["sources"]] == [256, 256]
                assert [s["segment_sha256"] for s in analysis["sources"]] == segment_hashes
                for source in analysis["sources"]:
                    assert source["topology_sha256"] == row["input_identity"]["coordinate_sha256"]
                    assert source["selected_step_range"] == [26, 536]
                assert analysis["scientific_qualification_passed"] is False

    asyncio.run(invoke())


def _direct_distance_ess(distances):
    """Direct lag products, not the FFT used in the sampling diagnostic."""
    import numpy as np

    x = distances - np.mean(distances)
    power = x @ x
    g = 1.0
    for lag in range(1, len(x)):
        correlation = (x[:-lag] @ x[lag:]) / power
        if lag > 3 and correlation <= 0:
            break
        g += 2 * correlation
    return len(x) / max(g, 1.0)


def _two_window_weights(samples, method, edges, rt):
    """Two equal sample sizes: solve a scalar state-occupancy equation."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import expit

    x = samples
    if method == "wham":
        midpoints = (edges[1:] + edges[:-1]) / 2
        x = midpoints[np.searchsorted(edges, x, side="right") - 1]
    u0 = 250 * (x - 0.5) ** 2 / rt
    u1 = 250 * (x - 0.565) ** 2 / rt
    offset = brentq(lambda f: expit(f + u0 - u1).mean() - 0.5, -100, 100)
    weights = 1 / (np.exp(-u0) + np.exp(offset - u1))
    return weights / weights.sum()


async def _check_ideal_grid(tmp_path, args, call):
    import mdtraj as md
    import numpy as np

    root = tmp_path / args["output_dir"]

    def snapshot(seed):
        return {p: p.stat().st_mtime_ns for p in (root / f"seed-{seed}").rglob("*")}

    assert (await call(args | dict(advance_seeds=[113])))["status"] == "BLOCK"
    assert not root.exists()
    first = await call(args)
    assert first["status"] == "partial" and "analysis_inputs" not in first
    frozen = snapshot(111)
    # Another worker holds the first window. Only advance the second.
    fd = os.open(root / "seed-111", os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        partial = await call(args | dict(advance_seeds=[112]))
    finally:
        os.close(fd)
    assert "analysis_inputs" not in partial and snapshot(111) == frozen
    held, complete = partial["replicas"]
    assert "active" in held["error"] and held["verification_only"]
    assert complete["complete"] and complete["new_segments"] == 1
    frozen = snapshot(112)
    final = await call(args | dict(advance_seeds=[111]))
    assert final["status"] == "ok" and snapshot(112) == frozen
    resumed, verified = final["replicas"]
    assert resumed["new_segments"] == resumed["reused_segments"] == 1
    assert verified["verification_only"] and verified["new_segments"] == 0
    assert verified["segments"] == complete["segments"]
    inputs = final["analysis_inputs"]
    replay = await call(args | dict(max_segments=0))
    assert not replay["execution_performed"] and not replay["files_written"]
    assert replay["analysis_inputs"] == inputs
    check = await call(inputs, "md_analysis_bias")
    assert check["overlap_diagnostics"][0]["neighbor_overlap"][0] > 0.25
    traces = []
    for row in final["replicas"]:
        parts = []
        for segment in row["segments"]:
            with md.open(segment["path"]) as reader:
                xyz, _, _, cells = reader.read()[:4]
            delta = xyz[:, 1].astype(float) - xyz[:, 0]
            lengths = cells.diagonal(axis1=1, axis2=2)
            assert lengths.min() > 2 * inputs["edges"][-1]
            delta -= lengths * np.rint(delta / lengths)
            parts.append(np.linalg.norm(delta, axis=1))
        traces.append(np.concatenate(parts))
    samples = np.concatenate(traces)
    edges = np.array(inputs["edges"])
    rt = 300 * 0.00831446261815324
    truth = -rt * np.log((0.60**3 - 0.56**3) / (0.52**3 - 0.48**3))
    for method in ("wham", "mbar"):
        request = inputs | dict(
            overlap_only=False,
            estimator=method,
            min_overlap=0.25,
            blocks=2,
            reference_bin=12,
            project_root=str(tmp_path),
            execute=True,
            report=dict(destination=method, compact=True),
        )
        result = await call(request, "md_analysis_bias")
        assert not result["scientific_qualification_passed"]
        folder = tmp_path / method
        analysis = json.loads((folder / "analysis.json").read_bytes())["result"]
        for trace, source in zip(traces, analysis["sources"], strict=True):
            assert source["samples"] == len(trace) == 2000
            assert source["frames_outside_full_shell"] == 0
            assert source["effective_samples"] == pytest.approx(_direct_distance_ess(trace))
        weights = _two_window_weights(samples, method, edges, rt)
        if method == "mbar":
            assert analysis["weight_ess"] == pytest.approx(1 / (weights @ weights))
        mass = np.histogram(samples, edges, weights=weights)[0]
        with (folder / "pmf.csv").open() as file:
            rows = list(csv.DictReader(file))
        np.testing.assert_allclose([float(r["probability_mass"]) for r in rows], mass, atol=1e-8)
        delta = float(rows[14]["relative_pmf_kj_mol"])
        assert delta == pytest.approx(-rt * np.log(mass[14] / mass[12]), abs=1e-7)
        # Small correlated run: a coarse physical sanity check, not convergence.
        assert abs(delta - truth) < rt


async def _check_grid_resume(tmp_path, call):
    import mdtraj as md
    import numpy as np

    args = skill_example(
        "chem-md-real-compute-runbook", "md_engine_openmm_run", case="distance_grid"
    )
    folder = tmp_path / args["output_dir"]
    grid = args["distance_umbrella_grid"]
    assert (await call(args | dict(execute=False)))["distance_umbrella_grid"] == grid
    assert (await call(args | dict(max_segments=0)))["status"] == "BLOCK"
    assert (await call(args | dict(seeds=[11, 19, 23])))["status"] == "BLOCK"
    assert not folder.exists()
    partial = await call(args)
    assert partial["status"] == "partial" and "analysis_inputs" not in partial

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in folder.rglob("*")}

    before = snapshot()
    verify = args | dict(max_segments=0)
    recovered = await call(verify)
    assert recovered["verification_only"] and recovered["status"] == "partial"
    assert not recovered["execution_performed"] and not recovered["files_written"]
    assert "analysis_inputs" not in recovered
    assert all(row["new_segments"] == 0 for row in recovered["replicas"])
    absent = await call(verify | dict(seeds=[11, 23]))
    assert "missing checkpoint directory" in absent["replicas"][1]["error"]
    assert snapshot() == before
    completed = await call(args)
    assert completed["status"] == "ok"
    assert all(row["new_segments"] == row["reused_segments"] == 1 for row in completed["replicas"])
    before = snapshot()
    restored = await call(verify)
    assert not restored["execution_performed"] and not restored["files_written"]
    assert snapshot() == before
    inputs = restored["analysis_inputs"]
    assert inputs == completed["analysis_inputs"]
    assert inputs["trajectory_windows"] == [r["bias_window"] for r in restored["replicas"]]
    assert inputs["time_range_ps"] == [0.032, 4.12] and inputs["overlap_only"]
    assert [w["center"] for w in inputs["trajectory_windows"]] == [0.4, 0.42]
    assert [w["openmm_source"]["seed"] for w in inputs["trajectory_windows"]] == [11, 19]
    support = await call(inputs, "md_analysis_bias")
    assert support["overlap_diagnostics"][0]["status"] == "connected"
    assert all(s["openmm_source_checked"] for s in support["sources"])
    distances = []
    for run in restored["replicas"]:
        for segment in run["segments"]:
            with md.open(segment["path"]) as reader:
                xyz, _, _, cells = reader.read()[:4]
            delta = xyz[:, 1].astype(float) - xyz[:, 0]
            lengths = cells.diagonal(axis1=1, axis2=2)
            delta -= lengths * np.rint(delta / lengths)
            distances.extend(np.linalg.norm(delta, axis=1))
    for method in ("wham", "mbar"):
        solve = inputs | dict(overlap_only=False, estimator=method)
        await call(solve | dict(min_overlap=1.0), "md_analysis_bias", error="neighbor overlap below")
        pmf = await call(solve, "md_analysis_bias")
        assert pmf["counts"] == np.histogram(distances, inputs["edges"])[0].tolist()
        assert sum(pmf["probability_mass"]) == pytest.approx(1)
        assert not pmf["scientific_qualification_passed"]
        for source, run in zip(pmf["sources"], restored["replicas"], strict=True):
            assert source["samples"] == 512 and source["selected_step_range"] == [32, 4120]
            assert source["segment_sha256"] == [s["files"]["trajectory.trr"] for s in run["segments"]]
            assert source["topology_sha256"] == run["input_identity"]["coordinate_sha256"]
    # A modified checkpoint chain cannot produce a handoff or trigger a repair.
    segment = Path(restored["replicas"][0]["segments"][-1]["thermo_path"])
    segment.write_text("changed")
    before = snapshot()
    conflict = await call(verify)
    assert "analysis_inputs" not in conflict
    assert "output identity changed" in conflict["replicas"][0]["error"]
    assert snapshot() == before


async def _check_ideal_distance(args, call):
    import mdtraj as md
    import numpy as np

    grids = [[] for _ in args["seeds"]]
    for i, center in enumerate((35, 45, 55, 65)):
        options = args | dict(
            output_dir=f"r{center}",
            seeds=[seed + i for seed in args["seeds"]],
            distance_umbrella=args["distance_umbrella"] | dict(center=center / 100),
        )
        assert (await call(options | dict(execute=False)))["status"] == "planned"
        partial = await call(options)
        assert partial["status"] == "partial"
        result = await call(options)
        assert result["status"] == "ok"
        for grid, prior, row in zip(grids, partial["replicas"], result["replicas"], strict=True):
            assert row["new_segments"] == row["reused_segments"] == 2
            assert row["checkpoint_chain"]["status"] == "verified_parents"
            assert prior["segments"] == row["segments"][:2]
            _check_final_frame(row, ["Ar", "Ar"])
            window = row["bias_window"]
            assert window["openmm_source"]["seed"] == row["seed"]
            assert window["step_clock"] == row["interface_inputs"]["step_clock"]
            assert window["segment_sha256"] == [s["files"]["trajectory.trr"] for s in row["segments"]]
            assert window["distance_pair"] == [0, 1]
            grid.append(window)
            for segment in row["segments"]:
                with md.open(segment["path"]) as reader:
                    xyz, times, steps, cells = reader.read()[:4]
                thermo = np.loadtxt(segment["thermo_path"], skiprows=1)
                np.testing.assert_array_equal(steps, thermo[:, 0])
                np.testing.assert_allclose(times, steps * 0.004, rtol=1e-7)
                np.testing.assert_allclose(thermo[:, 1], steps * 0.004, atol=1e-9, rtol=0)
                lengths = cells.diagonal(axis1=1, axis2=2)
                delta = xyz[:, 1].astype(float) - xyz[:, 0]
                r = np.linalg.norm(delta - lengths * np.rint(delta / lengths), axis=1)
                assert np.all(2 * r < lengths.min(axis=1))
                # No other potential. Use the position precision of the saved TRR.
                np.testing.assert_allclose(thermo[:, 2], 250 * (r - center / 100) ** 2, atol=2e-4)

    bias = "md_analysis_bias"
    request = skill_example("chem-md-real-compute-runbook", bias, case="ideal_distance")
    request["trajectory_windows"] = [window for grid in grids for window in grid]
    first, second = grids[0][:2]
    # A seed cannot be relabelled or dropped from a new checkpoint receipt.
    changed = first | dict(openmm_source=first["openmm_source"] | dict(seed=123456))
    await call(
        request | dict(trajectory_windows=[changed, second]),
        bias,
        error="restraint or segment identity",
    )
    # Different TRRs and window positions do not prove independent random streams.
    from chem_compute_md.trajectory_sources import umbrella_window_digest

    fork = grids[1][1].copy()
    pin = fork["openmm_source"] = fork["openmm_source"] | dict(seed=first["openmm_source"]["seed"])
    pin["window_sha256"] = umbrella_window_digest(
        fork, fork["segment_sha256"], pin["atom_order_sha256"], pin["ensemble_sha256"]
    )
    shared = [first, second, grids[1][0], fork]
    await call(
        request | dict(trajectory_windows=shared, overlap_only=False, reference_bin=25),
        bias,
        error="reused OpenMM seed",
    )
    # The 0.08 ps intervals at 370 ps cannot pass the scalar diagnostic's
    # uniformity test from TRR float32 times alone. Never assume a clock.
    incomplete = [{k: v for k, v in w.items() if k != "step_clock"} for w in (first, second)]
    await call(request | dict(trajectory_windows=incomplete), bias, error="sampling clock")
    # Older unbound trajectories had neither the clock nor an OpenMM identity.
    raw = [{k: v for k, v in w.items() if k != "openmm_source"} for w in incomplete]
    legacy = await call(request | dict(trajectory_windows=raw), bias)
    for source in legacy["sources"]:
        assert not source["openmm_source_checked"]
        assert source["effective_samples"] is None
        assert source["sampling_status"] == "time_grid_not_uniform_increasing"

    # Select only the last half. The entire production chain must still be checked.
    suffix = first["continuations"]
    missing = first | dict(path=suffix[0], continuations=suffix[1:])
    missing["segment_sha256"] = first["segment_sha256"][1:]
    for altered, message in [
        (missing, "first integrator step"),
        (first | dict(path=second["path"]), "segment hashes differ"),
        (first | dict(distance_pair=[0, 2]), "differs from umbrella restraint"),
        (first | dict(step_clock=first["step_clock"] | dict(dt_ps=0.002)), "XDR time disagrees"),
    ]:
        await call(
            request | dict(trajectory_windows=[altered, second], time_range_ps=[210.08, 370]),
            bias,
            error=message,
        )
    support = await call(request, bias)
    assert len(support["overlap_diagnostics"]) == 3 and not support["pmf_computed"]
    for report in support["overlap_diagnostics"]:
        assert report["status"] == "connected" and min(report["neighbor_overlap"]) >= 0.25
    for source in support["sources"]:
        assert source["openmm_source_checked"]
        assert source["sampling_time_basis"] == "validated_step_clock"
        assert source["selected_step_range"] == [12520, 92500]
        assert source["time_range_ps"] == pytest.approx([50.08, 370])
        assert source["samples"] == 4000 and 0 < source["effective_samples"] < 4000

    # Ideal radial density is proportional to r². Integrate over each bin,
    # then compare only the interior spanned by the restraint centers.
    edges = np.asarray(request["edges"])
    truth = -0.00831446261815324 * 300 * np.log(np.diff(edges**3) / np.diff(edges))
    middle = slice(17, 33)
    ref = 25
    for method in ("wham", "mbar"):
        profile = await call(
            request | dict(
                estimator=method, overlap_only=False, reference_bin=ref, blocks=4,
                replica_pmf_tolerance_kj_mol=0.75,
            ),
            bias,
        )
        assert not profile["scientific_qualification_passed"]
        assert sum(profile["counts"]) == 48000
        pmf = np.asarray(profile["pmf_kj_mol"], float)
        error = (pmf - pmf[ref] - (truth - truth[ref]))[middle]
        assert np.sqrt(np.mean(error**2)) < 0.30 and np.max(abs(error)) < 0.60
        uncertainty = profile["replica_uncertainty"]
        replicas = np.asarray([r["relative_pmf_kj_mol"][middle] for r in uncertainty["replicas"]])
        np.testing.assert_allclose(
            uncertainty["relative_sem_kj_mol"][middle], replicas.std(axis=0, ddof=1) / np.sqrt(3)
        )
        assert all(r["time_blocks"]["count"] == 4 for r in uncertainty["replicas"])
        consistency = uncertainty["consistency"]
        assert consistency["status"] == "outside_tolerance"
        assert consistency["outside_tolerance_bins"] == [
            i for i, span in enumerate(consistency["span_kj_mol"]) if span is not None and span > 0.75
        ]
        if method == "mbar":
            assert profile["state_overlap"]["spectral_gap"] > 0


def test_amber_openmm_engine_checkpoint(tmp_path):
    pytest.importorskip("openmm")
    parmed = pytest.importorskip("parmed")
    mdtraj = pytest.importorskip("mdtraj")
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    structure = parmed.Structure()
    atom_type = parmed.AtomType("AR", 1, 39.948, 18)
    atom_type.set_lj_params(0.2, 1.89)
    for residue_number, charge in enumerate((0.25, -0.25), start=1):
        atom = parmed.Atom(name="AR", type="AR", atomic_number=18, mass=39.948, charge=charge)
        atom.atom_type = atom_type
        structure.add_atom(atom, "AR", residue_number)
    structure.box = [20, 20, 20, 90, 90, 90]
    structure.coordinates = [[1, 1, 1], [10, 10, 10]]
    tool = "md_engine_openmm_run"
    arguments = skill_example("chem-md-real-compute-runbook", tool, case="amber_checkpoint")
    for key in ("coordinate", "topology", "output_dir"):
        arguments[key] = str(tmp_path / arguments[key])
    structure.save(arguments["topology"], format="amber")
    structure.save(arguments["coordinate"], format="rst7")
    bad_coordinates = tmp_path / "mismatch.rst7"
    structure[:1].save(str(bad_coordinates), format="rst7")

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=tool, detail="full")
            )
            assert "PRMTOP" in schema.structuredContent["tools"][0]["description"]

            async def run(options):
                result = await session.call_tool(
                    "chem_compute_call_tool", dict(server="md-engine", tool=tool, arguments=options)
                )
                assert result.structuredContent["result"] is not None, result.structuredContent
                return result.structuredContent["result"]

            blocked = await run(dict(arguments, coordinate=str(bad_coordinates), execute=False))
            assert blocked["status"] == "BLOCK"
            assert "atom count" in str(blocked)
            preview = await run(dict(arguments, execute=False))
            assert preview["status"] == "planned"
            assert preview["topology"]["atom_mapping"] == "file_order_and_count_only"
            assert preview["topology"]["net_charge_e"] == pytest.approx(0)
            assert preview["topology"]["volume_nm3"] == pytest.approx(8)
            assert preview["topology"]["charge_audit"]["checked_atoms"] == 2
            bad_audit = arguments["charge_audit"] | dict(
                atoms=[
                    dict(index=0, name="AR", charge_e=-0.25),
                    dict(index=1, name="AR", charge_e=0.25),
                ]
            )
            wrong = await run(dict(arguments, charge_audit=bad_audit))
            assert wrong["status"] == "BLOCK"
            assert "charge_audit mismatch at atom 0" in wrong["diagnostic"]
            assert not Path(arguments["output_dir"]).exists()
            started = await run(arguments)
            assert started["status"] == "partial", started
            completed = await run(arguments)
            assert completed["status"] == "ok", completed
            assert completed["scientific_qualification_passed"] is False
            assert completed["charge_audit"] == preview["topology"]["charge_audit"]
            for replica in completed["replicas"]:
                _check_final_frame(replica, ["Ar"] * 2)
                assert replica["last_step"] == 16
                assert replica["new_segments"] == replica["reused_segments"] == 1
                handoff = replica["interface_inputs"]
                assert handoff["topology"] == arguments["topology"]
                frames = mdtraj.load(handoff["paths"], top=handoff["topology"])
                assert (frames.n_frames, frames.n_atoms) == (4, 2)

    asyncio.run(invoke())


@pytest.mark.skipif(not shutil.which("packmol"), reason="Packmol unavailable")
def test_packed_water_mixed_salt_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    mda = pytest.importorskip("MDAnalysis")
    md = pytest.importorskip("mdtraj")
    import numpy as np
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages/chem_compute_core/tests"))
    from test_md_profile_handoff import coupled

    box = [3, 3, 4]
    gro = tmp_path / "cell.gro"
    top = tmp_path / "cell.top"
    water = [("OW", "O", [0, 0, 0]), ("HW1", "H", [1, 0, 0]), ("HW2", "H", [-1 / 3, 0.94281, 0])]

    def ion(name, element):
        return [(name, element, [0, 0, 0])]

    templates = {
        "EL": [("AU", "Au", [15, 15, 10]), ("AU", "Au", [15, 15, 30])],
        "SOL": water,
        "NA": ion("NA", "Na"),
        "MG": ion("MG", "Mg"),
        "CL": ion("CL", "Cl"),
        "MRC": [("C", "C", [9, 15, 6])],
        "MRN": [("N", "N", [21, 15, 6])],
    }
    for name, atoms in templates.items():
        (tmp_path / f"{name}.pdb").write_text(
            "".join(
                f"HETATM{i:5d} {atom:>4} {name:>3} A   1    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {symbol:>2}\n"
                for i, (atom, symbol, (x, y, z)) in enumerate(atoms, 1)
            )
            + "END\n"
        )
    chlorine = dict(name="CL", coefficient=1, charge_e=-1)
    recipe = dict(
        box_nm=box,
        tolerance_angstrom=2.4,
        seed=31,
        components=[
            dict(name="EL", fixed=True, count=1, charge_e=0),
            dict(name="SOL", count=12, charge_e=0),
            dict(name="MRC", fixed=True, count=1, charge_e=0),
            dict(name="MRN", fixed=True, count=1, charge_e=0),
        ],
        salts=[
            dict(
                name="NaCl",
                target_mol_L=0.2,
                z_nm=[0.2, 1.4],
                ions=[dict(name="NA", coefficient=1, charge_e=1), chlorine],
            ),
            dict(
                name="MgCl2",
                target_mol_L=0.2,
                z_nm=[2.6, 3.8],
                ions=[dict(name="MG", coefficient=1, charge_e=2), chlorine | dict(coefficient=2)],
            ),
        ],
    )

    async def invoke():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(
                    detail="full",
                    selections={
                        "md-engine": ["md_system_preflight", "md_engine_openmm_run"],
                        "md-analysis": ["md_analysis_interface"],
                    },
                ),
            )
            assert schema.structuredContent["tool_count"] == 3

            async def call(domain, tool, arguments):
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(server=domain, tool=tool, arguments=arguments)
                )
                assert response.structuredContent["result"] is not None, response.structuredContent
                return response.structuredContent["result"]

            refs = dict(
                system_asset_ref="mixed",
                coordinate_ref="cell.gro",
                topology_ref="cell.top",
                force_field_ref="bounded-fixture",
                box_ref="cell",
                backend_profile_ref="openmm",
            )
            planned = await call(
                "md-engine", "md_system_preflight", refs | dict(parameters=dict(packmol=recipe))
            )
            plan = planned["packing"]
            deck = tmp_path / "packmol.inp"
            deck.write_text(plan["input"])
            with deck.open() as source:
                subprocess.run(
                    ["packmol"],
                    stdin=source,
                    cwd=tmp_path,
                    timeout=15,
                    check=True,
                    capture_output=True,
                )
            packed = md.load(str(tmp_path / "packed.pdb"))
            packed.unitcell_lengths = np.array([box], float)
            packed.unitcell_angles = np.full((1, 3), 90.0)
            packed.save(str(gro))
            top.write_text(
                "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\n"
                "AU 79 197 0.0 A 0.30 0.1\nOW 8 16 0.0 A 0.3166 0.65\nHW 1 1 0.0 A 0 0\n"
                "NA 11 23 0.0 A 0.25 0.1\nMG 12 24 0.0 A 0.22 0.1\nCL 17 35 0.0 A 0.35 0.1\n"
                "MRC 6 12 0.0 A 0.30 0.1\nMRN 7 14 0.0 A 0.30 0.1\n"
                "[ moleculetype ]\nEL 1\n[ atoms ]\n"
                "1 AU 1 EL AU 1 0 197\n2 AU 1 EL AU 1 0 197\n"
                "[ moleculetype ]\nSOL 2\n[ atoms ]\n"
                "1 OW 1 SOL OW 1 -0.8476 16\n2 HW 1 SOL HW1 1 0.4238 1\n3 HW 1 SOL HW2 1 0.4238 1\n"
                "[ constraints ]\n1 2 1 0.1\n1 3 1 0.1\n2 3 1 0.1633\n"
                + "".join(
                    f"[ moleculetype ]\n{name} 1\n[ atoms ]\n1 {name} 1 {name} {name} 1 {charge} {mass}\n"
                    for name, charge, mass in (("NA", 1, 23), ("MG", 2, 24), ("CL", -1, 35))
                )
                + "[ moleculetype ]\nMRC 1\n[ atoms ]\n1 MRC 1 MRC C 1 0 12\n"
                + "[ moleculetype ]\nMRN 1\n[ atoms ]\n1 MRN 1 MRN N 1 0 14\n"
                + "[ system ]\nfixture\n"
                + plan["molecules"]
            )
            placement_request = refs | dict(
                coordinate_ref=str(gro),
                topology_ref=str(top),
                parameters=dict(
                    packmol=recipe, openmm_check=True, cutoff_nm=0.85, verify_packmol_positions=True
                ),
            )
            checked = await call("md-engine", "md_system_preflight", placement_request)
            assert checked["status"] == "PASS", checked
            assert checked["openmm"]["net_charge_e"] == pytest.approx(0)
            assert checked["openmm"]["constraints"] == 36
            counts = checked["openmm"]["packing_placement"]["regions"]
            chlorine_blocks = [row for row in counts if row["name"] == "CL"]
            assert [row["z_nm"] for row in chlorine_blocks] == [[0.2, 1.4], [2.6, 3.8]]
            assert [row["molecules"] for row in chlorine_blocks] == [1, 2]
            misplaced = tmp_path / "misplaced.gro"
            shifted = packed[:]
            shifted.xyz[0, chlorine_blocks[0]["start_index"], 2] = 3.0
            shifted.save(str(misplaced))
            rejected = await call(
                "md-engine",
                "md_system_preflight",
                placement_request | dict(coordinate_ref=str(misplaced)),
            )
            assert (
                rejected["status"] == "BLOCK"
                and "CL has atoms outside assigned slab" in rejected["solution_diagnostic"]
            )
            assert (await call("md-engine", "md_system_preflight", placement_request))[
                "status"
            ] == "PASS"
            protocol = dict(
                temperature_k=300.0,
                pressure_bar=1.0,
                dt_ps=0.001,
                friction_per_ps=1.0,
                cutoff_nm=0.85,
                max_force_kj_mol_nm=1000.0,
                em_iterations=150,
                nvt_steps=4,
                npt_steps=4,
                barostat_interval=2,
                production_steps=24,
                segment_steps=8,
                output_stride=2,
            )
            run = dict(
                coordinate=str(gro),
                topology=str(top),
                output_dir=str(tmp_path / "run"),
                protocol=protocol,
                execute=True,
                export_final_frame=True,
                seeds=[17, 31],
            )
            atoms = checked["openmm"]["atom_blocks"]
            sites = {row["name"]: row["start_index"] for row in atoms}
            symbols = [
                element
                for block in atoms
                for _ in range(block["count"])
                for _, element, _ in templates[block["name"]]
            ]
            oxygen = sites["SOL"]
            blocked = await call(
                "md-engine",
                "md_engine_openmm_run",
                run | dict(
                    execute=False,
                    distance_umbrella=dict(distance_pair=[oxygen, oxygen + 1], center=0.1, k=100),
                ),
            )
            assert blocked["status"] == "BLOCK" and "pair constraint" in blocked["diagnostic"]
            assert not Path(run["output_dir"]).exists()
            first = await call("md-engine", "md_engine_openmm_run", run)
            assert first["status"] == "partial", first
            middle = await call("md-engine", "md_engine_openmm_run", run)
            assert middle["status"] == "partial", middle
            resumed = await call("md-engine", "md_engine_openmm_run", run)
            assert resumed["status"] == "ok", resumed
            a, b = [row["interface_inputs"] for row in resumed["replicas"]]
            assert [r["reused_segments"] for r in resumed["replicas"]] == [2, 2]
            for replica in resumed["replicas"]:
                frame = _check_final_frame(replica, symbols)
                assert frame.get_distance(oxygen, oxygen + 1, mic=True) == pytest.approx(
                    1.0, abs=1e-3
                )
                warmup = replica["equilibration"]
                assert warmup["thermalization_status"] == "unassessed_from_endpoints"
                for phase, step in (("NVT", 4), ("NPT", 8)):
                    evidence = warmup["endpoint_evidence"][phase]
                    assert evidence["step"] == step
                    assert evidence["temperature_k"] > 0 and evidence["volume_nm3"] > 0
            current_checkpoint = Path(resumed["replicas"][0]["segments"][-1]["checkpoint_path"])
            saved_checkpoint = current_checkpoint.read_bytes()
            current_checkpoint.write_bytes(saved_checkpoint[: len(saved_checkpoint) // 2])
            incomplete = await call("md-engine", "md_engine_openmm_run", run)
            assert incomplete["status"] == "partial"
            assert "identity changed" in incomplete["replicas"][0]["error"]
            assert incomplete["replicas"][1]["new_segments"] == 0
            current_checkpoint.write_bytes(saved_checkpoint)
            seed_parent = current_checkpoint.parent.parent
            warmup_dir = seed_parent / "equilibrated"
            preserved = seed_parent / "test-preserved-equilibrated"
            warmup_dir.rename(preserved)
            missing_warmup = await call("md-engine", "md_engine_openmm_run", run)
            assert missing_warmup["status"] == "partial"
            assert "missing equilibration checkpoint" in missing_warmup["replicas"][0]["error"]
            assert not warmup_dir.exists()
            assert missing_warmup["replicas"][1]["new_segments"] == 0
            preserved.rename(warmup_dir)
            receipt = current_checkpoint.with_name("record.json")
            saved_receipt = receipt.read_text()
            record = json.loads(saved_receipt)
            record["parent_checkpoint_sha256"] = "0" * 64
            receipt.write_text(json.dumps(record))
            mismatched_parent = await call("md-engine", "md_engine_openmm_run", run)
            assert mismatched_parent["status"] == "partial"
            assert "checkpoint parent mismatch" in mismatched_parent["replicas"][0]["error"]
            assert mismatched_parent["replicas"][1]["new_segments"] == 0
            receipt.write_text(saved_receipt)
            original_topology = top.read_text()
            top.write_text(original_topology.replace("1 2 1 0.1\n", "1 2 1 0.101\n"))
            changed_constraint = await call("md-engine", "md_engine_openmm_run", run)
            assert changed_constraint["status"] == "partial"
            assert all(
                "identity or step mismatch" in row["error"]
                for row in changed_constraint["replicas"]
            )
            top.write_text(original_topology)
            recovered = await call("md-engine", "md_engine_openmm_run", run)
            assert recovered["status"] == "ok"
            assert [row["new_segments"] for row in recovered["replicas"]] == [0, 0]
            for row in recovered["replicas"]:
                assert row["checkpoint_chain"]["status"] == "verified_parents"
                links = [segment["parent_checkpoint_sha256"] for segment in row["segments"]]
                assert links[0] == row["checkpoint_chain"]["equilibrated_sha256"]
                assert links[1:] == [
                    segment["files"]["state.chk"] for segment in row["segments"][:-1]
                ]
            thermo = []
            for replica in recovered["replicas"]:
                trace = []
                for segment in replica["segments"]:
                    with Path(segment["thermo_path"]).open() as handle:
                        trace.extend(csv.DictReader(handle, delimiter="\t"))
                thermo.append(
                    dict(
                        time_ps=[float(item["time_ps"]) for item in trace],
                        temperature_k=[
                            float(item["kinetic_kj_mol"])
                            * replica["temperature"]["kelvin_per_kinetic_kj_mol"]
                            for item in trace
                        ],
                        pressure_bar=[float(item["pressure_bar"]) for item in trace],
                        potential_kj_mol=[float(item["potential_kj_mol"]) for item in trace],
                        temperature_limits=[0, 10000, 10000],
                        pressure_limits=[-1e8, 1e8, 1e8],
                        potential_limits=[-1e8, 1e8, 1e8],
                        weighting="elapsed_time",
                        elapsed_blocks=3,
                    )
                )
            from openmm import NonbondedForce, app, unit

            coordinates = app.GromacsGroFile(str(gro))
            system = app.GromacsTopFile(
                str(top), periodicBoxVectors=coordinates.getPeriodicBoxVectors()
            ).createSystem()
            nonbonded = next(
                force for force in system.getForces() if isinstance(force, NonbondedForce)
            )
            charges = [
                nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                for i in range(system.getNumParticles())
            ]
            args = a | dict(
                replicas=[dict(seed=b["seed"], paths=b["paths"])],
                surface=[0],
                carbon=[sites["NA"]],
                nitrogen=[sites["MG"]],
                edges_nm=[-1.5, 0, 1.5],
                block_frames=4,
                joint_blocks=True,
                charge_profile=dict(
                    charges_e=charges, source_ref="OpenMM resolved cell.top", electrode_atoms=[0]
                ),
                extract=[7],
            )
            markers = dict(carbon=[sites["MRC"]], nitrogen=[sites["MRN"]])
            bridge_trace = await call(
                "md-analysis",
                "md_analysis_interface",
                args
                | markers
                | dict(
                    thermo=thermo[0],
                    replicas=[dict(seed=b["seed"], paths=b["paths"], thermo=thermo[1])],
                    sampling_tick_ps=0.002,
                    max_interval_ps=0.0021,
                    joint_contact_nm=0.95,
                    extract=list(range(12)),
                    response_detail="full",
                ),
            )
            for replica, trace in zip(bridge_trace["replicas"], thermo, strict=True):
                assessment = replica["equilibration"]
                expected = np.average(
                    trace["temperature_k"][:-1], weights=np.diff(trace["time_ps"])
                )
                assert assessment["temperature_k"]["mean"] == pytest.approx(expected, rel=1e-6)
                assert not assessment["sufficient_samples"]
                assert (
                    replica["charge_profile"]["elapsed"]["compensation"]["status"]
                    == "zero_mean_electrode_charge"
                )
            bridge = "chem_compute_campaign_plan_followups"
            bridge_schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="chem-compute", tool=bridge, detail="full")
            )
            assert bridge_schema.structuredContent["tools"][0]["inputSchema"]
            handoff = coupled(
                dict(
                    **markers,
                    result=bridge_trace,
                    paths=a["paths"],
                    topology=str(gro),
                    replica_paths=[a["paths"], b["paths"]],
                    independent_replicas_ref="explicit dual seed",
                    sampling_ref="native fixture",
                    temperature_k=300.0,
                    surface=[0],
                    particle_ids=list(range(1, len(charges) + 1)),
                    symbols=[atom.element.symbol for atom in packed.topology.atoms],
                    charge_mapping=dict(
                        charges_e=charges, source_ref=args["charge_profile"]["source_ref"]
                    ),
                )
            )
            handoff["local_activity"].update(weighting="elapsed_time", bin_nm=[-1.5, 0])
            paired = await session.call_tool(
                bridge,
                dict(
                    task=dict(
                        task_id="mixed-salt",
                        task_family="microkinetics",
                        gate_status="PASS",
                        handoff=handoff,
                    )
                ),
            )
            assert paired.structuredContent["status"] == "ok", paired.structuredContent
            exposure = paired.structuredContent["required_followups"][0][
                "joint_exposure_observation"
            ]
            assert all(
                replica["elapsed_evidence"]["charge"]["status"] == "recomputed"
                for replica in exposure["replicas"]
            )
            from MDAnalysis.lib.distances import calc_bonds

            oxygen = np.arange(sites["SOL"], sites["SOL"] + 36, 3)
            for surface in (0, 1):
                probe = int(oxygen[0])
                solvent = dict(
                    sampling_tick_ps=0.002,
                    max_interval_ps=0.0021,
                    species=[
                        dict(
                            name="probe water",
                            sites=[probe],
                            tips=[[probe + 1, probe + 2]],
                            condition=dict(neighbors=[sites["NA"], sites["MG"]], cutoff_nm=0.45),
                        )
                    ],
                    hbonds=dict(
                        triples=[[probe, probe + 1, sites["CL"]]], min_angle_deg=150, max_da_nm=0.35
                    ),
                )
                complete = args | solvent | dict(surface=[surface], joint_contact_nm=0.6)
                observed = await call("md-analysis", "md_analysis_interface", complete)
                stream = {
                    key: value
                    for key, value in complete.items()
                    if key not in {"extract", "expected_last_step"}
                } | dict(
                    detail="density",
                    stream_joint_residence=True,
                    growing=True,
                    chunk_frames=2,
                    replica_workers=2,
                )
                prefix = await call(
                    "md-analysis",
                    "md_analysis_interface",
                    stream
                    | dict(
                        paths=a["paths"][:1],
                        replicas=[dict(seed=b["seed"], paths=b["paths"][:1])],
                    ),
                )
                streamed = await call(
                    "md-analysis",
                    "md_analysis_interface",
                    stream
                    | dict(
                        resume_state=prefix["resume_state"],
                    ),
                )
                assert [row["new_frames"] for row in streamed["replicas"]] == [8, 8]
                for replica, online, source in zip(
                    observed["replicas"], streamed["replicas"], (a, b), strict=True
                ):
                    full_contact = replica["joint_blocks"]["elapsed"]["contact"]
                    streamed_contact = online["joint_elapsed"]["contact"]
                    for field in (
                        "contact_time_ps",
                        "coexposure_time_ps",
                        "contact_given_coexposure",
                        "charge_density_during_contact_e_nm3",
                    ):
                        assert streamed_contact[field] == pytest.approx(
                            full_contact[field], abs=1e-8
                        )
                    full_layers = replica["species"][0]["conditioned"]["layers"]
                    for observed_layer, streamed_layer in zip(
                        full_layers, online["conditioned_species"][0]["layers"], strict=True
                    ):
                        assert len(observed_layer) == len(streamed_layer)
                        for left, right in zip(observed_layer, streamed_layer, strict=True):
                            for key in (
                                "coordination",
                                "hydrogen_bonded",
                                "right_censored",
                                "left_censored",
                                "residence_survival",
                            ):
                                assert left[key] == right[key]
                            assert left["site_time_ps"] == pytest.approx(right["site_time_ps"])
                            assert left["mean_cos_normal"] == pytest.approx(
                                right["mean_cos_normal"]
                            )
                    universe = mda.Universe(str(gro), source["paths"])
                    times, concentration, density, integrated = [], [], [], []
                    for frame in universe.trajectory:
                        times.append(frame.time)
                        cell = frame.triclinic_dimensions * 0.1
                        height = cell[2, 2]
                        z = (frame.positions[sites["NA"], 2] - frame.positions[surface, 2]) * 0.1
                        z -= height * np.rint(z / height)
                        area = np.linalg.norm(np.cross(cell[0], cell[1]))
                        concentration.append(
                            np.histogram([z], args["edges_nm"])[0] / (area * 1.5 * 0.602214076)
                        )
                        heights = (frame.positions[:, 2] - frame.positions[surface, 2]) * 0.1
                        heights -= height * np.rint(heights / height)
                        slab_charge = np.histogram(heights, args["edges_nm"], weights=charges)[0]
                        density.append(slab_charge / (area * 1.5))
                        integrated.append(np.cumsum(slab_charge) / area)
                        lengths = calc_bonds(
                            frame.positions[oxygen],
                            frame.positions[oxygen + 1],
                            box=frame.dimensions,
                        )
                        np.testing.assert_allclose(lengths, 1.0, atol=1e-4)
                    assert times == pytest.approx(replica["time_ps"])
                    blocks = replica["joint_blocks"]["elapsed"]["blocks"]
                    times_array = np.asarray(times)
                    for block in blocks:
                        start, end = block["start_ps"], block["end_ps"]
                        weights = np.maximum(
                            0,
                            np.minimum(times_array[1:], end) - np.maximum(times_array[:-1], start),
                        ) / (end - start)
                        assert block["charge_density_e_nm3"] == pytest.approx(
                            weights @ np.asarray(density[:-1]), abs=1e-7
                        )
                        assert block["cumulative_charge_e_nm2"] == pytest.approx(
                            np.r_[0, weights @ np.asarray(integrated[:-1])], abs=1e-7
                        )
                    assert np.mean(concentration, axis=0) == pytest.approx(
                        replica["C"]["mol_L"], rel=1e-6
                    )
                    assert replica["snapshots"][0]["step"] == 24
                    charge = replica["charge_profile"]
                    assert charge["cell_neutral"]
                    assert charge["density_e_nm3"] == pytest.approx(
                        np.mean(density, axis=0), abs=1e-7
                    )
                    assert charge["cumulative_e_nm2"] == pytest.approx(
                        np.r_[0, np.mean(integrated, axis=0)], abs=1e-7
                    )
                if surface == 0:
                    revised_middle = tmp_path / "revised-middle.trr"
                    with md.open(a["paths"][1]) as source:
                        xyz, t, steps, boxes = source.read()[:4]
                    # A controlled trajectory edit keeps the native times and step numbers.
                    xyz[1, sites["NA"], 2] += 0.4
                    with md.open(str(revised_middle), "w") as sink:
                        sink.write(xyz, time=t, step=steps, box=boxes)
                    revised = dict(
                        stream, paths=[a["paths"][0], str(revised_middle), a["paths"][2]]
                    )
                    # This is a derived trajectory. Its bytes no longer match
                    # the producer's checkpoint-verified OpenMM manifest.
                    revised.pop("openmm_binding")
                    replayed = await call(
                        "md-analysis",
                        "md_analysis_interface",
                        revised | dict(resume_state=streamed["resume_state"], rebuild_changed=True),
                    )
                    fresh = await call("md-analysis", "md_analysis_interface", revised)
                    assert [row["new_frames"] for row in replayed["replicas"]] == [8, 0]
                    assert [
                        row["recovery"]["reused_closed_segments"] for row in replayed["replicas"]
                    ] == [1, 3]
                    for repaired, rebuilt in zip(
                        replayed["replicas"], fresh["replicas"], strict=True
                    ):
                        for field in (
                            "conditioned_species",
                            "hydrogen_residence",
                            "charge_profile",
                            "joint_elapsed",
                        ):
                            assert repaired[field] == rebuilt[field]

    asyncio.run(invoke())


def test_rigid_triplet_diagnostic_is_not_a_relaxed_force_gate():
    from types import SimpleNamespace

    import numpy as np

    mm = pytest.importorskip("openmm")
    from chem_compute_md.openmm_run import (
        _equilibrate,
        _MinimizationRejected,
        _rigid_triplet_diagnostic,
    )
    from openmm import app, unit

    topology = app.Topology()
    chain = topology.addChain()
    system = mm.System()
    for i in (0, 3):
        residue = topology.addResidue("HOH", chain)
        for element in (app.element.oxygen, app.element.hydrogen, app.element.hydrogen):
            topology.addAtom(element.symbol, element, residue)
            system.addParticle(element.mass)
        system.addConstraint(i, i + 1, 0.1)
        system.addConstraint(i, i + 2, 0.1)
        system.addConstraint(i + 1, i + 2, np.sqrt(0.02))
    xyz = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]] * 2)
    xyz[3:] += 1
    state = SimpleNamespace(getPositions=lambda asNumpy: xyz * unit.nanometer)
    sim = SimpleNamespace(
        system=system,
        topology=topology,
        context=SimpleNamespace(
            getState=lambda **kwargs: state,
            reinitialize=lambda: None,
            setPositions=lambda positions: None,
        ),
        minimizeEnergy=lambda **kwargs: None,
        integrator=SimpleNamespace(getConstraintTolerance=lambda: 1.0e-5),
    )
    # Opposite forces along a constrained edge, plus a uniform translation.
    forces = np.zeros_like(xyz)
    forces[:2, 0] = [100, -100]
    state.getForces = lambda asNumpy: forces * (unit.kilojoule_per_mole / unit.nanometer)
    barostat = SimpleNamespace(setFrequency=lambda value: None)
    protocol = SimpleNamespace(max_force_kj_mol_nm=10, em_iterations=30)
    for residual in (2, 20):
        forces[3:, 2] = residual
        with pytest.raises(_MinimizationRejected, match="maximum atom force 100") as rejected:
            _equilibrate(sim, barostat, xyz, protocol, 1)
        diag = rejected.value.diagnostic
        assert diag["constraints_within_tolerance"]
        assert diag["raw_max_force_kj_mol_nm"] == 100
        assert diag["tangent_max_force_kj_mol_nm"] == pytest.approx(residual)
    xyz[1, 0] = 0.11
    diag = _rigid_triplet_diagnostic(sim, forces, 10)
    assert not diag["constraints_within_tolerance"]
    assert "tangent_max_force_kj_mol_nm" not in diag
    xyz[2] = [-0.1, 0, 0]
    assert _rigid_triplet_diagnostic(sim, forces, 10) is None
    system.setConstraintParameters(5, 2, 5, 0.1)
    assert _rigid_triplet_diagnostic(sim, forces, 10) is None


def test_minimization_text_receipt_keeps_partial_status_and_original_record(monkeypatch):
    import json

    from chem_compute_md.openmm_run import _production_action

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_delivery import _short_reply, bounded_reply

    diag = dict(
        raw_max_force_kj_mol_nm=1000.0, requested_max_force_kj_mol_nm=10.0,
        max_relative_constraint_error=1e-8, constraint_tolerance=1e-5,
        constraints_within_tolerance=True, tangent_max_force_kj_mol_nm=20.0,
        scope="projection only",
    )
    failed = dict(seed=11, complete=False, error="rejected", minimization_diagnostic=diag)
    runs = [failed]
    old = dict(
        status="partial", source_mode="real.local", blockers=["original"],
        scientific_qualification_passed=False, can_promote_to_success=False,
        replicas=runs, next_action="Verify with max_segments=0", padding="x"*1500,
    )

    def summary():
        data = dict(canonical_tool="md_engine_openmm_run", status="partial", result=old)
        original = json.dumps(data)
        reply = bounded_reply(_short_reply(data, data, False))
        assert json.dumps(reply.structuredContent) == original
        view = json.loads(reply.content[0].text)["result"]
        assert view["blockers"] == ["original"] and view["status"] == "partial"
        assert not view["can_promote_to_success"] and not view["scientific_qualification_passed"]
        assert view["next_action"] == _production_action(runs, 24, 8)
        assert "max_segments" not in view["next_action"]
        assert view["replicas"][0]["minimization_diagnostic"] == diag
        return view

    assert "iteration budget" in summary()["next_action"]
    diag["tangent_max_force_kj_mol_nm"] = 1.5
    assert "Not convergence" in summary()["next_action"]
    diag.pop("tangent_max_force_kj_mol_nm")
    diag.update(constraints_within_tolerance=False, max_relative_constraint_error=0.01)
    assert "topology" in summary()["next_action"]
    runs.append(dict(seed=13, last_step=16, reused_segments=1, new_segments=0))
    mixed = summary()
    assert "preserve their checkpoints" in mixed["next_action"]
    assert mixed["replicas"][1] == runs[1]
    runs.pop(0)
    data = dict(canonical_tool="md_engine_openmm_run", status="partial", result=old)
    assert "replicas" not in json.loads(bounded_reply(_short_reply(data, data, False)).content[0].text)["result"]

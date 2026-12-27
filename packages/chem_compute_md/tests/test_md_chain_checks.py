"""Restart and source invariants shared by umbrella and project analysis."""

import asyncio
import hashlib
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from ase.io import read
from chem_compute_md.interface import analyze_segments
from chem_compute_md.project_engine import MdProjectEngine
from chem_compute_md.trajectory_sources import distance_windows
from chem_compute_md.trajectory_stream import blocks
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_md.tests.test_long_interface import series as series
from packages.chem_compute_md.tests.test_md_lammps_rank_errors import ARGS, FATAL, LOG, Runtime
from packages.chem_compute_md.tests.test_md_sampling_evidence import _pair, _window

from mcp import ClientSession


def _trr(path, steps, *, negative_zero=False, bad_frame=None, wrong_step=False):
    md = pytest.importorskip("mdtraj")
    xyz = np.array([[[0, 0, 0], [2 - s / 10, 0, 0]] for s in steps])
    if negative_zero:
        xyz[:, :, 1] = -0.0
    if bad_frame is not None:
        xyz[bad_frame, 0, 0] = np.nan
    labels = np.asarray(steps, dtype=np.int32)
    if wrong_step:
        labels[0] += 1
    with md.open(str(path), "w") as stream:
        stream.write(
            xyz,
            time=np.asarray(steps) * 0.1 + 0.1,
            step=labels,
            box=np.tile(2 * np.eye(3), (len(steps), 1, 1)),
        )
    return str(path)


def test_signed_zero_cannot_turn_the_same_frames_into_an_independent_repeat(tmp_path):
    top, split = _pair(tmp_path), _window(tmp_path)
    joined = _trr(tmp_path / "copy.trr", range(2, 7), negative_zero=True)
    with pytest.raises(ValueError, match="reused umbrella trajectory"):
        distance_windows(
            [split, split | dict(path=joined, continuations=[])], top, [0, 1], [0.3, 0.7]
        )


@pytest.mark.parametrize("bad_frame", [0, 3])
def test_invalid_coordinates_even_outside_the_display_interval(tmp_path, bad_frame):
    from chem_compute_md.online import growing_blocks

    top, split = _pair(tmp_path), _window(tmp_path)
    joined = _trr(tmp_path / "broken.trr", range(2, 7), bad_frame=bad_frame)
    with pytest.raises(ValueError, match="nonfinite"):
        distance_windows([split | dict(path=joined, continuations=[])], top, [0, 1], [0.5, 0.7])
    pytest.importorskip("MDAnalysis.lib.formats.libmdaxdr")
    cursor = {}
    with pytest.raises(ValueError, match="nonfinite"):
        list(growing_blocks(joined, 2, 2, 1, 6, {}, cursor))
    assert not cursor


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("index", "invalid XDR frame index"),
        ("count", "record count differs from index"),
        ("record", "incomplete XDR coordinate record"),
    ],
)
def test_trr_decoder_disagreement_cannot_yield_a_verified_prefix(
    tmp_path, monkeypatch, failure, reason
):
    from contextlib import nullcontext

    md = pytest.importorskip("mdtraj")
    path = _trr(tmp_path / "full.trr", range(4))

    class FaultyIndex:
        offsets = (0, 144, 288, 432)

        def __len__(self):
            if failure == "index":
                raise IndexError
            return 3 if failure == "count" else 4

        def read(self, n_frames):
            assert failure == "record" and n_frames == 1
            raise IndexError

    monkeypatch.setattr(md, "open", lambda *args: nullcontext(FaultyIndex()))
    history = []
    with pytest.raises(ValueError, match=reason):
        list(blocks([path], 2, 2, 1, 3, history))
    assert not history


def test_clock_covers_overlapping_restart_prefix_and_multiple_segments(tmp_path):
    one = _trr(tmp_path / "one.trr", [2, 3, 4])
    two = _trr(tmp_path / "two.trr", [4, 5, 6])
    three = _trr(tmp_path / "three.trr", [3, 4, 5, 6, 7, 8], negative_zero=True)
    wrong = _trr(tmp_path / "wrong.trr", [3, 4, 5, 6, 7, 8], wrong_step=True)
    short = _trr(tmp_path / "short.trr", [3, 4, 5])
    clock = dict(first_step=2, max_step_gap=1, dt_ps=0.1, origin_ps=0.1)

    def decoded(paths, chunk=2, end=8):
        history = []
        rows = list(blocks(paths, 2, chunk, None, end, history, step_clock=clock))
        return np.concatenate([x[2] for x in rows]).tolist(), [x[1] for x in history]

    for chunk in (1, 2, 9):
        assert decoded([one, two, three], chunk) == (list(range(2, 9)), [0, 1, 4])
    with pytest.raises(ValueError, match="conflicting overlap"):
        decoded([one, two, wrong])
    with pytest.raises(ValueError, match="conflicting overlap"):
        decoded([one, two, short])
    with pytest.raises(ValueError, match="no new frames"):
        decoded([one, two, two])
    with pytest.raises(ValueError, match="final step"):
        decoded([one, two], end=7)
    with pytest.raises(ValueError, match="first integrator step"):
        decoded([two, one])
    with pytest.raises(ValueError, match="chunk size"):
        decoded([one], chunk=0)


@pytest.mark.parametrize("file", ["log.lammps", "stdout", "stderr"])
def test_lammps_echoes_do_not_change_progress_or_completed_parse(tmp_path, file):
    text = '# ERROR on proc 4: old comment\nprint "ERROR: diagnostic"\nvariable ERROR equal 0\n'
    (tmp_path / "log.lammps").write_text(LOG)
    target = tmp_path / file
    with target.open("a") as stream:
        stream.write(text)
    engine = MdProjectEngine(Runtime(tmp_path, [dict(name=file, text=text)]))
    assert engine.call("status", ARGS)["progress"]["status"] == "observed"
    assert engine.call("analyze", ARGS)["runs"][0]["end_step"] == 10
    error = "[1,2]<stderr>:" + FATAL
    with target.open("a") as stream:
        stream.write(error)
    engine = MdProjectEngine(Runtime(tmp_path, [dict(name=file, text=error)]))
    assert engine.call("status", ARGS)["progress"]["error_logs"] == [file]
    assert engine.call("analyze", ARGS)["status"] == "blocked"


def test_lammps_does_not_follow_collected_log_symlink(tmp_path):
    other = tmp_path / "uncollected"
    other.write_text(LOG)
    (tmp_path / "log.lammps").symlink_to(other)
    result = MdProjectEngine(Runtime(tmp_path)).call("analyze", ARGS)
    assert result["status"] == "blocked"
    assert "regular LAMMPS log.lammps" in result["blockers"][0]


@pytest.mark.parametrize("missing", [{0, 1, 2, 3}, {1}, {3}])
def test_trr_without_positions_rejected_before_coordinate_decode(tmp_path, monkeypatch, missing):
    # TRR x-only and velocity-only records can have precisely the same byte size.
    # Neither the file length nor finite values in a decoder buffer prove hasx.
    md = pytest.importorskip("mdtraj")
    xdr = pytest.importorskip("MDAnalysis.lib.formats.libmdaxdr")
    path = tmp_path / "missing.trr"
    with xdr.TRRFile(str(path), "w") as writer:
        for i in range(4):
            vectors = np.ones((2, 3), dtype="f")
            x, v = (None, vectors) if i in missing else (vectors, None)
            writer.write(x, v, None, 2 * np.eye(3, dtype="f"), i, float(i), 0, 2)

    def fail(*args, **kwargs):
        pytest.fail("coordinate decoder was reached without TRR layout verification")

    monkeypatch.setattr(md, "open", fail)
    with pytest.raises(ValueError, match=f"TRR coordinate record at byte {min(missing) * 144}"):
        list(blocks([path], 2, 4, 1, 3, []))


def test_trr_allows_optional_velocities_and_forces_alongside_positions(tmp_path):
    pytest.importorskip("mdtraj")
    xdr = pytest.importorskip("MDAnalysis.lib.formats.libmdaxdr")
    path = tmp_path / "mixed.trr"
    xyz = np.ones((2, 3), dtype="f")
    box = 2 * np.eye(3, dtype="f")
    with xdr.TRRFile(str(path), "w") as writer:
        for i in range(4):
            velocity = 10 * xyz if i % 2 else None
            force = 20 * xyz if i > 1 else None
            writer.write(xyz * (i / 4), velocity, force, box, i, float(i), 0, 2)
    values = np.concatenate([x for x, *_ in blocks([path], 2, 2, 1, 3, [])])
    np.testing.assert_array_equal(values, [xyz * (i / 4) for i in range(4)])


@pytest.mark.parametrize("cut,complete", [(45, 0), (-9, 3)])
def test_partial_trr_only_retains_complete_coordinate_frames(tmp_path, cut, complete):
    from chem_compute_md.online import check_trr_records

    path = Path(_trr(tmp_path / "partial.trr", range(2, 6)))
    path.write_bytes(path.read_bytes()[:cut])
    assert check_trr_records(path, 2, allow_partial=True) == complete
    with pytest.raises(ValueError, match="incomplete final frame"):
        check_trr_records(path, 2)


def test_legacy_closed_trr_resume_rechecks_layout_once(series):
    args, write = series
    path = write("complete.trr", range(6))
    opts = args | dict(detail="density")
    fresh = analyze_segments([path], **opts)
    previous = dict(fresh["resume_state"])
    previous.pop("trr_coordinates_checked", None)
    previous.pop("state_sha256")
    previous["state_sha256"] = hashlib.sha256(
        json.dumps(previous, sort_keys=True).encode()
    ).hexdigest()
    recovered = analyze_segments([path], **opts, resume_state=previous)
    assert recovered["recovery"]["reason"] == "trr_coordinates_unverified"
    assert recovered["new_frames"] == 6 and recovered["C"] == fresh["C"]
    same = analyze_segments([path], **opts, resume_state=recovered["resume_state"])
    assert same["new_frames"] == 0 and same["recovery"]["reason"] == "unchanged"


def test_restart_handoff_through_source_router(tmp_path, series):
    """The source router must retain frame identity across an overlapping TRR join."""
    options, write = series
    first = write("first.trr", range(5))
    last = write("last.trr", range(3, 8))
    interface = "md_analysis_interface"
    energy = "md_analysis_energy_table"
    campaign = "chem_compute_campaign_plan_followups"
    query = skill_example("chem-md-real-compute-runbook", energy, case="lammps_restart")
    path = tmp_path / query["path"]
    second = LOG.replace("0 298\n10 302", "10 302\n20 304")
    path.write_text(LOG + "# ERROR on proc 2: example in comment\n" + second)

    async def check():
        server = router_stdio_parameters(tmp_path)
        async with stdio_client(server) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            for server_id, tool in [
                ("md-analysis", interface),
                ("md-analysis", energy),
                ("chem-compute", campaign),
            ]:
                reply = await client.call_tool(
                    "chem_compute_list_tools", dict(server=server_id, tool=tool, detail="input")
                )
                assert reply.structuredContent["tool_count"] == 1

            async def analyze(tool, args, error=None):
                reply = await client.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=tool, arguments=args)
                )
                if error:
                    assert error in str(reply.structuredContent)
                    return None
                return reply.structuredContent["result"]

            table = await analyze(energy, query)
            assert table["runs"][1]["shared_boundary"]
            assert table["runs"][1]["converted"]["last"] == 304
            assert not table["scientific_qualification_passed"]
            path.write_text(LOG.replace("10 302", "9.5 300\n10 302") + second)
            await analyze(energy, query, "non-integer thermo step")
            path.write_text(LOG + second)
            with path.open("a") as stream:
                stream.write(FATAL + "\n")
            await analyze(energy, query, "engine error")

            args = options | dict(
                paths=[first, last],
                step_interval=20,
                expected_last_step=140,
                step_clock=dict(first_step=0, dt_ps=0.0125, origin_ps=0, max_step_gap=20),
                extract=list(range(8)),
                joint_blocks=True,
            )
            await analyze(interface, args | dict(paths=[last, first]), "first integrator step")
            # Move the first frame's nonzero position size to the velocity field.
            missing = tmp_path / "velocity.trr"
            raw = bytearray(Path(last).read_bytes())
            assert int.from_bytes(raw[52:56], "big") == 4 * 3 * 4
            raw[52:56], raw[56:60] = raw[56:60], raw[52:56]
            missing.write_bytes(raw)
            await analyze(
                interface, args | dict(paths=[first, str(missing)]), "invalid TRR coordinate record"
            )
            result = await analyze(interface, args)
            assert result["frames"] == 8 and result["duplicates_removed"] == 2
            assert result["time_ps"] == pytest.approx(np.arange(8) * 0.25)
            assert [f["source_frame"] for f in result["snapshots"]] == [0, 1, 2, 3, 4, 2, 3, 4]
            assert [f["step"] for f in result["snapshots"]] == list(range(0, 160, 20))
            profile = {
                key: args[key] for key in ("paths", "topology", "surface", "carbon", "nitrogen")
            }
            profile.update(
                result=result,
                symbols=["Au", "C", "N", "O"],
                particle_ids=[1, 2, 3, 4],
                temperature_k=300,
                sampling_ref="controlled TRR overlap",
            )

            async def follow(data):
                handoff = dict(md_analysis=data, center=1, cutoff_angstrom=4, target="dft")
                task = dict(
                    task_id="joined",
                    task_family="md_interface",
                    gate_status="PASS",
                    handoff=handoff,
                )
                return (await client.call_tool(campaign, dict(task=task))).structuredContent

            planned = await follow(profile)
            assert planned["status"] == "ok", planned.get("caveats")
            assert not planned["can_promote_to_success"]
            structure = planned["required_followups"][0]
            atoms = read(StringIO(structure["poscar"]), format="vasp")
            assert structure["particle_ids"] == [1, 2, 3, 4]
            assert atoms.get_chemical_symbols() == profile["symbols"]
            np.testing.assert_allclose(atoms.cell.array, np.eye(3) * 20)
            swapped = await follow(profile | dict(paths=[last, first]))
            assert swapped["status"] == "BLOCK"

            # Change one property at the first retained frame of the restart.
            # The control above came from the same source router and exact files.
            frames = result["snapshots"]
            frame = frames[5]

            def with_frame(**changes):
                modified = [*frames[:5], frame | changes, *frames[6:]]
                return profile | dict(result=result | dict(snapshots=modified))

            whole = np.asarray(frame["whole_xyz_nm"])
            whole[1] += frame["cell_nm"][0]
            image = await follow(with_frame(whole_xyz_nm=whole.tolist()))
            assert image["status"] == "ok"
            whole[1, 0] -= 0.05
            for field, wrong in {
                "atom_serials": list(reversed(frame["atom_serials"])),
                "source_path": first,
                "source_frame": 1,
                "joined_frame": 4,
                "step": frame["step"] + 1,
                "nm_to_angstrom": 1,
                "cell_nm": list(reversed(frame["cell_nm"])),
                "box_nm": [20, 20, 20],
                "whole_xyz_nm": whole.tolist(),
                "time_ps": frames[4]["time_ps"],
                "concentration_replica_sem_mol_L": {"C": [0, 0], "N": [0, 0]},
            }.items():
                rejected = await follow(with_frame(**{field: wrong}))
                assert rejected["status"] == "BLOCK", field
                assert not rejected.get("required_followups"), field
            for override in (
                dict(charge_mapping=dict(source_ref="controlled", charges_e=[0.0])),
                dict(result=result | dict(area_nm2=[4.0] * 7 + [400.0])),
                dict(result=result | dict(validated_step_clock=args["step_clock"] | {"first_step": 1})),
                dict(result=result | dict(validated_step_clock=args["step_clock"] | {"max_step_gap": 19})),
                dict(result=result | dict(C=result["C"] | dict(block_means_mol_L=[[-1, 0]]))),
            ):
                rejected = await follow(profile | override)
                assert rejected["status"] == "BLOCK"
                assert not rejected.get("required_followups")

    asyncio.run(check())

"""Source-bound terminal labels and advice from the documented VASP recovery tool."""

import asyncio
import hashlib

import pytest
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

from mcp import ClientSession

from .test_relaxation_progress import HEADER, POSCAR, trace


def _history_folder(folder, x, length, *, terminal=True):
    folder.mkdir()
    text = POSCAR.replace("0 0 .2", f"{x} 0 .2")
    incar = "IBRION=2\nISIF=2\nPOTIM=0.2\nNSW=18\nEDIFFG=-0.03\nSIGMA=0.05\n"
    (folder / "INCAR").write_text(incar)
    (folder / "POSCAR").write_text(text)
    (folder / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
    start = (
        "vasp.6.4.3\nINCAR:\n" + incar + "\nTITEL = Cu\n TITEL = H\n"
        "ISIF = 2\n" + HEADER + "position of ions in fractional coordinates (direct lattice)\n"
        f"0 0 0\n{x} 0 .2\n\ngenerate k-points for: 1 1 1\n"
        " k-points in reciprocal lattice and weights:\n0 0 0 1\n\n"
    )
    forces = [2.5 / (n + 1) for n in range(length)]
    if terminal:
        forces[-1] = .01
        (folder / "CONTCAR").write_text(text)
    stop = "reached required accuracy\nGeneral timing and accounting informations\n" if terminal else ""
    file = folder / "OUTCAR"
    file.write_text(start + trace(forces, [5*x]*length) + stop)
    return dict(parent_id=folder.name, sibling=folder.name, outcar_sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def test_held_out_prediction_checks_local_receipts_and_preserves_advice(tmp_path):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_mcp_module

    recovery = load_mcp_module("servers.vasp_recovery")
    active = tmp_path / "current"
    _history_folder(active, 0., 5, terminal=False)
    rows = [_history_folder(tmp_path / f"case-{i}", i/25, n)
            for i, n in enumerate((6, 9, 8, 11, 10, 7), 1)]
    plan = dict(parent_id="live", coverage=.8, calibration=rows[:4], validation=rows[4:])
    before = recovery.vasp_recovery_advice(active)

    def diagnostic():
        result = recovery.vasp_recovery_advice(active, step_forecast=plan)
        assert result["trajectory_advice"] == before["trajectory_advice"]
        assert result["restart_eligible"] == before["restart_eligible"]
        assert result["diagnosis"]["output_trends"] == before["diagnosis"]["output_trends"]
        assert result["diagnosis"]["convergence"] == before["diagnosis"]["convergence"]
        assert "initial_geometry" not in result["diagnosis"]["outcar_summary"]
        assert "final_ionic_step" not in result["diagnosis"]["outcar_summary"]
        return result["diagnosis"]["trajectory_health"]["remaining_steps"]

    summary = diagnostic()
    assert summary["prediction_interval"] == [1, 6], summary
    assert summary["unused_nsw_after_complete_step"] == 13
    assert summary["validation_coverage"] == 1
    assert diagnostic() == summary
    rows[-1]["parent_id"] = rows[0]["parent_id"]
    assert diagnostic()["reason"] == "nonindependent_trajectories"
    rows[-1]["parent_id"] = "held"
    file = tmp_path / rows[4]["sibling"] / "OUTCAR"
    file.write_text(file.read_text() + "\n")
    assert diagnostic()["reason"] == "historical_outcar_digest_mismatch"
    rows[4]["outcar_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    assert diagnostic()["prediction_interval"] == [1, 6]
    rows[4]["sibling"] = ".."
    assert diagnostic()["reason"] == "invalid_trajectory_directory"
    # No parent ID alias can make a half-turn about the fixed site independent.
    plan["validation"][0] = _history_folder(tmp_path / "rotated", -1/25, 7)
    assert diagnostic()["reason"] == "nonindependent_trajectories"
    plan["validation"][0] = _history_folder(tmp_path / "censored", .31, 9, terminal=False)
    skipped = diagnostic()
    assert skipped["prediction_interval"] is None
    assert skipped["reason"] == "unverified_history_endpoint"
    assert skipped["invalid_source"] == {"split": "validation", "index": 0}
    plan["validation"][0] = _history_folder(tmp_path / "different", .31, 9)
    changed = tmp_path / "different" / "POSCAR"
    poscar = changed.read_text()
    changed.write_text(poscar.replace(".31 0 .2", ".35 0 .2"))
    assert diagnostic()["reason"] == "trajectory_input_mismatch"
    changed.write_text("incomplete\n")
    assert diagnostic()["prediction_interval"] is None
    changed.write_text(poscar)
    assert diagnostic()["prediction_interval"] == [1, 6]
    (changed.parent / "INCAR").write_text((active / "INCAR").read_text().replace("0.2", "0.3"))
    assert diagnostic()["prediction_interval"] is None
    plan["validation"][0] = _history_folder(tmp_path / "unsafe", .31, 9)
    (tmp_path / "unsafe" / "vasp.err").symlink_to(active / "OUTCAR")
    assert diagnostic()["reason"] == "unsafe_trajectory_source"


def test_advice_separates_observed_counts_from_forecasts(tmp_path):
    project = tmp_path.resolve()
    doc = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_recovery_advice", case="tilted_relax"
    )
    doc["arguments"]["workdir"] = str(project)
    path = project / "OUTCAR"
    for name in ("POSCAR", "CONTCAR"):
        (project / name).write_text(POSCAR)

    async def run():
        async with (
            stdio_client(router_stdio_parameters(project)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server=doc["server"], tool=doc["tool"], detail="input"),
            )
            assert schema.structuredContent["tools"][0]["inputSchema"]["required"] == ["workdir"]

            async def observe(text, g=-0.03):
                (project / "INCAR").write_text(
                    f"IBRION=2\nNSW=18\nEDIFFG={g}\nNELM=60\nEDIFF=1E-5\n"
                )
                path.write_text(text.replace("-0.03", str(g)))
                response = await session.call_tool("chem_compute_call_tool", doc)
                envelope = response.structuredContent
                assert envelope["status"] == "ok", envelope.get("error")
                result = envelope["result"]
                assert result["trajectory_advice"]["advisory_only"]
                health = result["diagnosis"]["trajectory_health"]
                assert health["trajectory_advice"] == result["trajectory_advice"]
                assert health["remaining_steps"]["prediction_interval"] is None
                return result, health

            start = "vasp.6.4.3\n" + HEADER
            tail = "reached required accuracy\nGeneral timing and accounting informations\n"
            prefix = start + trace([0.8, 0.5, 0.4, 0.3, 0.2], [0] * 5)
            terminal = (prefix + trace([0.01], [0], start=6)).replace(
                " ----\n free energy",
                " ----\n FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n free energy",
            ) + tail
            before, live = await observe(prefix)
            assert before["trajectory_advice"]["action"] == "continue_monitoring"
            assert live["remaining_steps"]["unused_nsw_after_complete_step"] == 13
            assert "retrospective_only" not in live["remaining_steps"]
            for g in (-0.03, 0.01):
                result, h = await observe(terminal, g)
                assert result["failure_class"] == "converged"
                assert result["trajectory_advice"]["action"] == "review_terminal"
                end = h["remaining_steps"]
                assert end["status"] == "observed_converged"
                assert end["observed_remaining_steps"] == 0 and end["terminal_iteration"] == 6
                assert end["unused_nsw_after_complete_step"] == 12
                retrospective = end["retrospective_only"]
                assert retrospective["additional_steps_after_window"] == {"5": 1}
                assert (
                    retrospective["outcar_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
                )
            for bad, g in (
                (terminal, 0),
                (terminal.removesuffix(tail), -0.03),
                (terminal.replace("Iteration 6", "Iteration 8"), -0.03),
                (terminal.replace("Iteration 6( 1)", "POTIM = 0.1\nIteration 6( 1)"), -0.03),
                (terminal.replace("EDIFF is reached", "NELM reached", 1), -0.03),
                (terminal.replace("FREE ENERGIE", "not a footer"), 0.01),
                (terminal + "\nvasp.6.4.3\nIteration 1( 1)\n", -0.03),
            ):
                _, h = await observe(bad, g)
                assert "observed_remaining_steps" not in h["remaining_steps"]
                assert "retrospective_only" not in h["remaining_steps"]
            osc, _ = await observe(start + trace([0.7, 0.4, 0.6, 0.3, 0.5]))
            assert osc["trajectory_advice"]["action"] == "review_optimizer"
            assert any("POTIM" in row for row in osc["recommendations"])
            _, retry = await observe(prefix)
            assert retry["remaining_steps"] == live["remaining_steps"]
            assert retry["segments"] == live["segments"]

            # Extra line searches mean a new direction is not always an odd step.
            stdout = project / "vasp.out"
            marker = " trial: gam= 0.1 g(F)= 0.1 g(S)= 0 ort = 0 (trialstep = 1)\n"
            lines = "".join(
                f" {i} F= -.15000000E+01 E0= -.15000000E+01\n"
                + (marker if i in (1, 3, 6, 8) else " trial-energy change: -0.2\n")
                for i in range(1, 9)
            )
            stdout.write_text(lines)
            series = start + trace([0.8, 0.9, 0.6, 0.7, 0.9, 0.4, 0.5, 0.2], [0] * 7 + [2])
            matched, _ = await observe(series)
            comparison = matched["trajectory_advice"]["comparable_windows"]
            assert comparison["basis"] == "cg_trial_markers"
            assert comparison["iterations"] == [[1, 3], [6, 8]]
            assert comparison["active_max_medians_ev_per_ang"] == pytest.approx([0.7, 0.3])
            assert comparison["active_l2_medians_ev_per_ang"] == comparison["active_max_medians_ev_per_ang"]
            assert comparison["stdout_sha256"] == hashlib.sha256(stdout.read_bytes()).hexdigest()
            extra = " 9 F= -.15000000E+01 E0= -.15000000E+01\n" + marker
            stdout.write_text(lines + extra)
            alternating = [0.8, 0.7, 0.6, 0.7, 0.5, 0.4, 0.5, 0.2, 0.3]
            advice, raw = await observe(start + trace(alternating))
            assert raw["segments"][0]["progress"]["force"]["recent_windows"]["5"]["alternating_last_five"]
            assert advice["trajectory_advice"]["action"] == "observe"
            assert advice["trajectory_advice"]["reason"] == "alternation_not_confirmed_at_cg_markers"
            assert not any("POTIM" in row for row in advice["recommendations"])
            alternating[2] = 0.9
            alternating[5] = 0.6
            alternating[6] = 0.1
            alternating[7] = 0.7
            advice, _ = await observe(start + trace(alternating))
            assert advice["trajectory_advice"]["action"] == "review_optimizer"
            for broken in (
                lines.replace("-.15000000E+01", "-.14990000E+01", 1),
                lines.replace(" 5 F=", " 6 F="),
                lines + lines, lines.rstrip(), lines.replace(marker, marker * 2, 1),
            ):
                stdout.write_text(broken)
                mismatch, _ = await observe(series)
                invalid = mismatch["trajectory_advice"]["comparable_windows"]
                assert invalid["status"] == "insufficient_evidence"
                assert "iterations" not in invalid
            stdout.write_text(lines)
            doc["arguments"].update(
                skill_example(
                    "chem-vasp-real-compute-runbook", "vasp_recovery_advice", case="anchor_review"
                )["arguments"], workdir=str(project),
            )
            contact, _ = await observe(series)
            review = contact["trajectory_advice"]["contact_review"]
            assert review["status"] == "review_other_anchors_and_sites"
            assert review["outside_pairs_1based"] == [[1, 2]]
            assert contact["trajectory_advice"]["action"] == "review_geometry"
            plain, _ = await observe(series + "Iteration 9( 1)\n")
            assert plain["trajectory_advice"]["contact_review"]["status"] == "unconfirmed"
            assert not plain["trajectory_advice"]["contact_review"].get("outside_pairs_1based")
            doc["arguments"]["bonds"][0]["j_1based"] = 100
            invalid = await session.call_tool("chem_compute_call_tool", doc)
            failed = invalid.structuredContent["result"]
            assert failed["status"] == "blocked" and not failed.get("restart_eligible")
            assert "bond_atom_index_invalid" in failed["blockers"]

    asyncio.run(run())


def test_same_species_reordering_cannot_turn_a_calibration_case_into_a_holdout(tmp_path):
    def sample(name, x, y, length, *, terminal=True):
        folder = tmp_path / name
        record = _history_folder(folder, x, length, terminal=terminal)
        for filename in ("POSCAR", "CONTCAR") if terminal else ("POSCAR",):
            path = folder / filename
            path.write_text(path.read_text().replace("1 1\n", "1 2\n") + f"{y} 0 .2 T T T\n")
        out = folder / "OUTCAR"
        out.write_text(out.read_text().replace(
            f"{x} 0 .2\n\n", f"{x} 0 .2\n{y} 0 .2\n\n",
        ).replace(" ----\n free energy", f" {5*y} 0 1 0 0 0\n ----\n free energy"))
        record["outcar_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        return record

    sample("current", 0., .4, 5, terminal=False)
    rows = [sample(f"case-{i}", i/25, .4, n) for i, n in enumerate((6, 9, 8, 11, 10), 1)]
    plan = dict(parent_id="live", coverage=.8, calibration=rows[:4], validation=rows[4:])

    async def run():
        async with stdio_client(router_stdio_parameters(tmp_path)) as streams, ClientSession(*streams) as session:
            await session.initialize()

            async def forecast():
                response = await session.call_tool("chem_compute_call_tool", {
                    "server": "vasp", "tool": "vasp_recovery_advice",
                    "arguments": {"workdir": str(tmp_path / "current"), "step_forecast": plan},
                })
                receipt = response.structuredContent["result"]
                return receipt["diagnosis"]["trajectory_health"]["remaining_steps"]

            assert (await forecast())["prediction_interval"] == [1, 6]
            plan["validation"] = [sample("permuted", .4, 1/25, 6)]
            result = await forecast()
            assert result["prediction_interval"] is None, result
            assert result["reason"] == "nonindependent_trajectories"

    asyncio.run(run())

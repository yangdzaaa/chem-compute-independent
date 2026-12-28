from pathlib import Path

import pytest
from chem_compute_vasp.force_metrics import ForceMetrics, _mobile_force_norms, parse_force_metrics
from chem_compute_vasp.text_output import stream_outcar_summary


def block(*forces):
    return (
        "TOTAL-FORCE (eV/Angst)\n---\n"
        + "\n".join(f"0 0 0 {x} {y} {z}" for x, y, z in forces)
        + "\n\n"
    )


def test_force_series_keeps_block_ordinals_and_breaks_trends_at_missing_iterations(tmp_path):
    from chem_compute_vasp.diagnostic_trends import summarize_output_trends

    outcar = tmp_path / "OUTCAR"
    outcar.write_text(
        "NIONS = 1\nIteration 12( 1)\n" + block((9, 0, 0))
        + "Iteration 13( 1)\nIteration 13(135)\nIteration 14( 1)\n" + block((2, 0, 0))
        + "Iteration 15( 1)\n" + block((1, 0, 0))
    )
    for metrics in (stream_outcar_summary(outcar), parse_force_metrics(outcar.read_text())):
        rows = metrics["force_history"]
        assert [r["step"] for r in rows] == [1, 2, 3]
        assert [r["ionic_iteration"] for r in rows] == [12, 14, 15]
        trend = summarize_output_trends(metrics, None)["raw_force_trend"]
        assert trend["window_steps"] == 2
        assert trend["theil_sen_slope_ev_per_ang_per_step"] == -1


def test_force_series_does_not_invent_or_reuse_an_ionic_iteration():
    sample = block((1, 0, 0))
    text = ("Iteration 7( 1)\n" + sample + sample
            + "Iteration 8( 1)\nvasp.6.4\n" + sample
            + "Iteration 1( 1)\nTOTAL-FORCE\n---\n" + sample)
    history = parse_force_metrics(text)["force_history"]
    assert history[0]["ionic_iteration"] == 7
    assert all("ionic_iteration" not in row for row in history[1:])


def test_hessian_subspace_uses_cartesian_flags_even_for_direct_coordinates():
    from chem_compute_vasp.force_metrics import check_hessian_subspace

    cell = ((10, 10, 0), (0, 10, 0), (2, 1, 10))
    check_hessian_subspace([[True, True, False], [False] * 3], cell, "5")
    check_hessian_subspace([[True] * 3], cell, "6")
    with pytest.raises(ValueError, match="cartesian_hessian_differs"):
        check_hessian_subspace([[True, False, False]], cell, "5")
    with pytest.raises(ValueError, match="require_ibrion5"):
        check_hessian_subspace([[False] * 3], cell, "6")


def test_final_complete_block_preserves_historical_peak_and_mask():
    mask = [[False] * 3, [True, False, True]]
    text = block((1, 0, 0), (0.4, 0, 0)) + block((0.8, 0, 0), (0.03, 0.9, 0.04))
    result = parse_force_metrics(text, mask)
    assert result["active_max_force_ev_per_ang"] == pytest.approx(0.05)
    assert result["historical_max_force_ev_per_ang"] == 1
    assert result["active_max_force_atom_1based"] == 2
    assert result["complete_force_blocks"] == 2
    assert [row["step"] for row in result["force_history"]] == [1, 2]
    assert [row["max_force_ev_per_ang"] for row in result["force_history"]] == pytest.approx(
        [1, (0.03**2 + 0.9**2 + 0.04**2) ** 0.5]
    )
    assert result["force_history"][1]["active_max_force_ev_per_ang"] == pytest.approx(0.05)
    truncated = text + "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 9 0 0\n"
    assert parse_force_metrics(truncated, mask) == {**result, "latest_force_block_complete": False}


def test_nions_rejects_short_force_table():
    result = parse_force_metrics("NIONS = 2\n" + block((0.04, 0, 0)))
    assert result["max_force_ev_per_ang"] is None
    assert not result["latest_force_block_complete"]


def test_indexed_replay_rows_and_native_six_column_rows_have_same_force():
    native = block((0.01, -0.02, 0.03), (0.01, 0, 0.02))
    indexed = "TOTAL-FORCE\n---\n1 0 0 0 .01 -.02 .03\n2 0 0 0 .01 0 .02\n---\n"
    assert parse_force_metrics(indexed) == parse_force_metrics(native)


def test_bad_poscar_keeps_readonly_force_and_reports_missing_mask(tmp_path):
    (tmp_path / "POSCAR").write_text("damaged")
    (tmp_path / "OUTCAR").write_text(block((0.04, 0, 0)))
    result = stream_outcar_summary(tmp_path / "OUTCAR")
    assert result["max_force_ev_per_ang"] == 0.04
    assert result["active_max_force_ev_per_ang"] is None
    assert result["force_mask_warning"]


def test_stream_reads_poscar_constraints_across_chunks(tmp_path: Path):
    (tmp_path / "POSCAR").write_text(
        "H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n2\nSelective dynamics\nCartesian\n"
        "0 0 0 F F F\n1 0 0 T T T\n"
    )
    path = tmp_path / "OUTCAR"
    path.write_text("padding\n" * 40 + block((0.8, 0, 0), (0.04, 0, 0)))
    result = stream_outcar_summary(path, buffer_bytes=128)
    assert result["max_force_ev_per_ang"] == 0.8
    assert result["active_max_force_ev_per_ang"] == 0.04
    assert result["force_history_schema_version"] == "chem.compute.vasp.outcar-force-history.v1"
    assert [row["step"] for row in result["force_history"]] == [1]


def test_missing_mask_is_not_an_active_force_measurement():
    assert parse_force_metrics(block((0.04, 0, 0)))["active_max_force_ev_per_ang"] is None


def test_native_atom_count_takes_priority_over_foreign_masks():
    mask = [[True] * 3]
    damaged = parse_force_metrics("NIONS = 2\n" + block((0.04, 0, 0)), mask)
    assert not damaged["latest_force_block_complete"]
    complete = parse_force_metrics("NIONS = 2\n" + block((0.04, 0, 0), (0.5, 0, 0)), mask)
    assert complete["max_force_ev_per_ang"] == 0.5
    assert complete["active_max_force_ev_per_ang"] is None
    assert complete["force_mask_warning"] == "poscar_nions_mismatch"


def test_all_direct_constraint_subspaces_match_qr():
    import itertools

    import numpy as np

    rng = np.random.default_rng(818)
    mask = np.asarray(list(itertools.product([False, True], repeat=3)))
    for _ in range(15):
        cell = rng.normal(size=(3, 3))
        forces = rng.normal(size=(len(mask), 3))
        expected = [
            np.linalg.norm(f @ np.linalg.qr(cell[flags].T)[0])
            for f, flags in zip(forces, mask, strict=True)
        ]
        assert _mobile_force_norms(forces, mask, cell) == pytest.approx(expected)


def test_variable_cell_updates_projection_without_moving_last_complete_result():
    poscar = "H\n1 2 1\n1 1 0\n0 1 0\n0 0 1\nH\n2\nSelective dynamics\nDirect\n0 0 0 F F F\n1 0 0 T F F\n"
    parser = ForceMetrics.from_poscar(poscar)
    force = block((1, 0, 0), (0.1, 0, 0))
    parser.consume(force)
    assert parser.result()["active_max_force_ev_per_ang"] == pytest.approx(0.1 / 5**0.5)
    parser.consume("direct lattice vectors reciprocal lattice vectors\n0 1 0\n-1 0 0\n0 0 1\n" + force)
    assert parser.result()["active_max_force_ev_per_ang"] == 0
    assert parser.result()["active_max_force_atom_1based"] == 2
    parser.consume("direct lattice vectors reciprocal lattice vectors\n0 0 0\n-1 0 0\n0 0 1\n" + force)
    assert parser.result()["active_max_force_ev_per_ang"] is None
    assert parser.result()["max_force_ev_per_ang"] == 1

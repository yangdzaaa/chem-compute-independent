"""Lossless changes of DHDL packaging must not manufacture independent samples."""

import numpy as np
import pytest
from chem_compute_md.free_energy import estimate, estimate_gromacs_dhdl
from packages.chem_compute_md.tests.test_gromacs_dhdl import _write


def ti(tmp_path):
    files = []
    for i in range(2):
        path = tmp_path / f"s{i}.xvg"
        path.write_text("".join(f"{j} {i + j} {i - j}\n" for j in range(8)))
        files.append({"path": str(path), "lambda": i})
    return dict(method="ti", temperature_k=300, gromacs_dhdl_windows=files, blocks=2)


def test_column_ti_must_not_mix_derivatives_or_reuse_output(tmp_path):
    args = ti(tmp_path)
    with pytest.raises(ValueError, match="one TI input"):
        estimate(args | dict(dudlambda_kj_mol=[100, 101]))
    left, right = args["gromacs_dhdl_windows"]
    right["path"] = left["path"]
    with pytest.raises(ValueError, match="same derivative column"):
        estimate(args)
    # A single wide table can carry a separate derivative for each state.
    right["dudlambda_column"] = 2
    assert estimate(args)["delta_kj_mol"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"dudlambda_column": 0}, "distinct nonnegative columns"),
        ({"dudlambda_column": 3}, "no requested column"),
        ({"time_unit": "ns"}, "time_unit"),
        ({"replica_id": "other"}, "scalar lambda"),
        ({"max_sample_gap_ps": 0.5}, "max_sample_gap_ps"),
        ({"time_range_ps": [2.1, 3.2]}, "two recorded samples"),
        ({"time_range_ps": [-1, 8]}, "within the recorded window"),
    ],
)
def test_signed_time_and_column_evidence_are_not_interchangeable(tmp_path, change, reason):
    args = ti(tmp_path)
    args["gromacs_dhdl_windows"][1].update(change)
    with pytest.raises(ValueError, match=reason):
        estimate(args)


def test_ti_rejects_a_source_which_changes_during_the_read(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from chem_compute_md import free_energy

    args = ti(tmp_path)
    target = args["gromacs_dhdl_windows"][0]["path"]
    initial = os.stat(target)

    def append_after_stat(fd):
        observed = os.fstat(fd)
        if observed.st_ino == initial.st_ino and observed.st_size == initial.st_size:
            with open(target, "a") as out:
                out.write("8 8 -8\n")
        return observed

    monkeypatch.setattr(free_energy, "os", SimpleNamespace(fstat=append_after_stat))
    with pytest.raises(ValueError, match="source changed"):
        estimate(args)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(temperature_k=0), "temperature"),
        (dict(sample_counts=[8, 7]), "do not match"),
        (dict(sample_counts=[8, 0]), "sampled rows"),
        (dict(equilibration_start_indices=[8, 0]), "equilibration start"),
        (dict(forward_delta_u_kj_mol=[1, 2]), "Remove work"),
        (dict(blocks=2), "Omit blocks"),
        (dict(minimum_sampled_overlap=1), "minimum_sampled_overlap"),
    ],
)
def test_mbar_invalid_partitions_cannot_be_treated_as_observations(change, reason):
    pytest.importorskip("pymbar")
    from chem_compute_md.free_energy import mbar_delta

    args = dict(
        temperature_k=300,
        reduced_potentials=np.random.default_rng(7).normal(size=(2, 16)),
        sample_counts=[8, 8],
    )
    with pytest.raises(ValueError, match=reason):
        mbar_delta(args | change)


def test_replica_ids_do_not_make_duplicate_mbar_energies_independent(tmp_path):
    pytest.importorskip("pymbar")
    states = [[0.0], [1.0]]
    rows = []
    for i, state in enumerate((0, 1, 0)):
        file = tmp_path / f"s{i}.xvg"
        # Same observations at state 0, different order of foreign-state columns.
        values = np.random.default_rng(state).normal(size=(2, 16))
        _write(file, state, states, values, targets=[1, 0] if i == 2 else [0, 1])
        rows.append(dict(path=str(file), state_index=state, replica_id=str(i)))
    args = dict(
        method="mbar", temperature_k=300, gromacs_lambda_states=states, gromacs_dhdl_windows=rows
    )
    with pytest.raises(ValueError, match=r"reused.*MBAR"):
        estimate_gromacs_dhdl(args)
    _write(file, 0, states, np.random.default_rng(3).normal(size=(2, 16)))
    out = estimate_gromacs_dhdl(args)
    assert len(out["gromacs_dhdl"]["windows"]) == 3
    assert (
        out["gromacs_dhdl"]["windows"][0]["selected_delta_h_sha256"]
        != out["gromacs_dhdl"]["windows"][1]["selected_delta_h_sha256"]
    )

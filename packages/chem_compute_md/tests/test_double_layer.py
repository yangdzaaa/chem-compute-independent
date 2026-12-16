import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames


def test_residence_block_uncertainty():
    xyz = np.tile([[0.0, 0, 0], [0.1, 0, 0.7], [0, 0.1, 0.1]], (16, 1, 1))
    xyz[[1, 5, 6, 9, 13, 14], 1, 2] = 0.1
    args = dict(
        times_ps=list(range(16)),
        boxes_nm=[[2] * 3] * 16,
        xyz_nm=xyz,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.3],
        block_frames=4,
        species=[dict(name="tracer", sites=[1])],
    )
    result = analyze_frames(**args)
    layer = result["species"][0]["layers"][0]
    assert layer["mean_complete_residence_ps"] == 1.5
    assert layer["residence_jackknife_sem_ps"] == pytest.approx(np.std([1, 2, 1, 2], ddof=1) / 2)
    assert result["joint_exposure"][0]["time_fraction"] == pytest.approx(6 / 15)
    xyz[:, 1, 2] = 0.1
    layer = analyze_frames(**args)["species"][0]["layers"][0]
    assert layer["residence_jackknife_sem_ps"] is None
    assert layer["residence_status"] == "no_complete_events"


def test_water_ion_and_joint():
    xyz = np.tile(
        [
            [0.0, 0, 0],
            [0, 0, 0.1],
            [0.1, 0, 0.2],
            [1.96, 0, 1.96],
            [0.04, 0, 0.04],
            [1.88, 0, 0.04],
            [0, 0.2, 0.2],
        ],
        (8, 1, 1),
    )
    xyz[2:5, 6, 2] = 0.7
    xyz[::2, 2, 2] = 0.7
    xyz[4:, 1, 2] = 0.7
    args = dict(
        times_ps=list(range(8)),
        boxes_nm=[[2, 2, 2]] * 4 + [[3, 2, 2]] * 4,
        xyz_nm=xyz,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[-0.1, 0.3, 0.8],
        block_frames=2,
        species=[dict(name="water", sites=[3], tips=[[4, 5]]), dict(name="Na", sites=[6])],
        sampling_diagnostics=True,
    )
    xyz[4:, 3, 0] += 1
    xyz[4:, 5, 0] += 1
    result = analyze_frames(**args)
    water, ion = result["species"]
    assert water["cos_normal"] == pytest.approx([1, None])
    assert ion["layers"][1]["mean_complete_residence_ps"] == 3
    assert water["profile"]["mol_L"][0] == pytest.approx((1 / 4 + 1 / 6) / 2 / 0.4 / 0.602214076)
    assert result["joint_exposure"][0]["probability"] == 0.25
    assert result["joint_exposure"][0]["sampling"]["reason"] == "too_few_samples"
    with pytest.raises(ValueError, match="stride"):
        analyze_frames(**args, stride=2)

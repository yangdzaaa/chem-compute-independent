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
    assert layer["mean_complete_residence_bounds_ps"] == [0.5, 2.5]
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


def test_conditioned_water_orientation_and_censored_residence():
    xyz = np.tile(
        [[0, 0, 0], [0.15, 0, 0.2], [0.8, 0.2, 0.2], [0, 0, 0.2], [0.05, 0, 0.2], [-0.05, 0, 0.3]],
        (6, 1, 1),
    )
    xyz[[1, 2], 1, 0] = 0.6
    xyz[[1, 2], 5, 2] = 0.1
    result = analyze_frames(
        times_ps=[0, 1, 2, 4, 5, 6],
        boxes_nm=[[2, 2, 2]] * 6,
        xyz_nm=xyz,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0.1, 0.4],
        block_frames=2,
        sampling_tick_ps=1,
        max_interval_ps=2,
        species=[
            dict(
                name="water", sites=[3], tips=[[4, 5]], condition=dict(neighbors=[1], cutoff_nm=0.3)
            )
        ],
        hbonds=dict(triples=[[3, 4, 1]], max_da_nm=0.2, min_angle_deg=150),
    )
    unbound, bound = result["species"][0]["conditioned"]["layers"][0]
    assert (unbound["coordination"], unbound["hydrogen_bonded"]) == (0, False)
    assert unbound["orientation_probability"] == [1, 0, 0, 0]
    assert unbound["site_time_ps"] == 3
    assert unbound["residence_survival"]["restricted_mean_ps"] == 3
    assert (bound["coordination"], bound["hydrogen_bonded"]) == (1, True)
    assert bound["site_time_ps"] == 3
    assert bound["orientation_probability"] == [0, 0, 0, 1]
    assert bound["left_censored"] == bound["right_censored"] == 1
    assert bound["residence_survival"]["status"] == "no_observed_exits"


def test_elapsed_time_profiles_in_variable_triclinic_cell():
    # a x b points along -y. Slab area doubles after the second observation.
    cells = np.array([[[a, 0, 0], [0.5, 0, 2], [0.1, -2, 0.2]] for a in (2, 2, 4, 4)])
    xyz = np.zeros((4, 5, 3))
    xyz[:, 1, 1] = [-0.1, -0.6, -0.1, -0.6]
    xyz[:, 2, 1] = -0.15
    xyz[:, 3, 1] = xyz[:, 1, 1] + [-0.1, 0.1, 0.1, -0.1]
    xyz[:, 4, 1] = xyz[:, 3, 1]
    xyz[:, 4, 0] = 0.01
    result = analyze_frames(
        times_ps=[0, 1, 3, 4],
        boxes_nm=cells,
        xyz_nm=xyz,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.25],
        block_frames=2,
        sampling_tick_ps=1,
        max_interval_ps=2,
        species=[dict(name="water", sites=[1], tips=[[3, 4]])],
        orientation=[[1, 3]],
        joint_blocks=True,
    )
    c = 1 / 0.602214076
    assert result["C"]["mol_L"] == pytest.approx([3 * c / 8])
    assert result["C"]["time_mean_mol_L"] == pytest.approx([3 * c / 8])
    assert result["C"]["time_block_sem_mol_L"] == pytest.approx([c / 8])
    assert result["N"]["time_mean_mol_L"] == pytest.approx([7 * c / 8])
    assert result["orientation_time_cos_normal"] == pytest.approx([0])
    water = result["species"][0]
    assert water["time_cos_normal"] == pytest.approx([0])
    assert water["profile"]["time_mean_mol_L"] == result["C"]["time_mean_mol_L"]
    both = result["joint_exposure"][0]
    assert both["time_fraction"] == 0.5
    assert both["time_block_sem"] == 0
    assert result["joint_blocks"]["blocks"][0]["C_mean_mol_L"] == pytest.approx([c / 2])
    elapsed = result["joint_blocks"]["elapsed"]
    assert elapsed["joint_occupied_time_fraction"] == pytest.approx([0.5])
    assert elapsed["CN_mean_product_mol_L2"] == pytest.approx([5 * c**2 / 16])
    assert elapsed["CN_product_block_sem_mol_L2"] == pytest.approx([3 * c**2 / 16])
    assert elapsed["CN_covariance_mol_L2"] == pytest.approx([-(c**2) / 64])
    assert elapsed["C_minus_N_block_sem_mol_L"] == pytest.approx([0], abs=1e-15)
    joint = elapsed["joint_residence"][0]
    assert elapsed["blocks"][0]["C_mean_count"] == [0.5]
    assert elapsed["blocks"][1]["C_mean_count"] == [0.5]
    assert elapsed["blocks"][0]["mean_volume_nm3"] == [1]
    assert elapsed["blocks"][1]["mean_volume_nm3"] == [1.5]
    assert joint["mean_complete_residence_ps"] == 1
    assert joint["mean_complete_residence_bounds_ps"] == [0, 3]
    assert joint["left_censored"] and not joint["right_censored"]

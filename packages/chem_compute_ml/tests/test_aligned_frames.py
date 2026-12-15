from copy import deepcopy
from pathlib import Path

import pytest


def batch():
    frames = []
    for i in range(3):
        geo = dict(
            species=["Cu", "N", "O"],
            cell_angstrom=[[3, 0, 0], [1, 3, 0], [0, 0, 10]],
            pbc=[True, True, False],
            positions_angstrom=[[0, 0, 0], [1, 0, 2], [2, 0, 2]],
        )
        dft = dict(
            geometry=geo,
            active_mask=[[0] * 3, [1] * 3, [1] * 3],
            force_basis="raw",
            forces_ev_per_angstrom=[[0] * 3, [0, 0, 1], [0] * 3],
            charge=0,
            magnetic_state="nonmagnetic",
            settings_hash="pbe",
            energy_ev=i,
            converged=True,
            valid=True,
        )
        for model in ("m1", "m2"):
            ml = dict(
                dft,
                geometry=dict(
                    geo,
                    species=["O", "Cu", "N"],
                    positions_angstrom=[[3, 3, 2], [0, 0, 0], [1, 0, 2]],
                ),
                active_mask=[[1] * 3, [0] * 3, [1] * 3],
                forces_ev_per_angstrom=[[0] * 3, [0] * 3, [0, 0, -1]],
                weight_ref=model,
                energy_ev=i if model == "m1" else 100 - i,
            )
            frames.append(
                dict(
                    candidate_id=str(i),
                    comparison_group="CuNO",
                    ml=ml,
                    dft=deepcopy(dft),
                    atom_map=[1, 2, 0],
                    groups=dict(first=[1], second=[2], coadsorbates=[1, 2]),
                    normal=[0, 0, 1],
                    geometry_tolerance_angstrom=1e-6,
                    near_zero_ev_per_angstrom=1e-5,
                    parent_id="p" + str(i),
                    metal="Cu",
                    facet="111",
                    adsorbate="N+O",
                )
            )
    return dict(result_rows=[], aligned_frames=frames, top_k=1)


@pytest.fixture
def call(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    def run(args):
        out = load_chem_mcp_server().chem_compute_call_tool(
            dict(
                server="mlip",
                tool="mlip_compare_model_agreement",
                arguments=args,
                execution_mode="assist",
            )
        )
        assert out.get("result"), out
        return out["result"]

    return run


def test_alignment(call):
    result = call(batch())
    g = result["aligned"]["frames"][0]["groups"]["coadsorbates"]
    assert g["component_mae"] == pytest.approx(1 / 3)
    assert g["vector_rmse"] == pytest.approx(2**0.5)
    assert g["near_zero_count"] == 1 and g["mean_cosine"] == -1
    assert not g["net_normal_sign_correct"]
    assert result["comparisons"][0]["dft_check"]["models"]["m2"]["top_k_recall"] == 0


@pytest.mark.parametrize(
    "key", ["order", "mask", "charge", "spin", "cell", "position", "mixed", "missing"]
)
def test_bad_frame(call, key):
    args = batch()
    row = args["aligned_frames"][0]
    ml = row["ml"]
    if key == "order":
        row["atom_map"] = [0, 1, 2]
    if key == "mask":
        ml["active_mask"][0][0] = 0
    if key == "charge":
        ml["charge"] = 1
    if key == "spin":
        ml["magnetic_state"] = "AFM"
    if key == "cell":
        ml["geometry"]["cell_angstrom"] = [[4, 0, 0], [1, 3, 0], [0, 0, 10]]
    if key == "position":
        ml["geometry"]["positions_angstrom"][0][2] += 1
    if key == "mixed":
        for r in args["aligned_frames"][:2]:
            r["ml"]["geometry"]["species"][0] = "H"
            r["dft"]["geometry"]["species"][2] = "H"
    if key == "missing":
        args["aligned_frames"].pop()
    result = call(args)
    assert result["status"] != "ok"
    assert not any(
        c.get("dft_check", {}).get("status") == "compared" for c in result["comparisons"]
    )

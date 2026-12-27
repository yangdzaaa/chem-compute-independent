"""Integrity of parse-only populations and downstream feature pairing."""

import pytest
from _mcp_router_helpers import load_mcp_module

ACF = """# X Y Z CHARGE MIN DIST ATOMIC VOL
1 0 0 0 7.50 1.29 9.00
VACUUM CHARGE: 0.5
NUMBER OF ELECTRONS: 8
"""


@pytest.mark.parametrize(
    "bad",
    [
        ACF.replace("7.50 ", ""),
        ACF.replace("1 0 0 0", "1 0 0"),
        ACF.replace("7.50", "1D-999"),
        ACF.replace("VACUUM", "** 1 1 1 5 0 0\nVACUUM"),
    ],
)
def test_lost_population_or_row_cannot_be_recovered_from_adjacent_columns(tmp_path, bad):
    post = load_mcp_module("servers.electronic_post")
    path = tmp_path / "ACF.dat"
    args = dict(workdir=str(tmp_path), parse_only=True)
    path.write_text(bad)
    failed = post.bader_run_and_parse(args)
    assert failed["status"] == "partial"
    assert failed["summary"]["reason"] == "invalid_acf_row"
    assert "basin_electrons" not in failed["summary"]
    path.write_text(ACF)
    recovered = post.bader_run_and_parse(args)
    assert recovered["status"] == "ok"
    assert recovered["summary"]["basin_electrons"] == [7.5]


def test_parse_only_inconsistent_balance_keeps_populations_without_net_charges(tmp_path):
    post = load_mcp_module("servers.electronic_post")
    path = tmp_path / "ACF.dat"
    path.write_text(ACF.replace("7.50", "6.50"))
    r = post.bader_run_and_parse(
        dict(workdir=str(tmp_path), parse_only=True, include_valence_deltas=True)
    )
    assert r["status"] == "partial" and r["reason"] == "acf_electron_balance_unverified"
    assert r["summary"]["basin_electrons"] == [6.5]
    assert "valence_deltas" not in r["summary"]
    path.write_text("1 0 0 0 6.50\n")
    r = post.bader_run_and_parse(dict(workdir=str(tmp_path), parse_only=True))
    assert r["status"] == "ok" and r["summary"]["electron_balance_status"] == "unknown"


def test_valence_reference_bound_to_position_and_element_order(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pymatgen.io.vasp.inputs import Potcar

    post = load_mcp_module("servers.electronic_post")
    (tmp_path / "POSCAR").write_text("Fe\n1\n3 0 0\n0 3 0\n0 0 3\nFe\n1\nDirect\n0 0 0\n")
    monkeypatch.setattr(
        Potcar, "from_file", lambda *a: [SimpleNamespace(element="Fe", nelectrons=8.0)]
    )
    path = tmp_path / "ACF.dat"
    args = dict(workdir=str(tmp_path), parse_only=True, include_valence_deltas=True)
    for atom, expected in [("Fe 3", "ok"), ("Fe 1", "partial"), ("O 0", "partial"), ("Fe 0", "ok")]:
        path.write_text(ACF.replace("1 0 0 0", f"1 {atom} 0 0"))
        r = post.bader_run_and_parse(args)
        assert r["status"] == expected
        delta = r["summary"]["valence_deltas"]
        if expected == "ok":
            assert delta["atoms"][0]["net_charge_e"] == 0.5
        else:
            assert delta["status"] == "unavailable" and "atoms" not in delta


def test_incomplete_pair_observations_do_not_join_to_labels():
    pairs = load_mcp_module("servers.electronic_pairs")
    label = dict(sample_id="case", source_sha256="a" * 64)
    record = dict(adsorbed_sha256=label["source_sha256"], clean_sha256="b" * 64)
    obs = dict(sample_id="case", reason=None, clean=dict(source_sha256="b" * 64))
    for entries in ([], [dict(obs, reason="missing_output")], [obs, obs], [dict(obs, clean=None)]):
        analysis = dict(
            observations=entries, ml_handoff=dict(labels=[label], target="energy", blockers=[])
        )
        r = pairs.training_handoff(
            dict(records={"case": record}, sha256="c" * 64),
            analysis,
            dict(folds=2, features=["metal.bader_net"]),
            {},
            dict(window_ev=[-1, 0], near_fermi_ev=0.1),
        )
        assert r["status"] == "blocked" and r["regression"] is None
        assert "case:pair_observation_unavailable" in r["blockers"]


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"source_sha256": "d" * 64}, "pair_label_identity_mismatch"),
        ({"isolated": {"source_sha256": "d" * 64}}, "pair_label_identity_mismatch"),
        ({"isolated": None}, "pair_observation_unavailable"),
        ({"terms_ev": [-13, -10]}, "pair_observation_unavailable"),
        ({"terms_ev": [-13, -10, float("nan")]}, "pair_observation_unavailable"),
        ({"terms_ev": [-13, -10, -3]}, "pair_energy_mismatch"),
    ],
)
def test_training_requires_matched_energy_triplet(changed, reason):
    pairs = load_mcp_module("servers.electronic_pairs")
    label = dict(
        sample_id="case",
        source_sha256="a" * 64,
        reference="isolated:" + "c" * 64,
        material_id="Fe",
        parent_id="clean",
        label=-1,
    )
    record = dict(
        adsorbed_sha256=label["source_sha256"],
        clean_sha256="b" * 64,
        material_id="Fe",
        parent_id="clean",
    )
    obs = dict(
        sample_id="case",
        source_sha256="a" * 64,
        reason=None,
        clean=dict(source_sha256="b" * 64),
        isolated=dict(source_sha256="c" * 64),
        terms_ev=[-13, -10, -2],
    )
    obs.update(changed)
    output = pairs.training_handoff(
        dict(records={"case": record}, sha256="1" * 64),
        dict(observations=[obs], ml_handoff=dict(labels=[label], target="energy", blockers=[])),
        dict(folds=2, features=["metal.bader_net"]),
        {},
        dict(window_ev=[-1, 0], near_fermi_ev=0.1),
    )
    assert output["status"] == "blocked" and output["regression"] is None
    assert "case:" + reason in output["blockers"]

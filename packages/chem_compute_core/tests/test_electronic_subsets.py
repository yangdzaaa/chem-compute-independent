import hashlib

from _mcp_router_helpers import load_mcp_module


def test_partition(tmp_path, monkeypatch):
    from chem_compute_ml.dataset_ops import _read_csv_rows

    from chem_compute_vasp import electronic_descriptors as desc

    def fake(root, s, options):
        key = s["id"]
        src = dict(
            **s,
            method={"ENCUT": 450 if key in "ab" else 500},
            potential_titles={"O": "PAW_PBE O"},
            method_issues=[],
            symbols=["O"],
            spin_channels=["unpolarized"],
            electronic_converged=True,
            ionic_converged=True,
            fermi_ev=1,
        )
        return src, [
            dict(
                id=key,
                site="a",
                orbital="s",
                spin="unpolarized",
                atoms=[1],
                species=["O"],
                states=2,
                center_ev=0,
                width_ev=1,
                near_fermi_states=1,
                missing=[],
            ),
            dict(id=key, site="b", orbital="p", spin=None, missing=["site_map_missing"]),
        ]

    monkeypatch.setattr(desc, "sample_rows", fake)
    samples = [
        dict(id=k, path=k + ".xml", task_id=k, source_sha256=hashlib.sha256(k.encode()).hexdigest())
        for k in "abcd"
    ]
    module = load_mcp_module("servers.electronic_post")

    def run():
        return module.sumo_band_dos_render(
            dict(
                workdir=str(tmp_path),
                parse_only=True,
                dos_batch=dict(
                    samples=samples,
                    window_ev=[-1, 1],
                    near_fermi_ev=0.2,
                    selections=[
                        dict(site="a", orbital="s"),
                        dict(site="b", orbital="p", mapped=True),
                    ],
                    feature_matrix=True,
                    comparable_subsets=True,
                ),
            )
        )

    data = run()
    assert data["feature_matrix"]["ml_export"]["csv"] is None
    groups = data["comparable_subsets"]
    assert len(groups) == 2
    for group, keys in zip(groups, ["ab", "cd"], strict=True):
        matrix = group["feature_matrix"]
        assert matrix.keys() == data["feature_matrix"].keys()
        assert group["excluded"][0]["missing"] == ["site_map_missing"]
        rows, _ = _read_csv_rows(matrix["ml_export"]["csv"].encode())
        assert [r["sample_id"] for r in rows] == list(keys)
        assert matrix["provenance"][0]["resolved_sites"][0]["atoms"] == [1]
    samples[0]["task_id"] = "c"
    assert all(g["feature_matrix"]["ml_export"]["csv"] is None for g in run()["comparable_subsets"])

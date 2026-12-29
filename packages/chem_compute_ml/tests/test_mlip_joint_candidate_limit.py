"""Reject oversized explicit acquisition before invoking a model process."""
from pathlib import Path
from runpy import run_path

import pytest

local_models = run_path(str(Path(__file__).with_name("test_local_models.py")))["local_models"]


@pytest.mark.parametrize("dry_run", [True, False])
def test_explicit_top_k_bound_to_selected_frames(local_models, monkeypatch, dry_run):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_score_structure

    source = local_models / "Cu.extxyz"
    write(source, [Atoms("Cu", positions=[[i / 10, 0, 0]], cell=[5] * 3, pbc=True) for i in range(5)])
    monkeypatch.setattr(runtime, "run_local_process", lambda *a, **kw: pytest.fail("started model"))
    args = dict(structure=str(source), weight_refs=["chgnet-0.3.0", "chgnet-r2scan"],
                execution_site="local", threads=1, top_k=8, all_frames=True, dry_run=dry_run)
    result = mlip_score_structure(args)
    assert result["status"] in ("blocked", "failed") and not result.get("process_started")
    assert "top_k_exceeds" in str(result)
    args.update(dry_run=True, top_k=5)
    assert mlip_score_structure(args)["status"] == "preview"
    args.pop("all_frames")
    args.update(frame_range={"offset": 3, "limit": 10})
    assert mlip_score_structure(args)["status"] in ("blocked", "failed")
    args["top_k"] = 2
    assert mlip_score_structure(args)["status"] == "preview"

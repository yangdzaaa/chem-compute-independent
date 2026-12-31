"""One-time bridge.v24 evidence migration, including parent-bound results."""

import json
from hashlib import sha256

from chem_compute_campaign import handoff_batch


def test_upgrade_stale_evidence_without_rerunning_independent_solves(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    scope = dict(batch_ref="demo", project_id="test", source_ref="v1", changes_only=True)
    calls = []
    saved = dict(
        parent=dict(
            type="open_mass_action",
            flux_resolution_per_site_s={},
            che={},
            reservoir_formation_per_site_s={},
        ),
        linked=dict(type="spatial"),
        independent=dict(type="cantera_mapped_open_network"),
        complete=dict(
            type="open_mass_action",
            flux_resolution_per_site_s={},
            reservoir_formation_per_site_s={},
        ),
        grid=dict(type="open_condition_sweep", conditions=[]),
        slope=dict(
            type="open_condition_sweep",
            condition_context={"axis": "temperature_k"},
            conditions=[
                dict(
                    potential_scale=None,
                    prediction=dict(
                        steady_review=dict(selectivity_sigma={"B": 0.01}),
                        flux_resolution_per_site_s={},
                        reservoir_formation_per_site_s={},
                    ),
                )
            ],
        ),
    )

    def invoke(args):
        name = args["task"]["task_id"]
        calls.append(name)
        return dict(status="ok", required_followups=[saved[name]])

    def run(**kwargs):
        return handoff_batch.replay(scope | kwargs, invoke)

    items = [
        dict(
            task_id=name,
            task_family="microkinetics",
            gate_status="PASS",
            handoff=dict(model="open"),
        )
        for name in saved
    ]
    items[1]["depends_on"] = ["parent"]
    initial = run(items=items)
    path = next(tmp_path.rglob(initial["snapshot_token"] + ".json"))
    manifest = json.loads(path.read_bytes())
    manifest.pop("kinetic_evidence_policy", None)
    raw = json.dumps(manifest, separators=(",", ":")).encode()
    token = sha256(raw).hexdigest()
    legacy = path.with_name(f"{token}.json")
    legacy.write_bytes(raw)
    legacy.chmod(0o600)
    calls.clear()
    page = run(since_token=token, snapshot_page={"limit": 3}, detail_ids=["parent"])
    assert page["kinetic_evidence"] == "legacy_recording_resend_empty_changes"
    assert page["solver_invocations"] == 0 and not calls
    saved["parent"]["che"]["unshifted"] = {"sample_times_s": []}
    saved["grid"]["condition_context"] = {"axis": "temperature_k"}
    review = saved["slope"]["conditions"][0]["prediction"]["steady_review"]
    review["selectivity_gradient_per_ev"] = {"B": [0.1]}
    updated = run(since_token=token, changes=[])
    assert sorted(calls) == ["grid", "linked", "parent", "slope"]
    assert updated["reused"] == 2 and updated["snapshot_token"] != token
    again = run(since_token=updated["snapshot_token"], changes=[])
    assert again["solver_invocations"] == 0 and again["snapshot_io"]["written_bytes"] == 0
    assert legacy.read_bytes() == raw
    assert (
        run(since_token=token, snapshot_page={"limit": 3}, detail_ids=["parent"])["details"]
        == page["details"]
    )

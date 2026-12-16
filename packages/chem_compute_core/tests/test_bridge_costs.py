from _mcp_router_helpers import load_mcp_module


def test_cross_stage_retry_and_reuse():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    rows = [
        dict(
            system_id="md",
            attempt=1,
            state="DONE",
            accepted=True,
            prepared_s=1,
            accepted_s=5,
            fee=1,
        ),
        dict(system_id="dft", attempt=1, state="FAILED", prepared_s=5, fee=2),
        dict(system_id="dft", attempt=2, state="RUNNING", prepared_s=8, observed_s=12),
    ]
    options = dict(
        workflows=[dict(id="chain", stages=["md", "dft", "rates"], currency="CNY")],
        reuse=[
            dict(
                demand_id="rates",
                verified=True,
                replaced=True,
                eligible=True,
                result_id="old",
                prepared_s=7,
                accepted_s=9,
                fee=0,
                currency="CNY",
            )
        ],
    )
    for row in rows:
        row["currency"] = "CNY"

    def chain():
        return fn(dict(tasks=rows, efficiency=options))["efficiency"]["workflows"][0]

    assert chain()["elapsed_s"] is None
    assert chain()["total_fee"] is None
    assert chain()["fee_bounds"] == [3, None]
    assert chain()["elapsed_s_bounds"] == [11, None]
    rows[-1]["observed_s"] = 6
    assert fn(dict(tasks=rows, efficiency=options))["status"] == "BLOCK"
    rows[-1]["observed_s"] = 12
    rows[-1].update(state="DONE", accepted=True, accepted_s=15, fee=3)
    rows.append(dict(rows[-1]))
    out = chain()
    assert out["elapsed_s"] == 14 and out["total_fee"] == 6
    assert out["fee_bounds"] == [6, 6] and out["elapsed_s_bounds"] == [14, 14]
    assert out["retries"] == 1 and out["reused"] == ["rates"]
    options["reuse"][0]["verified"] = False
    assert chain()["incomplete"] == ["rates"]

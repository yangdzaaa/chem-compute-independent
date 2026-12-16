from hashlib import sha256

from test_campaign_handoffs import plan
from test_md_replica_handoff import multi as multi


def request(md, target="dft"):
    symbols = md["symbols"]
    elements = list(dict.fromkeys(symbols))
    tags = {"ENCUT": 400, "NSW": 0}
    if target == "aimd":
        tags.update(NSW=2, IBRION=0, TEBEG=300.0, POTIM=1.0)
    return dict(
        md_analysis=md,
        center=md["particle_ids"][0],
        cutoff_angstrom=3.0,
        target=target,
        vasp=dict(
            charge=0,
            spin_multiplicity=1,
            render_id="test",
            selective_dynamics_flags=[[True] * 3 for _ in symbols],
            method_profile=dict(
                profile_id="test",
                version="1",
                engine_family="vasp",
                software_versions=["fixture"],
                parameters={"basis": "caller"},
                convergence={"basis": "caller"},
                validator_gate_ids=["test"],
                citation_refs=["test"],
                known_limitations=["fixture"],
            ),
            incar_tags=tags,
            kpoints=dict(mode="gamma", mesh=[1, 1, 1], shift=[0, 0, 0]),
            potcar_policy=dict(
                policy_ref="fixture",
                element_order=elements,
                potential_refs=["potential." + s for s in elements],
                content_hashes=["sha256:" + sha256(s.encode()).hexdigest() for s in elements],
            ),
            potcar_content_sha256="a" * 64,
            potcar_byte_length=100,
        ),
    )


def rendered(data):
    out = plan(data)
    assert out["status"] == "ok", out
    return out["required_followups"][0]["vasp"]


def assessment(v):
    return dict(
        frame_ref=v["frame_ref"],
        status="accepted",
        stage="static",
        blockers=[],
        method_profile="test",
        method_version="1",
        input_sha256={"/run/" + k: x for k, x in v["input_sha256"].items()},
        summary=dict(completed=True, error_markers=[], source_sha256="c" * 64),
        electronic=dict(last_cycle_converged=True, energy_sigma0_ev=-11.0),
    )


def test_static(multi):
    data = request(multi)
    v = rendered(data)
    assert v["kind"] == "plan" and v["particle_ids"] == [91, 2, 37]
    data["vasp_result"] = assessment(v)
    assert rendered(data)["observation"]["energy_sigma0_ev"] == -11.0
    data["vasp_result"]["input_sha256"]["/run/POSCAR"] = "a" * 64
    assert plan(data)["status"] == "BLOCK"


def linked(md, v):
    from test_md_profile_handoff import coupled

    net = coupled(md)

    def rename(key):
        return key.replace("CO", "C").replace("NH3", "N")

    for key in ("species", "initial"):
        net[key] = {rename(k): v for k, v in net[key].items()}
    for step in net["steps"]:
        for side in ("reactants", "products"):
            step[side] = {rename(k): v for k, v in step[side].items()}
    net["local_activity"].update(markers={"C": "C", "N": "N"}, products=["Cout", "Nout"])
    for symbol in ("C", "N"):
        for suffix in ("", "*", "out"):
            net["species"][symbol + suffix]["formula"] = symbol
    del net["species"]["C*"]["g_ev"]
    options = request(md)
    del options["md_analysis"]
    net["periodic_state"] = dict(
        selection=options,
        assessment=assessment(v),
        species="C*",
        adsorbate_ids=[md["particle_ids"][1]],
        reference_static_ev=-11.0,
        reference_evidence="support.out",
        state=dict(
            state_id="C*",
            method_profile="test",
            method_version="1",
            unit="eV",
            temperature_k=300.0,
            net_formula="C",
            charge=0,
            sites={"M": 1},
            reference_state="solution-1M",
            imaginary_modes=0,
            delta_frequency_ev=0.01,
            delta_reference_ev=0.0,
            evidence=["freq.out", "reference.out"],
            trajectory=dict(
                identity="graph_preserved",
                retain_original_label=True,
                initial={"bonds": []},
                final={"bonds": []},
            ),
        ),
        reference_stoichiometry={"C": -1},
    )
    return net


def test_energy_mapping(multi):
    data = linked(multi, rendered(request(multi)))
    result = plan(data, "microkinetics")
    assert result["status"] == "ok", result
    out = result["required_followups"][0]
    assert out["species"]["C*"]["g_ev"] == 0.01
    assert out["rates"][0]["reaction_ev"] == 0.01
    assert out["periodic_state"]["free_energy"]["rows"][0]["delta_static_ev"] == 0
    for field, value in (
        ("unit", "Ha"),
        ("reference_state", "gas"),
        ("sites", {"X": 1}),
        ("temperature_k", 310),
    ):
        state = data["periodic_state"]["state"]
        old = state[field]
        state[field] = value
        assert plan(data, "microkinetics")["status"] == "BLOCK"
        state[field] = old
    data["periodic_state"]["adsorbate_ids"] = [37]
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_batch_reuses_parent_and_blocks_mismatched_result(multi):
    from _mcp_router_helpers import load_mcp_module

    data = request(multi)
    vasp_plan = rendered(data)
    net = linked(multi, vasp_plan)
    del net["md_analysis"]
    del net["periodic_state"]["selection"]
    del net["periodic_state"]["assessment"]
    data["vasp_result"] = assessment(vasp_plan)
    parent = dict(task_id="parent", task_family="md_interface", gate_status="PASS", handoff=data)
    child = dict(
        task_id="child",
        task_family="microkinetics",
        gate_status="PASS",
        handoff=net,
        depends_on=["parent"],
        md_from_task_id="parent",
    )
    tool = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups

    def run():
        return tool(
            {"task": dict(task_family="bridge_batch", items=[child, parent], detail_ids=["child"])}
        )

    out = run()
    assert out["status"] == "ok", out
    child_result = out["details"]["child"]["required_followups"][0]
    assert child_result["periodic_state"]["observation"]["frame_ref"] == vasp_plan["frame_ref"]
    data["vasp_result"]["frame_ref"] = "wrong"
    out = run()
    assert out["failed"] == 2
    assert "dependency_failed_or_missing" in out["details"]["child"]["caveats"][0]
    data["vasp_result"] = assessment(vasp_plan)
    assert run()["status"] == "ok"


def test_aimd(multi, tmp_path):
    from test_vasp_input_render_mcp import call

    data = request(multi, "aimd")
    v = rendered(data)
    (tmp_path / "OSZICAR").write_text("1 T= 300. E= -11.0\n2 T= 304. E= -10.9\n")
    inputs = {
        f["relative_path"]: f["content"] for f in v["render"]["render_receipt"]["rendered_files"]
    }
    (tmp_path / "INCAR").write_text(inputs["INCAR"])
    poscar = inputs["POSCAR"].splitlines()
    xyz = [" ".join(line.split()[:3]) for line in poscar[9 : 9 + len(v["particle_ids"])]]
    trajectory = [*poscar[:7], "Direct configuration= 1", *xyz, "Direct configuration= 2", *xyz]
    (tmp_path / "XDATCAR").write_text("\n".join(trajectory) + "\n")
    parsed = call("vasp_parse_aimd", {"workdir": str(tmp_path)}, "assist")
    assert parsed["status"] == "ok", parsed
    data["vasp_result"] = dict(
        parsed["result"], input_sha256=v["input_sha256"], frame_ref=v["frame_ref"]
    )
    assert rendered(data)["observation"]["temperature_last_k"] == 304.0
    (tmp_path / "XDATCAR").write_text("\n".join(trajectory[:-1]) + "\n")
    incomplete = call("vasp_parse_aimd", {"workdir": str(tmp_path)}, "assist")
    assert incomplete["status"] == "partial"
    assert "incomplete_trajectory" in incomplete["result"]["blockers"]
    data["vasp_result"].update(incomplete["result"])
    assert plan(data)["status"] == "BLOCK"


def test_full_source_router(multi):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    p = start_mcp_server("compute")
    try:
        initialize_mcp(p)

        def submit(data, family, i):
            return call_mcp_tool(
                p,
                "chem_compute_campaign_plan_followups",
                {
                    "task": {
                        "task_id": "test",
                        "task_family": family,
                        "gate_status": "PASS",
                        "handoff": data,
                    }
                },
                i,
            )

        v = submit(request(multi), "md_interface", 1)["required_followups"][0]["vasp"]
        net = linked(multi, v)
        net["sensitivity_ev"] = {"tsC": 0.001}
        out = submit(net, "microkinetics", 2)["required_followups"][0]
        assert out["uncertainty"]["yield_sem"]["Cout"] > 0
        assert out["periodic_state"]["observation"]["frame_ref"] == v["frame_ref"]
        net["periodic_state"]["assessment"]["frame_ref"] = "other"
        assert submit(net, "microkinetics", 3)["status"] == "BLOCK"
    finally:
        p.kill()
        p.wait()

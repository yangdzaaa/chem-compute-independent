from _mcp_router_helpers import load_mcp_module
from chem_compute_core.execution_mode import execution_mode_scope


def test_short_xvg(tmp_path):
    path = tmp_path / "potential.xvg"
    path.write_text('@ s0 legend "Potential"\n' + "".join(f"{i} {i - 10}\n" for i in range(21)))
    with execution_mode_scope("assist"):
        result = load_mcp_module("servers.md_analysis").md_analysis_energy_table(
            {"column": "Potential", "path": str(path)}
        )
    assert result["time_window"] == [0, 20]
    assert result["mean"] == 0
    assert result["sampling_diagnostics"]["reason"] == "too_few_samples"


def test_spin_cancellation(tmp_path, monkeypatch):
    parse = load_mcp_module("servers.electronic_post").mulliken_spin
    text = """Atoms: 2
Atom  Alpha pop.   Beta pop.    Spin pop.     Atomic charge
 1(Ni) 1 0 1 0
 2(O ) 0 1 -1 0
 Total net charge: 0 Total spin electrons: 0"""
    assert parse(text, {"ligand": [2]})["fragments"]["ligand"] == -1
    assert parse(text[:-1], {})["status"] == "insufficient_evidence"
    mod = load_mcp_module("servers.electronic_post")
    monkeypatch.setattr(
        mod, "run_process", lambda **kw: dict(status="completed", stdout=text.split("\n", 1)[1])
    )
    (tmp_path / "sample.fchk").write_text("Number of atoms  I  2\n")
    result = mod.electronic_run_tool(
        dict(
            workdir=str(tmp_path),
            tool_id="Multiwfn",
            args=["sample.fchk"],
            stdin_text="7\n5\n1\nn\n0\n0\nq\n",
            mulliken_fragments={"ligand": [2]},
        )
    )
    assert result["spin_population"]["fragments"]["ligand"] == -1


def test_shared_vertical_reference():
    mod = load_mcp_module("servers.reaction_profile")
    ref = dict(charge=0, multiplicity=2, method="a", geometry_hash="p", energy_kind="electronic")
    result = mod.reaction_profile_missing_nodes(
        {
            "hypotheses": [{"name": n, "required_labels": [n, "r"]} for n in "abc"],
            "nodes": [dict(ref, label="r", geometry_hash="other")],
            "reference_requirements": {"r": ref},
        }
    )
    assert result["missing"] == ["r", "a", "b", "c"]
    assert result["reference_conflicts"] == {"r": ["geometry_hash"]}
    assert (
        mod.reaction_profile_energy_table({"nodes": [ref, dict(ref, energy_kind="G")]})["status"]
        == "BLOCK"
    )

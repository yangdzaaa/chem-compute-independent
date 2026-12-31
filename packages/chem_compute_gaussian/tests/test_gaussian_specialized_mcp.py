"""End-to-end local Gaussian routes through the public stdio router."""

import importlib
import itertools
import subprocess
import sys

import jsonschema
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    ROOT,
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

FCHK = """H2 format fixture
SP        RHF                                                        STO-3G
Number of atoms                            I                2
Charge                                     I                0
Multiplicity                               I                1
Number of electrons                        I                2
Number of alpha electrons                  I                1
Number of beta electrons                   I                1
Number of basis functions                  I                2
Number of independent functions            I                2
Atomic numbers                             I   N=           2
 1 1
Current cartesian coordinates              R   N=           6
 0.0 0.0 0.0 0.0 0.0 1.4
SCF Energy                                 R     -1.1
Alpha Orbital Energies                     R   N=           2
 -0.5 0.25
"""


@pytest.fixture(scope="module")
def gaussian(tmp_path_factory):
    root = tmp_path_factory.mktemp("gaussian-local")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root / "evidence"),
    })
    numbers = itertools.count(2)

    def invoke(name, **kwargs):
        return call_mcp_tool(process, name, kwargs, next(numbers))

    def domain(tool, *, case=None, **kwargs):
        name = f"gaussian_{tool}"
        if case:
            example = skill_example("chem-gaussian-real-compute-runbook", name, case=case)
            assert (example["server"], example["tool"]) == ("gaussian", name)
            kwargs = {**example["arguments"], **kwargs}
        spec = invoke("chem_compute_list_tools", server="gaussian", tool=name, detail="input")
        assert spec["tools"][0]["name"] == name
        jsonschema.validate(kwargs, spec["tools"][0]["inputSchema"])
        return invoke("chem_compute_call_tool", server="gaussian", tool=name, arguments=kwargs)["result"]

    try:
        initialize_mcp(process)
        assert "gaussian" in str(invoke("chem_compute_list_servers", compact=True))
        domain.project = root
        yield domain
    finally:
        process.stdin.close()
        process.wait(timeout=20)


@pytest.mark.parametrize(("skill", "case", "geometry", "expected"), [
    ("chem-gaussian-real-compute-runbook", "oh_state_review", "2\nOH\nO 0 0 0\nH 0 0 1\n", [9, 9, 8]),
    ("chem-orca", "orca_water_state_review", "3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", [10, 10]),
])
def test_state_skill_missing_output_still_checks_charge(gaussian, tmp_path, skill, case, geometry, expected):
    name = "gaussian_compare_electronic_states"
    sample = skill_example(skill, name, case=case)
    assert (sample["server"], sample["tool"]) == ("gaussian", name)
    args = sample["arguments"]
    args["project_root"] = str(tmp_path)
    (tmp_path / args["geometry_path"]).write_text(geometry)
    result = gaussian("compare_electronic_states", **args)
    assert result["status"] == "review" and result["comparable_pairs"] == 0
    assert [row["electron_count"] for row in result["candidates"]] == expected
    assert all(row["status"] == "unknown" for row in result["candidates"])
    assert "state_source_unreadable" in result["candidates"][0]["blockers"]


@pytest.mark.parametrize(("skill", "case", "engine"), [
    ("chem-gaussian-real-compute-runbook", "ordered_xyz_candidates", "gaussian"),
    ("chem-orca", "orca_ordered_geometry", "orca"),
])
def test_ordered_geometry_skill_keeps_valid_pairs_and_recovers(gaussian, tmp_path, skill, case, engine):
    from packages.chem_compute_gaussian.tests.test_state_comparison import hydrogen, orca, setup

    name = "gaussian_compare_electronic_states"
    example = skill_example(skill, name, case=case)
    assert (example["server"], example["tool"]) == ("gaussian", name)
    setup(tmp_path, hydrogen if engine == "gaussian" else orca)
    args = dict(example["arguments"], project_root=str(tmp_path))
    candidate = tmp_path / args["candidates"][0]["geometry_path"]
    header = 'Properties="species:S:1:pos:R:3" pbc="F F F" charge=0 multiplicity=1'
    good = f"2\n{header}\nH 0 0 0\nH 0 0 .74\n"
    candidate.write_text(good)
    result = gaussian("compare_electronic_states", **args)
    assert result["comparable_pairs"] == 1 and result["pairs"][0]["delta_e_hartree"] == pytest.approx(0.3)
    candidate.write_text(good.replace(header, header + ' pbc="T T T"'))
    extra = dict(args["candidates"][0], id="control")
    extra.pop("geometry_path")
    args["candidates"].append(extra)
    result = gaussian("compare_electronic_states", **args)
    assert result["candidates"][0]["blockers"] == ["duplicate_xyz_pbc"]
    assert result["comparable_pairs"] == 1 and "delta_e_hartree" in result["pairs"][-1]
    assert "delta_e_hartree" not in result["pairs"][0]
    candidate.write_text(good)
    args["candidates"].pop()
    assert gaussian("compare_electronic_states", **args)["comparable_pairs"] == 1


def test_fchk_reads_coordinates_and_frontier_without_log_claim(gaussian, tmp_path):
    path = tmp_path / "h2.fchk"
    path.write_text(FCHK)
    response = gaussian("parse_fchk_with_cclib", case="frontier_fchk", path=str(path))
    assert response["status"] == "ok"
    data = response["parsed"]["cclib"]
    assert data["atomnos"] == [1, 1]
    assert data["last_atomcoords"][1][2] == pytest.approx(0.74085, abs=0.00001)
    frontier = response["parsed"]["frontier"]
    assert frontier["unit"] == "eV" and frontier["index_base"] == 0
    assert frontier["channels"][0]["homo"]["index"] == 0
    assert frontier["channels"][0]["gap"] == pytest.approx(20.40854, abs=0.00003)
    assert response["gaussian_normal_termination"] is None
    assert response["can_promote_to_success"] is False
    path.write_text(FCHK.replace("0.0 1.4", "0.0"))
    assert gaussian("parse_fchk_with_cclib", path=str(path))["status"] == "BLOCK"


def test_shared_axis_preserves_open_shell_beta_and_checks_counts(gaussian):
    from chem_compute_gaussian.scientific_reader import read_scientific

    path = gaussian.project / "roh.fchk"
    source = FCHK.replace("beta electrons                   I                1",
                          "beta electrons                   I                0")
    path.write_text(source)
    failed = gaussian("parse_fchk_with_cclib", path=str(path))
    assert failed["status"] == "BLOCK" and "fchk_electron_counts_inconsistent" in failed["blockers"]
    with pytest.raises(ValueError, match="fchk_electron_counts_inconsistent"):
        read_scientific(path.name, source.encode())
    source = source.replace("of electrons                        I                2",
                            "of electrons                        I                1")
    source = source.replace("Charge                                     I                0",
                            "Charge                                     I                1")
    source = source.replace("Multiplicity                               I                1",
                            "Multiplicity                               I                2")
    path.write_text(source)
    assert gaussian("parse_fchk_with_cclib", path=str(path))["parsed"]["cclib"]["homos"] == [0, -1]
    assert read_scientific(path.name, source.encode())["data"]["homos"] == [0, -1]


def test_fchk_broken_orbital_layout_fails_before_orbital_handoff(gaussian, tmp_path):
    from chem_compute_gaussian.scientific_reader import read_scientific

    path = tmp_path / "broken.fchk"
    for text, reason in (
        (FCHK.split("Alpha Orbital Energies")[0], "fchk_orbital_occupations_unavailable"),
        (FCHK.replace("RHF", "UHF"), "fchk_unrestricted_beta_energies_missing"),
        (FCHK.replace("-0.5 0.25", "-0.5 0.25 1.9"), "fchk_orbital_data_invalid"),
        (FCHK.replace("-0.5 0.25", "-0.5 0.2_5"), "fchk_orbital_data_invalid"),
        (FCHK.replace("-0.5 0.25", "-0.5 1E999"), "fchk_orbital_data_invalid"),
        (FCHK.replace("-0.5 0.25", "-0.5 0.25xxx"), "fchk_orbital_data_invalid"),
        (FCHK.replace("Multiplicity                               I                1",
                      "Multiplicity                               I                3"),
         "fchk_spin_counts_inconsistent"),
    ):
        path.write_text(text)
        result = gaussian("parse_fchk_with_cclib", path=str(path), max_bytes=128)
        assert reason in result["blockers"]
        assert result["parsed"]["geometry"]["coordinate_count_matches_atoms"]
        assert "frontier" not in result["parsed"]
        with pytest.raises(ValueError, match=reason):
            read_scientific(path.name, text.encode())


def test_fchk_invalid_coordinate_does_not_invalidate_energy_tokens(gaussian, tmp_path):
    path = tmp_path / "broken.fchk"
    path.write_text(FCHK.replace("1.4", "1.4_0"))
    result = gaussian("parse_fchk_with_cclib", path=str(path))
    assert result["blockers"] == ["fchk_geometry_missing_or_incomplete"]
    assert result["parsed"]["geometry"]["orbital_error"] is None
    assert "frontier" not in result["parsed"]


def test_fchk_two_spin_sets_preserve_both_energy_axes(gaussian, tmp_path):
    path = tmp_path / "valid.fchk"
    path.write_text(
        FCHK.replace("RHF", "UHF")
        + "Beta Orbital Energies                      R   N=           2\n -0.4 0.15\n"
    )
    result = gaussian("parse_fchk_with_cclib", path=str(path), max_bytes=128)
    alpha, beta = result["parsed"]["frontier"]["channels"]
    assert (alpha["spin"], beta["spin"]) == ("alpha", "beta")
    assert alpha["gap"] > beta["gap"] > 0


@pytest.mark.parametrize(
    ("row", "expected"),
    [("", None), ("*** 234 334", None), ("123 234 334", 0), ("-123 234 334", 1)],
)
def test_summary_requires_numeric_frequencies_for_imaginary_count(row, expected):
    from chem_compute_gaussian.scientific_reader import read_scientific

    mode = f" Frequencies -- {row}\n" if row else ""
    text = f"# HF/STO-3G\n\n SCF Done: E(RHF) = -1.0\n{mode} Normal termination of Gaussian 16\n"
    for detail in (True, False):
        result = read_scientific(
            "sp.log", text.encode(), summary_level="SCF", summary_evidence=detail,
        )
        assert result["imaginary_count"] == expected
        if detail:
            assert result["evidence"]["vibrations"].get("imaginary_count") == expected


def test_partial_log_does_not_create_new_calculation(gaussian, tmp_path):
    log = tmp_path / "partial.log"
    log.write_text(" Normal termination of Gaussian 16\n Entering Gaussian System\n"
                   " (Enter /g16/l101.exe)\n Charge = 0 Multiplicity = 1\n O 0. 0. 0.\n")
    diagnosis = gaussian("parse_failure", path=str(log))
    assert diagnosis["failure_class"] == "partial_log"
    assert diagnosis["last_entered_link"] == "l101.exe"
    assert diagnosis["gaussian_normal_termination"] is False
    assert diagnosis["scf_energy_count"] == 0
    plan = gaussian("rank_recovery_options", path=str(log))
    assert all(not action["route_patch"] for action in plan["options"])
    output = gaussian.project / "unexpected.gjf"
    result = gaussian("render_recovery_input", failure_class=plan["failure_class"],
                      coordinates="O 0 0 0", output_path=str(output))
    assert result["status"] == "BLOCK"
    assert "gaussian_recovery_requires_review" in result["blockers"]
    assert not output.exists()


def test_audit_does_not_pass_a_different_family(gaussian):
    sp = "# B3LYP/def2SVP SP\n\nH2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n"
    for audit in ("link1", "qst_atom_order", "counterpoise", "oniom"):
        assert gaussian("audit_" + audit, text=sp)["status"] == "BLOCK"
    params = gaussian("parameter_reason_coverage", route="# B3LYP/def2SVP Opt Freq",
                      charge=0, multiplicity=1)
    assert params["route_fields"]["method"] == "B3LYP"
    assert params["route_fields"]["basis"] == "def2SVP"
    params = gaussian("parameter_reason_coverage", case="irc_options")
    assert params["gate_status"] == "BLOCK"
    assert params["route_fields"]["irc_direction"] == "reverse"
    assert params["route_fields"]["maxpoints"] == "30"
    assert {"stepsize", "maxpoints", "irc_direction"} <= set(params["missing_parameters"])


@pytest.mark.parametrize(("tool", "case", "inherits"), [
    ("freq_from_chk", "water_frequency", True), ("pop_from_chk", "water_population", False),
])
def test_checkpoint_skill_produces_auditable_state(gaussian, tool, case, inherits):
    path = gaussian.project / (case + ".gjf")
    result = gaussian(tool, case=case, output_path=str(path))
    assert result["status"] == "ok" and result["scientific_gate_status"] == "unknown"
    audit = gaussian("audit_input", path=str(path))
    assert audit["checkpoint_geometry"] and audit["checkpoint_charge_multiplicity"] is inherits
    assert not audit["blockers"]
    assert path.read_text().endswith("Guess=Read\n\n" if inherits else "0 1\n\n")


def test_charge_and_modredundant_examples(gaussian):
    result = gaussian("audit_charge_multiplicity", case="water_cation")
    assert result["status"] == "PASS" and result["electron_count"] == 9
    odd = gaussian("audit_charge_multiplicity", case="water_cation", multiplicity=1)
    assert "charge_multiplicity_electron_parity_mismatch" in odd["blockers"]
    path = gaussian.project / "cation.gjf"
    rejected = gaussian("render_sp", case="water_cation", output_path=str(path), multiplicity=1)
    assert "gaussian_charge_multiplicity_electron_parity_mismatch" in rejected["blockers"]
    assert not path.exists()
    assert gaussian("render_sp", case="water_cation", output_path=str(path))["status"] == "ok"
    assert "\n1 2\n" in path.read_text()
    result = gaussian("audit_modredundant", case="hydrogen_scan")
    assert result["status"] == "ok" and not result["modredundant_findings"]
    assert gaussian("audit_modredundant", modredundant="B 1 2 1.0 S 0 0.1")["blockers"] == [
        "modredundant_scan_grid_invalid",
    ]


def test_mixed_engine_input_cannot_supply_thermal_evidence(gaussian):
    result = gaussian("parse_log_summary", log_text="****ORCA TERMINATED NORMALLY****\n",
                      checks=["thermochemistry"])
    assert result["status"] == "BLOCK"
    assert "gaussian_log_contains_orca_output" in result["parsed"]["checks"]["thermochemistry"]["blockers"]


def test_wrong_checkpoint_task_blocks_without_side_effects(gaussian):
    path = gaussian.project / "wrong.gjf"
    result = gaussian("freq_from_chk", case="water_frequency", output_path=str(path),
                      route="# HF/STO-3G SP Geom=AllCheck")
    assert result["status"] == "BLOCK" and result["blockers"] == ["checkpoint_freq_keyword_required"]
    assert result["side_effect_level"] == "P0_readonly" and not path.exists()


def test_link1_preserves_own_resources_and_checks_inheritance(gaussian):
    destination = gaussian.project / "oh-chain.gjf"
    response = gaussian("render_link1", case="oh_chain", output_path=str(destination))
    assert response["status"] == "ok"
    audit = gaussian("audit_link1", path=str(destination))
    assert audit["status"] == "ok" and audit["section_count"] == 2
    assert audit["link1_steps"][1]["checkpoint"] == "oh-chain.chk"
    original = destination.read_text()
    assert gaussian("audit_resource_policy", case="oh_chain", path=str(destination))["status"] == "PASS"
    changed = original.replace("oh-chain.chk", "other.chk", 1)
    mismatch = gaussian("audit_link1", text=changed)
    assert "gaussian_link1_checkpoint_not_produced_by_previous_step" in mismatch["blockers"]
    updated = gaussian.project / "updated.gjf"
    rewrite = gaussian("rewrite_link0_resources", case="oh_chain", input_path=str(destination),
                       output_path=str(updated))
    assert rewrite["status"] == "ok"
    assert updated.read_text() == original.replace("shared=1", "shared=2").replace("1GB", "2GB")
    assert destination.read_text() == original
    assert gaussian("rewrite_link0_resources", input_path=str(destination), output_path=str(destination),
                    nprocshared=3)["status"] == "BLOCK"
    over = gaussian("audit_resource_policy", path=str(updated), max_nprocshared=1, max_memory_gb=1)
    assert over["status"] == "BLOCK"
    assert set(over["blockers"]) == {"nprocshared_exceeds_policy", "memory_exceeds_policy"}
    assert gaussian("audit_resource_policy", path=str(updated), max_nprocshared=2,
                    max_memory_gb=2)["status"] == "PASS"
    logs = " Entering Gaussian System\n Normal termination of Gaussian 16\n" \
           " Link1: Proceeding to internal job step number 2.\n Error termination via Lnk1e in /g16/l101.exe\n"
    segments = gaussian("parse_link1_sections", log_text=logs)
    assert segments["section_count"] == 2
    assert gaussian("parse_failure", log_text=segments["sections"][1])["failure_link"] == "l101.exe"


def test_qst_mapping_audited_after_render(gaussian):
    destination = gaussian.project / "mapped.gjf"
    invalid = gaussian("render_qst2", output_path=str(destination), route="# HF/STO-3G SP ! opt=qst2",
                       coordinates="O 0.0 0 0\nH 0.0 0 1", multiplicity=2,
                       sections=["H 0.0 0 2\nO 0.0 0 0"], atom_maps=[[1, 0]])
    assert "qst_route_requires_matching_cartesian_optimization" in invalid["blockers"]
    assert not destination.exists()
    rendered = gaussian("render_qst2", output_path=str(destination),
                        coordinates="O 0.0 0 0\nH 0.0 0 1", multiplicity=2,
                        sections=["H 0.0 0 2\nO 0.0 0 0"], atom_maps=[[1, 0]])
    assert rendered["status"] == "ok"
    assert gaussian("audit_qst_atom_order", path=str(destination))["status"] == "ok"
    changed = destination.read_text().replace("O 0.0 0.0 0.0\nH 0.0 0.0 2.0", "H 0.0 0.0 2.0\nO 0.0 0.0 0.0")
    assert "qst_atom_map_mismatch" in gaussian("audit_qst_atom_order", text=changed)["blockers"]


@pytest.mark.parametrize("apply_to_all", [True, False])
def test_link0_transfer_script_matches_local_rewrite_and_refuses_replacement(
    gaussian, tmp_path, monkeypatch, apply_to_all,
):
    # Run the generated Python program locally. No network or scheduler.
    monkeypatch.syspath_prepend(str(ROOT / "tools/mcp"))
    module = importlib.import_module("servers.gaussian_link0_tools")
    folder = gaussian.project / ("both" if apply_to_all else "first")
    source = folder / "chain.gjf"
    local = folder / "local.gjf"
    target = folder / "copy.gjf"
    assert gaussian("render_link1", case="oh_chain", output_path=str(source))["status"] == "ok"
    rewrite = dict(input_path=str(source), output_path=str(local), nprocshared=2,
                   apply_to_all_link1_sections=apply_to_all)
    assert gaussian("rewrite_link0_resources", **rewrite, mem="2G")["status"] == "BLOCK"
    assert not local.exists()
    assert gaussian("rewrite_link0_resources", **rewrite, mem="2GB")["status"] == "ok"
    args = [
        sys.executable, "-I", "-c",
        module.gaussian_rewrite_link0_remote_script(apply_to_all=apply_to_all),
        str(source), str(target), "2", "2GB",
    ]
    subprocess.run(args, cwd=tmp_path, check=True, timeout=10)
    assert target.read_bytes() == local.read_bytes()
    assert target.read_text().count("%mem=2GB") == (2 if apply_to_all else 1)
    target.write_text("already collected")
    assert subprocess.run(args, cwd=tmp_path, capture_output=True, timeout=10).returncode != 0
    assert target.read_text() == "already collected"


def test_checkpoint_conversion_does_not_replace_results(gaussian, tmp_path):
    fchk = tmp_path / "test.fchk"
    chk = tmp_path / "parent.chk"
    fchk.write_text(FCHK)
    chk.write_text("original")
    args = dict(chk_path=str(chk), fchk_path=str(fchk), backend="local")
    for tool in ("formchk", "unfchk"):
        result = gaussian(tool, **args)
        assert "output_path_exists" in result["blockers"]
    assert chk.read_text() == "original" and fchk.read_text() == FCHK


def test_property_routes_and_blank_line_separators(gaussian):
    root = gaussian.project
    for kind, keyword, extra in (
        ("irc", "irc=calcfc", {}),
        ("epr", "prop=epr", {"multiplicity": 2, "charge": 1}),
        ("nbo", "pop=nboread", {"nbo_block": "$NBO BNDIDX $END"}),
        ("scan_modredundant", "opt=modredundant", {"modredundant": "B 1 2 0.740 S 3 0.1"}),
        ("genecp", "b3lyp/genecp", {"basis_block": "Cl 0\nLANL2DZ\n****",
                                     "ecp_block": "Cl 0\nLANL2DZ"}),
    ):
        path = root / (kind + ".gjf")
        symbol = "Cl" if kind == "genecp" else "H"
        coords = f"{symbol} 0.0 0 0\n{symbol} 0.0 0 0.74"
        rendered = gaussian("render_" + kind, coordinates=coords, output_path=str(path), **extra)
        assert rendered["status"] == "ok"
        assert keyword in rendered["route"].lower()
        assert "\n\n\n" not in path.read_text()
        assert path.read_text().endswith("\n\n")
        if kind in {"nbo", "genecp"}:
            bad = root / ("commented-" + kind + ".gjf")
            result = gaussian("render_" + kind, coordinates=coords, output_path=str(bad),
                              route="# HF/STO-3G SP ! " + keyword, **extra)
            assert result["status"] == "BLOCK" and not bad.exists()


def test_multilayer_and_fragment_inputs(gaussian):
    path = gaussian.project / "layers.gjf"
    assert gaussian("render_oniom", output_path=str(path), route="# ONIOM(HF/STO-3G:PM6)",
                    coordinates="He 0.0 0 0\nHe 0.0 0 6", oniom_layers=["H", "L"])["status"] == "ok"
    assert "He 0.0 0.0 0.0 H\nHe 0.0 0.0 6.0 L" in path.read_text()
    assert gaussian("audit_oniom", path=str(path))["status"] == "ok"
    invalid = path.read_text().replace("6.0 L", "6.0 H")
    assert gaussian("audit_oniom", text=invalid)["status"] == "BLOCK"
    path = gaussian.project / "dimer.gjf"
    cp = gaussian("render_counterpoise", case="two_fragments", output_path=str(path))
    assert cp["status"] == "ok"
    assert "\n0 1 0 1 0 1\n" in path.read_text()
    assert gaussian("audit_counterpoise", path=str(path))["status"] == "ok"
    assert gaussian("audit_counterpoise", text=path.read_text().replace("Fragment=2", "Fragment=3"))["status"] == "BLOCK"


def test_scf_patch_is_used_on_supplied_route(gaussian):
    path = gaussian.project / "retry.gjf"
    reply = gaussian("render_recovery_input", case="scf_retry", output_path=str(path))
    assert reply["status"] == "ok"
    assert "#p HF/STO-3G Opt scf=(xqc,maxcycle=512)" in path.read_text()


def test_scf_retry_places_patch_before_inline_comment(gaussian):
    path = gaussian.project / "inline-comment.gjf"
    reply = gaussian("render_recovery_input", case="scf_retry", output_path=str(path),
                     route="#p HF/STO-3G Opt ! keep this note")
    assert reply["status"] == "ok"
    route, _, note = path.read_text().splitlines()[0].partition("!")
    assert "scf=" in route.lower() and note.strip() == "keep this note"


def test_scf_recovery_requires_unambiguous_log_and_explicit_state(gaussian):
    log = gaussian.project / "partial.log"
    log.write_text("Entering Gaussian System\n(Enter /g16/l101.exe)\n")
    path = gaussian.project / "review.gjf"
    args = {
        "route": "# HF/STO-3G", "coordinates": "H 0.0 0 0",
        "output_path": str(path), "log_text": "Convergence failure -- run terminated.",
    }
    for extra, reason in (
        ({}, "gaussian_recovery_requires_explicit_geometry_and_state"),
        ({"path": str(log), "charge": 0, "multiplicity": 2}, "gaussian_recovery_ambiguous_log"),
        ({"charge": 0, "multiplicity": 2, "failure_class": "memory_error"},
         "gaussian_recovery_failure_class_conflict"),
    ):
        result = gaussian("render_recovery_input", **{**args, **extra})
        assert reason in result["blockers"]
        assert not path.exists()
    result = gaussian("render_recovery_input", **args, charge=0, multiplicity=2)
    assert result["status"] == "ok"
    assert "\n0 2\nH 0.0 0.0 0.0\n" in path.read_text()


def test_after_termination_results_do_not_yield_clean_failure_summary(gaussian):
    log = ("SCF Done: E(RHF) = -1.0\nNormal termination of Gaussian 16\n"
           "SCF Done: E(RHF) = -2.0\n")
    result = gaussian("parse_failure", log_text=log)
    assert result["failure_class"] == "partial_log"
    assert result["gaussian_normal_termination"] is False
    assert "results_after_termination" in result["markers"]


@pytest.mark.parametrize(
    "atom",
    ["He(Fragment=2.5) 0 0 5", "He(Fragment=2) 0 0 nan", "H(Fragment=2) 0 0 5"],
)
def test_fragment_audit_blocks_invalid_geometry_and_spin_before_write(gaussian, atom):
    output = gaussian.project / "invalid-dimer.gjf"
    response = gaussian(
        "render_counterpoise", case="two_fragments", output_path=str(output),
        coordinates="He(Fragment=1) 0 0 0\n" + atom,
    )
    assert response["status"] == "BLOCK" and not output.exists()


def test_spectral_gates_reject_broken_fields_after_good_rows(gaussian):
    tensor = (" 1 H Isotropic = 30.0 Anisotropy = 1.0\n"
              " XX= 30 YX= 0 ZX= 0\n XY= 0 YY= 30 ZY= 0\n XZ= 0 YZ= 0 ZZ= 30\n")
    header = " SCF GIAO Magnetic shielding tensor (ppm):\n"
    end = " Normal termination of Gaussian 16\n"
    nmr = gaussian.project / "nmr.log"
    nmr.write_text(header + tensor + end)
    parsed = gaussian("parse_nmr", case="shielding_tensor", path=str(nmr))["parsed"]
    assert parsed["checks"]["nmr"]["status"] == "PASS"
    assert parsed["family_evidence"]["nmr_isotropic_preview"] == [
        {"atom_number": 1, "element": "H", "shielding_ppm": 30.0}
    ]
    for bad in ("1D999", "30.0oops", "********"):
        log = header + tensor + tensor.replace("1 H", "2 H").replace("30.0", bad) + end
        output = gaussian("parse_nmr", log_text=log, checks=["nmr"])["parsed"]
        assert output["checks"]["nmr"]["status"] == "BLOCK"
        assert output["family_evidence"]["nmr_incomplete_tensor_count"] == 1
    for bad in ("**", "0.1oops", "1d999"):
        log = ("Excited State 1: Singlet-A 3.20 eV 387.4 nm f=0.1\n"
               f"Excited State 2: Singlet-A 4.00 eV 309.9 nm f={bad}\n" + end)
        output = gaussian("parse_tddft", log_text=log, checks=["tddft"])["parsed"]
        assert output["checks"]["tddft"]["status"] == "BLOCK"
        assert output["family_evidence"]["invalid_excited_state_count"] == 1


def test_check_chk_is_current_segment_and_counts_actual_values(gaussian):
    chk = gaussian.project / "job.chk"
    chk.write_bytes(b"placeholder")
    log = chk.with_suffix(".log")
    log.write_text(" Normal termination of Gaussian 16\n Entering Gaussian System\n (Enter /g16/l101.exe)\n")
    fchk = chk.with_suffix(".fchk")
    fchk.write_text(FCHK.replace("0.0 1.4", "0.0"))
    summary = gaussian("check_chk", chk_path=str(chk), log_path=str(log), fchk_path=str(fchk))
    assert not summary["consistency"]["normal_termination"]
    assert not summary["final_geometry"]["coordinate_count_matches_atoms"]
    assert summary["final_geometry"]["observed_coordinate_count"] == 5


def test_nbo_rejects_partial_asymmetric_or_superseded_matrices(gaussian):
    population = (
        " Summary of Natural Population Analysis:\n H 1 0.05 0 0 0 0\n"
        " H 2 -0.05 0 0 0 0\n * Total *\n Wiberg bond index matrix in the NAO basis:\n"
        " Atom 1 2\n 1. H 0.00 0.98\n 2. H 0.98 0.00\n Wiberg bond index, Totals by atom:\n"
    )
    end = " Normal termination of Gaussian 16\n"

    def evidence(text):
        return gaussian("parse_nbo", log_text=text + end)["parsed"]["printed_electronic"]

    valid = evidence(population)
    assert valid["npa_complete"] and valid["npa"][1]["charge_e"] == -0.05
    for incomplete in (
        population.replace("* Total *", ""),
        population.replace("-0.05", "*****"),
        " NAtoms= 3\n" + population,
    ):
        charges = evidence(incomplete)
        assert not charges["npa_complete"] and not charges["npa"]
        assert charges["npa_observed_count"] in (1, 2)
    assert not evidence(" NAtoms= 3\n" + population)["wiberg_complete"]
    assert valid["wiberg_complete"] and valid["wiberg"] == [{"atoms": [0, 1], "order": 0.98}]
    split = population.replace(
        "Atom 1 2\n 1. H 0.00 0.98\n 2. H 0.98 0.00",
        "Atom 1\n 1. H 0.00\n 2. H 0.98\n Atom 2\n 1. H 0.98\n 2. H 0.00",
    )
    assert evidence(split)["wiberg"] == valid["wiberg"]
    for bad in (population.replace("2. H 0.98 0.00", ""), population.replace("0.98 0.00", "0.38 0.00"),
                population + " SCF Done: E(RHF) = -1.1\n", split.replace("Atom 2", "Atom 3")):
        partial = evidence(bad)
        assert not partial["wiberg_complete"] and not partial["wiberg"]


def test_scan_skill_retains_valid_points_and_blocks_a_damaged_tail(gaussian, tmp_path):
    from packages.chem_compute_gaussian.tests.test_scan_checkpoint_scope import scan13

    path = tmp_path / "scan.log"
    path.write_text(scan13())
    result = gaussian("parse_scan", case="offset_scan", path=str(path))
    family = result["parsed"]["family_evidence"]
    assert family["scan_energy_count"] == 13
    assert family["scan_segments"][0]["points"][-1]["energy_hartree"] == pytest.approx(-8221.56020, abs=1e-10)
    assert gaussian("gate_scan", case="offset_check", path=str(path))["status"] == "PASS"
    path.write_text(scan13().replace("-0.56020", "-0.56D+"))
    damaged = gaussian("gate_scan", case="offset_check", path=str(path))
    assert damaged["status"] == "BLOCK" and "scan_table_incomplete" in damaged["blockers"]
    assert damaged["parsed"]["family_evidence"]["scan_segments"][0]["points"][0]["point"] == 1


def test_checkpoint_skill_strict_continuation_and_interrupted_scan(gaussian, tmp_path):
    from packages.chem_compute_gaussian.tests.test_checkpoint_state_binding import (
        files,
        interrupted,
        proof,
    )

    paths = files(tmp_path)
    evidence = proof(paths)
    check = gaussian("check_chk", case="bound_checkpoint", **evidence)
    assert check["binding"]["verified"] and not check["binding"]["binary_decoded"]
    freq = gaussian.project / "inputs" / "checked-freq.gjf"
    result = gaussian("freq_from_chk", case="bound_frequency", checkpoint_evidence=evidence,
                      old_checkpoint="job.chk", route="#p UHF/STO-3G Freq Geom=AllCheck Guess=Read",
                      output_path=str(freq))
    assert result["status"] == "ok", result["blockers"]
    assert result["parent_binding"]["verified"] and "%oldchk=job.chk" in freq.read_text()
    assert result["checkpoint_workdir"] == str(tmp_path.resolve()) and result["recheck_before_execution"]
    paths[-1].write_text(interrupted())
    stale = gaussian("check_chk", case="bound_checkpoint", **evidence)
    assert "log_sha256_mismatch" in stale["blockers"]
    plan = gaussian("recovery_plan", case="stopped_scan", path=str(paths[-1]))
    assert plan["scan_progress"]["current_failed"] and plan["scan_progress"]["completed_prefix"] == 1
    fresh = proof(paths)
    fresh["expected"]["purpose"] = "interrupted_optimization"
    restart = gaussian.project / "inputs" / "checked-restart.gjf"
    new = gaussian("restart_from_chk", case="bounded_scan_restart", checkpoint_evidence=fresh,
                   output_path=str(restart))
    assert new["parent_binding"]["restart_identity_verified"] and not new["parent_binding"]["verified"]
    assert restart.read_text() == "%oldchk=job.chk\n%chk=continued.chk\n#p Opt=(ModRedundant,Restart)\n\n"


def test_orca_restart_skill_rejects_swapped_gbw(gaussian, tmp_path):
    from packages.chem_compute_gaussian.tests.test_state_comparison import orca, setup

    setup(tmp_path, orca)
    args = skill_example("chem-orca", "gaussian_compare_electronic_states", case="orca_restart_state")["arguments"]
    args["project_root"] = str(tmp_path)
    (tmp_path / "state0.log").write_text(' |  1> %base "parent"\n' + orca())
    for stem, count in (("wrong", 0), ("parent", 1)):
        (tmp_path / "child.log").write_text(f' |  1> %moinp "{stem}.gbw"\n' + orca(route="SP MOREAD"))
        result = gaussian("compare_electronic_states", **args)
        assert result["comparable_pairs"] == count
        if count:
            assert result["candidates"][0]["restart_filename_matches"]
        else:
            assert "restart_parent_filename_mismatch" in result["candidates"][0]["blockers"]


def test_state_skill_cannot_borrow_stability_from_trailing_text(gaussian, tmp_path):
    from packages.chem_compute_gaussian.tests.test_state_comparison import hydrogen, setup

    setup(tmp_path, hydrogen)
    (tmp_path / "candidate.extxyz").write_text((tmp_path / "h2.xyz").read_text())
    path = tmp_path / "state0.log"
    stable = " The wavefunction is stable under the perturbations considered.\n"
    unstable = " The wavefunction has an internal instability.\n"
    (tmp_path / "state1.log").write_text(hydrogen(3, route="Stable=Opt", energy="-0.8", extra=stable))
    for inside, outside, verdict, blocker in (
        (unstable, stable, False, "wavefunction_unstable"),
        ("", stable, None, "stability_assessment_missing"),
        (stable, unstable, True, None),
    ):
        path.write_text(hydrogen(route="Stable=Opt", extra=inside) + outside)
        result = gaussian("compare_electronic_states", case="ordered_xyz_candidates", project_root=str(tmp_path))
        row, control = result["candidates"]
        assert control["status"] == "verified"
        assert row["source"]["wavefunction_stability"] is verdict
        assert row["source"]["energy_hartree"] == -1.1
        if blocker:
            assert blocker in row["blockers"]
            assert "delta_e_hartree" not in result["pairs"][0]
        else:
            assert result["pairs"][0]["delta_e_hartree"] == pytest.approx(0.3)

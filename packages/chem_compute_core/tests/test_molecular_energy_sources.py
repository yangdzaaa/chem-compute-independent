import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example
from jsonschema import validate


def test_layer_selection_and_incomparable_references():
    reaction_profile = load_mcp_module("servers.reaction_profile")

    def table(*nodes):
        return reaction_profile.reaction_profile_energy_table({"nodes": list(nodes)})

    ordinary = {"last_scf_energy_hartree": -2}
    oniom = {
        **ordinary,
        "family_evidence": {"oniom_extrapolated_energy_hartree": -6, "oniom_layers_complete": True},
    }
    cp = {
        **ordinary,
        "family_evidence": {
            "counterpoise_corrected_energy_hartree": -4,
            "bsse_energy_hartree": 0.1,
        },
    }
    assert table(oniom)["table"][0]["energy_hartree"] == -6
    assert table(cp)["table"][0]["energy_hartree"] == -4
    assert table(cp, ordinary)["status"] == "BLOCK"
    correlated = dict(ordinary, printed_electronic={"correlated_total_hartree": {"MP2": -3}})
    assert table(correlated)["status"] == "BLOCK"
    assert table(dict(correlated, level="MP2"))["table"][0]["energy_hartree"] == -3
    assert table(dict(correlated, level="MP2"), ordinary)["status"] == "BLOCK"
    assert table(cp, oniom)["status"] == "BLOCK"
    assert table({**ordinary, "energy_scope": "qmmm"})["status"] == "BLOCK"
    assert table({**ordinary, "family_evidence": {"oniom_gridpoints": []}})["status"] == "BLOCK"


def test_isotope_rate_tool_is_registered_and_requires_complete_cycles():
    reaction_profile = load_mcp_module("servers.reaction_profile")
    names = {tool.name for tool in reaction_profile.tools()}
    assert "reaction_profile_isotope_rates" in names
    schema = next(tool.input_schema for tool in reaction_profile.tools()
                  if tool.name == "reaction_profile_isotope_rates")
    assert schema["properties"]["rate_model"]["default"] == "classical_eyring"
    assert schema["properties"]["rate_model"]["enum"] == ["classical_eyring", "wigner"]
    for skill in ("chem-gaussian-real-compute-runbook", "chem-orca"):
        validate(
            skill_example(skill, "reaction_profile_isotope_rates", case="irc_isotopes_wigner")[
                "arguments"
            ],
            schema,
        )
    with pytest.raises(ValueError, match="molecular_cycles_report_required"):
        reaction_profile.reaction_profile_isotope_rates(
            {"molecular": {"schema_version": "molecular.reaction.v1"}, "pairs": []}
        )


def test_isotope_rate_wigner_is_explicit_and_bounded(monkeypatch):
    reaction_profile = load_mcp_module("servers.reaction_profile")
    from chem_compute_campaign import molecular_kinetics

    evaluated = []

    def fake_transient(request):
        evaluated.append(request["case_id"])
        return {
            "rates": [{
                "reactant": "reactant", "product": "product", "ts": "ts",
                "forward_barrier_ev": 1.0, "reverse_barrier_ev": 0.8,
                "forward_s_inv": 2.0, "reverse_s_inv": 3.0,
            }]
        }

    monkeypatch.setattr(molecular_kinetics, "molecular_transient", fake_transient)

    def run(frequency):
        def conformer(species, masses, *, imaginary=None):
            row = {
                "species": species, "isotope_masses_amu": masses, "degeneracy": 1,
                "state": [0, 2],
            }
            if imaginary is not None:
                row["imaginary_cm1"] = [imaginary]
                row.update(
                    frequencies_cm1=[imaginary, 200],
                    expected_mode_count=2,
                    imaginary_modes=[{"mode_index": 0, "frequency_cm1": imaginary}],
                    g_hartree=-2.0, sha256="a" * 64, segment_index=0,
                )
                row["irc"] = {
                    "atomnos": [6],
                    "records": {
                        "reactant": {"bonds": [[0, 0]], "stereo_sign": 1},
                        "product": {"bonds": [[0, 0]], "stereo_sign": 1},
                    },
                }
            return row

        def case(case_id, mass):
            return {
                "id": case_id, "status": "complete", "engine": "gaussian",
                "conditions": {"temperature_k": 298.15},
                "reactions": [{
                    "ts": "ts", "reactants": ["reactant"], "products": ["product"],
                }],
                "conformers": [
                    conformer("reactant", [12.0, mass]),
                    conformer("product", [12.0, mass]),
                    conformer("ts", [12.0, mass], imaginary=frequency),
                ],
            }

        return {
            "schema_version": "molecular.cycles.v1", "analysis_id": "wigner-test",
            "runs": [case("light", 1.008), case("heavy", 2.014)],
        }

    classical = reaction_profile.reaction_profile_isotope_rates({
        "molecular": run(-100.0),
        "pairs": [{"numerator": "light", "denominator": "heavy"}],
    })
    assert classical["status"] == "ok"
    assert classical["rate_model"] == "classical_eyring"

    wigner = reaction_profile.reaction_profile_isotope_rates({
        "molecular": run(-100.0), "rate_model": "wigner",
        "pairs": [{"numerator": "light", "denominator": "heavy"}],
    })
    assert wigner["status"] == "ok"
    assert wigner["rate_model"] == "wigner"
    compared = wigner["comparisons"][0]
    assert compared["rates"][0]["forward"]["rate_ratio"] == pytest.approx(1.0)
    assert compared["rates"][0]["forward"]["numerator_s_inv"] > 2.0
    assert compared["rates"][0]["forward"]["numerator_s_inv"] == pytest.approx(
        2.0 * compared["rates"][0]["forward_wigner_factor"]
    )
    assert compared["rates"][0]["wigner"]["numerator_imaginary_cm1"] == 100.0

    evaluated.clear()
    blocked = reaction_profile.reaction_profile_isotope_rates({
        "molecular": run(-500.0), "rate_model": "wigner",
        "pairs": [{"numerator": "light", "denominator": "heavy"}] * 2,
    })
    assert blocked["status"] == "BLOCK"
    assert blocked["comparisons"][0]["reason"] == (
        "wigner_dimensionless_frequency_outside_low_order_boundary"
    )
    assert blocked["comparisons"][1] == blocked["comparisons"][0]
    assert evaluated == ["light"]

    report = run(-100.0)
    report["runs"][0]["conformers"][-1]["imaginary_cm1"] = [-150.0]
    wrong_mode = reaction_profile.reaction_profile_isotope_rates({
        "molecular": report, "rate_model": "wigner",
        "pairs": [{"numerator": "light", "denominator": "heavy"}],
    })
    assert wrong_mode["comparisons"][0]["reason"] == "wigner_ts_frequency_evidence_mismatch"

    report = run(-100.0)
    rounded_case = report["runs"][1]
    rounded_case["id"] = "rounded"
    for row in rounded_case["conformers"]:
        row["isotope_masses_amu"][-1] = 1.007825
    rounded = reaction_profile.reaction_profile_isotope_rates({
        "molecular": report,
        "pairs": [{"numerator": "light", "denominator": "rounded"}],
    })
    assert rounded["comparisons"][0]["reason"] == "distinct_isotope_inventories_required"


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_wigner_irc_ensemble_skill_through_stdio(tmp_path, engine):
    import math
    from copy import deepcopy

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Boltzmann, Planck, R, c, physical_constants

    project = tmp_path / "project"
    project.mkdir()
    template = batch(project, engine)["parameters"]
    template.update(environment="Water", solvation_model="CPCM", qh_cutoff_cm1=250, rrho_confirmed=True)
    solvent = " CPCM(Water)" if engine == "orca" else " SCRF=(CPCM,Solvent=Water)"
    originals = {path.stem: path.read_text().replace("def2-SVP\n", f"def2-SVP{solvent}\n")
                 for path in project.glob("*.out")}
    temperature = 298.15
    eh = physical_constants["Hartree energy"][0]

    def case(name, mass, freqs, gap, t=temperature):
        parameters = deepcopy(template)
        parameters["temperature_k"] = t
        if engine == "orca":
            masses = (" NO LB ZA FRAG MASS X Y Z\n 0 C 6.0000 0 12.000 0 0 0\n"
                      f" 1 O 8.0000 0 15.995 0 0 0\n 2 H 1.0000 0 {mass} 0 0 0\n\n")
        else:
            masses = f" AtmWgt= 12.000 15.995 {mass}\n"

        def write(role, *, satellite=False):
            text = originals[role].replace("298.15", f"{t:.2f}")
            if role == "ts":
                text = text.replace("-100", str(-freqs[satellite]))
                value = -112.44 + gap if satellite else -112.44
                text = text.replace("-112.44", f"{value:.8f}")
            if satellite:
                text = text.replace("1.4 0 0", "1.42 0 0")
            path = project / f"{name}-{role}{'-2' if satellite else ''}.out"
            path.write_text(masses + text)
            return path.name

        paths = {role: write(role) for role in originals}
        for species in parameters["species"].values():
            species["isotope_masses_amu"] = [12.0, 15.995, mass]
            for conf in species["conformers"]:
                conf["path"] = paths[conf["path"].removesuffix(".out")]
        saddles = parameters["species"]["ts"]["conformers"]
        extra = deepcopy(saddles[0])
        extra.update(path=write("ts", satellite=True), degeneracy=3)
        for item in (saddles[0], extra):
            for role, source in item["irc"]["sources"].items():
                source["path"] = write(role, satellite=True) if item is extra and role in (
                    "forward", "reverse",
                ) else paths[role]
        saddles.append(extra)
        return dict(id=name, engine=engine, parameters=parameters)

    cases = [
        case("light", 1.008, (100, 300), .001),
        case("heavy", 2.014, (75, 200), .002),
        case("light-hot", 1.008, (100, 300), .001, t=345),
        case("heavy-hot", 2.014, (75, 200), .002, t=345),
    ]
    isotope_tool, analysis_tool = "reaction_profile_isotope_rates", "visualization_molecular_analysis"
    skill = "chem-orca" if engine == "orca" else "chem-gaussian-real-compute-runbook"
    isotope = skill_example(skill, isotope_tool, case="irc_isotopes_wigner")
    analyze = dict(server="visualization", tool=analysis_tool, arguments={
        "project_root": str(project), "operation": "reaction_free_energies",
        "parameters": {"cases": cases, "workers": 2},
    })
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        domains = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert {"visualization", "reaction-profile"} <= set(domains["servers"])
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "selections": {"visualization": [analysis_tool], "reaction-profile": [isotope_tool]},
            "detail": "full",
        }, 3)
        schemas = {row["name"]: row["inputSchema"] for row in catalog["tools"]}

        def call(request, i):
            validate(request["arguments"], schemas[request["tool"]])
            envelope = call_mcp_tool(process, "chem_compute_call_tool", request, i)
            assert envelope["call_status"] == "ok", envelope
            return envelope["result"]

        panel = call(analyze, 4)["result"]
        assert [run["status"] for run in panel["runs"]] == ["complete"] * 4, panel["runs"]
        isotope["arguments"]["molecular"] = panel
        isotope["arguments"]["pairs"].append(dict(numerator="light-hot", denominator="heavy-hot"))
        corrected = call(isotope, 5)
        assert corrected["status"] == "ok", corrected
        classical = deepcopy(isotope)
        classical["arguments"]["rate_model"] = "classical_eyring"
        baseline = call(classical, 6)
        for i, t in enumerate((temperature, 345)):
            channel, = corrected["comparisons"][i]["rates"]
            reference, = baseline["comparisons"][i]["rates"]
            found = channel["wigner"]
            for prefix, gap, frequencies in (
                ("numerator", .001, (100, 300)), ("denominator", .002, (75, 200)),
            ):
                second = 3 * math.exp(-gap * eh / (Boltzmann * t))
                factors = [1 + (Planck * c * 100 * f / (Boltzmann * t))**2 / 24 for f in frequencies]
                expected = (factors[0] + second * factors[1]) / (1 + second)
                assert found[f"{prefix}_factor"] == pytest.approx(expected)
                assert found[f"{prefix}_members"][1]["weight"] == pytest.approx(second / (1 + second))
                assert found[f"{prefix}_members"][1]["mode_index"] == 0
                assert all(len(member["sha256"]) == 64 for member in found[f"{prefix}_members"])
                reverse = channel["reverse"][f"{prefix}_s_inv"]
                case_index = 2 * i + int(prefix == "denominator")
                delta = panel["runs"][case_index]["reactions"][0]["delta_g_kj_mol"]
                assert channel["forward"][f"{prefix}_s_inv"] / reverse == pytest.approx(
                    math.exp(-1000 * delta / (R * t))
                )
            for direction in ("forward", "reverse"):
                assert channel[direction]["rate_ratio"] == pytest.approx(
                    reference[direction]["rate_ratio"] * found["numerator_factor"] / found["denominator_factor"]
                )

        bad = deepcopy(isotope)
        bad["arguments"]["wigner_max_imaginary_cm1"] = 250
        bound = call(bad, 7)
        assert bound["comparisons"][0]["reason"] == "wigner_imaginary_frequency_outside_low_order_boundary"
        bad = deepcopy(isotope)
        member = bad["arguments"]["molecular"]["runs"][0]["conformers"][-1]
        member["irc_mode_alignment"] = {"frequency_cm1": -999}
        assert call(bad, 8)["comparisons"][0]["reason"] == "wigner_ts_frequency_evidence_mismatch"

        bad = deepcopy(isotope)
        member = bad["arguments"]["molecular"]["runs"][0]["conformers"][0]
        member["quasi_rrho_printed"] = True
        assert call(bad, 13)["comparisons"][0]["reason"] == (
            "isotope_cases_require_same_conformer_states_and_energy_models"
        )

        saddles = cases[0]["parameters"]["species"]["ts"]["conformers"]
        paths = saddles[1]["irc"]["sources"]
        duplicated = deepcopy(paths)
        for direction in ("forward", "reverse"):
            paths[direction] = deepcopy(saddles[0]["irc"]["sources"][direction])
        copied = call(analyze, 14)["result"]
        assert copied["runs"][0]["status"] == "complete"
        isotope["arguments"]["molecular"] = copied
        assert call(isotope, 15)["comparisons"][0]["reason"] == (
            "wigner_requires_independent_irc_for_each_ts_conformer"
        )
        paths.update(duplicated)
        endpoint = paths.pop("reactant")
        missing = call(analyze, 16)["result"]
        assert missing["runs"][0]["conformers"][-1]["irc"]["missing_roles"] == ["reactant"]
        paths["reactant"] = endpoint

        damaged = project / paths["reverse"]["path"]
        original = damaged.read_text()
        damaged.write_text(original.rsplit("\n", 2)[0] + "\n")
        partial = call(analyze, 9)["result"]
        isotope["arguments"]["molecular"] = partial
        failed = call(isotope, 10)
        assert failed["status"] == "partial"
        assert failed["comparisons"][0]["reason"] == "complete_isotope_case_required"
        assert failed["comparisons"][1] == corrected["comparisons"][1]
        damaged.write_text(original)
        rebuilt = call(analyze, 11)["result"]
        assert rebuilt["analysis_id"] == panel["analysis_id"]
        assert rebuilt["reused_sources"] == rebuilt["parsed_sources"]
        isotope["arguments"]["molecular"] = rebuilt
        assert call(isotope, 12) == corrected
        assert channel["harmonic_zpe"]["reason"] == "single_conformer_per_state_required"

        # Only change one real reactant mode in the heavy fixture. TS imaginary
        # modes differ but must not contribute to either harmonic half-sum.
        single = deepcopy(analyze)
        first, second = single["arguments"]["parameters"]["cases"][:2]
        single["arguments"]["parameters"]["cases"] = [first, second]
        for spec in (first, second):
            for state in spec["parameters"]["species"].values():
                state["conformers"] = state["conformers"][:1]
        heavy = project / "heavy-reactant.out"
        heavy.write_text(heavy.read_text().replace(" 400", " 320"))
        one = deepcopy(classical)
        one["arguments"]["molecular"] = call(single, 17)["result"]
        one["arguments"]["pairs"] = [dict(numerator="light", denominator="heavy")]
        result = call(one, 18)["comparisons"][0]["rates"][0]
        zpe = result["harmonic_zpe"]
        assert zpe["denominator"]["states"]["ts"]["excluded_imaginary_cm1"] == [-75]
        assert zpe["denominator_minus_numerator_kj_mol"] == pytest.approx(
            dict(forward=0.5 * Planck * c * 100 * 80 * R / Boltzmann / 1000, reverse=0)
        )
        member = one["arguments"]["molecular"]["runs"][1]["conformers"][0]
        member["frequencies_cm1"].pop()
        assert call(one, 19)["comparisons"][0]["reason"] == "invalid_molecular_spectrum"
        member["frequencies_cm1"].append(320.0)
        del member["expected_mode_count"]  # legacy G evidence, no independent mode count
        incomplete = call(one, 20)["comparisons"][0]["rates"][0]
        assert incomplete["harmonic_zpe"]["status"] == "unavailable"
        assert incomplete["forward"] == result["forward"]
    finally:
        process.terminate()
        process.wait(timeout=10)

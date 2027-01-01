"""Run a project-local, self-contained surface mechanism through the public MCP."""

import csv
import json
from copy import deepcopy
from hashlib import sha256
from itertools import count
from pathlib import Path

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

TOOL = "chem_compute_campaign_plan_followups"


def test_project_mechanism_matches_public_cantera_and_requires_local_data(tmp_path):
    ct = pytest.importorskip("cantera")
    source = Path(ct.__file__).parent / "data" / "methane_pox_on_pt.yaml"
    raw = source.read_bytes().replace(b"Pt_surf", b"project_pt")
    project = tmp_path / "project"
    mechanism = project / "mechanisms" / "reaction.yaml"
    mechanism.parent.mkdir(parents=True)
    mechanism.write_bytes(raw)
    path = mechanism.relative_to(project).as_posix()
    reference = dict(path=path, sha256=sha256(raw).hexdigest())
    example = skill_example("chem-reaction-kinetics", TOOL, case="cantera-project-surface")
    surface = example["task"]["handoff"]["cantera_surface"]
    surface.update(mechanism=reference, surface_phase="project_pt")
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(3)

        def call(handoff=None, *, error=None):
            task = dict(task_id="project", task_family="microkinetics", gate_status="PASS",
                        handoff=handoff or dict(cantera_surface=surface))
            response = call_mcp_tool(server, TOOL, dict(task=task), next(ids))
            if error:
                assert response["status"] == "BLOCK" and not response["required_followups"], response
                assert error in str(response["caveats"]), response["caveats"]
                return
            assert response["status"] == "ok", response["caveats"]
            return response["required_followups"][0]

        schema = call(dict(cantera_schema="surface"))
        assert set(schema["$defs"]["ProjectMechanism"]["required"]) == {"path", "sha256"}
        result = call()
        provenance = result["provenance"]
        assert provenance["mechanism_file_sha256"] == {path: reference["sha256"]}
        assert provenance["scientific_qualification"] == "not_assessed"
        assert result["mechanism"] == path
        # Independent raw-file Cantera calculation on the trusted public fixture.
        for row in result["temperature_comparison"]["conditions"]:
            native = ct.Interface(str(mechanism), "project_pt")
            gas = native.adjacent["gas"]
            gas.TPX = row["temperature_k"], surface["pressure_pa"], surface["gas_mole_fractions"]
            native.TP = row["temperature_k"], surface["pressure_pa"]
            native.coverages = surface["surface_coverages"]
            native.advance_coverages(surface["time_s"], max_steps=20000)
            assert result["reaction_equations"] == native.reaction_equations()
            assert row["coverage"] == pytest.approx(dict(zip(native.species_names, native.coverages, strict=True)))
            rates = native.get_net_production_rates(gas)
            for name in ("CO", "CO2"):
                assert row["gas_species_net_production"][name] == pytest.approx(rates[gas.species_index(name)])

        for bad in ("../reaction.yaml", str(mechanism)):
            reference["path"] = bad
            call(error="project_relative_path_required")
        link = project / "linked.yaml"
        link.symlink_to(mechanism)
        reference["path"] = link.name
        call(error="project_file_open_failed")
        reference["path"] = path
        mechanism.write_bytes(raw + b"\n")
        call(error="mechanism_sha256_mismatch")
        # Replot the old receipt, not the changed project file. Displaying
        # CO alone must not renormalize it to 100% or imply CH4 conversion.
        request = dict(cantera_rate_plot=dict(prediction=result, metric="selectivity", species=["CO"]))
        plot = call(request)
        assert plot["solver_invocations"] == 0 and plot["denominator_species"] == ["CO", "CO2"]
        assert plot["conversion_unavailable"] == "fixed_reservoirs_without_inlet_and_outlet_flows"
        series, = plot["document"]["datasets"]
        assert series["y_unit"] == "fraction"
        for point, row in zip(series["points"], result["temperature_comparison"]["conditions"], strict=True):
            rates = row["gas_species_net_production"]
            assert point["y"] == pytest.approx(rates["CO"] / (rates["CO"] + rates["CO2"]))
            audit = series["source"]["point_sources"][point["point_id"]]
            assert audit["element_balance_error"] == row["element_balance_error"]
            assert audit["listed_net_rate_sum"] == pytest.approx(sum(rates.values()))
        # The graph and its table retain the observation time and full denominator
        # even though only CO is displayed and the project mechanism has changed.
        def export(stem, **options):
            args = dict(project_root=str(project), path=stem + ".plot.json", **options)
            return call_mcp_tool(server, "chem_compute_call_tool", dict(
                server="visualization", tool="visualization_scientific_plot", arguments=args,
            ), next(ids))["result"]

        document = plot["document"]
        assert f"Transient at {surface['time_s']:g} s" in document["title"] and "Feed" in document["title"]
        saved = export("shares", operation="save", document=document)
        table = export("shares", operation="export", output_stem="shares", format="csv")
        assert table["source_revision"] == saved["sha256"] and table["figure_identity"] == plot["figure_identity"]
        with (project / "shares.csv").open(newline="") as stream:
            for record, point in zip(csv.DictReader(stream), series["points"], strict=True):
                assert float(record["observation_time_s"]) == surface["time_s"]
                assert record["surface_evidence"] == "each_evaluated_row"
                assert record["surface_source_sha256"] == result["temperature_comparison"]["conditions"][0]["surface_source_sha256"]
                assert record["rate_units"] == "kmol_m^-2_s^-1" and record["plotted_unit"] == "fraction"
                assert json.loads(record["denominator_species"]) == ["CO", "CO2"]
                assert float(record["plotted_value"]) == point["y"]
                assert float(record["raw_rate"]) / float(record["listed_net_rate_sum"]) == pytest.approx(point["y"])
                assert json.loads(record["feed_mole_fractions"]) == pytest.approx(surface["gas_mole_fractions"])
        context = series["source"]["analysis_input_identity"]["isotherms"]
        context["transient_horizon_s"] *= 10
        export("changed", operation="save", document=document)
        invalid = export("changed", operation="export", output_stem="changed", format="csv")
        assert invalid["status"] == "blocked" and not (project / "changed.csv").exists()
        result["temperature_comparison"]["conditions"][0]["selectivity"]["CO"] = 1
        call(request, error="inconsistent_cantera_recorded_selectivity")
        result["temperature_comparison"]["conditions"][0]["selectivity"]["CO"] = series["points"][0]["y"]
        for data, reason in (
            (raw + b"\nextensions: []\n", "unsupported_or_external"),
            (raw + b"\ndescription: duplicate\n", "invalid_single_yaml"),
            (b"--- !!str ignored", "tags_and_anchors"),
            (b"phases: &p []\nspecies: *p", "tags_and_anchors"),
            (raw.replace(b"adjacent-phases: [gas]", b"adjacent-phases: [other.yaml/gas]"), "local_surface"),
            (raw.replace(b"reactions: declared-species", b"reactions: [other.yaml/reactions]"), "local_surface"),
            (raw.replace(b"elements: [O, H, C, N, Ar]", b"elements: [{other.yaml/elements: all}]"),
             "explicit_local_names"),
        ):
            mechanism.write_bytes(data)
            reference["sha256"] = sha256(data).hexdigest()
            call(error=reason)
        mechanism.write_bytes(raw)
        reference["sha256"] = sha256(raw).hexdigest()
        assert call() == result
        # Two valid alternatives at matching T, P, time and feed are still not
        # interchangeable rows of the original fixed-surface comparison.
        covered = call(dict(cantera_surface=dict(surface, surface_coverages={"PT(S)": .5, "H(S)": .5})))
        revised = raw + b"\n# new project revision\n"
        mechanism.write_bytes(revised)
        reference["sha256"] = sha256(revised).hexdigest()
        for alternative in (covered, call()):
            other = call(dict(cantera_rate_plot=dict(prediction=alternative, metric="selectivity")))
            assert other["solver_invocations"] == 0 and other["document"]["title"] != document["title"]
            mixed = deepcopy(result)
            mixed["temperature_comparison"]["conditions"][1] = alternative["temperature_comparison"]["conditions"][1]
            call(dict(cantera_rate_plot=dict(prediction=mixed)), error="inconsistent_cantera_mechanism_or_initial_coverages")

        old = deepcopy(result)
        for row in old["temperature_comparison"]["conditions"]:
            del row["surface_source_sha256"]
        legacy = call(dict(cantera_rate_plot=dict(prediction=old)))
        assert legacy["solver_invocations"] == 0
        source = legacy["document"]["datasets"][0]["source"]
        assert source["analysis_input_identity"]["isotherms"]["surface_evidence"] == "prediction_only"


def test_carbon_share_reads_mechanism_counts_not_species_names(tmp_path):
    pytest.importorskip("cantera")
    # Synthetic propane cracking with opaque gas names and an unchanged vacant site.
    project = tmp_path / "project"
    project.mkdir()
    mechanism = project / "split.yaml"
    formulas = dict(A=dict(C=3, H=8), B=dict(C=1, H=4), D=dict(C=2, H=4), X=dict(Pt=1))
    doc = dict(
        phases=[dict(name="gas", thermo="ideal-gas", elements=["C", "H"], species=["A", "B", "D"]),
                dict(name="site", thermo="ideal-surface", kinetics="surface", elements=["Pt"], species=["X"],
                     **{"site-density": 2.7e-8, "adjacent-phases": ["gas"]})],
        species=[dict(name=k, composition=v, thermo={"model": "constant-cp", "cp0": 30000.})
                 for k, v in formulas.items()],
        reactions=[{"equation": "A + X => B + D + X", "rate-constant": dict(A=1e6, b=0., Ea=1e7)}],
    )
    mechanism.write_text(json.dumps(doc))
    cfg = dict(mechanism=dict(path=mechanism.name, sha256=sha256(mechanism.read_bytes()).hexdigest()),
               gas_phase="gas", surface_phase="site", temperature_k=800, additional_temperatures_k=[1000],
               pressure_pa=101325, gas_mole_fractions={"A": 1}, surface_coverages={"X": 1},
               time_s=1e-4, selectivity_products=["B", "D"])
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(2)

        def call(**handoff):
            task = dict(task_id="split", task_family="microkinetics", gate_status="PASS", handoff=handoff)
            return call_mcp_tool(server, TOOL, dict(task=task), next(ids))

        result, = call(cantera_surface=cfg)["required_followups"]
        mechanism.unlink()
        assert result["product_carbon_atoms"] == {"B": 1, "D": 2}
        request = dict(prediction=result, metric="carbon_share", species=["B"])
        plot, = call(cantera_rate_plot=request)["required_followups"]
        assert plot["solver_invocations"] == 0 and plot["denominator_species"] == ["B", "D"]
        series, = plot["document"]["datasets"]
        for point, row in zip(series["points"], result["temperature_comparison"]["conditions"], strict=True):
            assert row["selectivity"] == {"B": .5, "D": .5} and point["y"] == pytest.approx(1/3)
            assert abs(row["element_balance_error"]["C"]) < 1e-16
        result["product_carbon_atoms"].update(B=2, D=1)
        assert "inconsistent_cantera_product_carbon_atoms" in call(cantera_rate_plot=request)["caveats"]
        del result["product_carbon_atoms"]
        assert "cantera_carbon_share_requires_recorded_product_carbon_atoms" in call(cantera_rate_plot=request)["caveats"]
        request.update(metric="selectivity")
        assert call(cantera_rate_plot=request)["status"] == "ok"

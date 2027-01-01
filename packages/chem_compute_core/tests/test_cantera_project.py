"""Run a project-local, self-contained surface mechanism through the public MCP."""

from hashlib import sha256
from itertools import count
from pathlib import Path

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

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
    surface = dict(
        mechanism=reference, gas_phase="gas", surface_phase="project_pt",
        temperature_k=950, additional_temperatures_k=[1000], pressure_pa=101325,
        gas_mole_fractions=dict(CH4=0.2, O2=0.1, AR=0.7), surface_coverages={"PT(S)": 1},
        time_s=1e-5, expected_site_density_mol_cm2=2.72e-9, selectivity_products=["CO", "CO2"],
    )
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

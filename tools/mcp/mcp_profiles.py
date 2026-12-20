"""Internal MCP domains and discovery contracts."""

from __future__ import annotations

# Explicit local-only operations. Never infer read-only behavior from the name
# or trust a caller-provided hint. Each item still uses the ordinary dispatcher.
LOCAL_BATCH_TOOLS = {
    "spectroscopy": ("spectroscopy_broaden_ir",),
    "ml-train": ("ml_train_evaluate_predictions",),
    "vasp": (
        "vasp_kpoints_plan",
        "vasp_validate_input_set",
        "vasp_potcar_verify_order",
        "vasp_parse_outcar_summary",
        "vasp_parse_oszicar",
        "vasp_parse_vasprun",
    ),
    "gaussian": (
        "gaussian_parse_log_summary",
        "gaussian_parse_scan",
        "gaussian_audit_input",
        "gaussian_audit_basis_ecp",
        "gaussian_audit_charge_multiplicity",
        "gaussian_audit_route",
        "gaussian_audit_modredundant",
    ),
    "structure": (
        "structure_check_clashes",
        "structure_check_connectivity",
        "structure_check_bond_lengths",
    ),
    "md-analysis": (
        "md_analysis_energy_table",
        "md_analysis_rdf_from_distances",
        "md_analysis_diffusion_from_msd",
    ),
}

# These parsers can explicitly persist a live cursor. Keep that option on
# individual calls while allowing ordinary parse and in-memory observation batches.
LOCAL_CURSOR_TOOLS = frozenset({"vasp_parse_oszicar", "vasp_parse_outcar_summary"})


def local_read_arguments(tool, arguments, *, allow_cursor=False):
    if (
        arguments.get("backend", "local") != "local"
        or arguments.get("execute")
        or {"target", "remote_root", "execution_binding", "decision_context"}.intersection(arguments)
    ):
        return False
    if (
        not allow_cursor and tool in LOCAL_CURSOR_TOOLS
        and arguments.get("incremental") and arguments.get("persistent_cursor")
    ):
        return False
    if tool == "ml_train_evaluate_predictions":
        request = arguments.get("request")
        return isinstance(request, dict) and request.get("operation") == "feature_explanation_v1"
    return True


# Cache only deterministic handlers with inline inputs. Values name the
# optional numerical packages used by each handler.
PURE_LOCAL_READS = {
    ("spectroscopy", "spectroscopy_broaden_ir"): (),
    ("vasp", "vasp_kpoints_plan"): (),
    ("md-analysis", "md_analysis_diffusion_from_msd"): ("numpy", "scipy"),
}

SERVER_CHOICES = [
    "compute",
    "design-kb",
    "legacy-reuse",
    "local-runtime",
    "wsl-runtime",
    "remote-cluster",
    "remote-transfer",
    "vaspkit-vtst",
    "authorization",
    "repair-verify",
    "vasp",
    "structure",
    "defect",
    "electronic-post",
    "visualization",
    "gaussian",
    "md-engine",
    "md-analysis",
    "ml-data",
    "mlip",
    "literature-source",
    "codex-ops",
    "services",
    "ml-train",
    "knowledge-claim",
    "report-render",
    "notebook-experiment",
    "qc-workflow",
    "reaction-profile",
    "spectroscopy",
    "method-advisor",
]


SERVER_MODULES = {
    "authorization": "authorization",
    "repair-verify": "repair_verify",
    "vasp": "vasp",
    "structure": "structure",
    "defect": "defect",
    "electronic-post": "electronic_post",
    "visualization": "visualization",
    "gaussian": "gaussian",
    "md-engine": "md_engine",
    "md-analysis": "md_analysis",
    "ml-data": "ml_data",
    "mlip": "mlip",
    "literature-source": "literature_source",
    "codex-ops": "codex_ops",
    "services": "services",
    "ml-train": "ml_train",
    "knowledge-claim": "knowledge_claim",
    "report-render": "report_render",
    "notebook-experiment": "notebook_experiment",
    "qc-workflow": "qc_workflow",
    "reaction-profile": "reaction_profile",
    "spectroscopy": "spectroscopy",
    "method-advisor": "method_advisor",
}


MCP_PROTOCOL_VERSION = "0.1.0"


REGISTERED_RECIPE_IDS = (
    "vasp.collect-analyze.v1",
    "vasp.structure-screening.v1",
    "vasp.adsorbate-structure-screening.v1",
    "vasp.candidate-lifecycle.v1",
    "vasp.neb-lifecycle.v1",
    "gaussian.lifecycle.v1",
    "md.gromacs-lifecycle.v1",
    "ml.random-forest-compute.v1",
    "vasp.phonon-lifecycle.v1",
    "vasp.elastic-lifecycle.v1",
    "vasp.defect-lifecycle.v1",
    "vasp.convergence-lifecycle.v1",
    "vasp.adsorption-screening-lifecycle.v1",
)


_REQUEST_CONTEXT_BINDING_TOOLS = frozenset(
    {
        "chem_compute_project_submit",
        "chem_compute_background_monitor",
        "chem_compute_real_run_submit",
        "chem_compute_project_batch",
        "chem_compute_project_advance",
    }
)


_DIRECT_SLURM_SUBMIT_TOOLS = frozenset(
    {
        "remote_submit_gaussian_slurm",
        "remote_submit_canonical_gaussian_task",
        "gaussian_remote_slurm_smoke",
        "remote_submit_gaussian_batch_from_manifest",
        "gaussian_submit_ready_task",
        "gaussian_submit_ready_batch",
        "gaussian_prepare_and_submit_missing_tasks",
        "submit_canonical_vasp_task",
        "remote_submit_canonical_vasp_task",
        "md_engine_gromacs_run",
    }
)


MCP_DISCOVERY_DETAILS = ("summary", "full", "index", "input", "contract")


MCP_DISCOVERY_SUMMARY_MAX_ENUM_VALUES = 12


MCP_DISCOVERY_SUMMARY_MAX_PROPERTIES = 64


MCP_DISCOVERY_STAGE_TOOLS = {
    "modeling": frozenset(
        {
            "chem_compute_project_structure_screen",
            "structure_build_bulk_with_ase",
            "structure_build_slab",
            "structure_build_interface",
            "structure_build_adsorption_sites",
            "structure_build_surface_adsorbate",
            "vasp_modeling_slab_candidates",
            "vasp_modeling_adsorption_sites",
            "vasp_modeling_adsorbate_candidates",
            "vasp_modeling_preoptimize_candidates",
            "vasp_modeling_structure_screen_preview",
            "vasp_modeling_supercell",
        }
    ),
    "prepare": frozenset(
        {
            "vasp_input_render",
            "vasp_input_restore",
            "vasp_input_publish",
            "chem_compute_project_prepare",
            "chem_compute_project_advance",
            "chem_compute_project_recover",
            "chem_compute_text_input_hygiene",
            "structure_review_vasp",
            "structure_scientific_preflight_by_task_family",
            "vasp_input_bundle_compile",
            "vasp_kpoints_plan",
            "electronic_prepare_followup",
            "vasp_validate_input_set",
            "vasp_task_family_check",
            "vasp_compute_task_audit",
            "vasp_task_readiness_audit",
            "preflight_vasp_submission_strategy",
            "prepare_vasp_restart",
            "remote_cluster_profile",
            "remote_node_status",
            "remote_stage_vasp_input_bundle",
            "remote_jobsub",
            "remote_stage_gaussian_bundle",
            "gaussian_render_input",
            "gaussian_audit_input",
            "gaussian_audit_modredundant",
            "md_system_preflight",
            "md_engine_gromacs_run",
            "mlip_runtime_profile",
            "mlip_select_model_weight",
            "mlip_prepare_batch_manifest",
            "ml_train_prepare_training_manifest",
            "ml_train_prepare_vasp_candidate",
            "ml_train_prepare_inputs",
        }
    ),
    "submit": frozenset(
        {
            "chem_compute_project_submit",
            "chem_compute_project_reconcile",
            "remote_jobsub",
            "remote_submit_canonical_vasp_task",
            "submit_canonical_vasp_task",
            "issue_vasp_neb_continuation_submission",
            "remote_submit_gaussian_slurm",
            "remote_submit_canonical_gaussian_task",
            "gaussian_submit_ready_task",
            "md_engine_gromacs_run",
            "ml_train_submit_vasp_state",
            "mlip_submit_batch",
        }
    ),
    "monitor": frozenset(
        {
            "chem_compute_project_monitor",
            "chem_compute_project_status",
            "chem_compute_project_tasks",
            "chem_compute_background_monitor",
            "chem_compute_project_adopt",
            "chem_compute_project_recover",
            "chem_compute_project_reconcile",
            "chem_compute_project_cancel",
            "chem_compute_project_adjust_queue",
            "remote_slurm_queue",
            "remote_job_detail",
            "chem_compute_project_workflow",
            "chem_compute_research_list_plans",
            "mlip_batch_status",
            "remote_vasp_progress",
            "remote_vasp_monitor_snapshot",
            "monitor_vasp_campaign_readonly",
            "remote_gaussian_status",
            "remote_gaussian_progress",
            "md_engine_gromacs_run",
            "ml_train_inspect_metrics",
        }
    ),
    "collect": frozenset(
        {
            "chem_compute_project_collect",
            "remote_collect_vasp_artifacts",
            "remote_collect_gaussian_outputs",
            "transfer_collect_task_artifacts_with_hash",
            "md_engine_gromacs_run",
            "mlip_collect_batch_results",
            "ml_train_prepare_published_state_collection",
            "ml_train_prepare_materialized_state_collection",
        }
    ),
    "analyze": frozenset(
        {
            "chem_compute_project_analyze",
            "chem_compute_project_vasp_assess",
            "vasp_parse_oszicar",
            "vasp_parse_outcar_summary",
            "vasp_parse_vasprun",
            "vasp_acceptance_by_family",
            "vasp_diagnose_convergence",
            "vasp_postprocess_route",
            "gaussian_parse_with_cclib",
            "gaussian_parse_log_summary",
            "gaussian_gate_minimum",
            "gaussian_parse_fchk_with_cclib",
            "gaussian_parse_freq",
            "gaussian_parse_opt_freq",
            "gaussian_parse_sp",
            "gaussian_parse_irc",
            "gaussian_parse_counterpoise",
            "gaussian_gate_thermochemistry",
            "gaussian_gate_transition_state",
            "gaussian_gate_single_point",
            "gaussian_gate_irc",
            "gaussian_gate_counterpoise",
            "sumo_band_dos_render",
            "md_engine_gromacs_run",
            "md_analysis_energy_table",
            "md_analysis_rdf_from_distances",
            "md_analysis_diffusion_from_msd",
            "md_analysis_aimd",
            "md_analysis_bias",
            "md_analysis_interface",
            "ml_train_evaluate_predictions",
            "ml_train_validate_ranking",
            "mlp_read_receipt",
            "mlip_compare_model_agreement",
            "mlip_collect_batch_results",
            "reaction_profile_energy_table",
            "reaction_profile_isotope_rates",
            "reaction_profile_from_gaussian_gates",
            "reaction_profile_missing_nodes",
            "reaction_profile_plot_data",
            "spectroscopy_broaden_ir",
            "spectroscopy_compare_experiment",
            "spectroscopy_parse_gaussian_freq",
            "vasp_real_adsorption_qualify",
            "visualization_scientific_plot",
            "visualization_molecular_analysis",
        }
    ),
}


PROJECT_FACADE_CONTRACT_VERSION = "chem.mcp.project-facade.v1"

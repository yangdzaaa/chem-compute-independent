"""ToolSpec declarations for existing project task actions."""
from __future__ import annotations

from typing import Any

from chem_compute_core.runtime_support import ToolSpec, object_schema

from chem_compute_ops import project_task_store as _store
from chem_compute_ops.project_task_actions import project_task_actions


def project_task_tools(executor: Any, *, facade: Any=None) -> Any:
    handlers = project_task_actions(executor)
    common = {
        **{key: {"type": "string", "minLength": 1, "maxLength": 128}
           for key in ("objective_ref", "research_question_ref", "branch_ref")},
        "project_root": {"type": "string", "description": "Exact local root for this task's project and task history; pass it explicitly when working across multiple projects."},
        "task_id": {"type": "string"},
        "execute": {"type": "boolean"},
        "job_id": {"type": "string"},
        "project_lease_path": {"type": "string"},
        "lease_id": {"type": "string"},
        "engine": {"type": "string"},
        "backend": {"type": "string"},
        "target": {"type": "string"},
        "remote_root": {"type": "string", "description": "Exact absolute authorized root on the selected remote target; the MCP does not infer cluster paths."},
        "remote_workdir": {"type": "string", "description": "Exact task directory on the selected target, contained by remote_root."},
    }
    return [
        *_store.task_integrations().engine_tools(executor, facade=facade),
        ToolSpec(
            "chem_compute_project_monitor",
            "Observe one non-VASP task or batch project tasks by ordered task_ids. A batch reads saved snapshots by default and refreshes local tasks with execute=true. Use aimd_run_id for a local CP2K or QE receipt or openmm_seeds for local OpenMM segments under this project's evidence directory.",
            {**object_schema(
                {
                    **common,
                    "include_progress": {"type": "boolean", "default": True},
                    "include_logs": {"type": "boolean", "default": True},
                    "execution_mode": {"type": "string", "enum": ["assist", "reproducible"]},
                    "aimd_run_id": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$",
                                    "description": "Existing local CP2K or QE AIMD run ID for a bounded status snapshot."},
                    "aimd_attempt": {"type": "integer", "minimum": 1, "maximum": 3},
                    "openmm_seeds": {"type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True,
                                     "items": {"type": "integer", "minimum": 1, "maximum": 2147483647},
                                     "description": "Read existing OpenMM replicas from openmm/<task_id> in the project-scoped evidence directory."},
                    "task_ids": {"type": "array", "minItems": 1, "maxItems": 100,
                                 "uniqueItems": True, "items": {"type": "string", "minLength": 1},
                                 "description": "Up to 100 task IDs in order. With execute=true, refresh registered local tasks; otherwise read saved snapshots."},
                },
                required=["project_root"],
            ), "oneOf": [{"required": ["task_id"], "not": {"required": ["aimd_run_id", "openmm_seeds"]}},
                        {"required": ["task_ids"], "not": {"anyOf": [{"required": [key]} for key in
                         ("aimd_run_id", "aimd_attempt", "openmm_seeds")]}}]},
            lambda arguments: _store.task_integrations().monitor_action(arguments),
        ),
        ToolSpec(
            "chem_compute_project_tasks",
            "重试 recovery_children 诊断 failure_diagnosis 续算 restart_review。 "
            "只有作业号时用 job_ids 查。中断后继续计算先查清待修的作业与不必重交项, 不按同名合并。"
            "VASP 没收敛是否值得续算: 核对重试来源。电子检查点续算与几何分开预览, 几何正常不代表能复用波函数。"
            "计算中断后补哪些文件用 vasp_evidence 分查结构、力、能量和电子检查点。昨天收回的结果查 result_window。"
            "PySCF 单点复用: view=results 配 pyscf_reuse 核对几何、方法、基组、电荷和自旋, 不重算或验收。"
            "PySCF 单点原件: 原始日志是否还在、原文件是否变动须另查。"
            "Is my original PySCF single-point output file still available? See fields for a separate check. "
            "The saved log identity is not a live check. "
            "集群已完成但本地结果不完整: 查 review.collection 分辨缺失和未核实, 不凭同名认定已收齐。补回缺文件查 collection_repair。"
            "VASP 项目吸附能: 裸面、气相、吸附结构哪些已收全、哪些还在跑, 先查记录再补单点。"
            "按日期核对项目记录中导入的本地 VASP 目录: 用 vasp_adsorption_run 查缺件和吸附能对照参数。"
            "项目计算进度与待处理任务: 只读翻完各页, 区分补收、诊断和待核结果。"
            "排队是否重复提交: 按 target 分站核对作业号、目录和重排记录; 只读核对已记录状态, 不更改队列。"
            "恢复中断作业、接着做上次的批次时先核对已有结果。"
            "区分新增结果与上次已查看的输出: seen_result_refs 对照结果内容, 缺文件看 review.collection。"
            "按提交或入队时间查 review_filter.submission_window, 同批用已绑定 labels。result_window 只查回收和分析事件。"
            "Read a task card, project page, ordered task_ids or current Slurm job_ids. Treat next_call as a suggestion, not authorization. "
            "Use results for stored metrics, result_window for dated collection/analysis events, full for inputs.",
            object_schema(
                {
                    "project_root": {"type": "string"},
                    "task_id": {"type": "string", "minLength": 1},
                    "record_ref": {"type": "string"},
                    "view": {"type": "string", "enum": ["summary", "results", "full", "history", "compact", "annotate", "export", "layout", "organize"]},
                    "collection_copy_dir": {
                        "type": "string", "minLength": 1, "maxLength": 1024,
                        "description": "Read-only VASP copy check: pass a known project-relative directory (no links), "
                                       "view=results, the current task_record_ref as record_ref, and fields "
                                       "collection_repair and collection_repair.local_files. Original files take "
                                       "priority in the shared 128 MB budget. See collection_repair.candidate "
                                       "for copy hashes versus the recorded manifest. No rebinding or transfer.",
                    },
                    "clean_static_lookup": {
                        **object_schema({
                            "parent_task_id": {"type": "string", "minLength": 1},
                            "method_task_id": {"type": "string", "minLength": 1},
                            "source": {"type": "object", "required": ["clean_slab", "slab_adsorbate"],
                                       "properties": {role: {"type": "object"} for role in ("clean_slab", "slab_adsorbate")}},
                            "target_if_confirmed": object_schema({
                                "cutoff_ev": {"type": "number", "exclusiveMinimum": 0},
                                "mesh": {"type": "array", "minItems": 3, "maxItems": 3,
                                         "items": {"type": "integer", "minimum": 1}},
                                "offsets": {"type": "array", "minItems": 3, "maxItems": 3,
                                            "items": {"type": "number", "minimum": 0, "exclusiveMaximum": 1}},
                            }, ["cutoff_ev", "mesh", "offsets"]),
                        }, ["source", "target_if_confirmed"]),
                        "description": "Read-only view=results. For check_one_clean_static pass the matching "
                                       "clean_static_review.source and inventory hypothesis.target_if_confirmed "
                                       "(effective offsets, not raw usershift). Resolves current project imports by exact "
                                       "directory and file hashes. For ambiguous recorded_import_candidates specify "
                                       "parent_task_id (relaxed clean) or method_task_id (covered). "
                                       "Rechecks both local imports then scans up to 10 pages "
                                       "of recorded static labels. Follow next_cursor with the same lookup. Review "
                                       "unverified and conflicting labels before any new work. Not a live or method check.",
                    },
                    "pyscf_reuse": {
                        **object_schema({
                            "atom": {"type": "array", "minItems": 1,
                                     "items": {"type": "array", "minItems": 2, "maxItems": 2}},
                            "unit": {"enum": ["Angstrom"]},
                            "charge": {"type": "integer"},
                            "spin": {"type": "integer", "description": "2S, not multiplicity."},
                            **{k: {"type": "string", "pattern": r"\S"} for k in
                               ("method", "xc", "basis", "medium", "grid")},
                        }),
                        "minProperties": 1,
                        "description": "Read-only results comparison for a PySCF task_id, record_ref or engine=pyscf. "
                                       "Supply proposed settings: atom=[[symbol,[x,y,z]],...] in original order "
                                       "with unit=Angstrom, charge, spin, method (e.g. RKS), xc, basis. "
                                       "A partial match never proves identical conditions or scientific acceptance.",
                    },
                    "task_ids": {"type":"array", "minItems":1, "maxItems":100, "uniqueItems":True,
                                 "items":{"type":"string","minLength":1},
                                 "description":"Ordered subset for summary, results or full. Missing records remain explicit. Omit limit/cursor."},
                    "job_ids": {
                        "type": "array", "minItems": 1, "maxItems": 100, "uniqueItems": True,
                        "items": {"type": "string", "pattern": r"^[0-9]{1,20}(?:[_+][0-9]{1,20})?$"},
                        "description": "Exact current job bindings only, optionally scoped by target. "
                                       "Only unique matches return cards. Check job_matches before continuing. "
                                       "No live check; missing does not mean failed. Omit pagination and task selectors.",
                    },
                    "fields": {
                        "type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                        "items": {"type": "string", "pattern": r"^[\w-]+(?:\.[\w-]+){0,7}$", "maxLength": 256},
                        "description": "Paths in each selected task, e.g. context.remote_workdir in full, review and optional next_call in results. "
                                       "For failed VASP tasks select recovery_children and task_record_ref in results. "
                                       "After checking retries, pass that ref as record_ref in full with fields "
                                       "failure_diagnosis and scheduler_terminal_confirmed. Check job_id and phase. "
                                       "If evidence is missing, seek that attempt's scheduler exit code and first "
                                       "error in its job log, not a resubmission. A signal alone is not a root cause. "
                                       "For PySCF single points, select task_record_ref and output_identity in results. "
                                       "Read operation_results.analyze.analysis_result.source_project_path in full "
                                       "using that record_ref. Check this project-relative path (no links or traversal) "
                                       "via chem_compute_campaign_hash_manifest(source_root=project_root, paths=[path]); "
                                       "compare status, size and sha256 to the saved bytes and digest. No automatic recheck. "
                                       "For remote VASP results with partial files request local_outcar to recheck "
                                       "the transferred OUTCAR and get a local parser call. Compare source_sha256 "
                                       "before using TOTEN. Check review.collection.missing separately from unverified. "
                                       "For current remote VASP results request collection_repair for local_check and "
                                       "a non-executing preview pinned to the original files and allocation. "
                                       "local_metadata_gaps lists absent, resized or unverified paths, not hash checks. "
                                       "Explicitly select collection_repair.local_files to compare retained file hashes "
                                       "(128 MB per task); changed means preserve local edits, missing is local only, "
                                       "unverified is not missing. Recorded analysis is historical. "
                                       "Select both collection_repair and collection_repair.local_files for a retained "
                                       "manifest preview limited to confirmed missing files; no missing means no preview. "
                                       "For older failed relaxations without a manifest, collection_repair.local_files "
                                       "checks only OUTCAR and CONTCAR in the recorded workdir. Unbound is not missing. "
                                       "A completed job is not a complete local collection. For retained VASP files "
                                       "request retained_vasp_collection.artifacts and output_identity in full. "
                                       "Check relative_path entries via chem_compute_campaign_hash_manifest "
                                       "with source_root=project_root. Compare each status and sha256. "
                                       "For local VASP imports, request vasp_adsorption_run in current results to recheck "
                                       "files for vasp_real_adsorption_qualify. For reference_review_only, match archive "
                                       "hypotheses by output_directory and file hashes, not task names. Set run_label "
                                       "only after confirming the role. Before considering a missing static, check all "
                                       "pages for monitor/reconcile and review.labels or recovery_children; verify "
                                       "possible work in flight first. For qualification confirm role, "
                                       "expected_atom_count and execution_evidence_ref independently. "
                                       "For current VASP results recovery_children lists recorded direct retries, "
                                       "not live state. Check child analysis_status and assessment_status separately. "
                                       "Read recorded metrics by child task_id before an intentional fork; "
                                       "none_recorded is not permission to submit. "
                                       "For current remote VASP relaxation results, restart_review offers an execute=false "
                                       "final_geometry next_call. It can hash large local files for a checkpoint_preview "
                                       "via chem_compute_call_tool. Check source_review, recovery_children and returned "
                                       "checkpoint digests; these are not live checks or restart approval. "
                                       "For current VASP results request vasp_evidence or its structure, max_force, energy "
                                       "or electronic_checkpoints fields. Partial files are diagnostic leads, not validated restarts. Deduplicate "
                                       "check_source candidates; do not change the original retry or assessment scope. "
                                       "Retains status and identity. Check missing_fields. Skips related documents.",
                    },
                    "if_task_version": {
                        "type": "string", "pattern": "^[a-f0-9]{64}$",
                        "description": "Send a retained task_version with the same query. not_modified omits rows.",
                    },
                    "execute": {"type": "boolean", "default": False},
                    "layout_moves": {"type": "array", "items": {"type": "object", "properties": {
                        "source": {"type": "string"}, "destination": {"type": "string"},
                        "reason": {"type": "string", "minLength": 1}, "archive": {"type": "boolean"},
                    }, "required": ["source", "destination", "reason"], "additionalProperties": False}},
                    "legacy_record_paths": {"type": "array", "items": {"type": "string"}},
                    "reference_files": {"type": "array", "items": {"type": "string"}, "description": "Current manifests/links to rebind. Original text is retained in the migration record; historical evidence is unchanged."},
                    "retained_root_files": {"type": "array", "items": {"type": "string", "minLength": 1}, "description": "Necessary root files kept in place and reported as a layout exception."},
                    "retained_directories": {"type": "array", "items": {"type": "string", "minLength": 1}, "description": "Historical or required directories kept in place and reported separately from data access."},
                    "remote_layout_moves": {"type": "array", "items": {"type": "object", "properties": {
                        "source": {"type": "string"}, "destination": {"type": "string"},
                        "reason": {"type": "string", "minLength": 1},
                    }, "required": ["source", "destination", "reason"], "additionalProperties": False}},
                    "remote_root": {"type": "string"},
                    "target": {"type": "string", "description": "Exact recorded site for task pages and task/job ID "
                               "lookups. Keep target with the cursor. Same numbers across sites or different "
                               "partitions alone do not establish duplicate submission."},
                    "engine": {"type": "string", "description": "Exact recorded engine for task pages, task/job IDs "
                               "and task record_ref. For conditions use review_filter.labels in results if recorded; "
                               "verify output_identity in full rather than matching filenames."},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "labels": {
                        "type": "object", "minProperties": 1, "maxProperties": 32,
                        "additionalProperties": {"type": "string", "minLength": 1, "maxLength": 128},
                        "description": "Optional for annotate with note. Named scientific labels for this calculation only.",
                    },
                    "seen_result_refs": {
                        "type": "array", "minItems": 1, "maxItems": 100, "uniqueItems": True,
                        "items": {"type": "string", "maxLength": 256},
                        "description": "For view=results pass previously reviewed result_refs from result_window pages. "
                                       "result_comparison compares output and analysis within a task and allocation. "
                                       "For a different binding, matching_files_ref links the first baseline event with "
                                       "identical recorded output names and hashes. This proves neither a shared run "
                                       "nor completeness or current local availability. "
                                       "Group repeated events by non-null output_key across pages. not_in_baseline "
                                       "means absent from these refs only, not necessarily newly run or complete. "
                                       "Check review.findings, review.collection and current tasks for missing outputs.",
                    },
                    "result_refs": {
                        "type": "array", "minItems": 1, "maxItems": 100, "uniqueItems": True,
                        "items": {"type": "string", "maxLength": 256},
                        "description": "Ordered pinned events from one or more result_window pages. "
                                       "Use view=results to compare, or view=export with a new absolute .json path "
                                       "inside this project to preview the summary. execute=true writes once. "
                                       "Export includes recorded output_identity (names, hashes, byte counts), not "
                                       "a current file check. Request that field in results to inspect before sharing. "
                                       "Do not combine with other selectors.",
                    },
                    "result_window": {
                        "type": "object", "additionalProperties": False,
                        "oneOf": [{"required": ["start", "end"]}, {"required": ["day", "timezone"]}],
                        "properties": {
                            **{key: {"type": "string", "maxLength": 40} for key in ("start", "end")},
                            "day": {"type": "string", "enum": ["yesterday"]},
                            "timezone": {"type": "string", "minLength": 1, "maxLength": 128},
                        },
                        "description": "For view=results, page through retained collect/analyze events across sites. "
                                       "For yesterday use day=yesterday and the user's IANA timezone (ask if unknown), "
                                       "then reuse resolved_result_window with the cursor. Check last_action and "
                                       "output_origin: analysis alone does not prove transfer. Reopen unique task_ids "
                                       "in results for current status. For explicit windows use "
                                       "ISO 8601 start inclusive, end exclusive; specify UTC offsets. Event times, "
                                       "not scheduler finish times. Includes unsuccessful attempts. Use limit/cursor "
                                       "only, no task selectors. For local VASP imports select engine=vasp rows with "
                                       "output_origin=local_import. Reopen their task_ids separately in view=results "
                                       "with fields task_record_ref, metrics, vasp_adsorption_run. Match task_record_ref; "
                                       "do not attribute a newer task version to this window.",
                    },
                    "review_filter": {
                        "type": "object", "additionalProperties": False, "minProperties": 1,
                        "description": "Filter each results page. AND across fields, OR within values. Follow next_cursor even on empty pages. Total counts unfiltered records. "
                                       "findings includes scheduler_failed, scheduler_timeout, scheduler_cancelled, local_failed, local_timeout, reconcile, partial_collection and empty_output. "
                                       "Check review.collection.empty for verified zero-byte files; inspect the job output rather than retrying an unchanged source. "
                                       "For partial collection check review.collection.expected_names against the original scope before retrying.",
                        "properties": {
                            "scan_pages": {
                                "type": "integer", "minimum": 1, "maximum": 10,
                                "description": "Current results with labels and optional task_family only. "
                                               "Scan up to this many pages (limit per page, max 100 matches). "
                                               "For VASP static check recorded parent ID, relaxed CONTCAR hash and "
                                               "target method labels together. selection.matched_by_evidence refers "
                                               "to recorded labels only, not verified inputs or live jobs. Check "
                                               "unverified_label_task_ids and follow next_cursor even on zero matches. "
                                               "covered_from_start=false means partial coverage; never authorize submission.",
                            },
                            "submission_window": {
                                "type": "object", "additionalProperties": False, "required": ["clock", "start", "end"],
                                "description": "ISO 8601 with offset, start inclusive, end exclusive. first_submit_record: "
                                               "first retained submitted event for the current calculation (project receipt, "
                                               "not dispatch). scheduler_submit: bound UTC Slurm SubmitTime, possibly requeued. "
                                               "Combine with labels.batch_id only if recorded. See selection.unverified_submission_time_task_ids "
                                               "for missing evidence on each page. Returns current cards, not historical events.",
                                "properties": {
                                    "clock": {"type": "string", "enum": ["first_submit_record", "scheduler_submit"]},
                                    "start": {"type": "string", "maxLength": 40},
                                    "end": {"type": "string", "maxLength": 40},
                                },
                            },
                            **{k: {"type": "array", "minItems": 1, "maxItems": 100,
                                   "items": {"type": "string", "minLength": 1}}
                               for k in ("task_family", "findings", "stage")},
                            "labels": {"type": "object", "minProperties": 1, "maxProperties": 32,
                                       "additionalProperties": {"type": "array", "minItems": 1, "maxItems": 100,
                                                                "items": {"type": "string", "minLength": 1}}},
                        },
                    },
                    "note": {"type": "string", "maxLength": 100000},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}, "maxItems": 100},
                    "export_path": {"type": "string", "description": "Only for an explicitly requested export."},
                    "session_id": {
                        "type": "string", "maxLength": 128,
                        "description": "Exact Codex session identity used only by view=compact.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "cursor": {"type": "string", "maxLength": 2048, "description": "Pass next_cursor with unchanged scope. Task lists order by latest update then task identity descending. For view=history with task_id, prepend each older page (chronological within page) until has_more=false. Restart if history changes."},
                }
            ),
            handlers["tasks"],
        ),
        ToolSpec(
            "chem_compute_project_rebuild_projection",
            "Rebuild the derived workbench projection from current task authority; never executes a calculation.",
            object_schema(
                {
                    "project_root": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10000},
                    "title": {"type": "string"},
                },
                required=["project_root"],
            ),
            handlers["rebuild_projection"],
        ),
        ToolSpec(
            "chem_compute_project_reconcile",
            "Inspect the recorded site's queue and accounting for an uncertain task, verify requeue lineage and save the current allocation identity. Never resubmits.",
            object_schema(common, required=["task_id"]),
            handlers["reconcile"],
        ),
        ToolSpec(
            "chem_compute_project_cancel",
            "Cancel an indexed own job or an exact task/job list with per-item results. only_pending skips running jobs. Only nonzero started heterogeneous components may be cancelled individually. A federated job requires confirmed sibling scope. Current lease, owner and allocation checks apply to every item.",
            {
                **object_schema({
                    **common,
                    "only_pending": {"type": "boolean", "default": False},
                    "tasks": {
                        "type": "array", "minItems": 1, "maxItems": 100,
                        "items": object_schema({"task_id": {"type": "string"}, "job_id": {"type": "string"}}, required=["task_id", "job_id"]),
                    },
                }),
                "oneOf": [{"required": ["task_id"]}, {"required": ["tasks"]}],
            },
            handlers["cancel"],
        ),
        ToolSpec(
            "chem_compute_project_adjust_queue",
            "Set priority, nice, or partition on an indexed pending Slurm job or concrete heterogeneous component. Verify the owner, workdir, and current allocation before writes.",
            object_schema(
                {
                    **common,
                    "priority": {"type": "integer", "minimum": 1, "maximum": 4294967293},
                    "nice": {"type": "integer", "minimum": 0, "maximum": 2147483645},
                    "partition": {"type": "string"},
                },
                required=["task_id"],
            ),
            handlers["adjust_queue"],
        ),
        ToolSpec(
            "chem_compute_project_recover",
            "VASP 没收敛想接着算: 防重复提交先查 project_tasks。几何续算用 final_geometry, execute=false。"
            "远端预览看 source_review, planned 不代表可提交。"
            "Recover inputs into a new task. VASP final_geometry accepts explicit relaxation overrides and an optional VASPKIT 402 selective dynamics policy for native collected tasks. Never submits or overwrites.",
            object_schema(
                {
                    **common,
                    "new_task_id": {"type": "string"},
                    "new_remote_workdir": {"type": "string"},
                    "recovery_mode": {
                        "type": "string",
                        "enum": ["original", "final_geometry", "electronic"],
                        "description": (
                            "For remote VASP final_geometry, a collected POSCAR/CONTCAR pair can be "
                            "checked locally against the recorded hashes. The target must match both "
                            "files before preparing a new directory. Inspect recovery_report.geometry."
                        ),
                    },
                    "electronic_restart_mode": {
                        "type": "string",
                        "enum": ["wavefunction", "charge", "wavefunction_and_charge"],
                    },
                    "incar_overrides": {
                        "type": "object",
                        "description": "VASP final_geometry relaxation only. Omitted tags are inherited. Supply parameter_reasons for changed tags.",
                        "properties": {
                            "IBRION": {"type": "integer", "enum": [1, 2, 3]},
                            "NSW": {"type": "integer", "minimum": 1},
                        },
                        "additionalProperties": False,
                        "minProperties": 1,
                    },
                    "selective_dynamics_policy": {
                        "type": "object",
                        "description": "Use local VASPKIT 402 during native VASP final_geometry recovery. Requires explicit relaxation overrides and a hash-bound collected CONTCAR. Preserve existing fixed directions and assign each atom to exactly one group using zero-based indices in the collected geometry.",
                        "properties": {
                            "layer_tolerance_angstrom": {"type": "number", "exclusiveMinimum": 0},
                            "groups": {
                                "type": "array", "minItems": 1,
                                "items": object_schema({
                                    "name": {"type": "string"},
                                    "role": {"enum": ["support", "catalyst_particle", "active_site", "adsorbate", "other"]},
                                    "indices": {"type": "array", "minItems": 1, "uniqueItems": True,
                                                "items": {"type": "integer", "minimum": 0}},
                                    "constraint": {"enum": ["fixed", "mobile", "bottom_layers", "z_range"]},
                                    "layer_count": {"type": "integer", "minimum": 1},
                                    "z_min": {"type": "number"},
                                    "z_max": {"type": "number"},
                                }, required=["name", "role", "indices", "constraint"]),
                            },
                        },
                        "required": ["groups"], "additionalProperties": False,
                    },
                    "parameter_reasons": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Reasons by INCAR tag for geometry or electronic recovery.",
                    },
                    "vasp_version": {"type": "string"},
                },
                required=["task_id", "new_task_id"],
            ),
            handlers["recover"],
        ),
    ]


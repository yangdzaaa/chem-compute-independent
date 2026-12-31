# Chem Compute shared scientific execution

准备、提交、恢复、回收和分析的预览只返回本次计划或阻断原因，不向工作台写入新任务或覆盖上次执行结果。要查看已有任务，请使用项目状态或监控入口。

跨版本复用 Multiwfn 表面分区或 VASP Bader 数据时，用原始波函数或匹配的 ACF.dat 和结构重新读取。程序会跳过旧版分区和电荷缓存，并保留其他分析缓存。原件不完整时只恢复所缺原件，勿把先前导出的电荷表当作独立验证。

### 单原子与团簇

问题中明示的载体与 `support_formula` 按元素配比核对。TiO₂ 和 O4Ti2 的配比相同，不能据此认定晶面、缺陷或超胞一致。`site_comparison.evidence.formula_unconfirmed_states` 列出未独立提供载体式的状态，比较以共同载体声明成立为前提。

同一金属的单原子和团簇必须使用一致的能量参考与方法版本。收到 `reaction_reference_mismatch` 时，分别核对 `energy_reference` 和 `method_version`。先移除比较请求单独查看分项，统一参考后再计算聚集能。不同金属可以分别使用各自的体相参考。

以下数字仅演示算式。每个状态用同一裸载体作差，参考金属按每个原子计。电子能模式显式将振动项置零，不代表振动贡献消失。需要自由能时选择 `gibbs` 并提供相同温度和参考约定下的热修正。核对实际构型、缺陷、超胞、电荷、自旋和金属参考来源，不能仅凭文字标签判断模型一致。

```json mcp=chem_compute_research_orchestrate case=site-comparison
{
  "project_root": "/path/to/project",
  "research_question": "比较 Cu 和 Ag 在 TiO2 上的单原子稳定性和团簇形成能",
  "available_resources": {"free_energy": {
    "method_profile": "synthetic", "temperature_k": 298.15,
    "site_comparison": {"support_id":"slab-a","support_formula":"TiO2","energy_kind":"electronic","monomers":{"Cu":"Cu1","Ag":"Ag1"}},
    "reference_stoichiometry": {"Cu1":{"bulk-Cu":-1},"Cu2":{"bulk-Cu":-2},"Ag1":{"bulk-Ag":-1},"Ag2":{"bulk-Ag":-2}},
    "states": [
      {"state_id":"Cu1","support_id":"slab-a","net_formula":"Cu","reference_formulas":{"bulk-Cu":"Cu"},"method_profile":"synthetic","temperature_k":298.15,"unit":"eV","delta_static_ev":-4.2,"delta_frequency_ev":0,"delta_reference_ev":4,"evidence":["synthetic Cu1"]},
      {"state_id":"Cu2","support_id":"slab-a","net_formula":"Cu2","reference_formulas":{"bulk-Cu":"Cu"},"method_profile":"synthetic","temperature_k":298.15,"unit":"eV","delta_static_ev":-8.7,"delta_frequency_ev":0,"delta_reference_ev":8,"evidence":["synthetic Cu2"]},
      {"state_id":"Ag1","support_id":"slab-a","net_formula":"Ag","reference_formulas":{"bulk-Ag":"Ag"},"method_profile":"synthetic","temperature_k":298.15,"unit":"eV","delta_static_ev":-3.1,"delta_frequency_ev":0,"delta_reference_ev":3,"evidence":["synthetic Ag1"]},
      {"state_id":"Ag2","support_id":"slab-a","net_formula":"Ag2","reference_formulas":{"bulk-Ag":"Ag"},"method_profile":"synthetic","temperature_k":298.15,"unit":"eV","delta_static_ev":-6.0,"delta_frequency_ev":0,"delta_reference_ev":6,"evidence":["synthetic Ag2"]}
    ]
  }},
  "execute": true
}
```

在 `site_comparison.rows` 读取每个团簇的形成能、每原子形成能及聚集能。按 [单原子与团簇比较的能量循环](https://doi.org/10.1021/acs.chemrev.6c00369)，这里采用 n 个分散单原子负载体系变为一个 n 原子团簇负载体系和 n−1 个裸载体的方向。聚集能为团簇形成能减去 n 倍同金属单原子形成能。本例两种二聚体分别为 −0.30、+0.20 eV。负值只表示在给定模型下聚集降低能量，不给出扩散势垒或速率。参考不一致时先恢复同一套参考和原始记录。

### 从势函数预筛到 VASP 候选

```json mcp=chem_compute_research_orchestrate case=ml-dft-handoff
{
  "project_root": "/path/to/project",
  "research_question": "用 MACE 对 20 个构型预优化，然后挑 3 个用 VASP 精修",
  "available_resources": {"project_root": "/path/to/project"},
  "execute": false
}
```

首问缺清单和模型时补 `available_resources.screening`，沿用 `chem_compute_project_structure_screen` 的完整入参。用同一组成、参考与电子态的周期性清单，指定 `mode=execute_local`、`backend=local_mlip`、模型权重与摘要、FIRE 或 BFGS、力阈值和步数、`top_k`。不要把异组成体系的总能放在一起排序。

执行后从 `completed_steps[0].result` 读取 `dft_handoff` 和 `vasp_prepare_preview`。核对请求数、实际入选数及未收敛项，结合固定轴、位点与物种判断是否保留。预览内的 `screening_receipt` 存有原始输入摘要、末态和排序。预筛只在本机运行。此时 `needs_information` 表示 VASP 尚未提交。同一请求可在回执期限内复用，过期重新筛选。

对每个确认的候选，复用 `vasp.candidate-lifecycle.v1`，将同一预览传给 `recipe_inputs.candidate_prepare_preview`，从入选列表取 `selected_candidate_id`。绑定独立任务、目录、参数与授权后先预览，确认生成的是预优化末态再执行。不要将预筛能量当作 DFT 结果。

### 在不同电位和 pH 下比较覆盖度与选择性

```json mcp=chem_compute_research_orchestrate case=coverage-selectivity
{
  "project_root": "/path/to/project",
  "research_question": "计算不同电位和 pH 下的覆盖度与选择性，不要提交",
  "available_resources": {"project_root": "/path/to/project"},
  "execute": false
}
```

首问缺网络时返回 `kinetic_task_required`，可在重新规划时补全，或传 `available_resources.kinetic_task`。沿用反应动力学 Skill 的 `electrochemical-control-sweep` 中的 `task` 结构，补齐同一来源的开放网络、基元反应、自由能、势垒、初态与 CHE 标尺。只接受原任务明确通过的检查。提供电位和 pH 两个轴及至少两个要比较的产物，不从结构猜测速率。

确认网络后用 `execute=true` 在本地求解。逐点读 `required_followups[0].conditions` 中的覆盖度、残差与 `steady_review.selectivity`。条件超界时保留成功点，核查失败点的适用范围。若有 `next_cursor`，保持原网格，传入 `handoff.page.cursor` 继续。单页只代表该页条件，同一组初态得到相合末态也不能证明稳态唯一。

### CHE 自由能图

从计算回执读取能量时保留 `numerical_convergence`、物种判定和原始参考。电子未收敛、弛豫未收敛或末态物种已改变时，保留电子能和结构供分析，排除依赖原物种的自由能与速率。静态计算的离子标志可以为空。扁平字段与嵌套字段矛盾时，核对同一任务的最终输出后再用。若返回 `partial`，只补齐 `unavailable_states` 所列分支。

只使用同一参考、方法和温度下已有的能量分项。下列教学数据按反应进行顺序给出每个状态相对共同起点的累计能量和累计消耗数。不要输入逐步差值、已校正到目标条件的能量或混合标尺的电位。分别给出基准和各目标的电位标尺。等数质子、电子在固定 RHE 下的 pH 项抵消。不同 pH 下的显式溶剂或带电界面响应不包含在此[固定电荷近似](https://doi.org/10.1021/jp047349j)中。

Check each energy source's own `status` and `completed_steps[].result.status` with its blockers. An incomplete source can block the energy profile while independent named paths remain available in a partial response. Preserve a valid prior result separately from a replacement job's scheduler state. Retry only the affected paths with the verified source.

```json mcp=chem_compute_research_orchestrate case=che-profile
{
  "project_root": "/path/to/project",
  "research_question": "做一张 CHE 自由能图，不要提交",
  "available_resources": {
    "free_energy": {
      "method_profile": "synthetic-HER",
      "temperature_k": 298.15,
      "reference_stoichiometry": {"*": {"H2": 0}, "H*": {"H2": -0.5}, "H2 + *": {"H2": -1}},
      "states": [
        {"state_id":"*", "temperature_k":298.15, "method_profile":"synthetic-HER", "unit":"eV", "delta_static_ev":0, "delta_frequency_ev":0, "delta_reference_ev":0, "evidence":["synthetic clean surface"]},
        {"state_id":"H*", "temperature_k":298.15, "method_profile":"synthetic-HER", "unit":"eV", "delta_static_ev":0.2, "delta_frequency_ev":0.04, "delta_reference_ev":-0.04, "evidence":["synthetic hydrogen adsorption"]},
        {"state_id":"H2 + *", "temperature_k":298.15, "method_profile":"synthetic-HER", "unit":"eV", "delta_static_ev":0, "delta_frequency_ev":0, "delta_reference_ev":0, "evidence":["synthetic evolved hydrogen"]}
      ],
      "che_profile": {
        "basis":"cumulative_from_common_reference",
        "reference_ref":"synthetic hydrogen reservoir",
        "reference":{"potential_v":0, "scale":"SHE", "ph":0},
        "conditions":[{"potential_v":0, "scale":"RHE", "ph":0}, {"potential_v":-0.3, "scale":"RHE", "ph":7}],
        "counts":{"*":{"electrons":0, "protons":0}, "H*":{"electrons":1, "protons":1}, "H2 + *":{"electrons":2, "protons":2}}
      }
    }
  },
  "execute": true
}
```

已有完整参数时也可以把 `free_energy` 对象直接传给 `chem_compute_project_free_energy`。缺少数据时在重新规划的对应回答中补完整对象。按 `che_profile.state_order` 读取各组能级，基准 `rows` 不变。身份或参考不符时先核实原始状态，解离产物另行归类。将 `che_profile.document` 交给 [绘图工具](../../chem-scientific-visualization/SKILL.md) 的 `save`，再用相同项目和路径 `export`。该图不提供能垒和速率。

For `chem_compute_mp_fetch_many`, supply at most 100 comma-separated identifiers per call.
For local and WSL commands, use nonempty output paths and pass verification targets
as paths or pytest node IDs. On `missing_input`, verify that Ruff has input files
and compileall has Python sources. Use an absolute project or sandbox workdir for
`repair_verify_bundle`. Check `wsl_list_commands.launcher_available` before WSL use.
Pass one of code, script or module to `wsl_run_python`. Relative output paths refer
to the Linux workdir. Check partial results and missing artifacts separately.

Use `anchor_id` for exact legacy anchor lookups and `query` for text search.
On `character_limit_reached`, reread from `end_line` or expand the character
limit to recover a truncated final line. Narrow public search terms when the
configuration preview reaches its five-match limit.

### Preview a recovered log locally

For a downloaded VASP or Gaussian text log, select `backend=local` explicitly. The local tail reader limits bytes and returns the last requested lines. Check `truncated` before interpreting the first returned line. Missing files and non-regular files block preview. The default backend is remote. Use the parser and qualification tools to assess completion and convergence.

```json mcp=chem_compute_real_run_preview case=recovered-tail
{"engine":"vasp","backend":"local","path":"/project/calculations/Si/OUTCAR","lines":2,"execute":true}
```

### 复核监控误报和漏报

先从同一监控的 `action=events`（含已处理事件）取告警 ID，用独立原件判断异常是否真实。以一次观测为样本，相同事件的重复投递只列一次。没有告警的窗口也要抽样，明确用 `no_alert_ref` 指向核对过的完整观测记录；断线、日志缺失或未知不能充当正常样本。用 `confirmed` 表示独立复核确认异常存在与否。未复核就省略它和 `review_ref`。

```json mcp=chem_compute_background_monitor case=assess-events
{
  "action":"assess_events","project_root":"/project","monitor_id":"monitor.test",
  "review_samples":[
    {"event_type":"abnormal","event_id":"alert1","confirmed":true,"review_ref":"log1"},
    {"event_type":"abnormal","event_id":"alert2","confirmed":false,"review_ref":"log2"},
    {"event_type":"abnormal","no_alert_ref":"window3","confirmed":true,"review_ref":"log3"},
    {"event_type":"abnormal","no_alert_ref":"window4","confirmed":false,"review_ref":"log4"},
    {"event_type":"stalled","event_id":"alert5"}
  ]
}
```

按事件类型读取命中、误报、漏报和真阴性。误报率为 FP/(FP+TN)，漏报率为 FN/(FN+TP)，分母为零返回 `null`。口径参照 [scikit-learn 混淆矩阵](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)。监控和通信故障单列。结果限于所给样本，复核引用与无告警记录由调用者提供。该动作不启动监控或发送通知。

### VASP submission and monitoring

`submit_canonical_vasp_task` and its alias `remote_submit_canonical_vasp_task` take an existing request ID, locator and sealed reference. The MCP layer uses `project_root`, `background_monitor`, `monitor_max_seconds`, `monitor_poll_seconds` and `monitor_options` for follow-up only. They cannot change the sealed inputs or confer permission to submit. If registration fails after submission, reconcile the returned job ID and repair monitoring without submitting again.

This example is for an isolated adapter test with the submission factory disabled. It must stop at service initialization without a scheduler attempt. A refusal with no job ID has no monitor receipt. Do not use the placeholder reference for a live task.

```json mcp=submit_canonical_vasp_task case=disabled-vasp-service
{"server":"vasp","tool":"submit_canonical_vasp_task","arguments":{"request_id":"test-monitor-options","submission_locator":"test-only/nonexistent","submission_ref":{"ref_id":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","ref_type":"vasp_submission_request"},"project_root":"/project","background_monitor":false,"monitor_max_seconds":600,"monitor_poll_seconds":60,"monitor_options":{"stall_after":5,"notification_profile":"balanced","delivery_mode":"direct"}}}
```

### Check the evidence behind a successful call

`call_status="ok"` means the call completed. Check `handler_executed` and `execution_reused` for fresh execution, then inspect `result_status` and the domain's own `result.status`. The following read intentionally leaves the requirements unspecified.

```json mcp=method_advisor_missing_evidence case=unspecified-requirements
{"server":"method-advisor","tool":"method_advisor_missing_evidence","arguments":{},"fields":["missing"]}
```

Expect `result_status="partial"`, `result.status="REVIEW"` and `required_refs_unspecified` in `result.warnings`. An empty `missing` list here establishes nothing about completeness. Supply the actual `required_refs` and checked `evidence_refs`. Missing references give `BLOCK`. A `PASS` confirms inventory coverage only. Check scientific suitability separately.

When the requested operation reports `review`, `unavailable` or `needs_attention`, the business result is partial. Read the cause in `structuredContent` or follow the supplied cache call. On a successful cache read, check `result.source_status` for the original outcome. A missing optional observation, such as unavailable accounting, does not establish job failure. Reconcile `cancel_requested` and `cancel_unconfirmed` with the scheduler for the exact job before retrying. Neither confirms termination.

A completed call can return a blocked comparison. For `not_evaluated`, `not_evaluable` or `not_ready`, inspect blockers and missing inputs before ranking or fitting. On cache reads check `source_diagnostics` and any `source_result_status` reassessment of older receipts. Use the cache reference to retrieve omitted items. A retry label grants no submission authority.

The following local profile read checks a synthetic alias in an isolated environment without a default project root. It never opens an SSH connection. For `invalid_transport_profile`, check the SSH target, absolute project root and the configured OpenSSH client before retrying the profile read. This result gives no information about running jobs.

```json mcp=remote_cluster_profile case=offline-site-binding
{"server":"remote-cluster","tool":"remote_cluster_profile","arguments":{"target":"offline-fixture"},"fields":["remote_root","evidence","live_probe_performed"]}
```

Expect `needs_configuration` and `result_status="blocked"` when the root is missing. Check `required_configuration` and `configuration_error`. Repeat with the verified target and its `remote_root`. A profile with `evidence="unverified"` and `live_probe_performed=false` only describes local settings. It cannot establish availability, authorization or job failure.

For `visualization_molecular_analysis` with `operation="output_summaries"`, inspect `source_counts` on the summary or save receipt. Counts cover the requested page before `changed_only` filtering. The router returns `result_status="partial"` for mixed availability and `"blocked"` when no source is usable. Keep available rows. Inspect the affected rows without the change filter for causes. A saved file can contain blocked rows.

### Check for an existing job before a retry

When reopening a project, check `task_lookup_status` on the compact card or
`chem_compute_research_list_plans` objective detail. For `execution_store_unavailable`
locate the original task store; for `execution_store_access_denied` check read access.
Neither an empty list in these cases nor a saved plan proves that no job ran.

For routed calls inspect `call_status`, `result_status` and the original scheduler receipt separately. A completed request can return `partial` for `submission_result_unknown` or `scheduler_receipt_unconfirmed`. A failed readback (`failed_after_submit`) returns `failed` even if the scheduler accepted a job. An explicit block stays blocked. A reused job ID can identify an earlier failed or cancelled run.

Before retrying, match the original request ID, workdir, submitted script digest and job ID against queue and accounting records. Use `details.submission` on project receipts. Retain `failure_reason`, `next_step` or `next_action` and honor any `retry_permitted=false` or `resubmission_permitted=false`. For a preview use its existing reference to read the whole submission record. Do not repeat the submit operation to expand a receipt.

Pass an identifiable task and the relevant active jobs and ledger rows. This local example sends no scheduler request. `COMPLETING`, suspended and requeued jobs still block a repeat submission. For a matching job with an uncertain or truncated state, reconcile its identity and current scheduler status before retrying. A clear result describes only the supplied rows and grants no execution authority.

```json mcp=chem_compute_campaign_idempotency_check case=displaced-task
{"task":{"task_id":"Si-strain","workdir":"/project/calculations/Si_strain_01"},"active_jobs":[{"name":"Si-strain","state":"COMPLETING"}]}
```

### Campaign inputs and independent tasks

Keep original site labels and use the returned task IDs and workdirs.
Names that lose characters during normalization receive a stable digest suffix.
The manifest can omit `remote_root` for local planning. A seed's explicit
`deps` list applies to every expanded candidate; `parent_task_id` alone is
provenance, not a dependency. Add the actual workdirs and task states, then
include upstream rows and their original receipts when previewing the batch
with `chem_compute_campaign_plan_dag`.

```json mcp=chem_compute_campaign_plan_candidate_structures case=distinct-sites
{"campaign_id":"site-screen","seeds":[{"seed_id":"slab","engine":"vasp","task_family":"adsorption","deps":["relax","gas"],"adsorbates":["CO"],"sites":["顶位","桥位"]}]}
```

To compare a retry, pass the seed's `structure_sha256` (64 hex digits, e.g.
`files[].sha256` from `chem_compute_campaign_hash_manifest`). Each row keeps
`declared_source_structure_sha256`, not a verified or generated structure hash.
Use distinct IDs with `chem_compute_campaign_record_recovery_lineage`: review
changed site, adsorbate, fragment, scan or source bytes before reusing inputs.
A file change need not mean new geometry; missing hashes cannot prove equality.

For candidate generation, ledger validation and DAG planning, resolve
`duplicate_task_ids` before using the affected rows or their dependents.
Inspect independent `ready_task_ids` separately. A node must have the exact
idle state for `only_idle_nodes`. Ordered triggers require finite observations
and thresholds. Boolean equality is separate from numeric comparison.

```json mcp=chem_compute_campaign_evaluate_triggers case=force-followup
{"metrics":{"force":true,"residual":0.05,"unfinished":false,"invalid":"Infinity"},"triggers":[{"metric":"force","op":">","threshold":0.03},{"metric":"residual","op":">","threshold":0.03},{"metric":"invalid","op":">","threshold":0.03},{"metric":"absent"},{"metric":"unfinished","value":false}]}
```

Only the residual and the explicit boolean condition should trigger.
Check `unresolved` for missing observations, invalid operators, nonnumeric
ordered comparisons and conflicting `value` and `threshold`. A partial
reply preserves the evaluated rows. Use only evaluated conditions to
expand or close a branch.
Use `chem_compute_campaign_discover_artifacts` with the intended engine.
Gaussian and ORCA log discovery checks bounded program markers. Resolve
`ambiguous_roles` by selecting the intended file for the downstream parser.
Keep other usable roles. A filename alone cannot establish convergence.
Supply paths relative to `source_root` or absolute paths to
`chem_compute_campaign_hash_manifest`. Check each file status and digest.

### Local diagnostics and discovery

Use `codex_ops_list_mcp_config` to list top-level server names. For `codex_ops_read_config_snippet` choose a nonblank public bare key or table name. Set `context_lines=0` for matching lines only. The default is three and the maximum is twenty. Values and comments are redacted. An empty search result can be valid. For `missing` or `invalid_configuration` check the local file location and access with `codex_ops_profile`. On `format_error` check TOML syntax locally and keep private values out of error reports.

```json mcp=codex_ops_read_config_snippet case=config-marker
{"server":"codex-ops","tool":"codex_ops_read_config_snippet","arguments":{"marker":"mcp_servers","context_lines":0}}
```

With `stage=analyze`, the `md` and `chem_md_mcp` aliases resolve to `md-analysis`. Use the returned canonical route. In summary mode `tool_count` counts definitions sent in full. When reported, `reused_tool_count` and `invalidated_tool_count` tell you how many rows to restore or discard using the corresponding arrays in `structuredContent`. Only advertise versions for definitions and results you still hold. For a small inline read, cached execution reuse can cost more than running it again. Use `unsuccessful_items` and `schema_errors` to identify affected rows before retrying.

### Local reference and report checks

Use the configured legacy directory for read-only lookup. Treat a leading dash literally. Read the returned path and one-based line with `legacy_read_file`. A historical implementation can inform a decision but does not establish current results.

```json mcp=legacy_search case=literal-legacy-flag
{"server":"legacy-reuse","tool":"legacy_search","arguments":{"query":"--energy","max_results":3}}
```

The LaTeX smoke test compiles a fixed document. Read `compiler`, the exit code and the PDF artifact. It prefers pdfLaTeX and can use Tectonic with its local cache when pdfLaTeX is absent. A missing cache requires installing the corresponding resources before retrying. A successful compile checks local availability only.

```json mcp=report_render_latex_smoke case=local-report
{"server":"report-render","tool":"report_render_latex_smoke","arguments":{"timeout_seconds":30}}
```

### Finite differences in a VASP project

After collection, use `chem_compute_project_analyze` with `include_force_reference=true` for a bound first force frame. For finite displacements (`IBRION=5` or `6`), `analysis_result.scalar_scope=finite_difference_series` and `vasp_finite_difference_no_endpoint` explain why the project energy and maximum force are null. The last OUTCAR and OSZICAR values describe a perturbation. Exclude them from adsorption energies, equation-of-state fits and relaxation checks. Verify the reference geometry and SCF status before using the first frame. For a separate static energy, run a static calculation on the intended geometry.

### Recovery of transfer and authorization records

An omitted `engines` or `allowed_operations` uses the lease default. An empty list grants no entries in that dimension. Discovery uses the latest record in the project's authorization directory. Tied modification times can yield `project_lease_ambiguous`. Keep damaged, revoked, duplicate-key, wrong-project or ID-mismatched records for reconciliation. Supply the valid `project_lease_path` with its matching `lease_id`. Do not fall back to a broader old record.

Historical adoption grants no cancellation or queue adjustment rights. For `scheduler_action_receipt_invalid` or `invalid_action_receipts`, preserve the reservation and reconcile with the scheduler and local records. A missing or truncated response does not prove the action was never sent.

For `scheduler_allocation_identity_mismatch` or `scheduler_job_duplicate`, keep conflicting accounting rows separate and recheck only the affected job ID. Compare site, array allocation, work directory, submission and actual start times where available. A pending start estimate cannot establish identity. Exclude contradictory targets, allocation epochs and SLUIDs from combined cost estimates until reconciled.

For rsync or rclone with no explicit `workdir`, supply an absolute source and verify its parent directory. Use the same directory in preview and execution. For `invalid_plan_probe`, retain verified chunks and check the manifest and chunk digests again before resuming.

以下为 ChemExpert-73 的方法与适配示例。仅按任务选用科学检查项。`repo:` 指上游版本的资料位置。工具名、资源示例、默认值和界面均须核对当前实现。执行遵循[本项目技能](../SKILL.md)，不能根据示例发起操作或更改授权。

For Slurm 19.05 fixed-width output, check snapshot completeness and the parse failure count before interpreting individual rows. A partial response must not be used to count unallocated GPU units. Report the raw record count separately from unique nodes.

Use `remote_node_status` with `include_gpu=true` and `dedupe=true` for a read-only Slurm GPU snapshot. Read the partition list, raw GRES and usage separately. Treat unknown or inconsistent counts as unavailable evidence. Unallocated units may still be reserved, drained or inaccessible to the account. Never derive GPU capacity from a node name or idle CPU count. The snapshot does not establish that a training adapter or site environment supports GPU submission.

For SevenNet and MatterSim use the local project task lifecycle with one CPU process or one reserved CUDA device. Confirm matching device identity and selected-state checks before using an analyzed model in a prediction task. Keep validation scores separate from final held-out results. See `repo:docs/mlp-transfer.md`.

## MCP discovery and cached responses

For `vasp_parameter_reason_coverage` or `gaussian_parameter_reason_coverage`, read `gate_status` and `missing_parameters`. Missing reasons or sources produce `result_status="blocked"`. Supply the actual reasons and decision references, or the applicable manual reproduction contract, and repeat the audit. A pass applies only to the parameter rationale. See the [Gaussian IRC example](../../chem-gaussian-real-compute-runbook/SKILL.md#parameter-reason-gate).

On direct monitor reads, select the required columns and keep the job identity, `workdir`, `force_source` and freshness evidence with the values. A partial result or unknown source requires checking the full observation before inferring convergence. For cached values explicitly request the diagnostic fields needed for a decision.

In assist and reproducible modes each server has a reserved catalog index slot, separate from named schemas. Controlled mode skips the disk cache. A cache miss rebuilds the definition from the current registry. `catalog_cache_hits` counts reused indexes only. Verify execution with the requested tool's own receipt.

In controlled mode, discovery can still summarize definitions. Local batch replies retain the complete text even when `text_mode="summary"` was requested. Read the individual rows under `result.items` and use `unsuccessful_ids` to locate failures. Do not expect result versions or execution reuse in this mode. A client with a bounded response may still receive a cached reference for a large reply.

Use `chem_compute_list_servers` for routes and `chem_compute_list_tools` for definitions. A summary identifies eligible batch tools. Use `detail="input"` before constructing requests. Full discovery includes schema-valid examples when available. An empty `examples` list means the arguments must be assembled from the schema and actual project inputs. Never treat example values as execution authorization.

Keep the server and canonical name together. Different domains can expose the same name. For `call_with="direct"` invoke the public tool. For `call_with="chem_compute_call_tool"` use the [domain argument examples](adapter-examples.json) as schema illustrations only. In a batch validate each row against its domain after merging any shared arguments. Blank names in `tool`, `tools` or `selections` fail validation. To browse a domain omit the name selector, then copy the exact name into the [named query](../SKILL.md#任务查询与按需读取).

For a large cross-domain input catalog, use the top-level `next_call` for the next page. `delivery.next_call` reads the current page from cache. If a preview omits a continuation or correction, read the corresponding key via `result_path`, for example `["next_call"]`. Keep `catalog_version` and the returned `execution_mode` fixed. After a mismatch use the returned restart request. A cached tools projection keeps the route alongside the chosen columns. Retain versions only for complete definitions you actually hold.

```json mcp=chem_compute_list_tools case=cross-domain-input-page
{"search_servers":["compute","vasp"],"detail":"input","limit":32}
```

For an oversized mixed batch, inspect `result.failure_previews` and `omitted`. Its rows carry the zero-based index into `result.items`, including failures outside the first preview. For the complete failed row read `["result","items",index]` under the same reference. For the mesh in the [mixed local reads example](workflows.md#current-mcp-capability-checks), substitute the reference from `delivery.next_call` below. Match each row by ID and route. Keep `source_status`, blockers, reuse flags and `selection.missing` with the selected values. A missing mesh for a spectrum is expected. A Gamma mesh is an input choice and establishes no numerical convergence.

```json mcp=chem_compute_call_tool case=cached-batch-mesh
{"result_ref":"<result_ref_sha256>","result_path":["result","items"],"fields":["result.mesh"]}
```

On `result_path_missing`, inspect `path_error.index` for the first invalid path component. Use a zero-based array index below `length` or an exact object key. A rejected outer batch may report `arguments.batch[i]` before any handler runs. Fix the indicated route or argument. For a partial local batch retry only unsuccessful reads after correcting them, keeping their original IDs.

When `error.truncated=true` on a schema rejection, the first few validation errors appear in `error.details.schema_errors`. Check `schema_error_count` and read the full list at `["error","details","schema_errors"]` from the same cached reply.

Missing input or output, invalid configuration and a persistence failure also yield a failed result. Record any existing work before attempting recovery. For `submission_uncertain=true` or a partial receipt, reconcile the task and job identity before considering another submission.

These two read-only examples deliberately request absent entries. A successful lookup request (`call_status="ok"`) returns `result_status="failed"` if the requested tool or wrapper is missing. Even with `fields`, the full diagnosis identifies what was checked. For `not_found`, use `local_list_tools` to find a registered tool ID. For `missing`, check the returned script path and the active installation before invoking a wrapper. An empty filtered list is a valid search result.

```json mcp=local_get_tool case=unknown-tool
{"server":"local-runtime","tool":"local_get_tool","arguments":{"tool_id":"__unregistered_lookup_example__"},"fields":["name"]}
```

```json mcp=codex_ops_check_wrapper case=missing-wrapper
{"server":"codex-ops","tool":"codex_ops_check_wrapper","arguments":{"script":"__missing_wrapper_example__.py"},"fields":["name"]}
```

The following local fixture demonstrates malformed scheduler output. The call finishes with `call_status="ok"`, but `result_status="failed"` and `result.parse_status="invalid"`. With partial parsing keep only verified rows. Check the target and format, then repeat the authorized read. A valid filtered `no_nodes` response describes the filter. Neither case establishes cluster capacity.

```json mcp=remote_node_status case=malformed-node-fixture
{"server":"remote-cluster","tool":"remote_node_status","arguments":{"fixture_stdout":"MALFORMED"}}
```

For a large node snapshot, compare `cpu_state` with the reported `effective_cpus` and `schedulable_idle_cpus` in each preview row. A zero is a reported count. Keep null or missing values unknown. Use the cached reference to check the first node below, then verify partitions and eligibility before choosing resources.

```json mcp=chem_compute_call_tool case=cached-node-capacity
{"result_ref":"<result_ref_sha256>","result_path":["result","nodes",0],"fields":["node","cpu_state","effective_cpus","schedulable_idle_cpus"]}
```

For VASP, read `selected_nodes` together with `selected_nodes_role` in `prepare_stages.submission_preflight` or `details.submission`. Short successful submit receipts carry the reported fields at the top level. `recommendation_only` ranks candidates, `reviewed_script_nodelist` reflects a reviewed script constraint, and `scheduler_selected` leaves placement to Slurm. Confirm the actual nodes from the job record.

Match `selected_node_cpu_availability` by node name. `fits_idle_cpus` describes the snapshot only. `queue_required` indicates insufficient idle capacity for immediate use. `unknown` or a missing field leaves availability unverified. For oversized preflight receipts substitute the corresponding cached reference below. Reused receipts may describe an earlier observation. Recheck current capacity separately and reconcile uncertain submissions before retrying.

```json mcp=chem_compute_call_tool case=cached-prepare-nodes
{"result_ref":"<result_ref_sha256>","result_path":["prepare_stages","submission_preflight"],"fields":["selected_nodes","selected_nodes_role","selected_node_cpu_availability"]}
```

```json mcp=chem_compute_call_tool case=cached-submit-nodes
{"result_ref":"<result_ref_sha256>","result_path":["details","submission"],"fields":["selected_nodes","selected_nodes_role","selected_node_cpu_availability"]}
```

本项目由 MCP 统一执行。下文的 Runtime、GUI 和 SDK 是其他版本的适配示例。

## Discover and execute

On Windows use the shared Runtime connection and read-only process checks. If a service disappears, reconnect with the same project, evidence root and profile. Read the original task's status. An interrupted worker without a terminal receipt does not establish a solver exit code or permit retrying an uncertain submission.

1. Read the requested project's existing tasks and research context. Reuse their stable identities and parent results; do not invent a second task registry, approval chain, workflow executor or model registry in a Skill.
2. Discover the current host's capabilities and request schema. `repo:packages/chem_compute_core/src/chem_compute_core/business_capabilities.py` contains stable business identifiers; it does not prove an installed backend is available. Runtime project discovery is `GET /api/projects`; inspect each project's returned `capabilities`. Inspect domain schemas only for capabilities needed now.
3. Prepare scientific inputs with explicit method/version, units, charge/spin or ensemble, structure and constraints, resource bounds and expected artifacts. Use the shared prepare/submit/monitor/collect/analyze/recover services and their actual responses. For transport examples see [shared-runtime.md](shared-runtime.md).
4. Respect current user authorization. An existing grant covers the necessary bounded steps; do not request it again. Preserve runtime scope, path ownership, no-overwrite and duplicate-submission checks. When a legacy adapter needs an authorization record, update it through the existing service without rewriting records bound to historical jobs.
5. Use SSH/SFTP/scheduler fallback only after the correct shared operation cannot complete that same authorized action. Record the specific gap and actual outcome. Do not retry an uncertain submission until the original job is reconciled, or bypass an actual permission denial. Resume shared services for subsequent supported steps.
6. Separate scheduler completion, artifact collection, parsing, numerical convergence and physical qualification. A command receipt or a probe is not a complete scientific workflow.

Use the ordinary independent Runtime research queue for desktop or unattended Bader, MACE loops and independent MACE tests. Select the matching scientific_workflow kind, supply its parameters and set a bounded deadline. Track the workflow ID with the existing workflow status and pause/resume controls. Closing an observer does not cancel jobs. Restart the Runtime with the same project and evidence root. Check dependency compatibility and unfinished submit intents before any recovery. Never launch a second controller for an active prefix. See `repo:docs/mace-training.md` and `repo:docs/bader-analysis-workflow.md`.

For `mace_final_test`, pass the frozen `mace_model_select` report path and SHA-256, a fresh workflow ID, local device and bounded resources. Observe the same workflow on reconnection. Check the task and model identities with `mace_final_test_result`. For a Slurm CPU test use the prepared `mlp_evaluation` bundle in the ordinary task lifecycle. See `repo:docs/mace-training.md`.

For local Gaussian or ORCA `molecular_sequence`, use a fresh workflow ID and the project XYZ digest with explicit electronic state and resources. Reconnect to the same workflow after a Runtime restart. Recheck each job, exit code, geometry and source using `molecular_sequence_result`. Never submit a duplicate optimization to recover a missing observation. Consult `repo:docs/molecular-sequence.md`.

For a molecular saddle, keep the optimization and frequency tasks together under the original workflow. Use `molecular_mode_prepare` to publish a fresh pair of trial geometries. Keep the two subsequent minimum searches and their receipts separate. Use `microkinetics_molecular_run` to recheck the matched sources. See `repo:docs/microkinetics.md`.

For single-job Slurm continuations in the Bader and MACE SDK workflows, match the submitted job ID to the observed job. Require a confirmed terminal state, verified scheduler identity, `COMPLETED` and a job `ExitCode` of `0:0`. Read the job rows from the scheduler lookup and accounting results. A successful scheduler query only describes the query. If exit evidence is absent or the rows disagree, stop automatic continuation and reconcile the existing task before taking another action.

For a failed, cancelled or timed-out MACE run, record interruption separately from completed training. After confirming terminal identity, collect the published recovery archive. Use `mace_recovery_prepare` to prepare a new task from that archive. Keep both job IDs and their individual terminal records. A progress observation, cancellation request or pending snapshot alone cannot establish recovery eligibility. See `repo:docs/mace-training.md`.

Set `CHEM_COMPUTE_EVIDENCE_ROOT` outside the source repository for real execution. Keep task/operation state in the program's existing store, actual inputs/outputs as files, and sensitive credentials out of logs. Preserve hashes, source times and missing evidence. Do not create parallel per-call receipt ledgers.

## Resources, files and recovery

Before remote writes, establish the actual account and canonical owned test/project root through a read operation. Use isolated new task directories and minimum necessary finite resources; preserve unrelated files and jobs. Windows local paths use local filesystem semantics; remote paths use POSIX semantics. Resource reservations are scheduling, not CPU/GPU-memory isolation.

For continuation retain parent geometry/checkpoint hashes, method and stage-specific constraints. Inspect existing jobs before any resubmit. Cancel only verified jobs created by this task or explicitly adopted by the user within the authorized stop scope. Cleanup applies only to known task-owned expendable files; retain unknown ownership and scientific evidence.

For completed CP2K AIMD segments collect `chem_compute-1.restart` with all step records before analysis. Check the Slurm job identity and successful exit. Use `cp2k_aimd_resume_prepare` to create a separate input directory from that analyzed task. Prepare a new AIMD task and distinguish preparation from submission. See [the MD runbook](../../chem-md-real-compute-runbook/SKILL.md) for supported ionic states and boundary checks.

From an analyzed remote-PAW VASP static task, use `vasp_aimd_prepare` with its analysis ID for a new fixed-cell NVE or Andersen NVT segment. Carry the expected potential hash and mapping into project preparation. Collect all MD artifacts and use [the VASP runbook](../../chem-vasp-real-compute-runbook/SKILL.md) to check frame times before analysis or export.

Use `vasp_aimd_resume_prepare` with the completed MD task ID, analysis ID and additional steps for subsequent segments. Keep the new input directory intact, including `aimd-restart.json`. Submit a separately named task. Check cumulative times, the local electronic step records and the recorded thermostat events before interpreting a trajectory.

Use the existing background monitor where available. Keep ordinary checkpoints quiet and report meaningful failures, completion or required user input. Monitoring is ongoing work, not an invented scheduled automation.

## Compatibility boundary

For MACE GPU runs, use the Runtime site profile for the interpreter and module. Select a single node and budget at least one CPU core per GPU. Check the ordinary project job ID against the Slurm step allocation, process-visible GPU set and observed UUIDs. A successful script check cannot establish execution. Never use a device outside the allocation or reissue an uncertain submission. See `repo:docs/mace-training.md`.

After isolated portable smoke tests, check `runtime_shutdown` in the receipt. The test uses its private evidence root and empty project to request shutdown through the Runtime. Preserve normal project services and unrelated processes. See `repo:docs/MCP_PORTABLE_INSTALL.md`.

Historical execution labels and records remain readable where production adapters require them. They are not different scientific standards or the default plan for new work. Do not remove compatibility protections or claim migration complete merely because this Skill changed. Discover technical requirements from the actual selected service; resolve remaining compatibility gaps in production code.

## Scientific domains

Use the periodic/molecular runbooks for electronic structure, the MD runbook for MD/AIMD/MLMD, the ML runbook for ML/MLP, and the modeling, analysis, visualization and reaction-kinetics Skills for those domains. These are method guides; the program owns execution and state.

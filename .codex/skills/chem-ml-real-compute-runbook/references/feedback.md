# 下一轮补算与回填

## 从计算回执更新训练表

回填前核对原入选快照、队列任务及其候选资格。历史记录若出现 `eligible=false`、失败状态或阻断原因，应先追溯原始回执。即使任务已完成、摘要可重算、工具能生成计划，也不能据此把冲突记录当作有效训练标签。

用 `ml_data_prepare_collected_label_update` 从已完成的任务及原始文件派生标签。不同 pH、电位等条件可将不同 `request_id` 指向同一已完成的参与任务，`label_splits` 保持一致。各条件保留独立标签和来源，公共参照只作为来源。仅改变请求名、边名或状态顺序不能产生第二条独立观测。使用返回的 `replay_request` 调用 `ml_data_materialize_collected_label_update`，中断后只重放相同请求。文件、物种、方法或任务身份不符时先核对来源。

用 `ml_train_plan_collected_next_round` 复核回填。单标签的 `label_task_bindings` 沿用任务到摘要的映射，多标签传同一任务对应的摘要数组。程序重新比对原件、队列、划分和 CSV。多条件标签不能当作多个独立结构评价泛化能力。回填不触发训练或提交。

## 按金属盲测时只补训练域

仅当任务要求**整元素隔离且只补训练域**时这样做。普通按母体留出不排除同元素其他母体。
`ml_train_rank_candidates` 的 `held_out_parent_refs` 只认母体；冻结表即使有 `group_columns`，也不会自动排除留出金属上的新母体。

1. 先用 `ml_data_validate_snapshot` 重开本轮快照，核实摘要、`split_column` 和分组列。保留所有验证、校准、测试及预留行，即使标签为空。若按金属留出却缺少 element 分组、跨区共享元素或缺少拟合预览所需验证区，先核实方案，不拿测试集代替验证集。
2. 从同一冻结 CSV 取身份和分区，不用能量、误差或排名。用 `candidate_ref` 对齐本轮完整成本清单与已核实的裸面元素，不能看 ID 前缀、靠行序、从吸附态化学式猜元素。先核清母体别名、重复项和其他分组关联。导入评分不要改原回执。
3. 下面示例用标准列名 `split/element/parent_id`；`rows` 是读回的记录列表，`owners` 是候选 ID 到已确认单元素符号的映射（未知、合金或归属冲突的项不填），`budget` 是原 request.round_budget。用已有排除项的并集，不增加预算。

```python
def training_element_budget(rows, owners, budget):
    from ase.data import atomic_numbers

    if any(r.get("element") not in atomic_numbers or r["element"] == "X"
           or not r.get("parent_id") or not r.get("split") for r in rows):
        raise ValueError("先核实冻结表元素、母体与划分")
    train = {r["element"] for r in rows if r["split"] == "train"}
    held = [r for r in rows if r["split"] != "train"]
    if not train or not held or train.intersection(r["element"] for r in held):
        raise ValueError("划分不支持整元素盲测")
    protected = set(budget.get("held_out_parent_refs", []))
    protected.update(r["parent_id"] for r in held)
    excluded = set(budget.get("exclude_candidates", []))
    excluded.update(k for k in budget["candidates"] if owners.get(k) not in train)
    return dict(budget, held_out_parent_refs=sorted(protected), exclude_candidates=sorted(excluded))
```

4. 把返回值放回 request.round_budget，调用 `ml_train_rank_candidates`。核对 `snapshot.bridge.ranked_candidate_refs` 的每一项归属，再看 `round_decision.skipped`、费用与停止原因。若 Ag 整体预留，另一母体的 Ag 也要排除；验证区 Cu、未见元素及未知项同样不进训练补标。保留对应表和排除原因，换池、换划分时重做，不将资格通过视为模型有效。

## 把预算排名交给结构预览

**已有导入预测和分组审查时，直接让工具取入选行**。候选 CSV 的 `identity_columns` 要包含项目相对路径 `poscar_path` 和原件字节 `structure_sha256`。将 `grouped_parity_v1` 返回的 `prospective_review.prospective_guard` 原样交给 `ml_train_rank_candidates`，保持导入预测的原始池引用。用返回的 `snapshot`、`snapshot_sha256` 调用 `ml_train_validate_ranking`，另传顶层 `selection_structures={prospective_guard,periodic_boundary_flags,kpoints}`，其中 guard 仍为同一对象，周期轴和网格必须另有依据。

读 `selection_structures.ranking_context` 的预算、排除族及关联划分，按 `items` 内每项的 `selection` 说明 ID、母体、成本、名次与采集分数。仅对未阻断项按顺序调用返回的 `canonical_call`、`preview_call`（静态、只读）；`blocked` 不补位、不退预算，快照中的后续动作不是提交授权。勿把候选行摘要当几何摘要。无此交接时，重开排名本身不重查 POSCAR。

**已回一部分单点**时，保持 `ml_train_validate_ranking` 原参数，在 `selection_structures` 内增加 `static_results={expected_handoff_sha256,evidence_kind,samples}`。用上述交接摘要，`evidence_kind` 为 `synthetic` 或 `replay`。只给已收回项：`samples[候选ID]={task_id,path,source_sha256}`，路径指向项目内 XML，摘要为 XML 原件字节。此声明式链要求回执的任务标识就是该提案的 `campaign_task_ref`；不能改写不同的真实任务号来通过核验。未知进度不填，缺件不等于任务失败。

先读 `static_observations.observations` 与 `blocked`，再读 `comparison`。仅当原预测以 `total_energy` 为目标且单位为 `eV/cell`，原冻结训练行已声明一致的 `target_unit=eV/cell`、`reference=vasp.final_energy.v1`、与 XML 方法上下文完全一致的 `settings_hash` 时，才看预测减观测的有符号差。不得看到回执后补造方法声明；`settings_hash` 含电子数等项，跨组成不能假定一致。不能用采集分数、EMT 或吸附能做差。仅为主动入选项的诊断，不是独立误差、不更新训练表或重派任务。

其他 `ml_train_rank_candidates` 快照不同于已有 `selection_structures` 的采集计划。重开后只遍历
`snapshot.bridge.ranked_candidate_refs`，用精确 ID 连接 `campaign_task_proposals[].candidate_ref`、
`snapshot.request.round_budget.candidates` 和独立保存的构型清单（同一候选池、ID、母体、元素、
POSCAR 路径与 SHA-256）。核对排除项、停止原因和入选成本总和。**排名本身不证明结构身份**；
缺少构型或匹配不唯一就报告缺项，不按元素、文件名或排名顺序猜配，不自动递补。新建构型须另标为新起点。

对每项先调 `structure_prepare_canonical_package`，传 `structure_path`、`task_family=static`、
`source_record={raw_hash:"sha256:<摘要>",content_format:"poscar"}`，查
`structure_package.task_family_structure_gate_status` 和 `structure_package.canonical_object.structure_hash`。
再用 `vasp_input_bundle_compile` 只读核对：同一 `poscar_path`，`expected_structure_sha256` 不带前缀，
独立空 workdir，显式物理周期轴和 k 网格，`task_family=static,write=false,defer_potcar=true,prefer_vaspkit=false`。
若 POSCAR 在 `copied_files` 而非 `files`，仅当 `structure_identity.source_sha256`、`planned_sha256`
和原件摘要一致时，才能从原件核对计划中的原子顺序和冻结约束。预览不代表赝势、磁态或方法获批，不是吸附能。

## 选择补算候选

先对照候选池、预测和预算中的母体标识。`parent_id` 和 `parent_ref` 表示同一母体，也可出现在 `identity_refs` 中。声明必须彼此一致，并与 `round_budget.candidates` 中该行的 `parent_ref` 对应。旧分数未声明母体时沿用成本表。保留标识大小写，`Na` 可指钠。`?`、`unknown`、`NaN`、`null`、`none`、`n/a` 和 `<NA>` 都不能标识母体、目标单位、成本单位或停选证据。先在源数据中还原身份，再生成预测和成本清单，不能按候选编号猜测独立性。

用 `holdout=true` 或 `held_out=true` 保留整个母体，包括同母体的旋转体。失败只影响该次候选。即使某行同时失败和留出，也要保护同母体。转交 `source_status`、`source_verified`、`source_valid`、`source_eligible`、`source_blockers` 和原有收敛信息。若给出 `scf_status`，必须为 `converged`，`electronic_converged`、`scf_converged`、`source_converged` 必须为真。不得用高分覆盖失败标记。恢复时以原 `snapshot` 和 `snapshot_sha256` 调用 `ml_train_validate_ranking`。身份或标签修正后重新冻结输入并生成建议。

转交评分时保留原始资格。可在 `benchmark_payload.candidate_scores[]` 单行或整批 `benchmark_payload` 上声明限制。任一 `eligible`、`verified`、`valid`、`converged` 为 false，或 `blockers` 数组非空，都会先排除相应候选。若给出 `status`，仅接受 ok、ready、eligible、verified、valid、converged、pass、passed 或 success，忽略大小写。互相矛盾时限制优先，未知状态或格式不明按未核实处理。旧输入缺少这些字段时仍可排序，入选仅代表补算建议，不证明模型已校准或 DFT 已收敛。

用 `ml_train_import_candidate_predictions` 导入时，候选池 CSV 和预测 JSON 逐行核对，任一来源可排除。CSV 布尔列填 true 或 false，无阻断填 `[]`，空白值不表示通过。原始预测仍须完整且可追溯。保留 `receipt.candidate_scores` 全表，把 `receipt` 传给 `request.candidate_predictions`，原样使用返回的 `benchmark_payload`。其中的分数已剔除已知标签匹配项及资格排除项。费用表覆盖剩余候选，也可同时列全资格排除项。池中有 `parent_ref` 列时即使不列为身份列也核对母体，同一留出母体的候选均不得入选。

如需按预测物理量选择，在 `round_budget.objective` 中填 `target_column`、`unit` 以及 `mode`。每个参与比较的候选必须有同单位的 `prediction`。支持最小值 `minimize`、最大值 `maximize`、距 `value` 最近的 `target`、距闭区间 `[lower, upper]` 最近的 `interval`。同分按原采集分数和候选标识排序。`lower_limit`、`upper_limit` 和 `max_uncertainty` 也按目标单位填写。

整批 `status` 为 `partial` 或 `partial_failed` 时，仅使用逐行明确标记成功且没有其他限制的条目。直接评分中的失败行可以没有数值，留存原始错误和标识。导入文件仍需完整数值。回执全表中的资格排除项自带 `eligible=false`。跨轮查重沿用原 `identity_columns`，无需把额外的母体列作为查重列。

训练标签用 `target_spec.unit`，模型输出用 `model_output_contract.target_unit`。导入文件的 `target_unit`、验证区间的单位和目标单位必须一致。直接给预测时可用 `benchmark_payload.target_unit` 覆盖整批，或逐行给 `candidate_scores[].unit`。已有声明均须一致，包括排除项。无量纲用 `1` 或 `dimensionless`。已有 `mae_ev`、`rmse_ev` 按 eV 核对，普通 `mae` 不说明量纲。`score_unit` 描述采集分数，`round_budget.unit` 描述资源消耗，均不代替预测单位。

若候选或批次还声明 `target_column`，必须与模型输出列一致。按采集分数排序时，只要给出了 `prediction` 也核对已声明的列和单位。旧版不带物理目标、整批未声明单位的排序仍可使用。给出物理目标后，必须能从目标之外的声明确认每一行的预测单位。

物理目标缺少单位依据或声明矛盾时不会产生建议。回到原始预测和标签核实量纲，按同一尺度重新生成数据、区间与摘要，勿只改单位名称。工具不会自动换算，也不能查出数值和声明同时填错。

## 分帧复算

见主指南的 `mlip_score_structure` 示例 `frame_window`。遇到 `new_frame_budget_exhausted` 时保留检查点和输入摘要，用原范围继续；`evaluated_thread_counts` 只统计已评分且有记录的帧。紧凑结果的 `adsorption_summary.initial.raw`、`active` 各自保留合力、全体、吸附物与基底最大力及零基原子编号，另有吸附物力模均值、均方根与标准差。比较时保持法向、分组和约束一致。

## 预算示例

候选池、预测行、预算和回填须逐字匹配 `candidate_ref`。保留 `Na`、中文、大小写及前导零。占位符（如 `N/A`）、首尾空白、换行或与 `identity_refs.candidate_ref` 冲突会阻止排名。其他身份线索缺失或不可信时查看 `eligibility_exclusions`。修正源文件后重新导入并生成快照，重放也会复核来源。`top_k` 上限是过滤前的原始候选数。已冻结标签对应的精确重复项记作 `known_frozen_label_key`，不占本轮成本。可用全池成本清单或仅覆盖过滤后候选的清单。

分别指定 `score_field` 与 `uncertainty_field`，后者不能指向 `prediction`。两列数值可以相同。已给出的不确定度须为非负有限数，显式 `uncertainty_unit` 须与目标单位一致。未知时省略该字段，不能用 null 或零占位。预算排序会跳过缺少不确定度的候选，记作 `missing_uncertainty`，即使没有设置上限也不计费。未使用预算时，入围候选缺少不确定度会阻止生成提案。修复时补足同单位的实际不确定度，并保留准则的 `evidence_refs`。

在 `ml-train/ml_train_rank_candidates` 输入中，用同一数据版本、目标、单位和分组划分的评估请求替换 `evaluation_request`。例中候选分数为演示值，实际使用时一并换成可追溯预测。省略 `request.round_budget` 沿用原有排序。

在 `evaluation_request` 中保留真实的 `model_family`、`training_profile_ref`、`source_refs` 和 `model_output_contract` 的 `contract_id` 与 `model_artifact_ref`。占位符或换行不能用于绑定模型。仅凭候选提案无法确认模型已执行、登记或获准晋级。

```json mcp=ml_train_rank_candidates case=budgeted-round
{
  "project_root": "<project_root>",
  "evaluation_request": {
    "request_id": "evaluation.fixture",
    "input_preview": {
      "preview_id": "prepare.fixture.preview",
      "request_id": "prepare.fixture",
      "task_family": "active_learning",
      "method_profile_ref": "method.ml.fixture",
      "method_profile_sha256": "<sha256>",
      "dataset_ref": "dataset.preview.fixture",
      "dataset_snapshot": {
        "dataset_id": "dataset.preview.fixture",
        "content_hash": "<sha256>",
        "row_count": 4,
        "source_refs": ["source.synthetic"],
        "source_hashes": [{"source_ref":"source.synthetic","source_path":"<project_root>/labels.csv","content_hash_algorithm":"sha256","content_hash":"<sha256>"}],
        "split_strategy": {"strategy_id":"split.fixture","strategy":"fixed_column","split_column":"split","method_profile_ref":"method.split.fixture","source_refs":["source.split"],"group_columns":["structure_group","reaction_group"],"seed":null},
        "feature_recipe": {"recipe_id":"recipe.fixture","feature_columns":["feature"],"target_column":"target","method_profile_ref":"method.feature.fixture","source_refs":["source.feature"],"excluded_columns":[]},
        "reproducibility": {
          "content_hash_algorithm": "sha256",
          "schema_hash": "<sha256>",
          "row_order_hash": "<sha256>",
          "feature_recipe_ref": "recipe.fixture",
          "split_strategy_ref": "split.fixture",
          "source_hash_refs": ["source.synthetic"]
        }
      },
      "target_spec": {"column":"target"},
      "feature_spec": {"columns":["feature"]},
      "split_spec": {
        "strategy": "fixed_column",
        "split_column": "split",
        "method_profile_ref": "method.split.fixture",
        "seed": null,
        "split_refs": {"test":"dataset.preview.fixture.split.test","train":"dataset.preview.fixture.split.train","validation":"dataset.preview.fixture.split.validation"},
        "group_columns": ["structure_group","reaction_group"]
      },
      "benchmark_suite_ref": "benchmark.fixture",
      "planned_input_roles": ["dataset_snapshot","target_spec","feature_spec","split_spec","benchmark_suite"],
      "dataset_validated": true,
      "input_object_ready": true,
      "source_refs": ["source.synthetic"]
    },
    "model_family": "random_forest",
    "training_profile_ref": "training.fixture",
    "metrics": ["mae_ev"],
    "metric_results": {"mae_ev":0.2},
    "metric_directions": {"mae_ev":"lower_is_better"},
    "benchmark_metric_targets": {"mae_ev":0.25},
    "resource_profile": {"profile_id":"budget.fixture","runner_kind":"local_small_run","cpu_cores":1,"memory_gb":1,"max_walltime_minutes":5,"max_train_rows":2,"max_validation_rows":1,"random_seed":17},
    "stop_conditions": [{"condition_id":"stop.fixture","kind":"walltime_limit","max_walltime_minutes":5,"reason":"synthetic preview budget"}],
    "model_output_contract": {"contract_id":"output.fixture","model_artifact_ref":"model.preview.fixture","prediction_schema":{"prediction":"float","uncertainty":"float"},"target_column":"target","feature_columns":["feature"],"serialization_format":"json"},
    "source_refs": ["metrics.synthetic"]
  },
  "request": {
    "request_id": "ranking.synthetic", "candidate_pool_ref": "pool.synthetic",
    "benchmark_payload": {
      "benchmark_id": "benchmark.synthetic", "metrics": {"mae_ev": 0.2},
      "candidate_scores": [
        {"candidate_ref": "candidate.a", "acquisition": 0.7, "uncertainty": 0.1, "prediction": -1.0, "unit": "eV"},
        {"candidate_ref": "candidate.b", "acquisition": 0.9, "uncertainty": 0.3, "prediction": 2.0, "unit": "eV"},
        {"candidate_ref": "candidate.c", "acquisition": 0.9, "uncertainty": 0.2, "prediction": 0.0, "unit": "eV"}
      ],
      "limitations": ["caller supplied synthetic predictions"]
    },
    "acquisition_function": "expected_improvement",
    "selection_criteria": [{"criterion_id": "criterion.synthetic", "direction": "descending",
      "acquisition_function": "expected_improvement", "score_field": "acquisition",
      "uncertainty_field": "uncertainty", "evidence_refs": ["predictions.synthetic"],
      "rationale": "synthetic candidate selection"}],
    "source_refs": ["predictions.synthetic"], "top_k": 3,
    "round_budget": {
      "unit": "core_minute", "total": 30, "spent": 3, "reserved": 1, "max_new_parents": 1,
      "objective": {"target_column": "target", "mode": "target", "value": 1.2, "unit": "eV"},
      "candidates": {
        "candidate.a": {"parent_ref": "a", "cost": 2},
        "candidate.b": {"parent_ref": "b", "cost": 4},
        "candidate.c": {"parent_ref": "b", "cost": 3}
      },
      "stability": {"previous_top": [["candidate.b"], ["candidate.b"]],
                    "independent_top": ["candidate.a"], "evidence_ref": "independent.dft"}
    }
  }
}
```

- 成本按同一种整数单位输入，先扣除已消耗和已预留量。每个候选单独计费，同一新母体只占一个新增名额。填写已有母体 `known_parent_refs`、留出母体 `held_out_parent_refs`、已排队或失败待核对候选 `exclude_candidates`。每轮最多两个新母体时设 `max_new_parents=2`。核对 `new_parent_refs`、`planned_cost` 和 `stop_reason`。
- 在上例中单独给 b 添加 `"identity_refs":{"parent_id":"b","holdout":"true"}`。母体 b 的两个候选均不应入选，只选 a，计划成本 2。改为仅给 b 添加 `"source_status":"failed"` 后，同母体 c 仍可入选，计划成本 3。
- 将 b 的 `acquisition` 和 `uncertainty` 都设为 0，给 `objective` 添加 `"max_uncertainty":0`，仅 b 入选，成本 4。恢复原例后仅删除 b 的 `uncertainty`，应仅选 c，成本 3。若将原例的 `score_field` 改为 `uncertainty`，须先恢复独立的分数列才能排名。
- 例中 b、c、a 距目标 1.2 eV 分别为 0.8、1.2、2.2 eV。选 b 和 c 共 7 核分钟，二者同属母体 b。母体名额已用完，a 不入选。只产生建议，不锁定预算或提交。
- 单独给 b 增加 `"eligible": false`、`"status": "failed"` 或 `"blockers": ["failed"]`，只选 c，计划成本为 3。查看 `snapshot.bridge.eligibility_exclusions` 的逐项原因和 `round_decision.skipped` 的分类计数。排除项不占成本或母体名额。全部不合格时本例停止，成本为 0。修复原始输入后重新导入和排序，不能沿用已失效的回执。
- 传入验证集预测回执时，若冻结表按分组列连接后只有一组（如同一轨迹的相邻帧），`metric_evidence` 和预算 `round_decision` 会标注 `validation_scope=single_group_descriptive_only`，保留实测值和阈值，但 `meets_target=null`。仍可在预算内选样；不要把预算耗尽或同轨迹低误差解释为独立达标。未标注本身也不能证明独立。
- 可选 `baseline` 含同口径的 `metric`、`value`、`direction`（`minimize` 或 `maximize`）及 `evidence_ref`。评估指标未优于基线，或至少两轮有序前列与当前及独立复核完全一致时，读取 `snapshot.bridge.round_decision.stop_reason`，停止派发。成本、基线和独立复核由调用方提供，需自行核实证据可比性。没有复核时省略 `stability`。
- 恢复时先用 `ml_train_validate_ranking` 重放原快照及摘要，刷新费用、在途与失效名单后再重新排名。重放历史预算不能证明当前仍有余额。分组原则见 [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)，成本建模可参考 [BoTorch](https://botorch.org/docs/tutorials/cost_aware_bayesian_optimization/)。这里采用确定性预算筛选，不估算成本模型。

### 还没有 DFT 参考时，按初始力复核同组成构型

在同一批结构单点筛选中用 `initial_force_ids` 指定候选。将返回的 `initial_predictions` 字典原样传给 `mlip_compare_model_agreement` 的 `initial_screen.initial_predictions`，同级给出 `comparison_group` 和 `adsorption`（与 `mlip_score_structure` 的零基索引、法向和接触范围约定相同）。顶层给 `result_rows=[]`、`top_k`。只比较此次传入的 2–16 个同一收据、晶胞、元素顺序、原子身份与固定原子一致的单点，每帧至多 128 原子。要求全固定或全自由原子，不猜部分自由度的投影基。

按候选 ID 关联 `comparisons[].model_comparisons[模型].ranking` 和 `initial_screen.frames[ID]`。核对 `source` 中的结构、原子身份和力摘要。对照原始力 `raw` 和去除固定原子贡献后的 `active`，分别读吸附物、基底、表面、各层统计以及 `anchor_forces`（接触的吸附物原子）。未指定完整接触范围时查 `incomplete`；锚点空列表不等于零力。能量排名不因力而重排，不代表 DFT 已验证或授权补算。

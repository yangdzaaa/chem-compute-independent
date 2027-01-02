# 补算中断后怎样续做

先用 [预算排名示例](feedback.md) 的 `budgeted-round` 核对首轮输入。
`ml_train_validate_ranking` 只核验原快照及其摘要。恢复出原建议不会锁定预算，也不会自动扣除新回执。先对账，再用更新后的输入调用 `ml_train_rank_candidates`。

## 在同一轮中恢复

沿用示例的核分钟计费和目标值。假设 b 已完成，实际消耗 4，原先预留的 1 仍给另一项任务。

1. 在 `request.round_budget` 中设 `spent=7`、`reserved=1`，将 `candidate.b` 放入 `exclude_candidates`，将母体 `b` 放入 `known_parent_refs`。保留原始计价表和留出母体。
2. 本轮一个新母体的名额已经用完，将剩余 `max_new_parents` 设为 0。预期只建议 c，`planned_cost=3`，`new_parent_refs=[]`。若 c 也已在途，按其费用把 `reserved` 增至 4，并把 c 也排除。此时 a 需要新母体，预期 `stop_reason=new_parent_limit`，没有建议。
3. 如果作业是否启动仍不明，保留预留额和排除项，先核实原尝试。不要将预留额和同一笔已结算费用重复扣减。重试前另核对失败原因、允许的重试次数和剩余额度。

## 核对停止依据

在原示例上单独加入 `round_budget.baseline`，设 `metric=mae_ev`、`direction=minimize`、`value=0.2` 并提供可追溯的 `evidence_ref`。当前 MAE 与基线相等，预期 `baseline_not_improved`，计划成本为零。使用基线时，评估端也须在 `metric_directions` 明确方向，且排名和评估中的该指标值须一致。若证据冲突，回查同一目标、单位和划分的原始评估，再生成快照。只有排名稳定且独立复核支持时才能按 `ranking_confirmed` 停止。

## 分开核对回填

- 对 [静态标签](methods.md) 的 `single_point_feedback`，按方法、能量参考和电子态分别核对原帧、原子顺序、SCF 及单位。同一方法收到余下标签后续接该组的 `previous_import`。另一引擎或另一方法单独建组，留出母体不可转入训练。
- 对分组回归的 `predict_grouped_v1`，贪心选样只用首轮预算可支付的候选归一化树间分歧。回填时固定原始计划摘要，即使只更新在途状态，也要核对所选组、数量、逐项费用、单位和总预算。遇到 `acquisition_feedback_budget_mismatch`，取回原计划和原摘要，切勿改写费用后重算摘要。

## 同一描述符池续选

在 `ml-train/ml_train_evaluate_predictions` 中，沿用原始训练请求、已回填的批次和单独保存的计划摘要。给 `matrix_regression_v1` 或 `multiobjective_matrix_v1` 的本轮 `feedback` 加 `next_round={}`。单目标要沿用 `export_model=true`，多目标只在联合回填上指定。不要为失败或在途任务填零标签。以下模板替换项目路径、初始训练矩阵、标签、计划、摘要和两条真实状态；如果原训练配置不同，保留原配置。

```json mcp=ml_train_evaluate_predictions case=matrix-next-round
{
  "project_root": "<project_root>",
  "request": {
    "operation": "matrix_regression_v1",
    "feature_matrix": {}, "labels": [],
    "target": {"name":"delta_E","unit":"eV","source":"dft"},
    "coverage":0.75, "leave_out_by":"element", "seed":7, "trees":8, "export_model":true,
    "feedback": {
      "plan":{"receipt_path":"<absolute project path>/predicted.json","expected_file_sha256":"<file SHA-256>"},
      "expected_plan_sha256":"<retained plan SHA-256>", "new_batches":0,
      "outcomes":[{"sample_id":"s11","status":"running"},{"sample_id":"s12","status":"failed"}],
      "next_round":{"budget":{"cost_unit":"job","total":7,"spent":3,"reserved":2},"count":1}
    }
  }
}
```

- **单目标免抄计划**：把成功的 `predict_grouped_v1` 工具结果（包含 `operation` 与 `receipt.acquisition`，不是单独预测行或选样草表）完整保存为项目内 JSON。按上例在 `feedback.plan` 指定文件绝对路径和保存时核对的字节摘要。另用原先独立保留的 `receipt.acquisition.plan_sha256` 填 `expected_plan_sha256`，不能用文件摘要替代。每份文件最多 32 MiB，同次请求的计划文件合计最多 64 MiB。每一层 `previous` 也可沿用该层原引用，或继续用原内联计划。
- 引用只取选样计划，不把预测当标签，不读取文件里的其他路径。补回一批实算标签时，改为 `new_batches:1`，按原口径提供 `additional_batches`，只把经核实的样本列为 `completed`。保留集固定时可用 `grouped_parity_v1` 的 `feedback_round:true` 对比更新前后同一批测试样本；不是新的盲测。
- **只核对状态、不重训**：上例 `feedback.new_batches=0` 时，在 `request` 中另加
  `"status_model":{"receipt_path":"<absolute project path>/trained.json","expected_file_sha256":"<model file SHA-256>"}`。
  这是本轮预测所用、已导出随机森林的**原训练结果**，不是预测文件。沿用原矩阵、标签和历史批次。
  仍核对每轮计划、身份和费用。成功时 `receipt.status_only=true`，只读 `matrix.feedback`、模型核对信息和
  可选 `next_round`。不会重新拟合、评分或返回模型副本。下一步预测的 `artifact` 仍用该训练文件引用，
  `expected_sha256` 仍用原模型摘要。若有新标签则去掉 `status_model`，正常追加批次和更新模型。
- 例中当前余额为 2，含在途任务的预留已在账内，不再扣上轮费用。只写 `next_round={}` 时，余额仅为上轮预算减去上轮计划费用（`unallocated_previous_plan`），每个入选主体只扣一次，不推定失败免费。这不是实耗或预留证明。成本未知时先对账，不凭建议提交。单位须与原计划一致。若上一轮有 `predicted_at`，续选要传新的含时区时间，不得早于更新后的训练和校准标签。
- 仅在 `receipt.next_round.status=ready` 时继续。预算用尽或信息不符时 `parameters` 为空，保留回填训练结果，查 `status` 和 `reason`。修正账目后重放同一回填，不额外追加批次。已完成、在途、未报告、争议、失败和既有排除项默认不重选。只有每次尝试在所有目标上都明确失败时，才可在核实失败原因后传 `next_round.retry_failed=["s12"]` 解除该条限制，不豁免保留集、关联分组和成本检查。
- 再用原预测请求和原始 `rows`。单目标将 `artifact`、`expected_sha256` 换成新回执的 `artifact`、`artifact_sha256`；多目标换 `bundle`、`expected_bundle_sha256`。用 `receipt.next_round.parameters` **替换**原 `acquisition` 或 `selection`，再补回原 `rows`。不要复用旧预测分页摘要、旧对照模型或旧数据版本校验值。重查候选、前沿和同预算基线。下一次回填将本轮完整 `feedback` 放入 `feedback.previous`。若换池、换价格或变更选样目标，重新核对身份与在途名单，按原手工接口重新规划。
- 这里按已验证身份排除样本，不将未完成值当标签，也不为在途任务虚构预测值。可对照 [BoTorch 的异步目标掩码](https://botorch.readthedocs.io/en/stable/acquisition.html) 理解按目标区分在途结果的必要性。此交接不模拟在途后验，不提交、扣费或证明标签独立。

### 手工指定本轮子集

**不想抄名单时**，单目标 `predict_grouped_v1` 可沿用已保存模型和有任务、来源身份的电子结构矩阵（完整池 1–1000 行，非普通数值 CSV）：

1. 保留 `acquisition` 的预算、计费单位、数量、约束和续轮参数，设 `"rows":"review_csv"`，不带 `manual_sample_ids` 或分页。导出和回读均可设顶层 `compact:true`，保留完整工作表、摘要及显式要求的区间判定，省去重复的逐行数组。把 `receipt.selection_sheet.csv` 存成项目内 UTF-8 CSV。此时没有计划。
2. 按预测值整表排序，保留全部行。每行填正整数 `cost`，补齐空缺的 `material_id,parent_id,rotation_group` 和必要条件。新增数字或特殊标识用 `id:001`、`id:1E4` 等文本。只给本轮所选行的 `pick` 填 x，顺序按保存后的行序。不改已有标识、单位、预测及摘要；科学记数法须保留原有效数字。
3. 同一请求仅把 `rows` 换为 `{"csv_path":"项目内编辑后 CSV 的绝对路径","expected_file_sha256":"编辑后文件的 SHA-256"}`。工具按原模型和矩阵核对全部行，不能仅靠改表内摘要更换来源。新填条件与费用由研究者核实。检查 `receipt.acquisition` 及下节预览，不会提交。模型、候选、预算或续轮参数变更时重新导出，旧表不是新一轮授权。同一池、价格与条件未变时，可将回执 `selection_sheet.priced_rows` 整体作为下一轮 `next_round.parameters` 的 `rows`；其中不含本轮勾选，按续轮策略重新生成建议。若已保存确认回执，不必复制价格表：在同一池的续轮请求中，将上次 `feedback.plan` 的 `receipt_path` 和 `expected_file_sha256` 加上 `expected_plan_sha256`（核对 `next_round.previous_plan_sha256` 与原计划摘要一致），这三个字段直接作为 `acquisition.rows`。只读价格与身份，不用旧勾选或旧预算；仍须核对新预算并明确是否使用下一轮参数。后续各轮沿用当初确认价格的同一份 `acquisition.rows` 三字段引用（核对 `selection_sheet.price_binding`），不要换成最近一次预测的文件。每轮有新入选时用该轮空白 `response_sheet`，回填绑定该轮的计划摘要和回执，历史放入 `feedback.previous`。
4. 单目标、非 `adsorption_study` 的回填可保存 `receipt.selection_sheet.response_sheet.csv`。保留全部选中行，允许排序；未报告行留空。实测行填 `status=completed`、`measured_value`（零有效）、`measured_unit`、实际参考与设置、必要的时间和证据；不要抄预测值。其他状态只填 `pending/running/failed/disputed` 和可选 `reason`。在原 `matrix_regression_v1` 输入中提供原 `feedback.plan` 和独立保存的 `expected_plan_sha256`，把填好表的 `{csv_path, expected_file_sha256}` 作为 `feedback.outcomes`。有实测值时在 `additional_batches` 末尾附上本轮有实测的原候选描述符批次（可分别复用 `feature_matrix` 的文件引用），`feedback.new_batches` 设为本轮附加的批次数，默认 1。每个实测样本只应在本轮一个批次中出现，无需手填 `labels`；仅报状态则设 `feedback.new_batches=0`，不附新批次。此表不验证测量真实性。续轮可设 `feedback.next_round={}`，对照 `receipt.response_sheets`、`matrix.feedback.forecast_review` 与未结清单。

已审阅候选预测时，在原单目标 `acquisition` 或多目标 `selection` **内**加入
`"manual_sample_ids":["8","6","7"]`，用实际样本标识替换例值。保留完整计价
`rows`、矩阵、模型摘要、原有 `exclude_candidates` 和预算。单目标若已分页，
用旧页 `page.pool_sha256` 作 `expected_pool_sha256` 复核同一模型与输入；
这不是含价格的计划摘要。先检查本轮价格和计量单位，再单独留存新计划摘要。

- 列表非空且不超过 `count`，逐一检查总价、组别、保留集和约束；不自动替补、不填满。
  `selection_mode=manual` 是回执标记，不能作为下一轮输入模式。
  核对 `selected` 顺序、`selected_predictions`、`cost` 和 `excluded`。
  树间离散度仅是诊断，不代表人工选择来自算法，也不是置信区间。
- 依下节预览。只有实际核对过的结果才回填。预览不表示提交或完成。
  下一轮使用完整 `next_round.parameters` 加原 `rows`；不会沿用人工名单。
  可重新明确指定本轮子集，或不填而按原策略续选。
  不要用排除所有未选项的方式模拟手选，这会误挡后续候选。

### 从所选样本预览计算输入

适用于原始 DOS 样本附带项目内 POSCAR 结构证据、且电子回执返回完整 `dataset` 的情况。将原预测请求放入 `request`，不要删除候选或改变顺序。首次照常选样；批量预览时，在和 `request` 同级的 `selection_structures` 中复用电子分析时的 `workdir`、`dos_batch.samples` 整个列表和单独保存的计划摘要。单目标和联选都走同一工具。每一项需要原来的 `id`、`task_id`、`source_sha256`、`path` 和 `evidence.structure.path`，不按列表位置配对。例中的网格、物理周期轴、截断能和任务类型只演示传参；实际须按体系明确设置。

```json mcp=ml_train_evaluate_predictions case=selection-structures
{
  "project_root":"<project_root>",
  "request":{},
  "selection_structures":{
    "workdir":"<original DOS workdir>", "samples":[], "expected_plan_sha256":"<retained plan SHA-256>",
    "task_family":"static", "kpoints":[2,2,1], "periodic_boundary_flags":[true,true,false],
    "incar_overrides":{"ENCUT":475},
    "parameter_reasons":{"ENCUT":"用合成算例核对 475 eV 是否从选样传至预览，不用于生产。"}
  }
}
```

无需重贴样本列表时，`samples` 可改用 `{"request_path":"<项目内原始 DOS 请求绝对路径>.json"}`。
这是原 `sumo_band_dos_render` 参数（含 workdir 和 dos_batch），**不是**电子结果。保留原
`workdir` 和上轮 `acquisition.plan_sha256`（联选为 `plan.plan_sha256`）填入 `expected_plan_sha256`。
只核对入选项的 XML 和结构。用 `selected[0].sample_id` 查 `items`，不要按文件顺序选第一行。
首次读取不证明请求未经修改；下次直接用 `items[id].descriptor_origin.samples` 替换 `samples`
以核对原文件摘要。若只移动了 JSON，更新 request_path 并保留摘要，附件则应恢复至原目录。

多目录时，保留第一组 `workdir` 和 `samples`，在 `selection_structures` 内加
`"additional_sources":[{"workdir":"<另一原目录>","samples":[...]}]`。
每组照抄原始样本和相对路径，用唯一 ID 连接，不按批次或列表位置猜测。
所有目录必须同属本项目；不拼接或改写证据路径。若传入多个矩阵或额外目录，
还会对入选项的原始 XML 或 XML.GZ 文件按字节核对 SHA-256（单文件最多
128,000,000 字节），避免同名同内容 POSCAR 错连到另一批的电子态。
核对 `items[id].descriptor_origin` 中的目录、原路径和摘要；未核实的条目见
`blocked`，不能替换为同名文件。单目录单矩阵且内联样本时仍不重复读取 XML。

检查 `receipt.selection_structures`：`blocked` 逐样本说明无法交接的项，不会换选其他候选。保留 `handoff_sha256`，核对 `plan_sha256`、`items` 中的入选依据、费用、原任务和原子标签。按以下顺序把每个样本的调用对象交给 `chem_compute_call_tool`：

1. `canonical_call` → `structure_prepare_canonical_package`，确认结构门禁通过、`structure_package.canonical_object.structure_hash` 等于 `sha256:` 加该项 `structure_sha256`。
2. `preview_call` → `vasp_input_bundle_compile`，复核 `structure_identity.source_sha256`、INCAR、KPOINTS、选择性约束和原子顺序。两步均绑定原文件摘要，不改原结构。预览不写文件、不读 POTCAR、不提交；缺少可用赝势时不是可运行的输入。

[POSCAR 规范](https://vasp.at/wiki/index.php/POSCAR)要求结合原子计数与 POTCAR 顺序判定物种。原子序号和文件摘要用于回查，不能替代赝势与方法审核。结构包中的周期晶胞表示不等于取样使用的物理周期轴。若 `descriptor_task_verified=false`，仅能确认提交的标识相符，未核实项目作业身份；此处不重新解析原始 XML。描述符方法是历史记录，不会被自动用作新计算条件。只能预览该样本已核对的几何；不要用吸附态结构替代缺失的洁净基底或孤立参考，避免重复计算已有结果。

### 按完成名单回填吸附能

1. 用 `electronic-post/sumo_band_dos_render` 读取带结构证据的 DOS、洁净基底和孤立参考，取同一回执的 `feature_matrix`、`dataset`、`adsorption_study` 作为下例训练输入。首次训练时先省略 `additional_batches` 和 `feedback`。
2. 对候选先用同样的 DOS 配方，不给 `study` 或参考能量。把候选矩阵和数据集交给 `predict_grouped_v1`，使用上一步模型和摘要、带母体与旋转组及费用的 `acquisition.rows`。保存计划和摘要。本例只模拟参考能量陆续核准的情况，已有 DOS 的计算成本不应重复计价。
3. 收到补算证据后，用候选原来的任务、结构和 DOS，加入洁净基底、孤立参考和 `study`，重取完整三项作为追加批次。按**实核**状态填 `outcomes`，而非按能否读到一个数填。例中只有 5 进入训练，8 和 6 不进入标签或下一轮候选。例中编号换成实际入选 ID。

```json mcp=ml_train_evaluate_predictions case=adsorption-completed
{
  "project_root": "<project_root>",
  "request": {
    "operation":"matrix_regression_v1", "seed":7, "trees":8, "folds":2, "export_model":true,
    "feature_matrix":{}, "dataset":{}, "adsorption_study":{},
    "additional_batches":[{"feature_matrix":{}, "dataset":{}, "adsorption_study":{}, "labels":"completed_from_study"}],
    "feedback":{
      "plan":{}, "expected_plan_sha256":"<retained plan SHA-256>",
      "outcomes":[{"sample_id":"5","status":"completed"},{"sample_id":"8","status":"failed"},{"sample_id":"6","status":"running"}],
      "next_round":{}
    }
  }
}
```

核对 `receipt.matrix.feedback.appended`，再按上节用原候选池续选。整份研究仍须通过校验，不要裁剪 CSV、跳过阻断项或把未复核标签当完成。若原研究不完整，应单独导出可验证的有效研究，或只回填状态。选样声明了吸附物化学式时，数据集须有一致的原子标签。需要额外的时间、分区或材料类别信息时，继续显式给出带这些字段的 `labels` 列表；此接口不推断它们。

### 核对未结项

查看 `receipt.next_round.open_by_plan[原计划摘要][目标名]`。这里按 `running`、`pending`、`disputed`、`unreported` 分列样本 ID，预算耗尽时仍保留。直接追加且核对过的标签不会被误报为缺失；没有状态也没有标签的 `unreported` 只表示要查证，不能据此再次发起。空对象表示该链没有这些未结项；字段缺失时先检查计划和预算是否有效。全部目标均失败的样本另见 `retryable_failed`，不等于允许立即执行。

### 早先轮次的结果迟到

早先的 `unreported` 不是失败，也不是已提交。若后续核实为完成、失败或争议，
可沿绑定的原计划链，以相应目标的原样本 ID 补报终态。完成仍要提交可复核的
同源标签；同一目标已有直接回填的标签时，不得把当初省略的状态当成未结项。
失败也不会自动释放重算资格。

沿用上例。如果第二轮已选 7，第一轮的 6 此时才返回，**不要改第一轮回执，也不要把 6 重新选一次**。把第一轮的 `feedback` 原样放入 `previous`，将第二轮计划和单独留存的摘要作为当前计划。本轮 `outcomes` 填 6 为 `completed`、7 为核实的 `pending` 或 `running`，并追加含 6 标签的一批输入。仍同时验证原始任务、特征向量、来源、组别、时间和分区。

核对 `receipt.matrix.feedback.late_from_plan["6"]` 是第一轮计划摘要。多目标按目标填写 `outcomes` 和 `new_batches`，核对 `receipt.targets.<目标名>.feedback.late_from_plan`。按原目标核对 `running`、`pending` 或经查实且未填过标签的 `unreported`；另一目标的状态独立。早先的费用不因回填再次计入计划。每轮须由上轮的 `next_round.parameters` 续选、保留完整记录且沿用同一计价池。已失败、争议、已经回填或中途换过池的结果不能走此路径，须先核对原始作业。

**本轮未选到新项目仍能核对旧结果。** 若按原池和 `next_round.parameters` 得到真实的
`selected=[]`、`cost=0` 计划，照常保留完整 `previous` 和本轮计划摘要。仅报告已核对的
迟到终态，例如 `outcomes={"charge_transfer":[{"sample_id":"6","status":"completed"}]}`、
`new_batches={"charge_transfer":1}`，只给电荷目标追加这一批，其他目标的已有标签照旧保留。
不要手造空计划、空候选池或给另一目标再造一条状态。此时 `feedback_coverage.selected=0`
只指本轮没有新选样；查对应目标的 `feedback.completed`、`late_from_plan` 和
`next_round.open_by_plan` 确认历史未结项。

若早先在途的 6 最后没有成功，在本轮对应目标下把 6 标为 `failed` 或 `disputed`，不附数值。只更新状态时单目标设 `new_batches=0`，多目标不为该目标计新增批次。争议继续保留。全部目标的各次尝试均已明确失败时，才能在核实原因、余额后用 `next_round.retry_failed` 单独释放 6。旧的失败记录不能解除新尝试的在途状态。

### 多次回填同一个描述符池

首次加入某池的标签时，完整保留该 `additional_batches` 项中的 `feature_matrix` 和可选 `dataset`。开启上面的 `feedback.next_round` 后，从 `receipt.matrix.feedback.descriptor_inputs` 按原 `additional_batches` 的零基下标（如 `"0"`）取对象；多目标从 `receipt.targets.<目标名>.feedback.descriptor_inputs` 取。在同一目标的后续批次复用这份矩阵时，将**该对象和新标签**合成一条追加项：

```python
source = receipt["matrix"]["feedback"]["descriptor_inputs"]["0"]
request["additional_batches"].append({**source, "labels": new_labels})
```

仍用新计划、独立保存的摘要、本轮新增批次数和 `feedback.previous` 核对。这里只省略重复传输，首份矩阵仍要随请求提供。引用 `reuse_descriptors_sha256` 同时绑定矩阵、电子数据集和目标；不能向后引用、替换源数据、夹带另一份矩阵或借用其他目标的描述符。每次仍核实新标签的任务、来源、分组、参考和观察时序。找不到原来源时恢复先前完整输入，不能从摘要反推数据。吸附研究回填继续传完整 `adsorption_study` 和矩阵。多轮用相同矩阵时，`feature_explanation_v1` 的模型复核只对每个对应描述符池预测一次。

## 恢复 DFT 帧的独立计数

在 [终态对照](../../chem-real-compute-orchestration/references/workflows.md#independent-endpoint-checks) 中，先核对每个指标的 `endpoint_observations`。`unkeyed_correct` 是缺少帧标识的行中预测正确的行数，`unkeyed` 是这类可比较行的总数。重复回填也会增加行数，不能据此估计独立准确率。只有匿名行时独立样本数为 0，准确率未知。

下面用一帧合成的原始力演示校准。单位为 eV/Å，分量 RMSE 为 0.1。复制该帧，改母体名并删掉副本的 `dft.observation_id`，应得到 `partial`，两行都有力误差，但 `calibration.unkeyed_observations=1`，仍只有一个母体，不建议调权。用原始回执补回同一帧标识，重复观测只计一次。不能用文件摘要、候选名或行号替代帧标识。同一文件的不同帧应各用稳定的标识。即使缺帧标识，也要保留已知的母体和来源关系以检查划分泄漏。

```json mcp=chem_compute_campaign_evidence_matrix case=force-observation
{
  "tasks": [],
  "validation": {
    "calibration": {"edges":[0.1],"holdout_metals":["Cu"],"group":"all","min_parents":2,"max_component_rmse":0.05,"rule_id":"example"},
    "frames": [{
      "candidate_id":"example","parent_id":"p1","metal":"Cu","adsorbate":"O","model_version":"v1","force_spread":0.2,
      "atom_map":[0,1],"normal":[0,0,1],"geometry_tolerance_angstrom":0.000001,"near_zero_ev_per_angstrom":0.00001,
      "ml":{"geometry":{"species":["Cu","O"],"cell_angstrom":[[3,0,0],[0,3,0],[0,0,12]],"pbc":[true,true,false],"positions_angstrom":[[0,0,0],[0,0,2]]},"force_basis":"raw","active_mask":[[0,0,0],[1,1,1]],"forces_ev_per_angstrom":[[0.1,0.1,0.1],[-0.1,-0.1,-0.1]],"charge":0,"magnetic_state":"ISPIN=1","weight_ref":"example"},
      "dft":{"observation_id":"example:initial","independent_label":true,"geometry":{"species":["Cu","O"],"cell_angstrom":[[3,0,0],[0,3,0],[0,0,12]],"pbc":[true,true,false],"positions_angstrom":[[0,0,0],[0,0,2]]},"force_basis":"raw","active_mask":[[0,0,0],[1,1,1]],"forces_ev_per_angstrom":[[0,0,0],[0,0,0]],"charge":0,"magnetic_state":"ISPIN=1","converged":true,"settings_hash":"pbe"}
    }]
  }
}
```

## 重开随机森林并解释新增候选

使用 `ml-train/ml_train_evaluate_predictions` 的 `predict_grouped_v1`。保留原模型的 `artifact`、独立保存的 `expected_sha256`，以及训练数据版本的 `expected_dataset_sha256`。交给模型的新候选必须沿用原特征的顺序、单位和来源。训练使用电子矩阵时给新的 `feature_matrix` 和对应的 `dataset`，不要改成普通数值行。

对需要核查的至多 32 个 ID 给出 `local_sample_ids`。与内联预测相同，`receipt.local_attribution` 按请求 ID 返回，不受当前预测分页截断。逐项检查：

- `local_model_context` 给出原训练请求和数据版本摘要、各分区数量和摘要、模型选用的特征以及参考和设置。只有声明了标签来源才有 `training_label_provenance`；摘要不证明原始计算有效。
- `baseline` 是各树根节点值的平均值。按 [scikit-learn 的决策路径](https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html) 逐边取子节点值与父节点值之差，按分裂特征合计再对树取平均。加回基线应在 `additivity_tolerance` 内还原预测，数值单位同目标。未选特征贡献为零。它不是 SHAP，也不是化学因果效应。
- `domain` 只衡量数值特征。即使在范围内，所声明元素仍可能属于留出组，见 `held_out_category`。使用 `interval_policy="supported_only"` 和候选 `interval_contexts` 后检查 `interval_evidence`。区间被扣留或超出适用域时，只将分解用于模型诊断。若未提供化学类别，不能根据没有留出提示推断类别已验证。

- 同时提供 `acquisition` 时，按样本看 `acquisition_decision`。它记录本轮实际首个排除原因，或最后一次参与竞争时的剩余预算、获选者与评分。先按 Pareto 层级（若启用），再按混合得分从高到低，同分按较低价格和样本 ID。得分为 `(1-w) × priority + w × diversity`，w 是多样性权重；它不是预测值或置信度。人工选择没有算法分数。复核时用原设置并核对计划摘要，不能拿改过名单的计划解释原选样。

### 只预测两行

已有模型时，用 `chem_compute_list_tools` 查 `server="ml-train"`、`query="已有模型"`、
`detail="index"`。检索用空格分词（如 `已有模型 预测两行`），不要输入整句标点。
已有外部结果、已有候选分数或已有排序快照时，分别改查 `导入外部预测结果`、
`候选排序` 或 `复核排序`，这些操作不做新预测。

下例去掉 `local_sample_ids` 即可只做候选预测而不计算局部贡献。
不要用 `compact=true` 替代这一步：它会把逐行适用域合成计数。按 `sample_id` 核对
`predictions` 和 `domain`；`interval_evidence` 标为 withheld 时不报告数值区间。
若要的是大表中的两行，改用本页 `review_only` 示例，避免复制整表。

### 从项目内训练回执重开

将 `export_model=true` 的单目标随机森林训练 **完整 receipt** 保存为项目内 UTF-8 JSON（至多 32 MiB）。也可保存成功的 `grouped_regression_v1` 或 `matrix_regression_v1` 工具结果。不要保存成 pickle，或只存下指标。以下示例中的特征取自合成样本，实际使用应换为原 `receipt.request.features` 和本轮候选：

```json mcp=ml_train_evaluate_predictions case=reopen-forest
{
  "project_root":"<project_root>",
  "request":{
    "operation":"predict_grouped_v1",
    "artifact":{"receipt_path":"<absolute project path>/forest.json","expected_file_sha256":"<file SHA-256>"},
    "expected_sha256":"<retained artifact SHA-256>",
    "expected_dataset_sha256":"<retained dataset version SHA-256>",
    "features":[
      {"name":"constant","unit":"1","source":"synthetic"},
      {"name":"index","unit":"1","source":"synthetic"},
      {"name":"odd","unit":"1","source":"synthetic"}
    ],
    "candidates":[{"sample_id":"near","values":[1,1.50000001,1]},{"sample_id":"far","values":[1,32,0]}],
    "local_sample_ids":["far","near"],
    "interval_policy":"supported_only",
    "interval_contexts":{
      "near":{"element":"Cu","species":"O","settings_hash":"pbe-450","reference":"clean+O"},
      "far":{"element":"Cu","species":"O","settings_hash":"pbe-450","reference":"clean+O"}
    }
  }
}
```

- `expected_file_sha256` 是保存时核对的原文件字节摘要（例如用 `shasum -a 256`），`expected_sha256` 和 `expected_dataset_sha256` 分别使用独立保留的 `receipt.artifact_sha256` 和 `receipt.dataset_version.sha256`。三者不可互换。不要临时用待核验文件中的字段覆盖原记录。
- 比较 `receipt.reopened_training` 中的训练请求摘要、各分区计数与摘要及标签来源。重新核验的是保存的记录，不是重读原始 DFT 文件或重新训练。修改文件后必须先核对原件；不能靠换掉文件摘要绕过训练行或标签不一致。
- 只读项目内非符号链接文件。路径始终取客户端明确给出的绝对路径，不沿着回执中的引用另读文件。无需保存文件时仍可把原始模型对象直接放在 `artifact` 中。


### 重开混合表并导出候选

一张普通表已有部分响应值时，在 `grouped_regression_v1` 中启用 `rows.include_candidates=true`
和 `export_model=true`。每个待预测样本的 `split` 明填 `candidate`，仅将本次响应留空。
已标注行做分组交叉验证时 `split` 留空；若指定独立分区则填全训练、校准和测试。
保留全部单位列，另一个响应列列入 `rows.other_targets`，不能用作描述符。
若某个未标注样本串联了两个已标注家族，先核实母体与旋转组，不能直接删去该样本来制造独立性。

下面重用原表和已保存随机森林，不再手抄候选 ID 或特征顺序。目标名称、单位和来源须与训练一致。

```json mcp=ml_train_evaluate_predictions case=reopen-mixed-csv
{
  "project_root":"<project_root>",
  "request":{
    "operation":"predict_grouped_v1",
    "cache_policy":"use",
    "artifact":{"receipt_path":"<absolute project path>/forest.json","expected_file_sha256":"<file SHA-256>"},
    "expected_sha256":"<retained artifact SHA-256>",
    "candidates":{
      "csv_path":"<absolute project CSV>",
      "expected_file_sha256":"<retained original CSV SHA-256>",
      "target":{"name":"activity","unit":"eV","source":"synthetic"},
      "from_training_table":true,
      "export_format":"csv"
    }
  }
}
```

- **新元素或催化剂系列**：`descriptor_support=inside` 只说明数值范围及距离。查 `candidate_table.records[].training_context` 和导出列 `training_context_status`、`matching_training_groups`；仅按训练分区的连通组计数，校准、测试均不能补足覆盖。训练或候选表声明过 `material_class` 时核对元素和系列的**组合**，否则仅核对元素。`observed` 是训练中出现过，不是精度保证；`unseen` 表示缺少覆盖，`unknown` 表示声明或元素识别不足。不要将数值相同的预测当作可迁移的证据。
  仅需探索时保留点预测；原 `supported_only` 检查元素/物种、标签条件和数值域，不检验系列。若还要排除类别外推的区间，设 `interval_policy="transfer_supported_only"`。混合表中可另设 `candidates.follow_up.require_training_context=true`，仅让出现过的训练组合参与复核选择，其他点预测仍返回，不增加预算。`candidate_table.training_context_summary` 汇总全池，并在复核时列出按此要求跳过的 ID 和入选项覆盖。区间过滤和清单过滤独立；二者都不构成新系列的独立验证。
- **混合表下一批复核**：训练 `grouped_regression_v1` 时加 `compare_baselines=true`、`export_model=true`，补齐样本、材料、母体、旋转组、任务 ID 和来源 SHA-256。同折选列后仅用训练折标准化，比较 Ridge（α=1）、欧氏 1NN（同距取样本 ID 最小）与中位数的组等权 MAE，见 `group_validation.baseline_group_mae_by_method`；独立测试只报告，不参与选模。
  在上例 `candidates` 加 `"follow_up":{"objective":"minimize","budget":2}`，不分页、不压缩、不用 `review_only`。也可最大化（`maximize`）或填目标数值取最近者。默认限域内，探索可设 `outside="explore"`。训练折模型未胜过全部基线则不给模型驱动清单。每个未见连通家族最多一个候选，每项计一次；把已安排的候选 ID 放入 `exclude_sample_ids` 可排除同家族。把 `candidate_table.follow_up.review_sample_ids` 复制到候选复核请求。此清单不提交、不追踪预算，也不证明泛化；核实补算结果后按原 ID 更新标签和 split，重算文件摘要再训练，固定独立测试集。
- **有复核清单不等于应该扩算**。先读 `candidate_table.budget_guidance`。训练折胜出但固定测试组 MAE 未胜过中位数、Ridge、1NN 中最佳者时，建议 `stop_test_baseline_not_improved`，保留清单和点预测，不用测试标签改变排序。若无留出、只有一组、标签条件未声明、时间重叠或基线记录不完整，先补证据。声明过参考态和参数不证明原始来源，组隔离也不代表跨系列或前瞻盲测。重训后另按下文第 4 步读配对 `budget_guidance` 和 `feedback_round`，不能只看当轮误差。建议仅针对模型驱动的预算，不授权新增计算；有独立科学问题仍可按原授权和预算探索。
- **把混合表清单交给结构和 VASP 预览**：在训练前把相对于同一项目工作目录的 `poscar_path` 和对应原始 POSCAR 字节的 `structure_sha256` 放入原表，不能拿描述符来源摘要或几何指纹充当文件摘要。若旧表缺身份，核实后加列、更新表摘要、重新训练和选样；不要按行号或文件名猜对应关系。
  重放同一预测，顶层加上文 `selection-structures` 的 `selection_structures`，将 `samples` 改成字符串 `"mixed_csv"`，`workdir` 填项目内原工作目录绝对路径，`expected_plan_sha256` 填 `candidate_table.follow_up.plan_sha256`，参数按体系另选，不传 `additional_sources`。清单按模型、候选池、预算与入选项核对。查 `selection_structures.blocked`，只将 `items[id].canonical_call` 和 `preview_call` 按原样依次交给 MCP；核对两边的结构摘要。缺文件、错摘要或元素不符的项不替补。此处只验证给定结构文件，不证明描述符来源、方法可比或数值收敛，不入队、不执行、不回填。
- **已有 EMT 训练表：补算并预览回填**。仅适用同一 ASE EMT 版本和参数、周期性中性无介质、无约束静态构型的每胞势能，不能把 VASP 或溶剂中能量写回此表。单一混合 CSV 的目标为 `{"name":"energy","unit":"eV","source":"ASE_EMT"}`，每行 `reference=ASE_EMT_neutral_periodic_no_medium_v1`；`settings_hash` 为 `vasp_modeling_profile` 的 `local_emt` 对象按 `hashlib.sha256(json.dumps(local_emt, sort_keys=True).encode()).hexdigest()` 计算的摘要。先核实原计算，不明来源的旧数据不能补填方法声明。
  1. 上述 `selection_structures` 使用 `task_family="static"`、三轴周期、不填 INCAR 覆盖项，加 `"emt_feedback":"prepare"`。每个入选项最多 256 个原子。根据预算核对 `receipt.emt_feedback.calls` 中的各项后，经 MCP 逐个调用其中的 `vasp_modeling_structure_screen_preview`（`mode=execute_local`、`backend=ase_emt`），不执行 VASP。不同晶格不得合并成同一构型清单。
  2. 将所有入选项的完整 MCP `result` 以原样本 ID 为键存为一个项目 JSON。保留相同模型、候选表及计划，把 `emt_feedback` 改成 `{"receipt_path":"<项目内结果 JSON 绝对路径>","expected_file_sha256":"<文件 SHA-256>"}` 后重放。回执须在一小时有效期内齐全、结构与计算身份一致；过期需重新取得有效结果。哈希核验不认证签发者。
  - **只有部分结果可用**。默认仍要求齐全。对有固定测试的单表 RF，若 Cu28 已完成、Cu33 未返回，在同一计划改传 `selection_structures.emt_feedback={"results":{"receipt_path":"已有单点结果映射的绝对路径","expected_file_sha256":"文件摘要"},"deferred":{"Cu33":"missing"}}`。缺失键必须不在结果文件中；已有文件但单位/方法等可疑时保留原项并显式改为 `"quarantined"`，不读取为标签。必须至少有一项通过原核验。未声明的缺项、额外键及未隔离的不合格项仍阻断。按第 3 步重训，保留原模型、部分回填、部分重训三个文件摘要。看 `feedback_round.completed/deferred`：仅完成项入训，未完成项仍是无标签候选，复核名单排除其家族。原计划数量、预算都不变，不能把缺项当作退费或补选名额。
  - **迟到结果续接**。在原预测请求上保留原模型、原 CSV、原结构与原计划，只改 `emt_feedback={"results":迟到结果文件引用,"partial_round":{"before":原训练文件引用,"after":部分重训文件引用,"feedback":部分回填文件引用}}`。迟到文件只能含待补的全部 ID，仍要逐项核验当前回执；不重交已接纳项。按第 3 步仍用**原训练回执**作为 before，从原始表重建该轮完整结果；检查 `feedback_round.reused_sample_ids`、固定测试变化和 `remaining_pool.new_calculations`。这是同轮归并，不是重试授权或永久计费账本。
  3. 保存完整预测结果（含 `receipt.emt_feedback`）作为标签来源证据。**直接重训并更新排序**：对已导出、无调参、有固定测试和基线比较的混合表随机森林，再调 `ml_train_evaluate_predictions`。保持 `project_root`，去掉 `selection_structures`，`request` 只传 `{"operation":"grouped_regression_v1","before":{"receipt_path":"原训练结果绝对路径","expected_file_sha256":"原训练文件摘要"},"emt_feedback":{"receipt_path":"第2步已核验的预测结果绝对路径","expected_file_sha256":"预测文件摘要"}}`。后者不是原始两条单点结果。工具在内存中复核回填预览、原计划与样本身份，只把已核验且未标为 deferred 的入选项改为训练行，按原设置拟合并对比固定测试集。读 `receipt.feedback_round` 和 `budget_guidance` 判断误差变化（见第 4 步），再看 `remaining_pool.prediction_order`：沿用原目标、家族隔离及适用域过滤，尚未跨家族选样，不授予新预算。保留完整重训回执以便复核。仅重放原始补算证据，不写表、不重算能量；缺项或不匹配时先查第 2 步，不能用零补齐。
  - **需另存训练表时**：将第 2 步的 `csv_preview.content` 按 UTF-8 原字节写入**新文件**，保留原训练参数，把 `rows` 换成 `csv_preview.rows` 并加新文件的 `csv_path` 再训练；不要携带旧的显式 candidates。预览不会自动写表或重训，原描述符摘要不是能量回执摘要。
  - **换特征或选样目标，不重算已有标签**。若另一份混合表的新清单全部命中同一已完成的原始 EMT 补算轮次，可跳过第 1–2 步。保留新表的计划摘要和结构核对条件，在 `selection_structures.emt_feedback` 传 `{"reuse_round":{"before":旧训练文件引用,"after":旧重训文件引用,"feedback":旧回填证据引用}}`（三项均为第 4 步的路径和文件摘要对象）。按第 4 步重核历史轮次、方法与原始结构清单，要求样本、来源、任务、材料、母结构、元素及 POSCAR 字节完全匹配。查询 `reused_sample_ids` 和 `observations.*.reused_from`，再按第 3 步处理新预览。不接纳过期原始筛选回执；已入表的旧标签不算新计算或独立验证。新成分或不同构型可另作候选，不能复制 Cu 标签。每胞 eV 不等于每原子 eV，跨化学计量比较需另定参考，版本、参数或介质变化须另表。
  4. **续算前对比固定测试集**：用 `grouped_parity_v1`，`scope="independent_test"`、`feedback_round=true`。以重训回执为主，`compare_to` 指向上一轮训练回执，`feedback_evidence` 指向第 3 步保存的完整预测结果（或 `{"plan": candidate_table.follow_up, "feedback": emt_feedback}` 两项原值）。三处分别固定 `receipt_path` 和 `expected_file_sha256`，无需重新计算、预测或拟合。先看 `feedback_round.group_mae_before/after` 和 `group_mae_change`（新减旧），再查 `model_comparison.groups_lower/higher`。若 `observed_improvement=false`，不因组交叉验证较好或出现下一批候选就自动扩算。结合训练折基线、固定测试组数和原轮预算，读 `feedback_round.model_driven_expansion`；仍可按明确探索目标另行评估预算。反复查看同一测试集不等于新增盲测，降低误差也不证明因果收益。
  - **另按覆盖需求补标，只有前后混合表和各自训练回执**：这不是有原计划凭证的反馈轮。不要补造 `feedback_evidence`，也不要用 `compare_to` 强配数据不同的两版。分别调 `ml_train_evaluate_predictions`，每次传对应版本的
    `request={"operation":"grouped_parity_v1","scope":"independent_test","receipt_path":"训练回执绝对路径","expected_file_sha256":"训练回执摘要","source_table":{"csv_path":"原表绝对路径","expected_file_sha256":"原表摘要"},"export_format":"aligned_csv"}`。
    两边均须 `csv_checked=true`。核对目标、单位和归一方式、参照、方法、特征、拟合设置；按唯一 ID 对齐两份原表，确认仅指定候选新增训练标签，核实来源及新增独立母体数。测试和校准的全部成员、标签与分组都须相同，不能只取交集或按行号配对。
    只比较两份导出里 `evaluation_scope=independent_test` 的 `absolute_error`。按原留出组（不一定等同 `parent_id`）及同一权重比较，列出改善、变差、持平组数，对照 `overall.model.group_mae` 与 `budget_guidance`。平均改善但仍不如 Ridge 等基线时，不按模型扩算。此为同组回顾，不是策略收益、付款或新盲测证明。
- `candidate_table.export.content` 仅列当前页预测。另一个独立候选表也可使用 `export_format="csv"`，此时去掉 `from_training_table`、明确提供原 `features`，只交无响应列的候选表。
- **只要点预测表**：在上例 `request` 中加 `"compact":true`。CSV 字节不变；不重复返回 `predictions`、`domain` 和 `candidate_table.records`。表的行数见 `candidate_table.export.rows`；`count` 和 `domain_summary` 仍指完整候选池。显式使用 `interval_policy="supported_only"` 时表中保留状态和原因；只有有支持的行给出目标单位下的上下界。`interval_nominal` 是校准时设定的名义组覆盖率，并非新候选已验证的覆盖率。默认诊断性区间只标 `diagnostic_only`，上下界不写入表。
- 合并多张描述符 CSV 时，`joined_input_sha256` 绑定主表和所有附表；任一来源变化请从第一页重新核对。
  `compact=true` 分页或只看指定 ID 时，附表返回 `record_numbers_by_primary_record`：
  主表逻辑记录号（字符串）→ 此附表逻辑记录号，包括本页和另行指定复核的行。表头均计为 1。
  这不会改变全池核验、摘要或导出 CSV 行。
- 同一进程中从第一页起都用 `cache_policy="use"`，续页保留 `page_size` 并传上页的 `page.next_offset` 为 `page_offset`、`page.pool_sha256` 为 `expected_pool_sha256`。每次仍复核文件；`cache_status` 为 `hit` 或 `coalesced` 时本次未重复推理（`prediction_executed=false`）。
- `reopened_training.snapshot_cache_status` 仅表示重用同一项目、路径、文件摘要和模型摘要下已核对的训练输入。
  必须显式启用缓存；当前进程最多保留 4 份、合计 8 MiB，超过 8 MiB 的文件直接核对、不缓存。
  `refresh` 重建、`discard` 移除该项、`bypass` 跳过。每次仍检查模型文件字节及候选表、附表和所附结构；
  这不会重读历史计算目录，也不能证明历史标签或原始电子输出仍为最新。
- `csv_record_number` 从表头为 1 起算；`id:` 前缀保护前导零等文本。母体是否出现、关联分区和描述符支持是不同判断。预测不是实测；误差用 `grouped_parity_v1` 的 `source_table` 核对，别给候选填入预测值再验证。
- 独立候选 CSV 可附 `poscar_path,poscar_sha256`（项目根相对路径或项目内绝对路径、原文件字节 SHA-256），
  以及 `reference,settings_hash`（须与训练标签口径一致）。全表检查所附 POSCAR，包括未显示的页；
  同一请求内，同一路径只读取一次，逐行核对摘要；另一次请求重新检查。文件按不同路径累计，
  原表行数和复核输出按记录计数，重复结构不免除上限。
  结构文件哈希与按晶格基、周期坐标及元素计算的 `structure_fingerprint` 分开列出。用已匹配的结构回查
  与训练/校准/测试分区的关联；未匹配不证明独立，也不证明特征或计算条件正确。导出表不带文件路径。
- 需要复查某几行时，在 candidates 内增添 `"review_sample_ids":["001","000"]`，填写用户选定的原始 ID，
  不含 id: 前缀。看 `candidate_table.review`（全表按指定顺序，最多 32 行）；如果指定了结构，原路径、
  受约束原子和晶胞仅用于本项目核对。向量按 `review_features` 的列序和单位读取。原混合表的
  `structure_sha256` 只作为声明的结构键：如已在任一有标签分区出现，`supported_only` 不给数值区间；
  不表示已读回原结构。参考标签中位数及最近样本仅来自训练行，不使用测试或校准标签；
  沿用域判断的全特征极差缩放距离。并列时报告数量和前 5 行；域不可用时不推断近邻。不是验证或选样。
- 预测时原混合表和独立候选表都可保留 `element,species,reference,settings_hash`。
  明确要求 `interval_policy="supported_only"` 且没手填候选上下文时，复用每行这四列；
  不从名称、物种或结构猜缺失元素。若手填了非空 `interval_contexts`，仍只审核指定样本的区间。
  手填与原行冲突时保留点预测、扣留该行区间，核查
  `interval_evidence.conflicting_fields`。不要为了拿区间而把未知金属改成训练集中出现过的金属。
  `training_element_status` 只看训练分区。描述符在范围内也可能是未见元素；
  普通数值表在没有 ASE 元素表时仍可复查误差和预测，但元素状态为 unknown，
  不为表内声明却无法核验的元素给出 supported_only 区间。
  同结构换任务号也不成为独立样本。独立候选表亦可带原声明的 `structure_sha256`；
  如还提供 POSCAR，声明键须对应核验的文件或几何键。核对导出表的元素状态和区间扣留原因。
- 普通表不提供电子计算来源，不能据此生成选样或计算任务。

### 已保存模型的候选预测与指定复核

在 `chem_compute_list_tools` 指定 `server="ml-train"`，用 `query="已保存模型 候选预测"`
或 `query="分组留出 最差样本"` 可找到同一工具。前者不需要重新训练，后者查已留存的误差。
例如“只复查 0499 和 0003”时，保留模型、原候选表和特征定义，直接用样本号，不必翻页。
示例合成 CSV 表头为 `sample_id,index,index_unit,constant,constant_unit,odd,odd_unit,parent_id,material_id,rotation_group`，
每列特征单位都是 1；特征顺序、单位、来源以及目标需换为原模型的定义。

```json mcp=ml_train_evaluate_predictions case=review-saved-candidates
{
  "project_root":"<project_root>",
  "request":{
    "operation":"predict_grouped_v1",
    "artifact":{"receipt_path":"<absolute project path>/forest.json","expected_file_sha256":"<training file SHA-256>"},
    "expected_sha256":"<model SHA-256>",
    "features":[
      {"name":"constant","unit":"1","source":"synthetic"},
      {"name":"index","unit":"1","source":"synthetic"},
      {"name":"odd","unit":"1","source":"synthetic"}
    ],
    "candidates":{
      "csv_path":"<absolute project path>/candidates.csv",
      "expected_file_sha256":"<CSV SHA-256>",
      "target":{"name":"delta_E","unit":"eV","source":"dft"},
      "review_sample_ids":["0499","0003"],
      "review_only":true
    },
    "cache_policy":"use"
  }
}
```

- `review_only` 代替分页。按指定顺序返回预测、域和候选来源，`candidate_table.review`
  可对照训练近邻。加 `candidates.export_format="csv"` 只导出指定行，保留原 CSV 记录号。
- 若先浏览分页再复查，可以把原 `page.pool_sha256` 作为 `expected_pool_sha256` 传回。
  同进程中两次都用 `cache_policy="use"` 才可能命中缓存；以回执 `cache_status` 为准。
  仍会核对完整 CSV、结构附件和模型文件。计数和整表摘要不因筛出两行而改写。
  复查不是选样，不生成计算任务。

### 普通描述符 CSV 配静态吸附能（固定或成对弛豫基底）

已有目录预审，避免逐个抄写静态 XML：仅在确认三方角色、单个孤立物参考和固定基底后，调用
`vasp_real_adsorption_qualify` 的 `reference_review_only=true`，沿用已核对的三方及可选 clean_relaxation。
明确传 substrate_indices_1based、isolated_reference_units=1、reference_state_ref、method_profile_ref、
structure_package_ref。保存本次结果，不用匿名清单、局部候选或能量排序代替角色确认。

在下例 ML 请求中保留 operation、reference_mode=frozen_slab、csv_path、expected_file_sha256、features、species；
去掉其余字段，改加 `"reviewed_samples":{"000":{"receipt_path":"项目内复核 JSON 绝对路径",
"expected_file_sha256":"复核文件摘要","atoms_1based":[2],"facet":"111","site_label":"top","coverage_ml":0.25}}`。
CSV 必须含 rotation_group，task_id 对应已核对的 slab_adsorbate。多样本逐一绑定复核结果，须共用方法、
参照声明和相同孤立物 XML 内容。按 sources 回查材料、方法与角色；基底弛豫仅供核对，不拿它的能量作差。
工具核验各目录四文件摘要，只返回 static_request 草案，不产生标签。独立核实任务来源、材料分组、
分子身份、位点和覆盖度后，才将 static_request 作为 request 另交同一入口读取 XML。
下例能量口径不同于目录预审的原始总能，不能把预审数字当标签；来源摘要也不等于执行授权。

已有 electronic-post 的完整 study 时直接用 `matrix_regression_v1`。只有几何等普通
描述符和静态 VASP XML 时可改用下例，不需要 DOS。项目 CSV 表头举例：
`sample_id,task_id,material_id,parent_id,radius,radius_unit`，例如
`000,Fe-H,Fe,base-Fe,1.0,angstrom`。每列描述符必须有单位列，单位与声明一致。
标识按文本读入，可含 rotation_group；可选 source_sha256 只指吸附体系 XML。
每个样本绑定其原任务，不按行号配对。以下为一组，批次最多 64 组。

```json mcp=ml_train_evaluate_predictions case=static-adsorption
{
  "project_root": "<project_root>",
  "request": {
    "operation": "adsorption_table_v1",
    "reference_mode": "frozen_slab",
    "csv_path": "<absolute project path>/features.csv",
    "expected_file_sha256": "<CSV SHA-256>",
    "features": [{"name":"radius","unit":"angstrom","source":"geometry"}],
    "species": ["H"],
    "isolated_coefficient": {"numerator":1,"denominator":1},
    "isolated": {"task_id":"H","path":"H.xml","source_sha256":"<H SHA-256>"},
    "samples": {
      "000": {
        "adsorbed": {"task_id":"Fe-H","path":"Fe-H.xml","source_sha256":"<Fe-H SHA-256>"},
        "clean": {"task_id":"Fe","path":"Fe.xml","source_sha256":"<Fe SHA-256>"},
        "atoms_1based":[2], "facet":"111", "site_label":"top", "coverage_ml":0.25
      }
    },
    "folds": 2,
    "seed": 0
  }
}
```

- 路径相对项目根或项目内绝对路径。每份用于能量的 XML 需提供完整方法信息、NSW=0、单个静态步和收敛证据。
  本例按每胞一份显式孤立参考计量，`species` 顺序对应吸附体系 `atoms_1based`；
  用 Vasprun.final_energy 算 **吸附体系 − 固定空基底 − 孤立参考**（eV/胞），不是自由能、
  逐原子能或活性。不同参考/计量、晶面、位点、覆盖度或方法要分批。
  三方 ENCUT 均须来自各自 XML 的 parameters（ENCUT 或 ENMAX），不能仅凭 INCAR 回显。
  空板和吸附板要求相同网格及有效偏移。只因中心写法不同但等价时（例如奇数网格未偏移的 Γ 与 Monkhorst），
  查 equivalent_slab_grids 保留的两套原设置。这里只查 XML 声明的自动网格，不证明采样收敛或核实 OUTCAR。
  孤立物可用不同的胞、k 点和自旋。去掉指定原子后要求与空基底周期几何等价，
  不适用于独立弛豫的空基底。位点、覆盖度、母体和描述符来源仍需人工核实。
- 可否交训练：先按 sample_id 对照 `substrate_audit.by_sample` 与 rows。clean_formula 仅取裸基底 XML，
  covered_formula 包含吸附物；adsorbate_formula 和 isolated_formula 是整胞元素计数，不证明键合或异构体身份。
  按 `fragmented_material_ids` 查同元素跨材料分组的风险，independent_groups 不是独立金属数。
  regression_request 行的 element 只来自单元素空基底，混合基底留空；species 按吸附物原子顺序拼写。
  同一物理空基底上的多个位点不能算独立母体。不同构型保留各自 sample_id、任务和原始证据，
  共享 material_id 和 parent_id；Γ 与等效 Monkhorst 网格、不同 DOS 输出选项都不会制造新母体。
  先看 descriptor_table.feature_collisions，用 sample_ids 回查原行和结构。完全相同的特征输入在同一个
  确定性模型下只能给出相同预测，即便标签或结构指纹不同。核查位点来源和局部几何描述符，不自动删行；
  没有精确碰撞也不能证明学会区分位点。
  不同位点类型仍按 site_label 分批，不为成表改名。检验已知金属内的位点预测与新金属外推是不同问题。
  问“能否用于新金属”时，先检查三份 XML、计量和位点，再看 substrate_audit.element_holdout。
  sample_groups 用训练入口相同的关联规则列出每种元素的独立组；先核实 issues 和 unknown_element_samples，
  再看 missing_element_categories 和 missing_groups_by_element。当前 grouped_regression_v1 的
  leave_out_by=element 要求至少两种元素，每种至少两个独立组；同基底多算位点无法补足。
  这只是分组要求，不是精度保证。group_counts_only 或已有 regression_request 都不代表已训练或验证通过。
  确认真实母体及 rotation_group 后，若计划检验新金属，用 leave_out_by=element 且 folds 省略或等于元素数整组留出；
  只有一种金属时不能验证该目标。已有拆分时用 metal_split_csv 复核，formula 填 clean_formula。
  单独导出的 CSV 不替代源 XML、位点或参照证据。若某行身份或计量不符，不得只删错误字段；
  保留原档，另用样本一致的 CSV 子集和 samples 重审合格行。缺证据的行回上游核验。
- 每个吸附胞只有 1 个 H，但孤立参考为 H₂ 时，仍用 `species=["H"]` 和一个吸附原子行号，
  将 isolated 换为真实 H₂ 任务，设 `isolated_coefficient={"numerator":1,"denominator":2}`。
  支持一份明确参考的最简正整数比（默认 1/1），按实际元素计量与电子数核对，不从物种名猜。
  表中 isolated_ev 是**原参考胞**的电子能，scaled_isolated_ev 是扣除项；
  delta_e_ev = adsorbed_ev − clean_ev − scaled_isolated_ev，始终按**吸附体系每胞**计，
  不按吸附分子数再除，也不是 CHE 自由能。不同计量或参考不可拼表训练。
- 若吸附与空基底分别弛豫后又做了静态计算，整批切换 `reference_mode="paired_relaxations"`。
  每个 samples 项增补 `relaxations` 对象，含 adsorbed、clean 两份原弛豫 XML 的
  {task_id,path,source_sha256}，及 `clean_indices_in_slab_order_1based`。例如吸附体系
  Cu/O/H 去掉 H 后对应空基底 O/Cu 的行号为 [2,1]。核对同胞初态基底、约束映射、
  各自末态与各自静态步的原子顺序、几何、方法和电子数，**不要求两支末态基底重合**。
  限固定晶胞、IBRION 为 1 或 2、ISIF 为 0–2、EDIFFG 负值、结束于 NSW 上限前、
  末步可移动方向受力达标且有收敛记录的弛豫。仍取三份静态能量作差，空基底为其自身
  弛豫后的参考。须人工核实最终位点和结构合理性，不能据此判定全局最低能。
- 默认 `cell_comparison="fixed_cell"` 要求全部同胞，并不代表各材料应变相同。
  要比较不同晶格常数，用 `cell_comparison="per_material"` 和 `in_plane_axes_1based=[1,2]`
  （按真实表面选择两条晶格矢量）。每对体系和同材料内仍须同胞。直接由 XML 报告材料晶胞、
  面积和每平方 Å 的参考物数；声明覆盖度相同不等于面密度相同。无应变依据只给原始差值。
  若要同应变分组建模，另给 `unstrained_clean`，以 CSV 的 material_id 为键，值与 clean 同格式。
  例如 Fe 的空基底确为零应变基准才可复用其 clean 引用。此声明不证明平衡；
  仅在各材料相对各自基准的面内度量为等双轴伸缩、线应变一致时才有回归请求。
- 核对 `receipt.rows`、`conditions` 和 `export.content` 中的三项能量、原任务和摘要。
  CSV 的 id:、unit:、sha256: 是防止表格软件改写的文本前缀。此步不训练。独立组不足
  只查表；足够时把 `receipt.regression_request` 原样交给同一工具，再核对分组留出误差。
  不要把原能量项作为输入特征。外部 CSV 的数值与计算任务之间只核对声明的绑定，不证明物理含义。

### 查看已存的电子描述符与缺失来源

将 `electronic-post/sumo_band_dos_render` 在 `dataset.detail=true` 下返回的完整结果
另存为项目内 JSON（最多 32 MiB），核对文件摘要。摘要或分页不能代替完整结果。
不重读原计算目录。按 `dataset.samples` 和 `dataset.feature_columns` 指定样本和性质，
两者分别可省略以使用原顺序；最多选 8192 个单元格。以下为合成样本：

```json mcp=ml_train_evaluate_predictions case=electronic-table
{
  "project_root":"<project_root>",
  "request":{
    "operation":"electronic_table_v1",
    "receipt_path":"<absolute project path>/electronic.json",
    "expected_file_sha256":"<file SHA-256>",
    "samples":["4","2","3","1"],
    "features":["metal.bader_net","dos.metal.s.unpolarized.center_ev"]
  }
}
```

- `receipt.export.content` 为每个样本一行的 CSV。零保留为数值；空值查相应
  `_missing_reason` 列。每个性质有 `_unit` 列。按文本导入标识，避免电子表格自动改写。
- `receipt.rows[].cells` 区分实际性质来源摘要、参考和原子索引，行首摘要是 XML 记录，
  不是所有伴随文件的摘要。核对 `issues`、`source_check`、`source_blockers`；
  声明的母体不代表已验证。工具成功读表不等于原计算成功。
- 位点 DOS 要保存带 `dataset.detail=true` 的完整返回，不能只传曲线或矩阵。检查
  `receipt.window_ev`、`near_fermi_ev` 与 `dos_reference`，用 `rows[].resolved_sites`
  和单元格 `sites/atoms/orbital/spin` 对照投影，别把有限积分窗内的中心当作全带中心。
  `declared_facet` 为 survey 声明；缺失不得从位点名称猜晶面。
  即使曲线相同，也要检查 `source_check` 和 `structure_check_reason`，不要把
  `conflict`、`unknown` 或 `partial` 的读表结果用作训练数据。
- `spin_chgdiff` 是磁化密度差，不是电荷密度差；单位为 μB/Å³。非共线约定、
  未提供自旋通道或缺少磁化网格时，按实际缺失原因排查，不能填零或用电荷值代替。
  可从 `rows[].density_sources` 核对网格、自旋约定和组合与片段文件摘要。
  含自旋密度分量的整批表目前仅供查看；即使原分析成功，CSV 仍标 `unverified`。
- `source_status` 为 `partial` 或 `blocked` 的表只能排查，即使选出的值都不缺失。
  只有完整来源通过原有核对（`complete_dataset_checked=true`），才可按普通候选表规则
  使用 `features` 和原 CSV，仍须核实单位、模型特征、窗口、任务与独立组；
  没有验证标签，也不提交计算。原始电子矩阵训练继续使用下节入口。
- 已核对的完整表另带 `structure_sha256`（原结构文件字节摘要，不是 XML 摘要）。
  用独立的标签 CSV 做普通回归时，可将单来源导出表按 `rows.descriptor_tables`
  关联，例如用 `source="dos"`、`columns={"vasp_states":"dos.cell.total.unpolarized.states"}`，
  从 `receipt.features` 复制完整列定义，只把 `name` 换成别名。保留
  `descriptor_recipe_sha256` 和 CSV 中原名对应的 `<列名>_recipe_sha256`；
  它们用于核对描述符定义、方法与能标，DOS 包括能窗、轨道选择与自旋列，不是某个样本的文件摘要。
  新样本允许有不同原始文件，不能把改过积分窗口的同名列代回旧拟合。
  老表没有配方摘要只能按原声明读取，无法据此验证方法一致；如需核对请从完整回执重新导表。
  按精确样本号和主表母体核对；
  同一结构的不同计算保留各自标签但不得拆为独立组。不同文件摘要不能证明结构不同。
  多个来源都声明结构键时请先核对是否采用同一标识，不能直接混用不同格式的摘要。

### 从项目内电子分析结果建表

用 `electronic-post/sumo_band_dos_render` 的完整成功结果，不能用分页明细、失败结果或摘要替代。
把 `result` 对象作为一个 JSON 文件保存在项目内（不超过 32 MiB），对保存后的原始字节独立计算 SHA-256。
在原 `ml-train/ml_train_evaluate_predictions` 请求中按下例引用，不再另贴 `dataset` 或
`adsorption_study`。示例假设该文件带有完整可用的吸附研究；没有吸附研究时仍须提供同一批
`labels` 和 `target`。路径和摘要须替换为实际值；按真实独立组数调整折数。

```json mcp=ml_train_evaluate_predictions case=saved-electronic
{
  "project_root":"<project_root>",
  "request":{
    "operation":"matrix_regression_v1","seed":7,"folds":2,"trees":4,"export_model":true,
    "feature_matrix":{
      "receipt_path":"<project_root>/full.json",
      "expected_file_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    }
  }
}
```

**多目标共用输入，标签仍分开。** 在 `multiobjective_matrix_v1` 的每个目标及其
`additional_batches` 内，`feature_matrix` 可独立填写上面的文件引用；请使用**不含
`adsorption_study`** 的完整电子分析结果，保留各自的目标、单位、方法、参考和标签。
例如 gap 已有结果、charge 后到时，给 charge 的新增批次填写
`{"feature_matrix": pool_ref, "labels": charge_labels}`，其中 `pool_ref` 是
`predict_multiobjective_v1` 筛选原池时使用的同一项目文件引用。保留旧批次和反馈链，
不要把 gap 的 `reuse_descriptors_sha256` 转给 charge。核对
`receipt.reopened_electronic.targets.<目标名>.batch_sources`（首项是初始矩阵）、
`late_from_plan` 及余额。相同路径与摘要在一次请求中只读一次，64 MiB 总限制仍按每次引用计。

联合选样时可把完整的成功 `multiobjective_matrix_v1` 回执存为项目内 JSON（≤32 MiB）。
在 `predict_multiobjective_v1` 中用 `bundle={"receipt_path":"<模型文件绝对路径>","expected_file_sha256":"<模型文件摘要>"}`
替代整包，`expected_bundle_sha256` 仍取原训练时独立保留的模型包摘要。仅限数据型森林或受限公式。
`feature_matrix` 指向的则是候选电子结果文件，不要混用两个文件的摘要。

核对 `receipt.reopened_electronic` 的文件与矩阵摘要、`receipt.matrix.trainable_samples` 和
`receipt.request.rows`。仍按原规则核验描述符、任务、样本、来源、单位和能量分解；不会沿文件内的路径再读计算文件。
多批次时，只需再加
`"additional_batches":[{"feature_matrix":{"receipt_path":"<project_root>/second.json","expected_file_sha256":"<second SHA-256>"}}]`。
按文件顺序接入，每份最多 32 MiB，单次所读电子结果合计最多 64 MiB。带完整吸附研究时，
沿用各自已核对的标签，不能混入另一参考或方法；没有研究时仍按原规则为各批指定 labels。
同一材料的不同计算使用不同任务和样本标识，原材料、母体与结构关联不能因分批而重命名。
即使吸附物坐标不同，跨批复用同一洁净基底文件也须沿用原 material_id 和 parent_id；遇到 clean_source_conflict，按提示的两个样本回查并修正上游分组后重新导出。共用孤立分子参考不合并各基底。
普通留组使用 folds；有显式留出轴时遵照原研究设置，不把分批当作分组。

把完整成功的模型结果保存后，用 `grouped_parity_v1`、`scope="out_of_fold"`、
`export_format="csv"` 查看 `parent_diagnostics.worst_sample`。
`electronic_batch_1based` 从首批为 1 起算，`electronic_receipt_sha256` 对应原结果文件摘要
（内联批次为空），结合 sample_id、task_id 和 source_sha256 定位原计算。
以上为模型回执中留存的来源，不重新读取电子结果文件、训练或验证来源真伪。

对已保存的同一特征定义做 `predict_grouped_v1` 预测时，`feature_matrix` 也可用这种引用，另传固定的
`artifact` 和 `expected_sha256`。带研究标签的结果只用于数值复算，不能作为盲选池；
需要选样时应使用独立的无标签候选导出。训练行复算不能当作独立测试。

### 回收 VASP 多步力标签

用同一次运行的项目内 XML 与 OUTCAR 及独立留存的字节摘要。以下为合成示例，
离子步从 1 起算，严格递增，每次最多 128 步、每帧最多 128 个原子。
仅限三维周期，真实输出将 `evidence_kind` 设为 `native`。任务、方法、能量参考与母轨迹
都须来自原计算；跨重启分段沿用相同母轨迹与分区。

```json mcp=ml_train_evaluate_predictions case=vasp-trajectory-labels
{
  "project_root":"<project_root>",
  "request":{
    "operation":"vasp_trajectory_labels_v1",
    "xml_path":"<absolute project path>/vasprun.xml","xml_sha256":"<retained XML SHA-256>",
    "outcar_path":"<absolute project path>/OUTCAR","outcar_sha256":"<retained OUTCAR SHA-256>",
    "steps":[1,2,3,4,5,6],"task_ref":"synthetic-relax-a","method_ref":"synthetic-pbe",
    "evidence_kind":"synthetic","parent_id":"salt-a","trajectory_id":"mother-a",
    "split":"train","energy_reference":"synthetic-free"
  }
}
```

检查 `receipt.steps`：只有已对齐且有电子收敛证据的帧进入 `revision_request`。
使用既有原生读取器的电子自由能（已扣除外压 PV 项，非零展宽外推能量或含离子动能的总能），
原始笛卡尔力 eV/Å 和可用的拉伸为正应力 eV/Å³。未确认收敛不等同明确失败。
若扣 PV 后的能量与最后电子迭代均有记录但相差超过原生伴随文件核对容差 0.002 eV，
查看 `electronic_free_energy_needs_reconciliation`。这不是判定计算失败：
按 [ASE 的 VASP XML 读取说明](https://ase-lib.org/_modules/ase/io/vasp.html)，
最后电子迭代可能不包含经典色散修正。查看 `electronic_minus_scf_ev`（已扣外压的电子自由能减末次电子迭代自由能）、
`pv_ev` 与两种原值；不能仅由差额推断修正来源。

弛豫任务可加 `"oszicar":{"path":"<same run>/OSZICAR","sha256":"<retained SHA-256>"}`，
与同目录的 `vasprun.xml`、`OUTCAR` 核对。仅接受从第一步连续、行尾完整的弛豫记录。
只有同一步 F 在打印精度内确认已扣 PV 后的值且能区分末次电子迭代值，才解除上述待复核状态；
E0、仅符合含 PV 能量的值不能替代。核查摘要关联的任务身份，文件同目录不证明来源相同。
这是同一计算中不同输出的交叉核对，不是独立实验或盲测。
保留截断前缀须显式 `accept_complete_prefix=true`，仍在写入或缺少最终日志记录的帧不能据此补齐。
核查来源和分区后，若有可用帧，可将整个 `revision_request` 作为 `ml_train_mlp` 的 `request`，
提供项目根和已有的证据输出目录；续加时另带 `previous` 指向数据集回执。
这不会运行训练，不证明离子优化完成，也不等同静态单点重标。

## 评估模型对未见金属的预测效果：新金属留一元素交叉验证（限单金属，非合金）

先按 [ML05](decisions.md) 核对外推对象。这里用同一吸附物、同一能量参考的单金属表面，按基底元素轮流留出，**每折重新训练**，不是评分已有模型。合金按配方留出时，组分可能仍在训练集中；不能只标主元素。要验证未见元素，须从完整组成核查训练集不含目标元素，不能直接套用本例。

两个模板沿用 [grouped-csv](../SKILL.md)。将项目根、项目内 CSV 绝对路径和独立保留的文件 SHA-256 换成实值，按真实方法修改列声明。首例表头：

`sample_id,material_id,parent_id,rotation_group,source_sha256,element,width,delta_E`

从原记录追溯材料、母体、旋转组、逐样本来源摘要和元素符号。来源摘要不能用整表摘要代替。相关构型共用相应组标识，不按行编造独立性。至少两个类别，每类至少两个独立来源组；同源组跨类别或标签不全时，先回查数据，无法确认就报告证据不足。

已有审核过的单目标吸附标签表，先用 `metal_split_csv` 查既有 split 的元素交叉，再按以下示例整元素留出。
材料和母体按真实来源分组，不把不同位点当独立基底，也不要把确实独立的不同材料来源全改名为元素符号；
由 element 列负责整元素隔离。这与稀疏多目标按 material_id 绑定元素的入口不同。
将拟合回执用 `grouped_parity_v1`、`scope=out_of_fold` 重开查 transfer.element_rows 和 overlapping_parent_rows。
即使母体无交叉，seen 仍表示这一折见过同一元素，unknown 也不能证明未见。比较 macro_mae 和
macro_baseline_mae（训练折中位数），勿用行数代替金属数或把折外误差冒充独立测试。

重开时加 `plot=absolute_error,export_format=svg`，看 `transfer.unseen_by_element`（只含各折训练没见过且有实测标签的行）。图下按组等权 MAE 从高到低列前十，`model_minus_median_group_mae` 非负表示该元素不支持按本模型扩算；负值也不是泛化保证。先按 worst_groups 和 CSV 核对基底、单位和参照，不按留出误差挑训练点。真正没有标签的金属误差未知。

想知道补哪些才能验证：在上述单份 `grouped_parity_v1` 上加 `prospective_candidates`，逐条给 sample_id、element、material_id、parent_id、rotation_group 和 selection_basis；不传标签或预测值。按旧误差定向选的填 `error_directed`，有看结果前冻结的依据才填 `predeclared`，否则 `unknown`。查 `prospective_review.records` 的 linked_partitions（母体关联）、element_partitions（元素曾出现在哪些划分）和 candidate_family（同族位点非独立）。同母体只能查位点；定向新增母体只能作挑战，不能回称盲测。换金属只看 review_new_element_reservation，换位点诊断可核对 linked_family_diagnostic_only 是否确属目标母体、是否真是不同位点。按 candidate_family 计独立组（含经历史行相连的别名），族名不是推荐构型；算多个位点仍按实际计算次数计费。跨元素验证需另保留未曝光元素及其全部母体，不拿这些点训练或调参。此处只查声明的身份，不证明几何、留出时序或标签可比。

已有无标签 CSV 可直接传 `"prospective_candidates":{"csv_path":"项目内 CSV 绝对路径","expected_file_sha256":"原文件摘要"}`，不必逐行转写。最多 128 行，列名同上，必需 sample_id、element，可附 task_id、source_sha256、structure_sha256。缺母体等分组信息不能确认独立；不要混入标签、预测分数或描述符。按返回的 file_sha256 和 csv_record_number（表头为 1）核对原行，文件固定不证明物理身份。

**Fragment:** 单金属留一元素：按真实来源填写 element、material_id、parent_id、rotation_group、source_sha256；合金和同金属换面不适用。仅内部交叉验证，不证明泛化能力。
```json mcp=ml_train_evaluate_predictions case=unseen-metal
{
  "server":"ml-train", "tool":"ml_train_evaluate_predictions", "execution_mode":"assist",
  "arguments":{
    "project_root":"<project_root>",
    "request":{
      "operation":"grouped_regression_v1", "leave_out_by":"element",
      "rows":{"csv_path":"<absolute project CSV>", "expected_file_sha256":"<CSV SHA-256>"},
      "features":[{"name":"width","unit":"eV","source":"synthetic"}],
      "target":{"name":"delta_E","unit":"eV","source":"synthetic"},
      "trees":12, "seed":7
    }
  }
}
```

## 同种金属的新晶面：按晶面族分组评估模型对未见晶面的预测误差

保留上例表头，另加 `material_class` 列。固定金属和晶相，用结构来源核实且合并对称等价面的晶面族作类别，如 `fcc-111`、`fcc-100`。只留新母体不保证留出整个晶面族；若同一母体跨族，不能拆开同源组凑折数。

**Fragment:** 同金属未见晶面按真实晶面族填 material_class，保留材料、母体、旋转组和来源摘要；缺少可核查的晶面分组则证据不足，不是留元素。
```json mcp=ml_train_evaluate_predictions case=unseen-facet
{
  "server":"ml-train", "tool":"ml_train_evaluate_predictions", "execution_mode":"assist",
  "arguments":{
    "project_root":"<project_root>",
    "request":{
      "operation":"grouped_regression_v1", "leave_out_by":"material_class",
      "rows":{"csv_path":"<absolute project CSV>", "expected_file_sha256":"<CSV SHA-256>"},
      "features":[{"name":"width","unit":"eV","source":"synthetic"}],
      "target":{"name":"delta_E","unit":"eV","source":"synthetic"},
      "trees":12, "seed":7
    }
  }
}
```

两例都检查 `receipt.folds` 的 `held_out`、训练和测试组数、MAE 与训练中位数基线，再比较类别等权的 `macro_mae` 和 `macro_baseline_mae`。结果仅描述这些声明分组的内部交叉验证，既不验证原始结构，也不能代替独立盲测。

## 单原子吸附近邻表

已有 `vasp_modeling_adsorbate_candidates` 的成功 result，想先检查特征能否区分候选？先查 MCP；
没有坐标转表入口时，在允许本地脚本的项目环境（安装项目 ML、VASP 包及 ASE）运行
[site_features.py](../scripts/site_features.py)。从项目根目录示例：

```bash
python .codex/skills/chem-ml-real-compute-runbook/scripts/site_features.py poses.json sites.csv
```

输入是原始 result 对象而非请求或调用外壳（1–128 项）；只新建 CSV，不覆盖。标准输出 JSON 是
`ml-data/ml_data_freeze_dataset` 的 request；指定 CSV 所属 project_root，将返回 snapshot 原样交
`ml_data_validate_snapshot` 重开。脚本核验结构与候选序列摘要；按 sample_id、structure_sha256、零基锚点、
parent 和 source_refs 中的文件摘要回查。位点名只作为声明的初态类别，不进特征。所有记录同属 preview，
无能量、无训练或独立测试；冻结只固定数据，不核准位点。

- 仅限单元素平坦基底、ab 周期、沿正 c 法向一侧、显式声明一个 adsorbate 原子和一个位点；其余必须为 substrate。
  需要至少三层，层内起伏 ≤0.01 Å、层间隔 ≥0.5 Å；从锚点至最底层法向距离须小于法向胞高的一半。
  先核实真空、无跨层混叠、完整表层与足够大的面内超胞；不用于多原子、台阶、重构或混合层表面。
- L1–L3 按表面向内排列。每个显式基底原子取一个最小镜像，列为该层最近距离、并列最近原子数
  （容差 1e-5 Å）与最小面内投影距离。并列数不是无限晶格配位数。
  理想 Cu(111) 三重空位第一层可能完全相同；检查次层及第三层是否有原子正对锚点。
  无法确认晶面、堆垛或终态时不据此赋位、判键或推断稳定性。

### 不同起点是否落入同一末态？

若这一批已有完整的 `vasp_real_adsorption_qualify` result（含 `geometry_equivalence.groups`），
拿归档时独立记录的文件 SHA-256、每个起点的 VASP 输入预览 result 和本项目已授权的输出根目录：

```bash
python .codex/skills/chem-ml-real-compute-runbook/scripts/site_features.py poses.json checked.csv \
  --qualification review.json --sha256 "$REVIEW_SHA256" --output-root "$RUN_ROOT" \
  --previews previews/*.json
```

- 只支持一批一对一、原子不重排且坐标不变的初态。用 ASE 按原序重建源 POSCAR 摘要，经
  `structure_identity` 和预览 POSCAR 正文对到实算 POSCAR，允许预览添加冻结标志，不按文件顺序配对。
  每个输出目录须是根目录的直接子目录。核验 POSCAR、CONTCAR、OUTCAR、vasprun.xml 摘要和已收敛终帧的
  对齐记录；缺项、序号错乱或分组不全时先回上游复审。摘要只能核对既有记录，不独立证明计算真实。
- 按 `review_sha256`、`review_row_1based` 查原行与身份事件；`retain_initial_label=False` 的轨迹保留供核查，
  不能把末态能量贴回原位点。`endpoint_group` 是同一回执内的几何防泄漏组，不是独立稳定态数。
  不可直接拼接不同批次判断等价，需统一复核。
要核对现有训练集，把 `--existing-splits old.csv` 加到上面的命令（在 `--previews` 前），
用一个未占用的输出文件名。旧 CSV 须覆盖同批全部候选：每个 `sample_id` 唯一，`structure_sha256`
为建模候选摘要，`split` 为原分区。行序任意；缺列或身份依据不足时先向数据提供方索取映射，不按顺序填。
原表有 parent、review_sha256、review_row_1based、initial_poscar 或 final_contcar（后两者也支持
带 _sha256 后缀）时一并核对。仅引入划分，按 `split_source_record_1based`（不含表头）和
request 最后一个 source_refs 摘要回查旧表；不复用旧组号、标签或特征，不改原件。

将返回的 request 原样交 `ml_data_freeze_dataset`。此模式先检查 endpoint_group 再查 parent；
若报 `split_leakage`，在新 CSV 按报错组查所有 sample_id 与 split。入口只报首个冲突，不要删掉组列绕过。
通过只说明该预览未见这两类跨区冲突，不验证旧表标签、模型或独立泛化；只有一个母体不能作为跨材料盲测。

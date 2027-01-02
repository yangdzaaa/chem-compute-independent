# 多保真稀疏观测

先看 `receipt.fitted_layers`。没有可拟合层时返回 `blocked`，只有部分层可评估时返回 `partial`。按 `receipt.layers.<key>.reasons` 逐层查缺失证据，保留已有观测。未评估的层不能作为通过项参与排序。

主体、任务、母体、旋转组和观测标识都要可追溯。方法、单位、保真层、计算设置和参考态也不能用 `?`、`unknown`、`NaN`、`null`、`none`、`n/a` 或 `<NA>` 代填。即使某层样本不足以评估，也要检查其证据。换用真实标识后重跑，核对各层原始观测和共用留出划分。

用 `ml-train/ml_train_evaluate_predictions` 的 `sparse_multiobjective_v1` 处理同一批主体的不同观测子集。一层对应一个目标和一个保真层。层的 `key`、`objectives` 的键和 `paired_baseline` 必须逐字匹配，不接受首尾空白。若出现近似重复的键，先核实原始层名和优化方向，不要自动去空格合并。先核对主体、描述符来源和标签来源。每层必须保持单位、参考态和计算口径一致。低成本结果要单独成层，不能补进高成本标签。没有观测时传空数组，实测零值照常传入。

只有化学式和面指数时，先用 `ml_train_evaluate_predictions` 只读检查原表，不用提交描述符或目标：
`{"operation":"sparse_multiobjective_v1","metal_split_csv":{"csv_path":"项目内 CSV 绝对路径","expected_file_sha256":"原文件摘要"}}`。
必需列 formula（裸基底化学式，如 Pt16）、facet；核对原划分要有 split（train/calibration/test），
可附 sample_id、site、element、material_id。其余列不参与判断。只识别单元素符号及可选正整数下标，不判定金属性。
看 records 的原记录序号与 issue，合金、未知或元素冲突先核实。没有 train/test 或记录不全不能证明隔离。
查 elements_by_split 和 split_overlap：如 Pt16(100) 在 test、Pt24(111) 在 train，原模型并未留出 Pt。
按原定外推元素在副本中把对应全部晶面与位点留在同一分区；按 fragmented_material_ids 合并同元素的材料组，
保留原母体关联，再检查。已看过的测试结果不能当新盲测。训练前另备符合下方格式的特征和标签表，不把 formula 当特征。

要检验新金属泛化，单金属面板应把同一金属所有晶面、位点的 material_id 统一，逐行声明 element，并将整个金属放在同一分区。只留一块晶面时，另一面可能已入训。逐层查 oof 和 test 的 element_transfer 及各预测的 training_element_status：seen 表示该折该层已学过同元素标签；unseen 才是未见元素；unknown 无法确认。数不同金属看 elements，不把位点行数 rows 或母体组数当金属数。即使 expansion 返回 review 也不保证新元素泛化。

只想判断第一批回算后是否能缩小筛选范围，不必手抄训练参数。给 `ml_train_evaluate_predictions` 的 request 仅传 `operation="sparse_multiobjective_v1"`、`review_only=true` 和 `previous_panel={receipt_path,expected_file_sha256}`。原调用成功但所有层都无法评估时，也可保留完整路由结果重开清单。核对 label_inventory 的训练行数与独立组数、joint_test 和 expansion。若 hold，只按 retained_plan 中既有预算和选中的缺项做人工复核，不按模型淘汰候选；budget_exhausted 就不再补算。同一金属上的两个方向不是两个独立金属；重命名或重新导出也不能把同一 observation_sha256 当新证据。此复核不重读原 XML，不再训练，也不产生新授权。

下例是可运行的合成数据，哈希为夹具标识。替换项目路径。实用时按来源填写哈希、任务号、主体分组和标签证据。仅检查声明与关联，不读取原始电子结构输出。若使用已有 DOS 导出，传完整 `feature_matrix` 并移除 `features` 和每行的 `values`，保持样本、任务、来源哈希与矩阵一致。

```json mcp=ml_train_evaluate_predictions case=sparse-layers
{
  "project_root":"<project_root>",
  "request":{
    "operation":"sparse_multiobjective_v1",
    "seed":7,"trees":8,"export_model":true,
    "features":[{"name":"distance","unit":"angstrom","source":"fixture geometry"}],
    "subjects":[
      {"sample_id":"s0","task_id":"desc-0","source_sha256":"1111111111111111111111111111111111111111111111111111111111111111","material_id":"m0","parent_id":"p0","rotation_group":"r0","split":"train","values":[0.5]},
      {"sample_id":"s1","task_id":"desc-1","source_sha256":"2222222222222222222222222222222222222222222222222222222222222222","material_id":"m1","parent_id":"p1","rotation_group":"r1","split":"train","values":[0.75]},
      {"sample_id":"s2","task_id":"desc-2","source_sha256":"3333333333333333333333333333333333333333333333333333333333333333","material_id":"m2","parent_id":"p2","rotation_group":"r2","split":"train","values":[1]},
      {"sample_id":"s3","task_id":"desc-3","source_sha256":"4444444444444444444444444444444444444444444444444444444444444444","material_id":"m3","parent_id":"p3","rotation_group":"r3","split":"train","values":[1.25]},
      {"sample_id":"s4","task_id":"desc-4","source_sha256":"5555555555555555555555555555555555555555555555555555555555555555","material_id":"m4","parent_id":"p4","rotation_group":"r4","split":"train","values":[1.5]},
      {"sample_id":"s5","task_id":"desc-5","source_sha256":"6666666666666666666666666666666666666666666666666666666666666666","material_id":"m5","parent_id":"p5","rotation_group":"r5","split":"train","values":[1.75]},
      {"sample_id":"s6","task_id":"desc-6","source_sha256":"7777777777777777777777777777777777777777777777777777777777777777","material_id":"m6","parent_id":"p6","rotation_group":"r6","split":"train","values":[2]},
      {"sample_id":"s7","task_id":"desc-7","source_sha256":"8888888888888888888888888888888888888888888888888888888888888888","material_id":"m7","parent_id":"p7","rotation_group":"r7","split":"train","values":[2.25]}
    ],
    "layers":[
      {"key":"low","fidelity":"screen","target":{"name":"binding","unit":"eV","source":"fixture potential"},
       "reference":"clean+O","settings_hash":"fixture-screen","observations":[
        {"sample_id":"s0","label":0,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-0"}},
        {"sample_id":"s1","label":-0.2,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-1"}},
        {"sample_id":"s2","label":-0.7,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-2"}},
        {"sample_id":"s3","label":-0.8,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-3"}},
        {"sample_id":"s4","label":-1.1,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-4"}},
        {"sample_id":"s5","label":-0.9,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-5"}},
        {"sample_id":"s6","label":-0.6,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-6"}},
        {"sample_id":"s7","label":-0.4,"label_evidence":{"kind":"mlp","method":"fixture-screen","unit":"eV","artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","observation_id":"row-7"}}
      ]},
      {"key":"high","fidelity":"refined","target":{"name":"binding","unit":"eV","source":"fixture single point"},
       "reference":"clean+O","settings_hash":"fixture-refined","paired_baseline":"low","observations":[
        {"sample_id":"s0","label":0.1,"label_evidence":{"kind":"dft","method":"fixture-refined","unit":"eV","artifact_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","observation_id":"row-0"}},
        {"sample_id":"s1","label":-0.15,"label_evidence":{"kind":"dft","method":"fixture-refined","unit":"eV","artifact_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","observation_id":"row-1"}},
        {"sample_id":"s4","label":-0.93,"label_evidence":{"kind":"dft","method":"fixture-refined","unit":"eV","artifact_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","observation_id":"row-4"}},
        {"sample_id":"s6","label":-0.51,"label_evidence":{"kind":"dft","method":"fixture-refined","unit":"eV","artifact_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","observation_id":"row-6"}}
      ]},
      {"key":"saddle","fidelity":"refined","target":{"name":"barrier","unit":"eV","source":"fixture path"},
       "reference":"initial","settings_hash":"fixture-path","observations":[
        {"sample_id":"s1","label":0.4,"label_evidence":{"kind":"dft","method":"fixture-path","unit":"eV","artifact_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","observation_id":"row-1"}},
        {"sample_id":"s4","label":0.22,"label_evidence":{"kind":"dft","method":"fixture-path","unit":"eV","artifact_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","observation_id":"row-4"}}
      ]}
    ],
    "objectives":{"high":"minimize","saddle":"minimize"}
  }
}
```

- 接电子分析结果时，去掉 `features` 和各主体的 `values`，改用同次生成的 `feature_matrix` 与 `dataset`，或 `feature_matrix={"receipt_path":"项目内电子分析结果 JSON 绝对路径","expected_file_sha256":"保存时的文件摘要"}`（不附吸附研究）。保留主体和各层独立的观测证据。核对 `structure_groups`：相同结构文件摘要的主体不能跨训练和测试分区，但同主体可按层补标，不会把另一层的标签当实测。仅给裸矩阵时该字段为 null，不能证明结构独立。文件摘要也不能识别改写后的几何等价结构，仍须提供母体与旋转组。
- 核对 `observation_count=14`、各层的 8/4/2 条记录和 `folds`。按材料、母结构、旋转组三类关系的传递闭包留组，未观测主体也可连接两组。同源主体共同划入 train、calibration 或 test 中的一个分区。遇到泄漏，从源记录恢复身份并重划整组。新增观测时只添加新测值，按原 ID 完整重放请求。
- 沿用分组回归的三组下限，每次留一组时至少保留两个训练组。组数不足的层返回 `not_evaluable`，仍保留原观测与配对差。只有 s1 和 s4 同时实测两个排序目标，s4 为第 0 层 Pareto 前沿。其余训练主体只进 `needs_labels`。校准和测试主体均不参加排序。实测排序不代表预测资格。
- 查看 `oof.groups`、逐组等权 MAE 和测试集。每折重算训练中位数与标准化 Ridge（α=1），与相同留出组的随机森林比较。用 `paired_baseline` 声明同名、同单位和同参考态的另一层，按同一主体报告低成本值减目标值。`paired` 同时列出逐行和各组等权的匹配误差。比较预优化结果前先核实物种和初末态对应。
- 跨保真基线允许不同方法和设置。声明了反应能或活化能口径（`energy_kind`）时，两层口径必须相同，且每对的 `reaction_context` 都要完整一致。通用表未声明上述字段时仍按原主体配对。核对 `excluded_pairs` 的未配对原因和 `observed_pairs.<分区>.count` 的有效对数；剔除不兼容配对不会删除单层观测。
- 若为某层预设了目标单位下的 `max_group_mae`，查看 `agreement.both_above_tolerance`。这里列出森林与 Ridge 预测的平均绝对差在容差内、两者 MAE 却都超限的组。模型一致或树间分散度小不能证明误差小。
- 需要区间时给相应层设置 `coverage`，例如 0.9，并给该层实测主体提供 `element`、`species` 和独立的三个分区。按校准组最大绝对残差定半径，用测试组检查整组覆盖。校准组不足时不生成区间，查看 `calibration.status`。测试中缺少训练或校准支持的元素和物种组合列入 `unsupported_test_subjects`，此时区间仅作诊断。单层覆盖不保证多个目标同时覆盖。
- 查看 `joint_test`。即使各层都有独立测试组，也可能测的是不同主体。联合判断至少要有两个独立测试组各含一个全目标实测主体，且训练集内至少有一个主体实测所有关键层。
- 想核查有没有把差的排在前面，先固定目标和方向。多个目标均可评估且共同实测的测试组至少两个时，查 `joint_test.blind_front`。比较预测与实测 Pareto 前沿的样本 ID，precision 表示预测入围中实测也入围的比例，recall 表示实测入围中被找回的比例。中位数基线把所有对象排成并列，不能只看召回。完全错过实测前沿时，即使分层 MAE 很小也建议 hold；部分命中还需查错排和近简并。只比较共同实测测试池，不是全库验证、活性结论或指定预算下的命中保证。若旧回执没有此字段，不能推断通过。
- `expansion` 是本操作的保守筛查建议。各关键层须事先给出 `max_group_mae`，各组不超限，测试特征均在训练范围内，分组和测试等权 MAE 都优于两条简单基线。指定配对层时还需测试配对齐全，按组等权优于配对基线。请求区间时还需上下文有支持且测试组覆盖达到要求。任何缺口均为 hold。满足时仅提示 review，仍需独立核验域外误差和计算成本。本例没有测试组，不支持扩算。
- 需要复测新主体时，设置 `export_model=true`，将可拟合层的 `artifact` 及独立保存的 `artifact_sha256` 传给 `predict_grouped_v1` 的 `artifact` 和 `expected_sha256`，沿用特征顺序、名称和单位。预测不能替代实测排名。使用 DOS 矩阵做独立筛选时，已见主体、同组近亲及留出集旧观测不能作为新证据。已对齐多目标训练和联合预测继续使用原有 `multiobjective_matrix_v1` 与 `predict_multiobjective_v1`。

## 有限预算内补齐实测目标

在上例的 request 里加 `"completion":{"budget":{"cost_unit":"credit","total":14,"spent":1,"reserved":1},"layer_costs":{"high":4,"saddle":6},"max_parents":2}`。仅计算训练主体所有缺失目标的增量总成本，按成本、样本 ID 排序，每个连通组最多选一个主体。本例可用 12，s0、s6 各只缺 saddle，合计 12。信息补齐建议与 `expansion` 分开：没有独立测试时仍可做计划，但不是模型推荐扩算、授权、真实费用或计算提交。

- 核对 `receipt.completion.selected` 的样本、任务、源和结构摘要；结构摘要只在绑定电子数据集时可用。若同一结构摘要的另一主体已有所缺层，先查 `same_structure_review`，不自动重复安排或复制标签。某目标层完全无观测时无方法依据，先按普通面板核实首个观测。
- **整帧 ExtXYZ 的补算前核对**：内联特征表规划时，把每个主体的单帧文件 SHA-256 放入 source_sha256。重放原请求并附 previous_panel 和 `completion_extxyz`（所有 sample_id，包括留出与已标注样本，映射到项目内绝对文件路径；每份 ≤256 KiB、1–128 原子、显式 PBC、满秩盒）。只读复核原入选清单，不与 completion_preview 同传。对照 sources、conflicts 和 eligible_for_review；同几何但换名、原子重排、共同平移或周期像不应再算作独立样本。按晶胞度量、分数坐标七位小数及原周期轴筛查，不识别所有近似或换基构型，约束和方法不同仍须人工复核。不自动替补、转移标签或提交。
- **吸附单点几何预览（可选，不是回填）**：仅限内联 features、single_points 预算。规划前把裸面 LocalStructureSnapshot 的 content_sha256 放入主体 source_sha256，不是裸面文件字节哈希；填写 element 和 reaction_context（site 为 atop/ontop、bridge 或 hollow，stoichiometric_basis 为 `one adsorbate per cell`）。不要为匹配旧计划替换哈希。重放原请求，保留原观测或每层均传空数组，加下述 previous_panel 和 `completion_preview`：slabs、adsorbates 为两组快照，distance_angstrom 为锚点高度，kpoints 如 [3,3,1]。客体 structure_id 与目标名必须相同，按原子次序命名，如 Eads-OH 的 0 号 O 作锚点。existing 用上轮 completion_key 映射到 in_flight 或 receipt，无已知工作传 {}；这只是声明，不查队列也不验算。检查 receipt.items：已声明、缺基底、缺客体或位点不唯一不补位；只对 preview 项复核 candidate、冻结层与方向后传 preview_call。仅返回单点输入预览，不核准设置，不是吸附能。回填前移除 completion_preview，并仍指向原计划而非预览。
- **比较方向**：在相同计划中逐次替换一个客体快照或调整高度。用 `candidate.candidate_id` 和 `output_sha256` 区分种子，用 `completion_key` 识别同一个待补标签，不重复计费或扩算。核对 `anchor_site` 位点及分数坐标、0 号锚原子和覆盖数。需扩展位点或方位时，用 `vasp_modeling_adsorption_sites` 核位点，再用 `vasp_modeling_adsorbate_candidates` 指定方位和覆盖数对应的位点分数；按同基底、同计量、同条件分开比较。枚举顺序与种子数均不代表稳定性；需同参照、同方法能量并核对弛豫后物种和位点。
- **廉价打分**：`ase_emt_coverage` 只核对当前 ASE 参数表。缺参数（如 Co）时不要用 EMT；H/C/N/O 为非标准示例参数，只能演示流程。按同种基底和同计量分组，将候选及对应哈希装入 `vasp_modeling_structure_screen_preview` 的 manifest。预览 planned 不算打分；只有获准本地执行且返回 `status=ok`、`local_backend_executed=true`，并逐一匹配结构摘要后，才可报告同组相对势能。不能用覆盖态总能直接回填吸附能，也不能用它判定跨金属活性。
- **同一补项按姿态择一预览**：在上述 `completion_preview` 中显式设 `emt_screen: []`，把同一 structure_id 的不同方向客体快照放进 adsorbates。每个入选的 completion_key 使用自身预算中的一个缺项，不借用其它缺项。工具按源基底和该键组清单并设 top_k=1，首次只返回 `items[].screening_call`，不自动执行。经允许在本地另行调用并保存完整结果，重放原请求，把 emt_screen 改为这些项目内 JSON 的 `[{receipt_path,expected_file_sha256}]`。按清单摘要匹配，核对有效期、ASE 版本、候选、排名和几何预览；只核一致性，不认证来源。对 `receipt_checked=true` 项，按 `selected_candidate_id` 查 `poses`，备选不丢弃，仅胜出者有 `preview_call`。核对 `static_preview_count`、`static_preview_cost` 及 `completion.remaining_before_plan`，非实际扣费。unsupported_emt 保留未打分构型，不占用其他名额；要人工指定方向则移除 emt_screen 并只传一种方向。勿将代理总能作为回填。
- **复用后有新进展**：不要改已绑定的 completion.budget。在 completion_preview 中同时传原 emt_screen 文件列表、按 completion_key 更新的 existing 和当前累计 `current_budget={cost_unit,total,spent,reserved}`，已完成及在途占用在账内只计一次。可用额度 current_ceiling 不超过原计划。原顺序逐组保留尚缺整套的费用 pending_bundle_cost，不够的标 budget_deferred；已回执、在途和延期项不会再给调用。过期标 expired_emt，只保留从原输入重建的构型，不沿用排名、不自动补位。若确要刷新，审查后仅从列表去掉过期回执，重新取得该项本地筛选请求。existing 是声明，不会自动入训、改账或查询队列。
- **指定方向的吸附能回填**：只对有效筛选且已选中的单点，重放上述预览，并将 completion_preview.adsorption_return 指向项目内用路径和摘要固定的 `adsorption_table_v1` **请求 JSON**，不是导出 CSV 或手填总能。仅 frozen_slab；adsorbed.task_id 用 selected_candidate_id，clean.task_id 用主体 task_id；CSV 沿用原样本、材料、母体、旋转组。预先用同一口径的表建立 Eads- 层（eV/cell、vasp.final_energy.v1、settings_hash 取 settings_sha256、reference 为 isolated: 加孤立项摘要），历史观测保留 observation_sha256。工具重读三个 XML 并按入选 POSCAR 核坐标和原子次序。只在 `completion_return.status=ready_for_review` 时审查其 request 后交回原入口；不修改旧面板或重复加账。review_only 留候选不领标签。此处核对文件与几何一致性，不能认证执行方，合成样本不得混入真实训练集。
- 保存本轮完整工具结果。材料、分区、描述符、层声明、目标、初始预算和单价保持原样；加 `request.previous_panel={"receipt_path":"项目内上轮结果绝对路径","expected_file_sha256":"文件字节摘要"}`。各层 `observations` **只传新增观测**，无新增传空数组。每个新增项含 `sample_id`、实际 `label`、原层同方法同单位 `label_evidence` 及对应 `completion_key`（来自 `selected[].completion_keys.<层键>`）。该键绑定面板与观测历史，不验证原始文件或物理状态。必须核对真实来源；不能把代理势结果当 DFT。
- 仅在上一轮计划全部返回时按此法重训；未完成或失败不填零、不替换样本，不以此入口自动重试。回执的 `completed`、`previous_receipt_sha256` 和 `remaining_before_plan` 记录接续；只继承上一轮未分配额度。费用或保留额变化须重新核账并按完整实测面板另立计划。看到 `budget_exhausted` 时停止本预算计划，其他缺项仍在 `needs_labels`。重复提交旧回执只是重放，不是持久账本。

要用上例的高保真层预测新主体，将同一份完整工具回执存为项目内 JSON，仍调用 `ml_train_evaluate_predictions`。将 `request` 设为：
`{"operation":"predict_grouped_v1","artifact":{"receipt_path":"项目内回执绝对路径","expected_file_sha256":"保存时文件摘要","layer":"high"},"expected_sha256":"单独保留的 layers.high.artifact_sha256","features":[{"name":"distance","unit":"angstrom","source":"fixture geometry"}],"candidates":[{"sample_id":"new","values":[0.82]}]}`。
只对原先已导出模型的层可用。也可沿用原 DOS 候选矩阵入口。核对 `reopened_training` 中的层、方法、参考态及 `unevaluated_layers`：路由结果为 `partial` 时只能复用其中可评估层，不能据此认定整个面板通过。完整回执不含原训练表，不能据此重建训练集或核实原始测量。

要从归档结果画图或找最差样本，把完整成功回执存为项目内 JSON。在同一工具传
`request={"operation":"grouped_parity_v1","receipt_path":"项目内回执绝对路径","expected_file_sha256":"保存时的文件摘要","layer":"high","scope":"out_of_fold","export_format":"csv"}`。
`layer` 是层键；换成 `svg` 看预测对参考值，附 `plot="absolute_error"` 看模型与训练中位数的绝对误差对照。只有另留了有实测值的测试集才用 `scope="independent_test"`。
核对 `missing_labels`（分区内未观测，不评分）、`worst_samples`（按绝对误差）和 `points_sha256`（核对图表同源）。
`observation_index` 为本层存档 observations 的零起始位置，非原表行号；残差为预测减参考，不含校准样本。只读重放不适用另配权重、双模型或重拟合线性基线的参数。

各层保留未在该层观测到的同组成员和留出主体的身份，用于阻止再次入选，训练仍仅使用该层实测标签。保持 `sample_id`、`task_id`、`observation_id`、`material_id`、`parent_id` 和 `rotation_group` 逐字匹配，不接受首尾空格或换行。若旧导出在重读时出现 `group_scope_mismatch`，从可信的成员表和原始观测重新导出，核对划分及新摘要，不要手改摘要。

分组原则和训练内拟合见[判断与复算](decisions.md) ML05–07。留组划分复用 scikit-learn 的 [LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)。

## 同基准能差，不做活性排序

**手里已有两列配对计算表时**，可以直接用项目内 UTF-8 CSV，替代逐条 subjects 和 layers。示例 request：

```json
{
  "operation": "sparse_multiobjective_v1",
  "seed": 13,
  "features": [{"name":"O","source":"declared adsorption energy","unit":"eV/cell"}],
  "energy_contrast": {"left":"NOH","right":"NHO","degeneracy_ev":0.03},
  "contrast_csv": {
    "csv_path":"<项目内绝对路径.csv>","expected_file_sha256":"<文件字节摘要>",
    "kind":"electronic_structure","method":"<实际方法>","settings_hash":"<设置标识>",
    "fidelity":"<层级>","reference":"<两支共用的参照定义>","energy_kind":"reaction_energy"
  }
}
```

一行是同一表面和位点。示例必备列（按列名，不靠列序）：
`sample_id,material_id,element,parent_id,rotation_group,task_id,source_sha256,split,facet,site,conditions,stoichiometric_basis,O,O_unit,NOH,NOH_unit,NHO,NHO_unit`。
其他特征同样在 features 声明，并附对应 _unit。各行都填单位，两个目标必须是 eV，空目标表示缺测，不能填 NA 或假零。
同一金属不同面共用 material_id 和 split（train、calibration 或 test），每个主体保留自己的任务和来源哈希。
按统一参照预先换算两支，不要将不同孤立物为参照的吸附能直接放入。只有两列数值、没有身份或共用参照时先补证据。
检查 table_audit 的文件摘要和 record_sample_ids，以及 energy_contrast.excluded。证据只定位到 CSV、样本与列，
不查原始计算。保存回执后仍可按下述步骤复核四态。

**新金属只有描述符、两支都没算**：在首次配对 CSV 面板中保留特征完整、两支目标格留空的候选行，
split=train 表示可补测池，不会作为训练标签。已有表新增主体应另存新版拟合，保留原留出组，不要借增量回填更换主体。
在 `energy_contrast.unlabelled_predictions.<样本 ID>` 看 prediction 和 predicted_direction（森林），
ridge_prediction 和 ridge_direction（线性对照），training_mean_prediction 只取训练组实测配对差均值。
按 branches 逐支看 training_element_status、related_training_group、outside_features；数值在范围内仍可能是未见金属。
域外、两模型意见不一或近简并时优先实算核对。留出空行仅标 reserved_test 或 reserved_calibration，
单支缺值仍按原缺项处理。两支未算时不产生实测差值、排名或验证得分，不把供参考的符号当成动力学选择性。

**新增描述符是否有用**：固定同一配对 CSV 的样本、缺项、分组、标签、阈值、训练参数与原特征，
另存一表（行序不限），只在 features 末尾追加新列。先确认新列推断时确实可得，不能从待预测结果反推。
保存两次返回后用 `operation="sparse_multiobjective_v1"`、`review_only=true`，
`previous_panel` 指向扩展版、`compare_to` 指向基准版（都用 receipt_path 和 expected_file_sha256）。
只读 `contrast_comparison.oof` 做训练折选择；按 groups 核每个金属的森林预测、符号与 MAE。
`macro_mae_change` 是扩展减基准，负值才表示组均误差下降。注意判反变成 unresolved 不是判对。
`test` 只供固定方案事后复核，非新一批独立样本；不据此调参。旧回执若缺描述符与样本摘要，
按原设置重放两张表，不可只取恰好相同的留出行。输入来源仍为声明，不自动核实 DOS 方法。

**新金属两个面都没标签**：同一比较请求可加下述 `contrast_completion_budget`。
`contrast_comparison.unlabelled` 只列两模型都能预测的双空训练池样本。
按 sample_id、晶面和方向看 `direction_check`：opposite 是明确反向，one_unresolved 是一方未决，
不能写成相反；agree 不证明正确。检查各支 training_element_status，即使数值在范围内也可能外推。
为了覆盖，按 `contrast_completion.selected`；为了验证分歧，可另选一个有争议的面补两支。
`affordable_alone` 按原剩余额度单独核算，不能与覆盖计划叠加；`in_coverage_plan` 标出重合项。
不以留出误差选面，不自动排优先级或申请新额度。同金属多面仍是一组。

**两支返回后，先核对旧预测再重训**：沿用比较请求的两个原始回执
（`previous_panel` 扩展、`compare_to` 基准、`review_only=true`），去掉预算，另附
`contrast_csv`，指向只回填空白训练列的完整扩展表及更新的文件摘要，保留原方法、参照和单位。
`contrast_comparison.returns.rows` 按样本给出原两模型预测、新标签差、绝对误差和方向；
任一方向未决不算命中，单支未齐或无两份旧预测不评分。`unlabelled` 是回填前快照。
这是声明数据的只读核对，不是独立测试或计费。核实后再按下文用同一文件和旧扩展面板回填，
不要拿新模型的折外预测冒充旧预测。

**只有一份旧配对回执**（例如森林与 Ridge 的方向挑战）时，用 `review_only=true`、`previous_panel` 和更新后的 `contrast_csv`，不传 compare_to；看 `contrast_returns.rows`。有松弛时按下段传 `contrast_endpoints`。即使 missing_layers 为空也须检查 excluded_layers：填入数字不代表保留了目标构型。单支合格不能比较整对，只有两支通过才对照旧预测。另用原回执和 contrast_completion_budget 对账，两项都已收费则 spent 包含两项，各自 task_receipts 标 spent；完成执行不表示标签有效，不因拒收自动退款、重算或再次扣费。

**结构松弛后再认领旧位点**：在上述只读返回复核中加 `contrast_endpoints`。
为每个新增单元格提供一条记录，含 `sample_id,layer,facet,site`（与原表一致）、`receipt_path,expected_file_sha256`
（项目内完整 VASP 评估 JSON，或 `vasp_acceptance_by_family` 的整个 result），并从原任务和返回清单绑定
`initial_sha256,final_sha256`（POSCAR、对应末帧 CONTCAR）、`contact_pairs_1based`（原吸附原子、基底原子对）
和 `hydrogen_owners_1based`（原 H、归属原子对，无氢用空数组）。例如原几何锚点是第 3 个原子接触第 1 个，
第 5 个 H 属于第 4 个 O，则这两项分别是 `[[3,1]]` 和 `[[5,4]]`。只用原有映射，不从文件名或末态倒推。
单个 NOH/NHO 若已有起点 `structure_adsorption_preflight` 的 result JSON，可用 `initial_preflight_path` 和 `initial_preflight_sha256` **替换**两组手填原子对，保留 initial_sha256、final_sha256 和独立的末态验收回执。使用该起点原始 POSCAR 且核摘要；需要完整分区、无歧义的 adsorption.bonds（N-O 加唯一 O-H 或 N-H）和 contacts，可仅因未手填键对而为 review。其余待审或 invalid 不自动转接。按实际元素及零基索引转成一基原子对，核对末态 H 归属及表面接触。这是几何阈值检查，不证明成键、收敛或能量；不把起点报告当末态。

看 `returns.rows` 的 `endpoint_checks`、`identity_conflicts` 和 `excluded_layers`。
脱附、迁移、H 换主、缺回执或帧错配不比较原差值；保留接触但整体验收不足时仍为 `qualification_required`。
旧表若无身份资料，只是声明型比较。只读复核不改表、不核算能量参照。
用同一 `previous_panel` 回填时，保留 `contrast_endpoints` 和同一份已核对的 `contrast_csv`。
如有任何新增分支不符，整批不训练；按 `endpoint_review.rows` 的 `eligible_layers`、`excluded_layers`
和 `identity_conflicts` 分开查看。不要删用户原表的值或去掉否决回执重试。若只想收录合格分支，先确认再做
独立副本，保留所有原有标签，仅新增经核实的分支，重新固定文件摘要并附对应回执。成功时检查
`receipt.table_audit.endpoint_review`；这只核声明的端点资料，不替代能量来源与参照核验。

已有配对表回执时，可[只读复核晶面换序](#只读复核晶面换序)或追查错判。

**只够补两条时**：对已有 missing_branches 索引的配对 CSV 回执，用文首 review_only 和 previous_panel，
另加 `"contrast_completion_budget":{"cost_unit":"covered_states","total":5,"spent":1,"reserved":2}`。
查看 contrast_completion.selected 的 material_id、reaction_context.facet、sample_id 和 missing_layers。
交给建模者时，在预算请求内另附原表 `source_table={csv_path,expected_file_sha256}`，不传 contrast_material_id。
直接转交 `contrast_completion.selected_sources`：按原表及面板摘要查 selected_records 的 element、parent_id、
晶面、位点和 known_labels_ev，只补 to_calculate；在途任务须先计入下述 task_receipts。
structures_verified=false：表中 source_sha256 只是声明。建模前还需裸面结构、位点与锚点映射、吸附物连接、
覆盖度及冻结约束；不从化学式或另一晶面推定。不是新预算或计算授权。
一个缺列算一项；优先补完一行，每个训练连通组最多一行，同价按样本 ID；留出组不候选，两列均缺不拆包。
potential_new_pairs 是可新增配对行数，potential_completed_facets 是可补齐所有缺行的材料与晶面组合数。
只有回算可比且成功才有这些增益，不保证精度，不预留或提交。勿与四态复核 contrast_review_budget 混用。
按下段回填后，改用新回执和更新后的累计预算复核，不要沿用旧名额。

**只补模型判反的完整配对**：在 contrast_completion_budget 内设 `"priority":"opposite_only"` 替代默认 coverage，预算不叠加。单一回执比较森林和 Ridge；有 compare_to 则比较已配对的基准和扩展模型。只选训练区两列都空、同一行同一位点、两模型差值都超出原简并带且异号者；不按测试误差选样。读 selected 的 file_sha256、csv_record_number、group、reaction_context、missing_layers 和两模型方向；备选的 in_challenge_plan 表示是否入选。每个连通组最多一行，不够两项不拆；无合适行不自动改为覆盖率补齐。挑战不是独立盲测；同一金属多个位点也不等于多个验证组。

**已在途的配对**：在上述预算内加 `task_receipts`，每个在途或已处理的分支提供一条当前声明，例如
`[{"panel_receipt_sha256":"<原面板 receipt_sha256>","sample_id":"Nb-111","layer":"NOH","task_id":"sim-1","status":"running","accounting":"reserved"}]`。
总额 2、已花 0、预留 1（已含此任务）时，仅续算该训练行的 NHO；只读 `selected`，不再叠加其他备选。
`unobserved_layers` 仍含 NOH：任务状态不是标签。pending/running 必须已计入 reserved 或 spent；
failed 还可声明 released，需另审，既不自动重试也不改派。completed 须先核实导入，再按新面板查询。
只接受当前训练缺口，面板更新后须重新核对关联。不会查询调度器或验证外部账单。

**只补空白分支**：核对 `table_audit.missing_branches` 的晶面、条件、已有列和缺列；按材料重开时看
`contrast_trace.missing_branches`（旧版未留此索引时同时提供原 source_table）。确认新值与原表同一方法、
设置、参考、能量定义及单位，不能拿代理势、不同孤立物参照或空值代替。另存完整 CSV，仅填训练行原先
为空的目标格；可换行列顺序，保留主体、描述符及分组。重放原 contrast_csv 请求，换为新表路径和摘要，
另加 `previous_panel={receipt_path,expected_file_sha256}` 指向上一版完整面板回执，不加 review_only。
这是重训，不是为旧预测换表；原文件不修改。核对 `table_audit.added`、`retained_count` 和
`previous_receipt_sha256`。按材料重开新回执时，csv_record_number 属于新表，label_source_sha256
逐列指向首次导入版本。旧值改删、补入测试或校准标签、未增加训练标签均不作增量回填。
本入口只核对表和声明，不能验证表外计算或发起任务。

已有同一主体、同一参考和同一计量口径的两条反应或过渡态标签时，仍用上面的
`sparse_multiobjective_v1`。不要把原始总能、吸附能或不同物种的裸能量直接当作反应自由能。
先在上游核对反应物、配平、计量单位、电荷和储库修正，固定比较阈值；不能建立共同基准时只报告不可比。
例如比较同一起始态的两条势垒：

1. 每个材料、晶面、位点和条件组合用一个主体 ID；多个位点或旋转变体保留共同材料或母体组。
   两层的 `key` 分别为 `A`、`B`，目标名称各说明对应路径，单位均为 `eV`；
   `energy_kind` 都写 `activation_energy`。其他可用口径是
   `activation_free_energy`、`reaction_energy`、`reaction_free_energy`，不能跨口径相减。
2. 每条观测保留自己的标签和来源，并附上实际的
   `"reaction_context":{"facet":"111","site":"bridge-2","conditions":"<含电位标尺、pH、温度和覆盖度的条件记录 ID>","stoichiometric_basis":"<已配平的共同事件基准 ID>"}`。
   仅按同一主体 ID 配对，不按两张表的行号配对。两侧的设置、方法、保真度、参考、条件及计量口径均须一致。
3. 在请求中加入 `"energy_contrast":{"left":"A","right":"B","degeneracy_ev":0.05}`。
   阈值仅为示例，必须事先指定。只审查差值时省去 `objectives`，不生成 Pareto 排名。
4. 核对 `receipt.energy_contrast` 下的 `excluded` 和 `rows`，用两层的样本 ID 回查观测证据。
   差值为左减右，负数表示左侧能量较低，绝对值不超过阈值为 `unresolved`。
   `oof` 和 `test` 分开给出留组和测试误差。校准行不评分；一侧无法拟合时仍保留可核对的观测差。
   预测值是两层各自拟合的结果相减，基线为各自训练中位数相减、各自岭回归预测相减，
   不是在配对差值上重新拟合。残差为预测差减实测差。单层预测区间不能相减作为差值的校准区间。
   这些核查只比较声明，不核实配平或外部计算；不能据此声称动力学速率、活性或产物选择性。

5. 问同一金属换晶面会不会换序时，同材料各面用相同 material_id、不同 sample_id，统一位点类型、条件和计量。
   查 `energy_contrast.facet_review` 的 observed 与 predicted：switch 指有两个晶面分别明确支持相反方向，
   unresolved 不证明换序；同面多个样本标 ambiguous_facet_replicates，不擅自择一。按 facet_sample_ids 回查
   rows 的带符号差值和 reaction_context；opposite_sample_ids 是明确判反的样本。先查 test，再分开看
   留组训练折。此清单只标出可配对的多晶面组中的换序、判反或不确定情形，清单为空不证明没有换序。
   若要复算，先核对既有两支原始证据和预算；复核两个晶面各两个分支并非只需两项新计算，不自动加账。

6. 预算只够复核四个**已有**覆盖态时，用没有 completion 计划的已存对比回执，在文首 review_only 请求上加
   `"contrast_review_budget":{"cost_unit":"covered_states","total":7,"spent":1,"reserved":2}`。
   看 contrast_review.selected 的 facet_sample_ids、opposite_sample_ids 和 states 中两支标签及来源。
   只纳入训练折中恰有两个可比面、各一对带预测的标签；优先核查实测换序且出现判反的组，再查其他判反及其余标记。
   同档按材料和晶面排列，不是活性排序。余量小于四不拆包。校准、测试、重复构型歧义和更多晶面须分别人工审查。
   needs_labels 另列真正缺项；复核不替换已有标签、不触发训练、扣费或提交，也不含新增参照成本。

需要手算线性对照时，把 `"include_ridge_equations":true` 放进 `energy_contrast`。
在 `receipt.energy_contrast.ridge_equations` 查看列顺序、原单位、斜率单位，以及
`partitions` 的各折公式。按对应行的 `fold:N` 或 `test` 取截距，加上每项斜率乘未标准化特征，
复算该行的 `ridge_prediction`。每侧拟合只用本层本折训练观测，样本数和原单位系数在对应层的
`ridge_equations`；左右缺测不同时，标准化尺度也可能不同，不能直接相减标准化系数。
按行读取 `ridge_inputs`，用同一折的 intercept + slopes 与输入的点积复算；对照 label、ridge_prediction 和
ridge_residual 画散点。ridge_direction 用同一个简并阈值，不是森林的 predicted_direction。
`training_bounds` 按两支列出训练折各列的最小、最大值；同时看 training_element_status，数值在范围内也可能是新金属。
分别比较 oof 和 test 的 macro_ridge_mae、macro_training_mean_mae（各组等权）。training_mean_prediction
只平均本折训练侧成对实测差值，不是两支各自均值相减；若有折无可用训练对，不报完整均值对照。
旧回执用文首的 review_only 和 previous_panel 重开，查 contrast_baselines.oof 与 test，而非把 expansion
中单层对照当成配对差对照。pairs 是可评分的位点对数，groups 是等权组数。看 group_mae_ev 和
excess_over_mean_ev（模型减训练配对均值的 MAE）；非负表示未胜过常数预测，null 表示缺少可比证据。
若两模型均未胜出，不按当前模型扩大筛选；少数组的微小差别不能证明优劣。要验证跨金属泛化，先按研究范围
独立指定新的金属组，整组留出；同种金属增加位点不增加独立金属数。不要按测试误差反向选点或调参。

问“系数能否单独解释”时，看每折的 `design_status`，再查各层 `ridge_equations.<分区>.training_design`。
按该层有标签的训练行复算，fold:N 还要去掉第 N 折。沿用该折 StandardScaler 后再按列居中，不附加截距列或岭惩罚行。
rank 计数大于 tolerance 的奇异值，tolerance = 最大奇异值 × max(行数,列数) × 双精度机器精度。
rank_deficient 表示输入列的独立变化不足；正则化能选定一组系数，但不能据此分离各列贡献。
即使 checked 也仅说明公式复算吻合。full_column_rank 时看 condition_number（最大与最小奇异值之比），
数值较大时警惕系数敏感性；满秩不证明因果解释或域外可信度。rank_unavailable 或旧回执缺字段不能视作通过。
原单位复算不稳定时标记 `unstable_raw_basis` 并省略不可靠系数。该对照不是森林预测公式或因果解释。

### 已有 OH、OOH 单金属多晶面宽表

只问两个吸附能各自能否预测时，不用 `energy_contrast`，也不要临时假设共用气相参照。在 `ml_train_evaluate_predictions` 的 request 中传 `operation="sparse_multiobjective_v1"`、`seed`、`features`、用户指定方向的 `objectives`（例如 `{"OH":"minimize","OOH":"minimize"}` 仅适用于希望两项都更低），以及一个 `adsorption_csv`，代替 subjects 和 layers。

- `adsorption_csv` 提供项目内绝对路径 csv_path、expected_file_sha256、kind、method、settings_hash、fidelity 及逐列 `references={"OH":"<OH 参照>","OOH":"<OOH 参照>"}`。仅限统一方法和设置下的电子吸附能，按声明使用，不验算原始计算。不同口径先分表。
- 主表列：`sample_id,material_id,element,parent_id,rotation_group,task_id,source_sha256,split,facet,site,conditions,stoichiometric_basis,OH,OH_unit,OOH,OOH_unit`。每个表面位点独立一行，同一金属所有面和位点共用 material_id 与 split，保留真实主体来源。目标单位均填 eV，未测只留空数值，实测 0 仍是标签。
- 每项 features 给 name、unit、source。主表追加各特征及其 _unit 列，或在 adsorption_csv.descriptor_tables 传已固定的副表，例如单个来源用 csv_path、expected_file_sha256、source 及 `columns={"Eads-C":"C","Eads-H":"H","Eads-O":"O","Eads-N":"N"}`。副表列 `sample_id,C,C_unit,H,H_unit,O,O_unit,N,N_unit`，按原样本 ID 一一关联，不按行号。描述符不完整时先核对缺失，不能填零或从目标列取值。
- 看 adsorption_audit.missing_targets 的原行号、晶面、位点和分区；needs_labels 只列训练缺项。分层看 oof/test.element_transfer。只有一个金属时不能检验新金属泛化。方向仅用于目标排序，不代表活性。
- 想先补齐几项，在同一请求中给与 adsorption_csv 并列的 `"completion":{"budget":{"cost_unit":"credits","total":7,"spent":2,"reserved":2},"max_parents":2,"layer_costs":{"OH":1,"OOH":2}}`（示例，实际采用用户成本与余额）。先扣已花和预留，按每行所有缺项总成本从低到高选择，同一关联组最多一行。读 completion.selected 及 adsorption_sources.selected_records（含表头的原 CSV 记录号），按 references 区分参照。留出的新金属即使缺项也只在 missing_targets 中复核，不能拿来补训练。此清单不是预测排名，不预留或提交计算。重开 review_only 的 retained_plan 仍可核对原预算和来源。
- 回填计划内电子吸附能：保留旧回执，复制完整宽表，只填原清单里的空格，更新 adsorption_csv 的路径与文件哈希，并在同一请求加 `previous_panel={receipt_path,expected_file_sha256}`。保持原 completion（含原预算），不要重复增加 spent。仅有部分回算时，读 receipt.completion_return 的 returned、pending 和 pending_cost。remaining_after_returns 尚包含未回项目所需额度，不能当新预算；不重训、不另选，保留已填数值，等齐后仍绑定**原计划回执**交完整新表。全齐后查 adsorption_audit.completion_return 和新 completion.remaining_before_plan，下一轮绑定新回执。各批只按计划成本推算，不代表已发任务、真实支出或核准了原始电子结构文件。
- 判断回填后是否更准：`operation="sparse_multiobjective_v1",review_only=true`，`previous_panel` 绑定全齐后的回执，`compare_to` 绑定补算前的直接父回执，均传 receipt_path 与 expected_file_sha256。查 adsorption_comparison 的 returned_cost 和各层 group_mae_change（等权组误差，后减前）、rows、missing_labels。两项分别看，不混成一个分数；缺测不计，补齐训练项不等于误差下降。反复查看同一留出集不能当新的独立验证或拿来调参。
- 仅有一份配对表回执时，给 review_only、previous_panel 和 contrast_completion_budget，查 contrast_completion.direction_review。test_unresolved 与 test_opposite 分开看，已测留出行不是候选。unlabelled 仅比较训练区两支都空且有预测的行。margin_ev 是预测差绝对值减原简并阈值；非正表示未分辨。正值若不超过该模型留出组等权 MAE，仅宜视作趋势；无留出时 within_error_scale 为空。不是置信区间，超过尺度或两模型同号都不保证正确。若目的是查换序，可在 affordable_alone 的 opposite 行中选择一个，替代原补齐方案，不叠加预算。只有单支缺项时仍按 selected 处理。

## 只读复核晶面换序

已有配对 CSV 面板回执时，用 `ml-train/ml_train_evaluate_predictions`，不要重跑拟合。
每次按原表的一个 `material_id` 传 request（不是按元素名称猜 ID）：

```json
{
  "operation": "sparse_multiobjective_v1", "review_only": true,
  "previous_panel": {"receipt_path": "<项目内完整回执路径>", "expected_file_sha256": "<回执文件摘要>"},
  "contrast_material_id": "<原材料标识>"
}
```

看 `receipt.contrast_trace` 的 reference、left、right、degeneracy_ev 和 facet_review。只在同一划分、位点类型、
条件与计量下比较。逐面列出 `rows` 的 sample_id、reaction_context.facet、label（左减右，eV）和 observed_direction：

- 负值偏左、正值偏右，但绝对值不超过原阈值（含等号）是 `unresolved`，保留数值，不强判。
- `facet_review[].observed=switch` 说明至少两个面明确换序；`predicted=unscored` 不是模型判错。
  同面有多行时先查重复；清单为空不等于各面一致。不要用多数票盖过反例或当作新金属泛化。
- `missing_branches` 单列缺项，按晶面、位点和 missing_layers 回报，缺一支就无差值。
  即使 `rows` 为空也要看这里。只说明给定口径下相对能量，不推断活性或动力学。

**按材料追查错判**：rows 仅列可配对的记录：csv_record_number 从表头 1 起计，label_columns 按 left、right 键取原标签，勿按列序相减；
结合 reaction_context、split、fold、预测与实测方向说明**哪一面**判反，另一面可能只是对照。训练折错判不是独立测试。
需要特征和原行时另附 `source_table={csv_path,expected_file_sha256}`，核对 source_table_checked 和 source_record。
不附表时只读存档。表的列序、行序或内容已变，不能把旧行号套给新表；另存新版本并重新导入。
此查询不指定复算预算，不改标签或筛选名单。

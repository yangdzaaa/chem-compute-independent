# 分块筛选文件候选库

在 `ml-data` 的 `ml_data_stream_candidates` 上运行。使用 `chem_compute_call_tool`，仅限 assist 或 reproducible。先用 `ml_train_evaluate_predictions` 的 `grouped_regression_v1` 和 `export_model=true` 得到模型。保存 `receipt.artifact` 为 JSON。从原始训练回执独立保存 `receipt.artifact_sha256` 和 `receipt.dataset_version.group_scope_sha256`，分别填入下例的两个模型摘要字段。替换项目绝对路径、文件行数和源文件字节 SHA-256。新建专用空目录存放断点。

```json mcp=ml_data_stream_candidates
{
  "server": "ml-data",
  "tool": "ml_data_stream_candidates",
  "execution_mode": "assist",
  "arguments": {
    "project_root": "/project",
    "request": {
      "source_path": "/project/pool.jsonl",
      "expected_source_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "expected_rows": 6,
      "checkpoint_dir": "/project/scores",
      "models": [{
        "path": "/project/forest.json",
        "expected_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
        "expected_group_scope_sha256": "2222222222222222222222222222222222222222222222222222222222222222"
      }],
      "features": [{"name": "volume", "unit": "A^3", "source": "cell:v1"}],
      "direction": "maximize",
      "outside": "explore",
      "top_k": 3,
      "batch_size": 2,
      "max_batches": 1
    }
  }
}
```

## 小样本先核对验证回执

- 查看训练回执的 `group_validation`。按材料、父系和旋转组连通关系拆分，验证折不包含同一主体的训练样本。逐行误差见 `metrics.mae`。先在主体内平均绝对误差，再对主体等权平均，得到 `group_mae`。与每折训练标签中位数的 `baseline_group_mae` 对比。出现 `model_driven_expansion=stop_baseline_not_improved` 时停止按该模型扩算。仍可检查预测和排序。其他状态也不授予执行权限。
- 每条折外预测的 `nearest_train_distance` 是在该折入选列上按训练极差缩放的最近欧氏距离，常量列分母取 1。`nearest_train_similarity` 为 `1/(1+距离)`，只用于描述输入空间的接近程度。训练请求带至少两个小池候选时，`candidate_stability` 分别给出最小化和最大化时最常独占首位的 ID、其独占首位的折数占全部折的比例及同分折数。首位同分的折不投票，全部同分时标记 `all_tied`，比例为空。仅衡量同一小池的折间稳定性，不校准大库误差。
- 只有一个独立主体时不能拆分验证，不要拆开旋转副本凑折数。单个校准组仅可用于可支持的残差校准，`insufficient_calibration_groups` 时无区间。独立测试另见 `test_group_validation`，`single_group_descriptive_only` 不支持推广判断。

## 文件和身份

默认 `source_format="jsonl"`。如已有 SQLite 候选库，可改用 `source_format="sqlite"`，将 `source_path` 指向项目内已关闭、不再写入的独立快照，`expected_source_sha256` 是整个数据库文件字节摘要。要求普通表 `CREATE TABLE candidates(position INTEGER PRIMARY KEY, payload TEXT NOT NULL)`。位置从 1 到 `expected_rows` 连续，按位置读取；`payload` 为下述 JSON 文本。位置只用于定位，不代替稳定样本 ID。不能直接读写运行中的数据库；有 WAL、回滚日志或共享内存旁文件时应另行导出已关闭的普通回滚模式快照。不要删除活动日志。

首批用 `max_batches` 限量，重发请求时保持文件、摘要和目录不变。SQLite 也只在完整扫描后全局排序，`top[].line` 对应 `position`。取后续页仍需哈希原文件和核验评分块，但不重算分数或导出 JSONL。改变物理行序后用新目录，按样本 ID 而非位置比较结果。

每行一个非空 UTF-8 JSON 对象。下面展示一行，实际填写可追溯的来源摘要和全库唯一的样本、任务标识。

```json
{"sample_id":"phase-A","task_id":"cell-17","source_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","material_id":"m17","parent_id":"p17","rotation_group":"g17","element":"Fe","species":"AB","values":[3.0]}
```

- `values` 必须按模型的 `features` 顺序、单位和来源给出有限数值，最多 512 列。每行最多 128 KiB。不得拼入标签。前六个身份字段必填，使用跨批次稳定的 ID，避免逐块从零编号。另可提供 `element`、`material_class`、`species`。
- 仅支持项目内无链接的常规文件、独立非隐藏断点目录和支持目录描述符及硬链接的本地文件系统。模型为 1 至 4 个不同的数值型 `grouped_rf_json_v1` 原始导出，每个不超过 32 MiB。不接受 pickle 或依赖电子特征矩阵预处理的模型。训练记录须提供以上身份，确保源和任务唯一。导出中的 `seen` 为各字段的集合，无法证明原始元数据真实或完整。
- 模型须使用相同特征、目标、标签上下文、数据版本和留出规则。每行按模型列表保留预测，以目标单位计算算术平均值。已有校准摘要只描述原模型，不能推断本池或均值的区间覆盖。检查单模型分歧、适用域及独立标签，再决定后续实算。

分组摘要绑定训练、校准、测试或分组交叉验证的分区摘要、六类身份集合、身份完整性、留出轴及留出类别。每次读取模型都复核。可选的 `expected_group_scope_sha256` 还能与独立保存的原始回执核对。不可用待核文件自行重算的摘要替代可信回执。若数据与所有摘要均被一同改写，内部一致性无法鉴别来源。身份或类别中不得混入零宽格式字符或变体选择符。无效留出类别连同关联分量一起隔离，必填身份无效会阻断筛选。

若模型附有训练标签证据，分块进度、每页结果和排名文件均返回与 `predict_grouped_v1` 相同的 `training_label_provenance`。核对标签类型、方法、单位和绑定摘要，勿将机器学习势（`mlp`）标签当作独立 DFT 验证。此摘要只传递训练时的声明，不验证原始来源。旧排名文件保留，按本次返回的 `ranking_path` 读取。

## 接续和核对

`batch_size` 为每批行数上限，最大 8192，大行会提前分块。示例的 `max_batches=1` 只计算一个新块。收到 `partial` 或进程中断时，对同一文件、模型与目录重发请求，按需调整块大小或去掉 `max_batches` 完成余下批次。每次均复查全文件摘要和行数，用 `reused_rows`、`new_batches`、`processed_rows` 核对进度。重复限批调用有额外扫描开销。只有完整扫描才能给出全局排名。

- 有与训练记录同口径的结构键时，在每条 JSONL 带上 `structure_sha256`（64 位小写十六进制）。匹配会传递已知组隔离；新结构上的不同计算仍按各自样本和任务保留。此处比较所给键，不重读结构；缺键不证明独立。
- 同 ID 同规范化行折叠。同 ID 不同行、不同 ID 共享同一任务或源、任一身份命中训练或校准或测试集、命中留出类别或缺少所需类别时，隔离整个关联分量。关联通过材料、父系、旋转组、源、任务和样本跨块传递。损坏或缺少必填身份的记录阻断整个筛选。
- 模型声明 `leave_out_by` 时，同一个 `material_id`、`parent_id` 或 `rotation_group` 只能对应一个该轴类别。这也适用于仅分组交叉验证、没有外部留出集的模型。训练发现跨类会拒绝拟合。筛选发现跨类会隔离相关样本及其传递关联。例如按 `material_class` 留出，A 和 B 共享旋转组却分别标成 `ox`、`hyd`，二者和 A 的同父系候选都被隔离。独立的 `ox` 候选仍可排名。字段间同名不构成关联。未声明分组轴时不按附加类别判冲突。
- 类别去除两端空白后区分大小写。空值、空串以及不区分大小写的 `?`、`unknown`、`n/a`、`none`、`nan`、`null`、`<NA>` 均视为缺失，不能用作身份占位符。按元素留出时须使用 ASE 的规范元素符号，例如 `Na` 有效，`fe` 不能作为未命中 `Fe` 的依据。缺失或不合法的轴类别连同其关联分量一起隔离。
- 核查 `conflicting_ids`（同 ID 不同行）、`ambiguous_task_or_source_keys`（任务或源复用）、`conflicting_group_keys`（出现多个有效类别的分组键数）、`directly_protected_ids`（直接命中已知身份、留出类别或缺少有效类别的 ID 数）和 `excluded_component_ids`（关联隔离后的总 ID 数）。各原因可重叠，不能直接相加。
- 若要“在目标区间内，每种材料只选一个”，在 `request` 加 `"prediction_window":{"minimum":0.025,"maximum":0.050}`（仅为示例，按模型目标单位填写）。先按全库身份关系隔离、执行域策略，再保留各模型预测均值落在闭区间内的项，最后按 `direction` 排序、分页。区间外记录仍参与关联隔离。查看 `prediction_window_excluded_ids` 了解本步排除的 ID 数；不传区间时维持原排序。此处筛选点预测，不表示真实值或置信区间落在范围内。
- 在区间内的首张排名页按下节传 `follow_up` 和剩余预算，用 `next_call` 跨页排除已选家族。统一同材料的 `material_id`，按复核清单而非原始 `top` 取样。不能先按全库选定家族代表再剔除区间外项，否则会漏掉该材料在区间内的其他构型。改区间可复用原评分块，但应从偏移 0 重新取得排名页和摘要，不能复用原游标。
- `outside=exclude` 仅保留各模型都在域内的候选，`explore` 保留并标明最不利的域状态。在 `eligible_count` 内按预测值和指定方向精确全局排序，同分按样本 ID 字典升序，每页最多取 1000 项。`boundary_ties_omitted` 表示阈值同分但未入选的数量。零入选时检查隔离和域计数。默认只排名，不保证真实标签的召回率。
- `complete=true` 后检查 `ranking_path` 文件字节的 `ranking_file_sha256`，用 `top[].line` 从原文件按 1 起始行号取回候选，复核源摘要和样本 ID 后交下游。换行序时源摘要和行号会变，用新目录重跑并比较无序全库 `pool_sha256` 和排除行号的 `ranking_sha256`。改变排名方向、域策略或 K 可复用原分数。
- 需要复核下一页或同分候选时，保持输入、方向和域策略不变，把 `next_rank_offset` 作为下一次的 `rank_offset`，直到返回 null。偏移从 0 开始，`top[].rank` 为从 1 开始的全局名次。每页最多 1000 条。每页仍完整校验源文件字节、模型和所有评分块。超过 1000 行的库按方向和域策略保存独占的二进制顺序索引，每个可选候选占 24 字节，另有少量校验信息。第二页及以后可跨进程复用索引，只解析所需行，不重新预测或重建候选表。改变块大小、页大小或偏移不影响该索引。按需取页，核对 `binding_sha256`、`pool_sha256` 与排序参数，避免混用不同快照。页末同分计数包括页外的所有同分候选。
- 确认 `eligibility_policy=group_consistency_v3` 并核对 `group_scope_sha256`。缺少分组摘要的旧模型仍可用 `predict_grouped_v1` 回放数值，标记为 `legacy_unverified`。遇到 `group_scope_unverified_reexport_from_training`、`group_scope_mismatch` 或 `group_scope_pin_mismatch` 时回查原回执和分组数据。重新导出改变模型摘要后，换新目录从偏移 0 开始。保留旧证据，勿混用新旧排名。
- 同一断点目录的本机 POSIX 请求按序接续。若返回 `stream_checkpoint_busy`，等待正在运行的请求完成后用原目录重试。不同候选库使用独立目录。
- 目录绑定输入与模型摘要。丢回执时同参续做，已有结果仅按原内容复核。遇到 `BLOCK` 先核对输入、版本、行数、路径和块完整性。索引提交前中断可直接续做。当前索引、评分块或排名文件损坏时，恢复原始精确字节或在新的专用空目录重算。旧模型若有缺失或非法的留出类别，回到原训练记录核实分组并重新导出，换用新目录。仅凭导出的集合无法还原每条训练记录的类别。校验和不能鉴别恶意伪造的来源。预测只供筛选，不构成收敛、科学资格或提交授权。


## 前列候选按家族复核

取得完整页后，在同一请求内增加 `"follow_up":{"expected_ranking_file_sha256":"替换为本页 ranking_file_sha256","budget":2,"exclude_sample_ids":[]}`，其余排名条件保持不变。误用其他页的摘要时，去掉 follow_up 取回原页再核对。预算是本次剩余名额（0–32），每个家族一项、每项一单位，不是实际机时。

- 仅从本页按全局名次选取；复用评分，但要扫描完整源文件的关联键，避免漏掉通过页外样本或同一结构相连的家族。这里的多样性指关联家族，不保证不同元素、材料类别或描述符距离。若名额有余且仍有下一页，原样传递结果中的 `next_call` 给 `chem_compute_call_tool`。即使本页没有新家族也可接续。每次只前进一页；恢复时复查前页排名、复核摘要及全库关联，自动扣除已选名额并排除这些家族。用 `follow_up.selected` 汇总各页，不要重复累计重试同一页的结果。没有 `next_call` 时停止本轮；单独的 `next_rank_offset` 仅供看排名。不要把 `resume_review` 与 `follow_up` 混传。游标用于复核一致性，不是授权、持久账本或防篡改签名。
- `follow_up.selected` 给出原名次、预测、行号（SQLite 为 position）、材料/母体/任务以及来源摘要。核对源快照、任务及实际结构，不将身份声明当成已验证的结构。复核结果随调用返回，`plan_sha256` 覆盖复核内容，不改写原排名文件。
- 沿用混合表复核规则。预算为零、基线未改善或模型评估未知时不自动列名，仍可人工查阅 `top`。仅限独立复核，不是联合贝叶斯采集、资源预留或提交授权。

### 只为入选的结构准备预览

给原候选行附上 `poscar_path`（相对同一工作目录）和 `structure_sha256`（该 POSCAR 原始字节的 SHA-256，不是几何指纹）。先按上节复核，取当前非空页的 `follow_up.plan_sha256`。保持该页的 `request` 不变（含原 `follow_up` 或 `resume_review`），在 `arguments` 内与 `request` 同级增加：

```json
{"selection_structures":{"workdir":"/project","expected_plan_sha256":"替换为本页计划摘要","task_family":"static","periodic_boundary_flags":[true,true,true],"kpoints":[8,8,8]}}
```

按体系指定周期性、任务和采样参数，不照搬示例。只读本页入选项的结构；按 `selection_structures.items[sample_id]` 核对 `selection`、`structure_sha256`、`canonical_call` 与 `preview_call`，不根据行号猜文件。检查 `blocked`，缺件、元素或摘要不符的项没有调用，不会自动递补。全周期静态预览无 INCAR 覆盖、无选择性约束时，同页相同晶格、元素次序和周期结构指纹只转交首项，后续列为 `duplicate_static_geometry_review:<首项ID>`。不合并标签或递补预算；仍需跨页核实重复及磁态差异。换序或更换源文件后须重新筛选并固定新计划；换页用该页自己的摘要。只返回预览参数，不写计算输入或提交，不证明描述符和结构对应，也不把筛选模型的能量当作 DFT 标签。

跨页换名复核：将先前含 `selection_structures` 的整页 result 保存在项目内。沿 next_call 取回本页计划（新一轮则在 follow_up.exclude_sample_ids 列出上次入选 ID，budget 填实际剩余复核名额）。
重放本页预览时加 `selection_structures.previous_selection={receipt_path,expected_file_sha256}` 指向该整页 JSON。
仅复核一份指定旧页；须同池、同模型、同工作目录、相同全周期静态参数且无 INCAR 覆盖和选择性约束，旧 items 的全部 ID 必须已排除。重读旧 POSCAR；错摘要、参数或几何变化时暂停核对。
检查 previous_handoff_sha256 和 blocked：同构项不再交接，不自动补位或退回复核名额。旧预览不是旧计算，不能据此复用能量或认定已花费；若有旧 XML，按下节在原页核验。不传此字段时，游标只按已有身份键排除旧家族，不跨页打开旧结构。

### 补算返回后逐项核对静态总能

保持上述静态预览参数不变，在 `selection_structures` 内加以下字段。样本键取本页入选 ID，任务 ID 取其 `selection.task_id`，路径相对项目根目录，摘要取实际 XML 字节。合成演练须用 `synthetic`，不可作为真实标签。

```json
{"static_results":{"evidence_kind":"replay","samples":{"Cu28":{"task_id":"Cu28","path":"Cu28/vasprun.xml","source_sha256":"替换为文件摘要"}}}}
```

查顶层 `static_observations.observations` 和 `blocked`。单项缺失、弛豫、几何或 Γ 网格不符不影响其他项，不填零。只核对固定构型单点（晶胞、元素顺序、位置、收敛与方法信息）；任务来源仍是声明，不能证明作业身份或全部 INCAR 设置与预览一致。复核各项 `context`、`settings_hash`、参考态及收敛精度后再决定是否用于单独的同口径训练；`total_ev` 为每胞总能，不是吸附能、每原子能或 EMT 标签。此操作不写回、不训练、不提交。

### 区间筛选后核查实测命中和漏筛

限单个带标签上下文的分组森林。按上面的 `prediction_window` 和 `follow_up` 复核，使用偏移 0、足以覆盖整个窗口的一页（去掉区间后，隔离和域策略处理后的候选也不能超过 1000 个）。多页小池可先用原预算和较大 `top_k` 复查入选 ID 是否与计划一致，重新固定页和计划摘要。保留该 `request`，在 `arguments` 同级字段中加入：

```json
{"window_audit":{
  "expected_plan_sha256":"follow_up.plan_sha256",
  "training":{"receipt_path":"/project/training.json","expected_file_sha256":"训练回执文件摘要"},
  "evidence_kind":"replay",
  "target":{"name":"energy","unit":"eV/cell","source":"ASE EMT"},
  "label_context":{"reference":"ASE-EMT","settings_hash":"neutral-bulk-emt"},
  "observations":[]
}}
```

先传空数组，`target` 与 `label_context` 原样取自该模型的排名页。查 `budget_guidance` 和 `selected_support`。训练折优于基线不代表独立测试也优于基线；数值域内仍可能从未见过这种元素。名额不是授权，暂停模型扩算时仍可单独论证探索性验证。

补回同口径标签后，每项传 `sample_id`、原排名的 `row_sha256`、标签文件的 `artifact_sha256`、文件内唯一的 `observation_id` 和实测 `label`。合成演练须设 `evidence_kind="synthetic"`。不传缺失、失败或方法不可比的项，不拿 DFT 替代 EMT。区间外对照的行摘要可从返回的 `pool_ranking_path` 获取，先核对 `pool_ranking_file_sha256`。此处复用评分并保存去掉区间限制的排名，不回读标签原件、不改训练表、不提交。

- `observed_selected_hit_rate` 只统计已回报的入选项；未回报项见 `selected_pending`。
- `observed_hits_outside_window` 是预测落在区间外但实测命中的样本；`observed_hits_not_selected_in_window` 是预测命中但未入选的实测命中样本。未查对照时，空列表不代表无漏筛。
- 仅全部合格候选均有标签且至少一项实测命中时，才给出 `window_recall`（区间预测找回的比例）和 `selection_recall`（最终入选找回的比例）。分母是这个候选池中所有实测命中的样本数，不是整个数据库，也不是材料族数。

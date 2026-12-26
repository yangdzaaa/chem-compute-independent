# 快照 73 既有 AI 审阅笔记，待人工确认

## 多段 MLP 轨迹到局域暴露和空间速率

`mlp_read_receipt` 的 `trajectory_extxyz` 页在每个回执内按 `next_offset` 读完，单页最多 128 帧。将机器学习势轨迹段按时间顺序排列。每段保留原始页，并从同一回执读取 `section="summary"`。按页顺序直接连接 extxyz 字节，作为 `md_analysis_interface` 的单个嵌入拓扑文件。桥接核对组合文件的 SHA-256、每页帧数、段内回执及请求身份，以及跨段运行指纹、续跑步界、动量恢复、模型、轨迹、母体系、原子、时间和步号。该核对覆盖生产者回执中的续跑记录。逐次核实载入的检查点哈希仍需查看原始执行记录。配置应保留所分析帧的完整坐标和来源哈希。缺页、换模型、重叠或跳过的时间窗须先在生产者侧核对。来源标记为 `unlabeled_geometry`，几何可用于选帧。反应能垒和速率需要独立的热化学或有来源的动力学参数。

将片段应用于完整的 MD 界面交接项。用读取的页和摘要分别替换每段中的占位对象。段边界保持一个保存步长，续跑段沿用同一运行指纹。

```json mcp=chem_compute_campaign_plan_followups case=mlp-contiguous-segments
{"task":{"handoff":{"md_analysis":{"mlp_trajectory":{"segments":[{"pages":[{}],"summary":{}},{"pages":[{}],"summary":{}}]}}}}}
```

多副本使用 `mlp_trajectory.replicas`，每行提供 `seed` 与对应的 `trajectory`。各行按 seed 绑定到 MD 返回的轨迹路径。每条轨迹保留独立 ID，同批副本应共享母体系和模型。每个副本按自己的已观测时长计算局部量，组间权重沿用动力学采样设计。轨迹 ID 不提供独立性证据。

### 按页交接源帧

仅需当前页的结构时，把 `mlp_read_receipt(section="trajectory_extxyz")` 的完整单页响应放入 `snapshot_page.trajectory_block.page`。`particle_ids` 按生产者的原子顺序给出，`selection` 使用源回执内从零起算的帧号。无需先建立批次快照。该投影只检查提交的生产者回包，不重读回执文件。下一页仍由生产者读取，同时提交桥接返回的 `next_cursor`，核对同一回执、原子映射和相邻时钟。若换了分段回执，开始新的分页，并在需要拼接时用上面的运行摘要验证段间连续性。将 `trajectory_block` 替换为 `{"schema":true}` 可查询分块参数。

```json mcp=chem_compute_campaign_plan_followups case=mlp-trajectory-block
{"task":{"task_family":"bridge_batch","batch_ref":"geometry-review","project_id":"controlled-interface","source_ref":"MLP dynamics","changes_only":true,"snapshot_page":{"trajectory_block":{"page":{},"particle_ids":[1,2,3],"selection":[126,127]}}}}
```

`selection` 输出逐行保留源帧、块内帧、选择索引、原生步号和时间（fs）。把 `handoff` 直接用于 `task_family="md_interface"`，补中心与邻居粒子、截断距离、平衡起点和目标引擎。代表帧选择需要至少两个符合条件的样本，返回结构只代表所选帧。需要局部分块 MD 分析时，指定 `include_extxyz=true` 并仅保存当前页的原始字节。用 `block_sha256` 核验文件，用 `md_aimd_grid` 声明当前页的时间网格。该字段为空时先核对时间间隔和 PBC。回执中 `materialized=false` 表示桥接本身只返回数据。即使一页覆盖整个生产者回执，`complete_trajectory=false` 仍要求独立验证完整运行。单页或跳选的结果只覆盖其标明的窗口，不能用来推断跨页驻留、删失和全轨迹误差。错页时按原回执和 `next_offset` 重读，别改游标绕过验证。

### 跨页接触统计

从源帧 0 开始，在每页传入相同的 `contact_statistics`。中心和邻居按粒子 ID 指定，距离按周期像与截断距离（Å）判定。统计使用页中所有观察帧。`selection` 只控制输出的结构，`series_selection_index` 在续页中累加。每段时间以左端帧为准，上一页的末帧会覆盖到新页首帧，最终帧之后的时长不计。结果同时给出采样帧比例和实测时间比例，各邻居及共同接触分别报告。

```json mcp=chem_compute_campaign_plan_followups case=mlp-contact-statistics
{"task":{"task_family":"bridge_batch","batch_ref":"geometry-review","project_id":"controlled-interface","source_ref":"MLP dynamics","changes_only":true,"snapshot_page":{"trajectory_block":{"page":{},"particle_ids":[1,2,3],"selection":[0,2],"contact_statistics":{"center":1,"neighbors":[2,3],"cutoff_angstrom":2.0,"expected_step_interval":2}}}}}
```

用生产者摘要中的 `sample_stride` 填 `expected_step_interval`。当页只有一帧时，这个值仍可用于核对跨页步差。下次调用使用原样 `next_cursor`，其中存有统计前缀及完整性摘要。重复、跳页、原生帧间隔异常或选取条件改变会被拒绝。损坏后从最近完整游标重读，换统计条件则从首帧重新开始。`contiguous_receipt_prefix` 覆盖当前已验证前缀，`complete_receipt_segment` 覆盖一个回执。误差、驻留删失和跨回执完整性仍需别的证据。

### 有限传质与空间竞争

`film_boundary` 将维持的外层边界活度与可耗竭层活度分开。用时间分层暴露驱动有限层时，应有依据将 MD 采样区解释为外层边界，并按声明的 `solution-1M` 和活度模型换算。跨时段连续传递表面覆盖度和层库存。为中性储库独立给定初始层活度、交换常数 `exchange_s_inv`（s⁻¹）和容量 `amount_per_site_per_activity`（每参考位点、每单位活度的粒子数）。输出按窗口给出流入、反应交换和库存残差，保留成组的端点层活度协方差。缺少独立性时保留原诊断。

通过 `spatial_from_task.film_replay`，空间 kMC 可重放同体系 MKM 在记录时刻的层活度。该模型将有来源的无量纲活度左持至下一阶段，由既有空间事件模型和反应计量计算正逆事件率。它是外部驱动的空间重放，空间事件不反向更新层库存。提供同一工作电位的已核对自由能网格，目标必须是网格参照点。每个阶段末端必须是 MKM 记录点，最后一个阶段覆盖整个预测。把下列片段加到空间子项，并为占位网格填入该体系的完整观测条件。同一体相、无有限层的对照沿用常规固定活度空间桥接。

```json mcp=chem_compute_campaign_plan_followups case=film-activity-replay
{"task":{"spatial_from_task":{"film_replay":{
  "evidence":"controlled matched film trajectory",
  "stage_end_times_s":[2.0,20.0],"max_sampled_activity_error":0.1,
  "potential_response":{}
}}}}
```

读取 `film_replay.max_sampled_activity_error`、kMC 阶段速率、竞争首达与产物选择性。误差只检查已记录点。在采样点误差超限时缩短阶段并增加上游采样，按原源项重新提交。分母未分辨时保留选择性点值的限制。不同时间、物种、参照态或动态层身份的输入需要更正。采样误差与动力学种子误差之间缺少联合证据时分别报告。分段常数率的时间推进沿用积分强度方法。[Anderson 2007](https://doi.org/10.1063/1.2799998)

空间重放报告 `film_replay.spatial_inventory.status="unknown"`，库存量与闭合残差返回空值。原 MKM 的闭合记录仍可回查。若下游必须使用事件更新的库存，给 `film_replay` 设置 `require_inventory_feedback=true`。当前桥接在启动空间求解前以 `spatial_film_inventory_feedback_blocked_requires_event_coupled_solver` 拒绝。需要能随事件更新有量纲库存、校验传质及粒子守恒的耦合求解器。仅在研究问题允许外部驱动对照时，才用原始输入显式改回外部重放。升级后提交一次完整批次，以原始证据建立含该库存诊断的新快照基线。

### 逐事件库存对账

`snapshot_page.inventory_audit` 可复核完整事件记录中单一封闭储库的逐次消耗或释放。库存用模拟晶胞内粒子数，正向每次消耗一个粒子，每指派速率按事件前的无量纲活度缩放。反向每次释放一个粒子，采用声明的常数速率。下侧样例是构造的三次事件。接口还可用 `{"schema":true}` 查询对账参数。

```json mcp=chem_compute_campaign_plan_followups case=spatial-inventory-audit
{"task":{"task_family":"bridge_batch","batch_ref":"inventory-audit","project_id":"controlled-interface","source_ref":"closed inventory","changes_only":true,"snapshot_page":{"inventory_audit":{"basis":"closed_unit_exchange","source_ref":"constructed closed-adsorption events","evidence_kind":"controlled","reservoir":"A","amount_per_activity":3,"initial_count":3,"end_time_s":2,"final_count":2,"event_count":3,"events_complete":true,"consume_unit_activity_rate_s_inv":3,"release_rate_s_inv":0.5,"events":[{"index":0,"time_s":0.25,"direction":"consume","before_count":3,"after_count":2,"rate_per_assignment_s_inv":3},{"index":1,"time_s":0.5,"direction":"consume","before_count":2,"after_count":1,"rate_per_assignment_s_inv":2},{"index":2,"time_s":1,"direction":"release","before_count":1,"after_count":2,"rate_per_assignment_s_inv":0.5}]}}}}
```

对账检查事件编号与时间、每次库存、事件前的速率以及期末闭合。缺少完整窗口或只有外部活度重放时返回 `unknown`。事件错序、耗尽后继续消耗、速率沿用旧库存或终态不闭合会阻断。恢复时重新读取原始事件记录和期末清点。对账通过仅覆盖提交的记录与模型，空间位点可用性、等待时间采样和外层传质仍需独立验证。

当前 `lattice_kmc` 返回计数和预设阶段速率，缺少每次事件前后的有限库存与倾向率。最小后续接口是在空间求解输入声明储库初值、容量和交换律，每次事件更新库存后重算受影响倾向率。回执需提供事件顺序、时间、正逆事件及储库计量、前后库存和事件前速率。检查点同时保存库存、时钟、随机状态和事件序号。这样可将真实回执交给上述对账，继续核验带传质或多储库的扩展模型。

### 有限储库对照计算

先将通过的有限膜 MKM 保存在 `bridge_batch` 快照中。用下例的 `snapshot_page.inspect.finite_film` 对同一回执运行有反馈的小规模随机对照。适用于固定 `solution-1M` 条件、至多 64 个等价独立位点、一个中性有限储库和一个单位化学计量可逆吸附步骤。可接零活度的两个不同产物出口，共用一个吸附前体。体系包含其他通道、几何相互作用或动态速率时应保留原模型。输入字段可通过 `snapshot_page={"finite_film_schema":true}` 查询。

```json mcp=chem_compute_campaign_plan_followups case=finite-film-reference
{"task":{"task_family":"bridge_batch","project_id":"fixture","source_ref":"finite-film","batch_ref":"finite-film","changes_only":true,"since_token":"replace-with-MKM-snapshot","snapshot_page":{"inspect":{"task_id":"mean","finite_film":{"reservoir":"CO","adsorption_step":"tsC","product_steps":["left","right"],"site_count":2,"seeds":[4,8,15,16,23,42],"trace_seeds":[4],"max_omitted_exchange_probability":0.001,"site_equivalence_ref":"controlled equivalent sites"}}}}}
```

MKM 的初始活度乘以每位点容量和模拟位点数得到粒子数。初始粒子数和已占位点数必须为整数。理想膜体积可通过 `volume_nm3` 与 `volume_source_ref` 显式核对。每 nm³ 在 1 mol/L 下对应 0.602214076 个粒子。对于局域 MD 观测，先用声明的标准态和活动度模型将浓度映射到体相边界活度。用于有限膜库存的体积必须对应同一膜层和模拟位点。

默认 `exchange_model="closed"` 省略体相交换。对首次遗漏交换的概率采用上界 `1-exp(-k_ex*(capacity*bulk_activity+initial_free+initial_bound)*time)`。若上游保留同一储库的配对活度，逐组复算该界并取最大值。该范围是删组对照，未提供总体置信区间。需要该证据时设 `require_paired_bulk_activity=true`。超出 `max_omitted_exchange_probability` 会阻断，概率界的适用量是路径分歧事件。无产物出口时，封闭对照另给出可逆出生–死亡过程的矩阵指数解。

将下例字段合入同一 `finite_film` 请求以启用开放交换。补给以强度 `k_ex * capacity * bulk_activity` 发生，流出以强度 `k_ex * N` 发生。两者均以单粒子跳变进入现有直接法 kMC 调度，库存浓度在事件之间恒定。膜内吸附的每指派速率为 `k_ads * N / capacity`，脱附归还一个粒子。库存耗尽时仍可等待体相补给。辅助交换状态不计入催化位点归一化。零体相活度时只保留流出，零交换系数时得到封闭动力学。[Gillespie 1977](https://doi.org/10.1021/j100540a008)

```json mcp=chem_compute_campaign_plan_followups case=finite-film-open-exchange
{"task":{"snapshot_page":{"inspect":{"finite_film":{"exchange_model":"immigration_death","volume_nm3":3.321078134347693,"volume_source_ref":"controlled independent-site cell","event_budget":1}}}}}
```

每个种子回报库存、补给、流出和反应守恒。指定的 `trace_seeds` 返回可由 `inventory_audit` 复核的事件证据。事件时钟与前后库存来自求解回执，倾向率由已绑定参数和事件前库存重算。回执截断时保留已完成窗口的通量，事件审计标为 `unknown`。遇到 `partial` 时按原快照和模型回填 `checkpoint`，在求解器的累计 4,096 事件记录限制内选取追加预算。对 MKM 条件扫描，先保存 `detail="full"` 的单条件页，然后按 `sweep_condition.grid_sha256` 和 `index` 选取。本页缺失该条件时先继续上游分页。

开放可逆且无产物出口时，可与平衡的泊松库存和二项覆盖度核对。窗口结果按成对种子样本报告通量协方差和可分辨的选择性。两个出口给定按 `product_steps` 排序的 `product_barrier_covariance`（eV²、明确来源）时，同一前体竞争份额另报一阶热化学协方差。热化学总通量误差和开放模型的配对输入误差仍待传播。该子模型适用于固定条件、无位点相互作用、理想线性膜活度的等价独立位点。

## review:R05 · 覆盖度对表观动力学的影响

表面中间体的形成与消耗共同决定覆盖度。取覆盖度接近 0 或 1 的常数极限会简化 Tafel 推导，适用性取决于电位范围。作者更正补充了以 1 M 为标准浓度的约定。

**适用限制**　先核对覆盖度随电位的变化、活度无量纲化和速率常数单位。作者说明更正未改变论文结论，不能据此认定某一极限对其他体系成立。不同覆盖度窗口不一定能沿用同一极限斜率。

定位 2026-12-13 / R05 · DOI 10.1038/srep13801

文件 `integration/objects/4f/4ffbcc069f98b47abc547f7266f203f871b855c9b459c33178a9abd8181de6cd` · 记录指纹 `62e26a7f37e88723e8f214be4535bbc757a4285bdbba970316f57e77c232f57d`

用 `python3 -B search.py --mode lexical --action trace review:R05 --json` 核对绑定来源。

## review:R21 · 电催化速率常数的比较条件

这篇综述将电极电位、溶剂、电解质与 pH 作为共同影响电催化速率常数的环境变量，并讨论理论模型和电子结构模拟的联系。

**适用限制**　跨文献比较需记录电势参照、速率定义、温度、单位与界面条件。综述列举影响因素，未提供对任意反应都适用的统一修正量。定量比较回到原始研究的速率式和数据。

定位 2026-12-13 / R21 · DOI 10.1016/j.coelec.2022.101110

文件 `integration/objects/da/dae4c488b8e612c32c9060f201c409af34f44ee3199320a2b2f67447341b757e` · 记录指纹 `f939ee70e232e0e4a8c14d03865b9bf60a65e8eab718a534e51604146f3f921a`

用 `python3 -B search.py --mode lexical --action trace review:R21 --json` 核对绑定来源。

## review:R22 · 稳态和详细平衡的检查

主方程稳态要求每个状态的总流入和总流出相等。热力学平衡的详细平衡条件进一步要求每一对互逆微观过程的概率流分别相等。

**适用限制**　检查模型时分别计算节点净流和成对净流。受驱动稳态可以维持循环通量，不能仅凭覆盖度随时间不变认定平衡。核查微观动力学模型的正逆速率时，先确认微观状态及热力学参照相符。

定位 2026-12-13 / R22 · DOI 10.3389/fchem.2019.00202

文件 `integration/objects/59/59c0a7c59a1a29c0fe452cfaa3244b45a05bb9b18c7453efccd98924dc62d3ee` · 记录指纹 `4550842e0460971d7a7280ed02ffd377ed29f9436c9c1ff39693a803eb8c8c7a`

用 `python3 -B search.py --mode lexical --action trace review:R22 --json` 核对绑定来源。

## review:R55 · 电催化速率方程的活度和标准态

原论文速率式约定标准浓度为 1 M。无量纲活度 aᵢ = γᵢcᵢ/c°，代入速率式需保持浓度尺度及速率常数单位一致。作者报告更正不改变原文结论。

**适用限制**　速率常数数值与单位依赖活度、浓度或分压的定义。非理想体系仍需核对活度系数，不能将无量纲活度当作有量纲的浓度。

定位 Author Correction (part 0) · Author Correction (part 1) · Author Correction (part 5) · Author Correction (part 6) · DOI 10.1038/s41598-020-62993-x

文件 `integration/objects/d4/d4bc4a4c64faf1792dd5c5d702270eba5aa3b9d2adcef4e5590a9a0f1d0fe1e0` · 记录指纹 `34f1433176eba0f88a3764ad275f91a655d086a547b273fc9fda3e669e0f6232`

用 `python3 -B search.py --mode lexical --action trace review:R55 --json` 核对绑定来源。

## review:R80 · 多位点微观动力学的速率控制度扰动与几何依赖

论文将界面输氧和金属位点反应分开。小 Ni 颗粒的甲烷活化和较大尺度的输氧过程可分别成为控制因素。文中速率控制分析采用 1% 扰动并保持平衡常数不变，H₂ 速率和 H₂/CO 选择性分别评估。

**适用限制**　实现复核时要成对改变对应正逆速率常数，检查平衡常数和稳态残差。尚未重建补充参数、初始覆盖度和空间耦合网络，无法独立给出跨尺寸的控制度曲线。

定位 Abstract (part 0) · Catalyst Model: Site and Geometric Parameters · ¶10 (part 10) · Rate or Selectivity-Controlling Kinetic Parameters · ¶42 (part 42) · DOI 10.1021/acscatal.5c07743

文件 `integration/objects/8d/8df77331f452f30f3dece91824c3764238d76d14de0960dbc0b4cf4840195997` · 记录指纹 `88dd029961e145f261eef3ed532d35376ef3445ae7005c789f56c7f26cfc7c20`

用 `python3 -B search.py --mode lexical --action trace review:R80 --json` 核对绑定来源。

## review:R84 · 基元步、过渡态与中间物种的速率控制度为何需要区分

原摘要把控制速率的过渡态和中间物种列为识别对象。JACS 第 37 期同题名文章为补引前人工作的更正。引用中间物种控制度的概念沿革时要同时列出更正及其中的两篇文献。

**适用限制**　依据原摘要和出版商更正，未取得原论文全文。明确扰动对象、固定的热力学量与符号前，不交叉套用基元步和中间体的灵敏度，也不凭更正推断数值改变。

定位 §1 (part 0) · DOI 10.1021/ja9000097

文件 `integration/objects/17/1725c0485f818fbff4d0b817448a198e659e2d742879c7285ccd68cc3b5117cd` · 记录指纹 `6c4587366df745a20adc2ae6b20dc0dbc971d784f42135d1c1c141b86247d0b5`

用 `python3 -B search.py --mode lexical --action trace review:R84 --json` 核对绑定来源。

## review:R85 · 最大速率分析的精确条件与筛选用途

摘要中的最大速率按其他步骤准平衡求得。作者为精确表达限定串联步骤的化学计量数为一，并要求主要吸附物种与气相准平衡。更一般的网络可先作筛选，再核查覆盖度和各步的速率控制度。

**适用限制**　本条只核对摘要。含分支、非单位计量数或主覆盖物远离准平衡时，应检查完整网络的稳态解和物料守恒。未复算文中实例，不能据此断定唯一控速步骤。

定位 §1 (part 0) · DOI 10.1073/pnas.1605742113

文件 `integration/objects/ba/ba4e235a205e16166d18e735edd6b2c0761da84bf0177ad07204918de9ed6651` · 记录指纹 `18592cb06838190e7f576b47ecceb4a59703fe1c3a97faad066ef5c706e6dcee`

用 `python3 -B search.py --mode lexical --action trace review:R85 --json` 核对绑定来源。

## review:R86 · Cu36(111) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 +0.34611 eV。独立结构按带符号计量求和为 +0.02543 eV。初态与独立 NO₂ 吸附结构使用同一 ID。终态的 NO 与 O 同处路径晶胞。另一式按 NO* 与 O* 两份独立结构和洁净面计量。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.301 Å 变到 3.088 Å。离散最高帧相对首帧为 0.64402 eV。

**适用限制**　两条记录都给正值，不能因此把两种终态视为等价。引用时给出各自结构 ID。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NjUx (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/9f/9f86771be1f57b9cd3718001912d6598118ac77de6c2a741dabf3dc8afafa290` · 记录指纹 `8fad0fac6af7f23ad8455a9d7ba290e5a3947fdd6f8302c18282ee1b9e971942`

用 `python3 -B search.py --mode lexical --action trace review:R86 --json` 核对绑定来源。

## review:R87 · Ni27(111) 上 NO3* 解离的路径和独立结构参照

路径末帧减首帧为 -0.69755 eV。独立结构按带符号计量求和为 -1.64474 eV。首帧与独立 NO₃ 吸附态的结构 ID 不同，两者总能之差约为 −0.04779 eV，按首帧减独立结构计算。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.299 Å 变到 3.073 Å。离散最高帧相对首帧为 0.37109 eV。

**适用限制**　除终态构造外，初态也有差异。不能把反应能的变化全部归因于共吸附。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzIw (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/73/73b9bc72e64deaf2d5fe7263c2a246a7eae4ee22c5d1788e97995e11ae87749c` · 记录指纹 `6cee3d1372f8b0c08af00328f30dab4077971e5be9a105561ca1e21f97ac34c8`

用 `python3 -B search.py --mode lexical --action trace review:R87 --json` 核对绑定来源。

## review:R88 · Pt27(111) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 +0.11770 eV。独立结构按带符号计量求和为 -0.34638 eV。相同初态下，共吸附路径端点差为正，独立吸附态组合为负。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.288 Å 变到 3.317 Å。离散最高帧相对首帧为 0.78418 eV。

**适用限制**　若构造反向势垒，只能在同一路径中以末帧为零点。不能从路径最大值减去另一条记录的反应能。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NjUy (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/f1/f105dea0d1ba25af5b85dd534fd0ff31e4243a165e7745038fa968b63b2bf6ff` · 记录指纹 `d5e81128c6ae42bccacf12c6797e86ba9a12ccdffca8af4efa2d9ce0f06b058d`

用 `python3 -B search.py --mode lexical --action trace review:R88 --json` 核对绑定来源。

## review:R89 · Ni27(111) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 +0.36402 eV。独立结构按带符号计量求和为 -1.86494 eV。两种结果符号相反，初态结构 ID 相同。路径第 4 帧最高，之后的两个中间帧和末帧逐步下降。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.259 Å 变到 2.643 Å。离散最高帧相对首帧为 1.39034 eV。

**适用限制**　不能把独立吸附态的放热符号作为路径末帧能量排序的依据。还需检查实际覆盖度与位点。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzM3 (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/be/be095bade681de851e2e1b9c7792c8ab85f7c0b0c2754948b629ad75b8d1d003` · 记录指纹 `f271c8e17cbc1467a28c875620ac22cb2df9d97d2acee9c1702e21cc146af0db`

用 `python3 -B search.py --mode lexical --action trace review:R89 --json` 核对绑定来源。

## review:R90 · Ru36(0001) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 +0.56925 eV。独立结构按带符号计量求和为 -1.76643 eV。两种参照产生相反符号，路径末帧较长的 N–O 间距仍约为 1.97 Å。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.261 Å 变到 1.967 Å。离散最高帧相对首帧为 0.80106 eV。

**适用限制**　单个末帧间距不足以确认碎片已分离或形成独立稳定吸附态。需结合终态弛豫和邻域复核。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzIx (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/c2/c2b83ea659fbca7995ed45a3d46d9425d828889542aee661728665fddf98c8e2` · 记录指纹 `3e2bb4daa5a63112d55f3470a049456b46b80ca2a1f414168a8ad3d3db8f79ba`

用 `python3 -B search.py --mode lexical --action trace review:R90 --json` 核对绑定来源。

## review:R91 · Ag27(111) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 +1.32270 eV。独立结构按带符号计量求和为 +1.18256 eV。路径最后三帧无明显能量下降，最高帧与末帧的差值小于 0.01 eV。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.281 Å 变到 2.658 Å。离散最高帧相对首帧为 1.33038 eV。

**适用限制**　离散帧能差很小，未检验路径收敛和过渡态频率，不能据此断言反向过程无势垒。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzQx (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/fa/fae22c7fff80e4f1a29217f3e51a673b5606cb3904b97405434864bf6ef0f3a1` · 记录指纹 `bd9679d45a8dbc9dcee9c11d3644958faf875208ace5edbe26ec58c9d2fa5b09`

用 `python3 -B search.py --mode lexical --action trace review:R91 --json` 核对绑定来源。

## review:R92 · Rh27(111) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 -0.70366 eV。独立结构按带符号计量求和为 -1.08959 eV。两套参照均给负的反应能，路径上却存在高于首帧的图像。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.309 Å 变到 3.241 Å。离散最高帧相对首帧为 0.36592 eV。

**适用限制**　端点放热不等于动力学无阻碍。不能把独立结构参照移到路径最高帧上。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NjUw (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/c5/c5edff633151ca215a6e5bf9e27e328854e2a50c306405f41562b089fda5276b` · 记录指纹 `413386f3453033ae68aa1858440928536c19bec9f1d37986632e6fa412d8690a`

用 `python3 -B search.py --mode lexical --action trace review:R92 --json` 核对绑定来源。

## review:R93 · Cu36(111) 上 NO3* 解离的路径和独立结构参照

路径末帧减首帧为 -0.69192 eV。独立结构按带符号计量求和为 -0.54836 eV。路径含 10 帧，最后两帧间能量下降超过 1 eV。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.296 Å 变到 4.059 Å。离散最高帧相对首帧为 0.65051 eV。

**适用限制**　末段变化集中，需检查路径分辨率和终态弛豫。仅按所给离散坐标核算。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzU2 (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/da/da7bcac3910b525aeacd7586f047b1ca097ce854ec9c82fd19abff181910fc42` · 记录指纹 `cc751e39ffc61a039e6aae84aae696ce45ced70814f9d56aef2c556cbfd12627`

用 `python3 -B search.py --mode lexical --action trace review:R93 --json` 核对绑定来源。

## review:R94 · Ag27(111) 上 NO3* 解离的路径和独立结构参照

路径末帧减首帧为 +0.52524 eV。独立结构按带符号计量求和为 +0.44421 eV。第 2 帧低于首帧，随后第 3 帧为路径最高值。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.288 Å 变到 3.536 Å。离散最高帧相对首帧为 1.20810 eV。

**适用限制**　首帧和整条路径的最低帧不重合。若将最低帧设零点，必须单独标明参照改变。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2Njc3 (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/56/560565e51168b9f3bdf4efd77185755eb606be1388739dd1692ea7ad643e1c07` · 记录指纹 `1524dc5cd56410abca7bd4f953ef31f07ece6b9f022ccccf5e7b89b8ea9279b1`

用 `python3 -B search.py --mode lexical --action trace review:R94 --json` 核对绑定来源。

## review:R95 · Ru36(0001) 上 NO3* 解离的路径和独立结构参照

路径末帧减首帧为 -0.97725 eV。独立结构按带符号计量求和为 -1.97877 eV。两套参照都给负值。路径第 3 帧达到最高值，后续能量连续下降。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.298 Å 变到 3.354 Å。离散最高帧相对首帧为 0.41285 eV。

**适用限制**　独立结构组合中多出的洁净面和产物参照要逐一计数。两套结果不可按同温度自由能直接比较。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzE4 (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/c3/c36174df11c66815600eda8fb97e85b3431ab9fbd7c4cc782fead0a664a4a3b5` · 记录指纹 `aab33d511e8abf28f03ba6bcdb9b9e00296baafa9366d448eaa81b8c21857b93`

用 `python3 -B search.py --mode lexical --action trace review:R95 --json` 核对绑定来源。

## review:R96 · Rh27(111) 上 NO3* 解离的路径和独立结构参照

路径末帧减首帧为 -0.35808 eV。独立结构按带符号计量求和为 -1.23959 eV。相同起始结构下，路径在第 5 帧达到最高值，较长 N–O 间距在末帧超过 3 Å。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.300 Å 变到 3.009 Å。离散最高帧相对首帧为 0.60912 eV。

**适用限制**　路径末态的局部环境与分开计算的 NO₂ 和 O 仍要分别检查，不能用间距推断相互作用能。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzU3 (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/65/65a7680d8c24fa71c152f29c38f8f6303253e6569a940696d912d143dbbb6d90` · 记录指纹 `8beccc78a3408e10d6460e919f7debbdb042b9058c2b45be8411ba874758fea3`

用 `python3 -B search.py --mode lexical --action trace review:R96 --json` 核对绑定来源。

## review:R97 · Pt27(111) 上 NO3* 解离的路径和独立结构参照

路径末帧减首帧为 -0.02007 eV。独立结构按带符号计量求和为 -0.80930 eV。路径末帧接近首帧，差值约为 −0.020 eV，独立吸附态组合的反应能则明显更负。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.300 Å 变到 3.344 Å。离散最高帧相对首帧为 0.73402 eV。

**适用限制**　接近零的电子能差不能判定电化学过程处于平衡。缺少熵、零点能和电位条件时不报告自由能方向。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NzM0 (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/66/6662173d3899ccf3cb08803be19641659b026a4737cd91b42dc0cff0a5a467cb` · 记录指纹 `b4d5fb6dbb4b95090ad34885c08bf27df22912ad85bafca7088399508cf2ab14`

用 `python3 -B search.py --mode lexical --action trace review:R97 --json` 核对绑定来源。

## review:R101 · β-Mo₂C(100) 上甲酸反应的热力学、动力学与升温脱附

文中在 β-Mo₂C(100) 上区分产物热力学偏好与形成动力学。批式模型计算到 1 s，涉及 300–500 K，吸附缓慢使大量位点空置。升温脱附另给出两档初始覆盖度，文中判断 CO₂ 在约 320 K 易脱附。

**适用限制**　不能把升温结果等同于固定温度下的稳态选择性。没有独立验证完整的反应网络、温度程序和气相传质，不能从该计算推出电化学电位依赖。

定位 Abstract (part 0) · Conclusion · ¶56 (part 57) · DOI 10.1016/j.cattod.2021.04.011

文件 `integration/objects/db/db181c6c66406d3f31dd8a3de1dd30e5f5c9dd9c98a22c566ddc859c342b93a9` · 记录指纹 `9697775040be73d9d0720b4595b2b724e450da2303bdddcae246a696931a16b0`

用 `python3 -B search.py --mode lexical --action trace review:R101 --json` 核对绑定来源。

## review:R118 · Ni(111) 的 41 步 Zacros 机理与气相参照

接收稿表 2 与补表 S3、S4 及四组输入交叉核对。将双齿物种计一次，按机理前后态和气相系数确定方向。19 个单体、7 个气相、50 个配对参数与两张补表的显示精度相容。按单体项与气相项对照，R1、R2、R12、R30、R32、R36、R41 与表 2 区间不重叠。R1 得 −0.147 eV，印值 −0.14 eV。按位数较少的 S3 重算仍有 R2 和 R41 不相容。R41 甲醛脱附按输入为 0.508 eV，表 2 报 0.58 eV。

**适用限制**　单体项是条件性检验。t-COOH 按标签关联 COOH，未确定取向。按显示末位半单位计算闭区间，参照气体固定为零。未重放完整局域构型和簇计数，未运行 kMC。没有查明差异原因，不可回写发表值或用作自由能及活化能。

定位 2026-12-13 / R118 · DOI 未登记

文件 `integration/objects/fd/fda54f6eab955bbe286c46c6644d6b8420f92eb7af51e2b5c348b12a4619bc89` · 记录指纹 `0b6a3b89e2a24ee3e133e67667b060d4bf793d99e707e1d8a5bb30e38aa5bccb`

用 `python3 -B search.py --mode lexical --action trace review:R118 --json` 核对绑定来源。

## bridge:multi-component-finite-film · 双储库和非等价位点有限膜

`chem_compute_campaign_plan_followups` 的 `open` 预测可交给 `finite_film`。单组分请求使用
`reservoir`、`adsorption_step` 和 `site_count`。多组分请求使用 `components`，每项声明
`reservoir`、`adsorption_step`、`site_type` 和该类型的 `site_count`，顶层 `site_count` 必须等于各项之和。
每个组分的速率必须来自同一 `solution-1M`、同一温度和无覆盖度势垒的开放网络。桥接层把每个储库
映射为原生 `lattice_kmc` 的独立 `inventory`，逐事件保留 `before`、`after`、规则和方向，按站点类型
返回终态占据数和库存。各类型的格点数与 MKM 池容量必须成同一比例。该比例给出每模拟晶胞的
MKM 参考位点数，乘以每参考位点、每单位活度的粒子数得到该组分的 `amount_per_activity`。
对于已完成的产物轨迹，`product_selectivity.flux_per_site_s` 和 `denominator_per_site_s`
按实际催化位点数归一化。与 MKM 在同一时间窗比较时用 `flux_per_reference_site_s`，
并按 `product_order` 读取 `sampling_covariance_per_reference_site_s2`。由催化位点口径
转换到参考位点口径时，通量乘以 `catalytic_sites_per_reference_site`，协方差乘以其平方。
两个单位池各含一个格点时，转换因子为 2，选择性保持不变。按种子复算产物总数，
并用实际时间窗与参考位点数核对结果。若仍有检查点，先用相同模型和种子续算至终点。
`exchange_model="immigration_death"` 时，各储库独立处理补给与流出，
仍受原生库存事件预算和截断诊断约束。

该路径只适用于显式声明的表面池、每个组分一个单位计量吸附步以及零活度产物汇。不同温度、标准态、重复
站点类型、覆盖度相关势垒或恒电位响应会阻断并要求回到匹配的 MKM 条件。库存事件被截断时返回
`inventory_audit.status="unknown"`，不能把终态库存当作完整事件审计。结果的
`scientific_qualification` 仍为 `not_evaluated`，需要独立的热化学和空间模型证据。

```json mcp=chem_compute_campaign_plan_followups case=finite-film-multi-component
{"task":{"snapshot_page":{"inspect":{"task_id":"mean","finite_film":{"reservoir":"C","adsorption_step":"ads-C","components":[{"reservoir":"C","adsorption_step":"ads-C","site_type":"top","site_count":2},{"reservoir":"N","adsorption_step":"ads-N","site_type":"bridge","site_count":1}],"site_count":3,"seeds":[2,7],"trace_seeds":[2],"max_omitted_exchange_probability":0.5,"site_equivalence_ref":"controlled typed site populations"}}}}}
```

示例中的上游快照必须已经包含 `film_boundary`、两个独立站点池和同温度的 `ads-C`、`ads-N`。
源 MCP 先以 `detail="full"` 保存该条件，再提交这个投影。跨进程恢复沿用返回的 `checkpoint`，
不重写 `solver_input_sha256` 或组件身份。

### 分段补给与跨进程续算

在 `exchange_model="immigration_death"` 的有限膜请求中，`refill_protocols` 按储库声明分段恒定的
连续补给。各阶段给绝对结束时间（秒）和补给量（每模拟晶胞每秒的粒子当量），末段结束时间须等于 MKM
预测时长。指定组分使用确定性的连续补给代替恒定泊松流入，库存可包含小数。当库存达到一个粒子当量时，
消耗事件才可发生。吸附每次消耗一个粒子，脱附每次归还一个粒子。流出使用上游固定交换系数和当前库存
计算倾向。分段流出系数和随机分段流入需要相应求解器能力。积分倾向可在阶段内部随库存连续变化。
[Anderson 2007](https://arxiv.org/abs/0708.0370)

```json mcp=chem_compute_campaign_plan_followups case=finite-film-scheduled-refill
{"task":{"task_family":"bridge_batch","project_id":"fixture","source_ref":"finite-film","batch_ref":"scheduled-film","changes_only":true,"since_token":"replace-with-MKM-snapshot","snapshot_page":{"inspect":{"task_id":"mean","finite_film":{"components":[{"reservoir":"CO","adsorption_step":"tsC","site_type":"M","site_count":1},{"reservoir":"NH3","adsorption_step":"tsN","site_type":"bridge","site_count":1}],"product_steps":["COout","NH3out"],"site_count":2,"seeds":[2,7,11,19],"trace_seeds":[2],"max_omitted_exchange_probability":0.001,"site_equivalence_ref":"controlled typed site populations","exchange_model":"immigration_death","refill_protocols":{"CO":{"source_ref":"controlled CO pump","stages":[{"end_time_s":1.25,"refill_rate_per_s":0.0},{"end_time_s":4.0,"refill_rate_per_s":1.5}]},"NH3":{"source_ref":"controlled NH3 pump","stages":[{"end_time_s":2.0,"refill_rate_per_s":1.0},{"end_time_s":4.0,"refill_rate_per_s":0.25}]}},"stop_time_s":1.25,"event_budget":256}}}}}
```

先保存 4 秒 MKM 预测。上游应有两个池及 `CO`、`NH3` 的 `film_boundary`，产物为零活度汇。
`stop_time_s` 到点后返回检查点，保留规定的补给阶段。下一次在同一请求填入 `checkpoint` 并移除
`stop_time_s` 即可续跑。换页或更新无关任务时，数据相同的 MKM 条件可复用检查点。条件、种子、阶段或
所绑定证据改变后，使用新输入重新初始化。回执的 `integrated_feed_amount` 可与阶段时间积分独立对照，
`cumulative_efflux_events`、产物清点和 `total_particle_residual` 可继续核对库存闭合。逐事件记录仅按
`trace_seeds` 返回，截断时事件审计为 `unknown`，累计物料账仍可核对。
使用旧版组分容量换算产生的多组分检查点时，从同一个已核对的 MKM 预测重新初始化。

结果给出按总催化位点和秒归一化的窗口平均产物流量，附同种子产品计数的抽样协方差。不同前体的产物
可比较窗口产率，条件竞争比例仅适用于共用前体的出口。泵的输入量须有来源。MD 分块协方差描述边界
条件的不确定性。对于使用恒定体相活度的泊松补给，`bulk_feed_evidence` 用
`k_ex * amount_per_activity` 将上游联合活度协方差转换为补给强度协方差，保留储库间的交叉项，
单位为粒子数²/秒²。缺失联合估计时协方差为空。显式给定的泵流量需要其自身的测量误差，产品
选择性附带的种子误差适用于给定补给和速率条件。
对于无产物出口、定常交换的独立组分，`reversible_references` 给出泊松库存与二项覆盖度的稳态对照。
关闭交换时给出指定预测终点的出生–死亡过程矩阵指数解。分段补给的储库需按其实际时间窗做独立对照。

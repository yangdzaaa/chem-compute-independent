# 从任务回执到可交付的科研结果

以下为诊断路径，查询时使用本人有权访问的作业记录。调度器字段会随版本与站点配置变化。日志案例来自上游测试归档，不会实际访问集群或启动计算。状态不明时保留现场，先恢复任务身份。

## JOB01 · 提交后网络断开，没有拿到作业号，能再点一次吗？

检索词：Slurm sbatch timeout 提交不明 回执丢失 重复提交 squeue sacct

网络超时只说明客户端没有及时收到答复。把“服务已接收请求”“调度器已分配 ID”“求解器已开始写输出”拆开查。先从已有项目任务中找提交时间窗、账号、集群、工作目录、输入哈希与已记录 ID。再查当前队列和同一时间窗的历史核算，注意选对时区，不能只搜相同作业名。见 `manual:slurm_queue@1`、`manual:slurm_accounting@0`、`manual:slurm_accounting@9`。

- 唯一匹配的作业仍在排队或运行，恢复跟踪。同一 ID 若经过重排队，核对每次尝试的时间、节点和结果目录。需要早期核算行时查站点是否提供重复记录。
- 唯一匹配且已结束，先回收原输出。队列消失可能只是运行完毕。已有完整结果时不要因为丢过回执再跑。
- 历史查询空白时查记账延迟、查询起止、集群和可见权限。多条候选或证据仍缺时保留“提交状态不明”，不得猜 ID 取消或重发。只有确认未提交或终态确需重试后，才在已有授权范围内创建新尝试并关联旧记录。

## JOB02 · 同样在 PENDING，哪一种等待值得改资源申请？

检索词：Priority Resources QOSGrpCpuLimit Dependency DependencyNeverSatisfied pending 排队

Slurm 一次可只显示调度器碰到的一项限制。先记录观测时刻、原因和任务条件，再做第二次快照。

| 原因 | 先核实什么 | 不宜做什么 |
|---|---|---|
| Priority | 同分区或预约内有更高优先级任务，查资格时间 | 把原因当成确定启动时间 |
| Resources | 内存、节点拓扑、GPU 型号、时限能否同时满足 | 仅根据空闲 CPU 总数断言够用 |
| QOSGrpCpuLimit | 同一服务等级累计占用和配额 | 认为换一个作业名能消除配额 |
| Dependency | 上游是否仍有完成可能 | 为抢时间把科学依赖去掉 |
| DependencyNeverSatisfied | 旧依赖条件已不可能成立，检查具体父作业与重试关系 | 一直等待或悄悄把失败改成成功 |

依据 `manual:slurm_reason@0`、`manual:slurm_reason@2`、`manual:slurm_reason@4`、`manual:slurm_reason@6` 及 [调度原因](https://slurm.schedmd.com/job_reason_codes.html)。若缩减申请，先用小样确定单位步时间和峰值内存。不能用减少 k 点或省掉溶剂等改变科学问题的方式伪装成资源调整。

## JOB03 · 为什么批脚本 0:0，某个求解步骤却失败？

检索词：ExitCode DerivedExitCode COMPLETED srun batch 信号 退出码

ExitCode 两列是退出状态和终止信号。sbatch 记录批脚本，srun 对应具体步骤。假设脚本末尾归档命令成功，批作业显示 0:0，求解步骤 .0 却为 2:0，那么归档成功不能挽救计算。若是 0:9，检查被信号终止的证据，不能仅凭 9 推断内存溢出。查看作业、.batch 与每个求解步骤的 State、End、ExitCode 和输出末段，分清哪个进程在何时退出。

DerivedExitCode 初始反映作业步骤的最高退出码，可在事后修订。手册示例中作业 123 仍是 COMPLETED、ExitCode=0:0，派生值却改为 49:0。故冲突时保留原始行和修改说明，不能把 49 当作该求解器亲自返回的错误号。见 `manual:slurm_exit@0`、`manual:slurm_exit@2`、`manual:slurm_accounting@6`、[退出码文档](https://slurm.schedmd.com/job_exit_code.html)。

## JOB04 · 数组任务只看到一行，怎样查缺失的构型？

检索词：ArrayJobID ArrayTaskID SLURM_ARRAY_TASK_ID aftercorr afterok 数组任务 缺帧

用“数组主号、数组下标、尝试、输入指纹”关联构型。队列会压缩显示多个下标，重排队还可能改变实际创建次序。SLURM_JOB_ID 大小不能确定构型顺序。输出保留 %A 和 %a 或等价映射，注意长下标列表可能被字段宽度截断。见 `manual:slurm_array@0`、`manual:slurm_array@1`、`manual:slurm_queue@2`。

算例请求下标 {2,4,6,8}。2、8 各有一份可验输出，4 留下两次相同输入的副本，6 没有回收。文件数也是四，唯一覆盖率最多 3/4。先比较 4 的两个输出哈希、不同尝试与终态，保留有据的父记录。6 先查是否已算完但未回收。对 NEB 或声子，缺一项可能使整条路径或部分力常数无法判定。

默认不设置作业依赖。读取现有队列时，aftercorr 表示相应下标成功，afterok 要求成功退出，afterany 只要求结束。见 `manual:slurm_array@3` 和 [数组依赖](https://slurm.schedmd.com/job_array.html)。调度条件只检查过程，后处理仍要读取输入身份与科学判据。

## JOB05 · 被杀、超时还是内存耗尽，MaxRSS 应怎样读？

检索词：OUT_OF_MEMORY OOM TIMEOUT CANCELLED PREEMPTED NODE_FAIL MaxRSS ReqMem

先定发生在哪个节点、哪一步、哪个时间点。核对 State 与 ExitCode、节点事件和写入中的最后一帧。TIMEOUT 对照时限，OUT_OF_MEMORY 对照具体步骤的内存限制，NODE_FAIL 查节点故障与同一输入在其他节点的结果。被取消或抢占时保留终止原因，不能自动改理论参数。见 `manual:slurm_codes@0`、[状态与清理阶段](https://slurm.schedmd.com/job_state_codes.html)。

`manual:slurm_accounting@5` 的 MaxRSS 描述某一步中单个任务的最大观测值。假设 8 个进程，MaxRSS 为 6 GiB，节点申请 32 GiB。6 小于 32 不能排除总量超限。8×6 也不能当作证实发生了 48 GiB 同时占用。查进程分布、共享内存、采样频率、节点级峰值与限制是每核还是每节点。缺数据时报“未能定位到内存峰值”，不要填零。

若问题只在交换、后处理或大矩阵分配时出现，短 SCF 试跑不会经过峰值。保留该阶段和真实矩阵尺寸，缩短独立试验的重复次数，判断内存随进程组、尺寸和并行布局如何变化。

## JOB06 · 两种核数怎么比成本，CPUTimeRAW 等于实际算力吗？

检索词：sacct CPUTimeRAW TotalCPU AllocCPUS ElapsedRaw 核时 预算 并行效率 加速比

分配 CPU 秒按 ElapsedRaw × AllocCPUS 核算；TotalCPU 为可见的用户态和系统态累计 CPU 时间。一个父作业与其步骤可能重复计入，先统一粒度，保留被中断步骤的统计缺口。信号终止时子进程时间可能不完整。依据 `manual:slurm_accounting@6`、`manual:slurm_accounting@9` 和 [核算字段](https://slurm.schedmd.com/sacct.html)。

示例相同问题 32 核用 3600 s，64 核用 2250 s。相对加速 1.60，倍增核数后的并行效率 80%。分配量从 32 增到 40 核时，多花 25% 换取 22.5 分钟。若第二次 TotalCPU 为 108000 s，CPU 时间占分配量 75%，与上述 80% 是两种分母。队列等待、文件搬运及 GPU 利用率另列。

若两次迭代步数、自动补齐空带、预热、重启状态不同，拆成相同步计时和端到端计时。为批量筛选选择每个合格结果的核时，为有截止时间的单作业比较预计排队加运行时间。站点计费按其约定，不能由核时直接报金额。

## JOB07 · QE 超时或输出截断，哪些情形只需要重新回收？

检索词：Maximum CPU time exceeded 短文件 截断 回收不全 重跑 重启 PWscf

`case:qe-7bfc731873eef99ed29d@meta` 与 `case:qe-a36f9005161a4718344c@meta` 均在第 708 行出现 CPU 时间耗尽，第 712–713 行显示第 2 个 k 点、第 1 次 SCF 内中止。一份到 782 行还有 JOB DONE，另一份只到 715 行。它们能确定求解过程停止的位置。仅凭末行不能确认是墙钟限制、程序内部限制还是另有信号。

1. 任务仍运行或处于清理阶段时，记录文件大小和修改时间，等写入完成再核对。若源端已封存且摘要与本地不同，先只回收该文件并复核。
2. 两端摘要相同而日志截断，查调度信号、存储配额、重启文件和最后一个完整阶段。若需重算，沿用父记录并写入独立目录，不能把旧尾部与新开头拼成一次成功。
3. 若只收到 `case:qe-8c1a1688d751f3ea1923@meta` 那样的 8 行错误摘录，能辨认 c_bands 未收敛，无法判断具体 k 点、带数和残差趋势。先要原始输入和完整上下文，不直接增加空带。

## JOB08 · 读到了重启文件，是否就续上了同一条轨迹？

检索词：WAVECAR CHGCAR ISTART continuation checkpoint read_restart Langevin 可重复性

先决定要求的是同一物理方案下的重新求解、相同初始状态的独立续段，还是逐步可复现的轨迹。三者需要的证据逐级增加。

**电子计算。** `method:VASP.ISTART@0` 记载 WAVECAR 缺失或带数、k 点不匹配时可能回退。核对实际 ISTART、ICHARG、轨道与电荷来源、原子序和磁态。改变参数后得到的新单点可作为新条件结果，不能算作无缝延续。用同一几何干净初猜复算目标量，分开比较末态和所用步数。

**动力学。** 至少核对最后一个完整位置、速度、晶胞、步号、时间基准以及积分器的内部状态。扩展系综还须有热浴和压浴变量。随机热浴要验证随机流的恢复，保存同一初始种子并不等于恢复中间状态。`manual:M03-593db89d831c8d9a64d3@0` 的 Langevin 示例说明重启后路径可分叉。

复核重叠边界的帧号和时间，重合帧只计一次。若位置相同但速度重新生成，可作独立分支，不能跨断点计算速度自相关或首次到达时间。以分支内平衡和统计对照决定能否合并静态分布。

## JOB09 · DENTET 被自动修复，能继续与原来一批能量混排吗？

检索词：DENTET KPOINTS custodian ISMEAR SIGMA 自动修复 可比性 四面体

`correction:atomate-7e530e516daa3ff59d13-399bcf818a-0-0@0` 记录修改 KPOINTS 为 4×4×4，此后 `correction:atomate-7e530e516daa3ff59d13-399bcf818a-0-1@0` 记录改用 ISMEAR=0、SIGMA=0.05 eV。对应分子静态样例 `case:atomate-8d843623aa8dfe89a4ba@meta` 在 OUTCAR 第 224、243 行给出该网格和 10 个不可约点，第 352 行确认占据参数。两次修改都留在最终设置中。

先看对象是孤立分子、稀疏超胞还是周期金属。对孤立分子，改变积分方式与增加周期采样是两项不同的干预，后者未必有物理必要。对规则体相，查原网格能否构成四面体。核对同一物理参照在原方案、修复方案和更严基准下的能量差。若 gas 参照移动 +0.04 eV，Eads 中减去该气相能会带来 −0.04 eV/分子的变化。保留修复前后参数，补配对参照或标为暂不可比，不能把修复脚本的输出变成全局默认。

## JOB10 · 三次修复后收敛，要从哪一次起重做对照？

检索词：rot_matrix IncorrectSmearing LargeSigma ISYM SIGMA 任务修复 参数溯源

Fe 样例先因 rot_matrix 设 ISYM=0，再改 ISMEAR=2、SIGMA=0.2 eV，最后将宽度降至 0.14 eV。见 `correction:atomate-ded48a40f07b383ea349-70ca1cf104-0-0@0`、`correction:atomate-ded48a40f07b383ea349-70ca1cf104-0-1@0`、`correction:atomate-ded48a40f07b383ea349-70ca1cf104-0-2@0`。末态 `case:atomate-c19b46e754a670614bfd@meta` 第 304、330 行是 0、2、0.14，53266 行出现几何停止。第 297 行 EDIFFG 为正，按能差终止。

若目标是严格力阈值，先在最终结构、统一对称与占据规则下查残余力。若只是比较能量，用同一末态作单因素对照，逐项恢复待检设置；审查磁序是否因对称操作而改变，再决定哪些几何需重弛豫。若原设置本身不可运行，改用可复现的共同基准，不可倒推出一个从未算出的差值。

解析自动动作还要分操作类型。另一条 `correction:atomate-4b8419ccef1a183a8482-6878e43993-0-0@0` 的 _unset 载荷包含 NCORE 和 0，它表示取消该键。对应 `case:atomate-ddf6cca14226fd5ea6fa@meta` 第 6 行的实际 NCORE 是 1，照抄 NCORE=0 会产生错误的复现输入。

## JOB11 · Q-Chem 把 DIIS 换成 DIIS_GDM，为什么还停在第 200 步？

检索词：out_of_opt_cycles diis_gdm Maximum optimization cycles reached 自动重试 过渡态

第一条修复从末几何继续并切换 SCF 算法，第二条同名错误的 actions 为空。见 `correction:atomate-3e3c5de9a78e0bdb85ca-6e77afa395-0-0@0`、`correction:atomate-3e3c5de9a78e0bdb85ca-6e77afa395-0-1@0`。`case:atomate-61903545d736e00dc55d@meta` 第 166、171 行确认 diis_gdm 和几何上限 200，第 111961 行为第 200 个几何循环，第 112118–112123 行报告超限与致命错误。可确认电子算法的修改得到执行，几何仍未通过。

**重启前判断。** 从连续几何步提取梯度、位移、内坐标与电子收敛。若电子反复跳态，先追踪目标电子态。若电子稳定、几何沿同一方向缓慢改进，可试延长优化。若反复跨越两个构型，先检查冗余坐标、步幅、约束或曲率。寻找过渡态时还需确认负曲率方向，优化循环耗尽时不能直接拿末帧做已验证速率。再次出现同一错误、没有新证据或新方法时，停止无差别重试。

## JOB12 · 上游重算一帧，哪些下游结果需要作废？

检索词：工作流 父任务 依赖 缓存 身份哈希 结构标签 重算 范围

工作流从输入、任务分解、执行与修复到解析和存储有多个阶段。实例见 `paper:PMC12210224@14`、`paper:PMC12210224@34`。把变更定位到具体的原始量，再沿真正用到该量的依赖边传播。

- 原始文件字节未变、解析器单位修复。重做解析、派生数值、图和对应模型标签。即使结果文件名没变，也要记录新解析版本。无须重新求解未变的原始量。
- 同一 NEB 路径的一个能量录错。更正这一帧后重找最高帧并重算双向差值。若更换了图像几何、电子态或约束，邻像切线与投影力也受影响，需重验整条路径。用 `reaction:UmVhY3Rpb246NDU2NjUx@meta` 的图像编号核对同一路径。
- 洁净板参照换版。相对该参照的吸附能均需重算。相同计量、共同依赖这一项的两个位点之差可能不变，先写出抵消式。若换的是磁序或方法，则应重验整组可比性。

保留旧结果及其适用范围。用输入摘要、有效设置、程序版本、结构与原子映射、单位、父记录 ID 和结果摘要确认复用，不用修改时间或目录名判定。

## JOB13 · 自动化显示 90% 完成，能交付多少个科研结果？

检索词：完成率 通过率 回收率 收敛率 覆盖率 工作流 验收 重试偏差

先确定分母是目标体系、作业尝试、单个输出还是完整可比较组。某项研究对 13 类任务测试不同模型，部分复杂题只在特定模型上测，末两项准确率又跨三次运行取均值。name2file 示例约 87% 准确率，同时平均调用 4.9 次而非预期的 4 次。见 `paper:PMC12824235@9`、`paper:PMC12824235@10`、`paper:PMC12824235@17`。此处是工具任务表现，不能移作某一引擎的化学精度。

**教学算例。** 计划 100 个唯一结构，含重试共 120 次提交。90 个结构有终态退出，85 个回收齐，80 个可解析，72 个满足收敛，65 个满足拟议比较的模型条件。这里假定集合逐层包含。可报终态覆盖 90/100、已解析中的收敛 72/80、最终可比 65/100。若是 50 对匹配比较，只有 65 个单体合格时，完整对数可能低至 15、高至 32。须按配对 ID 交集报告。

同时给出失败聚集在哪类体系、每个合格结果的累计花费和未判定数量。容易收敛的样本往往也更容易被保留，不能把合格子集的分布无条件外推到被淘汰者。

用 `chem_compute_campaign_evidence_matrix` 将同一母结构的直接 DFT、高度扫描和 ML 预优化与后续 DFT 回执绑定。每臂的 `execution_wall_time` 同时报执行区间并集、首尾跨度和累计运行秒数，`delivery_wall_time` 从最早准备算到每个体系首个仍有效验收中的最晚时间。仍在运行的作业可凭观测时间贡献执行下界，缺少完整验收时间时交付上界为空。CPU·h 和 GPU·h 单独核对。示例的 B 臂重试后验收，从准备到交付 60 秒，执行并集 35 秒，累计 2 核时。每有效结果核时界以至少有一个有效结果为条件，计入重复结果、未决和未抽取体系；未抽取体系没有核时上界。

跨批次共用洁净基底时，在任务中使用带调度分配标识的 `allocation_share`，给出该批的实际分配比例与来源。示例把 4 核时账单的 1/4 计入本批，`allocation_reuse` 记录已计入的 1 核时和未归属本次回放的 3 核时。再用 `overhead_allocation` 在本批的 A/B/C 间分配这 1 核时。补齐缺账单或更正调度标识后重放，按同一来源校验分配比例累计不超过 1。比例只用于可加资源，公共步骤的运行秒数不能按比例解释成交付墙钟。 [Slurm 核算字段](https://slurm.schedmd.com/sacct.html)

筛选回执按同一批次、候选名册和 DFT 设置对照时，`screening_contrasts` 给出较后臂减较前臂的保守差值界。差值下界为后臂下界减前臂上界，上界为后臂上界减前臂下界。该界允许缺失依赖筛选结果，并沿用上游关于有限参考能量和有效候选数的条件。同一金属的结论限于匹配方法和硬件；用亲本等权界复核单个亲本的多个旋转是否主导名册界。 [AdsorbML](https://arxiv.org/html/2211.16486v3)

筛选策略明确淘汰的 B 或 C 候选仍计入名册。用一条 `SCREENED_OUT` 记录提供 `screening_source_ref`、`accepted=false`、`execution_skipped=true`、`dft_core_hours=0` 及实际筛选资源。这里的 `execution_skipped` 指后续 DFT。原本没有回执的候选仍为未决。若筛选失败后实际上提交了 DFT，使用作业尝试回执重放。

读 `workflow_difference_bounds` 时以 B−A 或 C−A 为准。执行并集与交付跨度均以秒为单位。示例中 B 分别比 A 少 5 秒和 10 秒。按实际用量计入共享费用后，B 比 A 少 1.75 核时。每有效结果核时差以两臂各至少交付一个有效结果为条件。在途费用上界未知时，差值只报告能辨识的一端。分摊方式改变时，比较 `allocation_modes` 的各端点。

从 ML 回填时使用原始筛选回执和独立 DFT 尝试。召回只对低能目标有定义，错淘只对有效参考有定义。候选级字段缺失时，完整同范围的池级回执可按用户给定的召回下限和错淘上限参与试验优先级判断。配对验收、结构身份和核时仍需独立回执。出现 `screening_pool_scope_unresolved` 时，按原名册补齐 DFT 对照或索取匹配该分层的筛选回执。

用 `paired.from_tasks=true` 从任务回执提取观测。`origins` 与各臂任务的 `initial_hash`、`parent_id`、金属、晶面、吸附物、DFT 设置、验收规则和环境须对应。相同母体、旋转组或初始几何不得跨金属分组。`incar_changes` 或 `lineage.recovery_report.incar_changes` 给出 `before` 和 `after`。检查 `parameter_interventions`，有 `uncontrolled_parameter_change` 时保留成本，不据此推荐。按臂看 `observations` 的样本量、未知数与均值，另核查人工时间区间及未完成尝试。

用 `efficiency.reuse` 记录需求、来源与替代结果，`source_system_id` 省略时回落到 `demand_id`。按来源和 `result_id` 核实撤回。`reuse` 保留自报值，`verified_reuse` 以合格需求为分母。未决记录看 `pending`、`bounds` 和 `reuse_source_conflicts`，不能计作已节省的计算。

```json mcp=chem_compute_campaign_evidence_matrix case=paired-delivery-allocation
{
  "paired": {
    "from_tasks": true, "closed": true, "holdout_metals": ["Cu"],
    "origins": [{"pair_id":"p","initial_hash":"geometry","parent_id":"slab","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu"}],
    "overhead_system_ids": {"shared":["clean-current"]},
    "overhead_allocation": {"shared":{"usage":{"A":1,"B":2,"C":1}}}
  },
  "tasks": [
    {"pair_id":"p","arm":"A","system_id":"a","attempt":1,"state":"COMPLETED","accepted":true,"result_id":"a-result","initial_hash":"geometry","parent_id":"slab","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"cpu-1","dft_core_hours":4,"prepared_s":10,"execution_started_s":20,"execution_stopped_s":60,"accepted_s":80},
    {"pair_id":"p","arm":"B","system_id":"b","attempt":1,"state":"FAILED","initial_hash":"geometry","parent_id":"slab","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"cpu-1","dft_core_hours":1,"prepared_s":10,"execution_started_s":15,"execution_stopped_s":25},
    {"pair_id":"p","arm":"B","system_id":"b","attempt":2,"state":"COMPLETED","accepted":true,"result_id":"b-result","initial_hash":"geometry","parent_id":"slab","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"cpu-1","dft_core_hours":1,"prepared_s":30,"execution_started_s":35,"execution_stopped_s":60,"accepted_s":70},
    {"pair_id":"p","arm":"C","system_id":"c","attempt":1,"state":"COMPLETED","accepted":true,"result_id":"c-result","initial_hash":"geometry","parent_id":"slab","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"cpu-1","dft_core_hours":3,"prepared_s":12,"execution_started_s":19,"execution_stopped_s":50,"accepted_s":65},
    {"system_id":"clean-current","attempt":1,"cost_only":true,"engine":"vasp","job_id":"77_4","remote_workdir":"/fixture/clean","allocation_share":{"fraction":0.25,"source_ref":"batch-split"},"scheduler_receipt":{"JobId":"77_4","WorkDir":"/fixture/clean","target":"lab","SLUID":"epoch","JobState":"COMPLETED","ElapsedRaw":3600,"AllocCPUS":4,"AllocTRES":"gres/gpu=2","hardware":"cpu-1"}}
  ]
}
```

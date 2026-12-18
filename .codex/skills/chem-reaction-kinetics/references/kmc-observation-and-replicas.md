---
title: 空间 kMC 的物理时间与独立重复
source_id: chem-kmc-observation-and-replicas
source_type: method_paper_plus_inferred
status: conditional
workflow: lattice_kmc
versions: chem.compute.lattice-kmc-input.v1
applicability: zh-CN, continuous-time lattice event simulation with independent trajectories
tags: zh-CN 独立重复 停留时间 有限尺寸 residence time replicas rare events
url: https://doi.org/10.1021/j100540a008
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# 空间 kMC 的物理时间与独立重复

## 观测与归一化

连续时间直接法从总事件速率得到指数等待时间。对观测窗口内每段占据状态按实际停留时长加权，再除以窗口时长和格点总数获得覆盖度。对净产物流量，累加观测窗口内事件的有符号产物计量，再除以同一时长和归一化格点数。若窗口跨过吸收时刻，之后的占据状态持续到终点。[Gillespie 直接法](https://doi.org/10.1021/j100540a008)

## 独立重复与区间

- 在相同初态和条件下使用独立随机流。把每次重复的窗口覆盖度和通量作为统计单位。逐事件或逐时点采样具有相关性。时间曲线的逐点区间对应当时的均值。
- 优先查看各重复的事件计数、零事件比例、吸收状态和窗口分段通量。若短窗口中各重复均观测到零事件，扩大观测窗口前保留区间缺失状态与已消耗的总观测时间。
- 比较不同初态、预平衡时长、观测窗口及晶格尺寸。对稳态产率的判断同时需要时段稳定性、有限尺寸检查和速率模型证据。可用 `lattice_kmc_export` 的 `replicas` 表复算每种状态及产物的均值和标准误。

当唯一事件始终可用且发生率保持恒定时，观测窗口的事件计数服从 Poisson 分布，均值和方差均为事件速率乘以窗口时长。两状态可逆扩散的平衡占据可由正逆速率比直接计算。可用这两种模型分别检查物理时钟和停留时间统计。

## 耦合有限储库

在 `chem_compute_campaign_plan_followups` 发现完整工具定义后，用 `task={"task_family":"microkinetics","schema":"lattice_kmc"}` 查看领域 schema。以主 Skill 的 `spatial_inventory` 示例为起点，在 `task.handoff` 做以下修改并按原工具调用。

- 在 `document.inventory` 添加 `"feed":{"initial_amount":0,"source":"synthetic staged feed","refill_stages":[{"end_time_s":0.5,"refill_rate_per_s":0},{"end_time_s":4,"refill_rate_per_s":2}]}`。
- 给 `adsorb` 的 `rate.reservoir_change` 添加 `"feed":-1`，保留 `"C(g)":-1`。这是合成门控样例。实际使用时需提供与表面、气相交换一致的元素和电荷计量。
- 设 `options.stop_time_s=0.5`、`options.detail="compact"`、`options.inventory_event_page={"seed":1,"limit":2}`。首段返回零事件。删除停止时间、提高 `event_budget` 并传回检查点以继续。两个储库各自满足计量后才允许吸附。

每个库存以模拟晶胞总量计，补给速率以晶胞量/s 计。消耗方向的每匹配位点组合速率乘以各有限反应物的 `(amount / amount_per_activity)^stoichiometry`，并检查各反应物数量和产物流入后的容量。未声明为有限库存的组分沿用输入速率或 MKM 的外生活度。映射开放 MKM 时，有限组分以单位活度编译基准速率，再由 kMC 施加动态活度。电位阶段可改变势垒和外生活度，有限组分的补料由 `refill_stages` 指定。同一时刻的电位和补料切换共同更新下一段。

库存无反应时按线性补料推进，达到容量后保持饱和。等待时间用总倾向的时间积分与指数随机量比较。事件发生时按该时刻的各通道倾向选择方向和位点。使用 `track_exposure` 时，报告窗口内指定规则的累积倾向。暂未达到消耗阈值的通道可在后续补料时打开。生产窗口有补料时，采样量按受驱动过程解读，稳态首末块容差比较会阻断。[时间依赖倾向的积分时钟](https://doi.org/10.1063/1.2799998)

核对 `replicas[].inventory_balance` 的初末值、累计有效补给、有符号反应交换和残差。事件页给出绝对秒数、规则方向、位点、库存前后值、所选匹配的 s⁻¹ 速率，以及各可用方向在所有匹配位点组合上的总倾向。每条库存事件还带 `cumulative_exchange`，可与当前库存减去初值和补给量逐项对账。库存事件计数只包含实际改变储库数量的事件，扩散和其他无库存交换事件仍计入 `events_total`。每副本的前 256 条库存事件用于分页，`trace_truncated` 标记后续仍有未保留事件。完整轨迹的计数和余额继续累计。用原模型、种子和 v5 检查点恢复有限库存运行。收到旧版或损坏检查点的阻断时，恢复可信原件或从相同初态重跑。

窗口摘要中的 `inventory_exchange` 按每副本给出该窗口接受的库存变更净计数及其均值。它的单位是模拟晶胞内粒子数，确定性补给仍在 `inventory_balance.integrated_feed_amount` 单独报告。把窗口净计数与副本事件页、期末累计交换相加核对，避免把补给量重复计入反应通量。

联合尺寸比较默认各晶胞共用同一份绝对库存和补给设定。检查 `finite_size.cases[].initial_inventory_amount_per_site` 后再解释尺寸差异。晶格几何与每格点装载量可能同时变化。要对比固定装载量，按目标晶格大小明确各自的库存、补料和活度换算，提交独立输入。

单规则、固定速率、无补料的可逆单位粒子交换可用 `options.inventory_audit="C(g)"` 生成下游审计输入。在原例移除分开的 `desorb`，令 `adsorb` 的 `reverse_s_inv=2`，把补料置零。使用 `replicas[].inventory_audit.trace` 替换桥接调用的 `task.snapshot_page.inventory_audit`。开放补料或耦合速率超出当前桥接审计，事件和余额仍可在 kMC 回执中核对。kmos 和 kmcos 的本机有限晶胞接口可用于固定外生活度和分段外生电位对照。提交有限库存输入会返回 `lattice_native_inventory_feedback_requires_internal_backend`。[桥接样例](cases.md#逐事件库存对账)

## kmos 和 kmcos 的分阶段对照

在 `chem_compute_campaign_plan_followups` 中复用 [Skill 的 `spatial_potential_protocol` 输入](../SKILL.md#run-and-resume-spatial-kmc-through-mcp)，设置 `handoff.options.backend` 为 `kmos` 或 `kmcos`。此例的前向吸附在首段为零，0.5 s 后重新启用。用首段返回的检查点续算至 1.5 s，可比较两个切换点的占据摘要。原生引擎构建固定的有限晶格过程目录，在每个切换时刻重设 Fortran 方向速率并核对占据、物理时间和事件计数。跨越切换的旧条件试探事件会回退占据并重新抽样。

读 `replicas[].stage_switches` 核对切换时刻、累计接受事件数和占据摘要。删除 `stop_time_s`，提交返回的 `handoff.checkpoint` 和原始模型，跨进程也会重放并核验前缀。修改条件应从新轨迹开始。对单个副本可设置 `options.native_event_page`，例如 `{"seed":1,"offset":0,"limit":16}`。响应页给出物理时间、阶段索引、方向、规则和参与格点，使用 `next_offset` 继续查看同一轨迹。只统计落在所请求的半开窗口内的已接受事件。分段、竞争首达和覆盖度用于合成小晶格数值对照，生产期跨越条件切换时应按受驱动过程解读。

在每个切换处用格点占据逐一核对原生可用过程，并核对总倾向，单位为 s⁻¹。若回读报告事件恰在切换点、漏过切换或下一事件早于检查点时钟，调用会返回阻断和对应原因。保留原始检查点和输入，使用同一后端恢复，或在同一条件下从已知初态重跑。预算截断后的 `next_offset=null` 表示已到本次可见事件末尾。要取得后续事件，先续算，再从已有事件数取页。固定条件下可用精确稳态分布比较正逆配对流。分阶段首达对照则按顺序传播每段生成矩阵，并将被追踪的首个方向转移到相应的吸收态。

## Zacros 公开案例

公开的 Pt(111) 水煤气变换教程把形成能和侧向作用放在 `energetics_input.dat`，把反应物种、格点匹配、方向和势垒参数放在 `mechanism_input.dat`。教程中的对称 CO–CO 邻居团簇在图匹配中出现两次，因此每次匹配用 `graph_multiplicity 2` 归一。Chem Compute 的显式边把每条物理配对计一次，映射时沿用每条物理配对的能量。还应核对晶格邻接、初态、温度、气相压力单位以及前因子与逆向约定。 [Zacros 从 DFT 到输入教程](https://zacros.org/resources/tutorials/10-tutorial-4-dft-energies-to-zacros-input?showall=1)

公开的 ZGB 输出演示用 `specnum_output.txt` 读取按时间记录的物种数，用 `procstat_output.txt` 核对累计过程计数。时间增量和计数增量必须来自同一段，快照间隔内的逐事件时间仍未知。Zacros 的本机适配状态以实时探测和实际许可为准。 [ZacrosResults 公开输出演示](https://www.scm.com/doc/pyzacros/components/zacrosresults.html)

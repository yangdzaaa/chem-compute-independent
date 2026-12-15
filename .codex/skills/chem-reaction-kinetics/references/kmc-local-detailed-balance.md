---
title: 空间 kMC 局域势垒与详细平衡
source_id: chem-kmc-local-detailed-balance
source_type: official_tutorial_plus_inferred
status: conditional
workflow: lattice_kmc
versions: chem.compute.lattice-kmc-input.v1
applicability: zh-CN, thermodynamic validation of paired lattice events at equilibrium
tags: zh-CN 局域 势垒 详细平衡 lateral interactions paired events detailed balance
url: https://zacros.org/resources/tutorials/10-tutorial-4-dft-energies-to-zacros-input?showall=1
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# 空间 kMC 局域势垒与详细平衡

## 局域环境中的正逆事件

为每个可逆事件确定一对微观状态 A、B，记录实际参与的格点、邻居占据和储库计量。平衡条件下，使用同一温度、活度、标准态和电位参考，得到这对状态的自由能差。开放粒子储库的交换使用包含相应储库化学势的自由能差 ΔΩ。将完整事件速率代入 `ln(k_A→B/k_B→A) = −ΔΩ/(kBT)`。计算正向速率时使用事件前的邻居状态，逆向速率使用事件后的邻居状态。若速率含活度项，在 ΔΩ 中使用对应的实际储库化学势，确保计量和标准态匹配。对于闭合微观状态循环，只有在不存在外部驱动的平衡条件下才要求对数速率比沿循环求和为零。

## 核对 Chem Compute 输入

在 `lattice_kmc_run` 的输入添加 `local_detailed_balance`，声明正逆事件 ID、当前条件下的正向 `delta_omega_ev`、邻居巨势修正、自由能来源和无量纲残差容差。检查响应中的 `max_abs_log_residual` 和 `unchecked_events`。线性邻居修正通过实际嵌入邻居数的两端和各状态计算极值，覆盖尚未采样到的局域状态。比较多个尺寸时逐个检查。[Maes, Local detailed balance](https://doi.org/10.21468/SciPostPhysLectNotes.32)

- `lateral_barrier_ev_per_neighbor` 对参与格点的邻居并集计数，排除参与格点并去重。选择一个孤立位点配对和一个共享邻居配对，手算事件匹配数和正逆速率。
- 如果同一过渡态自由能为 G‡，正逆活化自由能分别为 G‡−G_A 和 G‡−G_B。以相同且一致的前因子计算时，两者的差给出状态自由能差。独立拟合局域修正时，需要再次检查速率比。
- 先用两个状态的平衡占据或平均停留时间核对事件规则，再增加覆盖度和邻居构型。每步保留速率来源和标准态，记录用来验证的邻接、储库以及计时区间。

Chem Compute 的输入版本只实现基于邻居计数的势垒修正。Zacros 的教程提供了从 DFT 能量构建机理和相互作用的独立示例。把相应物理量映射到本程序时，应逐项核对事件对称性、能量基准和温度约定。[Zacros 机理教程](https://zacros.org/resources/tutorials/10-tutorial-4-dft-energies-to-zacros-input?showall=1)

---
title: 气相构象转动与两态动力学核验
source_id: chem-molecular-tst
source_type: method_paper_plus_inferred
status: conditional
workflow: mkm
versions: chem.compute.molecular-kinetics.v1
applicability: zh-CN, unimolecular gas-phase stationary points and one thermal model per network
tags: zh-CN 构象转动 甲酸 鞍点 模式位移 谐振 零点能 population
url: https://pmc.ncbi.nlm.nih.gov/articles/PMC9710498/
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# 气相构象转动与两态动力学核验

核对热化学证据时，按同一来源、温度和标准态检查 G = H − TS。H 与 G 用 kJ/mol 时，将 J/(mol·K) 的熵乘温度再除以 1000。分项焓中的电子能、零点能和不含零点能的热修正必须为有限数值并共用声明的单位。无法核实的条目应回查原始输出，不能用零填补。

以甲酸 H–C–O–H 的二面角为诊断坐标。HCOOH 具有两个平面构象，羟基绕 C–O 键转动可联系这两个构象。气相转动和低温基质隧穿的时间尺度不能直接套用。背景见[甲酸振动综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710498/)。

沿接近目标扭转的初始构型搜索一阶鞍点。检查所有实振动和唯一虚频的位移方向。对输出的位移向量 v，以整个分子为单位按欧氏范数归一化，在两侧分别从 R ± d v/‖v‖ 优化，保留原原子顺序。模式整体反号不会改变物理路径。比较末态二面角、刚体对齐 RMSD 和频率。两端都回到同一构象时，检查位移大小、约束、优化方法和不稳定方向。仅检查投影或向两侧优化都不能替代 IRC。参见 [ORCA 6.1 鞍点优化](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations_TS.html)。

气相单通道 A ⇌ B 以同温同压、同一电子方法和热化学模型的 G 构造正逆势垒。计算谐振零点能时只对正频率求和，不能把虚频绝对值作为另一个振动加入。在透射系数为 κ 时取 k = κ kBT/h exp(−ΔG‡/kBT)。核验 pB(t) = p∞ + [pB(0) − p∞] exp[−(kf + kr)t]，其中 p∞ = kf/(kf + kr)。同一鞍点不能在单条路径内重复计数。等价转动方向的简并度需要单独论证。更多定义见 [IUPAC 过渡态理论](https://doi.org/10.1351/goldbook.T06470)。

Chem Compute 的 PBE0/def2-SVP 例子在 298.15 K 与 1 atm 下按 trans → cis 取正向。Gaussian 与 ORCA 各自的计算势垒约为 0.55748 与 0.55709 eV。两侧各位移 0.2 Å 后重优化，分别回到两个独立极小值附近。保留程序自身的振动熵设置，尤其核对 ORCA 的准刚性转子谐振子选项。数值为模型计算结果。原始算例、适用范围与重放操作见 `repo:docs/microkinetics.md`。

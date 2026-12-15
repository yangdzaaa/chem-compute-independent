---
title: DFT 态能与 MKM 过渡态速率
source_id: chem-mkm-dft-to-rate
source_type: method_paper_plus_inferred
status: conditional
workflow: mkm
versions: chem.compute.microkinetics-input.v1
applicability: zh-CN, mean-field transition-state theory with one shared saddle and declared standard activities
tags: zh-CN 标准态 自由能 势垒 过渡态 transition state theory standard state rate control
url: https://doi.org/10.1351/goldbook.T06470
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# DFT 态能与 MKM 过渡态速率

## 自由能输入

为每条基元反应绑定结构、反应物和产物计量、电子态、计算任务和过渡态。核对过渡态连接到目标两端，保留不稳定模式或反应路径证据。由一致的电子结构方法和参考态计算自由能，明确零点、热、熵、溶剂化与标准态修正的来源和温度。将固定储库物种的标准化学势按计量计入反应自由能。若电位和 pH 已进入修正项，将它们归约到求解器的参考电位和单位活度约定后再输入，避免重复应用同一修正。[IUPAC 过渡态理论](https://doi.org/10.1351/goldbook.T06470)

## 速率与一致性检查

1. 以反应物侧标准自由能 G_R 为同一步的共同基准，给出 `forward_barrier_ev = G‡ − G_R` 和 `reaction_free_energy_ev = G_P − G_R`。由两值之差取逆向势垒。以 eV 为每基元事件的能量单位。
2. 无量纲活度和前因子采用同一标准态。用 `ln(kf/kr) = −ΔG°/(kBT)` 核对正逆标准速率系数，并检查反应网络中无净化学变化的化学计量循环。检验时把显式储库物种计入化学计量。
3. 做共享过渡态的 DRC 时固定 G_R 与 G_P，同时移动正逆势垒，再核对稳态残差和正净产物流量。比较不同扰动步长，检查局部灵敏度的收敛。[Campbell 速率控制度](https://doi.org/10.1021/acscatal.7b00115)

当前输入契约从已提供的自由能计算 TST 速率。包括熵近似、溶剂化和标准态修正在内的自由能装配仍需要带来源的计算或测量。反应态和过渡态来源可通过各步骤的 `source_ref` 追踪。

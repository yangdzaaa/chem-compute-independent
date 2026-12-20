---
name: chem-electrocatalysis
description: Use for electrocatalysis, electrode potentials, adsorption energies, CHE, CO2RR, NO3RR, HER/OER/ORR, activity or selectivity comparisons in Chem Compute. 电催化建模与实验比较。
---

# 电催化证据核对

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-electrocatalysis`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

先按问题查[判断与复算](references/decisions.md)。EC01–09 选参照、计量与自由能模型，EC10–16 核对电位、传质和选择性，EC17–22 处理归一化、机理及稳定性。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

1. 经[知识检索](../chem-knowledge/SKILL.md)找同体系、同晶面、同覆盖度的资料。用 `kind=reaction` 和 `related` 查反应及其结构。先确认电解质、pH、温度、电位标尺、参考电极、表面组成和溶剂模型。支持不足的条件写为未知。
2. 从反应式重建计量。ΔE 按产物总能减反应物总能计算。逐一检查原子差、电荷、空位、模型中的实际吸附物数及各能量的计算设置。对多吸附物晶胞核实按整个晶胞、每个吸附物或逐步加料报告。读 `review:R01` 和 `review:R02`。
3. 按 `review:R19`、`review:R20` 区分热力学电位修正和显式控势。说明质子和电子计数、零点能、熵和溶剂项的来源，逐项避免重复。NEB 图像最大值只提供离散路径信息。活化能、反应自由能和限制电位需要各自证据。
4. 查 `review:R03`、`review:R06`、`review:R24`。实验比较注明电流符号、面积或位点归一、电阻补偿、传质、产物定量窗口、对照与重复。电荷不闭合时报告缺口。用 `kind=curve` 检查原始列名和重复标签。
5. 交付包含来源的条件对照表、能量拆分和不可比项。动力学推论转至[反应动力学](../chem-reaction-kinetics/SKILL.md)。

## 参考态与振动修正

固定电荷 CHE 比较先确认基准态与目标态各自的电位标尺。以消耗为正时，每个反应的电位项为 `n_e ΔU_SHE`，pH 项为 `n_H kT ln(10) ΔpH`，单位为 eV。两个端点分别换算 `U_SHE = U_RHE − kT ln(10) pH/e`。理想模型中，固定 RHE 电位且电子与质子等量时，两项的 pH 依赖相消。界面的充电、吸附和溶剂响应会改变这一关系，参见 [Groß 对两种电位标尺的讨论](https://hiu-batteries.de/publications/reversible-vs-standard-hydrogen-electrode-scale-in-interfacial-electrochemistry-from-a-theoreticians-atomistic-point-of-view/)。

下例用两个基准能相同的教学态检查标尺与取值范围。换成实际目录后通过 `chem_compute_call_tool` 运行。在 0 V、pH 为 0、7 和 14 时均应并列，0.2 V 上界应保留。这里的零容差用于验证代数关系。实际比较按计算误差设定容差。

```json mcp=vasp_task_family_check case=che_rhe_closed_bounds
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/project/04_分析","task_family":"slab","surface_phase_diagram":{"baseline":{"reference_ref":"H2-300K","surface_ref":"model-surface","method_ref":"fixed-charge-PBE","solvent_ref":"vacuum","temperature_k":300,"potential_v":0,"ph":7,"potential_scale":"RHE"},"potential_scale":"RHE","potential_bounds_v":[-1,0.2],"ph_bounds":[0,14],"tie_tolerance_ev_per_angstrom2":0,"phases":[{"id":"clean","source_ref":"example-clean","electrons_consumed":0,"protons_consumed":0,"reference_ref":"H2-300K","surface_ref":"model-surface","method_ref":"fixed-charge-PBE","solvent_ref":"vacuum","temperature_k":300,"energy_model":"fixed_charge_che","exposed_area_angstrom2":10,"reference_surface_free_energy_ev":0},{"id":"H*","source_ref":"example-H","electrons_consumed":1,"protons_consumed":1,"reference_ref":"H2-300K","surface_ref":"model-surface","method_ref":"fixed-charge-PBE","solvent_ref":"vacuum","temperature_k":300,"energy_model":"fixed_charge_che","exposed_area_angstrom2":10,"reference_surface_free_energy_ev":0}],"conditions":[{"potential_v":0.2,"ph":7},{"potential_v":0,"ph":0},{"potential_v":0,"ph":7},{"potential_v":0,"ph":14}]}}}
```

将 `vasp_parse_phonon` 的 `harmonic_thermochemistry.correction_term` 绑定到对应状态，检查几何、虚频、有效模式数和温度。修正已包含零点能。用 `vasp_electrochemistry_source_context` 确认来源，结合收敛和结构复核后以 `vasp_electrochemistry_bind_state` 绑定回收文件。用 `vasp_electrochemistry_derive_label` 生成反应标签时，勿在反应项重复加入同一状态的振动谱。独立溶剂修正可按来源叠加。导入 `ml_data_freeze_dataset` 时若出现 `harmonic_source_double_count_across_state_and_edge` 或温度不一致，回到原始谱和反应定义重新生成标签，并核对新快照的来源哈希。

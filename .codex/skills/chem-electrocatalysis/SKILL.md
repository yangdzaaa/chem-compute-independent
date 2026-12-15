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

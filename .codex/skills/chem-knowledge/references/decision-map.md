# 按研究任务查找判断与复算

行首链接打开相应 Skill 的专题，按该行的字母和两位题号查找。例如 VB 行的 01 对应 VB01。多种用途可以共用一道题。各题中的实际记录、推演示例与适用条件需分别读取。题号属于本版，引用科研证据时同时给出原始记录号。

## 参数选择

先定目标量和允许误差，再选方法、参数和独立收敛对照。用 VB01 比较位点，GQ16 处理激发态，MD17 布置自由能窗口。

- [EC 电催化](../../chem-electrocatalysis/references/decisions.md)　05 07 10 15 16 19
- [KIN 反应动力学](../../chem-reaction-kinetics/references/decisions.md)　03 07 08 10 14 15 19 23 24
- [MOD 科学建模](../../chem-scientific-modeling/references/decisions.md)　04 05 06 08 12 18 19 22 23 26 28 32
- [VB VASP 选参与原理](../../vasp-calculation-brain/references/decisions.md)　01 02 03 04 05 06 07 08 09 11 13 14 16 17 18 19
- [VR 周期计算与诊断](../../chem-vasp-real-compute-runbook/references/decisions.md)　02 03 04 06 10 11 14 15 16 17
- [GQ Gaussian](../../chem-gaussian-real-compute-runbook/references/decisions.md)　01 02 03 04 06 07 08 10 13 15 16
- [OR ORCA](../../chem-orca/references/decisions.md)　01 02 03 04 05 08 10 12 13 14 15
- [MD 分子动力学](../../chem-md-real-compute-runbook/references/decisions.md)　01 02 03 04 05 06 09 11 13 14 16 17 18 19 21 22
- [ML 机器学习](../../chem-ml-real-compute-runbook/references/decisions.md)　03 05 07 08 09 12 14 15 16 17 19 20 22 23
- [AN 科学分析](../../chem-scientific-analysis/references/decisions.md)　05 06 07 09 11 14 15 16 17
- [VIS 科学可视化](../../chem-scientific-visualization/references/decisions.md)　03 04 06 08 09 10 11 12 13 15
- [JOB 任务与恢复](../../chem-real-compute-orchestration/references/decisions.md)　02 05 06 08 09 10
- [REV 证据审阅](../../chem-scientific-review/references/decisions.md)　01 10 13 14 17
- [LIB 检索与溯源](decisions.md)　01 05

## 物理化学原理

沿能量定义、守恒关系和统计假设推导。EC04 给出电势项的符号，KIN08 讨论速率与 pH，MD15 说明扩散和迁移的区别。

- [EC 电催化](../../chem-electrocatalysis/references/decisions.md)　04 05 06 08 09 14 15 19 20 21
- [KIN 反应动力学](../../chem-reaction-kinetics/references/decisions.md)　02 03 07 08 09 11 12 13 15 17 18 19 20 22
- [MOD 科学建模](../../chem-scientific-modeling/references/decisions.md)　03 05 07 09 10 14 17 19 20 21 22 26 27 30 31
- [VB VASP 选参与原理](../../vasp-calculation-brain/references/decisions.md)　02 03 04 06 07 08 09 11 12 13 14 15 16 19
- [VR 周期计算与诊断](../../chem-vasp-real-compute-runbook/references/decisions.md)　02 03 06 07 08 09 10 13 14 16
- [GQ Gaussian](../../chem-gaussian-real-compute-runbook/references/decisions.md)　02 03 08 09 10 11 12 13 14 15 16
- [OR ORCA](../../chem-orca/references/decisions.md)　05 07 08 10 11 12 13 14 15 16 17
- [MD 分子动力学](../../chem-md-real-compute-runbook/references/decisions.md)　01 02 03 04 05 07 09 11 12 13 14 15 16 17 18 20 21 22
- [ML 机器学习](../../chem-ml-real-compute-runbook/references/decisions.md)　03 11 12 15
- [AN 科学分析](../../chem-scientific-analysis/references/decisions.md)　01 03 04 05 06 07 08 09 10 11 12 13 17
- [VIS 科学可视化](../../chem-scientific-visualization/references/decisions.md)　03 04 05 06 07 08 09 11 12 13 14
- [JOB 任务与恢复](../../chem-real-compute-orchestration/references/decisions.md)　09 10
- [REV 证据审阅](../../chem-scientific-review/references/decisions.md)　04 05 06 07 11 13 14 16
- [LIB 检索与溯源](decisions.md)　07 08 09 10 11 12

## 计算经验

选择最小且能区别两种解释的对照。JOB07 处理截断回收，ML13 比较三种力误差，VIS02 说明为何保留同电位不同扫描支路。

- [EC 电催化](../../chem-electrocatalysis/references/decisions.md)　01 08 10 11 16 17 18 22
- [KIN 反应动力学](../../chem-reaction-kinetics/references/decisions.md)　04 06 10 11 12 14 16 19 22 23 24
- [MOD 科学建模](../../chem-scientific-modeling/references/decisions.md)　04 06 09 10 11 13 14 15 16 18 23 25 26 27 28 29 30 31 32
- [VB VASP 选参与原理](../../vasp-calculation-brain/references/decisions.md)　01 03 04 05 06 09 10 11 13 15 17 18 19
- [VR 周期计算与诊断](../../chem-vasp-real-compute-runbook/references/decisions.md)　01 04 05 06 07 08 10 11 12 14 15 16 17
- [GQ Gaussian](../../chem-gaussian-real-compute-runbook/references/decisions.md)　04 05 06 07 08 09 11 13 14 16 17
- [OR ORCA](../../chem-orca/references/decisions.md)　01 03 06 07 08 09 11 13 15 16 17
- [MD 分子动力学](../../chem-md-real-compute-runbook/references/decisions.md)　05 06 07 08 09 10 11 12 13 14 16 17 18 19 20 21 22
- [ML 机器学习](../../chem-ml-real-compute-runbook/references/decisions.md)　02 04 05 06 07 08 09 10 13 14 16 17 18 19 20 21 22 23 24 25
- [AN 科学分析](../../chem-scientific-analysis/references/decisions.md)　01 03 05 06 07 10 13 14 15 16
- [VIS 科学可视化](../../chem-scientific-visualization/references/decisions.md)　01 02 03 04 06 07 09 10 11 12 13 14 15 16 18
- [JOB 任务与恢复](../../chem-real-compute-orchestration/references/decisions.md)　01 02 04 05 06 07 08 10 11 12 13
- [REV 证据审阅](../../chem-scientific-review/references/decisions.md)　01 02 03 04 06 07 08 09 10 11 12 14 15 17
- [LIB 检索与溯源](decisions.md)　01 02 03 04 05 06 07 08 10 13 14 15 16 17

## 错误诊断

先定位首次不一致的输入或输出，隔离受影响的量。VR03 可排除假收敛，OR09 检查振动数据，REV09 处理表格错列嫌疑。

- [EC 电催化](../../chem-electrocatalysis/references/decisions.md)　02 03 11 12 13 14 17 18 20 22
- [KIN 反应动力学](../../chem-reaction-kinetics/references/decisions.md)　04 05 06 09 10 13 14 18 21 23
- [MOD 科学建模](../../chem-scientific-modeling/references/decisions.md)　03 06 07 10 11 13 15 16 19 20 24 25 27 28 29 30 31 32
- [VB VASP 选参与原理](../../vasp-calculation-brain/references/decisions.md)　02 04 06 08 10 11 12 13 16 17
- [VR 周期计算与诊断](../../chem-vasp-real-compute-runbook/references/decisions.md)　01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17
- [GQ Gaussian](../../chem-gaussian-real-compute-runbook/references/decisions.md)　01 02 03 04 05 06 07 09 11 14 16 17
- [OR ORCA](../../chem-orca/references/decisions.md)　01 02 03 04 06 07 09 10 11 15 17
- [MD 分子动力学](../../chem-md-real-compute-runbook/references/decisions.md)　01 02 04 05 06 07 08 10 11 14 15 16 17 18 19 20 21 22
- [ML 机器学习](../../chem-ml-real-compute-runbook/references/decisions.md)　01 02 04 06 10 11 12 13 14 15 16 18 19 20 21 22 23 24 25
- [AN 科学分析](../../chem-scientific-analysis/references/decisions.md)　02 03 04 05 06 08 09 10 11 12 13 15 16 17
- [VIS 科学可视化](../../chem-scientific-visualization/references/decisions.md)　01 02 04 05 06 07 08 10 13 15 16 17 18
- [JOB 任务与恢复](../../chem-real-compute-orchestration/references/decisions.md)　01 03 04 05 07 08 09 10 11 12
- [REV 证据审阅](../../chem-scientific-review/references/decisions.md)　02 03 04 05 08 09 10 12 13 15 16 17
- [LIB 检索与溯源](decisions.md)　02 03 05 06 08 09 10 12 13 14 15 16 17

## 建模规则

保留化学身份、自旋、原子映射、周期边界、计量和参照。MOD10 检查斜晶胞最近邻，MOD19 处理单面吸附，LIB11 比较不同覆盖度。

- [EC 电催化](../../chem-electrocatalysis/references/decisions.md)　01 02 03 04 06 07 08 09
- [KIN 反应动力学](../../chem-reaction-kinetics/references/decisions.md)　01 02 03 07 08 09 15 16 17 18 20 21 24
- [MOD 科学建模](../../chem-scientific-modeling/references/decisions.md)　01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
- [VB VASP 选参与原理](../../vasp-calculation-brain/references/decisions.md)　01 02 06 07 09 10 11 12 14 15 18 19
- [VR 周期计算与诊断](../../chem-vasp-real-compute-runbook/references/decisions.md)　03 07 08 09 10 13
- [GQ Gaussian](../../chem-gaussian-real-compute-runbook/references/decisions.md)　01 02 03 07 08 10 12 13 14 15 17
- [OR ORCA](../../chem-orca/references/decisions.md)　02 05 10 11 12 13 14 15
- [MD 分子动力学](../../chem-md-real-compute-runbook/references/decisions.md)　01 02 03 04 07 10 12 14 15 16 17 19 20 21 22
- [ML 机器学习](../../chem-ml-real-compute-runbook/references/decisions.md)　01 02 03 04 05 06 07 09 11 12 15 16 17 19 20 24 25
- [AN 科学分析](../../chem-scientific-analysis/references/decisions.md)　06 07 08 09 11 13 17
- [VIS 科学可视化](../../chem-scientific-visualization/references/decisions.md)　08 09 11 12 13 14 18
- [JOB 任务与恢复](../../chem-real-compute-orchestration/references/decisions.md)　08 09 10 12
- [REV 证据审阅](../../chem-scientific-review/references/decisions.md)　05 08 11 13 14 16
- [LIB 检索与溯源](decisions.md)　07 08 09 10 11 12

## 典型案例

先核实材料与计算设置，再迁移处理方法。可从 VB10 的 Ni 表面、KIN21 的 41 步机理、AN02 的银电极曲线和 REV03 的更正争议开始。

- [EC 电催化](../../chem-electrocatalysis/references/decisions.md)　01 02 03 13 17 18
- [KIN 反应动力学](../../chem-reaction-kinetics/references/decisions.md)　05 06 16 21
- [MOD 科学建模](../../chem-scientific-modeling/references/decisions.md)　01 13 14 15 16 27 28 30 31 32
- [VB VASP 选参与原理](../../vasp-calculation-brain/references/decisions.md)　10 15 18 19
- [VR 周期计算与诊断](../../chem-vasp-real-compute-runbook/references/decisions.md)　01 03 04 05 07 12 13 14 15 17
- [GQ Gaussian](../../chem-gaussian-real-compute-runbook/references/decisions.md)　01 07 09 11 15
- [OR ORCA](../../chem-orca/references/decisions.md)　06 07 09 11 15 16 17
- [MD 分子动力学](../../chem-md-real-compute-runbook/references/decisions.md)　08 11 18 19 20 21 22
- [ML 机器学习](../../chem-ml-real-compute-runbook/references/decisions.md)　01 04 13 18 19 20 21 22 23 24 25
- [AN 科学分析](../../chem-scientific-analysis/references/decisions.md)　01 02 03 04 06 10 11 13 15 16
- [VIS 科学可视化](../../chem-scientific-visualization/references/decisions.md)　01 02 05 14 16 17 18
- [JOB 任务与恢复](../../chem-real-compute-orchestration/references/decisions.md)　07 09 10 11
- [REV 证据审阅](../../chem-scientific-review/references/decisions.md)　01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17
- [LIB 检索与溯源](decisions.md)　02 05 06 07 08 09 10 11 12 13 14 15 17

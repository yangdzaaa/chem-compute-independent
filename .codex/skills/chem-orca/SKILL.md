---
name: chem-orca
description: Use for ORCA-specific molecular input review, geometry optimization, SCF or frequency diagnostics, thermochemistry, TDDFT, NMR and output checks. ORCA 量子化学计算准备与结果复核。
---

# ORCA 计算核对

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-orca`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

先按问题查[判断与复算](references/decisions.md)。OR01–05 排查启动、基组、SCF 和磁态，OR06–10 复核几何和振动，OR11–17 处理自由能、相关方法、多参考和光谱。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

按[知识检索](../chem-knowledge/SKILL.md)查看 `source=Q01` 的手册版本，并用 `action=cases` 和 `query=ORCA` 查解析样例。实际运算按[执行流程](../chem-real-compute-orchestration/SKILL.md)发现当前支持的操作。文件样例不能证明后端已部署。

1. 匹配版本、任务类型、结构来源、总电荷、多重度和电子数。核实方法、基组及辅助基组、重元素处理、色散、溶剂、内存和并行设置。
2. 逐步骤读取正常终止、SCF、最终几何及优化判据。遇到异常保留首个诊断和末个可信步骤，核实重启文件确实属于目标体系。
3. 先读 `frequency_failures` 和 `case_diagnostic`。数值频率位移输入读取失败、Hessian 不完整时，记录错误行并停止驻点、振动光谱和热化学判断。按 `review:R12` 核对虚频模式和预期反应坐标。按 `review:R14` 说明自由能的温度、压力或浓度与标准态。检查静态能和频率是否基于兼容几何。
4. 激发态按 `review:R13` 区分跃迁与连续谱，记录根编号、能量、强度与展宽。核磁按 `review:R34` 核实参考物、方法、屏蔽单位及近似。
5. 按任务分列计算状态、已解析观察量、质量限制和下一项最有信息量的检查。

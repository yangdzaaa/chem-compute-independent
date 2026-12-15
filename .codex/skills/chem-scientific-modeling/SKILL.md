---
name: chem-scientific-modeling
description: Build and edit molecules, crystals, surfaces, adsorption structures and constraints using Chem Compute shared scientific objects.
---

# Scientific structure modeling

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-scientific-modeling`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

Use the program's shared structure operations and engine adapters; discover their current schemas. Reuse ASE, pymatgen, RDKit or other mature installed libraries through the shared services. Importing or embedding another full application's native UI is not a modeling capability.

Preserve atom IDs, species order, units, periodicity, cell and Cartesian/fractional conventions. Explicitly model molecular charge/spin, crystal symmetry, surface termination, stoichiometry, vacuum, adsorption site/orientation/coverage and fixed degrees of freedom. Replication or fragment extraction must map parent atoms and constraints one to one. Minimum-image separation and bond connectivity checks must use the cell, not raw Cartesian differences.

In a native structure document, select two, three, or four coordinate-table rows and open geometry measurement. Row order defines the distance, angle, or dihedral atom sequence. Periodic measurements default to the minimum image. Clear that option to measure the displayed Cartesian coordinates.

For optimization-derived children use the accepted parent's actual structure and transformation identity. A placeholder geometry or scheduler dependency is not scientific parent acceptance. Separate structural validity, method accuracy, numerical convergence and chemical identity. Use versioned edits, undo/save and shared task/data operations; never overwrite unrelated structures or silently relax a user's constraint.

## Local scientific references

先按问题查[判断与复算](references/decisions.md)。MOD01–07 选分子状态、构象和电荷，MOD08–16 建晶胞、表面与路径，MOD17–24 检验界面、磁序、溶剂和边界条件。MOD25–32 查 XYZ、轨迹取帧、POSCAR 速度排序、CIF 占据与网格错位。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

经[知识检索](../chem-knowledge/SKILL.md)用 `kind=structure` 查原始结构，按 `related` 核对配套反应。优先复用项目结构操作和 ASE、pymatgen 或 RDKit。执行前核对共享业务服务的当前输入规范，保留父结构与变换记录。

- 分子核对键级、手性、质子化、总电荷和自旋多重度。读 `review:R31`，保存构象生成参数、随机种子、去重标准和筛选理由。
- 晶体记录元素顺序、占位、晶胞、长度单位、坐标系和周期边界。转换时保留原子 ID 映射。对比最小镜像距离并检查约束复制。
- 表面说明 Miller 指数、终止层、层数、真空、对称性、偶极和固定原子。读 `review:R25`，添加吸附物后重新量取真空和镜像间距。列出候选位点、朝向和覆盖度。
- 由优化结果派生结构时核实最终坐标与收敛记录。占位原子或缺失晶胞阻止对应的几何推断。输出结构来源、差异、几何检查与仍需验证的收敛参数。

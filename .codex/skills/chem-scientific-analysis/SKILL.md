---
name: chem-scientific-analysis
description: Analyze Chem Compute source-bound electronic structure, charges, bonding, trajectories, wavefunctions and cross-task scientific comparisons.
---

# Source-bound scientific analysis

自由能交接使用同一方法和温度下的三个带符号 eV 分量。下面的演示按 1/2 H₂ 平衡 H，结果应为 −0.08 eV。替换为实算来源后再用于研究。参考项的能量已含符号，不能按计量系数再次加权。显式传入的行内参考系数应与顶层一致。

```json mcp=chem_compute_project_free_energy case=signed_components
{"method_profile":"example-v1","temperature_k":300,"reference_stoichiometry":{"H*":{"H2":-0.5}},"states":[{"state_id":"H*","unit":"eV","temperature_k":300,"method_profile":"example-v1","delta_static_ev":-0.12,"delta_frequency_ev":0.03,"delta_reference_ev":0.01,"net_formula":"H","evidence":["example-static","example-frequency","example-H2"]}]}
```

核对 `state_checks`。省略轨迹时结构身份为 `not_evaluated`，不得用此示例推断过渡态或动力学。轨迹的初末键表使用相同原子编号和无向原子对。确证无键可传空列表，缺测不能填空列表。键表不完整或与端点诊断冲突时，回到原始轨迹核实再交接。

向封闭单中心异构化求解器传递完整结果，保留每一行的 `trajectory` 和元素参考。重读时会复核实际键表和元素守恒，只有旧的 `state_checks` 摘要无法复算。

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-scientific-analysis`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

Discover available analysis operations through the current MCP schema. Bind source task, artifact hashes, geometry, method, atom IDs and units. A user-selected companion file alone does not prove same-run identity.

For grouped regression, bind the CSV hash, ordered features, group definition, units and split. Audit test coverage by group and range. Reconstruct SHAP predictions from the training background mean and signed contributions in target units. Keep predictive attribution separate from physical causality and model selection. See [the ML runbook](../chem-ml-real-compute-runbook/SKILL.md) for reproducible checks.

For Bader distinguish basin electrons, reference valence, net charge = reference minus basin, electron gain = basin minus reference, and vacuum electrons. Group sums need explicit unique known atom IDs; overlapping user selections are not an assumed partition. Keep integral tolerances and missing references visible. See the periodic runbook for reference and three-density method checks.

For DOS/bands retain Fermi/reference alignment, projections, spin channels, occupations, normalization, energy window and k-path. For COHP/ICOHP retain sign convention, spin, periodic image translations, actual bond endpoints/lengths, atom identity and LOBSTER projection quality. Cross-task comparison requires compatible references and methods, not just identical labels.

For ELF, Hirshfeld, orbitals, wavefunctions, vibrations, NEB and phonons discover the actual parser/backend. Keep technical parsing separate from physical interpretation. Scientific field quantitative analysis uses the complete grid; render-only downsampling cannot become an integral. Reuse the same scientific objects for tables, plots, 3D views and exports.

VASP scalar fields declare periodic grid axes. Slice and profile sampling interpolates across the last-to-first node along those affine lattice axes. A nonperiodic or unknown axis retains outside-domain values as missing. An overlaid crystal cannot establish the boundary conditions of an external CUBE.

For task-bound VASP three-density differences, `charge_difference` streams all total-density voxels and checks individual NELECT plus the combined residual. Set `field_output_path` to a new CHGDIFF-named file to publish the full reusable field, including declared derivation in its VASP comment and returned source hashes. `output_path` still saves the analysis JSON. For full CHGCAR/CHGDIFF analysis use `full_resolution=true` with `planar_average`, `integrate`, `slice` or `profile`; the shared service verifies source identity and uses a reusable NumPy memory-mapped cache. `charge_field_export` writes a full-resolution CUBE in e/bohr^3 using ASE. Read `repo:docs/charge-difference-fields.md` for examples, precision, size limits and evidence boundaries. Exported CUBE and display meshes do not establish a new self-consistent calculation or mechanism qualification.

Use `field_cache` to inspect a project's rebuildable field cache. Supply `parameters.max_bytes` to trim derived arrays and previews by modification time. Source fields and collected task artifacts remain available for rebuilding.

## Local scientific references

先按问题查[判断与复算](references/decisions.md)。AN01–06 核对电化学信号与归一化，AN07–13 复核电荷、成键和路径，AN14–17 处理统计、表格冲突与声子稳定性。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

先绑定任务、输入和输出哈希、结构、原子编号、解析器版本及单位。按[知识检索](../chem-knowledge/SKILL.md)查方法和案例。发现同名文件时核对实际计算身份。

- 电子结构对比从 `review:R27` 开始。注明能量零点、占据、自旋、展宽、投影和归一。成键分析注明原子对、周期镜像、键长、符号约定和投影质量。
- 电荷分析区分盆积分电子数、价电子参照和净电荷。差分密度确认同晶胞、网格、原子位置与参考组分，核实积分守恒及残差。定量分析保留完整网格。
- 分子能量和光谱查 `review:R28`、`review:R13`。对应到实际几何和计算步骤，保留原始单位、转换、谱线强度及缺失值。
- 轨迹查 `review:R09`、`review:R11`、`review:R29`。按目标量处理跨周期、漂移、平衡段、窗口和相关性。

输出原始量、转换、误差、可支持的解释与替代解释。需要画图时交给[科学可视化](../chem-scientific-visualization/SKILL.md)。

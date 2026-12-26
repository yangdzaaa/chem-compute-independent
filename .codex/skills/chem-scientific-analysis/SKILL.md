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

### 从场文件与光谱到可编辑图稿

以下调用在 visualization 域执行。替换项目根目录和输入文件。先核对 `source_sha256`、物理分量、单位、`dimensions` 与 `source_dimensions`。VASP 网格按 `grid_pbc` 声明的晶格方向跨末节点至首节点插值，周期为 N 个步长。无周期声明的 CUBE 越界返回 null，叠加结构的 pbc 不改变场边界。坐标和距离用 Å。仅在有依据时用 `scalar_unit` 声明未提供的单位，已知单位冲突需先转换数据。显示抽样的结果标记 `display_only`，定量操作先取全网格。

```json mcp=visualization_molecular_analysis case=periodic_profile
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"profile","field_path":"LOCPOT","plot_path":"potential.plot.json","parameters":{"start":[0,0,0],"end":[2,0,0],"samples":5}}}
```

剖面可选 `plot_path`，得到的距离曲线保留缺失点与场分量。检查 `result.plot` 后按可视化 Skill 导出。合并标量场需要相同的明确单位、原点、步矢、维数与场边界。核对 `derivation.sources` 中的原文件、分量和数值摘要。积分是网格节点体积求和，区域按 Å 坐标包含边界节点。下例使用项目非正交 CUBE 教学夹具的任意单位。实算时按原场替换单位、原点和两个独立的笛卡尔向量。将完整的 `result` 作为同一工具 `slice_export` 的 `document`，指定 `output_stem`，保留等高线与域外留白。

```json mcp=visualization_molecular_analysis case=cube_plane
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"slice","field_path":"nonorthogonal_origin.cube","scalar_unit":"arbitrary","parameters":{"origin":[1.2,-2.3,0.4],"u":[3.2,0.8,0],"v":[0.2,1.4,0.2],"shape":[25,19],"contours":[-0.5,0.5]}}}
```

已有 Gaussian 和 ORCA 输出时，可用一次 `spectra_batch` 同时取精简回执、保存完整谱图。示例采用 16 cm⁻¹ 高斯展宽，必须按实际输出设置方法与基组。每个来源可用 `expected_sha256` 固定文件版本，用 `segment_index` 选择计算段。检查每行的 `status`、`omitted`、`parameters`、`analysis_id` 与 `processing_id`。可用行对应图中的同序数据集，原始离散强度与展宽密度各有单位。批次的比较结果及加权谱不参与该叠图。归一后的峰高不代表绝对强度。

```json mcp=visualization_molecular_analysis case=ir_overlay
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","plot_path":"ir.plot.json","parameters":{"detail":"compact","sources":[{"engine":"gaussian","path":"input.log","kind":"ir","method":"RHF","basis":"STO-3G","fwhm":16},{"engine":"orca","path":"water.out","kind":"ir","method":"HF","basis":"STO-3G","fwhm":16}]}}}
```

检查 `result.plot.status`，同时指定分析文件 `output_path` 时检查顶层 `plot.status`，两种文件需分开命名。任一行不可用、谱种或坐标单位不匹配时，保留逐行结果，图稿返回 blocked。若原图版本冲突，载入核对后用 `plot_base_sha256` 指定当前版本。文件超限时按需要减少采样点或拆分来源。保存成功后把 `plot.path` 和 `figure_identity` 交给[科学可视化](../chem-scientific-visualization/SKILL.md)。

图稿中 `source.spectrum_parameters` 记录处理条件，`stick_id_field` 区分模式、激发态、原子和数组索引。若 `from_task` 缺少完整数组，使用 `import` 读取同一输出，核对文件摘要和计算段后再运行 `ir` 等分析。数组索引 `index` 从 0 起，不能当作引擎打印的模式编号。

UV–Vis 横轴换成 nm 时展宽仍以 eV 定义。每 nm 的密度需换算雅可比，不能与只改变横轴的曲线混画，即使都已归一化。NMR 先核对元素与参照物，EPR 核对微波频率与方向。方法、结构、电子态和实际参照值需另行核对。映射等值面还要核对 `mapping_source`，任一场经抽样时仅供显示。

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

---
name: chem-scientific-analysis
description: Analyze Chem Compute source-bound electronic structure, charges, bonding, trajectories, wavefunctions and cross-task scientific comparisons. 从已有输出定量分析电荷、成键、轨迹与波函数。要提取或比较数值，不只是画图。
---

# Source-bound scientific analysis

Multiwfn 的原生执行和缓存校验需要同一份配置。核对服务进程的 `CHEM_COMPUTE_MULTIWFN_EXECUTABLE`，优先使用程序同目录的 `settings.ini`，缺少时从 `Multiwfnpath` 指定的目录读取。遇到 `interaction-settings` 或 `orca-threshold`，先确认实际配置中有唯一有效的 `RDG_maxrho` 或 `ORCAloadcoeff`，再重试受影响的分析。不要补猜阈值或重提交上游计算。

Phonopy 返回 `ambiguous_frequency_source` 时，从 `candidates` 核实采样来源后指定 `frequency_file`。
遇到 `missing_frequencies` 或 `invalid_frequencies`，先查摘要中的 `path`、`source_sha256`、
`frequency_count` 和 `invalid_records`。虚频数缺测时无法判断振动稳定性。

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

### 项目来源与电荷核验

#### 核对多碎片能量

下面用三个 He 原子的合成数值演示分组和缺项。在实际项目中替换所有来源、几何、电子态、方法和能量。工作台“高级分析与出图”选“多碎片相互作用与结合能”，选择同一引擎，将 `parameters` 的内容填入“分析参数”。本例无需原始路径，留空“保存到”直接查看。

```json mcp=visualization_molecular_analysis case=three_frozen_fragments
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"fragment_energies","engine":"orca","parameters":{"complex_energy_kind":"uncorrected_electronic","complex":{"source":"cluster","energy":-8.401,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":1,"atom_indices":[0,1,2],"atomnos":[2,2,2],"xyz_angstrom":[[0,0,0],[3,0,0],[6,0,0]]},"fragments":[{"label":"A","frozen":{"source":"A","energy":-2.8,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":1,"atom_indices":[0],"atomnos":[2],"xyz_angstrom":[[0,0,0]]}},{"label":"B","frozen":{"source":"B","energy":-2.8,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":1,"atom_indices":[1],"atomnos":[2],"xyz_angstrom":[[3,0,0]]}},{"label":"C","frozen":{"source":"C","energy":-2.8,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":1,"atom_indices":[2],"atomnos":[2],"xyz_angstrom":[[6,0,0]]}}]}}}
```

原子索引从 0 开始，各 `frozen` 必须无重叠地覆盖复合物，并保持对应坐标。本例只有未校正的相互作用能，约 −0.001 Eh。需要 CP 校正时，每个碎片都要提供含其余原子基组的 `ghost`，或核对 Gaussian CP 输出。求形变能和结合能需逐个补同电子态的 `relaxed` 优化结果。部分缺失时先核查原始文件，不能将缺项补零。ORCA 输出仅核对复合物单点，碎片数据仍须自行核对。参见 [ORCA 碎片参照](../chem-orca/SKILL.md)。

#### 核对弛豫受力

将项目路径和 `traj` 替换为本次任务及同一计算的本地输出目录，保留原始 POSCAR、INCAR 和 OUTCAR。以下调用登记本地解析结果，不提交计算。

```json mcp=chem_compute_project_analyze case=relax_force_review
{"project_root":"/path/to/project","task_id":"traj","engine":"vasp","backend":"local","analysis_kind":"output","vasp_output_dir":"traj","task_family":"relax","execute":true}
```

将已解析轨迹与同一作业、目录的后台采样分开读。核实最近完整力块、采样时间、活动方向最大力与原子编号，再比较适用的力阈值（eV/Å）。倍数用活动力除以正阈值。末步截断时只能回看此前的完整块。旧采样或刷新失败后，先重新获取快照。约束失效时保留含固定原子的原始力，活动力未知，核对同一作业的 POSCAR 再解析。力低于阈值仍要独立核对电子与离子收敛及末态。

#### 先核对弛豫末态

在工作台按同一计算与分析记录比较 `endpoint_review`。它反映已登记文件的评估，未实时重读目录。独立目录的“文件快照”未绑定回收记录。将结构复用、数值收敛与原物种指标分开判读。评估力阈值可能严于运行时的 EDIFFG，核对两个阈值各自对应的来源。若显示证据不匹配，刷新后核对任务版本、POSCAR、CONTCAR 和 OUTCAR 的摘要再评估。迁氢或脱附候选仍需用轨迹和位点映射确认。

以下为 Cu、Cu、O、H 顺序的受控示例，按实际项目替换目录、任务、方法、原子行号和距离范围。使用计算时的 POSCAR、同一作业的 CONTCAR 和 OUTCAR。示例的 2.3 Å 只用于这个几何测试。多原子吸附物按一个连通片段声明内部键或氢归属，未选中的行均视为基底。表面接触默认按晶胞前两个方向的最小镜像和全部接触对比较。若已核实表面周期方向，在 `scientific_spec.periodic_boundary_flags` 按 a、b、c 写三个布尔值且恰有两项为真，例如真空沿 a 时传 `[false,true,true]`；此时接触、键、氢归属与对齐都不跨真空取像。体相体系不要套用该表面规则。

```json mcp=chem_compute_project_vasp_assess case=adsorbate_endpoint
{
  "project_root": "/path/to/project", "task_id": "intact",
  "source_dir": "/path/to/project/intact", "stage": "relax", "execute": true,
  "scientific_spec": {
    "method_profile": "OH-contact-demo", "method_version": "1",
    "force_threshold_ev_per_ang": 0.05,
    "adsorbate_indices_1based": [3, 4],
    "surface_contact": {"max_distance_angstrom": 2.3},
    "bonds": [{"i_1based": 3, "j_1based": 4, "min_ang": 0.8, "max_ang": 1.2}],
    "hydrogen_owners": [{"h_1based": 4, "owner_1based": 3, "max_ang": 1.2}]
  }
}
```

先看 `result_readable`、`numerical_convergence` 与 `endpoint_structure.matches_output_frame`，再看 `endpoint_identity.changes` 和 `evidence_gaps`。用 `geometry` 中的初末键长、氢归属和接触对复核。仅在有独立对称性依据时才在 `surface_contact` 增加 `"equivalent_sites_1based":[[1,2]]`。同元素或最近邻次序改变本身不能证明位点等价或迁移。若模型已声明吸附物但返回 `surface_contact_not_declared`，补充原子分组及有依据的接触距离后重评。内部键完整仍可能已经脱附。

`original_species_metric_eligible` 只检查本次文件与所声明的规则。项目指标还须有 `project_original_species_metric_eligible=true`，并核实任务、参照和方法。保留符合条件的 `original_species_energy_ev` 的 OUTCAR σ→0 定义。向上面的自由能工具交接时，逐行一并传递 `endpoint_identity`、`original_species_metric_eligible` 和项目资格字段。原始电子能不能代填缺失热修正。静态和频率子任务用 `vasp_parent_geometry` 的 `sha256`、`bytes` 核对继承的 POSCAR，另用 `parent_path` 指回原始结构核对位点。频率按未位移帧匹配，末次位移能量不作静态能。

用实际 `PROCAR` 与同一任务的 `vasprun.xml` 复核投影时，替换路径、两个 SHA-256、费米能和所选原子及轨道。静态网格只能报告采样带隙，绘制高对称路径能带还需要路径计算。下例用 `observation` 直接读取文件。默认入口只探测 PyProcar 和输入，不能由此推断已经生成图片。

```json mcp=pyprocar_band_dos_render case=procar_xml_scalar
{"server":"electronic-post","tool":"pyprocar_band_dos_render","arguments":{"workdir":"/path/to/project/scf","parse_only":true,"observation":{"source":{"id":"scf","path":"PROCAR","source_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},"atom":1,"orbital":"py","fermi_ev":6.20746339,"compare_xml":{"source":{"id":"scf","path":"vasprun.xml","source_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}}}}
```

标量 `ISPIN=1` 的 PROCAR 占据包含两个自旋。比较时把 XML 的每自旋占据乘二，分自旋或非共线分量保持原值，查看 `xml_to_procar_factor`。原始占据与 k 点权重分别保留。比较容限计入 XML 四位与 PROCAR 八位小数的舍入。超差时核对来源、k 点顺序和自旋，不能通过拟合倍率消除差异。数值吻合不能独立证明同源。使用 Sumo 读取 DOS 时显式设置 `adjust_fermi=False` 才能按原始费米能对照，标注轨道投影与全胞总量。

读取已有 VASP Bader 分区时，按同一计算目录核查 ACF.dat 的原子顺序、坐标、电子布居和真空电子数。标准表头下缺列会触发 `invalid_acf_row`，不要把距离或体积补入布居。遇到缺列或 `invalid_acf_summary` 时恢复同一计算的完整原件，再重读配对数据。`electron_balance_status=unknown` 表示没有足够信息独立核查闭合。若为 `inconsistent`，解析返回 `partial` 并保留原始布居，暂停使用净电荷。请求 `include_valence_deltas` 时对照 POSCAR、POTCAR、逐原子元素和周期等价坐标。训练交接出现 `pair_observation_unavailable` 时恢复唯一有效的配对来源记录，再核对吸附和清洁表面的文件摘要。

```json mcp=bader_run_and_parse case=acf_readback
{"server":"electronic-post","tool":"bader_run_and_parse","arguments":{"workdir":"/path/to/project/bader","parse_only":true}}
```

配对描述符交给训练前，核对吸附体系、清洁表面、孤立物三份来源和同一计算口径的能量。出现 `pair_label_identity_mismatch` 时先检查三份摘要、材料和母体编号。出现 `pair_energy_mismatch` 时用原始精度核对吸附体系总能量减去清洁表面与孤立物总能量是否等于标签，单位为 eV/胞。缺项时保留可用的单项描述符，恢复同源数据后再生成训练输入。

回收前核对文件清单。快照中的空文件、缺件、无读权限和超限是不同状态。超限日志的 `.tail` 只能用于检查末段，不能证明此前所有计算段均完整。收到 `remote_snapshot_unrequested_file`、帧截断或目标文件冲突时，核对任务与文件名，在新的隔离位置重新回收，保留已有文件。

按任务读取时使用 `from_task`，核对返回的任务、计算、引擎、输出文件摘要和计算段。对已登记的波函数、场文件或转换输入传 `task_id` 时，所选文件的 SHA-256 必须在该任务输出清单中。遇到错源先对照任务和原始文件，不能删除任务号来绕过核对。跨多个来源的 `family="crosscheck"` 逐项指定 `parameters.sources`，不能共用一个顶层任务号。转换成功后使用 `artifact.path` 和 `wavefunction.sourceSha256` 复读项目文件。原生分析复用会核对产物哈希，发现缺件或错版时保留旧文件，在默认目录重新请求并核对新回执。

下例用后文的受控 H₂ 检查电荷。换成实际文件时对照原子顺序、坐标、总电荷、轨道占据和 `spinAvailable`。有独立自旋表时核对每行 α−β、两通道总数与导出电荷。仅有自旋求和的数据不能补零。Hirshfeld-I 缺少径向密度或未收敛时，先核对缺项与参考态，不自动启动上游计算。

原生线程和内存统一用顶层 `resources` 声明。Hirshfeld-I 复用还核对本体系参与计算的径向密度文件。若准备中参考发生变化，重新请求，记录新的 `atomicDensityRevision`。普通 Mulliken 电荷不读取激发态伴随文件。

Hirshfeld-I 需要各元素不同荷态的球平均密度。按 Multiwfn 手册 3.9.13 和 4.7.4 核查与可执行文件同目录的 `atmrad` 或 `examples/atmrad`。原生程序明确请求的文件优先。若仅有通用报错，返回的常用参考态缺项用于查找数据，不代表迭代必然会用到全部荷态。不得用分子密度、普通 Hirshfeld 的中性原子参考或任意零密度替代。

Multiwfn 2026.7.15 的 `fdens_rad` 按内置坐标插值。用原生 `atmwfn2atmrad` 从对应原子态波函数生成参考，保留内置 200 点网格的前 4–200 点。完全剥离电子的荷态可用零点记录。半径递增但网格不符的文件仍会被排除。核查参考态与方法后重试。

```json mcp=visualization_molecular_analysis case=iterative_charge
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"oh.fchk","family":"wavefunction","native_operation":"run","parameters":{"kind":"charges","method":"hirshfeld-i"},"resources":{"threads":1,"memoryBudgetBytes":1258291200}}}
```

```json mcp=visualization_molecular_analysis case=native_charge
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"h2.molden","family":"wavefunction","native_operation":"run","parameters":{"kind":"charges","method":"mulliken"},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

下例仅演示小分子的 Bader 接口。换成明确记录零平移矢量、核电荷和电子数的非周期全电子 FCHK。缺少声明时回收有明确周期性依据的源文件，不向未知文件补写零。示例步长、边距和内存仅供复现。无 `nativeJobAttached` 时内存预算只用于预检。记录实际网格、`nativeExitCode`、原始积分、未分配与边界电子数，并按 `sourceIndex` 对照 `basinIds`。吸引子超出一个网格对角线、原子映射不唯一或证据矛盾时保留原始输出，检查密度和分辨率，不能硬配最近核。原子净电荷取核电荷减未归一化积分，原生归一化值仅供交叉核对。比较多个边距和步长后再判断残差及各原子电荷的稳定性。`pending-native-calibration` 表示尚未通过科学校准。

```json mcp=visualization_molecular_analysis case=native_bader
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"nonperiodic.fchk","family":"wavefunction","native_operation":"run","parameters":{"kind":"charges","method":"bader","bader":{"integration":"mixed-exact","spacingBohr":0.18,"paddingBohr":3}},"resources":{"threads":1,"memoryBudgetBytes":1258291200}}}
```

### 从原始轨道核对电子数和激发态

下例使用 OH 双重态 UHF/STO-3G 的 `oh.fchk`。先用 `wavefunction` 核实 O、H 顺序、α 和 β 占据数分别为 5 和 4。同一来源可换用 `wiberg-lowdin` 或 `mulliken` 分别分析，保留方法名。

```json mcp=visualization_molecular_analysis case=native_mayer
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"oh.fchk","family":"wavefunction","native_operation":"run","parameters":{"kind":"bond-orders","method":"mayer"},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

按 Multiwfn 主菜单 9 的 `bndmat.txt` 表头核对。`matrixChannel="all"` 时 `bonds[].value` 取全电子矩阵，α 与 β 分量之和应在输出精度内闭合。`mixedDensity` 属于另一种定义，仅在原件提供时返回。`single` 表示单矩阵，不推断自旋分量。用 `export_data` 导出的 `Bonds` 表核对一基原子序号、无量纲总值和方法，分量保留在分析结果与原始矩阵。重复、缺块或不闭合时核查同一波函数和同一次原生导出。检查 `warnings` 与原始日志，出现浮点异常时保留诊断并独立复核。轨道组成需同时核对逐原子和分壳层百分数。

g-xTB 开壳层要核对原始占据数、有效核电荷与程序载入时的总数、α 和 β 电子数。分量之和或差与来源不符时重查原件。GFN2-xTB 的自旋求和表示不能证明独立自旋分量。恢复相互作用场时需要同一分析下的全部 Cube、定义域和原生证据，预算应能同时容纳映射场与各分量。缺件时从同源波函数重新生成，勿单独替换缓存中的一个文件。

使用 `grid` 的 `orbitals` 路由时，Multiwfn 原生相对轨道表达式是 `h`、`h-1`、`l` 或 `l+1`，每次一个，分文件导出。不要和 `family="orbitals"` 的自旋轨道 ID 混用。`function.options` 只传所选功能实际使用的参数。密度函数 1 无需选项，轨道函数 4 通过 `orbital` 选轨道。线程放在顶层 `resources`。参考网格按 `z-fastest` 顺序读取，非正交网格以 `result.artifacts` 列出的 `affine.cub` 为准，附带的 2×2×2 核势文件只用于提取原子头。若点值表缺行或坐标错位，恢复完整原件再生成，勿补零。

片段贡献的两个方向按传入的 `pair` 排列。逐原子核对其关联的原子对贡献和，再核对全表总和。原生稀疏表可省略零项。遇到不可读的行或部分和不一致，核对 `atmdg.txt`、一基原子序号和片段归属后再用。

完整密度网格用 `integrate` 和已核实的 `scalar_unit="e/bohr^3"` 或 `"e/angstrom^3"`。返回的 `integral_e` 已按体积换算为 e；不要再次换算。它只覆盖选定区域和所给密度分量。先核对电子总密度、冻结芯后的价电子密度、自旋密度或差分密度，再选择相应参照量。

先用 `visualization_molecular_analysis` 的 `capabilities` 确认 Multiwfn 已配置，再用 `wavefunction` 检查 `source_path` 的 SHA-256、元素顺序、占据数、自旋与坐标。以下 H₂ 示例取自 `repo:packages/chem_compute_core/tests/test_ester_excitation_identity.py` 的 `MOLDEN` 和 `ORCA` 受控输入，分别保存为项目中的 `h2.molden` 和 `synthetic.out`。应用到研究数据时替换原文件和态标识。

下例沿用上文的 OH 双重态 `oh.fchk`，以 O、H 两个原子及其原子对作为种子。若读入 FCHK 时报告角动量类型或基组维数冲突，核查原件的 `Shell types` 和独立基函数数。后者允许小于基函数总数，不能超过总数，两种拼写同时存在时数值须一致。应从同一来源重新导出完整文件，避免手动取整或补零。

```json mcp=visualization_molecular_analysis case=native_topology
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"oh.fchk","family":"grid","native_operation":"analyze_topology","parameters":{"atomIndices":[1,2],"pathPitchBohr":0.08},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

孤立体系密度拓扑使用源波函数中从 1 开始的原子编号作为搜索种子。核对 `criticalPoints`、`paths` 和 `provenance.rawArtifacts` 内的 CPprop、paths 及各路径采样表。路径两端以临界点 ID 关联，`toPointId` 缺失时终点归属未知。坐标、步长和弧长用 bohr，`rho` 用 e/bohr³，`laplacian` 用 e/bohr⁵。若临界点、路径编号、坐标或采样距离不一致，回查同一波函数及原始输出，在干净目录重算。搜索命中或 Poincaré–Hopf 关系成立均不能单独证明找齐全部临界点，也不能由单条路径判定成键。

网格模式 `dimensions` 只给三轴点数，原点和步长由 Multiwfn 选取，以输出 Cube 头为准。`spacing` 只给标量步长。需要固定原点、三轴步长及点数时选 `box`。这些模式不能混传参数，避免将未执行的几何条件写进结果。遇到冲突时按所需约束改选模式再运行。

```json mcp=visualization_molecular_analysis case=native_density
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"h2.molden","family":"grid","native_operation":"generate","parameters":{"function":{"route":"main5","function":1},"grid":{"mode":"box","originBohr":[-5,-5,-5],"spacingBohr":[0.25,0.25,0.25],"dimensions":[41,41,41]}},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

检查 `nativeExitCode`、`missingOutputs` 和 `artifacts`。用网格结果中 `file.native_export_path` 的项目相对路径和 `sha256` 对照外层产物，再将路径交给 `integrate`。本例密度单位为 `e/bohr^3`。若积分返回 `(e/bohr^3)*angstrom^3`，需除以每立方 Bohr 的 Å³ 数值才是电子数。对照相同步矢的体积比，分别检验盒子边界和步长收敛。xTB 须区分 `provenance.parameters` 内轨道表示的电子数、EDF 补偿的内层电子及物理电子总数。核电荷与元素序数可能不同。

```json mcp=visualization_molecular_analysis case=native_excitation
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"h2.molden","family":"excitation","native_operation":"run","companions":{"output":{"project_path":"synthetic.out"}},"parameters":{"operation":"hole-electron","state":{"index":1,"sourceLine":18,"frameIndex":0,"energyEv":2.72114,"multiplicity":1},"quality":{"mode":"dimensions","dimensions":[23,23,23]}},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

用原始输出的行号、计算段、帧、多重度和能量绑定同一波函数。Gaussian Link1 与 ORCA 复合任务不能借用其他段的基组、坐标或电子数。ORCA TDA 需要带符号的 `c=`，保留原始态号及单态输入摘要。完整 TDDFT 需要同源 JSON 或 CIS 的 X/Y 振幅。缺系数时保留已有谱线，回收匹配的原始文件。核对输出网格、空穴和电子的积分，以及实际系数范数。将 `parameters.operation` 改为 `nto` 可检查配对和本征值。Multiwfn 导出的 FCHK 可能在轨道能量栏写入 NTO 权重，看到 `orbitalEnergySemantics=unverified-multiwfn-export` 时仅检查原始字段与轨道形状，计算前线轨道反应性须回到已确认的正则 SCF 来源。

对两片段的 IGMH 或 mIGM 积分，用 `family="interaction"` 和 `native_operation="contributions"`，明确 `method`、`fragments`、`pair` 和 `integrationQuality`（2、3 或 4）。仅需原子对积分时省略 `analysis_parameters`。同时生成显示网格时，两组请求须使用同一方法和分片。Hirshfeld 有限簇的曲面触及边界时，可用 `mode="open-preview"` 查找缺少的环境原子，不能据此报告闭合表面统计。出现 `file_size_limit_exceeded` 时核对项目单文件上限，缩小诊断网格后复查积分和边界。

文件来源用 `source_path`。直接提供结构、有限簇或配对网格时，改用 `source_descriptor`，避免把另一份波函数的哈希记入结果。自定义网格步骤（`function.route="custom"`）需要额外文件时，将 `name`、`project_path` 和已核实的 `sourceRevision` 放入 `parameters.attachments` 的同一条目。核对 `provenance.rawArtifacts` 的 `native-input` 修订，输出列表只使用项目保存的路径。

### 从场文件与光谱到可编辑图稿

Phonopy 频率从 `band.yaml`、`mesh.yaml` 或 `qpoints.yaml` 的块式频率记录读取。多个结果并存时用 `frequency_file` 指定采样来源，核对路径、摘要、单位和 q 点范围。单独的 `phonopy.yaml` 可能只有配置。缺测或损坏时虚频数为空，需检查输出后重读。负频计数只描述已采样的数据，不能据此认定动力学稳定。关闭 `parse_only` 只额外探测程序，不生成声子结果。

```json mcp=phonopy_run_and_parse case=band_frequency
{"server":"electronic-post","tool":"phonopy_run_and_parse","arguments":{"workdir":"/path/to/project/phonons","frequency_file":"band.yaml","parse_only":true}}
```

启用命令行探测时另查 `run_result`。若频率读取成功但探测失败，返回 `partial`，可继续核查现有频率，检查本机程序入口后再探测。

只核查峰位或峰高时，`spectroscopy_broaden_ir` 用同一单位的频率、半高全宽和步长，按峰高叠加高斯曲线。与 `spectra_batch` 的面积归一化曲线分开比较。横轴从 `x_min` 开始，只在步长正好到达时包含 `x_max`。若返回 `invalid_spectrum_grid`，检查步长及坐标分辨率。导出给 `spectroscopy_export_xy` 时每行仅传两个有限数，缺值先回查原始输出，不能丢列或补零。

```json mcp=spectroscopy_broaden_ir case=aligned_endpoint
{"server":"spectroscopy","tool":"spectroscopy_broaden_ir","arguments":{"peaks":[{"frequency":0.3,"intensity":9}],"x_min":0,"x_max":0.3,"step":0.1,"fwhm":0.1}}
```

以下调用在 visualization 域执行。替换项目根目录和输入文件。先核对 `source_sha256`、物理分量、单位、`dimensions` 与 `source_dimensions`。VASP 网格按 `grid_pbc` 声明的晶格方向跨末节点至首节点插值，周期为 N 个步长。无周期声明的 CUBE 越界返回 null，叠加结构的 pbc 不改变场边界。坐标和距离用 Å。仅在有依据时用 `scalar_unit` 声明未提供的单位，已知单位冲突需先转换数据。显示抽样的结果标记 `display_only`，定量操作先取全网格。

```json mcp=visualization_molecular_analysis case=periodic_profile
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"profile","field_path":"LOCPOT","plot_path":"potential.plot.json","parameters":{"start":[0,0,0],"end":[2,0,0],"samples":5}}}
```

剖面可选 `plot_path`，得到的距离曲线保留缺失点与场分量。检查 `result.plot` 后按可视化 Skill 导出。合并标量场需要相同的明确单位、原点、步矢、维数与场边界。核对 `derivation.sources` 中的原文件、分量和数值摘要。积分是网格节点体积求和，区域按 Å 坐标包含边界节点。下例使用项目非正交 CUBE 教学夹具的任意单位。实算时按原场替换单位、原点和两个独立的笛卡尔向量。将完整的 `result` 作为同一工具 `slice_export` 的 `document`，指定 `output_stem`，保留等高线与域外留白。

```json mcp=visualization_molecular_analysis case=cube_plane
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"slice","field_path":"nonorthogonal_origin.cube","scalar_unit":"arbitrary","parameters":{"origin":[1.2,-2.3,0.4],"u":[3.2,0.8,0],"v":[0.2,1.4,0.2],"shape":[25,19],"contours":[-0.5,0.5]}}}
```

只给一份 Gaussian Opt/Freq 日志，想看这次优化对应的红外峰时，先用 `visualization_molecular_analysis` 的 `import`（`engine=gaussian`、`source_path`、`output_path`），再对保存的 `path` 用 `ir`（如 `parameters={"fwhm":10}`，仅为显示展宽）。默认读末段。多段日志核对 `source.optimization_link`：仅 `matched` 表示自动生成的频率段与所列优化段的路线、电子态和几何匹配，不证明极小值。未匹配时仅报告当前段，不能按相邻顺序归属。用 `sticks[].frequency_cm1`、`weight` 和 `stick_unit` 读原始值；零强度不是可见峰，也不同于缺失强度。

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

用 `spectroscopy_compare_experiment` 逐个查找最近峰。计算值、实验值和容差须同单位，省略容差时为 25，显式填 0 仅接受完全相同的数值。示例的两个实验峰应分别匹配和不匹配。这是位置对照，不能据此认定振动归属。Gaussian 输出缺少强度时仍可比峰位，强度为 null 的峰不能直接展宽，须先补齐对应频率段的 IR 数据。

若原谱为项目内 UTF-8 双列 CSV，传 `project_root` 和相对路径 `experimental_csv` 替代 `experimental_peaks`。首行须为 `wavenumber_cm1,absorbance` 或 `wavenumber_cm1,transmittance`，波数严格单调；逐行取内部严格极大或极小，未做去噪、基线、平顶或肩峰拟合。先核对 `trace.sha256` 和 `trace.csv_lines`。可直接按已知来源顺序合并各自的 `lines` 到 `computed_peaks`；`frequency_scale` 只乘计算波数，默认 1，不自动拟合。保留 `computed_positions.raw` 和 `scaled`，不要重复缩放。按 `candidate_indices` 追溯容差内全部零基候选，最近者不代表唯一归属。另用统一 FWHM 比较展宽重叠；容差不是线宽，峰高不是构象占比。

已有 [ir_from_dipoles.py](../chem-real-compute-orchestration/scripts/ir_from_dipoles.py) 的单模式结果时，在同一次调用传 `computed_ir_files`（1–16 个项目相对 JSON 路径）代替 `computed_peaks`，无需抄波数。仅支持原样的 `selected_mode_only` 输出或含 `replay` 与 `xy` 的存档；只取原始离散线，不从曲线极值反推，不接受另加缩放字段。用 `computed_positions` 的路径、摘要和 `mode_1based` 追溯，模式编号仅在各文件内部有效。按需只设置一次 `frequency_scale`。若 `overlapping_indices` 非空，指缩放后中心按各自原图半高全宽画出的区间相交，不代表仪器分辨率或实验指认。回执内的原始计算摘要未在此重验，仍应复核物种、方法和来源。

**不同时间或电位下，峰顶变了还是重叠带在变？** 有原表时只调一次 `spectroscopy_compare_experiment`：传 `project_root`、同一组 `computed_ir_files`、统一的缩放与容差，用 `experimental_pair=[{"condition":"t0","path":"before.csv"},{"condition":"t1","path":"after.csv"}]` 代替单表，不叠图。按实际条件替换标签和路径。两表要求同信号、同波数网格（方向可反）、各一个严格内部极值。按 `traces` 核实来源与行号；`pair_review.apparent_shift_cm1` 为后减前。查看共享候选、最近候选是否切换（无匹配或并列为 null）和展宽重叠警示。条件标签不是校准证明；不能把最近者变化当作模式切换。多峰或网格不同先分别查原表，不自动重采样。

仅有旧回执或需分开核对时，用同一组 `computed_ir_files` 分别对照两张表。已有完整回执 A、B 就直接复用。先核实条件标签、参比和波数校准、分辨率、采样及基线可比，保留各自 `trace`（来源、摘要、信号种类和 CSV 行号）；按条件顺序排列，不按波数排序。

1. 只在两份回执覆盖同一关注窗口且各自 `matches` 仅一行、极值明确、`computed_positions`（含顺序、摘要、模式、原始与缩放波数、线宽）、`frequency_scale` 和 `tolerance` 两边一致时合看。多峰、平顶或饱和时不取首行硬配。
2. 再调一次 `spectroscopy_compare_experiment`，保留同一项目、同序理论文件、缩放和容差，不传 CSV 或叠图参数；直接取 `experimental_peaks=[A.matches[0].experimental, B.matches[0].experimental]`。核对返回的 `computed_positions` 未变，把 A、B 的条件与来源按序附回两行。两行实验值之差（B−A）才是表观移动，单行 `delta` 是理论减实验。
3. `computed_candidate_shared_by_experimental_peaks` 表示跨表共享候选。对照两行 `candidate_indices` 与 `overlapping_indices`：若各有多个候选，最近的 `computed` 切换也不证明模式切换；等距或 `matched=false` 不选边。可同步改变容差检查敏感性，但缩窄到单候选不消除重叠。固定中心、只变相对强度也可能移峰；没有独立证据不推断新键、构象比例或真实中心移动。

要将理论红外与实测谱叠图检查重叠，在上述文件对照中加 `overlay=true`（1–4 个单模式回执，吸光度 CSV 最多 10000 行数据）。把返回的 `overlay_document` 原样给 `visualization_scientific_plot` 的 `operation=save, document=…, project_root=…, path=…`，再用同一项目和路径 `operation=export, formats=["png","pdf"]`。模拟数据应先在首条曲线图例标明模拟。无文档时查 warnings。CSV 保留原采样，除以自身最大值；各理论峰用回执面积（km/mol）与 FWHM（cm⁻¹）重建高斯，显示中心两侧各 4 个 FWHM，除以理论组共同最大峰高。两组纵轴仅为相对显示，非全谱、无布居权重，不再缩放或展宽。

透过率 CSV 保留 `wavenumber_cm1,transmittance` 表头。默认只核对严格谷位，不猜比例。已核实为以参比为基准的透过率且需要吸光度叠图时，另传 `transmittance_to_absorbance="fraction"`（0 < T ≤ 1）或 `"percent"`（0 < %T ≤ 100）。按 A = −log₁₀(T) 或 −log₁₀(%T/100) 后才归一，未倒序、校正基线或平滑；原始读数在首条曲线 `source.spectrum_parameters.raw_transmittance`。遇零值、负值、超范围或平底谷应回查饱和、参比与采样，勿裁值或直接认领峰。

```json mcp=spectroscopy_compare_experiment case=exact_peaks
{"server":"spectroscopy","tool":"spectroscopy_compare_experiment","arguments":{"computed_peaks":[{"frequency":100}],"experimental_peaks":[100,101],"tolerance":0}}
```

先按问题查[判断与复算](references/decisions.md)。AN01–06 核对电化学信号与归一化，AN07–13 复核电荷、成键和路径，AN14–17 处理统计、表格冲突与声子稳定性。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

先绑定任务、输入和输出哈希、结构、原子编号、解析器版本及单位。按[知识检索](../chem-knowledge/SKILL.md)查方法和案例。发现同名文件时核对实际计算身份。

- 电子结构对比从 `review:R27` 开始。注明能量零点、占据、自旋、展宽、投影和归一。成键分析注明原子对、周期镜像、键长、符号约定和投影质量。
- 电荷分析区分盆积分电子数、价电子参照和净电荷。差分密度确认同晶胞、网格、原子位置与参考组分，核实积分守恒及残差。定量分析保留完整网格。
- 分子能量和光谱查 `review:R28`、`review:R13`。对应到实际几何和计算步骤，保留原始单位、转换、谱线强度及缺失值。
- 轨迹查 `review:R09`、`review:R11`、`review:R29`。按目标量处理跨周期、漂移、平衡段、窗口和相关性。

输出原始量、转换、误差、可支持的解释与替代解释。需要画图时交给[科学可视化](../chem-scientific-visualization/SKILL.md)。

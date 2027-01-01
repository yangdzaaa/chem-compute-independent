---
name: chem-orca
description: Use for ORCA-specific molecular input review, geometry optimization, SCF or frequency diagnostics, thermochemistry, TDDFT, NMR and output checks. 分子优化、频率诊断、激发态和磁屏蔽。按 gbw、%pal 或程序输出头识别。
---

# ORCA 计算核对

## 同一几何上的 ORCA 电子态

使用单一 `* xyz` 或 `* xyzfile` 几何。电荷用整数，多重度用正整数，绝对值不超过 2⁵³−1。即使前一条格式正确，第二条损坏的几何声明也需修正。`.hess` 中的科学记数法须精确表示整数，不能将接近整数的值舍入使用。

恢复末帧时核对原始输出中的 `Total Charge` 与 `Multiplicity`。若同一作业的重复记录损坏或冲突，`printed_state` 对应字段为空，停止同态续算。复用已解析记录时也须核对整数标签，别名 `spin_multiplicity` 必须与 `multiplicity` 一致。核对原文件及作业分段，再重读。可用的单点能单独保留，不能据此确认电子态。

分别准备过候选坐标时，在候选内另给 `geometry_path`，与外层参照对齐后再读结果。参照带 `atom_id` 时独立候选几何必须保留同序 ID。已读出的 Mulliken 电荷、自旋数值或合计与电子态矛盾时，即使没有指定局域态也先保留能量、暂停比较。缺损表不能证明态重排。需要指定参考时用 `model.reference` 核对打印的 `HFTyp`。例如，用 UKS 进行 DFT 时，`method` 填泛函名称，保留原输出中的参考标签。

从 xTB 或已有构象转入 ORCA 前，可以先按[分子物种逐帧检查](../chem-gaussian-real-compute-runbook/references/workflows.md)中的 `species_frames` 核实参照、氢归属和映射。对筛出的同一物种再核对任务输入与结果电荷、多重度。局域自旋符号可与周期模型逐位核查，但投影和布居方法有别，不跨方法汇总能差。

H₂ 双态例用单帧有序的普通 XYZ 作公共参照，单重态另给扩展文件，第二行可写 `Properties="species:S:1:pos:R:3" pbc="F F F" charge=0 multiplicity=1`。三列坐标用 Å。扩展列、原子 ID、单位和候选声明的检查规则见[固定几何的候选电子态](../chem-gaussian-real-compute-runbook/SKILL.md#固定几何的候选电子态)。重复 `pbc` 或 `Properties` 时先核实原件。公共几何冲突阻止比较，单个候选冲突仍可查看其他候选。核对求能时与末帧几何、`pairs[].reason` 和 `comparable_pairs`，同一日志多个段按索引分别取证。

```json mcp=gaussian_compare_electronic_states case=orca_ordered_geometry
{"server":"gaussian","tool":"gaussian_compare_electronic_states","arguments":{"project_root":"/path/to/project","geometry_path":"h2.xyz","model":{"method":"UHF","basis":"STO-3G","environment":"gas"},"max_rmsd_angstrom":0.0001,"spin_tolerance":0.05,"candidates":[{"id":"m1","charge":0,"multiplicity":1,"geometry_path":"candidate.extxyz","source":{"engine":"orca","path":"state0.log","role":"single_point"}},{"id":"m3","charge":0,"multiplicity":3,"source":{"engine":"orca","path":"state1.log","role":"single_point"}}]}}
```

在 `gaussian` 域调用共用的分子态比较工具，选 `engine=orca`。以下用水的 HF/STO-3G 末段和有序 XYZ 验证闭壳层，未提供三重态结果，预期返回 `review`。缺少文件先核对项目路径，不能用早一段补齐末段。需要回查时显式选零基 `segment_index`。

```json mcp=gaussian_compare_electronic_states case=orca_water_state_review
{"server":"gaussian","tool":"gaussian_compare_electronic_states","arguments":{"project_root":"/path/to/project","geometry_path":"water.out.xyz","model":{"method":"HF","basis":"STO-3G","environment":"gas"},"max_rmsd_angstrom":0.0001,"spin_tolerance":0.01,"candidates":[{"id":"singlet","charge":0,"multiplicity":1,"source":{"engine":"orca","path":"water.out","role":"frequency"}},{"id":"triplet","charge":0,"multiplicity":3}]}}
```

逐项核对电子数、`HFTyp`、SCF 和优化终态、打印的 ⟨S²⟩ 及末态振动表。开壳层和非限制解必须有自旋证据与明确容差。需要局域分布时指定零基 `local_spins` 和 `local_spin_threshold`。缺数据保持未知，局域符号变化只提示可能的态重排。扫描用 `role=scan_endpoint` 和总点数 `scan_points`。用 `MOREAD` 续算时附上相同结构的 `parent`，另核 GBW 来源。只比较同电荷、同引擎、同方法、同参考和介质的可区分态，`delta_e_hartree` 为右侧减左侧的电子能。自定义溶剂块、相关方法和多参考态需另查。详见 [固定几何的候选电子态](../chem-gaussian-real-compute-runbook/SKILL.md)。

下例复查 H₂ 两点松弛扫描的末点和同构型三重态。先按输入核对扫描变量和总点数。点号破损时 `current_point` 可为空，已打印的键长或角度行损坏、重复时检查 `orca_scan_coordinate_unverified`。核对 `scan_progress.completed_prefix`，回收完整日志后再比对。没有打印坐标行时，不能从点数推断实际扫描网格。

```json mcp=gaussian_compare_electronic_states case=orca_scan_state
{"server":"gaussian","tool":"gaussian_compare_electronic_states","arguments":{"project_root":"/path/to/project","geometry_path":"h2.xyz","model":{"method":"UHF","basis":"STO-3G","environment":"gas"},"max_rmsd_angstrom":0.0001,"spin_tolerance":0.05,"candidates":[{"id":"m1","charge":0,"multiplicity":1,"source":{"engine":"orca","path":"state0.log","role":"scan_endpoint","scan_points":2}},{"id":"m3","charge":0,"multiplicity":3,"source":{"engine":"orca","path":"state1.log","role":"single_point"}}]}}
```

导入输出时，`vibirs` 只配给与原文顺序和频率一致的振动模式。若见 `ir_intensity_unavailable_reason`，核查模式编号、频率和 km/mol 列，缺失强度不能补零。仍可查看独立的结构与频率。

项目结果的兼容字段 \`last_scf_energy_hartree\` 取自 \`FINAL SINGLE POINT ENERGY\`。核对 \`energy_selection\` 和 \`energy_scope\`，尤其留意相关方法及 QM/MM。任务卡的 \`frequency_count\` 和 \`imaginary_frequency_count\` 统计单一可读的末态频率表。仅有优化前频率或存在多套末态频率时请查看完整输出，缺值不能按零处理。

遇到 `orca_correlated_energy_evidence_invalid` 时，核实该方法的所有总能行和单位。可单独读取有效的 `FINAL`，不能把它当作已核实的特定方法总能。若 `printed_electronic.mayer_reason=orca_invalid_mayer_row`，取回完整键级表并核对同一批 Mayer 布居表中的原子编号和元素。缺少布居表时只能检查键级行内部的一致性。红外行残缺、重复或强度字段异常时，保留独立的振动频率，待原始列和单位核实后再使用强度。

把本地已有输出登记到项目时，使用独立的分析任务 ID 和项目内的 `log_path`。省略 `execute` 仅预览。执行后核对 `output_identity`、`analysis_result.energy_hartree`、`energy_selection` 和 `thermochemistry`。读取末段已正常结束且能量归属明确的 FINAL 值，不能把它当成指定方法的 SCF 能量。多段来源查完整回执的 `segment`。截断、能量有歧义或来源变化时先核对文件。已登记的远端任务仍沿用原回收及输入绑定流程。

```json mcp=chem_compute_project_analyze case=existing_project_output
{"engine":"orca","task_id":"read-water","backend":"local","log_path":"water.out","analysis_kind":"log","execute":true}
```

已有任务只保存了解析摘要时，先用 `visualization_molecular_analysis` 的 `operation:"from_task"`，给出 `project_root` 和 `task_id`。例如登记项目内 `run/ts.out` 时，用 `chem_compute_project_analyze`、`backend:"local"`，将 `workdir` 明确设为该输出所在的 `run` 目录，`log_path` 给文件的项目内绝对路径。批量 `local_outputs` 不传 `workdir`，用本地分析登记的确切项目源路径。仅当已回收或本地登记的输出清单唯一、位置、字节数、摘要和所选段可核对时，才能自动重读。旧任务没有记录项目源路径时仅检查原登记目录。多文件、日志移动或原件缺失时不要改用同名文件；按已核对的 `source_path`、`segment_index` 显式 `import`。回读出的数组不代表计算已收敛，也不补造缺失的位移。

已有 `.out` 时优先按下方 `thermal_source` 示例只读解析。用 `rows[].energy_hartree` 读取电子能，用 `evidence.thermochemistry.sum_electronic_thermal_gibbs_hartree` 读取打印的 G，同时检查温压、对称数及 `evidence.vibrations.status`。缺频率时保留电子能和已打印的数值，不能据此确认驻点或自由能。与 Gaussian 对照时先统一参考态、对称数及低频处理。

已有 ORCA 单点输入时按原引擎预览，如下例。核对 `input_audit.keywords`、电荷和多重度，避免把 Opt Freq 当作单点。只要分配内存已知，即可核查 `%maxcore` 乘进程数。超过 75% 时告警，超过分配值则阻断。分区或时限缺失见 `configuration_blockers`，`planned` 只表示已生成预览。

```json mcp=chem_compute_project_prepare case=orca_input_review
{"project_root":"/path/to/project","task_id":"audit-orca-sp","engine":"orca","input_path":"water-sp.inp","resources":{"nodes":1,"ntasks":1,"mem":"1GB"},"execute":false}
```

扫描预览可在水分子输入的 `! HF STO-3G Opt`、`%maxcore 256` 后加入 `%geom Constraints { B 0 2 C } end Scan B 0 1 = 0.9, 1.1, 3 end end`，按 O、H、H 排列坐标。查看 `input_audit.constraints_requested`、`scan_requested` 及 `scan_point_count=3`，逐点检查优化收敛。内嵌坐标和 `xyzfile` 均按零基原子编号核对。这里只校验明确列出的索引和单坐标等步长扫描，范围、通配符及多维扫描需核对原文。轨道和 Hessian 必须来自不同文件，避免用同一名称的大小写变体。

**在 ORCA 松弛扫描里选试算结构。** 使用 `visualization_molecular_analysis` 的 `operation=import, engine=orca, source_path=path.orca.out, parameters={"relaxed_scan":true}, output_path=relaxed.json`，默认只取末段；拼接日志须核实 `segment_index`、正常终止、点数和输入约束。显式视图依赖每点本身的坐标、SCF、最终能量、优化收敛与打印约束，缺失时不回退到前一步。随后 `trajectory, path=relaxed.json`：点号 scan_point 从 1 起，frame_index 与原子索引从 0 起；每点 constraints 的 value 是打印设定，measured 是对应坐标的实测值（二面角按 360° 周期核对）。核对 Hartree 原值和相对首点的 eV 差值。lowest_sampled 仅指已打印离散点中的最低能，不代表无约束驻点或稳定电子态。 对 relaxed.json 或已保存的 trajectory 结果使用 `export_data, format=xlsx`，核查 Scan source、Scan points、Scan constraints、Scan structures 四页。显式设置 reference_energy_ev 的轨迹保留用户给定的 eV 参考，不改变 Hartree 原值和离散最低点。

例如选 H₂ 第二点，使用 `export_data, path=relaxed.json, format=xyz, output_path=mid.extxyz, parameters={"frame_index":1,"optimization_candidate":{"smiles":"[H][H]","rmsd_angstrom":0.001}}`。检查 frame_origins 的 scan_sample；在 candidate_preview_template 中补 engine 与 output_stem，复核电荷、自旋、原子顺序再另设优化参数，不沿用扫描约束。必须保留原日志复核，编辑后的坐标不继承该点能量。

```json mcp=chem_compute_project_prepare case=orca_constrained_scan
{"project_root":"/path/to/project","task_id":"audit-orca-scan","engine":"orca","input_path":"water-scan.inp","resources":{"nodes":1,"ntasks":1,"mem":"1GB"},"execute":false}
```

工作台修改关键词时会合并多行关键词并保留各行注释。单位切换会换算内嵌原子坐标，外部 xyzfile 需同步检查文件中的长度单位。

单点计算可让 `sample.inp` 引用同名 `sample.xyz`，该坐标文件只属于输入。优化和 IRC 可能生成同名输出，须给初始 XYZ 使用独立文件名。回收将保留存在的 .carthess 和 .bibtex。前者不能直接当作驻点频率证明。资源用对象传入，Slurm 正整数 K 单位保持原值，不能截断为 0M。检查每进程 %maxcore 与进程总数的乘积。

原生单节点作业使用 `resources.ntasks` 匹配 ORCA 进程数，`resources.exclusive=true` 另向 Slurm 申请独占，省略时保留站点调度策略。指定 `job_name` 只改变调度名称。时间可写 `D-HH:MM:SS`。检查脚本与准备记录是否一致，发生变化先核实未提交并重新准备。以下示例对已准备的任务预览脚本，不会提交。

```json mcp=chem_compute_project_submit case=orca_exclusive_preview
{"engine":"orca","task_id":"oh-orca","execute":false,"background_monitor":false}
```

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

**续算身份和扫描中断**。以下 H₂ 例从父输出的 `%base "parent"` 或原输入名 `NAME = parent.inp` 对照子输出的 `MOREAD` 和 `%moinp "parent.gbw"`。检查 `restart_filename_matches` 与候选状态。文件名冲突、输入输出同名覆盖或声明含混时，先查原始输入和归档 GBW。没有文件名证据时保持未知，几何、能量或文件名相同均不能证明 GBW 来源。与 Gaussian 的 CHK 凭据分开处理。

同档多任务需逐段核对 GBW。中间段也声明同名输出时查看 `restart_parent_checkpoint_reused`，中间输出名未知时查看 `restart_intervening_output_unknown`。核实实际父段，保留当时的输入和 GBW，避免按首尾同名认定来源。

```json mcp=gaussian_compare_electronic_states case=orca_restart_state
{"server":"gaussian","tool":"gaussian_compare_electronic_states","arguments":{"project_root":"/path/to/project","geometry_path":"h2.xyz","model":{"method":"UHF","basis":"STO-3G","environment":"gas"},"max_rmsd_angstrom":0.00001,"spin_tolerance":0.01,"candidates":[{"id":"m1","charge":0,"multiplicity":1,"parent":{"engine":"orca","path":"state0.log","role":"single_point"},"source":{"engine":"orca","path":"child.log","role":"single_point"}},{"id":"m3","charge":0,"multiplicity":3,"source":{"engine":"orca","path":"state1.log","role":"single_point"}}]}}
```

扫描中断时核对 `source.scan_progress` 的 `completed_prefix`、`current_point` 和 `sequence_consistent`。每一点须有本点末次求能对应的有序坐标、SCF 收敛、有限能量和优化收敛证据。前面任一点缺失这些证据、原子顺序变化或末点失败时不使用端点能差。恢复后检查相同扫描定义和总点数，再读末次 SCF、自旋和局域布居。

## 本地分子轮询与恢复

若正常终止后继续出现没有新作业边界的坐标、梯度或优化记录，`ambiguous_restart_after_termination` 表示无法确认末段归属。按作业拆分原始输出并核实对应输入，再分析或恢复末帧几何。

ORCA 6.1.1 的 `! Bohrs` 同时影响内嵌 `xyz` 和外部 `xyzfile`。在准备回执中核对 `input_audit.input_length_unit`。程序按 Å 核验几何并按原单位写回恢复输入。单独打开 XYZ 时没有关联关键词，须按对应输入确定原始单位。外部文件的单位变更需同步换算数值。若 `quality.method_species_binding` 不是 `verified`，先复查原子顺序、坐标、单位和方法。

电荷可带正号，例如 `* xyzfile +1 3 oh-bohr.xyz` 表示三重态阳离子。进程数和每进程内存需用正整数。工作台修改简写 PAL 的核数时，可直接编辑 nprocs，程序改用 `%pal nprocs N end`，避免不受支持的简写。修改关键词时检查有无与并行块冲突的 PAL 指令。参见 [ORCA 6.1 并行运行手册](https://www.faccts.de/docs/orca/6.1/manual/_static/pdf/orca.pdf#page=62)。

以下示例读取完整 HESS。核对 `document.data.vibfreqs` 和 `vibirs` 的模式顺序，区分平动、转动和振动。解析得到的 `unverified_hess_scalars` 保留原始零值。用同一任务的 .out 核实温度和电子能量，不能凭 HESS 零值认定为 0 K 或 0 Hartree。SCF 未收敛时，即使 Slurm 返回 0，也应复查日志与计算参数。原始输入恢复后若需修正参数，使用独立任务目录保存新输入和结果。

在 `output_summaries` 的来源项设置 `include_evidence=true`。摘要中的 `imaginary_count` 取自 `evidence.vibrations`，统计该频率表中打印的负值。缺表、表不明确或只有优化前的初始频率时，保留未知。判断驻点还应检查模式位移和优化收敛。

核对 `$atoms` 的原子质量为正，`$actual_temperature` 为非负值。遇到质量、温度或光谱字段异常，重新核对原始 HESS 和对应的输出。六列 IR 中强度来自第三列，旧五列表仅保留 `ir_transition_dipole_squared`，不可换作 km/mol。带有 `Wavenumber Activity Depolarization` 标题的 Raman 三列表通过模式号与频率核对后，`vibramans` 和无量纲的 `raman_depolarization` 分别保留活动度与退偏比。缺标题时查同一任务的输出表。

```json mcp=visualization_molecular_analysis case=hess_modes
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","engine":"orca","operation":"import","source_path":"water.hess"}}
```

远端任务用 `chem_compute_project_prepare` 的 `input_path` 指向项目内的 `.inp`，显式给出可用的 ORCA 模块和量化程序路径，核对 `%maxcore` 与进程数。用 `chem_compute_project_status` 读取作业和日志尾部。若 `progress.source_file.truncated=true`，只观察了末段，须回收完整 `.out`，再用 `chem_compute_project_analyze` 检查 `quality.blockers` 和 `input_binding`。最终能量记录损坏或非有限时不可沿用上一迭代的能量。若报 `ambiguous_restart_after_termination`，按作业拆分输出再复查。日志中的 D/d 指数按十进制指数处理。HESS 中的坐标从 Bohr 换算为 Å，IR 表频率按模式号和 cm⁻¹ 对齐，六列表采用 Int 列的 km/mol。若原子行、振动模式或光谱数据不完整，先核对来源与文件完整性。

如用原始 ORCA 单点核对 BSSE 分量中的复合物，向 `fragment_energies` 给出 `source_path`。系统核对同一段的能量、方法、溶剂、电荷、自旋和原子顺序及几何。ghost 单体与弛豫单体仍分别提供，原始与校正能量以 Hartree 保留，并换算 kJ/mol。若复合物几何或层级不符，改填同体系的独立分子单点。以下最小例只计算未校正的电子相互作用能。

```json mcp=visualization_molecular_analysis case=fragment_reference
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"fragment_energies","engine":"orca","source_path":"dimer.out","parameters":{"complex_energy_kind":"uncorrected_electronic","complex":{"source":"dimer.out","energy":-1.1,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":1,"atom_indices":[0,1],"atomnos":[1,1],"xyz_angstrom":[[0,0,0],[0,0,0.74]]},"fragments":[{"label":"A","frozen":{"source":"A.out","energy":-0.5,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":2,"atom_indices":[0],"atomnos":[1],"xyz_angstrom":[[0,0,0]]}},{"label":"B","frozen":{"source":"B.out","energy":-0.5,"unit":"hartree","method":"HF","basis":"def2-SVP","environment":"gas","charge":0,"multiplicity":2,"atom_indices":[1],"atomnos":[1],"xyz_angstrom":[[0,0,0.74]]}}]}}}
```

```json mcp=reaction_profile_energy_table case=irc_handoff
{"server":"reaction-profile","tool":"reaction_profile_energy_table","arguments":{"nodes":[{"label":"reactant","energy_hartree":-112.46,"energy_source":"standard"},{"label":"ts","energy_hartree":-112.40,"energy_source":"standard"},{"label":"product","energy_hartree":-112.47,"energy_source":"standard"}]}}
```

复用该示例读取 Gaussian 计数器校正时，将 `engine` 改为 `gaussian` 并引用独立 CP 输出。该段如包含 route，则核对方法、基组、溶剂和 `Counterpoise=N`。当只保留数值摘录时，结果只具有总能对照的证据。发现方法或片段数冲突时回查原段，禁止混入另一套 BSSE。

相关能量用 `output_summaries` 选择与输入回显一致的级别，方法取自有效指令。MP2 和 RI-MP2 核对 `MP2 TOTAL ENERGY`，CCSD 和 DLPNO-CCSD(T) 核对各自打印总能及耦合簇收敛，并与末行总能交叉确认。若另有色散或其他能量项使两者不一致，先核对最终能量组成。单根 CASSCF 需明确活性电子数、轨道数和收敛根。多根或 NEVPT2 的根列表可用 `import` 后查看 `data.printed_electronic.multireference`，其能量以 Hartree 保留。核对失败后修正级别或回收完整日志。[ORCA 耦合簇手册](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/mdci.html) · [ORCA NEVPT2 手册](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/NEVPT2.html)

```json mcp=visualization_molecular_analysis case=correlated_totals
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"sources":[{"engine":"orca","path":"triples.out","level":"DLPNO-CCSD(T)"},{"engine":"orca","path":"casscf.out","level":"CASSCF"}]}}}
```

`printed_electronic.multireference.active_occupations` 读取最后一次打印迭代的 `N(occ)`。`observed` 表示占据数条目和电子和与请求相符。多根作业的这一列属于优化用活性空间，逐根性质仍需根专属计算。单根汇总发现占据数冲突时会阻断该行。旧版缺最终占据表时保留缺证原因，回查完整输出或重新打印。[ORCA 活性空间诊断](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/CASSCF.html#monitoring-the-active-space)

同位素反应按[分子自由能与 IRC 核验](../chem-gaussian-real-compute-runbook/SKILL.md#scans-and-fragment-spins)检查两条路径。恢复末态前核对原输入、引用的坐标文件和回收输出的身份。预览新任务，检查来源和原子顺序，保留父任务。

`printed_electronic.multireference.root_inventory` 核对各打印块的多重度和根数。`root_inventory_mismatch` 时回查输入与完整 CASSCF 结果。仅打印了部分设置时，`observed` 表示保留了观测清单。ORCA 紧凑摘要也保留 `energy_selection`。追加了无作业边界的频率、相关能或热化学行时，按 `ambiguous_restart_after_termination` 回查独立输出后重试。读取合并文件时，可用段内起止行与摘要核对所选作业。

末态恢复需要能绑定父输入的单作业输出。若出现 `orca_final_geometry_requires_single_job_output`，先查各段的输入与坐标证据，再用核对过的几何新建输入。复合输出的末段可能属于另一个计算任务。

遇到 `orca_initial_atom_mapping_input_mismatch` 或 `orca_initial_coordinates_input_mismatch`，先核对原子编号、顺序和首帧坐标。读出异常编号或残缺坐标时，保留可读的能量记录，核实原始输出后再用几何续算。

[ORCA 6.1 的几何优化](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/optimizations.html)达到 MaxIter 后仍可能正常退出。遇到 `orca_optimization_not_converged`，项目解析仍保留最后打印的电子能与几何，`output_summaries` 会阻止该行作为独立单点能或驻点总能使用。检查最后完整梯度和步长，从核实过的构型恢复，并按需要调整迭代上限再提交。`orca_stationary_frequencies_missing` 表示只见优化前的振动表，需在最终几何补算频率。IR 表出现找不到对应频率的模式时，先核对两套表是否完整。末步 ⟨S²⟩ 损坏时不得沿用前一步数值。

用 Gaussian 技能中的 `thermal_reference` 示例时可将 `engine` 改为 `orca`，填写 ORCA 输出。热化学段如同时打印电子能、内能和焓增量，会核对它们与所选电子能及总焓的一致性。电子参考冲突时修复所选频率段。仅焓不一致时回查 `enthalpy_reason`，已核对的 G 仍可用于自由能比较。ORCA 旧输出明确打印 Grimme QRRHO 振动熵时，须去掉外加准谐或受阻转子替换，或改用确认采用 RRHO 的频率输出。[ORCA 4.2 热化学输出](https://github.com/cclib/cclib-data/blob/master/ORCA/ORCA4.2/dvb_raman.out)

使用本机 Multiwfn 比较两份波函数的原子电荷时，先查已注册的分析入口及其能力。在支持 `operation="multiwfn"` 的分析服务中选 `family="crosscheck"`，提供 `parameters.sources`、相同电荷定义和 `charge_comparisons`。每对用从零开始的 `left`、`right` 标识来源，用 `right_atom_map` 指定左侧原子在右侧的对应索引。仅解释 `status="compared"` 的逐原子 `delta_e`，总差为零仍可能发生局部电荷重排。电荷表要求连续的一基原子序号。提交电子数、自旋或几何证据时，电荷元素还需与波函数顺序一致。映射重复、元素不符或来源变更时，先重新核对坐标与摘要。

使用 `source_descriptor.sourceRevision` 绑定单份波函数。相同输入和有效产物可通过 `analysis_reused` 确认复用。计算 Mayer 键级可用 `family="wavefunction"`、`native_operation="run"` 和 `parameters={"kind":"bond-orders","method":"mayer"}`，并验证来源的电子布居和原子顺序。

分析附件需保留实际格式后缀。复制同格式、同摘要的材料可以复用结果。后缀变更时按新格式重读，失败时回查附件格式及摘要。

原生电荷检查中，相同文件名且逐字节一致的回调记录和工作目录原件只保留一份。结果中的 `artifacts` 可核对摘要。若 `crosscheck` 仅在 RDG 检查中无法确认阈值，核实 MCP 进程的 `Multiwfnpath` 与实际启动器读取的 `settings.ini` 一致，再复查 `checks` 各项。xTB 水分子的价电子 Molden 示例应使用 8 个表示电子与 `restricted:4`，全电子水分子示例使用 10 个电子与 `restricted:5`。

```json mcp=visualization_molecular_analysis case=native_charges
{"project_root":"/path/to/project","operation":"multiwfn","family":"wavefunction","native_operation":"run","source_path":"water.fchk","resources":{"threads":1,"memoryBudgetBytes":536870912},"parameters":{"kind":"charges","method":"hirshfeld"}}
```

读取 Gaussian FCHK 时，`nuclear-charge` 表示打印核电荷与有序原子、有效芯或电子数不一致。回查 ECP 和原始波函数。全零轨道或不相容的 HF 密度也会阻断分析。即使原子电荷总和符合预期，仍须独立核实轨道能，尤其是自然轨道或外部转换文件。

把 Multiwfn 电荷作为 NMR 归属旁证时，先保留 `multiwfn` 分析报告。加入 `native_assignments`，用光谱输出、波函数与报告的摘要锁定三份材料。零基 `index` 选谱线，一基 `source_index` 选 Multiwfn 原子。元素和原子序号须与 NMR 位点对应，报告会记录原有荷电定义和 e 值。坐标映射仍须由使用者核对，标签按手工归属保留。文件修订发生变化时先复核对应关系。NMR 回包同时保留打印的屏蔽各向异性 ppm。EPR 各向主值与各向同性迹有冲突时，先回查本段张量，即使只请求了各向同性线。[ORCA EPR 输出](https://www.faccts.de/docs/orca/6.1/tutorials/spec/EPR.html)

用 [五谱示例](../chem-gaussian-real-compute-runbook/SKILL.md#末段失败与逐步复核) 回查 ORCA EPR 的 `hyperfine_couplings`。每个原始核编号保留 `A(Tot)` 主值和 `A(iso)`，单位取自 `Raw HFC matrix (all values in MHz)`。若主值迹冲突，回查同一段每核的完整原始表。绘制的 mT 谱线仍为 Zeeman 近似，耦合值亦可在 XLSX 的 Sticks 页回查。[ORCA 超精细耦合示例](https://www.faccts.de/docs/orca/6.1/tutorials/spec/EPR.html)

```json mcp=visualization_molecular_analysis case=pinned_nmr_charge
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"sources":[{"engine":"orca","path":"water-nmr.out","kind":"nmr","method":"B3LYP","basis":"def2-SVP","fwhm":0.1,"element":"H","reference_name":"TMS","reference_ppm":31,"reference_method":"B3LYP","reference_basis":"def2-SVP","expected_sha256":"<日志摘要>","wavefunction_path":"water.fchk","wavefunction_sha256":"<波函数摘要>","assignment_evidence":"同源有序原子","native_assignments":[{"result_path":"water-charges.json","result_sha256":"<报告摘要>","index":0,"source_index":2}]}]}}}
```

若已用 reaction_free_energies 保存单条件热表，可直接按完整物种选取同段 IR。把 reaction_sha256 换成该表保存时返回的摘要。不填 bounds 时，以所选谱来源各构象缩放后振动范围的并集，两端各延伸五倍半高全宽，作为共同采样区间；可显式给出 options.bounds 指定局部窗口。图稿中的 members 保留每个原始模式编号；以 km/mol 列为准，不把 T**2 当作强度。Raman 表中缺行并不代表零活性。检查 omitted 的 unreported_raman_activity 和模式号；缺失 Stokes 范围内的活性时可查看已打印谱线，但不生成加权谱。若热表含多个条件，另需明确 case_ids 和 spectral_case_id，见[多温度 IR 示例](../chem-gaussian-real-compute-runbook/references/workflows.md)。

```json mcp=visualization_molecular_analysis case=thermal_table_ir
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","plot_path":"orca-thermal.plot.json","parameters":{"detail":"compact","ensemble":{"reaction_path":"orca-populations.json","reaction_sha256":"<SHA-256>","species":"reactant","kind":"ir","fwhm":15,"options":{"samples":101,"scale_factor":0.97}}}}}
```

### 已有 xTB 构象候选：将 XYZ 转为 ORCA 输入

下例与 Gaussian 的 `candidate_bohr` 使用同一份水分子 XYZ（Å）。ORCA 输入声明 `Bohrs` 时坐标会换算为 Bohr。核对两边的候选编号、原子顺序和换回 Å 的几何。若同时声明 `Angs` 和 `Bohrs`，先修正关键词。候选编号相同只描述同一组输入几何与电子态，不能用来证明两个引擎共享同一波函数。

```json mcp=visualization_molecular_analysis case=candidate_bohr
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"conformer_inputs","engine":"orca","source_path":"prepare/candidates.extxyz","output_stem":"water-orca","parameters":{"smiles":"O","charge":0,"multiplicity":1,"rmsd_angstrom":0.01,"keywords":"HF STO-3G Opt Bohrs","nprocs":1,"maxcore_mb":512}}}
```

### 波函数交叉检查与热化学复核

用 Gaussian Skill 的 `water_molden` 接续验证 GFN2-xTB 初始优化结构和波函数。把回包中两个实际摘要填入下例。这份水样本的占据数合计 8，最高占据轨道为 `restricted:4`。其他波函数先读取各自的占据数和轨道编号。若继续用 CREST 搜索，需为筛选后的几何重新生成波函数。

```json mcp=visualization_molecular_analysis case=xtb_native_crosscheck
{"project_root":"/path/to/project","operation":"multiwfn","family":"crosscheck","resources":{"threads":1,"memoryBudgetBytes":536870912},"parameters":{"detail":"compact","sources":[{"path":"prepare/xtb/molden.input","sha256":"<wavefunction.sha256>","charge":0,"represented_electron_count":8,"charge_tolerance":0.00001,"charge_method":"hirshfeld","orbital_ids":["restricted:4"],"norm_tolerance":0.05,"grid":{"originBohr":[-6,-6,-6],"axesBohr":[[0.4,0,0],[0,0.4,0],[0,0,0.4]],"dimensions":[31,31,31]},"quality":{"mode":"dimensions","dimensions":[20,20,20]},"geometry":{"path":"prepare/xtb/xtbopt.xyz","sha256":"<wavefunction.geometry_sha256>","max_rmsd_angstrom":0.0001}}]}}
```

逐项核对电荷方案、来源修订、轨道编号及积分网格。分析状态、方法或来源冲突、重复轨道、网格不一致或含非有限数时，回查对应 `checks[].reason`。核实输入和产物版本后重新生成有问题的项目。其余通过的项目保留，`reused_checks` 只计复用，`consistent` 只说明这些检查一致。若涉及构象或方法比较，另核对模型、原子映射与态。

用下例回查水的 HF/STO-3G 热化学，同一来源自参照只检验记账。取优化后热化学段 `Point Group` 行的 `Symmetry Number`，忽略备选 `sn=` 表。可选的正整数 `expected_rotational_symmetry_number` 要与该构象打印值一致。缺失或冲突时先核对几何、同位素和计算设定，按需重算频率。报告保留 `printed_g_hartree` 与 `rotational_symmetry_number`，未知值留空。对称数与构象简并度分别处理。跨引擎 `compare` 要求对应构象的约定一致。

`output_summaries` 中电子能可用时，另查 `evidence.thermochemistry.status`。温度与压力各须唯一且为正，温度要与热化学段标题在打印精度内相符。若 `THERMOCHEMISTRY AT` 标题温度为 `NaN`、星号或缺少 K 单位，即使正文温度正常，也只保留独立核实的电子能，暂停自由能比较。ORCA 可能在 Gibbs 汇总中再次打印总焓，两处须相同。出现 `orca_thermal_temperature_mismatch`、`orca_invalid_thermal_record` 或 `ambiguous_printed_thermochemistry` 时，回查优化完成后的原始热化学段、单位和条件，勿拼接不同温度的记录。

```json mcp=visualization_molecular_analysis case=thermal_source
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"sources":[{"engine":"orca","path":"water.out","level":"FINAL","include_evidence":true}]}}}
```

```json mcp=visualization_molecular_analysis case=water_symmetry
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"reaction_free_energies","engine":"orca","parameters":{"method":"HF","basis":"STO-3G","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1M","include_enthalpy_evidence":true,"species":{"water":{"atomnos":[8,1,1],"charge":0,"multiplicity":1,"role":"minimum","conformers":[{"path":"water.out","degeneracy":1,"expected_rotational_symmetry_number":2}]}},"reactions":[{"label":"self-reference","reactants":{"water":1},"products":{"water":1}}]}}}
```

```json mcp=visualization_molecular_analysis case=native_crosscheck
{"project_root":"/path/to/project","operation":"multiwfn","family":"crosscheck","resources":{"threads":1,"memoryBudgetBytes":536870912},"parameters":{"detail":"compact","sources":[{"path":"water.fchk","charge":0,"represented_electron_count":10,"charge_tolerance":0.00001,"charge_method":"hirshfeld","orbital_ids":["restricted:5"],"norm_tolerance":0.05,"grid":{"originBohr":[-6,-6,-6],"axesBohr":[[0.4,0,0],[0,0.4,0],[0,0,0.4]],"dimensions":[31,31,31]},"quality":{"mode":"dimensions","dimensions":[20,20,20]}}]}}
```

先查 `chem_compute_list_tools(server="visualization", tool="visualization_molecular_analysis", detail="full")`。在 `chem_compute_call_tool` 使用同一 server 和 tool，将项目绝对路径填入下列 arguments。

```json
{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"sources":[{"engine":"orca","path":"run.out","level":"FINAL"}]}}
```

批量时向 `sources` 追加对象，设 `parameters.workers=2`、`detail="compact"`。逐行看 `progress`、`delta`、`status`、`reason`，从 `io` 核对实际读取量。FINAL 需要独立单点或已确认的优化驻点最终能。QM/MM 层级不清时保留阻断。 观察量不能代替科学验收。

普通增长文件自动复核前缀。已经分别保存且核对过的分片可在单个 source 加 `parts=[{"path":"run.out","sha256":"首片完整摘要"},{"path":"next.part","sha256":"次片完整摘要"}]`，按顺序追加，首片与 path 一致。摘要不符时先核对来源。读取期间变化则重试该项，必要时用 `parameters.refresh=true` 冷读复验。

同文件两向 IRC 在 `irc_endpoints` 的 `parameters.sources.forward` 和 `reverse` 填同一路径及各自零基 `segment_index`、`atom_map`。另给反应物和产物极小值、预期键、电荷、自旋、键长倍率和 RMSD 容差。把同一参数对象传给 `reaction_free_energies` 的 TS 构象 `irc`，复核一个虚频及路径起点。

沿用[双向 IRC 身份示例](../chem-gaussian-real-compute-runbook/SKILL.md#scans-and-fragment-spins)，将 `engine` 设为 `orca`，用 `expected_assignment` 锁定端点顺序。约束方向、段不完整或来源摘要变化时查 `failed_source`，准备新路径时保留原输出。

若同一段分别打印正反向 IRC 标题和收敛标志，两向可引用同一个段号。按各向实际原子顺序填写映射，`path_direction` 回指所用分支。可用逐点坐标输出，或 ORCA 6.1 的迭代表和同任务方向轨迹。后者以输出中的 TS 为起点，XYZ 的第 0 帧已发生位移。核对轨迹文件名、逐帧原子顺序、帧数及其与同方向能量表的一致性。遇到 `orca_trajectory_evidence_required` 时，在原始输出旁回收同名前缀的 `_IRC_F_trj.xyz` 或 `_IRC_B_trj.xyz`。切勿混用合并轨迹或另一方向的文件。[ORCA 6.1 IRC 输出说明](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/irc.html)

以下示例读取 `path-forward.out` 和 `path-forward_IRC_F_trj.xyz`，从已收敛方向的末帧生成 Opt/Freq。检查 `source.trajectory` 的摘要及帧数。路径复核时在该方向的来源中用 `expected_trajectory_sha256` 锁定轨迹版本。单方向可先准备端点，判定反应连接关系需要双向和独立极小值。

单向端点准备可在 `prepare` 内同时给出 `expected_sha256`（日志）和 `expected_trajectory_sha256`（该方向 XYZ）。从 `source.trajectory.sha256` 取回轨迹摘要。用 `phase="next"` 时将摘要放在相应的 `paths.forward` 或 `paths.reverse` 内。轨迹缺失、版本不符或迭代能量、能量差、最大绝对梯度及 RMS 梯度数值损坏时，重新回收同一作业的配套文件后再准备。生成输入仍须实际优化和核对端点。

```json mcp=visualization_molecular_analysis case=irc_trajectory
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"orca","source_path":"path-forward.out","output_stem":"minimum","parameters":{"prepare":{"phase":"endpoint","electronic_model":{"method":"HF","basis":"STO-3G","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"nprocs":1,"maxcore_mb":600,"direction":"forward"}}}}
```

```json mcp=visualization_molecular_analysis case=irc_same_job
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"orca","parameters":{"charge":0,"multiplicity":2,"atomnos":[6,8,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"sources":{"forward":{"path":"both.out","segment_index":0,"atom_map":[0,1,2]},"reverse":{"path":"both.out","segment_index":0,"atom_map":[0,1,2]},"reactant":{"path":"reactant.out","atom_map":[0,1,2]},"product":{"path":"product.out","atom_map":[0,1,2]}},"expected_bonds":{"reactant":[[0,2]],"product":[[1,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}}}}
```

从已收敛的 OptTS/Freq 几何生成两份独立 IRC 输入时，用 `irc_endpoints` 的 `parameters.prepare`。填写方法、命名基组、负频阈值（cm⁻¹）、最大迭代数和每核内存（MB）。ORCA 在两向各自计算数值 Hessian。给出 `task_id` 时，将输出路径和 SHA-256 与已收集的父任务核对。返回 `jobs` 后用已有项目 `prepare` 和 `submit` 按任务 ID 操作。单向失败时给 `directions` 只选该向并换新输入前缀。收敛后用 `phase="endpoint"`、`direction="forward"` 或 `"reverse"`，以该方向输出作 `source_path`，生成独立 Opt/Freq。完成极小值频率验证后再做端点匹配及自由能计算。 [ORCA 6.1 IRC 手册](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/irc.html)

分步提供优化和独立频率时，在 `prepare.optimization` 指定优化输出路径与 `max_rmsd_angstrom`。核对原始 `%geom Constraints`、活动约束数和原子映射。若返回 `orca_irc_seed_constraints_require_review`，不要从频率几何直接续接无约束 IRC。先核实原计算的约束和方法，再选择与目标路径相符的驻点。

若已在本项目分析过日志，可将顶层 `source_path`、`segment_index` 换为 `task_id`：`phase=paths`、`next` 取已分析 TS，`phase=endpoint` 取指定方向的 IRC。仅回查任务明确登记的单一项目内日志与分析段，核对文件摘要。多候选或另需轨迹证据时仍显式选择来源。手填路径与任务记录矛盾时先核对任务，不要改名覆盖既有输入。

```json mcp=visualization_molecular_analysis case=irc_prepare
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"orca","source_path":"ts.out","segment_index":0,"output_stem":"path","parameters":{"prepare":{"phase":"paths","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"nprocs":1,"maxcore_mb":250}}}}
```

沿用[方向续算流程](../chem-gaussian-real-compute-runbook/SKILL.md#scans-and-fragment-spins)。ORCA 返回的 `forward` 和 `reverse` 分别生成 `Direction forward` 与 `Direction backward`。已有一向完整时生成该向末点的 Opt/Freq，另外一向独立准备或等待回收。初始 Hessian 在各向重新计算。气相与单行 `CPCM(溶剂)` 输入可自动衔接，额外溶剂或自定义质量块需明确保留原输入设置。独立 OptTS 和 Freq 输出用 `prepare.optimization` 绑定两段几何及原子顺序。

只补反向时，在下例 `prepare` 中加 `"directions":["reverse"]`；反向有失败输出时再填 `paths.reverse` 并加 `"retry_directions":["reverse"]`，另选新 `output_stem`。这是从原 TS 重启，不从半截轨迹续走。失败日志可提供路径和 `expected_sha256`，新输入回执列出 `retry_source`；成功后接到极小值优化仍须明确 `atom_map`。未选方向保留可用证据，不另写输入。省略 `directions` 默认准备双向，`retry_directions` 仅授予重试许可，不限制另一支。

只有一支收齐时，`endpoint_source` 是回收文件，`endpoint_preview` 是单支几何核对，不是双向归属。`terminal_angstrom` 与 `optimized_angstrom` 按统一原子顺序列出各自原坐标，RMSD 经刚体配准。`geometry_only` 未核对预期成键；`geometry_and_expected_bonds_consistent` 表示与预期相符，不能排除另一支也达到同一极小值。冲突的极小值留在 `rejected_minimum`，不传给下游。只有 `endpoints_matched` 才确认双向匹配。

```json mcp=visualization_molecular_analysis case=irc_next
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts.out","segment_index":0,"output_stem":"next","parameters":{"prepare":{"phase":"next","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"irc":{"charge":0,"multiplicity":2,"atomnos":[6,8,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"expected_bonds":{"reactant":[[0,2]],"product":[[1,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}},"paths":{"forward":{"path":"forward.out","atom_map":[0,1,2]}},"nprocs":1,"maxcore_mb":250}},"engine":"orca"}}
```

反应对账：重开报告后看 `reactions[].balance.terms` 或导出 XLSX “Reaction terms”，用条件 ID 和物种名在 “Conformers” 回查全部构象的原始日志、段号、能量和权重。普通方程反应物系数为负、产物为正；`included_standard_shift_kj_mol` 是自由能中已包含的标准态改变量，不要再加一次。声明的元素数（键为原子序数）和电荷差不是实际验证结果；被拒绝的反应留存原声明与已知物种读数，不给出带符号能量。缺失焓不填 0。交换反应的分子项不含外部储库，完整的绝对循环另看 `cycle_delta_g_ev`、电子/质子数和参考值；缺少实验参照时不能由此冒充实测电势。

同一反应的溶剂核对：`conditions.environment` 与 `solvation_model` 是声明；`route_corrections` 和 `solvation_keywords_by_species` 只列日志中可见的模型关键词，不证明全部介质设置相同。一个物种的构象或同一步的参与物（包括 TS 和交换参照）不能把 CPCM、SMD 混算。不同介质或理论层级请分列 `cases` 独立核算；未参与本式的物种不改变本式判定。

若两端各按一个整体计算，且 TS、反应物与产物各采用一个驻点，可在 `phase="next"` 明确给出热条件和三处简并度。要看实际的 IRC 电子能记录，在 `irc_endpoints`（直接核对或 `prepare.phase:"next"`）加顶层 `plot_path:"irc-iterations.plot.json"`。需明确模型，两向 ORCA 6.1 迭代表均与对应轨迹 XYZ 核对、端点匹配。图中每支各自从 **已位移的第 0 点** 开始：横轴是分支内的迭代号，不是反应坐标；纵轴是表中原始电子能 Eh，不是相对能、Gibbs 能或势垒。不画推断的 TS 能量，不连成路径。缺少一侧的表时检查 `plot.status` 与 `reason`，端点匹配本身不能补点。用 `visualization_scientific_plot` 的 load 查看点记录、源摘要，或将后续反应表导出 XLSX，按 “IRC iterations” 核对原表和 XYZ 标题的两个能量、XYZ 帧与含起始几何的路径帧编号。

已得到 `endpoints_matched` 时，可把返回的 `irc` 原样作为 `irc_endpoints.parameters` 再核对，不带 `prepare`，无需重写输入。即使端点是单独的 Opt、Freq 也保留嵌套的 `optimization` 和几何容差；只核对两支和端点，不能代替 TS 与势垒核验。

复查某个 IRC 点时，在 `irc_endpoints` 直接核对或 `prepare.phase="next"` 时另加同级参数 `parameters.path_scene={"direction":"forward","path_frame_index":1}`，明确电子模型。四份证据匹配后，用 `path_scene.document` 作为 `save` 的文档，随后按路径 `render` 查看所选帧或 `animation` 查看该方向。帧 0 是日志起始几何，不据此认定为 TS；按 `source.path_frames` 对应打印点号。坐标用 Å，已按 `atom_map` 排列。末帧是 IRC 末点而非另行优化的极小值；另一支单独选 `reverse`，不拼接、不插值。图上迭代 0 对应场景帧 1，按点记录中 `path_frame_index` 取帧；重新核对时沿用原文件及轨迹的摘要锁。

仅在 `endpoints_matched` 后，将返回的 `reaction_request` 原样作为本工具的下一次输入。它锁定三处驻点、两向路径与原子映射，不预判热化学合格。逐项检查温度、标准态、虚频及正逆势垒；如需以虚频矢量验证起步方向，在 `thermal` 显式指定 `irc_min_abs_mode_overlap`，没有位移证据时不应报告势垒。分离反应物、不同化学计量或多构象集合须分别建模。

`write_stationary_xyz=true` 另在项目内写入三份带电荷、多重度与来源摘要的 ExtXYZ，路径见 `structures`。两端是经核验的优化极小值，不是 IRC 的末步坐标。只需热表时可省略该选项。

只有 TS 候选优化结果时，先用 `output_summaries` 的 `include_thermal_sources:true` 核实来源。把 `thermal_source` 完整填入下例 `optimization`，另指定独立频率几何匹配容差 `max_rmsd_angstrom`，同步路径与段号。输入保留原子打印顺序、电荷、多重度和支持的溶剂，不假设成键或复用轨道。此时仅生成独立频率输入，尚不能认定为 TS。

```json mcp=visualization_molecular_analysis case=irc_opt_frequency
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts-opt.out","segment_index":0,"output_stem":"split-orca","parameters":{"prepare":{"phase":"frequency","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"irc":{"atomnos":[8,6,1],"charge":0,"multiplicity":2},"nprocs":1,"maxcore_mb":250,"parent_atom_map":[1,0,2],"optimization":{"path":"ts-opt.out","segment_index":0,"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000","expected_segment_sha256":"0000000000000000000000000000000000000000000000000000000000000000","max_rmsd_angstrom":0.001}}},"engine":"orca"}}
```

若 IRC 端点也只有优化，在下例 `prepare.minima.product` 或 `reactant` 仅传 `optimization` 和公共顺序到打印顺序的 `atom_map`。核对端点结构后将只生成缺失的 Freq，保留已有优化。将返回的 `jobs[].review_source` 加实际输出路径，交给 `output_summaries`。把新 `thermal_source` 合并到对应端点（保留嵌套 `optimization`）；对 TS 则用其 path、segment_index 更新顶层 source_path、segment_index，其余锁定字段放 `prepare`，保留优化引用，转 `phase:"next"`。不接受改段、改标题或优化后另一个构象。

```json mcp=visualization_molecular_analysis case=irc_barrier
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts.out","segment_index":0,"output_stem":"next","parameters":{"prepare":{"phase":"next","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"irc":{"charge":0,"multiplicity":2,"atomnos":[6,8,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"expected_bonds":{"reactant":[[0,2]],"product":[[1,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}},"paths":{"forward":{"path":"forward.out","atom_map":[0,1,2]},"reverse":{"path":"reverse.out","atom_map":[0,1,2]}},"nprocs":1,"maxcore_mb":250,"minima":{"reactant":{"path":"reactant.out","atom_map":[0,1,2]},"product":{"path":"product.out","atom_map":[0,1,2]}},"write_stationary_xyz":true,"thermal":{"label":"transfer","temperature_k":298.15,"reference":"1atm","target":"1M","degeneracies":{"reactant":1,"ts":1,"product":1}}}},"engine":"orca"}}
```

在同一路径比较高层级单点校正时，保留 `thermal` 并声明 `prepare.single_point_model`。下例水溶液中三份驻点、两条 IRC 的输出均按 C/O/H 打印；公共顺序为 O/C/H。请按实际原子顺序、方法、溶剂和 RMSD 容差修改。仅在端点、热表和所声明核验均通过时生成独立 SP 输入，不提交、不续用轨道。

```json mcp=visualization_molecular_analysis case=irc_composite
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts.out","segment_index":0,"output_stem":"correction-orca","parameters":{"prepare":{"phase":"next","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"Water","solvation_model":"CPCM"},"min_imaginary_cm1":50,"max_steps":30,"irc":{"charge":0,"multiplicity":2,"atomnos":[8,6,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"expected_bonds":{"reactant":[[1,2]],"product":[[0,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}},"paths":{"forward":{"path":"forward.out","atom_map":[1,0,2]},"reverse":{"path":"reverse.out","atom_map":[1,0,2]}},"nprocs":1,"maxcore_mb":250,"minima":{"reactant":{"path":"reactant.out","atom_map":[1,0,2]},"product":{"path":"product.out","atom_map":[1,0,2]}},"write_stationary_xyz":true,"thermal":{"label":"transfer","temperature_k":298.15,"reference":"1atm","target":"1M","degeneracies":{"reactant":1,"ts":1,"product":1}},"single_point_model":{"method":"MP2","basis":"def2-TZVP","environment":"Water","solvation_model":"CPCM","max_rmsd_angstrom":0.001},"parent_atom_map":[1,0,2]}},"engine":"orca"}}
```

检查 `single_points.status` 与 `jobs`。回收后，把每项 `review_source` 加入 `output_summaries.parameters.sources`，补上实际 `path` 和所选 `segment_index`，设 `include_thermal_sources:true`。将各行 `thermal_source` 按 job 的 `role` 填回上例的 `prepare.single_points`（`reactant`、`ts`、`product`），不手抄能量。仅缺项会再次给出输入，混用标题或来源应重审。齐全后用返回的 `comparison_request` 调用本工具。基准 `thermal` 与校正 `corrected` 各自计算；只对完全相同的热源、路径与条件，按 G + E(SP) − E(原) 比较。XLSX 的 Comparisons 页和 `comparisons` 返回反应差值变化与正、逆势垒变化，均为校正减基准，单位 kJ/mol。核对 `runs` 各项状态，`ready_for_comparison` 本身不是计算结果。

将 `comparison_request` 加顶层 `plot_path:"barriers.plot.json"` 和 `parameters.plot_reaction:{"label":"transfer","compare":["thermal","corrected"]}` 可并排重开两套 Gibbs 台阶。各自以本组反应物为零，非连续 IRC；左蓝、右橙，差值均右减左。若要比同端点的两个 TS，将两份 `reaction_request` 的 engine 与 parameters 原样放入 `cases`，分别加 id 为 A、B，使用 `parameters.compare:[["A","B"]]` 和 `parameters.plot_reaction:{"label":"transfer","compare":["A","B"]}`。仅比较已核对为同一反应、同一模型且共用两端构象与来源的路径。不同端点仍可能返回净反应差，但不据此归因于过渡态或画双路径图。用 `visualization_scientific_plot` 的 load 和 export 查数值、输出 SVG。

若 `phase:"next"` 的方向行出现 `irc_terminal_connectivity_mismatch`，按公共原子序检查 `terminal_bonds` 与 `expected_bonds`。方向标签不代表反应物或产物。两端恰好对调时只建议 `assignment_candidate`，不会交换方向或写错误的优化输入。确认编号、成键阈值和反应定义后才用该建议更新 `prepare.irc.expected_assignment` 并重新调用；两向回到同一侧时不推断分配。此筛查不替代最终优化、频率、立体化学与 RMSD 复核。

从已复核的虚频分别试做正、负位移的极小值优化时，先 `import` 配套的 `.hess`，并核对同一 TS 输出，再 `vibration` 查看最后一帧的目标位移。将场景的 `source` 整体填入 `mode_review`，也可用下文 `vibration_request` 回读场景的 `source`。按实际 TS（及伴随文件）摘要、段号、溶剂和原子映射替换下例，不要手造标题或沿用示例索引。

```json mcp=visualization_molecular_analysis case=mode_seeds
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts-water.out","segment_index":0,"output_stem":"water-check","parameters":{"prepare":{"phase":"mode_seeds","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"Water","solvation_model":"CPCM"},"irc":{"atomnos":[8,6,1],"charge":0,"multiplicity":2},"nprocs":1,"maxcore_mb":250,"parent_atom_map":[1,0,2],"min_imaginary_cm1":50,"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000","mode_review":{"analysis_id":"analysis.0000000000000000000000000000000000000000000000000000000000000000","mode_index":5,"frequency_cm1":-100,"amplitude_angstrom":0.1,"unit":"angstrom","frame_index":0,"displacement_convention":"cartesian"},"irc_mode_source":{"path":"ts.hess","expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}},"engine":"orca"}}
```

位移采用与场景一致的最大单原子笛卡尔位移，按 Å 计；实际坐标重新从锁定的模式计算。检查 `jobs[].sign` 和输入，再按各自 `review_source` 配合输出路径复核优化与频率。± 只是本征向量两侧，**不代表** forward/reverse 或反应物/产物，不替代 IRC 验证；这一步不生成势垒。

在 `phase:"next"` 中，若 TS 和两向 IRC、极小值分别有已分析且唯一的登记输出，可直接用顶层 `task_id` 代替 TS 的 `source_path`，给 `prepare.paths.forward` 等项用 `{"task_id":"irc-forward","atom_map":[0,1,2]}` 代替手抄文件名。`prepare.minima.reactant`、`product` 同理；映射和端点身份仍由你核对。没有完成回收/分析的分支保持等待。需要从多个文件或多个段中另选时，显式核对 `path`、`segment_index` 和来源锁；不自动选最后一项，不根据任务名推断构象。

若已有双向 IRC，核对位移后优化出的极小值确属路径两端时可复用，不用再次优化。将各 job 的 `review_source`（保留 `atom_map`、`include_evidence:true` 与 `candidate_id`）补实际 `path` 和 `segment_index`，送入 `output_summaries.parameters.sources` 并设 `include_thermal_sources:true`。按**复核后的分子身份**把每行 `thermal_source` 原样给 `phase:"next"` 的 `prepare.minima.reactant` 或 `product`。标题和段号不符、原子映射无效时停下复核；还需通过两向 IRC 端点、电子态、频率与最终热表检查。只有位移优化结果不能证明路径。

若希望在端点优化前核对方向，沿用上例 `phase:"next"`，去掉未回收的 `minima` 项并显式给出 `thermal.irc_min_abs_mode_overlap`（例如 0.90）。单侧路径尚缺时只准备缺的 IRC，另一侧显示 `awaiting_opposite_irc`。两向均有时，先核对首步沿虚频位移引起的原子对距离变化是否反向。成功后在 `mode_check.signed_overlap` 查看有符号重叠，并用顶层 `vibration_request` 回看位移；同向或位移来源无法确认时不会生成端点优化或频率输入。正负号取决于本征向量约定，不能代替最终端点匹配。未声明重叠阈值仍按独立分支接续。

在 `thermal` 明确设 `irc_min_abs_mode_overlap` 并通过两向首步核对后，可将热表 TS 构象行的 `vibration_request`（XLSX 的 Conformers 页同名 JSON）作为本工具参数直接回读位移动画，仅按需改 `parameters.amplitude_angstrom` 和 `frame_count`。热表 `imaginary_modes.mode_index` 索引已去掉刚体模式的频率表，**不是**原文件的位移列号。以 `irc_mode_alignment.source_mode_index` 和场景 `source.mode_binding` 复核实际模式、排序和来源；正负位移本身不定义反应方向。无唯一位移、受限 TS、缺模式时不生成对应请求；来源变更需重做热表。原 `document`/`path` 入口仍按文件数组零基取模式。

将返回的 `reaction_request` 原样用于 `visualization_molecular_analysis`，另加顶层 `plot_path:"transfer.plot.json"` 与 `parameters.plot_reaction:{"label":"transfer"}`。多条件 `cases` 必须在 `plot_reaction` 内指定 `case_id`。用 `visualization_scientific_plot` 的 `load`、`export` 打开或导出图。台阶以反应物系综 Gibbs 自由能为零，单位 kJ/mol，仅表示离散驻点，不是 IRC 电子能曲线。无 TS 的反应仅绘两端；反应不完整时查 `plot.reason` 与构象明细，不补点。

若 TS 输出能核实收敛、频率和热化学，但没有可用的振动位移，先按 `hess_modes` 导入该次计算的 `ts.hess`。核实来源后，在上例 `prepare.thermal` 里同时给 `irc_min_abs_mode_overlap` 和 `irc_mode_source={"path":"ts.hess","expected_sha256":"实际的 document.source.sha256"}`。返回的 `reaction_request` 会固定 TS 输出的文件摘要和段号；直接构造反应请求时须在 TS 构象填写这两项和 `irc_mode_source`。

只接受电荷、多重度、原子顺序、打印质量、坐标与完整振动频率序列可核对的配套文件。非占位温度和电子能不得矛盾。`.hess` 只提供位移，不补缺失的收敛、频率或自由能证据，也不能覆盖输出中相反的起步方向证据。核查 TS 行 `irc_mode_source` 及 `irc_mode_alignment.signed_overlap`，两向应异号。若文件缺少必需证据，回收完整频率输出。

同一温度的 ORCA 同位素案例可复用 [IRC 同位素速率示例](../chem-gaussian-real-compute-runbook/SKILL.md#scans-and-fragment-spins)。检查每个方向与端点输出的同位素质量。已打印 QRRHO 时保留原修正，避免重复应用熵频率下限。

使用 OptTS 和 `Calc_Hess true` 时，起始 Hessian 可能另带一套热化学。反应计算只取优化收敛后与最终频率对应的一套数据。遇到 `orca_negative_rotational_entropy` 先检查线性、点群、转动常数和振动模式数。方向身份仍可单独核对。若预期为线性分子，按共线初猜独立优化并复核 3N−5 个模式。跨引擎比较时逐向检查成键关系，两个引擎的正向不一定落在同一个极小值。查看 cclib 收敛数组时，`null` 表示该步缺少可用数值。[ORCA 6.1 热化学](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/thermochemistry.html)

默认使用经典 Eyring。显式选择 `rate_model="wigner"` 时，每个 ORCA TS 构象需要完整频率、一个负虚频和独立双向 IRC。有效因子按该同位素同温度的 TS 构象 Gibbs 自由能和简并度加权。工具上限为 1000 cm⁻¹ 和 `h*c*100*abs(nu_imag)/(k*T) <= 2`，其中 `c` 用 m/s。检查 `wigner_boundary`、每个构象的源段，以及正逆速率的共同修正因子。缺证或超界时按比较项的 `reason` 核对频率、IRC 和端点并重新生成报告。弱隧穿的低阶近似及回包字段见 [Gaussian/ORCA 共用速率说明](../chem-gaussian-real-compute-runbook/SKILL.md#本地分子轮询与恢复)。

```json mcp=reaction_profile_isotope_rates case=irc_isotopes_wigner
{"server":"reaction-profile","tool":"reaction_profile_isotope_rates","arguments":{"molecular":{},"rate_model":"wigner","wigner_max_imaginary_cm1":1000,"wigner_max_dimensionless_frequency":2,"pairs":[{"numerator":"light","denominator":"heavy"}]}}
```

Multiwfn 先用 `operation="capabilities"` 核对后端。若发现程序但 `configured=false`，核对本机 MCP 进程的 `CHEM_COMPUTE_MULTIWFN_EXECUTABLE`。小样例使用 `operation="multiwfn"`、`source_path`、`resources={"threads":1,"memoryBudgetBytes":536870912}`。规范闭壳层 FCHK 用 `family="reactivity"`、`native_operation="run"`，确认 condensed 可用后再引用冻结轨道 Hirshfeld 指标。ESP 用 `surface/analyze` 与 `parameters={"function":"esp","isovalue":0.001,"quantitativeGrid":{"mode":"spacing","spacingBohr":0.5}}`。RDG 用 `interaction/generate` 与 `parameters={"method":"rdg","fragments":[],"quality":{"mode":"dimensions","dimensions":[20,20,20]}}`。程序从私有工作目录按短文件名读取已核验的波函数副本，项目路径或证据根可以较深。网格仅供试跑。将返回的分析对象作为 `export_data` 的 document，指定 `format="xlsx"` 和新 output_path，三维场保留原 Cube 和 SHA-256。

```json mcp=visualization_molecular_analysis case=native_rdg
{"project_root":"/path/to/project","operation":"multiwfn","family":"interaction","native_operation":"generate","source_path":"water.fchk","resources":{"threads":1,"memoryBudgetBytes":536870912},"parameters":{"method":"rdg","fragments":[],"quality":{"mode":"dimensions","dimensions":[20,20,20]}}}
```

### 末段失败与逐步复核

用 `visualization_molecular_analysis` 的 `output_summaries`，传 `parameters={"sources":[{"engine":"orca","path":"water.out","level":"FINAL"}]}`。批量时追加 sources。末段失败可在单项加 `segment_index=0` 回查首段，历史成功不代表重启成功。文件替换后可在 parameters 加 `refresh=true` 强制复核。

约束扫描先看 `progress.scan_energy_count` 与 `last_confirmed_scan_point`。若该点的标题附有坐标，`coordinates` 保留打印原子序号及单位，键长为 Å，角度和二面角为度。扫描段返回 `orca_relaxed_scan_requires_point_qualification` 时，结合项目设定的网格核对每点的收敛与能量。

已登记的远端原生任务按任务卡 `next_call` 查状态。确认成功结束后，用原任务的输出范围回收并解析。设置 `stop_after="collected"` 时仅回收。回收不完整时先按原范围补齐。若遇到 `collected_output_identity_required`，先用 `chem_compute_project_collect` 设置 `execute=true, parse=false`，确认输出哈希后对同一任务调用 `chem_compute_project_analyze`。复用解析结果仍会核对文件身份，`analysis_reused` 不表示本次重新下载过文件。

用 `.hess` 中的频率核对 `.out` 的模式编号和打印精度。预览从末帧恢复时用 `chem_compute_project_recover`，设置 `recovery_mode="final_geometry", execute=false`，核对新目录和父任务身份。

单个 `.hess` 先以 `operation:"import", engine:"orca", source_path:"spectral.hess", output_path:"spectral.json"` 保存。下例读回 Raman，峰位按 0.97 显示，Stokes 权重仍取未缩放频率；展开图稿的 `source.spectrum_parameters.raw_sticks` 核对原始活性与去偏振比。用 `export_data` 导出 XLSX 后查 Sticks、Processing 和 Omitted。换成 `ir` 仅需 fwhm、samples、scale_factor；图稿的 `raw_sticks` 保留 km/mol 和原波数，后续 `process` 从原值重新缩放。缺失活性不按零补；只打印跃迁偶极矩平方不能当 km/mol。

```json mcp=visualization_molecular_analysis case=hess_raman
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"raman","path":"spectral.json","parameters":{"scale_factor":0.97,"fwhm":15,"samples":101,"laser_wavelength_nm":532,"temperature_k":298.15,"activity_convention":"static"},"plot_path":"raman-single.plot.json"}}
```

核对 UV-Vis 时在 `spectra_batch` 选择 `kind:"uv_vis"`。振动频率的 `scale_factor` 不适用，请省略。FWHM 始终以 eV 指定；`options.axis:"nm"` 默认仍显示 f/eV，只有 `wavelength_density:true` 才用雅可比转为 f/nm。离散跃迁的振子强度不乘雅可比。图稿 `source.spectrum_parameters.raw_sticks` 留有原根编号、能量和强度；`printed_wavenumber_cm1` 仅在确有打印值时提供。导入的 cclib 文档没有打印根编号时，使用数组索引并保留输入 `energy_cm1`。

重画已保存的 `spectra_batch` 时，`load` 原报告，取回执 `uv_template`，按原始零基 `case` 选取 `parameters.cases`，补上 `axis`（eV 或 nm）、`fwhm`（eV）、可选的 `bounds`、`samples`、`wavelength_density`，另给新 `plot_path` 和 `output_path`。由存档跃迁按统一设置重新展宽，支持 compact 和原先不同坐标轴的行。不重读日志，不对原归一化曲线插值。原始 UV 表使用电偶极振子强度，显示归一化不改变棒线的 f。

跨条件比较在 `parameters.comparisons` 给如 `[{"left":0,"right":1,"root_pairs":[[2,1]],"assignment_evidence":"填实际独立指认证据"}]`。这里指定**打印根编号**，不是旧 `pairs` 的列表索引；不按编号推断同一激发态。导出 XLSX 后看 `Aligned lines` 的右减左能量、计算波长及 f 差。新解析的 `UV components` 保留打印轨道标签、方向及带符号系数；ORCA 若可唯一匹配同一步的态还列出打印权重。只展示有证据的行，不把系数当百分比，不从旧存档的单一主组态反推。

**从频率清单查看虚频。** 在 `output_summaries.parameters` 加 `"imaginary_review":true`。在 `rows[].imaginary_review.modes` 或 XLSX 的 Imaginary review 页选择负频对应的 `vibration_request`。若 ORCA 日志没有位移表，可在来源项给配套 `mode_source:{path,expected_sha256}`（.hess）；不猜文件。各模式按最大原子笛卡尔位移归一化，`leading_atoms` 同时列场景与原日志的零基索引。动画默认最大位移 0.1 Å，不是动力学轨迹，也不证明得到过渡态。没有可读位移不能当成没有负频。

要从复查过的场景试调结构，保持正振幅、帧数为 4 的倍数，`export_data` 指定 `format:"xyz"`、`parameters:{"mode_extrema":true}`，生成正负两个试探构型。沿用回包的 `candidate_preview_template`，补充引擎、结构 SMILES 和 RMSD 阈值，复查连接关系和电子态后再选帧准备独立优化。不自动运行或计入热力学集合。

**只需从优化后的代表结构写 NMR 输入？** 在 `optimization_review` 对应引擎的选项（或直接给 `conformer_inputs` 的 `optimization_source` 同级参数）声明 `"followup_kind":"nmr"`、电荷 `charge` 和多重度 `multiplicity`，删除 `single_point_model`。核对选定构象后仍按原方法传 `optimization_selection`。只写同层级的独立 NMR 输入，不重复生成频率或高层级单点文件，不投递。拿到输出后，将候选的 `review_sources.nmr` 作为 `spectra_batch` 的来源项，补入结果文件或任务、明确允许的 `max_rmsd_angstrom`、元素、展宽及参考物。保留原优化日志和输入；会复核摘要、标题、路由、电子态和坐标。普通谱线的 `atom_index` 对应 NMR 输出，`optimization_atom_index` 对应原优化日志，均从零计。该检查不代替核种、电子结构及参考物适用性判断，尤其开壳层体系不能仅凭屏蔽差作实验位移指认。

**从任务列表直接读谱。** 对 `chem_compute_project_tasks(view="results")` 中已分析、只有一份登记日志的任务，在 `spectra_batch.parameters.sources` 的该项用 `task_id` 和该行的 `analysis_id` 代替手填引擎、路径和作业段。仍须给出 `kind`、`method`、`basis`、`fwhm` 及相应谱种参数。例如手填参考的 NMR 需指定 `element` 和同层级的 `reference_name`、`reference_ppm`、`reference_method`、`reference_basis`。核对结果行及 XLSX 的 Spectra 页中任务、实际日志摘要和作业段；来源冲突或日志改变时该行会被阻止，不改读手填路径。独立手动来源不要附任务号。此步骤不把独立谱线作业认作频率作业，也不自动分配热权重。

**用计算过的标准物代替手填参考值。** 保留样品的 `element`、`method`、`basis` 和 `reference_name`，删去 `reference_ppm`、`reference_method` 和 `reference_basis`。例如样品项增补 `"isotope":"1H","environment":"gas","reference_source":{"task_id":"standard","analysis_id":"实际分析标识","atom_index":1,"isotope":"1H"}`。也可把参考任务的两个标识换为项目相对 `path`、`expected_sha256` 和 `segment_index`。两侧同一引擎，限相同且明确回显的单条 NMR 路由；溶液分别写明 `environment`（溶剂名）与 `solvation_model`（模型），若有多组屏蔽表，在相应来源显式填 `sample_index`。原子、段及表均从零编号。只采用指定的一个参考核，不替用户判断等效性、平均或确认同位素；同位素是使用者对该元素所选位点的声明，混合标记需另行核对。对照 `experimental` 时要填写一致的 `isotope` 和样品中从零开始的整数 `atom_index`，残差为计算值减实验值。使用 δ = σ参考 − σ样品（ppm），查看 `nmr_reference`、`sample_shieldings`、XLSX 的 NMR shielding 页和图稿参数；标准物不匹配时不能把样品原始屏蔽当成位移。

**多构象快速交换 NMR。** 仅当实验时间尺度上这些构象快速互换、且可逐一指认同一核时使用。把每个构象的 `review_sources.nmr` 补入各自日志或已分析任务，声明相同的元素、同位素（如 `"element":"H","isotope":"1H"`）、参考及线形，作为 `spectra_batch.parameters.sources`。用已经验收的 `ensemble_only` 热表，增加同级 `"weighted":[{"reaction_path":"pop.json","reaction_sha256":"热表摘要","species":"A","nmr_exchange":"fast","confirm_site_order":true}]`。多温度报告另给 `case_id`。程序按各自的共同优化段配对，不按日志顺序。若无法确认对称核跨构象的归属，不要给确认；不自动等效化或推断交换快慢。

**从已有 NMR 批次同时导出表和图。** 对各行均可用的 NMR 归档执行 `load`，沿用 `nmr_export_template`，补上不同的新 `output_path`（XLSX）与 `plot_path`（可编辑图稿 JSON）。按需求选 `parameters.plot_series="sources"`（各样品）或 `"weighted"`（已算好的加权组）；后者不会重算布居或擅自切到快速交换。保留模板摘要。用 Archive 页和图稿的 `source.spectrum_parameters.archive_source` 对账；源谱点号按原日志零基原子索引，快速交换谱按热表图的零基原子索引，跨构象查 NMR contributions，不按行号配对。图稿区分用户声明的模型与日志 route；手填参考不代表验证过标准物。compact 只按原设置恢复曲线采样并核对完整分析身份，不重新读日志。

外部 NMR 日志没有 `nmr_followup` 时，各源还需 `expected_sha256` 或已分析任务及明确的 `environment`。在加权项的 `members` 逐一给 `{"case":1,"conformer":0,"atom_map":[0,2,1],"max_rmsd_angstrom":0.001}`（示意，映射为**热表分子图顺序→该 NMR 输出原子编号**，零基），复核原频率结构。每核先按热表占比平均各向同性屏蔽，再用参考屏蔽减去均值，最后展宽。加权项中的 `experimental` 按图中核编号匹配，残差为计算减实验。提供 `plot_path` 生成可编辑谱图；用 `export_data` 导出 XLSX，在 `NMR averages` 看位移与屏蔽（ppm），`NMR contributions` 及 `Weighted members` 对账。原同源加权叠谱不是快速交换模型。

在 `spectra_batch` 按 `sample_index` 选步，检查起止行。下例读取项目内 ORCA 6 电偶极吸收表，保留初态和根编号。eV 与 cm⁻¹ 相互冲突、初态混合或谱线行不完整时，核对对应日志段后重试。展宽为 0.1 eV。

`printed_wavenumber_cm1` 保留原表的波数，可在 XLSX 的 Sticks 页与原始波长、振子强度及 eV 值交叉核对。用热化学结果加权时，程序以给定温度、简并度和 G 复核布居。Raman 展宽的强度温度须与所选布居温度一致。

正常终止行之后若出现新的能量、振动、吸收、NMR 或 EPR 表，且没有明确的新作业边界，谱线解析会返回 `orca_spectral_data_after_termination`。保留当前作业末段，另用独立段回查新增数据。

```json mcp=visualization_molecular_analysis case=uv_vis
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"sources":[{"engine":"orca","path":"run.out","method":"B3LYP","basis":"def2-SVP","kind":"uv_vis","fwhm":0.1,"expected_roots":[1,2]}]}}}
```

ORCA 4.2 的 Raman 表可按打印模式号回读 `Activity`（Å⁴/Da）和 `Depolarization`（无量纲）。`Sticks` 页保留原值，展宽仍由激光波长和温度决定。若同一日志的 IR 表只打印 `T**2`，该行返回 `orca_ir_reports_transition_moment_squared`。需比较 km/mol 时，使用打印了该单位的 `Int` 列。旧 UV-Vis 表的 `spin forbidden (mult=3)` 保留零振子强度和三重态标签，NMR 表按 ppm 列和指定参考物换算。[公开 ORCA 4.2 样本](https://github.com/cclib/cclib-data/tree/master/ORCA/ORCA4.2) · [ORCA 振动光谱文档](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/vibrations.html)

```json mcp=visualization_molecular_analysis case=legacy_raman
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"cache_projections":true,"sources":[{"engine":"orca","path":"orca.out","method":"B3LYP","basis":"STO-3G","kind":"raman","fwhm":10,"options":{"temperature_k":298.15,"laser_wavelength_nm":532,"activity_convention":"static"}},{"engine":"orca","path":"orca.out","method":"B3LYP","basis":"STO-3G","kind":"ir","fwhm":10}]}}}
```

确定振动或磁谱的线数时，可用 `expected_stick_count` 复核实际返回的线数。需要同时复核 IRC 和极小值的方法时，在 `irc_endpoints` 加 `parameters.electronic_model`，显式给出 `method`、`basis` 和 `environment`。逐点核对 `IRC STEP n` 或 `IRC POINT n` 到下一点或收敛标志之间的坐标，并确认首个点之前有起始几何。缺向或缺帧时按 `recovery` 定位角色，使用该角色的输入或输出恢复。两向都满足方可比较端点。

终止行后如出现另一组 `Total Charge` 或 `Multiplicity` 状态行，但未见可识别的作业边界，先核实是否追加了残缺输出。阻断时不要沿用上一轮显示的能量，回收完整输出后再查。

```json mcp=visualization_molecular_analysis case=poll
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"detail":"compact","sources":[{"engine":"orca","path":"poll.out","level":"FINAL","include_evidence":true}]}}}
```

用此例复查增量或重启输出。正常终止后又出现温度、压力或热化学记录时，先查作业边界，取得完整输出后再读。末行损坏会给出 `orca_invalid_thermal_record`，不能沿用更早打印的 Gibbs 能量。优化前的 Hessian 与优化后的频率分开核对。若收敛后仍有多套频率表，`ambiguous_orca_vibration_blocks` 提示需定位目标几何的单独频率计算，不能仅用最后一表判断极小值或过渡态。

最终能量通过段级校验后，`evidence` 给出同段的末帧和振动观察。原子顺序、虚频与科学验收仍按对应项目核对。`full` 回查可绑定 `expected_segment_sha256`，已变更的段将阻断。批次中单项读量超出 `read_budget_bytes` 时，检查其他条目并单独复跑该项。

同一段同时出现正常终止和异常退出或 SCF 未收敛标记时，能量摘要与光谱分析均不能采信该段。先按作业边界拆分重启日志。遇到频率行损坏、模式编号跳号或 IR 模式重复时，复查完整的 `.out` 和同一计算的 `.hess`，保留可单独核验的能量。

用 `export_data` 导出完整摘要到 XLSX，可在 Geometry 和 Vibrations 页按 `output` 行号回查坐标、频率与 IR 强度。振动行号相对于所选段，频率和末帧分别取各自最后可读的记录。Multiwfn 自动产物目录在缓存重建时保留已有版本。若原生日志内容改变，新的路径包含内容摘要，按返回的路径和 SHA-256 回查。

用 `io.read_bytes` 和 `io.final_review_bytes` 区分总源读取与审查重读。`io.inline_review_bytes` 统计随源读取一并审查的字节，包含随后被重启替换的旧段。正常结束后出现新的 IRC 点或能量、且无作业边界时，确认是否拼接了另一份输出再重查。收到 `compressed_log_requires_plain_text` 时，给该行改填同一日志的解压文本，单独重跑。混合引擎分页、失败重试和变化行导出沿用[分子轮询示例](../chem-gaussian-real-compute-runbook/SKILL.md#末段失败与逐步复核)。

`evidence.thermochemistry` 保留当段打印的 K、atm 及 Eh。温度、压力、焓或 Gibbs 自由能缺项时检查 `partial`。出现多套热化学块或同一字段有冲突时检查 `ambiguous_printed_thermochemistry`。扫描只在进度中显示已收敛点，整段 FINAL 仍需独立能量的证据。

遇到 `orca_log_contains_gaussian_output` 时检查文件归属，分别用对应引擎读取独立日志。若热化学打印齐全但 `qualification_blockers` 含 `vibrations_unavailable`，保留电子能，打印的自由能仅供回查，继续核实同一驻点的频率证据。

`poll` 示例中的 `evidence.thermochemistry.rotational_symmetry_number` 读取热化学段 `Point Group` 行的无量纲对称数。后续 `sn=` 表列出不同假设下的转动熵，不能据此选值。若出现 `orca_invalid_rotational_symmetry_number`，保留已打印的 G，检查原始输出中冲突或损坏的行。跨引擎比较先核实对称数和准谐振子设置。

若热化学块的 `Electronic energy` 或由 G 和 `G-E(el)` 还原的电子能与同段最终能量相差超过 0.000002 Ha，会报告 `orca_thermal_electronic_reference_mismatch` 或 `printed_gibbs_correction_mismatch`。可继续查看独立电子能，核实优化后的热化学段、单位及更正来源后再用于自由能或 IRC 端点分析。接收 xTB 构象前也要核实[物种与排除帧](../chem-gaussian-real-compute-runbook/references/workflows.md)，原生帧的 `spin` 在此工作流中表示多重度。

[ORCA 4.0 HF 算例](https://github.com/cclib/cclib-data/blob/fe0f0f7fa4a36e3693a6ec36c5ce6250627bd7cf/ORCA/ORCA4.0/hydrogen_fluoride_usesym_anfreq.out)的 `Final Gibbs free enthalpy` 与新版 `Final Gibbs free energy` 都表示 G。`G-E(el)` 取 Eh 列。两者冲突时检查原始温压块。导入后沿用[热校正示例](../chem-gaussian-real-compute-runbook/SKILL.md#末段失败与逐步复核)复核参考电子能。缺少可核实的相关方法参考时保留打印总量，勿用 SCF 能反推校正。单份 `.hess` 只能省略段号或指定 0，驻点及反应资格另用对应 `.out` 核实。

多温度批次沿用[分子构象布居与缓存](../chem-gaussian-real-compute-runbook/SKILL.md#scans-and-fragment-spins)的 `cases`，每案填 `engine="orca"`。使用 `reused_sources` 核对未变来源的解析复用。

LEAN-SCF 遇 cclib 异常时对照兼容读取结果和原始 FINAL 能量。EPR 的 `experimental` 数组每项给来源、数值、mT 单位、微波频率和与模拟一致的主轴方向。各向同性时省略方向。`residual` 为计算值减参照值。

在 `reaction_free_energies` 确认 `rrho_confirmed=true` 后可替换一个正频率模式。构象的 `rotor` 指定 `stationary_sha256`、`segment_index`、`temperature_k`、零基 `mode_index`、`frequency_cm1`、`scan_path`、`scan_sha256` 和 `method`。CSV 表头为 `degree,kj_mol`，首点对应该驻点，角度递增并覆盖整圈。外部修正填 `replacement_minus_rrho_kj_mol`。从势能曲线积分则填 `model="classical_1d_v1"`、同级别的 `basis` 和 `environment`、`moment_amu_angstrom2`、`symmetry_number` 及 `separate_conformer_wells=false`。最大步长 30°，闭合偏差和首点相对最低点均须在 0.5 kJ/mol 内。核对转子模态和惯量来源，避免把同一势阱同时计入构象配分。模型采用经典一维转子，并替换含零点能的谐振子贡献。准谐修正与转子修正互斥。

用 `chem_compute_project_prepare` 检查 `xyzfile`、`%moinp` 和 `InHessName` 引用，再核对 `geometry_source`、`orbital_source` 与 `hessian_sources`。几何与轨道或 Hessian 必须引用各自的文件。继承轨道须显式给 `MOREAD`，读取 Hessian 须注明文件。依赖与 `.inp` 同目录。优化和 IRC 的输入几何应避开本次计算会写出的 `.xyz` 文件名。实际通过与否按计算日志和关联产物复核。

用 `conformer_inputs` 传候选 XYZ 和已定立体构型的 SMILES。若要保留批次中正常构象，设 `parameters.skip_invalid_frames=true`，逐帧读 `reason`、`duplicate_of` 与输入文件摘要。UV-Vis 如需每纳米振子强度密度，设 `spectra_batch` 单项的 `options={"axis":"nm","wavelength_density":true}`。比较时核对 XLSX 的 `wavelength_view` 和 `y_unit`。展宽仍在 eV 域。

Multiwfn ELF 可用 `family="grid"`、`native_operation="generate"` 和 `parameters={"function":{"route":"main5","function":9},"grid":{"mode":"dimensions","dimensions":[20,20,20]}}`。读取返回的 `ELF.cub` 并核对摘要。使用附件时给项目相对 `project_path`，可带 `sourceRevision` 核对期望摘要。

将已有 Multiwfn 结果作为谱线归属的附加证据时，在 `spectra_batch` 单项给 `wavefunction_path`、`wavefunction_sha256` 和 `assignment_evidence`，在 `native_assignments` 各项给 `result_path`、`result_sha256` 和谱线 `index`。文件替换导致摘要不符时，先复核波函数与报告的来源，再更新归属项。

多帧 xTB/CREST 文件可先按[候选复查](../chem-gaussian-real-compute-runbook/references/workflows.md)的 `crest_selection` 示例，改为 `engine="orca"`。只写选定代表帧时在原参数里用返回的 `selection` 代替 `review_only`，补齐 `keywords`、`nprocs`、`maxcore_mb` 和顶层 `output_stem`。不要把重复次数用作简并度。

下面用 OH 双重态的优化、独立频率和 MP2 单点作自参照。先核对三行输出，把 `thermal_source` 按顺序合并进下方 `thermal_correction` 的 `optimization`、构象本身和 `single_point`。保留简并度与各项显式容差。若优化的 FINAL 能量尚未核实，先检查收敛后的最终求能和终止标志。摘要变动、自旋和能量表核查见[分子交接](../chem-gaussian-real-compute-runbook/references/workflows.md#复用已核对的优化频率和单点输出)。

已分析的项目任务可直接列入同一批 `output_summaries.parameters.sources`，例如 `{"task_id":"oh-opt","level":"FINAL"}`。从 `chem_compute_project_tasks` 的 `view="results"` 取任务时，可同时带上原行 `analysis_id`、`calculation_id` 核对分析版本。只按任务登记的唯一日志、引擎、摘要和分析段号读取，不按文件名搜索。不同任务可混列；缺失、文件已变或给定路径与任务冲突时按该行 `reason` 补齐或重审。若要审查另一段，改用明确的文件与段号而不绑定原任务。读到能量不等于优化收敛。

需要从一批同物种、同方法的结果挑选优化结构时，在 `output_summaries` 给顶层 `output_stem`，再将下面的 `optimized_inputs.parameters` 去掉 `optimization_source`，补上预期的 `charge`、`multiplicity`，作为 `parameters.optimization_review.orca`。不同引擎分别填；自旋污染按显式 `spin_tolerance` 核对。

先看 `source_counts`（取得能量），再看各行 `optimization.convergence`（`confirmed` 或 `unverified`）、实际电荷和多重度以及 `optimization_counts`（可续算与被阻断）。检查会复读完整文件，不与 `read_budget_bytes` 混用，不写输入或提交任务。只选 `optimization.status="ready"` 的行，将其 `followup_request` 用作本工具下一次调用的参数，再生成独立 Freq 和可选单点。不表示已证明为极小值。

本地 `chem_compute_project_analyze` 没能接受 FINAL 输出时，若回执含 `diagnostic_request`，将它作为同一项目的 `visualization_molecular_analysis` 参数。只读已核验的日志快照，不代表任务分析已成功。若需复查早期结构，再明确提供 `output_stem` 和 `parameters.optimization_review.orca`。文件已变化时重新选取，不移除摘要。

多步日志显式选择中断段时，查看 `output_summaries` 的 `failure_evidence`（XLSX “Failure evidence”）。按零基段号与字节位置回查已完整打印的错误终止行和症状；`requested_steps` 是输入请求，`reported_module` 是报告终止的模块，均不证明根因。`progress` 只追踪最新段；后续正常结束不会使此前段合格。症状为空时不要凭 Link 号断定 SCF 或结构失败。

检查 `failure_evidence.symptoms` 的 code、line（一基文件行号）与 start_byte（零基）。例如 `optimization_step_limit` 对应明确的步数耗尽，不是电子不收敛；ORCA 可正常退出但优化未收敛。完整 Slurm 行只在选中段的 `scheduler_notices`（XLSX “Scheduler notices”）保留 time_limit 或 oom_kill、任务/步骤标识与位置；按来源去重，最多 16 组，超出有截断标记。它们没有绑定任务，不能代替调度系统终态；`termination=unconfirmed` 时先核实作业，不按日志片段自动重投。

对已回收并核实原输入、输出摘要的单作业 ORCA 优化，可用 `chem_compute_project_recover`，传 project_root、旧 task_id、不同的 new_task_id、`recovery_mode="final_geometry"`，先 `execute=false`。中断时检查 `recovery_report`：frame_index 从零起，geometry_line、energy_line 从一开始。上次 SCF 收敛且有本帧最终能量的结构只能作为试算起点；末帧未被采用时看 excluded_last_frame 和 discarded_frame_count。核对原关键词、电荷、自旋、约束和能量，注意按当前结构冻结的约束会以新坐标为起点。只有失败帧、帧序不明、扫描或 IRC 不使用此捷径。明确确认后 `execute=true` 只生成独立子输入，不提交；readback_verified 仅核对生成文件。

先复查前一步而非重做优化：如本段请求 MP2 单点，`optimization.prior_segments_request` 仍按 MP2 核对；另有 `optimization.prior_optimization.request` 时可选择按 SCF（Gaussian）或 FINAL（ORCA）读数复核旧结构。仅对通过模型、电子态和收敛检查的记录使用其 `followup_request`，不能用旧能量补本次单点。

若最后一段不可续算，多段日志可查看 `optimization.prior_segments_request`，另行复核此前最多八段，`earlier_segments_omitted` 表示更早未列入的段数。这是同一份文件快照的独立审查，不代表末段或任务成功。先核对早期段的分子、标题和模型；日志有追加时先更新原报告。已锁定具体段摘要或限制读取预算时，不自动建议换段。

导出 XLSX 的 **Optimization review** 按输出编号查任务、来源、预期和实际状态、拒绝原因及可复查的续算请求。完整清单里，同一引擎下同一声明分子与模型、通过复核的 Gaussian SCF 或 ORCA FINAL 各自在至少两条结果间比较；`reference_output` 是该组最低电子能的输出编号（从 1 开始），`relative_electronic_kj_mol` 为电子能差，不是自由能。分页和变动清单不作局部排序。`same_geometry_as_output` 仅指按当前顺序进入后续计算的几何标识相同，不判断等价位点、简并度或旋转后重合。

**多个初猜是否优化到了同一几何？** 在 `output_summaries.parameters.optimization_review` 的对应引擎选项内加 `"geometry_review":{"rmsd_angstrom":0.01,"symmetry_aware":true}`（示例阈值，不是默认判据）。完整清单里，仅对同一引擎、同一打印路由、已通过续算复核的结构按输入顺序比较。按将写入的原子顺序，平移旋转后全原子 RMSD 小于阈值时归到首个匹配的代表；可选的 `symmetry_aware` 允许保持分子图与手性的等价位置换。查 JSON 的 `geometry_review`、`excluded_outputs` 及 XLSX 的 `representative_output`、`rmsd_to_representative_angstrom` 和 `matching_atom_map`（本条输入行到代表输入行，零基）。有被排除项时为 partial。保存 JSON 或用 `load` 重开后，可核对回包的 `representative_selections`，把所需引擎的一项给 `conformer_inputs.parameters.optimization_selection`。代表不是最低能保证，不自动删结果，不由数量推断简并度；先复查电子态、设置和局部结构。

一次选择几份时，先用 `output_summaries.output_path` 保存完整审查 JSON，并对同一份报告导出 XLSX。按表中 **output** 的 1 基编号填写 `outputs`（不要填零基段号或全局 `batch_index`），`expected_sha256` 用保存 JSON 的实际回执摘要，以下为占位值。一次只选同引擎的已通过项。任一所选源过期、重复选择相同几何或不合格，先更新选择，不开始写入。

```json mcp=visualization_molecular_analysis case=selected_optimized_inputs
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"operation":"conformer_inputs","engine":"orca","project_root":"/path/to/project","source_path":"review.json","output_stem":"chosen","parameters":{"optimization_selection":{"outputs":[2,1],"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}}}
```

取各项 `candidates[].review_sources.frequency` 和可选的 `.single_point`，每项仅补实际 `path`、段号或已分析的 `task_id`，按原候选标题用 `output_summaries` 回审。频率和单点各自取 `thermal_source`；母优化取所选项的 `optimization_source`，热表仍须给出几何匹配容差及简并度。

```json mcp=visualization_molecular_analysis case=thermal_sources
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"detail":"compact","include_thermal_sources":true,"sources":[{"engine":"orca","path":"oh-opt.out","level":"FINAL"},{"engine":"orca","path":"oh-freq.out","level":"FINAL"},{"engine":"orca","path":"oh-sp.out","level":"MP2"}]}}}
```

只完成优化时，先在上例只保留第一项来源，用返回的 `thermal_source` 整体替换下面的 `optimization_source`（零摘要只是占位符）。一次生成独立频率和高层级单点输入；不做单点时删掉 `single_point_model`。不提交作业。必须检查候选图、原子顺序、计算模型和资源；电荷及多重度取自输出。两份输入使用同一优化坐标的新候选标识，不要求与优化前相同。若母优化打印顺序不同，在该条 `output_summaries` 来源上设置 `include_evidence:true` 并提供 `atom_map`（按目标分子加氢后的原子顺序，列出对应的零基母优化行号）。候选标识、Freq 和 SP 输入都使用调整后的顺序。将原映射保留在热表的 `optimization` 上，勿再次施加到已重排的两个子任务。在干净目录运行，确认目标软件支持方法与基组；使用 NoAutoStart，不移植旧 GBW。

对单独的优化结果，`TightOpt` 是几何优化指令（不与 `Opt` 或 `OptTS` 混用），不写入下一步。原有的显式 `TightSCF` 只保留在同层频率输入中，不复制到改方法的单点。检查新输入的实际路由，单点收敛要求需独立确认；这里不涉及 IRC 续算。

```json mcp=visualization_molecular_analysis case=optimized_inputs
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"conformer_inputs","engine":"orca","output_stem":"oh-next","parameters":{"optimization_source":{"path":"oh-opt.out","segment_index":0,"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000","expected_segment_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},"smiles":"[OH]","spin_tolerance":0.05,"electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"single_point_model":{"method":"MP2","basis":"def2-TZVP","environment":"gas"},"nprocs":1,"maxcore_mb":512}}}
```

读回 `candidates[0].artifacts.frequency` 和可选的 `single_point`，核对相对路径、摘要与输入文件。复杂约束、自定义同位素、无法确认的附加选项或无显式资源时不要删掉参数强行生成。两个新任务完成后，再分别汇总真实输出，并用各自的候选标识与摘要进入能量表。

**子结果乱序返回时**：保留从优化结果生成独立输入时返回的 `candidates`（须含 `followup_parameters`）。把每个 `review_sources` 的值补上实际项目相对路径和所选段号，任意顺序放入 `output_summaries.parameters.sources`。如果只知道每个文件的计算层级、不知道对应哪个构象，可以只给 `engine`、`level` 和路径/段号（或已分析任务的 `task_id` 和 `analysis_id`），不填 `candidate_id`。此时必须从日志读到与生成候选完全吻合的标题；显式给出的标题仍须核对。给 `include_thermal_sources:true` 和 `followup_review:{"candidates":[...],"degeneracies":{"<候选完整 ID>":1,"<另一 ID>":3},"max_rmsd_angstrom":0.001}`（简并度、优化到频率的几何容差仅为示例）。若母优化通过任务清单和已保存筛选生成，请完整保留候选的任务、分析与计算标识；同任务重新分析后，需按新记录复查再配对。不分页，勿与优化筛选混用。按实际等价性逐个给简并度，不按文件数推断。

`followup_review.status="linked"` 仅表示母优化复查、输入重建摘要和子结果标识配对成功，**不证明真实作业使用过该输入或已达到热力学要求**。核对 `matches[].outputs` 中从 1 开始的本次清单行号。导出摘要 XLSX 时，用 **Followup links** 查配对或拒绝原因；每个构象按母优化与实际子任务分行。母优化不在这次子清单中，故不给它编造行号和能量。`energy_hartree` 为相应层级的电子能，不是自由能。把 `followup_review.conformers` 原样给同物种的 `reaction_free_energies` 构象清单，再按实际模型、温度、参考态和单点比较容差核验。缺漏、重复、摘要变动或仅有 SCF 没有频率时检查拒绝原因；旧版无生成参数的记录仍可按下方逐项核对，不要手补来源。

**只补缺少的高层单点。** 全部代表构象的频率都已返回，但只拿到部分 SP 时，按上面的清单给齐频率和已有单点，另给 `followup_review.single_point_completion:true` 和摘要 `output_path`。如果原计划只生成频率，把 `true` 换成明确的高层模型，如 `{"method":"MP2","basis":"def2-TZVP","environment":"gas"}`，须与原环境兼容。此处 `max_rmsd_angstrom` 也用于单点几何复查。查看 `single_point_inventory` 或 XLSX 的 `Single point inventory`：`retained` 保留，`missing` 未找到，`unavailable` 无有效结果，`rejected` 读到了数值但配对复核失败。无法归属的失败任务单列在 `unassigned_failed_outputs`，不靠行号认领。先查是否已有正确结果，别把改标题当成改几何。

部分完成时，用保存或 `load` 回执的 `single_point_selection` 作为 `conformer_inputs.parameters.single_point_selection`，给相同 `engine`、摘要 `source_path` 和新 `output_stem`。`frequency_outputs` 可缩减为本次要补的**频率行号**（从 1 起）。只写选中的单点输入，不提交、不重写频率。待结果返回，把各 `candidates[].review_sources.single_point` 补上真实日志路径或已分析任务标识，追加至 `resume_template.parameters.sources`，用该模板重新调用 `output_summaries` 并保存新摘要。全部配对后再用 `ensemble_templates.corrected` 核对热表；部分清单不生成已校正的热表模板。

**只剩旧的频率清单，没另存候选参数？** 用 `load` 重开只含 Freq、配对已通过的原摘要，取回执的 `single_point_template`（不会修改归档）。在 `parameters.followup_review` 保留 `frequency_summary`，补上高层 `single_point_completion` 模型、单点配对 `max_rmsd_angstrom` 及本次 `resources`（例如 `{"nprocs":4,"maxcore_mb":1000}`，按可用资源设置）。`parameters.sources` **只填已返回的 SP**，没有则留空数组。以新 `output_path` 保存：原频率行按旧行号自动带入，先复核母优化、原频率日志及段摘要；缺原文件或不可核验时需找回来源，不能只靠旧表数值补齐。后续仍用上面的 `single_point_selection` 和 `resume_template`，不重复追加频率。原清单没有的旧输入文件摘要不会反推。

**配对后直接算构象系综**：用 `output_path` 保存这张完整的配对摘要 JSON。检查回执的 `followup_status` 和 `ensemble_templates`（用 `load` 重开也会按实际文件摘要重建模板）：选择 `thermal`（未作单点替换）或 `corrected`（已经配对单点时才提供），保留选中项的 `engine` 与 `parameters`，操作为 `reaction_free_energies`。按实际条件补上 `parameters.temperature_k`、`reference`、`target`、`species.molecule.rmsd_angstrom`（构象去重）；校正项还要给 `single_point_model.max_rmsd_angstrom`。不另填 `conformers`。模板锁定摘要文件及修订，读取时重新检查各计算来源。可分别给两个模板加 `id` 放入同一批次 `cases`，用 `compare_single_point` 从热基准到校正项比较；导出 XLSX 时用 Conformers 表的 `followup_summary` 追查所选文件与校正状态。

**从系综表继续**：`reaction_free_energies` 用 `output_path` 保存 `ensemble_only` 热表后，或用 `load` 重开，在回包的 `ensemble_actions` 按 `species`、`case_id`、`temperature_k` 选完整的一组。用其 `scene_request` 看结构；或取 `spectra_template`，在 `parameters.ensemble` 补 `kind`（ir/raman）、`fwhm`（cm⁻¹）及对应 `options` 后调用，加权谱沿用本条件的频率输出。模板不代表日志中一定有强度。

**权重对应哪一帧？** 用 `scene`，`path` 给已保存的 `ensemble_only` 热表 JSON（不是配对摘要），`parameters` 给 `{"expected_sha256":"<实际热表摘要>","species":"molecule","conformer_indices":[1,0],"coordinate":[0,1]}`。多条件热表必须另选准确的 `case_id`。只读取已完整纳入的物种；省去 `conformer_indices` 即按该表零基索引列出全部构象。可选的测量按分子图原子零基顺序给距离、角或二面角。检查场景的 `source.frame_sources`：`conformer_index`、`weight`、`degeneracy`、`relative_g_kj_mol`、`atom_map` 与频率输出路径、段号、摘要。仅显示部分时不重新归一化。几何从选中频率段重新读取，权重取自已锁定热表并按表内 G 和简并度复核，不重新做单点或校正。保存场景后用 `render` 看单幅或 `sequence` 看离散结构，不能当作分子运动轨迹。

**从已选构象继续准备量化输入**：对 `conformer_inputs` 预览或热表生成的场景，用 `export_data`、`format:"xyz"`；可用 `parameters.frame_index` 选择一个零基场景帧。写 `.extxyz` 时 `source_index` 记录各原子对应的源行号，写 `.xyz` 保持四列、在注释列出来源顺序。两者保留当前显示坐标、电荷和多重度，回执 `frame_origins` 对照帧号与来源；原 SD 文件图信息不能由 XYZ 完整表示。给 `candidate_preview_template` 补目标 `engine`、缺少的 `parameters.rmsd_angstrom` 后先预览；不要再次应用源映射。按实际模型另设计算路由和资源。不把原热表权重或筛选能当成新结构的结果。

```json mcp=visualization_molecular_analysis case=thermal_correction
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"reaction_free_energies","engine":"orca","parameters":{"method":"HF","basis":"def2-SVP","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1atm","spin_tolerance":0.05,"single_point_model":{"method":"MP2","basis":"def2-TZVP","environment":"gas","max_rmsd_angstrom":0.0001},"species":{"OH":{"atomnos":[8,1],"charge":0,"multiplicity":2,"role":"minimum","conformers":[{"path":"oh-freq.out","optimization":{"path":"oh-opt.out","max_rmsd_angstrom":0.001},"single_point":{"path":"oh-sp.out"},"degeneracy":1}]}},"reactions":[{"label":"self","reactants":{"OH":1},"products":{"OH":1}}]}}}
```

构象搜索默认只写最低的一个。若要挑选多个初猜，指定 `write_converged_sdf:true` 和新建的 `.sdf` 文件；例如：

```json mcp=structure_conformer_search case=rdkit_converged_sdf
{"server":"structure","tool":"structure_conformer_search","arguments":{"smiles":"CCCC","num_conformers":6,"output_path":"/path/to/project/search.sdf","write_converged_sdf":true}}
```

文件只收录同一力场下收敛的记录，按能量升序；回包 `conformers[].output_frame_index` 是文件中的零基序号，不等于原始 `conformer_id`。以同一 `smiles` 复查，传 `conformer_inputs.parameters.expected_sha256` 为搜索返回的 `output_sha256`，核对 `sd_record.declared_rdkit_screening` 的力场、原编号和相对最低收敛值。该能量来自 [RDKit CalcEnergy](https://rdkit.org/docs/source/rdkit.ForceField.rdForceField.html)，单位 kcal/mol，使用写盘舍入前的几何；只用于力场初筛，不是量化 Gibbs 自由能。重复嵌入不能当作简并度。

默认按指定原子顺序比较 RMSD。若未标记原子的同一分子因等价氢编号不同而反复入选，可在复查与写入时同时给 `symmetry_aware:true`。用保持分子图和手性的原子置换及刚体旋转找最小 RMSD，不作镜像反射。`duplicate_atom_map` 将重复构象的输出行对应到先保留构象的输出行；不改变真正写入的坐标顺序。该选项不适用显式原子标签、同位素或自定义质量；候选置换超过 4096 时停止，不把截断搜索当成已去重。

**从 RDKit 建模直接生成量化输入**：用 `structure_from_smiles` 或 `structure_mmff_optimize` 写项目内的 3D `.mol` / `.sdf`（含全部氢坐标），把文件的项目相对路径传给 `conformer_inputs.source_path`。例如乙醇先给 `parameters={"smiles":"CCO","charge":0,"multiplicity":1,"rmsd_angstrom":0.1,"review_only":true}`。检查原始零基 `frame_index`、`frame_sha256`、`sd_record` 声明和重复项；若需处理混合库可另设 `skip_invalid_frames:true`，不把同分子式的异构体当构象。保持其余参数不变，删除 `review_only`，加入回包的 `selection` 和引擎优化参数，再给新 `output_stem` 写输入。不同原子序须逐记录给 `atom_maps`（输出行 → SD 原行），`declared_parent` 仍按 SD 原行记录，不是外部文件认证。不能直接用二维结构、隐式氢或带同位素的记录；不靠 SDF 属性猜能量单位和简并度。

**先看构象再选输入**：在 `conformer_inputs` 的 `parameters` 加 `"review_only":true,"preview_scene":{"frame_indices":[3,0],"coordinate":[0,1,2,3]}`（如丁烷）。`frame_indices` 是原文件零基编号，须为不同的有效代表帧；省略则展示全部代表帧。可省略 `coordinate`，或按**将生成的输入行号**（原子从 0 起）指定距离 Å、角度或二面角（度，二面角 0 至不足 360）。`scene.source.frame_sources` 按显示顺序列原帧号、原子映射和读数，`scene_index` 不是原帧号；这是离散候选，不是动力学轨迹。把 `scene` 原样作为 `save` 的 `document`，可 `load`、`render` 或 `sequence`。写输入时移除 `review_only` 和 `preview_scene`，传回 `selection`（默认仅所展示的帧）及引擎参数。

**固定已量出的内坐标做优化**：写入时可把 `scene.measurements` 传给 `parameters.freeze_coordinates`，如 `[[0,1,2,3]]`。每帧冻结其自身起始几何，**不是指定同一目标值或扫描**。按输入原子零基行号给距离、角或二面角；`frozen_coordinates` 回显 `deck_atom_indices`、`source_atom_indices` 和起始读数（Å 或度）。Gaussian 明确写 `Opt=ModRedundant`，转换成一基 `D 1 2 3 4 F`；也可改用一基 `parameters.modredundant` 逐行给 B/A/D 冻结指令，不能两者并用。ORCA 明确写 `Opt`，自动生成零基 `%geom Constraints`，不另加 `%geom`。确认内坐标适用于实际体系，约束优化不能当无约束驻点。更换约束时另设 `output_stem`，有不同内容的同名输入会在写入前拦截。

**已有 ORCA 输入作批量模板**：在 `conformer_inputs` 的 `parameters` 中给 `"review_only":true,"template_source":{"path":"setup.inp"}`。该文件须是单作业、内嵌 `* xyz`，显式并行数（%pal 或 PALn）及 %maxcore，和候选具有相同电荷、多重度、原子顺序与连接关系。仅支持 %pal、%maxcore、%scf、%geom、%cpcm、%freq 这些块；不要依赖外部文件或旧轨道。检查 `template_audit`、等价原子映射及约束，仍须自行核实块语法和方法。删除 `review_only` 和 `preview_scene`，把回包的 `template_source`（含摘要）和 `selection` 一起传回，指定新 `output_stem`，不要同时给关键词、约束或资源覆盖值。每份保留模板的原子行注释与其它设置，按模板长度单位替换坐标，更新候选标识。用各自 `artifact.path` 做本地项目预检，不要在有同名 GBW 的目录直接开算。

**只比较构象，不定义反应**：在 `reaction_free_energies` 用 `ensemble_only:true`，给每种分子的 SMILES、原子顺序、去重 RMSD（Å）、电荷及多重度。仅审查极小值。例中假定两份 Opt/Freq 输出按分子加氢后的顺序排列，并已由用户确认第二行代表两个等价构象；简并度必须逐行明确，不可据重复文件数推断，也不要把两个都列入后再乘二。多个温度分别列入 `cases`，各自用该温度实际输出的热化学值。

**同一次频率计算、多个打印温度**：[ORCA 6.1 §4.7](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/thermochemistry.html) 的 `%freq Temp` 支持一组温度。用 `output_summaries` 查看时，给来源项 `include_evidence:true`、参数 `include_thermal_sources:true`，从 `evidence.thermochemistry.printed_temperatures_k` 查打印过的温度，将同一行 `thermal_source` 带入构象记录。多表时单值状态仍为 `unavailable`，温度清单不证明热化学值已通过审查。若一个频率段已有多份带标题的热化学表，在各个 ORCA `ensemble_only` 案例的 `parameters` 中设置 `select_thermal_by_temperature:true` 和对应 `temperature_k`（例如 298.15、400 两个独立案例），两处可引用同一份日志和同一段。检查输出 `thermal_block.index`（零基）、`temperatures_k` 及压力；只取唯一匹配的原表，不按顺序拼接或插值。目标温度缺失、同温重复、跨结构/频率步骤均不能合并。普通单温日志不需要此选项；无频率证据的独立热化学重打印不适用。

从已保存、分别核过优化和频率的回执取 `ensemble_templates.thermal` 或 `corrected` 改温度时，查看 `reaction_free_energies` 被拒行的 `temperature_review`。若各构象均有唯一匹配的带标题原表，按提示把 `parameters_patch` 合入案例参数后重读；有缺表时只对缺项核查旧几何、频率与热化学约定，优先补目标温压的热化学分析，不重投已完成的优化。清单不是自由能，不得用其他温度的结果代替或把部分布居当作完整排序。

同一物种的权重还要逐层核对 `route_corrections` 中识别出的色散关键词（如 `D3BJ`）和溶剂模型关键词。同名方法/基组但显式修正不同，不选第一行作准，应按计算设置拆成不同 `cases`。独立单点与热化学层的色散可不同，但同一层应一致。空列表仅指未识别到关键词，不证明程序默认设置一致。

也可直接用同项目 `chem_compute_project_tasks(view="results")` 中已分析的任务。仅在 `ensemble_only:true` 下，构象、独立的 `optimization` 和 `single_point` 来源各自可用 `task_id` 和该行的 `analysis_id` 替代 `path`，保留简并度、模型与几何匹配要求。仅支持唯一登记的日志与已分析段；若同时给路径或摘要，必须一致。任务失效时检查该行 `reason` 和 `requested_tasks`，不要把其余构象的条件权重当作全体分布。

要看同批构象随温度的占比变化，把 `"compare":[["room","hot"]]` 与 `cases` 并列，填两个案例的实际 ID。两个 `ensemble_only` 案例均须完整，只改温度；逐物种按驻点原子、坐标、频率等证据逐一匹配，而非按行号或标题。两侧简并度、电子能和单点证据必须一致；暂不支持独立转子或片段修正。坐标轴改变、频率不同、出现新构象时不能用此差值。查看 `comparisons[].population_changes` 或 XLSX 的 `Population changes`：权重为分数，差值为右减左的百分点，不是跨温度反应能差。

要问“换成高层级单点后，哪个构象占比最高、相对 G 有没有反转”，用 `"compare_single_point":[["thermal","corrected"]]`。左侧用热化学层，右侧复用同一温度、几何及频率原文和段，只加 `single_point_model` 与各构象的 `single_point` 来源。配对后 `Population changes` 的 `right_relative_g_same_reference_kj_mol` 仍以左表最低 G 对应的**同一个构象**为零，因此可为负；不要与各表各自最低 G 归零的 `relative_g_kj_mol` 混淆。可用 `"plot_ensemble":{"species":"butane","quantity":"weight","compare":["thermal","corrected"]}` 并排核对占比。

如需可编辑的构象柱状图，在下例与 `output_path` 同层给 `plot_path:"butane.plot.json"`，并在 `parameters` 中给 `"plot_ensemble":{"species":"butane","quantity":"weight"}`；只画多温度表中的一个案例时，在该选择中另给明确 `case_id`。若已按上文算出温度间的占比变化，改用 `"plot_ensemble":{"species":"butane","quantity":"weight","compare":["room","hot"]}` 画两温度并排柱；左右顺序须与表中的比较一致。横轴沿用第一组构象编号，第二组按驻点身份对齐，点来源仍保留第二组原编号。图上是百分比，点来源保留表中的 0–1 权重。把 `quantity` 换成 `"relative_g_kj_mol"` 可画相对最低 G 的自由能（不把简并度乘入能差）。横轴为原表零基构象编号。选中物种有未通过的构象时不画，先看该行原因。用 `visualization_scientific_plot` 的 `load` 和 `export` 重开及导出。

有两温度或单点校正前后的已通过配对时，用相同的 `compare` 顺序加 `"quantity":"relative_g_kj_mol"`。两组都以**左组最低 G 对应的同一驻点**为零，各自减去该驻点在本条件下的 G；所以右组可为负。原构象表仍按各组最低值归零。`Population changes` 中 `right_minus_left_relative_g_kj_mol` 是右减左；相对电子能（有单点则替换）、热校正和准谐校正均为 kJ/mol。标准态项按每个分子列出，在同条件构象差中抵消，不要再加。

重画已保存的配对不用重读日志。调 `visualization_molecular_analysis`，给 `operation:"export_data"`、原报告 `path`、`format:"xlsx"`、新 `output_path` 和 `plot_path`，并给 `parameters:{"expected_sha256":"原报告摘要","plot_ensemble":{"species":"butane","quantity":"relative_g_kj_mol","compare":["room","hot"]}}`。先核实摘要、配对与表内数值，不代表重新验收原计算。核对返回的 `plot.status`，表格写入成功不代表图稿没有文件冲突。

```json mcp=visualization_molecular_analysis case=conformer_populations
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"operation":"reaction_free_energies","engine":"orca","project_root":"/path/to/project","output_path":"populations.json","parameters":{"ensemble_only":true,"method":"B3LYP","basis":"def2-SVP","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1atm","species":{"butane":{"smiles":"CCCC","atomnos":[6,6,6,6,1,1,1,1,1,1,1,1,1,1],"charge":0,"multiplicity":1,"rmsd_angstrom":0.1,"role":"minimum","conformers":[{"path":"anti.out","degeneracy":1},{"path":"gauche.out","degeneracy":2}]}}}}}
```

用 `export_data` 读取保存的 JSON 导出 XLSX。**Conformers** 中 `relative_g_kj_mol` 以本物种最低已纳入 G 的零基 `reference_conformer_index` 行为零点，不包含简并度项；`weight` 按简并度和 Boltzmann 因子归一。`Ensembles.g_hartree` 是整个集合的自由能，不是最低单行值。只要存在漏项，先查 `reason`；`accepted_only` 只在已纳入行之间归一。对称原子换序仅按保持手性和同位素的分子图映射检查，超出枚举上限时不认定为新构象。

构象精修后可用独立频率输出做热化学。`reaction_free_energies` 中构象的 `path` 和 `segment_index` 指向频率段，`optimization={"path":"opt.out","segment_index":0,"max_rmsd_angstrom":0.001}` 指向完成的优化段。同一文件可选不同计算段。必要时在 `optimization.atom_map` 按频率原子顺序列出零基优化源行。高精度 `single_point.atom_map` 同样按目标原子顺序列出零基单点源行。`candidate_id` 对照频率或合并日志输入回显的候选注释。`reference="1M"` 要求来源输出的压力与该温度下理想气体等效压力一致。若输出为 1 atm，设 `reference="1atm"` 并按目标标准态换算。

在 `spectra_batch` 的 `parameters.comparisons` 提供 `left`、`right`（零基光谱位置）、`pairs`（XLSX Sticks 表的零基索引）和 `assignment_evidence`。仅计算同类、同轴已配对谱线的位移，可用 `max_abs_delta` 检查阈值。Multiwfn `family="crosscheck"` 用 `parameters.detail="compact"` 看电荷求和、轨道网格范数、RDG 映射和产物摘要，回查原子细项用 `full`。

电荷差若要求对应同一构型，在 `charge_comparisons` 的配对项给 `max_geometry_rmsd_angstrom`。`sources` 项可给 `represented_electron_count` 核对轨道占据总和，或给 `alpha_minus_beta` 要求独立 α、β 轨道及其占据数差。赝势或 xTB 的占据总和应按波函数实际表示的电子数填写。

构象集合的 G、H、S 与加权光谱共用[分子量化示例](../chem-gaussian-real-compute-runbook/SKILL.md#本地分子轮询与恢复)。ORCA 从选定频率段读取 `Total Enthalpy`，详细区和摘要应一致。集合焓的单位是 Hartree，集合熵的单位是 J/(mol·K)，反应焓的单位是 kJ/mol。

Multiwfn `crosscheck` 的来源项可给 `geometry={"path":"xtbopt.xyz","sha256":"<SHA-256>","max_rmsd_angstrom":0.001}`，明确指定一帧依赖几何。`atom_map` 按波函数原子顺序给出几何中的零基索引。摘要、元素或几何不符时先核对来源。`reused_checks` 统计跨进程命中的原生分析，几何仍按本次文件核验。

分片末尾截断后，先恢复原字节或给出新分片的正确摘要。重新轮询时，前缀分片的路径、文件身份与摘要均一致才会复用检查点。用 `io.verified_prefix_bytes` 和 `io.read_bytes` 核对，也可用 `refresh=true` 冷读。

单文件 cclib 归档用 `tables` 查看全部激发能，用 `uv_vis` 只展宽已有 f 的跃迁；两者的 XLSX 在有对应 `etsecs` 时均含 `cclib components`。按零基状态、轨道和自旋通道索引回查，通道 0 也可能是限制性轨道；系数采用读取器口径，不等同于日志打印值或百分比。状态数不一致时不自动配对。


**从单谱峰查原子位移。** 用 `import` 保存带位移的分析 JSON，再以 `path` 请求 `ir` 或 `raman`。把所选 `sticks[].vibration_request`（也在 XLSX 的 Sticks 页）直接交给同一工具，可调 `amplitude_angstrom`、`frame_count`。按原数组列号回看，不拿缩放峰位查找相邻或简并模。查看 `source.mode_motion.atoms` 或导出场景 XLSX 的 Atom motion、Mode frames 页。零基 `source_atom_index` 是来源原子序，`mass_dalton` 缺失时不猜同位素。位移为笛卡尔量，按最大单原子位移缩放；以正向位移乘各帧 factor 得到相对平衡位置的偏移（Å）。两帧时直接显示正负极值。`cartesian_squared_fraction` 是该原子位移平方占比，不是光谱强度、动能或官能团归属。简并子空间内各向量可随基选择改变；零频可涉及平移或转动，不凭序号指认。

**切换已存振动帧。** 对含 `mode_motion` 的场景执行 `load`，复用回执的 `mode_view`，在 `parameters` 内改零基 `frame_index`；可加 `selected_atoms:[0,2]` 按场景原子序显示位移平方份额，或设 `measurements:[[0,2]]` 测距。另给新 `output_path` 保存，再对新场景 `render` 或 `export_data`。XLSX 的 `display_*_angstrom` 为所选帧的坐标，`dx_angstrom` 等仍为正向极值位移，标签中的序号是场景索引而非同位素。

**按原子序保留质量。** 保存振动场景后用 `export_data`，设 `format:"xyz"` 和 `output_path:"mode.extxyz"`，可按 `parameters.frame_index` 单选。扩展文件的 `source_index` 是来源零基序号，有完整输入证据时 `masses` 为 Da；普通 .xyz 不保留这些字段。显示振幅和帧因子仅复现图形，不是分子动力学轨迹。

**有质量列的构象输入。** `conformer_inputs` 会在 `mass_record` 保留扩展 XYZ 的原序质量和打印精度。标准质量按文件精度和 ASE 当前/历史默认值对照；不同并不自动等于特定同位素。核对 `nondefault_source_indices` 和 `atom_map`，必要时先 `review_only:true`。常规构象输入不会把来源质量写入量化输入；非默认质量时，只有明确同意舍弃这些质量、仅转几何，才将该文件回执的 `source_sha256` 填到 `parameters.geometry_only_mass_sha256`。同位素计算不要这样确认。若继续从预览场景转出并复查，选 .extxyz；不要把旧文件的确认沿用到新导出。

**优化后只做高层单点。** 对已收敛优化的 `followup_request` 或 `conformer_inputs.parameters.optimization_selection`，在 `parameters` 同级字段设置 `followup_kind:"single_point"`，给出与原介质一致的 `single_point_model`（例如气相 `{"method":"MP2","basis":"def2-TZVP","environment":"gas"}`）。沿用已审核的电荷、多重度、原子映射、资源与原始段，不重复生成频率任务。回收时在 `output_summaries` 使用各候选的 `review_sources.single_point` 加实际路径，设 `include_thermal_sources:true`，`followup_review` 仅给原 `candidates` 和自行确认的 `max_rmsd_angstrom`。核实最终结构和电子能后仍不能据此认定极小值、过渡态或自由能；需频率及热化学证据时使用原流程。

若所选优化段内已有完整频率与热校正，且准备按极小值复核，可在上述 `followup_review` 再加 `use_optimization_frequencies:true` 和 `degeneracies`（以每个新单点的 `candidate_id` 为键，逐个填写已核实的正整数）。保存并重开后用 `ensemble_templates.thermal` 或 `.corrected`，按实际温度、标准态和几何阈值调用 `reaction_free_energies`。原段标题可以不同于优化后结构的标题；不跨段借用频率，模板不是已经通过虚频与热力学检查的结果。

**复核过渡态。** `irc_endpoints` 的 `prepare.phase="frequency"` 已给 `optimization` 完整路径、段和两级摘要时，顶层不用再抄路径和段号；两处都填则必须一致。直接准备 `paths` 或 `endpoint` 时，若已知目标态，可带上 `prepare.irc` 的 `charge`、`multiplicity`；要核对顺序，同时传 `atomnos` 和 `prepare.parent_atom_map`（规范顺序对应日志从零计的原子下标）。回执 `source` 列出实际电荷、多重度和 `printed_atomnos`；映射用于核对，不重排输入。

**反应物和产物已有归档。** 在 `reaction_free_energies` 的反应算例里，将各自 `ensemble_templates.thermal` 或 `.corrected` 下的 `parameters.species.molecule` 整项放到实际物种名下，补 `rmsd_angstrom`；不要同时传该物种的 `conformers`，也不要传 `ensemble_only:true`。保留相同的模型、温度与标准态约定，明确填写反应计量，TS 仍需独立虚频与 IRC 端点证据。比较单点校正前后时使用同一份归档，分别选原始和校正模板。图中保留归档及原始日志摘要。

`compare_single_point` 可以比较同一组配平反应（含只求净反应自由能的行）。`plot_reaction:{"label":"反应名","compare":["thermal","corrected"]}` 按具体标签显示：没有声明 TS 时只画两端；有 TS 时才列正反向势垒。差值为右减左，单位 kJ/mol，反应式系数按填写值计算。声明了 TS 但证据不足时不要当成无势垒反应。

**从优化结果或其编辑场景重建输入。** 对保存的 `import` 结果或由它创建并编辑的 `scene`，用 `export_data`，指定原引擎、`format:"xyz"`、新 `.extxyz` 路径和例如 `parameters:{"frame_index":0,"optimization_candidate":{"smiles":"[OH+]","rmsd_angstrom":0.001}}`。帧从 0 计，图和阈值换成自己的；顺序不同时在 `optimization_candidate` 中给从分子图到场景的 `atom_map`。会重查原日志和段，沿用印出的电荷、多重度；查看 `frame_origins` 标注的坐标是否与原帧、末构型一致。即使一致也只作为待审试构型。将 `candidate_preview_template` 补上目标引擎，按常规先预览再选取和写入。普通查看和几何导出不用这些参数。

原段有自定义同位素时，还需匹配原子顺序的完整质量表；缺表不按核素整数猜质量。候选 ExtXYZ 可保留质量，后续量化输入是否传递质量须另行核实，不能用普通几何导出代替。

**UV–Vis 与实测吸光度叠图。** 在 `spectra_batch.parameters` 与 `sources` 同级加 `"experimental_trace":{"path":"obs.csv","label":"样品及条件"}`（可给 `expected_sha256`），各 UV 来源的 `options` 设 `normalize:true`、相同的 `axis:"nm"` 或 `"eV"`，不要选 `wavelength_density`。用 `plot_path` 存图，`output_path` 存复查用 JSON。CSV 为 UTF-8 单次单调扫描，首行 `wavelength_nm,absorbance` 或 `energy_ev,absorbance`。吸光度点只换横轴，不展宽、移峰、扣基线或乘雅可比。各曲线各除自身采样范围内的最大值；宜用一致范围，只比较形状，不能据此认定绝对消光系数或归属。无效实验数据只阻断叠图，先查 `experimental_trace.status`。
重开后用 `uv_template` 取选定构型；保留 `experimental_trace:{"from_archive":true}` 可复用已保存读数，无需重传 CSV。若要换样，再显式给新路径与标签。XLSX 的 Experimental source 和 Absorbance 页列出原单位、读数、图示量及来源，计算跃迁仍在 Sticks。

**IR 与实测吸光度。** 使用同样的 `experimental_trace`，CSV 首行为 `wavenumber_cm1,absorbance`，不要直接传透射率或 Raman 数据。单构型用 `options.normalize:true`。构象布居加权时，所有成员保留未归一化的原强度，在 `experimental_trace` 内显式加 `normalize_after_weighting:true`，先按布居混合，再仅为展示除各混合谱自身的最大值。Weighted curves 表同时保留物理强度、单位、归一化除数和显示值。

**迁移后的 IR / Raman 图表。** 在新项目内对改名后的 `spectra_batch` 归档执行 `load`，取 `vibration_export_template`，补不同的新 `output_path`（XLSX）和 `plot_path`（图稿 JSON），保留路径和摘要。适用于可用且同类的源谱；`plot_series` 为 `sources` 或已保存的 `weighted`。若已按布居加权后归一化叠加吸光度，只能用 weighted 重现该对照。full 直接用原点，compact 只按原参数、有效峰和活性补采样，完整分析标识不一致就停。Archive 页记录新归档；原日志、热表和 CSV 的路径与摘要是历史出处，不会读取同名替代文件。未报告的峰仍缺失。重新解析、核查位移、改变热力学来源时仍须提供所用原件。

单独重开或导出已确认的归档时，也可向 `load` 或 `export_data` 传 `path` 和 `parameters.expected_sha256`（之前的归档摘要，不是原始日志的摘要），不要再传 `document`。文件改名不改变摘要；若同名归档已换版本，先复查，不要直接替换摘要。单独导出不会自动给 compact 补点，要恢复采样曲线请用上述图表模板。

带标记的 ExtXYZ：`conformer_inputs` 回包和场景 `frame_sources` 中的 `source_atom_columns` 按源文件行保留原始 `id` / `atom_id`；`atom_map[i]` 指第 i 个输入原子来自哪一行（均零基）。`frozen_coordinates` 内同名字段按该约束的原子顺序列出标记。需要保留标记请导出 .extxyz；其中 `source_index` 指直接父文件行号，不是持久标签。标记不用于自动对齐、判定等价或更改量化输入原子名。多帧行序不同请按已核对顺序给 `atom_maps`，不要启用无标记原子的 `symmetry_aware`。

不指定 `selection` 而直接写入显式冻结的构象输入时，`symmetry_aware:true` 仅允许保持整组冻结内坐标不变的原子置换（正、反编号等价）。例如只冻结一条甲基 C–H 键与冻结该甲基全部三条 C–H 键的可交换氢不同。已指定 `selection` 时只写所选帧，之前按无约束对称性筛去的帧不会自动补入。

**极小值链的频率复核。** `followup_review` 即使只收频率，也要核对优化几何、电子态、方法和频率清单。同一 ORCA 振动段含多个标注温度时，这里不选取任何一个 G。补单点时 `frequency_rejected` 是母优化与频率未通过极小值配对，不是单点失败；查原因及有证据的 `imaginary_cm1`（cm⁻¹）。其余可用缺项仍可单独准备。直接候选清单的 `resume_template` 不续用被拒频率或其单点，复核后另补相应来源；若绑定旧摘要，则先修正来源并重新建摘要。只比较电子能或核验过渡态请走相应独立入口。

**母优化、Freq、SP 实际打印行序不同。** 在 `output_summaries` 的 `followup_review` 链里，各来源的 `atom_map[i]` 表示目标分子图（加氢后）第 i 个原子在该来源中的零基行号，三份输出独立给映射。没变序的来源不用填，不按元素自动配对。例：图顺序 O/F/H，母优化和 SP 打印 H/O/F 则各填 [1,2,0]；Freq 打印 F/H/O 则填 [2,0,1]。返回的 `conformers` 已按反应热表契约换算：`optimization.atom_map` 是 Freq 行到母优化行，外层和 `single_point.atom_map` 仍是图到各自行号。重开配对摘要后直接用模板，不再手排一次。

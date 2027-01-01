# Gaussian 专项示例与复核

[返回 Gaussian 主入口](../SKILL.md)

## 方法与多段日志

用 `gaussian_audit_route` 检查显式 MP2、CCSD(T) 或 CASSCF route，`electronic_model_request` 回显已经识别的关键词与活性空间。活性空间和根的科学选择需另核对。相关能以日志独立总能行的 Hartree 为准，`correlated_total_labels` 保留打印标签。归档字符串和正常终止后追加的相关能不能补齐当段总能。缺证时回查原计算段。[Gaussian CASSCF 关键词](https://gaussian.com/casscf/)

用 `output_summaries` 读取 MP3、MP4 或复合方法时，填写所选零基 `segment_index` 和 `level`。MP4 默认取 SDTQ，DQ 和 SDQ 各用显式级别。G4 等复合方法的 `energy_hartree` 是已含零点能的 0 K 值。在 `printed_electronic.composite_totals` 回查打印的温压和对应 U/H/G。该 0 K 总能会被独立单点热修正链拒绝，以免重复加零点能。出现方法不符或缺证时，回查含原始 route 及终止前复合汇总的段。[Gaussian 09 G4 实际输出](https://pubs.rsc.org/cc/article-supplement/556027/pdf/c7cc05300b1_suppl/)

```json mcp=gaussian_audit_route case=g4_composite
{"route":"#p G4 SP"}
```

```json mcp=visualization_molecular_analysis case=g4_total
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"sources":[{"engine":"gaussian","path":"composite.log","segment_index":0,"level":"G4"}]}}}
```

```json mcp=gaussian_audit_route case=casscf_active_space
{"route":"#p CASSCF(2,2)/STO-3G SP"}
```

先查 `chem_compute_list_tools(server="visualization", tool="visualization_molecular_analysis", detail="full")`。在 `chem_compute_call_tool` 使用同一 server 和 tool，将项目绝对路径填入下列 arguments。

```json
{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"sources":[{"engine":"gaussian","path":"run.log","level":"SCF"}]}}
```

批量时向 `sources` 追加对象，设 `parameters.workers=2`、`detail="compact"`。逐行看 `progress`、`delta`、`status`、`reason`，从 `io` 核对实际读取量。SCF 只取自洽场能。相关能、分层和基组重叠校正按实际来源选 MP2、CCSD(T)、ONIOM 或 CP。扫描失败先核对最后完整点和重启段。 观察量不能代替科学验收。

普通增长文件自动复核前缀。已经分别保存且核对过的分片可在单个 source 加 `parts=[{"path":"run.log","sha256":"首片完整摘要"},{"path":"next.part","sha256":"次片完整摘要"}]`，按顺序追加，首片与 path 一致。摘要不符时先核对来源。读取期间变化则重试该项，必要时用 `parameters.refresh=true` 冷读复验。

已核对的分片若在短重启段中间断行，补齐新片后可复用缓存里的旧段起始字节。`io.read_bytes` 只计实际读取的源字节，`parsed_bytes` 也计入为补齐跨片断行而重新解析的缓存字节。

## 反应路径与同位素

若同一 Gaussian 原始日志以双向 IRC 结束，紧前是过渡态 Opt/Freq，可用 `gaussian_gate_irc` 联查两份独立极小值日志。使用无约束计算的 `.log` 或 `.out`，用绝对路径指定三个原档。G16 在正常终止后打印的 `Initial command:` 属于新任务。以下 HCN → HNC 示例按 C、N、H 排列，`atom_map` 按该顺序列出各极小值的零基索引。电荷和多重度从过渡态读取。可在 `irc` 和两个极小值对象分别加 `expected_sha256` 固定原档。

```json mcp=gaussian_gate_irc case=linked_path
{"server":"gaussian","tool":"gaussian_gate_irc","arguments":{"path":"/path/to/project/isomer.log","irc":{"electronic_model":{"method":"HF","basis":"STO-3G","environment":"gas"},"minima":{"reactant":{"path":"/path/to/project/reactant.log","atom_map":[0,1,2]},"product":{"path":"/path/to/project/product.log","atom_map":[0,1,2]}},"expected_bonds":{"reactant":[[0,1],[0,2]],"product":[[0,1],[1,2]]},"expected_assignment":{"forward":"reactant","reverse":"product"},"min_imaginary_cm1":50,"irc_min_abs_mode_overlap":0.9,"bond_scale":1.2,"max_rmsd_angstrom":0.1}}}
```

这里的 50 cm⁻¹、0.9、1.2 和 0.1 Å 分别是示例的虚频绝对值下限、初始方向重合度下限、成键半径倍率和 RMSD 容差。按体系设定并核对预期键及分支归属。检查 `irc.mode_alignment.signed_overlap` 两向异号、`irc.transition_state.origin_rmsd_angstrom` 和 `irc.assignment`。仅有计数、单向或旧摘要时不能通过。缺少振动位移时找回完整频率输出，方向或端点不符先复核原子映射、模型和虚频振型。PASS 仅确认这些路径证据，温度、转动和自由能另查。

分开计算时用 `irc_endpoints`。同文件两向 IRC 在 `parameters.sources.forward` 和 `reverse` 填同一路径及各自零基 `segment_index`、`atom_map`。另给反应物和产物极小值、预期键、电荷、自旋、键长倍率和 RMSD 容差。把同一参数对象传给 `reaction_free_energies` 的 TS 构象 `irc`，复核一个虚频及路径起点。

已得到 `endpoints_matched` 时，可把返回的 `irc` 原样作为 `irc_endpoints.parameters` 再核对，不带 `prepare`，无需重写输入。即使端点是单独的 Opt、Freq 也保留嵌套的 `optimization` 和几何容差；只核对两支和端点，不能代替 TS 与势垒核验。

复查某个 IRC 点时，在 `irc_endpoints` 直接核对或 `prepare.phase="next"` 时另加同级参数 `parameters.path_scene={"direction":"forward","path_frame_index":1}`，明确电子模型。四份证据匹配后，用 `path_scene.document` 作为 `save` 的文档，随后按路径 `render` 查看所选帧或 `animation` 查看该方向。帧 0 是日志起始几何，不据此认定为 TS；按 `source.path_frames` 对应打印点号。坐标用 Å，已按 `atom_map` 排列。末帧是 IRC 末点而非另行优化的极小值；另一支单独选 `reverse`，不拼接、不插值。

同一 Gaussian 段若依次打印两组相反方向的点号、各自起点与完成标志，可给两方向填写相同段号。返回的 `path_direction` 标明所用方向。缺完成标志或第二方向缺起点时，回查原输出，必要时准备独立方向的运行。

Gaussian 也会在每个已计算点之后打印 `Point Number: n` 和 `Path Number: 1/2`。仅有这类进度行时，每向需要第 0 点起始几何、至少两个连续完整步，以及同向的 `Calculation of FORWARD/REVERSE path complete`。同一个示例可读取两向均在同一段的输出，令两向 `path` 和零基 `segment_index` 相同，保留各自的 `atom_map`。若达到第 100 点时日志打印 `Point Number100 in FORWARD path direction`，可继续识别该点。若末向缺完成标志，按 `recovery` 复查源段或准备独立方向重跑。[进度格式](https://theochem.cc/software/gaussian/irc/output/) · [Gaussian 09 公开输出](https://github.com/cclib/cclib-data/blob/master/Gaussian/Gaussian09/ansaBPFP2_acetylene_ircf_LQA.out)

QST3 依次提供反应物、产物和 TS 猜测。后两个结构各给一个零基 `atom_maps`，让三段遵循反应物原子顺序。若路由同时指定 TS、另一种 QST 或检查点几何，修正路由后重跑本地输入准备。下例只生成输入。

`gaussian_gate_transition_state` 与 `gaussian_gate_qst` 应提供含优化和频率的原始 `path` 或 `log_text`。自动接续的内部频率段须能核对紧前优化的电子态、几何、方法和基组。单独提供频率或解析摘要无法确认驻点来源。QST 检查还需原优化路由含 QST2 或 QST3。核对唯一虚频的位移和 IRC 后再判断连接关系。

清单也会检查各段几何，缺第三段的 QST3 必须先补齐并重新核对顺序。单步输入可用 `gaussian_audit_route` 的 `path` 或 `text` 读取跨行路由；多步要拆开核查。`gaussian_gate_qst` 对照原始日志的几何和频率，检查时需容纳完整输出。

若优化表全为 YES，末个表前的 `Cartesian Forces` 最大值和 RMS 却同时超出表中相应的力阈值，鞍点自动交接将返回 `gaussian_saddle_cartesian_force_review`。这是对完整笛卡尔残余力的独立复查条件，保留优化器在其坐标空间中的原判。查 `geometry_convergence.latest.cartesian_forces` 的 Hartree/Bohr 数值和行号，复核约束、冗余内坐标和虚频方向。可从该几何独立做笛卡尔 TS 优化与频率，再核 IRC 来源。

```json mcp=gaussian_gate_qst case=qst_source
{"server":"gaussian","tool":"gaussian_gate_qst","arguments":{"path":"/path/to/project/qst3.log","use_cclib":false}}
```

```json mcp=gaussian_render_qst3 case=mapped_cartesian
{"output_path":"/path/to/project/qst3.gjf","method":"HF","basis":"STO-3G","charge":0,"multiplicity":2,"coordinates":"C 0 0 0\nO 2.8 0 0\nH 1.08 0 0","sections":["O 2.8 0 0\nH 1.85 0 0\nC 0 0 0","C 0 0 0\nO 2.8 0 0\nH 1.4 0 0"],"atom_maps":[[2,0,1],[0,1,2]]}
```

用 `expected_assignment` 指定两个方向应对应的极小值。用各项的 `expected_sha256` 锁定回收文件。方向证据要求连续点号、起始几何，以及每个点从点号到下一点或完成标志之间至少一帧坐标，取区间末帧。失败时按 `recovery` 的角色及 `failed_source` 的路径和段号回查。若 `reaction_free_energies` 返回 `irc_mode_recovery`，先按建议回查 TS 位移或原子映射，再决定是否用现有引擎入口准备两向路径。

同段 Opt/Freq 已收敛且仅有一个达到指定阈值的虚频时，可从该段几何准备两份 Gaussian IRC 输入。例中为气相命名基组，分别用 `CalcFC` 和独立检查点。给出 `task_id` 时核对已收集父任务的输出身份。将 `jobs` 中各自的 `task_id`、输入路径和任务族交给项目准备与提交入口。若单向失败，指定 `directions=["reverse"]` 或 `["forward"]`，使用新前缀准备该向。可对已完成的一向使用 `phase="endpoint"` 及 `direction` 从末点生成 Opt/Freq；验证正频极小值后再比较端点并计算速率。 [Gaussian IRC 手册](https://gaussian.com/irc/)

转移 TS 或端点前核对源路由。`ModRedundant`、`ReadFreeze`、`ReadOptimize` 或 GIC 等设置可能限定优化空间。自动生成的笛卡尔输入不携带这些约束，遇到 `gaussian_irc_seed_constraints_require_review` 时先核对原约束和辅助输入，确认研究目标后选用适合的驻点与频率证据。不要直接删去原路由的约束重试。

分步提供优化和独立频率时，在 `prepare.optimization` 指定优化输出路径与 `max_rmsd_angstrom`。频率段与优化几何一致仍须复核原优化约束。

若已在本项目分析过日志，可将顶层 `source_path`、`segment_index` 换为 `task_id`：`phase=paths`、`next` 取已分析 TS，`phase=endpoint` 取指定方向的 IRC。仅回查任务明确登记的单一项目内日志与分析段，核对文件摘要。多候选或另需轨迹证据时仍显式选择来源。手填路径与任务记录矛盾时先核对任务，不要改名覆盖既有输入。

```json mcp=visualization_molecular_analysis case=irc_prepare
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"gaussian","source_path":"ts.out","segment_index":0,"output_stem":"path","parameters":{"prepare":{"phase":"paths","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"nprocshared":1,"memory":"1GB"}}}}
```

Gaussian 16 自动接续的 Opt/Freq 可省略 `segment_index` 选末段。程序核对紧前优化、内部 Link1 标记、几何和方法基组。独立频率任务仍需另给优化来源。单向 IRC 的 Path Number 1 可能是反向，按方向标题和连续确认点判读。有 `CURRENT STRUCTURE` 时取校正坐标，排除检测到势能面极小值时未确认的最后预测点。

校正迭代用尽时先检查失败点和两向记录，再从原鞍点只重算失败方向。以下示例将步长降到 0.05 Bohr，每 8 个预测步重算 Hessian，需方法支持解析二阶导数。两个可选字段都取非零整数。`gaussian_step_size` 的正值单位为 0.01 Bohr，负值按绝对值取 0.01 amu¹ᐟ² Bohr。`gaussian_recalc` 负值表示每隔指定数目的校正步更新。省略时保留引擎默认设置。[Gaussian IRC 选项](https://gaussian.com/irc/)

```json mcp=visualization_molecular_analysis case=irc_retry
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"gaussian","source_path":"ts.log","output_stem":"hcn-retry","parameters":{"prepare":{"phase":"paths","electronic_model":{"method":"HF","basis":"6-31G(d)","environment":"gas"},"min_imaginary_cm1":50,"max_steps":90,"nprocshared":1,"memory":"1GB","directions":["reverse"],"gaussian_step_size":5,"gaussian_recalc":8}}}}
```

G16 双向路径可共用起点。仅在有明确检查点结构、原子序号和顺序匹配时，才从 `Geom=AllCheck` 的坐标回显补足起点。将文件 SHA-256 填入下例，分别用 forward 和 reverse 准备端点。遇到 `irc_corrector_convergence` 先核对末个已确认点、步长和 Hessian，不能把校正失败的预测坐标当端点。两向相同的键连可能触发 `same_or_indistinguishable_endpoints`，例如 NH₃ 翻转，需另看构型。方向颠倒会触发 `irc_endpoint_assignment_mismatch`。

```json mcp=visualization_molecular_analysis case=checkpoint_endpoint
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"gaussian","source_path":"isomer.log","output_stem":"hcn","parameters":{"prepare":{"phase":"endpoint","direction":"forward","expected_sha256":"<log.sha256>","electronic_model":{"method":"HF","basis":"STO-3G","environment":"gas"},"min_imaginary_cm1":50,"max_steps":48,"nprocshared":1,"memory":"512MB"}}}}
```

最低点检查通过后若有 `gaussian_rotational_temperature_overflow`，可核对键连，但热化学不可采用。对近线性分子应检查线性、振动自由度和转动配分函数，按需重新优化并计算频率。证据包遇到截断、来源改变、无效频率、转动溢出或无效热化学记录时，即使已有通过回执也不能提升资格。

```json mcp=visualization_molecular_analysis case=irc_identity
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","engine":"gaussian","parameters":{"charge":0,"multiplicity":2,"atomnos":[6,8,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"sources":{"forward":{"path":"forward.out","atom_map":[0,1,2]},"reverse":{"path":"reverse.out","atom_map":[0,1,2]},"reactant":{"path":"reactant.out","atom_map":[0,1,2]},"product":{"path":"product.out","atom_map":[0,1,2]}},"expected_bonds":{"reactant":[[0,2]],"product":[[1,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}}}}
```

已有一向输出时，用 `phase="next"` 一次判断两向。TS 频率输出由顶层 `source_path` 指定。若 OptTS 与 Freq 分开运行，再填 `prepare.optimization` 的 `path`、`segment_index` 和 `max_rmsd_angstrom`，可附源摘要与任务 ID。两段原子顺序不同时，`optimization.atom_map` 按频率段原子顺序给出优化段零基索引。准备时核对两个段，返回的 `source.optimization` 可用于 TS 构象的热化学引用。

将各向回收输出填入 `paths`，附原子映射、可选的 `task_id`、段号及摘要。只有任务 ID 时先查项目状态和回收，避免重复提交。确认中止的方向可列入 `retry_directions`，使用新 `output_stem` 从原 TS 重跑该向。已完成方向从末帧生成自己的 Opt/Freq。带回 `minima.reactant`、`minima.product` 后，只有 `endpoints_matched` 才把返回的 `irc` 交给 TS 构象的自由能参数。某个端点若分开做 Opt 与 Freq，在该端点的来源项内填 `optimization`，将返回的同一引用也用于对应的极小值构象。正逆速率用同一温度的完整反应报告交给项目动力学入口。生成器支持气相及直接写在 route 上的简式 PCM/CPCM/SMD 溶剂设置。

若端点 Opt/Freq 已确认中止，用 `retry_minima=["reactant"]` 或 `["product"]` 与新 `output_stem`，从那一向已核验的 IRC 末帧重新准备。几何、电子态、模型或来源摘要冲突时，先校对相应证据。

只补反向时，在下例 `prepare` 中加 `"directions":["reverse"]`；反向有失败输出时再填 `paths.reverse` 并加 `"retry_directions":["reverse"]`，另选新 `output_stem`。这是从原 TS 重启，不从半截轨迹续走。失败日志可提供路径和 `expected_sha256`，新输入回执列出 `retry_source`；成功后接到极小值优化仍须明确 `atom_map`。未选方向保留可用证据，不另写输入。省略 `directions` 默认准备双向，`retry_directions` 仅授予重试许可，不限制另一支。

只有一支收齐时，`endpoint_source` 是回收文件，`endpoint_preview` 是单支几何核对，不是双向归属。`terminal_angstrom` 与 `optimized_angstrom` 按统一原子顺序列出各自原坐标，RMSD 经刚体配准。`geometry_only` 未核对预期成键；`geometry_and_expected_bonds_consistent` 表示与预期相符，不能排除另一支也达到同一极小值。冲突的极小值留在 `rejected_minimum`，不传给下游。只有 `endpoints_matched` 才确认双向匹配。

```json mcp=visualization_molecular_analysis case=irc_next
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts.out","segment_index":0,"output_stem":"next","parameters":{"prepare":{"phase":"next","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"irc":{"charge":0,"multiplicity":2,"atomnos":[6,8,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"expected_bonds":{"reactant":[[0,2]],"product":[[1,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}},"paths":{"forward":{"path":"forward.out","atom_map":[0,1,2]}},"nprocshared":1,"memory":"1GB"}},"engine":"gaussian"}}
```

反应对账：重开报告后看 `reactions[].balance.terms` 或导出 XLSX “Reaction terms”，用条件 ID 和物种名在 “Conformers” 回查全部构象的原始日志、段号、能量和权重。普通方程反应物系数为负、产物为正；`included_standard_shift_kj_mol` 是自由能中已包含的标准态改变量，不要再加一次。声明的元素数（键为原子序数）和电荷差不是实际验证结果；被拒绝的反应留存原声明与已知物种读数，不给出带符号能量。缺失焓不填 0。交换反应的分子项不含外部储库，完整的绝对循环另看 `cycle_delta_g_ev`、电子/质子数和参考值；缺少实验参照时不能由此冒充实测电势。

同一反应的溶剂核对：`conditions.environment` 与 `solvation_model` 是声明；`route_corrections` 和 `solvation_keywords_by_species` 只列日志中可见的模型关键词，不证明全部介质设置相同。一个物种的构象或同一步的参与物（包括 TS 和交换参照）不能把 CPCM、SMD 混算。不同介质或理论层级请分列 `cases` 独立核算；未参与本式的物种不改变本式判定。

若两端各按一个整体计算，且 TS、反应物与产物各采用一个驻点，可在 `phase="next"` 明确给出热条件和三处简并度。仅在 `endpoints_matched` 后，将返回的 `reaction_request` 原样作为本工具的下一次输入。它锁定三处驻点、两向路径与原子映射，不预判热化学合格。逐项检查温度、标准态、虚频及正逆势垒；如需以虚频矢量验证起步方向，在 `thermal` 显式指定 `irc_min_abs_mode_overlap`，没有位移证据时不应报告势垒。分离反应物、不同化学计量或多构象集合须分别建模。

`write_stationary_xyz=true` 另在项目内写入三份带电荷、多重度与来源摘要的 ExtXYZ，路径见 `structures`。两端是经核验的优化极小值，不是 IRC 的末步坐标。只需热表时可省略该选项。

只有 TS 候选优化结果时，先用 `output_summaries` 的 `include_thermal_sources:true` 核实来源。把 `thermal_source` 完整填入下例 `optimization`，另指定独立频率几何匹配容差 `max_rmsd_angstrom`，同步路径与段号。输入保留原子打印顺序、电荷、多重度和支持的溶剂，不假设成键或复用轨道。此时仅生成独立频率输入，尚不能认定为 TS。

```json mcp=visualization_molecular_analysis case=irc_opt_frequency
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts-opt.out","segment_index":0,"output_stem":"split-gaussian","parameters":{"prepare":{"phase":"frequency","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"irc":{"atomnos":[8,6,1],"charge":0,"multiplicity":2},"nprocshared":1,"memory":"1GB","parent_atom_map":[1,0,2],"optimization":{"path":"ts-opt.out","segment_index":0,"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000","expected_segment_sha256":"0000000000000000000000000000000000000000000000000000000000000000","max_rmsd_angstrom":0.001}}},"engine":"gaussian"}}
```

若 IRC 端点也只有优化，在下例 `prepare.minima.product` 或 `reactant` 仅传 `optimization` 和公共顺序到打印顺序的 `atom_map`。核对端点结构后将只生成缺失的 Freq，保留已有优化。将返回的 `jobs[].review_source` 加实际输出路径，交给 `output_summaries`。把新 `thermal_source` 合并到对应端点（保留嵌套 `optimization`）；对 TS 则用其 path、segment_index 更新顶层 source_path、segment_index，其余锁定字段放 `prepare`，保留优化引用，转 `phase:"next"`。不接受改段、改标题或优化后另一个构象。

```json mcp=visualization_molecular_analysis case=irc_barrier
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts.out","segment_index":0,"output_stem":"next","parameters":{"prepare":{"phase":"next","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"min_imaginary_cm1":50,"max_steps":30,"irc":{"charge":0,"multiplicity":2,"atomnos":[6,8,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"expected_bonds":{"reactant":[[0,2]],"product":[[1,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}},"paths":{"forward":{"path":"forward.out","atom_map":[0,1,2]},"reverse":{"path":"reverse.out","atom_map":[0,1,2]}},"nprocshared":1,"memory":"1GB","minima":{"reactant":{"path":"reactant.out","atom_map":[0,1,2]},"product":{"path":"product.out","atom_map":[0,1,2]}},"write_stationary_xyz":true,"thermal":{"label":"transfer","temperature_k":298.15,"reference":"1atm","target":"1M","degeneracies":{"reactant":1,"ts":1,"product":1}}}},"engine":"gaussian"}}
```

在同一路径比较高层级单点校正时，保留 `thermal` 并声明 `prepare.single_point_model`。下例水溶液中三份驻点、两条 IRC 的输出均按 C/O/H 打印；公共顺序为 O/C/H。请按实际原子顺序、方法、溶剂和 RMSD 容差修改。仅在端点、热表和所声明核验均通过时生成独立 SP 输入，不提交、不续用轨道。

```json mcp=visualization_molecular_analysis case=irc_composite
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts.out","segment_index":0,"output_stem":"correction-gaussian","parameters":{"prepare":{"phase":"next","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"Water","solvation_model":"SMD"},"min_imaginary_cm1":50,"max_steps":30,"irc":{"charge":0,"multiplicity":2,"atomnos":[8,6,1],"bond_scale":1.2,"max_rmsd_angstrom":0.1,"expected_bonds":{"reactant":[[1,2]],"product":[[0,2]]},"expected_assignment":{"forward":"product","reverse":"reactant"}},"paths":{"forward":{"path":"forward.out","atom_map":[1,0,2]},"reverse":{"path":"reverse.out","atom_map":[1,0,2]}},"nprocshared":1,"memory":"1GB","minima":{"reactant":{"path":"reactant.out","atom_map":[1,0,2]},"product":{"path":"product.out","atom_map":[1,0,2]}},"write_stationary_xyz":true,"thermal":{"label":"transfer","temperature_k":298.15,"reference":"1atm","target":"1M","degeneracies":{"reactant":1,"ts":1,"product":1}},"single_point_model":{"method":"MP2","basis":"def2-TZVP","environment":"Water","solvation_model":"SMD","max_rmsd_angstrom":0.001},"parent_atom_map":[1,0,2]}},"engine":"gaussian"}}
```

检查 `single_points.status` 与 `jobs`。回收后，把每项 `review_source` 加入 `output_summaries.parameters.sources`，补上实际 `path` 和所选 `segment_index`，设 `include_thermal_sources:true`。将各行 `thermal_source` 按 job 的 `role` 填回上例的 `prepare.single_points`（`reactant`、`ts`、`product`），不手抄能量。仅缺项会再次给出输入，混用标题或来源应重审。齐全后用返回的 `comparison_request` 调用本工具。基准 `thermal` 与校正 `corrected` 各自计算；只对完全相同的热源、路径与条件，按 G + E(SP) − E(原) 比较。XLSX 的 Comparisons 页和 `comparisons` 返回反应差值变化与正、逆势垒变化，均为校正减基准，单位 kJ/mol。核对 `runs` 各项状态，`ready_for_comparison` 本身不是计算结果。

将 `comparison_request` 加顶层 `plot_path:"barriers.plot.json"` 和 `parameters.plot_reaction:{"label":"transfer","compare":["thermal","corrected"]}` 可并排重开两套 Gibbs 台阶。各自以本组反应物为零，非连续 IRC；左蓝、右橙，差值均右减左。若要比同端点的两个 TS，将两份 `reaction_request` 的 engine 与 parameters 原样放入 `cases`，分别加 id 为 A、B，使用 `parameters.compare:[["A","B"]]` 和 `parameters.plot_reaction:{"label":"transfer","compare":["A","B"]}`。仅比较已核对为同一反应、同一模型且共用两端构象与来源的路径。不同端点仍可能返回净反应差，但不据此归因于过渡态或画双路径图。用 `visualization_scientific_plot` 的 load 和 export 查数值、输出 SVG。

若 `phase:"next"` 的方向行出现 `irc_terminal_connectivity_mismatch`，按公共原子序检查 `terminal_bonds` 与 `expected_bonds`。方向标签不代表反应物或产物。两端恰好对调时只建议 `assignment_candidate`，不会交换方向或写错误的优化输入。确认编号、成键阈值和反应定义后才用该建议更新 `prepare.irc.expected_assignment` 并重新调用；两向回到同一侧时不推断分配。此筛查不替代最终优化、频率、立体化学与 RMSD 复核。

从已复核的虚频分别试做正、负位移的极小值优化时，先 `import` TS 输出，再 `vibration` 查看最后一帧的目标位移。将场景的 `source` 整体填入 `mode_review`，也可用下文 `vibration_request` 回读场景的 `source`。按实际 TS（及伴随文件）摘要、段号、溶剂和原子映射替换下例，不要手造标题或沿用示例索引。

```json mcp=visualization_molecular_analysis case=mode_seeds
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"irc_endpoints","source_path":"ts-water.out","segment_index":0,"output_stem":"water-check","parameters":{"prepare":{"phase":"mode_seeds","electronic_model":{"method":"HF","basis":"def2-SVP","environment":"Water","solvation_model":"SMD"},"irc":{"atomnos":[8,6,1],"charge":0,"multiplicity":2},"nprocshared":1,"memory":"1GB","parent_atom_map":[1,0,2],"min_imaginary_cm1":50,"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000","mode_review":{"analysis_id":"analysis.0000000000000000000000000000000000000000000000000000000000000000","mode_index":0,"frequency_cm1":-100,"amplitude_angstrom":0.1,"unit":"angstrom","frame_index":0,"displacement_convention":"cartesian"}}},"engine":"gaussian"}}
```

已有任务只保存了解析摘要时，先用 `visualization_molecular_analysis` 的 `operation:"from_task"`，给出 `project_root` 和 `task_id`。例如登记项目内 `run/ts.out` 时，用 `chem_compute_project_analyze`、`backend:"local"`，将 `workdir` 明确设为该输出所在的 `run` 目录，`log_path` 给文件的项目内绝对路径。批量 `local_outputs` 不传 `workdir`，用本地分析登记的确切项目源路径。仅当已回收或本地登记的输出清单唯一、位置、字节数、摘要和所选段可核对时，才能自动重读。旧任务没有记录项目源路径时仅检查原登记目录。多文件、日志移动或原件缺失时不要改用同名文件；按已核对的 `source_path`、`segment_index` 显式 `import`。回读出的数组不代表计算已收敛，也不补造缺失的位移。

如果 TS 通过本地输出登记或已回收任务取得，`import` 时携带登记的 `task_id` 与项目内 `source_path`、`segment_index`。复查 `vibration` 后，保持场景 `source` 不变，并将同一个 `task_id` 放到 `irc_endpoints` 请求顶层。已绑定任务的场景不能去掉任务号改作普通文件续算；有摘要但无坐标或位移不代表有可用虚频。

位移采用与场景一致的最大单原子笛卡尔位移，按 Å 计；实际坐标重新从锁定的模式计算。检查 `jobs[].sign` 和输入，再按各自 `review_source` 配合输出路径复核优化与频率。± 只是本征向量两侧，**不代表** forward/reverse 或反应物/产物，不替代 IRC 验证；这一步不生成势垒。

在 `phase:"next"` 中，若 TS 和两向 IRC、极小值分别有已分析且唯一的登记输出，可直接用顶层 `task_id` 代替 TS 的 `source_path`，给 `prepare.paths.forward` 等项用 `{"task_id":"irc-forward","atom_map":[0,1,2]}` 代替手抄文件名。`prepare.minima.reactant`、`product` 同理；映射和端点身份仍由你核对。没有完成回收/分析的分支保持等待。需要从多个文件或多个段中另选时，显式核对 `path`、`segment_index` 和来源锁；不自动选最后一项，不根据任务名推断构象。

若已有双向 IRC，核对位移后优化出的极小值确属路径两端时可复用，不用再次优化。将各 job 的 `review_source`（保留 `atom_map`、`include_evidence:true` 与 `candidate_id`）补实际 `path` 和 `segment_index`，送入 `output_summaries.parameters.sources` 并设 `include_thermal_sources:true`。按**复核后的分子身份**把每行 `thermal_source` 原样给 `phase:"next"` 的 `prepare.minima.reactant` 或 `product`。标题和段号不符、原子映射无效时停下复核；还需通过两向 IRC 端点、电子态、频率与最终热表检查。只有位移优化结果不能证明路径。

若希望在端点优化前核对方向，沿用上例 `phase:"next"`，去掉未回收的 `minima` 项并显式给出 `thermal.irc_min_abs_mode_overlap`（例如 0.90）。单侧路径尚缺时只准备缺的 IRC，另一侧显示 `awaiting_opposite_irc`。两向均有时，先核对首步沿虚频位移引起的原子对距离变化是否反向。成功后在 `mode_check.signed_overlap` 查看有符号重叠，并用顶层 `vibration_request` 回看位移；同向或位移来源无法确认时不会生成端点优化或频率输入。正负号取决于本征向量约定，不能代替最终端点匹配。未声明重叠阈值仍按独立分支接续。

在 `thermal` 明确设 `irc_min_abs_mode_overlap` 并通过两向首步核对后，可将热表 TS 构象行的 `vibration_request`（XLSX 的 Conformers 页同名 JSON）作为本工具参数直接回读位移动画，仅按需改 `parameters.amplitude_angstrom` 和 `frame_count`。热表 `imaginary_modes.mode_index` 索引已去掉刚体模式的频率表，**不是**原文件的位移列号。以 `irc_mode_alignment.source_mode_index` 和场景 `source.mode_binding` 复核实际模式、排序和来源；正负位移本身不定义反应方向。无唯一位移、受限 TS、缺模式时不生成对应请求；来源变更需重做热表。原 `document`/`path` 入口仍按文件数组零基取模式。

将返回的 `reaction_request` 原样用于 `visualization_molecular_analysis`，另加顶层 `plot_path:"transfer.plot.json"` 与 `parameters.plot_reaction:{"label":"transfer"}`。多条件 `cases` 必须在 `plot_reaction` 内指定 `case_id`。用 `visualization_scientific_plot` 的 `load`、`export` 打开或导出图。台阶以反应物系综 Gibbs 自由能为零，单位 kJ/mol，仅表示离散驻点，不是 IRC 电子能曲线。无 TS 的反应仅绘两端；反应不完整时查 `plot.reason` 与构象明细，不补点。

每个同位素和温度各建一个 `reaction_free_energies` case。各 case 的 TS、两向 IRC、端点和其他构象都要有按原子映射核对的打印质量。同温、同方法、同溶剂和同标准态的两个 case 可计算正逆经典 Eyring 速率比。在下例中用完整批量返回替换 `molecular`。比较要求两案的映射反应和构象简并度一致。材料不足时检查对应比较项的 `reason`。该比值采用所给系综和经典过渡态理论，隧穿和回穿需另有证据。

```json mcp=reaction_profile_isotope_rates case=irc_isotopes
{"server":"reaction-profile","tool":"reaction_profile_isotope_rates","arguments":{"molecular":{},"pairs":[{"numerator":"light","denominator":"heavy"}]}}
```

默认 `rate_model="classical_eyring"`。显式指定 `rate_model="wigner"` 时，每个 TS 构象须有完整频率、一个负虚频和独立双向 IRC。按构象的简并度和同温 Gibbs 自由能加权各自的 `1 + x²/24`，其中 `x = h*c*100*abs(nu_imag)/(k*T)`，波数用 cm⁻¹，温度用 K，`c` 用 m/s。1000 cm⁻¹ 和 `x <= 2` 是工具对该低阶估计的上限，可收紧。正逆速率使用相同的有效因子，保留热力学详细平衡。速率为 s⁻¹，KIE 和修正因子均无量纲。用 `wigner.numerator_members` 和 `denominator_members` 核对权重、波数和源段。若虚频、路径或构象缺证，按比较项的 `reason` 校对并重新生成批量报告。超出上限时可另报经典速率。低阶 Wigner 的适用范围是弱隧穿及近抛物线势垒。 [RMG-Py Wigner 模型](https://reactionmechanismgenerator.github.io/RMG-Py/reference/kinetics/wigner.html)

```json mcp=reaction_profile_isotope_rates case=irc_isotopes_wigner
{"server":"reaction-profile","tool":"reaction_profile_isotope_rates","arguments":{"molecular":{},"rate_model":"wigner","wigner_max_imaginary_cm1":1000,"wigner_max_dimensionless_frequency":2,"pairs":[{"numerator":"light","denominator":"heavy"}]}}
```

Multiwfn 先用 `operation="capabilities"` 核对后端。小样例使用 `operation="multiwfn"`、`source_path`、`resources={"threads":1,"memoryBudgetBytes":536870912}`。规范闭壳层 FCHK 用 `family="reactivity"`、`native_operation="run"`，确认 condensed 可用后再引用冻结轨道 Hirshfeld 指标。ESP 用 `surface/analyze` 与 `parameters={"function":"esp","isovalue":0.001,"quantitativeGrid":{"mode":"spacing","spacingBohr":0.5}}`。RDG 用 `interaction/generate` 与 `parameters={"method":"rdg","fragments":[],"quality":{"mode":"dimensions","dimensions":[20,20,20]}}`。网格仅供试跑。将返回的分析对象作为 `export_data` 的 document，指定 `format="xlsx"` 和新 output_path，三维场保留原 Cube 和 SHA-256。

## 检查点转换与轨道

相对文件名以 `workdir` 为准。本机和远端转换均在目标目录下暂存，检查产物非空后以硬链接发布，已有同名目标不会被替换。远端使用无软链接的物理目录和普通输入文件。若文件系统不支持硬链接，保留源文件并选择有权限且支持硬链接的目标目录。Multiwfn 单轨道检查每项给一个 `orbital_ids`，例如对同一份 OH 双重态 FCHK 分两项给 `["alpha:5"]` 与 `["beta:4"]`。先核对实际占据数，不能将零基前线轨道索引直接传给一基的 cubegen。

远端转换先查模块、授权路径和文件身份。每次写到不存在的新文件，先核对回包中的进程退出码，再用 remote_checksum 与 remote_transfer_get 核对远端与本地 SHA-256。若返回 output_path_exists，保留已有结果。目录、模块、路径或输入失败时先查原文件和执行错误。formchk → unfchk → formchk 可能增补对称性记录，要对比几何、电子数、轨道能与系数，不能要求整个文件哈希相同。

```json mcp=gaussian_formchk case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_formchk","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","chk_path":"oh.chk","fchk_path":"oh.fchk"}}
```

```json mcp=gaussian_unfchk case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_unfchk","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","chk_path":"oh.fchk","fchk_path":"round.chk"}}
```

```json mcp=gaussian_extract_geometry_from_chk case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_extract_geometry_from_chk","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","chk_path":"oh.chk"}}
```

```json mcp=gaussian_cube_density case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_cube_density","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","fchk_path":"oh.fchk","cube_path":"full120.cube","density_scope":"full","grid":"120"}}
```

```json mcp=gaussian_cube_mo case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_cube_mo","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","fchk_path":"oh.fchk","cube_path":"alpha5.cube","spin":"alpha","mo":5,"grid":"80"}}
```

```json mcp=gaussian_cube_spin_density case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_cube_spin_density","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","fchk_path":"oh.fchk","cube_path":"oh-spin_density.cube","grid":"80"}}
```

```json mcp=gaussian_cube_esp case=oh_checkpoint
{"server":"gaussian","tool":"gaussian_cube_esp","arguments":{"backend":"remote","target":"cluster","workdir":"/path/to/oh","module":"Gaussian/16.A03","authorization_ticket_path":"/path/to/ticket.yaml","fchk_path":"oh.fchk","cube_path":"oh-esp.cube","grid":"80"}}
```

[G16 cubegen 手册](https://gaussian.com/cubegen/) 区分 Density 与 FDensity。默认 density_scope="frozen_core" 保留 Density=SCF。核对全部显式电子时指定 "full" 对应 FDensity=SCF，赝势芯电子不在波函数中。gaussian_build_postprocess_node 的 cube_property 对应 density 或 full_density。开壳层按所选通道给出从 1 起算的 mo。spin="alpha" 和 "beta" 对应 AMO、BMO，正式节点用 alpha_orbital、beta_orbital 和 molecular_orbital 编号。默认 "default" 保留 MO 选择，不能由文件名推定自旋。

本例为 OH 中性双重态，UHF/STO-3G 有 5 个 α 与 4 个 β 电子。由 FCHK 确定占据后可将上例改为 spin="beta"、mo=4 并换新文件名。核对网格原点、三个步长向量和原子顺序。电子密度和自旋密度分别积分，轨道幅值先平方，静电势不用于计数。源网格以 Bohr 表示时用步长矩阵行列式的绝对值作体元。visualization_molecular_analysis 的 integrate 若返回单位 (e/bohr^3)*angstrom^3，需除以每 Bohr 对应的 Å 数的三次方；已转成 e 时不再换算。改变网格密度复核数值收敛。受测 OH 全电子积分在 80³、120³ 时约 8.95、9.00，冻结芯在 80³ 时约 7；这些数值只适用于这个算例。

## 电子结构与振动

对格式化检查点，先用下面的本地读取核对 `parsed.geometry.coordinate_count_matches_atoms`、元素顺序和 `parsed.cclib.last_atomcoords`（Å）。`parsed.frontier.channels` 给出 eV 单位的各自旋通道轨道能和能隙。检查点单独不能说明作业终止状态，另用同一任务的输出核对。使用 `gaussian_check_chk` 时，本地二进制文件存在只证明文件可见，格式与轨道身份仍需核实。

几何和轨道检查分别返回。`parsed.geometry.orbital_error` 有值时，核对总电子数、α 和 β 电子数、多重度与各通道轨道能的长度。坐标或轨道能含下划线、非有限值或截断的指数时，分别检查 `fchk_geometry_missing_or_incomplete` 和 `fchk_orbital_data_invalid`。即使几何完整，也不能用损坏的轨道能推算能隙。遇到这些错误或非限制性波函数缺 β 能量时，从原检查点重新转换并核对摘要。ROHF 的共用能量轴保留两个占据上限。

```json mcp=gaussian_parse_fchk_with_cclib case=frontier_fchk
{"server":"gaussian","tool":"gaussian_parse_fchk_with_cclib","arguments":{"path":"/path/to/project/h2.fchk"}}
```

`gaussian_profile.local.executable_paths` 提供可用的本机程序。由 cclib 序号转给 `gaussian_cube_mo` 前，先确认波函数、旋量通道与轨道顺序匹配。普通闭壳层的 `mo` 用从 1 起算的高斯轨道号，即 `homo.index + 1`。不把开壳层的两个通道当成一串轨道。缺少 `cubegen`、`unfchk` 或 `newzmat` 时保留原文件和可用的解析结果，不报告已生成体数据。

用 `gaussian_parse_nmr` 的 `checks` 检查每个核的屏蔽张量。查看 `family_evidence.nmr_isotropic_preview` 中的核序号与 ppm 屏蔽值。化学位移还需同条件的参考屏蔽值。TD 输出用 `gaussian_parse_tddft` 和 `checks=["tddft"]`，核对激发能（eV）、波长（nm）与振子强度。遇到截断或非有限值，先核对完整表和段落，再交给光谱工具。EPR 的 [Prop=EPR](https://gaussian.com/prop/) 请求各向异性超精细耦合，不能单凭该关键词认定已有 g 张量。

```json mcp=gaussian_parse_nmr case=shielding_tensor
{"server":"gaussian","tool":"gaussian_parse_nmr","arguments":{"path":"/path/to/project/nmr.log","checks":["nmr"]}}
```

用分子分析的 `import` 将目标段保存到项目内的 `h2.json`，或直接将返回的 `document` 替换下例的 `path`。轨道序号从 0 开始，能量与间隙单位为 eV。分自旋核对 `channels`。缺少占据或轨道能量时，检查 `occupation_unavailable` 或 `missing_energy_indices`，对应间隙留空。先核实原始本征值行和波函数，再重新导入。该间隙是轨道能量差，不能直接当作光学激发能。

```json mcp=visualization_molecular_analysis case=frontier
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"orbitals","path":"h2.json"}}
```

同一段正常终止后又打印温压、转动对称数、IR 强度或第二个终止标记时，增量轮询与完整重读都会撤回该段能量。重新获取包含作业边界的输出后复核。空频率行不能用于拼接谱线。遇到 `gaussian_invalid_thermal_record`，按最后一个温压块检查缺失、溢出或相互冲突的数值。独立核实过的 SCF 能量仍可用，损坏的热化学项不得代入反应自由能。

下面的 `poll` 示例返回的 `evidence.thermochemistry.rotational_symmetry_number` 是同一温压块打印的无量纲转动对称数。未打印时留空。比较两个引擎的自由能时先核对这一项、温压及振动处理方式。程序保留原始 G，不自动更改对称数。

用同一 `document` 检查 `thermochemistry.correction_reference`。有 MP 或 CC 总能时，只有打印的热校正和总量能在 0.000002 Eh 内唯一匹配电子能，才派生校正。若缺项或相互矛盾，核实原日志对应方法和段后重新导入，勿从 SCF 行自行相减。见 [GQ11](decisions.md) 和 [Gaussian 16 MP2 原始输出](https://github.com/cclib/cclib-data/blob/fe0f0f7fa4a36e3693a6ec36c5ce6250627bd7cf/Gaussian/Gaussian16/mp2_avdz_freq_tight.log#L1765)。大内存作业的 `MaxMem=` 后可能紧跟数字，读取时兼容该写法，勿改原日志。FCHK 只接受段 0 或省略段号。xTB 导出的 `g98.out` 可用于复核振动和 IR，其占位字段不能作为 Gaussian 电子结构或正常结束的证据。

```json mcp=visualization_molecular_analysis case=thermal_table
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"tables","path":"h2.json"}}
```

用 `visualization_molecular_analysis` 的 `output_summaries`，传 `parameters={"sources":[{"engine":"gaussian","path":"water.log","level":"SCF"}]}`。批量时追加 sources。末段失败可在单项加 `segment_index=0` 回查首段，历史成功不代表重启成功。文件替换后可在 parameters 加 `refresh=true` 强制复核。

**从频率清单查看虚频。** 若 `chem_compute_research_orchestrate` 比较两个已有构象时报告 `stationary_point_modes_invalid`，先核对 `source_evidence` 中的 `vibrations.imaginary_modes` 与预期模式数。若返回 `conformer_comparison.imaginary_review_request`，将它直接交给 `visualization_molecular_analysis` 复查有负频的原任务，无需重填来源。手动选择日志时，在 `output_summaries.parameters` 加 `"imaginary_review":true`。在 `rows[].imaginary_review.modes` 或 XLSX 的 Imaginary review 页选择负频对应的 `vibration_request`。若 ORCA 日志没有位移表，可在来源项给配套 `mode_source:{path,expected_sha256}`（.hess）；不猜文件。各模式按最大原子笛卡尔位移归一化，`leading_atoms` 同时列场景与原日志的零基索引。动画默认最大位移 0.1 Å，不是动力学轨迹，也不证明得到过渡态。没有可读位移不能当成没有负频。

若看到 `gaussian_optimization_step_number_missing`、`gaussian_optimization_convergence_table_missing` 或 `gaussian_optimization_convergence_table_incomplete`，先找回同一计算段含 `Step number`、收敛表与优化终止标记的完整原始日志。仍可查看已打印的负频数值，但不要手填步号、拼接其他计算段或据此构造位移。分批补频率时，先核对 `optimization.recovery` 与 `geometry_review`：末步记录不全的项单独找回，不能借用前一步的表；其余项仅对确实缺频率的代表准备输入，不重算整批。

要从复查过的场景试调结构，保持正振幅、帧数为 4 的倍数，`export_data` 指定 `format:"xyz"`、`parameters:{"mode_extrema":true}`，生成正负两个试探构型。沿用回包的 `candidate_preview_template`，补充引擎、结构 SMILES 和 RMSD 阈值，复查连接关系和电子态后再选帧准备独立优化。不自动运行或计入热力学集合。

**只需从优化后的代表结构写 NMR 输入？** 在 `optimization_review` 对应引擎的选项（或直接给 `conformer_inputs` 的 `optimization_source` 同级参数）声明 `"followup_kind":"nmr"`、电荷 `charge` 和多重度 `multiplicity`，删除 `single_point_model`。核对选定构象后仍按原方法传 `optimization_selection`。只写同层级的独立 NMR 输入，不重复生成频率或高层级单点文件，不投递。拿到输出后，将候选的 `review_sources.nmr` 作为 `spectra_batch` 的来源项，补入结果文件或任务、明确允许的 `max_rmsd_angstrom`、元素、展宽及参考物。保留原优化日志和输入；会复核摘要、标题、路由、电子态和坐标。普通谱线的 `atom_index` 对应 NMR 输出，`optimization_atom_index` 对应原优化日志，均从零计。该检查不代替核种、电子结构及参考物适用性判断，尤其开壳层体系不能仅凭屏蔽差作实验位移指认。

**从任务列表直接读谱。** 对 `chem_compute_project_tasks(view="results")` 中已分析、只有一份登记日志的任务，在 `spectra_batch.parameters.sources` 的该项用 `task_id` 和该行的 `analysis_id` 代替手填引擎、路径和作业段。仍须给出 `kind`、`method`、`basis`、`fwhm` 及相应谱种参数。例如手填参考的 NMR 需指定 `element` 和同层级的 `reference_name`、`reference_ppm`、`reference_method`、`reference_basis`。核对结果行及 XLSX 的 Spectra 页中任务、实际日志摘要和作业段；来源冲突或日志改变时该行会被阻止，不改读手填路径。独立手动来源不要附任务号。此步骤不把独立谱线作业认作频率作业，也不自动分配热权重。

**用计算过的标准物代替手填参考值。** 保留样品的 `element`、`method`、`basis` 和 `reference_name`，删去 `reference_ppm`、`reference_method` 和 `reference_basis`。例如样品项增补 `"isotope":"1H","environment":"gas","reference_source":{"task_id":"standard","analysis_id":"实际分析标识","atom_index":1,"isotope":"1H"}`。也可把参考任务的两个标识换为项目相对 `path`、`expected_sha256` 和 `segment_index`。两侧同一引擎，限相同且明确回显的单条 NMR 路由；溶液分别写明 `environment`（溶剂名）与 `solvation_model`（模型），若有多组屏蔽表，在相应来源显式填 `sample_index`。原子、段及表均从零编号。只采用指定的一个参考核，不替用户判断等效性、平均或确认同位素；同位素是使用者对该元素所选位点的声明，混合标记需另行核对。对照 `experimental` 时要填写一致的 `isotope` 和样品中从零开始的整数 `atom_index`，残差为计算值减实验值。使用 δ = σ参考 − σ样品（ppm），查看 `nmr_reference`、`sample_shieldings`、XLSX 的 NMR shielding 页和图稿参数；标准物不匹配时不能把样品原始屏蔽当成位移。

**多构象快速交换 NMR。** 仅当实验时间尺度上这些构象快速互换、且可逐一指认同一核时使用。把每个构象的 `review_sources.nmr` 补入各自日志或已分析任务，声明相同的元素、同位素（如 `"element":"H","isotope":"1H"`）、参考及线形，作为 `spectra_batch.parameters.sources`。用已经验收的 `ensemble_only` 热表，增加同级 `"weighted":[{"reaction_path":"pop.json","reaction_sha256":"热表摘要","species":"A","nmr_exchange":"fast","confirm_site_order":true}]`。多温度报告另给 `case_id`。程序按各自的共同优化段配对，不按日志顺序。若无法确认对称核跨构象的归属，不要给确认；不自动等效化或推断交换快慢。

**从已有 NMR 批次同时导出表和图。** 对各行均可用的 NMR 归档执行 `load`，沿用 `nmr_export_template`，补上不同的新 `output_path`（XLSX）与 `plot_path`（可编辑图稿 JSON）。按需求选 `parameters.plot_series="sources"`（各样品）或 `"weighted"`（已算好的加权组）；后者不会重算布居或擅自切到快速交换。保留模板摘要。用 Archive 页和图稿的 `source.spectrum_parameters.archive_source` 对账；源谱点号按原日志零基原子索引，快速交换谱按热表图的零基原子索引，跨构象查 NMR contributions，不按行号配对。图稿区分用户声明的模型与日志 route；手填参考不代表验证过标准物。compact 只按原设置恢复曲线采样并核对完整分析身份，不重新读日志。

外部 NMR 日志没有 `nmr_followup` 时，各源还需 `expected_sha256` 或已分析任务及明确的 `environment`。在加权项的 `members` 逐一给 `{"case":1,"conformer":0,"atom_map":[0,2,1],"max_rmsd_angstrom":0.001}`（示意，映射为**热表分子图顺序→该 NMR 输出原子编号**，零基），复核原频率结构。每核先按热表占比平均各向同性屏蔽，再用参考屏蔽减去均值，最后展宽。加权项中的 `experimental` 按图中核编号匹配，残差为计算减实验。提供 `plot_path` 生成可编辑谱图；用 `export_data` 导出 XLSX，在 `NMR averages` 看位移与屏蔽（ppm），`NMR contributions` 及 `Weighted members` 对账。原同源加权叠谱不是快速交换模型。

在 `spectra_batch` 按 `sample_index` 选步，检查起止行。下例读取已正常终止的首个计算段，随后核对 `historical_segment` 和振动强度单位。若重启段仍在写入，省略 `segment_index` 会返回 `blocked`，待当前段正常终止后重试。回查旧段时保留原文件摘要。

```json mcp=visualization_molecular_analysis case=ir
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"sources":[{"engine":"gaussian","path":"run.log","segment_index":0,"method":"HF","basis":"STO-3G","kind":"ir","fwhm":10,"expected_stick_count":1}]}}}
```

## 日志轮询与缓存恢复

若终止标记后又出现 Link 入口、`Symbolic Z-matrix` 或电荷与多重度记录，且没有清楚的新段边界，末段能量会被阻断。先检查追加文件的完整性，重新回收后再用同一请求读取。要查看此前完整段时，明确指定段号并核实来源。

```json mcp=visualization_molecular_analysis case=poll
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"detail":"compact","sources":[{"engine":"gaussian","path":"poll.log","level":"SCF","include_evidence":true}]}}}
```

`include_evidence=true` 在同一正常终止段回读最终打印结构和最后一个振动区块。`compact` 显示原子与频率计数，`full` 附坐标 Å、频率 cm⁻¹ 和可核实的 IR 强度 km/mol。回查时保持 `include_evidence`，将摘要中的 `reviewed_segment.sha256` 作为该项的 `expected_segment_sha256`。`read_budget_bytes` 可限制单项读取量。该项返回 `molecular_read_budget_exhausted` 时，其余项照常回包，可单独调大预算重试。

完整摘要可经 `export_data` 导出 XLSX，Geometry 和 Vibrations 页用 `output` 对应 Outputs 的行号。振动行号以所选段为起点；需要断定该结构对应驻点频率时，继续用驻点分析检查。Multiwfn 自动产物目录在缓存重建时保留已有版本。若原生日志内容改变，新的路径包含内容摘要，按返回的路径和 SHA-256 回查。

`io.read_bytes` 记录读取的源字节。`inline_review_bytes` 统计随源读取一并审查的字节，包含随后被重启替换的旧段。证据需要额外从源文件回读时，`final_review_bytes` 给出这部分读量。普通文件增长仍核对完整前缀。正在写入的文件出现 `source_changed_during_analysis_read` 时，待本次写入结束后单独重试。

同段已确认的扫描点可在 `progress.last_confirmed_scan_point` 回查。后续扫描出现点号但缺该次汇总时，仍保留过去的点作为观察，整段摘要返回 `incomplete_scan_summary`。同一汇总前重复出现某点时，核对该点最后一次优化的收敛证据。总点数声明冲突时，回查独立作业段与各自的扫描网格。

大文件小幅增长且当前作业仍未结束时，只对新行更新进度。源前缀仍按字节核对。正常终止后再审查同段完整科学量，可对照 `inline_review_bytes` 与 `review_scanned_bytes`。

紧凑摘要的 `energy_selection` 保留打印标签、Hartree 单位和能量类型。CP 指基组重叠校正总能，ONIOM 指分层外推能，`composite_0k_with_zpve` 已含零点能。若正常终止后追加新的频率、热化学或能量行而缺作业边界，当前段会返回 `ambiguous_restart_after_termination`。定位或回收独立作业的日志后重试。

IRC 与独立极小值的能量口径必须一致。ONIOM 四份证据还需使用同一分层模型。出现 `irc_energy_scope_mismatch` 或 `irc_layer_model_mismatch` 时，按返回的路径、段号和角色核对模型，再引用对应极小值。

高精度独立单点使用最后一个回显 route 和紧随其后的坐标与自旋证据。若出现 `method_or_basis_not_confirmed`，核对该次单点的最后一套方法和基组。频率及热修正仍取自独立、已映射的结构记录。

Multiwfn 的 `analysis_reused=true` 表示复核了输入、附属文件、已配置后端和产物摘要，直接复用完整结果。若外置 launcher 依赖独立的 settings 目录，本地隔离 MCP 启动时需要让同一目录通过 `Multiwfnpath` 可见，尤其是需要验证实际密度截断的 RDG。原子电荷用 `family="wavefunction"`、`native_operation="run"` 及 `parameters={"kind":"charges","method":"hirshfeld"}`。

```json mcp=visualization_molecular_analysis case=poll_page
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"detail":"compact","workers":2,"page":{"limit":2},"sources":[{"engine":"gaussian","path":"poll.log","level":"SCF"},{"engine":"orca","path":"poll.out","level":"FINAL"},{"engine":"gaussian","path":"broken.log","level":"SCF"}]}}}
```

翻页时保持原 `sources` 顺序，把 `page.next` 放入下一次的 `page.after`。跨页期间输出可能继续写入。保存每行 `row_id` 与 `row_revision`，下一轮可传 `previous_revisions` 映射和 `changed_only=true`，仅导出变化行。失败项按原请求单独重试，重复项可用 `batch_index` 区分。

`evidence.thermochemistry` 显示该段最后打印的温度、压力及热化学值，缺项时为 `partial` 或 `unavailable`。只读观察量，生成标准态自由能或速率前另走驻点证据和热化学流程。完整 Gaussian 扫描表按点号回读坐标、打印能量、Hartree 偏置及加回偏置后的能量。完整回包可导出 Scan points 页。对优化扫描，`progress.last_confirmed_scan_point` 需要完整表和每点收敛记录。坐标名称和数值沿用输出，单位由对应内坐标定义决定。

同尺寸改写或改写后追加时，可用 `io.mode` 确认重新核验。已缓存的前缀块首次出现摘要差异时，从源文件起点重建证据。只有完整前缀吻合才会复用。 `io.changed_window` 给出检测到变化的 1 MiB 块范围，起点含、终点不含。追加或截断改变长度的尾块无法按同长度比较。必要时以 `refresh=true` 冷读复核。若返回 `compressed_log_requires_plain_text`，先在项目测试路径保留一份解压后的文本，再使用该文件回查。

## 构象热力学与光谱

### 复用已核对的优化、频率和单点输出

以下 OH 双重态用独立的优化、频率和 MP2 单点作自参照，只核对交接与记账。示例方法与容差不构成推荐。先执行 `output_summaries`，将三个 `rows[].thermal_source` 分别合并进下方 `thermal_correction` 构象的 `optimization`、构象本身和 `single_point`，保留各处的容差与简并度。若从 `conformer_inputs` 开始，可在首例每个来源填写实际回显的 `candidate_id`。只在单文件结果可用时给出交接对象，分片清单或失败行不能作为完整日志传递。

已分析的项目任务可直接列入同一批 `output_summaries.parameters.sources`，例如 `{"task_id":"oh-opt","level":"SCF"}`。从 `chem_compute_project_tasks` 的 `view="results"` 取任务时，可同时带上原行 `analysis_id`、`calculation_id` 核对分析版本。只按任务登记的唯一日志、引擎、摘要和分析段号读取，不按文件名搜索。不同任务可混列；缺失、文件已变或给定路径与任务冲突时按该行 `reason` 补齐或重审。若要审查另一段，改用明确的文件与段号而不绑定原任务。读到能量不等于优化收敛。

需要从一批同物种、同方法的结果挑选优化结构时，在 `output_summaries` 给顶层 `output_stem`，再将下面的 `optimized_inputs.parameters` 去掉 `optimization_source`，补上预期的 `charge`、`multiplicity`，作为 `parameters.optimization_review.gaussian`。不同引擎分别填；自旋污染按显式 `spin_tolerance` 核对。

先看 `source_counts`（取得能量），再看各行 `optimization.convergence`（`confirmed` 或 `unverified`）、实际电荷和多重度以及 `optimization_counts`（可续算与被阻断）。检查会复读完整文件，不与 `read_budget_bytes` 混用，不写输入或提交任务。只选 `optimization.status="ready"` 的行，将其 `followup_request` 用作本工具下一次调用的参数，再生成独立 Freq 和可选单点。不表示已证明为极小值。

多步日志显式选择中断段时，查看 `output_summaries` 的 `failure_evidence`（XLSX “Failure evidence”）。按零基段号与字节位置回查已完整打印的错误终止行和症状；`requested_steps` 是输入请求，`reported_module` 是报告终止的模块，均不证明根因。`progress` 只追踪最新段；后续正常结束不会使此前段合格。症状为空时不要凭 Link 号断定 SCF 或结构失败。

检查 `failure_evidence.symptoms` 的 code、line（一基文件行号）与 start_byte（零基）。例如 `optimization_step_limit` 对应明确的步数耗尽，不是电子不收敛；ORCA 可正常退出但优化未收敛。完整 Slurm 行只在选中段的 `scheduler_notices`（XLSX “Scheduler notices”）保留 time_limit 或 oom_kill、任务/步骤标识与位置；按来源去重，最多 16 组，超出有截断标记。它们没有绑定任务，不能代替调度系统终态；`termination=unconfirmed` 时先核实作业，不按日志片段自动重投。

先复查前一步而非重做优化：如本段请求 MP2 单点，`optimization.prior_segments_request` 仍按 MP2 核对；另有 `optimization.prior_optimization.request` 时可选择按 SCF（Gaussian）或 FINAL（ORCA）读数复核旧结构。仅对通过模型、电子态和收敛检查的记录使用其 `followup_request`，不能用旧能量补本次单点。

若最后一段不可续算，多段日志可查看 `optimization.prior_segments_request`，另行复核此前最多八段，`earlier_segments_omitted` 表示更早未列入的段数。这是同一份文件快照的独立审查，不代表末段或任务成功。先核对早期段的分子、标题和模型；日志有追加时先更新原报告。已锁定具体段摘要或限制读取预算时，不自动建议换段。

导出 XLSX 的 **Optimization review** 按输出编号查任务、来源、预期和实际状态、拒绝原因及可复查的续算请求。完整清单里，同一引擎下同一声明分子与模型、通过复核的 Gaussian SCF 或 ORCA FINAL 各自在至少两条结果间比较；`reference_output` 是该组最低电子能的输出编号（从 1 开始），`relative_electronic_kj_mol` 为电子能差，不是自由能。分页和变动清单不作局部排序。`same_geometry_as_output` 仅指按当前顺序进入后续计算的几何标识相同，不判断等价位点、简并度或旋转后重合。

**多个初猜是否优化到了同一几何？** 在 `output_summaries.parameters.optimization_review` 的对应引擎选项内加 `"geometry_review":{"rmsd_angstrom":0.01,"symmetry_aware":true}`（示例阈值，不是默认判据）。完整清单里，仅对同一引擎、同一打印路由、已通过续算复核的结构按输入顺序比较。按将写入的原子顺序，平移旋转后全原子 RMSD 小于阈值时归到首个匹配的代表；可选的 `symmetry_aware` 允许保持分子图与手性的等价位置换。查 JSON 的 `geometry_review`、`excluded_outputs` 及 XLSX 的 `representative_output`、`rmsd_to_representative_angstrom` 和 `matching_atom_map`（本条输入行到代表输入行，零基）。有被排除项时为 partial。保存 JSON 或用 `load` 重开后，可核对回包的 `representative_selections`，把所需引擎的一项给 `conformer_inputs.parameters.optimization_selection`。代表不是最低能保证，不自动删结果，不由数量推断简并度；先复查电子态、设置和局部结构。

一次选择几份时，先用 `output_summaries.output_path` 保存完整审查 JSON，并对同一份报告导出 XLSX。按表中 **output** 的 1 基编号填写 `outputs`（不要填零基段号或全局 `batch_index`），`expected_sha256` 用保存 JSON 的实际回执摘要，以下为占位值。一次只选同引擎的已通过项。任一所选源过期、重复选择相同几何或不合格，先更新选择，不开始写入。

```json mcp=visualization_molecular_analysis case=selected_optimized_inputs
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"operation":"conformer_inputs","engine":"gaussian","project_root":"/path/to/project","source_path":"review.json","output_stem":"chosen","parameters":{"optimization_selection":{"outputs":[2,1],"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}}}}
```

取各项 `candidates[].review_sources.frequency` 和可选的 `.single_point`，每项仅补实际 `path`、段号或已分析的 `task_id`，按原候选标题用 `output_summaries` 回审。频率和单点各自取 `thermal_source`；母优化取所选项的 `optimization_source`，热表仍须给出几何匹配容差及简并度。

```json mcp=visualization_molecular_analysis case=thermal_sources
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"output_summaries","parameters":{"detail":"compact","include_thermal_sources":true,"sources":[{"engine":"gaussian","path":"oh-opt.log","level":"SCF"},{"engine":"gaussian","path":"oh-freq.log","level":"SCF"},{"engine":"gaussian","path":"oh-sp.log","level":"MP2"}]}}}
```

只完成优化时，先在上例只保留第一项来源，用返回的 `thermal_source` 整体替换下面的 `optimization_source`（零摘要只是占位符）。一次生成独立频率和高层级单点输入；不做单点时删掉 `single_point_model`。不提交作业。必须检查候选图、原子顺序、计算模型和资源；电荷及多重度取自输出。两份输入使用同一优化坐标的新候选标识，不要求与优化前相同。若母优化打印顺序不同，在该条 `output_summaries` 来源上设置 `include_evidence:true` 并提供 `atom_map`（按目标分子加氢后的原子顺序，列出对应的零基母优化行号）。候选标识、Freq 和 SP 输入都使用调整后的顺序。将原映射保留在热表的 `optimization` 上，勿再次施加到已重排的两个子任务。在干净目录运行，确认目标软件支持方法与基组；不复制波函数、检查点或力常数。

对单独的优化结果，如路由为 `Opt=Tight SCF=Tight`，只在同层频率输入中保留显式的 `SCF=Tight`，不复制到改方法的单点。几何优化指令不写入下一步。检查新输入的实际路由，单点收敛要求需独立确认；这里不涉及 IRC 续算。

```json mcp=visualization_molecular_analysis case=optimized_inputs
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"conformer_inputs","engine":"gaussian","output_stem":"oh-next","parameters":{"optimization_source":{"path":"oh-opt.log","segment_index":0,"expected_sha256":"0000000000000000000000000000000000000000000000000000000000000000","expected_segment_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},"smiles":"[OH]","spin_tolerance":0.05,"electronic_model":{"method":"HF","basis":"def2-SVP","environment":"gas"},"single_point_model":{"method":"MP2","basis":"def2-TZVP","environment":"gas"},"nprocshared":1,"memory":"512MB"}}}
```

读回 `candidates[0].artifacts.frequency` 和可选的 `single_point`，核对相对路径、摘要与输入文件。复杂约束、自定义同位素、无法确认的附加选项或无显式资源时不要删掉参数强行生成。两个新任务完成后，再分别汇总真实输出，并用各自的候选标识与摘要进入能量表。

**子结果乱序返回时**：保留从优化结果生成独立输入时返回的 `candidates`（须含 `followup_parameters`）。把每个 `review_sources` 的值补上实际项目相对路径和所选段号，任意顺序放入 `output_summaries.parameters.sources`。如果只知道每个文件的计算层级、不知道对应哪个构象，可以只给 `engine`、`level` 和路径/段号（或已分析任务的 `task_id` 和 `analysis_id`），不填 `candidate_id`。此时必须从日志读到与生成候选完全吻合的标题；显式给出的标题仍须核对。给 `include_thermal_sources:true` 和 `followup_review:{"candidates":[...],"degeneracies":{"<候选完整 ID>":1,"<另一 ID>":3},"max_rmsd_angstrom":0.001}`（简并度、优化到频率的几何容差仅为示例）。若母优化通过任务清单和已保存筛选生成，请完整保留候选的任务、分析与计算标识；同任务重新分析后，需按新记录复查再配对。不分页，勿与优化筛选混用。按实际等价性逐个给简并度，不按文件数推断。

`followup_review.status="linked"` 仅表示母优化复查、输入重建摘要和子结果标识配对成功，**不证明真实作业使用过该输入或已达到热力学要求**。核对 `matches[].outputs` 中从 1 开始的本次清单行号。导出摘要 XLSX 时，用 **Followup links** 查配对或拒绝原因；每个构象按母优化与实际子任务分行。母优化不在这次子清单中，故不给它编造行号和能量。`energy_hartree` 为相应层级的电子能，不是自由能。把 `followup_review.conformers` 原样给同物种的 `reaction_free_energies` 构象清单，再按实际模型、温度、参考态和单点比较容差核验。缺漏、重复、摘要变动或仅有 SCF 没有频率时检查拒绝原因；旧版无生成参数的记录仍可按下方逐项核对，不要手补来源。

**只补缺少的高层单点。** 全部代表构象的频率都已返回，但只拿到部分 SP 时，按上面的清单给齐频率和已有单点，另给 `followup_review.single_point_completion:true` 和摘要 `output_path`。如果原计划只生成频率，把 `true` 换成明确的高层模型，如 `{"method":"MP2","basis":"def2-TZVP","environment":"gas"}`，须与原环境兼容。此处 `max_rmsd_angstrom` 也用于单点几何复查。查看 `single_point_inventory` 或 XLSX 的 `Single point inventory`：`retained` 保留，`missing` 未找到，`unavailable` 无有效结果，`rejected` 读到了数值但配对复核失败。无法归属的失败任务单列在 `unassigned_failed_outputs`，不靠行号认领。先查是否已有正确结果，别把改标题当成改几何。

部分完成时，用保存或 `load` 回执的 `single_point_selection` 作为 `conformer_inputs.parameters.single_point_selection`，给相同 `engine`、摘要 `source_path` 和新 `output_stem`。`frequency_outputs` 可缩减为本次要补的**频率行号**（从 1 起）。只写选中的单点输入，不提交、不重写频率。待结果返回，把各 `candidates[].review_sources.single_point` 补上真实日志路径或已分析任务标识，追加至 `resume_template.parameters.sources`，用该模板重新调用 `output_summaries` 并保存新摘要。全部配对后再用 `ensemble_templates.corrected` 核对热表；部分清单不生成已校正的热表模板。

**只剩旧的频率清单，没另存候选参数？** 用 `load` 重开只含 Freq、配对已通过的原摘要，取回执的 `single_point_template`（不会修改归档）。在 `parameters.followup_review` 保留 `frequency_summary`，补上高层 `single_point_completion` 模型、单点配对 `max_rmsd_angstrom` 及本次 `resources`（例如 `{"nprocshared":4,"memory":"4GB"}`，按可用资源设置）。`parameters.sources` **只填已返回的 SP**，没有则留空数组。以新 `output_path` 保存：原频率行按旧行号自动带入，先复核母优化、原频率日志及段摘要；缺原文件或不可核验时需找回来源，不能只靠旧表数值补齐。后续仍用上面的 `single_point_selection` 和 `resume_template`，不重复追加频率。原清单没有的旧输入文件摘要不会反推。

**配对后直接算构象系综**：用 `output_path` 保存这张完整的配对摘要 JSON。检查回执的 `followup_status` 和 `ensemble_templates`（用 `load` 重开也会按实际文件摘要重建模板）：选择 `thermal`（未作单点替换）或 `corrected`（已经配对单点时才提供），保留选中项的 `engine` 与 `parameters`，操作为 `reaction_free_energies`。按实际条件补上 `parameters.temperature_k`、`reference`、`target`、`species.molecule.rmsd_angstrom`（构象去重）；校正项还要给 `single_point_model.max_rmsd_angstrom`。不另填 `conformers`。模板锁定摘要文件及修订，读取时重新检查各计算来源。可分别给两个模板加 `id` 放入同一批次 `cases`，用 `compare_single_point` 从热基准到校正项比较；导出 XLSX 时用 Conformers 表的 `followup_summary` 追查所选文件与校正状态。

**从系综表继续**：`reaction_free_energies` 用 `output_path` 保存 `ensemble_only` 热表后，或用 `load` 重开，在回包的 `ensemble_actions` 按 `species`、`case_id`、`temperature_k` 选完整的一组。用其 `scene_request` 看结构；或取 `spectra_template`，在 `parameters.ensemble` 补 `kind`（ir/raman）、`fwhm`（cm⁻¹）及对应 `options` 后调用，加权谱沿用本条件的频率输出。模板不代表日志中一定有强度。

**权重对应哪一帧？** 用 `scene`，`path` 给已保存的 `ensemble_only` 热表 JSON（不是配对摘要），`parameters` 给 `{"expected_sha256":"<实际热表摘要>","species":"molecule","conformer_indices":[1,0],"coordinate":[0,1]}`。多条件热表必须另选准确的 `case_id`。只读取已完整纳入的物种；省去 `conformer_indices` 即按该表零基索引列出全部构象。可选的测量按分子图原子零基顺序给距离、角或二面角。检查场景的 `source.frame_sources`：`conformer_index`、`weight`、`degeneracy`、`relative_g_kj_mol`、`atom_map` 与频率输出路径、段号、摘要。仅显示部分时不重新归一化。几何从选中频率段重新读取，权重取自已锁定热表并按表内 G 和简并度复核，不重新做单点或校正。保存场景后用 `render` 看单幅或 `sequence` 看离散结构，不能当作分子运动轨迹。

**从已选构象继续准备量化输入**：对 `conformer_inputs` 预览或热表生成的场景，用 `export_data`、`format:"xyz"`；可用 `parameters.frame_index` 选择一个零基场景帧。写 `.extxyz` 时 `source_index` 记录各原子对应的源行号，写 `.xyz` 保持四列、在注释列出来源顺序。两者保留当前显示坐标、电荷和多重度，回执 `frame_origins` 对照帧号与来源；原 SD 文件图信息不能由 XYZ 完整表示。给 `candidate_preview_template` 补目标 `engine`、缺少的 `parameters.rmsd_angstrom` 后先预览；不要再次应用源映射。按实际模型另设计算路由和资源。不把原热表权重或筛选能当成新结构的结果。

```json mcp=visualization_molecular_analysis case=thermal_correction
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"reaction_free_energies","engine":"gaussian","parameters":{"method":"HF","basis":"def2-SVP","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1atm","spin_tolerance":0.05,"single_point_model":{"method":"MP2","basis":"def2-TZVP","environment":"gas","max_rmsd_angstrom":0.0001},"species":{"OH":{"atomnos":[8,1],"charge":0,"multiplicity":2,"role":"minimum","conformers":[{"path":"oh-freq.log","optimization":{"path":"oh-opt.log","max_rmsd_angstrom":0.001},"single_point":{"path":"oh-sp.log"},"degeneracy":1}]}},"reactions":[{"label":"self","reactants":{"OH":1},"products":{"OH":1}}]}}}
```

交接对象将 `segment_index`、整文件 `expected_sha256`、所选段 `expected_segment_sha256` 和能识别的候选回显一起交给下游。它们标识输入，不代表驻点或方法合格。遇到 `*_revision_mismatch` 时重新核对改动的文件和计算段，不能只替换摘要。设有 `spin_tolerance` 时，独立优化也要有符合要求的末步自旋证据。若 `single_point_geometry_mismatch`，检查单点作业中每张定核坐标表的原子顺序与几何，不能用后来追加的末帧替代求能结构。

Gaussian 16 在 Opt Freq 后自动生成的 Link1 频率段直接作为构象来源，不另填独立的 `optimization`。只在紧邻的优化段通过方法、状态和几何核查后，才可继承其候选标识；两段均检查指定的自旋阈值。结果的 `optimization.internal=true` 表示自动关联；`checkpoint_name_matched` 只检查日志中的检查点名称，不验证二进制文件内容。用户手写 Link1 仍须按独立段给出来源。

多段日志默认读取最后一段；若重启尚未完成，只有显式选择早先的完整段才能回看旧结果。单点几何必须在求能前打印。终止后的自旋数值不能补证或覆盖段内的值；明确的 SCF 失败、Gaussian 最终波函数不稳定、同一路由冲突的溶剂名均不能用于热校正。

只对通过的构象核查 `electronic_shift_hartree`（单点能减频率参考电子能）和 `g_hartree`，不能重复加热修正。将完整 `molecular.reaction.v1` 文档传给 `export_data` 的 `document`，选择 `format="xlsx"` 和项目相对 `output_path`，在 Conformers 页核对修正值及各段来源。自参照的 ΔG = 0 不能证明方法准确。[ORCA 6.1 热化学与电子能修正](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/thermochemistry.html)

设置 `reaction_free_energies` 的 `spin_tolerance` 时，高级别单点与双向 IRC 默认继承此阈值。需要覆盖时，在对应的 `single_point_model` 或 `irc` 明确给出阈值。

在 `reaction_free_energies` 用同温度的构象 Gibbs 能和简并度计算配分权重。`h_hartree` 是这些权重下的集合焓，`s_j_mol_k` 由同一标准态的 H 与 G 得出。焓证据不足时，集合 H、S 和反应 ΔH 留空，检查 `enthalpy_status` 与构象的 `enthalpy_reason`。绝对 pKa 或还原电位缺少对应质子或电子化学势时结果留空。提供 `proton_sigma_ev` 或 `electron_sigma_ev` 后，可在循环批次中与独立物种误差合成。

可用 `solvation_model` 明确核对 `SMD` 等溶剂模型，组合单点沿用同一声明。若提供同位素清单，质子交换项要求两侧清单齐全，氘或氚的储库暂不可用。

打印焓修正时，`printed_enthalpy_correction_hartree` 应等于打印总焓减同段电子能。若不符，`enthalpy_reason` 给出冲突，动力学交接中的焓证据留空，已核对的 G 可继续使用。核对频率段和电子能后重试。下例的独立极小值需带相同级别、温度和压力的完整频率证据。

下例用同一水样本作自身参照，检验热化学读取与单位换算。ΔG 为零只验证记账。读取最后频率段打印的 `rotational_symmetry_number`。此处的 1 仅复核样本实际采用的值，不能推断水分子的理想对称性。缺少记录时返回空值。构象可指定正整数 `expected_rotational_symmetry_number`，缺失或不符时，该项被阻断。核对优化几何、同位素和引擎的对称性判定后重新做频率分析。保留 `printed_g_hartree`，不要重复添加转动熵修正，不要把对称数当作构象简并度。跨条件 `compare` 会检查对应构象的转动约定。

```json mcp=visualization_molecular_analysis case=water_symmetry
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"reaction_free_energies","engine":"gaussian","parameters":{"method":"HF","basis":"STO-3G","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1M","include_enthalpy_evidence":true,"species":{"water":{"atomnos":[8,1,1],"charge":0,"multiplicity":1,"role":"minimum","conformers":[{"path":"water.log","degeneracy":1,"expected_rotational_symmetry_number":1}]}},"reactions":[{"label":"self-reference","reactants":{"water":1},"products":{"water":1}}]}}}
```

```json mcp=visualization_molecular_analysis case=thermal_reference
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"reaction_free_energies","parameters":{"cases":[{"id":"ambient","engine":"gaussian","parameters":{"method":"HF","basis":"def2-SVP","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1M","include_enthalpy_evidence":true,"species":{"reactant":{"atomnos":[6,8,1],"charge":0,"multiplicity":2,"role":"minimum","conformers":[{"path":"reactant.out","degeneracy":1}]},"product":{"atomnos":[6,8,1],"charge":0,"multiplicity":2,"role":"minimum","conformers":[{"path":"product.out","degeneracy":1}]}},"reactions":[{"label":"transfer","reactants":{"reactant":1},"products":{"product":1}}]}}]}}}
```

多构象或多温度批次可把 `reaction_free_energies` 的 `output_path` 设为 `multiple.json`。复查时直接按已选项目文件导出，不重新读取计算目录；保留原 JSON 对照。

```json mcp=visualization_molecular_analysis case=thermal_export
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"export_data","path":"multiple.json","format":"xlsx","output_path":"multiple.xlsx"}}
```

用 `id` 和 `analysis_id` 核对 Conditions、Conformers、Ensembles、Cycles。Conformers 的 `temperature_k` 是目标温度，`observed_temperature_k` 是输出读数。分别核对请求、回显与匹配后的 `requested_candidate_id`、`echoed_candidate_id`、`candidate_id`，不要把空标识当成已匹配。打印的 G 和修正项单位是 Hartree。即使虚频或温度不符的行有打印读数，也只在同案同物种的 `status=used` 行核对简并度和归一化权重；`partial` 表示集合不完整。Cycles 的 `delta_g_kj_mol` 是案内反应自由能差，不是不同温度之间的差。比较被挡时看 Comparisons 的 `reason`，不要跨温度合并权重。

如需检验 IRC 初始方向，设置 `irc_min_abs_mode_overlap` 并读取 `irc_mode_alignment`。该检查使用同一频率段的虚频位移，比较正反向初始两帧的原子间距变化。两向应当符号相反且分别达到阈值。无可配对的位移表、初始帧或一阶距离变化时，该项会阻断。

可将保存的自由能报告用于 `spectra_batch` 的构象加权。成员需覆盖同一完整物种集合，逐项核对计算输出 SHA-256 与段号，使用同一显式网格。下例的报告摘要由 `reaction_free_energies` 保存回执填入。`detail="compact"` 保留加权曲线和成员谱线，单条展宽曲线可另用 `full` 回查。重跑时，未变更的展宽结果可以复用。

多温度时用 `reaction_free_energies` 的 `cases` 保存一份报告，每案使用该温度的完整频率输出。在 `weighted` 的每项填写 `case_id` 选布居，`spectral_case_id` 选谱线来源。复用要求同一引擎和电子模型，以及逐构象一致的打印坐标、频率、电子态、简并度和已有同位素证据。跨条件按唯一驻点匹配，不按列表次序。手动绑定时，`conformer` 是布居案编号，`case` 是谱源列表编号；结果中的 `source_conformer` 是供谱案原编号。只在可沿用同一驻点谐振谱时选择另一温度作谱源；`spectral_case_temperature_k` 标记供谱案温度，不表示实测峰位、线宽或强度不随温度变化。未打印质量时保留同位素未知。`temperature_k` 表示布居温度。Raman 强度的 `options.temperature_k` 须与目标布居温度一致。温度或构象证据变化时核对目标案，再按新报告摘要重试。

多案热化学可设 `workers=2` 并行核对。同批共享同路径快照与同引擎解析结果，串并行保持案件顺序与分析标识。分子循环闭合可核对 `residual_kj_mol`、`residual_h_kj_mol` 和 `residual_s_j_mol_k`。物种缺打印焓时 H 和 S 残差留空。相对 pKa、电位或 PCET 的 `reference_conditions` 可明确给出参考的 `temperature_k`、`solvent` 和 `standard_state`，有冲突时按失败字段复核参照。

`compare` 要求两案使用可比的构象修正。某个成员的受阻转子模型、模式或对称数不一致时，各案保留结果，差值返回 `incompatible_ensemble_models`。核对转子修正后可单独重试比较。

`cases` 重跑会核对来源摘要并复用未变更的解析项。`reused_sources` 给出本次复用数量，冷热解析保存的科学报告摘要可直接比较。恢复损坏的缓存时重算受影响项。用新报告摘要重算目标温度的布居并导出光谱，原谱线可继续复用。交给动力学时选择已完成的 `case_id`，焓证据取自对应的 run。将返回的单项预测交给 `export_data`，Rates 页给出正逆速率 s⁻¹、势垒 eV 和有证据的焓 kJ/mol。Rate conditions 页保留温度、标准态和原分析标识。

绝对储库需要给 `reference.experimental_source`。缺失时保留 `cycle_delta_g_ev`，pKa 或电位留空。`cycles` 可指定 `scope="absolute_reservoir"`，检查分子计量和有效电子、质子化学势是否同时抵消。结果只核对给定循环的一致性。需要把 H 与 G 交给动力学时，给 `include_enthalpy_evidence=true`，将完整的 `enthalpy_evidence` 和同一份分子报告一起交接。缺任一构象焓时证据映射留空。

```json mcp=visualization_molecular_analysis case=ensemble_ir
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"detail":"compact","sources":[{"engine":"gaussian","path":"reactant.out","method":"HF","basis":"def2-SVP","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101}},{"engine":"gaussian","path":"second.out","method":"HF","basis":"def2-SVP","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101}}],"weighted":[{"reaction_path":"thermal.json","reaction_sha256":"<SHA-256>","species":"reactant","members":[{"case":0,"conformer":0},{"case":1,"conformer":1}]}]}}}
```

```json mcp=visualization_molecular_analysis case=temperature_ir
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"detail":"compact","sources":[{"engine":"gaussian","path":"reactant.out","method":"HF","basis":"def2-SVP","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101}},{"engine":"gaussian","path":"second.out","method":"HF","basis":"def2-SVP","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101}}],"weighted":[{"reaction_path":"temperatures.json","reaction_sha256":"<SHA-256>","species":"reactant","case_id":"warm","spectral_case_id":"ambient","members":[{"case":0,"conformer":0},{"case":1,"conformer":1}]}]}}}
```

已有完整热表时，不必手填每个构象：将下例的 reaction_sha256 换成保存温度表时返回的摘要。case_ids 是按显示顺序选出的布居条件，spectral_case_id 是明确指定的谱来源；程序只读该物种的已采用构象，按原路径、分段和摘要检查。多条件表不得省略任一选择；单条件 molecular.reaction.v1 表则同时删去这两个字段。缺失成员或未完成的物种不能重归一化充数。Raman 还需在 options 中给 laser_wavelength_nm 和 activity_convention，程序按各目标温度重新计算 Stokes 强度。若要手选各谱段、样本或指定不同处理参数，用下方 sources + weighted 写法，勿混用。

```json mcp=visualization_molecular_analysis case=thermal_table_ir
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","plot_path":"thermal-ir.plot.json","parameters":{"detail":"compact","ensemble":{"reaction_path":"temperatures.json","reaction_sha256":"<SHA-256>","species":"reactant","case_ids":["warm","ambient"],"spectral_case_id":"ambient","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101,"scale_factor":0.97}}}}}
```

核对 UV-Vis 时在 `spectra_batch` 选择 `kind:"uv_vis"`。振动频率的 `scale_factor` 不适用，请省略。FWHM 始终以 eV 指定；`options.axis:"nm"` 默认仍显示 f/eV，只有 `wavelength_density:true` 才用雅可比转为 f/nm。离散跃迁的振子强度不乘雅可比。图稿 `source.spectrum_parameters.raw_sticks` 留有原根编号、能量和强度；`printed_wavenumber_cm1` 仅在确有打印值时提供。导入的 cclib 文档没有打印根编号时，使用数组索引并保留输入 `energy_cm1`。

重画已保存的 `spectra_batch` 时，`load` 原报告，取回执 `uv_template`，按原始零基 `case` 选取 `parameters.cases`，补上 `axis`（eV 或 nm）、`fwhm`（eV）、可选的 `bounds`、`samples`、`wavelength_density`，另给新 `plot_path` 和 `output_path`。由存档跃迁按统一设置重新展宽，支持 compact 和原先不同坐标轴的行。不重读日志，不对原归一化曲线插值。原始 UV 表使用电偶极振子强度，显示归一化不改变棒线的 f。

跨条件比较在 `parameters.comparisons` 给如 `[{"left":0,"right":1,"root_pairs":[[2,1]],"assignment_evidence":"填实际独立指认证据"}]`。这里指定**打印根编号**，不是旧 `pairs` 的列表索引；不按编号推断同一激发态。导出 XLSX 后看 `Aligned lines` 的右减左能量、计算波长及 f 差。新解析的 `UV components` 保留打印轨道标签、方向及带符号系数；ORCA 若可唯一匹配同一步的态还列出打印权重。只展示有证据的行，不把系数当百分比，不从旧存档的单一主组态反推。

若要对照两个温度，请把两处 reaction_sha256 换为同一份温度表的实际摘要。提供 weighted 和 plot_path 时，图中每条曲线对应一个布居条件，不再默认画单个构象；任何一组不可用时不生成该图。若要单独核查原构象，指定 parameters.plot_series="sources" 并换一个图稿路径。图稿保留未缩放频率、构象来源和权重；0.97 仅用于频率轴，不改变强度权重。用 visualization_scientific_plot 的 load 打开图稿，export 输出 SVG；同一分析的 export_data 可在 XLSX 的 Weighted curves 按组、按点对账。Weighted members 每个构象一行，可用同组的 g_hartree、简并度与温度复算布居并区分热表路径与谱来源路径；requested_not_applied 只表示请求过该构象，未计入曲线。

```json mcp=visualization_molecular_analysis case=temperature_ir_plot
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"detail":"compact","sources":[{"engine":"gaussian","path":"reactant.out","method":"HF","basis":"def2-SVP","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101,"scale_factor":0.97}},{"engine":"gaussian","path":"second.out","method":"HF","basis":"def2-SVP","kind":"ir","fwhm":15,"options":{"bounds":[50,450],"samples":101,"scale_factor":0.97}}],"weighted":[{"reaction_path":"temperatures.json","reaction_sha256":"<SHA-256>","species":"reactant","case_id":"ambient","spectral_case_id":"ambient","members":[{"case":0,"conformer":0},{"case":1,"conformer":1}]},{"reaction_path":"temperatures.json","reaction_sha256":"<SHA-256>","species":"reactant","case_id":"warm","spectral_case_id":"ambient","members":[{"case":0,"conformer":0},{"case":1,"conformer":1}]}]},"plot_path":"temperatures.plot.json"}}
```

NMR 的 `experimental` 数组每项给来源、数值、ppm 单位、零基原子索引、元素和参考物名称。核对 Sticks 中主值均值和各向同性屏蔽值。`residual` 为计算值减参照值。QST2/3 的 `coordinates` 给反应物，`sections` 给产物及可选猜测，`atom_maps` 每段按目标顺序列出零基源行。xTB 的 `export_molden=true` 绑定 CREST 前的 `xtbopt.xyz`。

## 构象与下游输入

用 `gaussian_prepare_conformers` 执行本地构象准备时，超时或原生程序失败仍返回已执行步骤的 `stages` 与日志摘要。若 CREST 超时，先核对同次 xTB 是否完成及对应输入摘要，再为重跑选择新的工作目录。超时的 CREST 步没有退出码，其日志可包含部分输出。

### 准备 Gaussian 输入前，先用 xTB 预优化初始几何（预览）

只需优化初始几何时可用 `search=false`，只发现和运行 xTB。先预览电荷、多重度和命令，再向项目内的新目录运行。中间几何的元素顺序或源文件在读取中变化时，核对源结构后重新预览。CREST 构象去重按固定原子次序进行刚体旋转对齐，镜像不会作为旋转合并。若需验证键连通性和 SMILES 立体化学，把输出交给 `conformer_inputs`。

```json mcp=gaussian_prepare_conformers case=xtb_only_preview
{"structure":"/path/to/project/methanol.xyz","project_root":"/path/to/project","workdir":"/path/to/project/xtb-prepared","charge":0,"multiplicity":1,"search":false,"dry_run":true,"timeout_seconds":30,"export_molden":true}
```

### 已有 xTB 构象候选：将 XYZ 转为 Gaussian 输入

完成 `water_molden` 的实际准备后可把 XYZ 候选送入下例。候选与 xTB 末帧用 Å，`Units=Bohr` 会在写入时换算一次。直接编写原始 GJF 时自行使用路由声明的单位。与 ORCA 的 `candidate_bohr` 对照 `source_sha256`、`candidate_id`、原子顺序和换回 Å 的坐标。若单位冲突或引用外部检查点，先修正路由。新几何需重新计算波函数。

```json mcp=visualization_molecular_analysis case=candidate_bohr
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"conformer_inputs","engine":"gaussian","source_path":"prepare/candidates.extxyz","output_stem":"water-gaussian","parameters":{"smiles":"O","charge":0,"multiplicity":1,"rmsd_angstrom":0.01,"route":"# HF/STO-3G Opt Units=Bohr","nprocshared":1,"memory":"512MB"}}}
```

### 从水分子末帧准备构象与下游输入

从水分子优化结果 `import` 后用 `export_data` 导出末帧 XYZ，核对元素顺序和电荷、自旋。以下预览只用一个线程，`threads` 可设 1 或 2，默认 2，xTB 和可选的 CREST 顺序执行。候选输入需要单行笛卡尔路由，不能从已有检查点读几何或初猜。

执行后核对 `xtb_state` 的 `charge` 和 `unpaired_electrons`，后者应等于请求多重度减一。`represented_electron_count` 只统计 GFN2-xTB 显式表示的电子，例如中性水为 8，不能替换全电子水的 10。缺少打印记录时字段为空。若配置冲突或 Molden 占据数之和不符，保留日志和几何，停止向下游导出。

```json mcp=gaussian_prepare_conformers case=water_molden
{"structure":"/path/to/project/water.xyz","project_root":"/path/to/project","workdir":"/path/to/project/prepare","charge":0,"multiplicity":1,"search":false,"threads":1,"dry_run":true,"timeout_seconds":60,"export_molden":true,"gaussian_route":"# HF/STO-3G Opt Freq"}
```

以完整 NH₂OH 为目标时，先核实起始结构及原子顺序。下例预览通过后，获授权计算时改用 `dry_run=false`。默认 `bond_scale=1.2`，按 ASE 共价半径之和筛查非周期连接，索引从 0 开始。核实 `species_screen.reference_bonds` 与预期一致。这个筛查不判定键级，在配合物、弱相互作用或反应路径上需要逐帧核实。

```json mcp=gaussian_prepare_conformers case=hydroxylamine_species
{"structure":"/path/to/project/nh2oh.xyz","project_root":"/path/to/project","workdir":"/path/to/project/prepare","charge":0,"multiplicity":1,"bond_scale":1.2,"search":false,"threads":1,"dry_run":true,"timeout_seconds":60,"gaussian_route":"# HF/STO-3G Opt Freq"}
```

先核实 `excluded_species_count` 与 `excluded_species`（最多显示前 32 帧），再用 `candidates.extxyz`。初次优化连通性改变会停止，CREST 搜索中的连接变化帧单独排除，元素顺序或组成改变时停止。解离、成水、漏氢或接触端改变可按原生文件摘要和帧号回查。保留原始输入和分离后的候选，另核物种、配平与电荷，勿作为完整 NH₂OH 继续提交或统计。

导入已有构象时，单独给出已确认的完整物种 `identity_reference`。省略时只对比起始输入，解离帧自身不能证明原物种身份。下例以 N、O、H、H、H 的顺序逐帧复查。用原始完整 XYZ 的独立 SHA-256 替换占位符。`atom_map[i]` 是参照原子 i 在待查帧中的零基行号。映射须逐帧适用，参照带有原子 ID 时待查文件须保留相应列；同元素的等价原子在无 ID 时只能按所给映射判断。

```json mcp=gaussian_prepare_conformers case=species_frames
{"structure":"/path/to/project/frames.xyz","project_root":"/path/to/project","workdir":"/path/to/project/review","charge":0,"multiplicity":1,"review_only":true,"dry_run":true,"identity_reference":{"path":"nh2oh.xyz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","atom_map":[0,1,2,3,4],"charge":0,"multiplicity":1,"measures":[{"atoms":[0,1]},{"atoms":[2,0,1]},{"atoms":[2,0,1,4]}]}}
```

`review_only=true` 只读，支持不超过 16 MiB、128 帧的非周期 XYZ。查 `identity_review.frames` 的帧号、摘要、`excluded_from_target` 和 `blockers`。每帧的 `status` 对照独立参照。相邻两帧映射可核且连接不同，才另列 `change_from_previous`。对于按能量排序的构象列表，相邻差异不能解释为反应过程。`hydrogen_transfers` 只表示氢的单一连接对象发生变化，不能据此推断电荷转移。参考键图含多个片段时按同一复合物核对。

键长用 Å，角度和最短有向二面角差用度。只有显式设置每项 `max_abs_delta` 才按偏差大小筛选。无法定义的二面角需重选原子。对同一份单帧几何做电子态比较时，令 `gaussian_compare_electronic_states.geometry_sha256` 等于所选 `frame_sha256`。优化后几何变化需重新核对末帧。

保留原集合和改变的帧。取符合目标的一帧原始字节写作单帧输入，将 `frame_sha256` 传给 `input_sha256`，沿用 `identity_reference`、移除 `review_only` 后再预览和计算。程序在 xTB 与 CREST 后重新检查，`identity_review.native_frames` 预览前 32 个原生帧。原生 XYZ 不带 ID 时沿用计算输入顺序。物种筛查中的 `balanced` 只对照元素计数。反应图仍须另核实际末态、反应两侧的元素、电荷、电子与参考态，不能凭筛查放行。

核对 `commands` 和 `resource_limits`，准备执行时在原预览参数中设置 `dry_run=false`，工作目录须尚不存在。核对退出码、优化收敛、`integrity_passed` 和 `wavefunction` 中的几何及文件摘要。若读回期间文件被替换，保留失败现场，核查写入进程，在新目录重新生成。生成的 Gaussian 输入尚未执行。

实际构象筛选回包中的 `ensemble_source` 和 `clusters` 记录原生 XYZ 的摘要、代表帧序号和匹配到该代表的帧数。达到 `top_k` 后仍检查余下帧的组成和顺序，未分配的帧计入 `unassigned_after_limit`。将返回的 `output` 作为项目相对 `source_path` 交给 `conformer_inputs`，指定 `output_stem`。Gaussian 的 `parameters` 给出 `route`、`nprocshared` 和 `memory`，ORCA 给出 `keywords`、`nprocs` 和每核 `maxcore_mb`。返回的 `declared_native_frame` 随候选保留。帧数反映搜索采样。集合热化学的 `degeneracy` 用独立确认的等价势阱数，分子转动对称数核对频率输出中纳入的 RRHO 约定，避免重复计入。Boltzmann 权重使用精修自由能。 [CREST 构象熵工作流](https://crest-lab.github.io/crest-docs/page/overview/workflows.html#conformational-entropy-calculations)

已有 xTB 或 CREST 的 XYZ 时，可以在 `conformer_inputs` 先只读复查，再选代表帧，不必拆文件。下面是带电三重态的合成示例，不能据此推断实际物种的自旋。坐标必须是 Å；仅在确认能量单位后填写 `screening_energy_unit`（`hartree`、`eV`、`kJ/mol`、`kcal/mol`）。支持原生注释中的单个数值或 `energy: 数值`。没有可靠能量注释（例如已筛出的 `candidates.extxyz`）就省略。筛选值保留原数值，不是自由能，不用它计算权重。

```json mcp=visualization_molecular_analysis case=crest_selection
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"conformer_inputs","engine":"gaussian","source_path":"ensemble.xyz","parameters":{"smiles":"[OH+]","charge":1,"multiplicity":3,"rmsd_angstrom":0.005,"review_only":true,"screening_energy_unit":"hartree"}}}
```

保留 `selection.review_sha256`，只从返回的 `selection.frame_indices` 留下所选零基行号，按希望的输出次序排列。这里的序号指本次文件的完整帧，不是经过筛选后的列表位置，也不是上游 `declared_native_frame.frame_index`。每组保留最先出现的合格帧，重复帧有 `duplicate_of_frame_index`。将所选 `selection` 放回 `parameters`，移除 `review_only`，补齐引擎路线、资源与顶层 `output_stem`。原文件、去重阈值或候选清单变化后须重看。用每份输入的 `candidate_id` 在 `output_summaries` 匹配优化输出，再按上面的热化学流程继续。

在 `reaction_free_energies` 确认 `rrho_confirmed=true` 后可替换一个正频率模式。构象的 `rotor` 指定 `stationary_sha256`、`segment_index`、`temperature_k`、零基 `mode_index`、`frequency_cm1`、`scan_path`、`scan_sha256` 和 `method`。CSV 表头为 `degree,kj_mol`，首点对应该驻点，角度递增并覆盖整圈。外部修正填 `replacement_minus_rrho_kj_mol`。从势能曲线积分则填 `model="classical_1d_v1"`、同级别的 `basis` 和 `environment`、`moment_amu_angstrom2`、`symmetry_number` 及 `separate_conformer_wells=false`。最大步长 30°，闭合偏差和首点相对最低点均须在 0.5 kJ/mol 内。核对转子模态和惯量来源，避免把同一势阱同时计入构象配分。模型采用经典一维转子，并替换含零点能的谐振子贡献。准谐修正与转子修正互斥。

对直接提供的笛卡尔坐标，数值遵循路线长度单位。候选结构坐标以 Å 传入，`Units=(AU,Deg)` 会转换为 bohr。若长度单位未知或冲突，先核对原坐标，角度单位不能替代长度单位。`!` 注释只到行尾，续行中的单位和检查点选项仍生效。自动重试时确认新增 SCF 选项位于注释之前，`GenECP` 和 `NBORead` 等关键词写在有效路线中。

显式传入 `charge`、`multiplicity`。`gaussian_audit_charge_multiplicity` 的 `electron_count` 是已扣除电荷的实际电子数。例如水阳离子有 9 个电子，双重态满足奇偶性。省略电子数时返回 `electron_parity_not_checked`，0 表示零电子。若计数与多重度冲突，先核对元素和总电荷。此检查不能判定基态。

```json mcp=gaussian_audit_charge_multiplicity case=water_cation
{"server":"gaussian","tool":"gaussian_audit_charge_multiplicity","arguments":{"charge":1,"multiplicity":2,"electron_count":9}}
```

使用相同电荷和多重度渲染单点输入。下例应写入 `1 2`，改成单重态时应阻断写入。若改用 `raw_text` 写单段输入，外层显式指定的态必须与原文一致。生成输入后仍需检查实际 SCF 与自旋。

```json mcp=gaussian_render_sp case=water_cation
{"server":"gaussian","tool":"gaussian_render_sp","arguments":{"output_path":"/path/to/project/cation.gjf","route":"#p UHF/STO-3G SP","charge":1,"multiplicity":2,"coordinates":"O 0.0 0.0 0.0\nH 0.75 0.0 0.59\nH -0.75 0.0 0.59","memory":"512MB","nprocshared":1}}
```

对显式 ModRedundant 扫描，传完整输入以核查该步的原子编号。下例对 H₂ 键长从 0.74 Å 起每步增加 0.1 Å。检查一基原子编号、初值、正步数和非零有限步长。只有约束片段时无法核对原子数上限。Link1 每段按本段坐标复核。

```json mcp=gaussian_audit_modredundant case=hydrogen_scan
{"server":"gaussian","tool":"gaussian_audit_modredundant","arguments":{"text":"#p HF/STO-3G Opt=ModRedundant\n\nHydrogen scan\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\nB 1 2 0.74 S 3 0.1\n\n"}}
```

用 `gaussian_freq_from_chk` 生成续算输入，提供项目内新 `output_path`、`old_checkpoint`、`checkpoint`、`memory` 和 `nprocshared`，并给出 `method` 和 `basis` 或完整 `route`。源检查点放在输入旁，新检查点使用输入主名。默认 `Geom=AllCheck` 继承标题和电荷自旋，分段续算时后面留空行。自定义 `Geom=Check` 时明确填 `charge` 和 `multiplicity`，只写标题和电荷多重度，不重复写坐标。用 `chem_compute_project_prepare` 检查来源摘要，实际电子态与新方法用输出复核。

自定义路线会替换默认关键词。频率和布居分析分别显式保留 `Freq`、`Pop`。括号内几何选项顺序不限，同一段只能选 `Check`（或 `Checkpoint`）与 `AllCheck` 中的一种。多段作业逐段核实几何及 `Guess=(...,Read)` 使用的检查点来自上一段。SCF 恢复只接收单个明确模型，涉及检查点或多段输入时分别复核后用对应渲染工具。

```json mcp=gaussian_freq_from_chk case=water_frequency
{"server":"gaussian","tool":"gaussian_freq_from_chk","arguments":{"old_checkpoint":"water.chk","checkpoint":"water-freq.chk","output_path":"/path/to/project/water-freq.gjf","memory":"1GB","nprocshared":1,"route":"#p HF/STO-3G Freq Geom=(NoCrowd,AllCheck) Guess=Read"}}
```

```json mcp=gaussian_pop_from_chk case=water_population
{"server":"gaussian","tool":"gaussian_pop_from_chk","arguments":{"old_checkpoint":"water.chk","checkpoint":"water-pop.chk","output_path":"/path/to/project/water-pop.gjf","memory":"1GB","nprocshared":1,"charge":0,"multiplicity":1,"route":"#p HF/STO-3G Pop=Full Geom=Checkpoint Guess=Read"}}
```

## 多谱批次与来源

`gaussian_build_postprocess_node` 只生成计划。暂存清单中不能有重名路径或预放目标文件，源文件角色须与计划一致。输入需非空，输出名须与输入名有大小写以外的区别。已有输出或同名符号链接会阻断脚本，先确认已有产物是否可复用，确需重做则选新名称重新生成计划及绑定。

用 `conformer_inputs` 传候选 XYZ 和已定立体构型的 SMILES。若要保留批次中正常构象，设 `parameters.skip_invalid_frames=true`，逐帧读 `reason`、`duplicate_of` 与输入文件摘要。UV-Vis 如需每纳米振子强度密度，设 `spectra_batch` 单项的 `options={"axis":"nm","wavelength_density":true}`。比较时核对 XLSX 的 `wavelength_view` 和 `y_unit`。展宽仍在 eV 域。

Multiwfn ELF 可用 `family="grid"`、`native_operation="generate"` 和 `parameters={"function":{"route":"main5","function":9},"grid":{"mode":"dimensions","dimensions":[20,20,20]}}`。读取返回的 `ELF.cub` 并核对摘要。使用附件时给项目相对 `project_path`，可带 `sourceRevision` 核对期望摘要。

将已有 Multiwfn 结果作为谱线归属的附加证据时，在 `spectra_batch` 单项给 `wavefunction_path`、`wavefunction_sha256` 和 `assignment_evidence`，在 `native_assignments` 各项给 `result_path`、`result_sha256` 和谱线 `index`。文件替换导致摘要不符时，先复核波函数与报告的来源，再更新归属项。

构象搜索默认只写最低的一个。若要挑选多个初猜，指定 `write_converged_sdf:true` 和新建的 `.sdf` 文件；例如：

```json mcp=structure_conformer_search case=rdkit_converged_sdf
{"server":"structure","tool":"structure_conformer_search","arguments":{"smiles":"CCCC","num_conformers":6,"output_path":"/path/to/project/search.sdf","write_converged_sdf":true}}
```

文件只收录同一力场下收敛的记录，按能量升序；回包 `conformers[].output_frame_index` 是文件中的零基序号，不等于原始 `conformer_id`。以同一 `smiles` 复查，传 `conformer_inputs.parameters.expected_sha256` 为搜索返回的 `output_sha256`，核对 `sd_record.declared_rdkit_screening` 的力场、原编号和相对最低收敛值。该能量来自 [RDKit CalcEnergy](https://rdkit.org/docs/source/rdkit.ForceField.rdForceField.html)，单位 kcal/mol，使用写盘舍入前的几何；只用于力场初筛，不是量化 Gibbs 自由能。重复嵌入不能当作简并度。

默认按指定原子顺序比较 RMSD。若未标记原子的同一分子因等价氢编号不同而反复入选，可在复查与写入时同时给 `symmetry_aware:true`。用保持分子图和手性的原子置换及刚体旋转找最小 RMSD，不作镜像反射。`duplicate_atom_map` 将重复构象的输出行对应到先保留构象的输出行；不改变真正写入的坐标顺序。该选项不适用显式原子标签、同位素或自定义质量；候选置换超过 4096 时停止，不把截断搜索当成已去重。

**从 RDKit 建模直接生成量化输入**：用 `structure_from_smiles` 或 `structure_mmff_optimize` 写项目内的 3D `.mol` / `.sdf`（含全部氢坐标），把文件的项目相对路径传给 `conformer_inputs.source_path`。例如乙醇先给 `parameters={"smiles":"CCO","charge":0,"multiplicity":1,"rmsd_angstrom":0.1,"review_only":true}`。检查原始零基 `frame_index`、`frame_sha256`、`sd_record` 声明和重复项；若需处理混合库可另设 `skip_invalid_frames:true`，不把同分子式的异构体当构象。保持其余参数不变，删除 `review_only`，加入回包的 `selection` 和引擎优化参数，再给新 `output_stem` 写输入。不同原子序须逐记录给 `atom_maps`（输出行 → SD 原行），`declared_parent` 仍按 SD 原行记录，不是外部文件认证。不能直接用二维结构、隐式氢或带同位素的记录；不靠 SDF 属性猜能量单位和简并度。

**先看构象再选输入**：在 `conformer_inputs` 的 `parameters` 加 `"review_only":true,"preview_scene":{"frame_indices":[3,0],"coordinate":[0,1,2,3]}`（如丁烷）。`frame_indices` 是原文件零基编号，须为不同的有效代表帧；省略则展示全部代表帧。可省略 `coordinate`，或按**将生成的输入行号**（原子从 0 起）指定距离 Å、角度或二面角（度，二面角 0 至不足 360）。`scene.source.frame_sources` 按显示顺序列原帧号、原子映射和读数，`scene_index` 不是原帧号；这是离散候选，不是动力学轨迹。把 `scene` 原样作为 `save` 的 `document`，可 `load`、`render` 或 `sequence`。写输入时移除 `review_only` 和 `preview_scene`，传回 `selection`（默认仅所展示的帧）及引擎参数。

**固定已量出的内坐标做优化**：写入时可把 `scene.measurements` 传给 `parameters.freeze_coordinates`，如 `[[0,1,2,3]]`。每帧冻结其自身起始几何，**不是指定同一目标值或扫描**。按输入原子零基行号给距离、角或二面角；`frozen_coordinates` 回显 `deck_atom_indices`、`source_atom_indices` 和起始读数（Å 或度）。Gaussian 明确写 `Opt=ModRedundant`，转换成一基 `D 1 2 3 4 F`；也可改用一基 `parameters.modredundant` 逐行给 B/A/D 冻结指令，不能两者并用。ORCA 明确写 `Opt`，自动生成零基 `%geom Constraints`，不另加 `%geom`。确认内坐标适用于实际体系，约束优化不能当无约束驻点。更换约束时另设 `output_stem`，有不同内容的同名输入会在写入前拦截。

**给每个候选独立保留后续检查点**：Gaussian 的 `conformer_inputs` 在写输入时设 `parameters.checkpoint=true`，按各自 `.gjf` 文件名（含候选短标识）改后缀为 `.chk`，写为任务本地 `%chk`。单份可给明确的文件名如 `"first.chk"`。默认不要求保存。核对 `candidates[].checkpoint_output`，它只是预计产物，生成输入不会创建检查点。同批不能共用一个名称，不读旧检查点，已有同名文件时换名；实际运行目录不同时先另核对目录中没有冲突。使用 `chem_compute_project_prepare`（`execute:false`）核对每个 `artifact.path` 对应的输入摘要和 `input_audit.checkpoint_output`。待实际计算产出后，仍须用原日志、CHK、FCHK 核验来源与适用性。

**Gaussian 自定义基组**：写构象输入时明确给 `route`、正整数 `nprocshared` 和带字节单位的 `memory`（如 `512MB`）。用 `/Gen` 时给自含的 `basis_block` 文本；用 `/GenECP` 或 `/Gen Pseudo=Read` 还需 `ecp_block`。按最终输入中的中心顺序给卡片，原样保留，不替你从 SD 行号重排。如 `basis_block` 为 `C H 0\n6-31G(d)\n****\nCl 0\nLANL2DZ\n****`，`ecp_block` 为 `Cl 0\nLANL2DZ`（示例仅演示文本格式）。避免外部包含文件、拼接多步或空段，保存后核对每个中心、基组/ECP 的兼容性及核芯电子数。输入预检不证明基组适合体系。

**将已核对的 Gaussian 输入用于多份构象**：在 `conformer_inputs` 的 `parameters` 加 `"template_source":{"path":"water-master.com"},"review_only":true`。模板应为单步的普通笛卡尔 `.gjf` 或 `.com`，带显式 %mem、%nprocshared，与所选分子的电荷、多重度、加氢后原子顺序及连接关系一致，不读检查点或外部文件。检查 `template_audit` 及附加卡片与等价原子的对应关系。删掉预览参数，传回含摘要的 `template_source` 及 `selection`，在新的 `output_stem` 下写入，不再另传路由、资源、检查点或约束。保留原有标题文字和附加卡片，替换候选标识及坐标；若模板本有 %chk，只为各新输入写各自同名的 .chk 指令，不复制旧检查点。预检不能验证每条高级指令，请自行核对方法和基组、单位、约束、输入依赖及目标目录。

**只比较构象，不定义反应**：在 `reaction_free_energies` 用 `ensemble_only:true`，给每种分子的 SMILES、原子顺序、去重 RMSD（Å）、电荷及多重度。仅审查极小值。例中假定两份 Opt/Freq 输出按分子加氢后的顺序排列，并已由用户确认第二行代表两个等价构象；简并度必须逐行明确，不可据重复文件数推断，也不要把两个都列入后再乘二。多个温度分别列入 `cases`，各自用该温度实际输出的热化学值。

同一物种的权重还要逐层核对 `route_corrections` 中识别出的色散关键词（如 `EmpiricalDispersion=GD3BJ`）和溶剂模型关键词。同名方法/基组但显式修正不同，不选第一行作准，应按计算设置拆成不同 `cases`。独立单点与热化学层的色散可不同，但同一层应一致。空列表仅指未识别到关键词，不证明程序默认设置一致。

也可直接用同项目 `chem_compute_project_tasks(view="results")` 中已分析的任务。仅在 `ensemble_only:true` 下，构象、独立的 `optimization` 和 `single_point` 来源各自可用 `task_id` 和该行的 `analysis_id` 替代 `path`，保留简并度、模型与几何匹配要求。仅支持唯一登记的日志与已分析段；若同时给路径或摘要，必须一致。任务失效时检查该行 `reason` 和 `requested_tasks`，不要把其余构象的条件权重当作全体分布。

要看同批构象随温度的占比变化，把 `"compare":[["room","hot"]]` 与 `cases` 并列，填两个案例的实际 ID。两个 `ensemble_only` 案例均须完整，只改温度；逐物种按驻点原子、坐标、频率等证据逐一匹配，而非按行号或标题。两侧简并度、电子能和单点证据必须一致；暂不支持独立转子或片段修正。坐标轴改变、频率不同、出现新构象时不能用此差值。查看 `comparisons[].population_changes` 或 XLSX 的 `Population changes`：权重为分数，差值为右减左的百分点，不是跨温度反应能差。

要问“换成高层级单点后，哪个构象占比最高、相对 G 有没有反转”，用 `"compare_single_point":[["thermal","corrected"]]`。左侧用热化学层，右侧复用同一温度、几何及频率原文和段，只加 `single_point_model` 与各构象的 `single_point` 来源。配对后 `Population changes` 的 `right_relative_g_same_reference_kj_mol` 仍以左表最低 G 对应的**同一个构象**为零，因此可为负；不要与各表各自最低 G 归零的 `relative_g_kj_mol` 混淆。可用 `"plot_ensemble":{"species":"butane","quantity":"weight","compare":["thermal","corrected"]}` 并排核对占比。

如需可编辑的构象柱状图，在下例与 `output_path` 同层给 `plot_path:"butane.plot.json"`，并在 `parameters` 中给 `"plot_ensemble":{"species":"butane","quantity":"weight"}`；只画多温度表中的一个案例时，在该选择中另给明确 `case_id`。若已按上文算出温度间的占比变化，改用 `"plot_ensemble":{"species":"butane","quantity":"weight","compare":["room","hot"]}` 画两温度并排柱；左右顺序须与表中的比较一致。横轴沿用第一组构象编号，第二组按驻点身份对齐，点来源仍保留第二组原编号。图上是百分比，点来源保留表中的 0–1 权重。把 `quantity` 换成 `"relative_g_kj_mol"` 可画相对最低 G 的自由能（不把简并度乘入能差）。横轴为原表零基构象编号。选中物种有未通过的构象时不画，先看该行原因。用 `visualization_scientific_plot` 的 `load` 和 `export` 重开及导出。

有两温度或单点校正前后的已通过配对时，用相同的 `compare` 顺序加 `"quantity":"relative_g_kj_mol"`。两组都以**左组最低 G 对应的同一驻点**为零，各自减去该驻点在本条件下的 G；所以右组可为负。原构象表仍按各组最低值归零。`Population changes` 中 `right_minus_left_relative_g_kj_mol` 是右减左；相对电子能（有单点则替换）、热校正和准谐校正均为 kJ/mol。标准态项按每个分子列出，在同条件构象差中抵消，不要再加。

重画已保存的配对不用重读日志。调 `visualization_molecular_analysis`，给 `operation:"export_data"`、原报告 `path`、`format:"xlsx"`、新 `output_path` 和 `plot_path`，并给 `parameters:{"expected_sha256":"原报告摘要","plot_ensemble":{"species":"butane","quantity":"relative_g_kj_mol","compare":["room","hot"]}}`。先核实摘要、配对与表内数值，不代表重新验收原计算。核对返回的 `plot.status`，表格写入成功不代表图稿没有文件冲突。

```json mcp=visualization_molecular_analysis case=conformer_populations
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"operation":"reaction_free_energies","engine":"gaussian","project_root":"/path/to/project","output_path":"populations.json","parameters":{"ensemble_only":true,"method":"B3LYP","basis":"def2-SVP","environment":"gas","temperature_k":298.15,"reference":"1atm","target":"1atm","species":{"butane":{"smiles":"CCCC","atomnos":[6,6,6,6,1,1,1,1,1,1,1,1,1,1],"charge":0,"multiplicity":1,"rmsd_angstrom":0.1,"role":"minimum","conformers":[{"path":"anti.log","degeneracy":1},{"path":"gauche.log","degeneracy":2}]}}}}}
```

用 `export_data` 读取保存的 JSON 导出 XLSX。**Conformers** 中 `relative_g_kj_mol` 以本物种最低已纳入 G 的零基 `reference_conformer_index` 行为零点，不包含简并度项；`weight` 按简并度和 Boltzmann 因子归一。`Ensembles.g_hartree` 是整个集合的自由能，不是最低单行值。只要存在漏项，先查 `reason`；`accepted_only` 只在已纳入行之间归一。对称原子换序仅按保持手性和同位素的分子图映射检查，超出枚举上限时不认定为新构象。

构象精修后可用独立频率输出做热化学。`reaction_free_energies` 中构象的 `path` 和 `segment_index` 指向频率段，`optimization={"path":"opt.log","segment_index":0,"max_rmsd_angstrom":0.001}` 指向完成的优化段。同一文件可选不同计算段。必要时在 `optimization.atom_map` 按频率原子顺序列出零基优化源行。高精度 `single_point.atom_map` 同样按目标原子顺序列出零基单点源行。`candidate_id` 对照频率或合并日志所印标题。`reference="1M"` 要求来源输出的压力与该温度下理想气体等效压力一致。若输出为 1 atm，设 `reference="1atm"` 并按目标标准态换算。

在 `spectra_batch` 的 `parameters.comparisons` 提供 `left`、`right`（零基光谱位置）、`pairs`（XLSX Sticks 表的零基索引）和 `assignment_evidence`。仅计算同类、同轴已配对谱线的位移，可用 `max_abs_delta` 检查阈值。Multiwfn `family="crosscheck"` 用 `parameters.detail="compact"` 看电荷求和、轨道网格范数、RDG 映射和产物摘要，回查原子细项用 `full`。

独立光谱批次可设 `cache_projections=true`，按源摘要和展宽设置复用网格。重新调用仍核对谱线、参考及实验匹配。改动一份输出只重算其受影响的谱，缓存异常时按 `reused_spectra` 检查重建结果。

正常终止行之后继续出现新的 SCF、振动或光谱记录，且缺少独立作业边界时，光谱行会阻断。按原始作业文件恢复后重试，或选用可核验的历史段。

```json mcp=visualization_molecular_analysis case=five_spectra
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"spectra_batch","parameters":{"cache_projections":true,"detail":"compact","sources":[{"engine":"gaussian","path":"vib.log","method":"B3LYP","basis":"def2-SVP","kind":"ir","fwhm":10},{"engine":"gaussian","path":"vib.log","method":"B3LYP","basis":"def2-SVP","kind":"raman","fwhm":10,"options":{"temperature_k":298.15,"laser_wavelength_nm":532,"activity_convention":"static"}},{"engine":"orca","path":"visible.out","method":"B3LYP","basis":"def2-SVP","kind":"uv_vis","fwhm":0.1},{"engine":"gaussian","path":"magnetic.log","method":"B3LYP","basis":"def2-SVP","kind":"nmr","fwhm":0.1,"element":"H","reference_name":"TMS","reference_ppm":31,"reference_method":"B3LYP","reference_basis":"def2-SVP"},{"engine":"orca","path":"magnetic.out","method":"B3LYP","basis":"def2-SVP","kind":"epr","fwhm":0.1,"microwave_ghz":9.5}]}}}
```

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

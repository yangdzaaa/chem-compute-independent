---
name: chem-scientific-visualization
description: Create and export publication figures, structure-linked plots and scientific field views in Chem Compute with physical units and shared presets. 用已有数据作图、标单位、导出矢量图。不为重绘启动计算。
---

# Scientific visualization

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-scientific-visualization`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

绘图前先读 `~/.codex/presets/scientific-plot-defaults.json`。用户明确指定的样式优先。保持物理边距、字号和线宽，按内容选择 single、double 或 quad。其他版本的 `generic_line_preset.json` 只用于核对历史图稿。

Use Arial with fallback for unsupported glyphs, physical point sizes, the shared palettes and document-specific overrides. When symbols are enabled their default physical diameter is 9 pt (scatter area 81 pt²), not the source application's internal 3.6 setting. Unit labels use ASCII parentheses preceded by one space, such as `Energy (eV)`. Keep actual data units, normalization, reference and transformations correct.

Use the selected physical page dimensions. Keep physical margins and font/stroke/marker sizes when changing page dimensions. Test subplots, twins and locator-managed insets without flattening their relative arrangement. Default export is opaque white, PNG/PDF at 600 DPI with exact page size; SVG is available. Avoid tight-cropping that discards the chosen physical page.

从[分析 Skill 的双引擎光谱](../chem-scientific-analysis/SKILL.md)接续。替换项目目录，使用分析实际返回的图稿路径。已有工作台图可用 `from_figure` 生成同类文档。核对各系列的 `source.task_ids`、`source_ref` 和 `data_note`，单点差异保存在 `point_sources`。单任务 IR 可用 `from_result` 获取，再用 `process` 重算展宽。仅处理带 `raw_sticks` 的波数谱，峰位随频率因子调整，原始峰强保留 km/mol。若输出摘要或计算段冲突，先核对任务结果并重新解析。批量图的处理条件应回到 `spectra_batch` 修改。

```json mcp=visualization_scientific_plot case=ir_export
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{"project_root":"/path/to/project","operation":"export","path":"ir.plot.json"}}
```

复用工作台曲线时，用项目当前的图 ID 替换示例值。GROMACS 三维原子组 MSD 使用 ps 与 nm²，`analysis_result.plot_data` 内的 `raw_axis_labels` 和 `raw_legend` 保留 XVG 原标注。若 `plot_error` 为 `xvg_msd_unit_conflict` 或 `xvg_msd_group_conflict`，按 `output_identity` 核对文件、单位与原子组后重新分析。数字组号和名称的对应关系需查原始索引。回收成功不能证明扩散系数或统计收敛。

从工作台保存图稿前核对当前项目与图 ID。`projection_workspace_mismatch` 或 `project_figure_ambiguous` 时回到对应项目按原任务重新读取。`project_figure_unavailable` 或 `project_figure_no_data` 时检查来源与原解析记录，补齐有效数据后重试。上述情况均不写图稿。其他可用图仍可保存，零值和缺测断点分别保留。

旧空稿仍可用 `load` 打开。预览或导出提示 `plot_has_no_visible_data` 时先检查系列可见性、曲线和谱线数据，再恢复图稿。

```json mcp=visualization_scientific_plot case=analysis_figure
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{"project_root":"/path/to/project","operation":"from_figure","figure_id":"<项目图ID>","path":"msd.plot.json"}}
```

保存后在同一项目回读图稿。逐条核对 `datasets[].source` 中的任务、计算版本、文件 SHA-256 与 `data_note`，以及点数和坐标单位。跨任务比较还要确认原子组、采样时钟、参考起点、周期边界、漂移处理和拟合区间可比。任务摘要若缺区间、计数或来源，回到原分析核实，不能把缺项填成零。

```json mcp=visualization_scientific_plot case=msd_readback
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{"project_root":"/path/to/project","operation":"load","path":"msd.plot.json"}}
```

对三维原子组的 MSD，按请求范围内实际首末滞后时间和入选点数报告。斜率以 nm²/ps 计时，候选 D 为斜率除以 6 再乘 0.01，单位 cm²/s。分块统计、拟合和报告使用的样本数分别核对。残差和双对数图最多展示 512 个代表点，不能据显示点数反推完整拟合样本量。双对数坐标是相对所标单位的无量纲值。高 R²、单窗口斜率或幂指数均不足以确认扩散区间。

原曲线可核实但拟合矛盾时，仅用原始曲线并重新分析。XVG 来源、组或单位冲突时先核对原文件与同一分析的输出清单。恢复后重读实际区间、候选值和图源，避免继续使用旧残差。缺失或相互矛盾的扩散单位不参与数值对照。

回读旧的单文件 XVG 图稿时，若 `source.point_sources` 中某点的文件引用或任务与整条序列冲突，停止使用该图稿，从一致的原文件重新生成。保存回执只说明文件已写入。

先用同一路径执行 `preview` 检查图例、坐标与缺失值。图稿中 `y:null` 保留断点，孤立值以点显示，零值保留。叠加光谱按顺序交替线型，保持曲线原有采样。用 `load` 取得当前版本和文档，修改样式、标注或单位换算后的数据时用 `save` 配合 `base_sha256`。单位或参照不一致先回到原始分析。核对导出返回的 `figure_identity` 与所选图稿相同，按 `artifacts` 校验文件哈希与 `page_mm`。同名文件内容冲突时保留已有文件，使用默认带图稿身份的文件名或新 `output_stem`。

For MACE training, use `mace_validation_curve` and the returned source-bound plot. Keep the recorded epoch indices and distinguish energy per atom, force components and stress components. Overlay up to eight comparable runs from the active learning dialog. Preserve the legend-to-task mapping and selected checkpoint epochs with the exported plot. The native training dataset dialog shares the same PNG/PDF/SVG export controls. See `repo:docs/mace-training.md`.

Structure and scalar-field visualization use shared atoms/fields and selection IDs. Positive/negative difference-density isosurfaces require distinct signed thresholds and units, structure alignment and source provenance. Rendering may sample data for performance; integration and scientific export require full resolution. Do not claim a JSON extension field or planned renderer has been implemented without actual runtime evidence.

The charge-analysis dialog can publish CHGDIFF and open the common field panel. Native VTK surfaces accept explicit display sampling, adjustable signed level/colors/opacity, geometry association and PNG capture. The panel identifies display sampling and requests independent full-resolution VASP density analysis for slices, plane means and integration. Slice PNG/PDF export uses the shared page preset and 600 DPI; viewport PNG capture uses pixel scaling, not an invented physical DPI. See `repo:docs/charge-difference-fields.md`. Sampled meshes and their areas remain display results; never use them as full-grid charge evidence.

### 比较前核对证据

NEB 后台观察按采样时间读取同一作业目录中已核实顺序的中间图像。核对启动数、异常数、当前离子步、已完成离子步和电子步范围，缺测图像单列。初始电子迭代时，当前离子步可以是 1，已完成离子步可以是 0。历史目录快照仅用于追溯，路径收敛与能垒仍需逐图像核查。

工作台按原文件核对每条曲线。先匹配项目、任务和计算版本，再对照图源与输出清单中的 SHA-256 和已记录字节数。OSZICAR 对应离子步 F、汇总 d E 和电子迭代，OUTCAR 对应 TOTEN、E(σ→0)、受力和瞬时温度，DOSCAR 对应态密度。文件存在标记只说明是否读到文件。若摘要或电子步记录另有指纹，应与该文件一致。超时表示来源未核实，文件缺失与来源冲突分别处理。保留其他来源的有效曲线，勿用旧值补缺。重查同一任务的原始输出并重新解析，再打开结果页。

用上面的 `analysis_figure` 示例时，从当前有效图中取 `figure_id`，为 `path` 指定新的项目内路径。随后用同一工具的 `operation=load` 和同一路径回读，核对非空 `datasets`、原始步号、单位和来源。空数据集不能作为导出成功的证据。温度按原记录次序（K）显示，缺测处断开。轨迹回放的分区达标数仅统计有活动力读数的完整帧，按该次分析的力阈值分别核对吸附物和基底。达到 NELM 上限和 SCF 未收敛分列，末帧单独核实。

工作台对比表中，后台受力按监控采样时间读取，轨迹与末态评估各用自己的来源和阈值。切换项目后先核对任务与作业身份。按[弛豫受力示例](../chem-scientific-analysis/SKILL.md#核对弛豫受力)解析本地归档后，在结果页分别查看原始最大力与活动最大力（eV/Å）。力块或离子步号缺口应断开，缺测不补零。若来源不符或活动方向未核实，先核对同次计算的输入与输出，不能用另一条曲线替代。

在工作台的任务比较和逐帧诊断中，将活动方向最大力与同帧原始最大力分开读（eV/Å）。监控趋势取自对应作业的统计窗口，最近几步只显示窗口末段。遇到 SCF 未确认、距离缺测或范围缺失，先查帧和原子对应关系。重开回放若提示版本变化，先刷新任务再核对计算和分析记录。末态变化时，记录电子能仍可读，原物种指标须看单独的资格字段。

复现[三碎片示例](../chem-scientific-analysis/SKILL.md#核对多碎片能量)时，核对表中的 Eh 与 kJ/mol 两列。保留未校正、CP 校正、形变和结合能的不同定义。缺值“—”在后续图上留空，避免与实测零混淆。切换项目后重新运行已恢复的参数，确认来源后再出图。

### Notebook 复现与报告附件

仅运行已审阅的可信 Notebook。若 `ir.ipynb` 需要读取同目录的 `ir.csv`，显式启用 `use_notebook_directory`。它也会将相对写入定位到原目录，先检查代码不会覆盖数据。默认仍使用输出暂存目录。把下面示例的文件名换成项目内绝对路径。

```json mcp=notebook_execute case=ir_execute
{"server":"notebook-experiment","tool":"notebook_execute","arguments":{"input_path":"ir.ipynb","output_path":"ir-executed.ipynb","use_notebook_directory":true}}
```

用 `report_render_bundle_manifest` 核对 `complete` 和 `missing_files`。清单写入成功不保证附件齐全。遗漏或误传文件夹时先补齐文件，再写入新清单。仍要检查图稿内容和来源。

如果图稿来自 Notebook，先保存已执行版本及导出图稿，再用 `notebook_clean_outputs` 写入新的分享副本。只清空代码单元输出和执行计数，保留 Markdown、原始单元和附件。复核图稿时仍须查已执行版本、数据来源、单位与处理条件。路径冲突时换用新文件名。

```json mcp=notebook_clean_outputs case=ir_share
{"server":"notebook-experiment","tool":"notebook_clean_outputs","arguments":{"input_path":"ir-executed.ipynb","output_path":"ir-share.ipynb"}}
```

### 轨道和静电势表面的导出

用 VESTA 查看前先检查 `available` 和 `command`。macOS 优先使用显式配置或 PATH，随后查找应用程序目录中的 VESTA。若找不到，核对当前进程的 `CHEM_COMPUTE_COMMAND_VESTA`。预览不打开窗口，也不能证明特定文件已成功加载。

```json mcp=visualization_vesta_entrypoint case=local_preview
{"server":"visualization","tool":"visualization_vesta_entrypoint","arguments":{"launch":false}}
```

沿用[分析示例](../chem-scientific-analysis/SKILL.md)的 H₂ 受控输入。示例网格的原点和步矢使用 Bohr，数值为有符号轨道振幅（`bohr^(-3/2)`），z 变化最快。画正负等值面使用对称阈值，跨计算比较图形时注意轨道整体相位任意。检查 Cube 注释中的轨道 ID 和源文件摘要，并用项目 `artifacts` 的路径及哈希重新读取。

Cube 采用 Gaussian 文件格式，解析器名称不能证明生成它的计算引擎。导出剖面前用 `visualization_scientific_plot` 的 `load` 核对原文件、`source_sha256` 与 `parser_contract`。根据上游证据填写图例、源引擎和 `input_identity`，保留网格摘要与解析器信息，使用当前 `base_sha256` 保存后复查图稿。

回读轨道 Cube 时保留原始正负号和真实的零。若报告浮点下溢、缺行或多余数据，恢复同一轨道的完整原件并重新导出。核对源轨道 ID、步矢及 `squared_norm`。固定盒子缩小步长与固定步长扩大盒子是两项独立检查。

```json mcp=visualization_molecular_analysis case=native_orbital
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"h2.molden","family":"orbitals","native_operation":"export_cube","parameters":{"orbital_ids":["restricted:1"],"grid":{"originBohr":[-4,-4,-4],"axesBohr":[[0.5,0,0],[0,0.5,0],[0,0,0.5]],"dimensions":[17,17,17]}},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

先由 `wavefunction` 核对占据数和实际 ID。`orbital_ids` 可按顺序指定多个不同轨道，例如同一开壳层来源的 `["alpha:5","beta:4"]`。每个轨道单独导出 Cube，按首行 ID、来源摘要和文件摘要配对。若超出内存预算，减少一次选择的轨道数。实轨道用 `scalar_unit="bohr^-3/2"` 积分，检查 `squared_norm` 和网格收敛。振幅的代数积分不能用来检验归一化。

沿用受控 H₂ 的 `synthetic.out`。生成自然跃迁轨道（NTO）网格时，单次请求在同一会话中先执行 `nto`，再对指定的配对与电子侧或空穴侧执行 `nto-field`。两处 `state` 必须一致，不能借用上次会话的 `generationId`。按上游输出确认态号、行号、帧、能量和多重度。不同输出段、缺系数或来源摘要不符时先取回同源伴随文件。只在 `companions` 中传 `output` 及需要的 `orcaCis`、`orcaJson` 项目文件。

```json mcp=visualization_molecular_analysis case=native_nto_field
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"h2.molden","family":"excitation","native_operation":"run","companions":{"output":{"project_path":"synthetic.out"}},"analysis_parameters":{"operation":"nto","state":{"index":1,"sourceLine":18,"frameIndex":0,"energyEv":2.72114,"multiplicity":1}},"parameters":{"operation":"nto-field","state":{"index":1,"sourceLine":18,"frameIndex":0,"energyEv":2.72114,"multiplicity":1},"pairIndex":1,"side":"electron","quality":{"mode":"dimensions","dimensions":[23,23,23]}},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

用 `field.source.revision` 匹配 `artifacts[].sha256`，取返回的项目路径做 `profile` 的 `field_path`。本例用 `scalar_unit="bohr^(-3/2)"`、`parameters={"start":[0,0,-3.8],"end":[0,0,3.8],"samples":101}` 和 `plot_path="nto.plot.json"`。起止坐标与横轴距离以 Å 计，网格外留空。纵轴是带符号振幅，积分检查归一性时对振幅平方并使用 Bohr³ 体元。用 `load` 核对图稿源摘要，图例标注态号、配对、电子侧或空穴侧，以 `export` 同时导出 PNG 与 PDF。

带 `restricted-domain` 的 ESP Cube 不能单独用于通用积分或剖面。新导出的 `domain-sha256` 注释绑定直接求值节点、密度摘要和等值面值，缺失或不一致时重新生成配对。重读时选 `family="surface"`、`native_operation="analyze"`，以 `source_descriptor.kind="cube-pair"` 代替 `source_path`。分别传 `shape` 和 `mapping` 的 `project_path` 与原始 `fieldMetadata`（保留 `id`、`source`、`grid`、`function`、`valueUnit`、`validDomain`），并使用原等值面值和 `quantitativeGrid.mode="native-default"`。旧文件没有绑定摘要时，仍需独立核对掩码来源。

```json mcp=visualization_molecular_analysis case=native_esp
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"h2.molden","family":"surface","native_operation":"generate","analysis_parameters":{"function":"esp","isovalue":0.001,"quantitativeGrid":{"mode":"spacing","spacingBohr":0.5}},"parameters":{"function":"esp","isovalue":0.001,"quality":{"mode":"dimensions","dimensions":[25,25,25]}},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

静电势示例在 0.001 e/bohr³ 的等密度面上取值。区分定量分析步长和显示网格，核对 `pair.shape`、`pair.mapping` 的源修订、完整坐标和维数。ESP 仅在指定密度面邻域求值，保留映射 Cube 与配套 `.domain.json`。仅在八个邻点都有效的单元插值，保留真实零点，缺测处留空。等值面或来源改变时重新生成配对。分区和直方图使用原生单位及分母，局部面积百分比仍相对于全分子表面。预算不足时调粗网格做诊断，再按问题精度复查。

分区 ID 要与原子选择一一对应，`molecule` 留给全分子。下例使用 O 在第一位的 OH 双重态波函数，返回氧原子表面的面积和分布。若改用全分子别名，请核对 `selection.id`、极值的 `regionId` 和分布的 `regionId` 一致。限制取值范围后 `coveredArea` 可以小于所选区域的面积。原生区间端点只打印四位小数，区间重合时减少分箱数或扩大范围。核对定量步长和显示网格的分辨率影响，勿将粗网格插值面积等同于波函数直接分析结果。

```json mcp=visualization_molecular_analysis case=native_oxygen_region
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"multiwfn","source_path":"oh.fchk","family":"surface","native_operation":"region","analysis_parameters":{"function":"esp","isovalue":0.001,"quantitativeGrid":{"mode":"spacing","spacingBohr":0.5}},"parameters":{"selection":{"id":"oxygen","kind":"atoms","label":"O","atomIndices":[1]}},"resources":{"threads":1,"memoryBudgetBytes":536870912}}}
```

RDG 和 IRI 的原生 Cube 注释可能没有限制标记。保留同一回执内的 `*.domain.json` 与 Cube，在配套文件中核对 `sourceRevision`、有效节点和密度阈值。若通用场分析拒绝受限数据，使用带 `validDomain` 的原生结果。不得通过删除、改名或拆开配套文件来解除限制。只有裸 Cube 时无法单凭数值识别哪些零来自填充。

## Local scientific references

先按问题查[判断与复算](references/decisions.md)。VIS01–08 对齐电化学原始数据与图示，VIS09–14 复查光谱、结构及路径，VIS15–18 解释误差、预测图和多组曲线。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

先读项目和用户的绘图规范。数值图使用可复现的绘图库或宿主原生图表，保留绘图数据、筛选条件和导出脚本。通过[知识检索](../chem-knowledge/SKILL.md)获取 `kind=curve` 原始列名和参照，或按[科学分析](../chem-scientific-analysis/SKILL.md)核对计算来源。

- 记录数据哈希、坐标变量与单位、能量或电位零点、归一分母、缺失点、独立重复和误差定义。数值重复的标签合并计数。
- 吸收谱查 `review:R13`，分开保存离散跃迁与展宽结果。轨迹误差查 `review:R29`。能带图查 `review:R27`，保留高对称路径与自旋标记。
- 结构图保留原子编号、晶胞、显示方向、周期镜像和颜色图例。差分场注明有符号阈值、单位及几何配准。渲染降采样与定量积分分别处理。
- 交付前复查端点、图例、刻度、裁切和标注，抽取数据点回算图上数值。区分示意、模拟和实验数据。

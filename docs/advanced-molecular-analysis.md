# Gaussian / ORCA 高级分析与可迁移出图

唯一 `chem-compute` MCP 内的 `visualization_molecular_analysis` 与工作台
“高级分析与出图”调用同一 `ProjectAnalysisService`。HTTP 为
`/api/projects/{project_id}/analysis`；科学图为同项目 `/plots`。
分析、图形与场景不依赖浏览器、Electron、Qt 或 PySide。

`import` 读取 Gaussian log/out/fchk 和 ORCA out/hess；`segment_index` 从 0 开始，
省略时只选最后计算段。内容、解析器版本和选段决定缓存身份。`from_task` 直接复用
原项目任务保存的完整分析数组；旧记录缺数组时要求重新分析或导入对应输出。
`tables` 返回已有的原子属性、偶极、NMR/耦合张量、激发态、收敛与热化学。
缺失字段保持缺失，导入时不从 Hessian 重算模式，HESS 不证明作业收敛。

同位素替换前后的两份 Gaussian 频率日志分别用 `import` 保存为分析文档（`output_path`）。
例如左侧双原子的 0、1 号原子在右侧次序颠倒，可用以下参数复核该键，不用复制位移数组：

```json
{"operation":"ir","path":"left.json","parameters":{"fwhm":20,
 "stretch_comparison":{"path":"right.json","bond":[0,1],"atom_map":[1,0]}}}
```

`bond` 是左侧零基下标；`atom_map` 按左侧顺序列出右侧的全部对应下标。
`stretch_review` 在几何一致、频率段明确打印各原子质量、完整振动方向支持
孤立伸缩时才给出候选，位移为右减左的未缩放波数差。资料不足时分别看主谱和
`right_spectrum`；旧文档缺质量表可从原日志重新导入，无须重算。核对模型和两谱
的原始强度，零强度模式不代表有可见红外峰。

若问“同一分子的 O–H 伸缩峰次序变了，是否还是同一模式”，可混用 Gaussian
频率日志与 ORCA `.hess` 两份存档。在上例的 `stretch_comparison` 内增加
`"comparison_kind":"mode"`，不要求键上同位素变化（省略仍按同位素筛选）。
先复核原子对应和同一几何，给键与映射即可，不要按峰序填配对。候选的
`left.index`、`right.index` 均为各自零基模式下标，只有 ORCA 含前六个刚体位置。
检查投影、次高投影、位移重叠和 `mass_changes`；不能仅凭差值断言是哪种模型
或质量变化所致。几何不匹配、模式混合或缺方向时不配对；缺 IR 强度仍不能判断可见性。

若换为系列中的另一种分子，只比较指定键的局部伸缩特征，不要求全分子映射。
例如确认左侧 O、H 为 0、1，右侧 O、H 为 1、2 后，改用
`"stretch_comparison":{"comparison_kind":"local_bond","path":"right.json","bond":[0,1],"right_bond":[1,2]}`。
先确认两份归档各自有完整实频、原子质量和同一几何下的笛卡尔位移。
`projection` 高只能支持各自具有该键伸缩特征，不代表相同的全分子模式。
`nearest_gap_cm1` 是候选到**本文件内**其他振动的最小原始波数间隔；
`nearest_mode_indices` 给出对应零基序号，只有一个振动时两项均省略。
这不是跨文件配对依据，也不是次高投影 `runner_up`。若间隔与数值不确定度相当，
单模归属仍未决，应复核整个近简并子空间，勿按模式号追踪。

两份 ORCA `.hess` 的已存文档也可按上述方式比较完整 Cartesian 模式。若只有一份
`.hess`，其中有完整的 `$hessian`、`$atoms` 与 `$vibrational_frequencies`，
确认原频率分析无约束后，可改用以下形式。示例是模拟的 O、H、F 三原子体系，
须按原子原顺序给出目标**全部**质量（u），不默认替换任何位置：

```json
{"operation":"ir","path":"original.json","parameters":{"fwhm":20,
 "stretch_comparison":{"bond":[0,1],"target_masses_u":[16,2,19],"unconstrained":true}}}
```

固定几何和笛卡尔力常数（Hartree/Bohr²），用 ASE 按原质量与新质量分别对角化，
不从打印模式反推力常数。仅限 3–100 原子非线性体系，要求原表前六项为零、其余为正，
回算刚体模绝对值不超过 2 cm⁻¹、振动模高于 2 cm⁻¹，原质量波数逐项误差不超过
0.5 cm⁻¹。返回的模式索引保留六个刚体位置。结果是谐近似下的位移候选，不计算新强度。
原文件没有可用 IR 强度时，谱图状态仍是 `unavailable`，可单独读 `stretch_review`。

在 `visualization_molecular_analysis` 选择 `operation="tables"`，传入导入所得的
`document`。返回的 `electronic_energies_ev` 保留 SCF、MP 和 CC 各自的序列，扫描
数组在 `scan`。下列选项放在 `parameters` 内。

- `shielding_references_ppm={"H":31.0,"C":185.0}` 按元素计算参比屏蔽减样品
  各向同性屏蔽。数字仅演示参数格式，须与计算方法、溶剂和参比物匹配。
- `qh_cutoff_cm1=100, rrho_confirmed=true` 对全正频率极小值采用熵项截频。
  先确认原始 G 来自未修正 RRHO，避免对 ORCA 已修正的熵重复处理。
  仅替换低频振动熵，焓和零点能不变，结果单列在 `thermochemistry.quasi_harmonic`。
- `exchange` 是相对热力学循环对象。当前文档为目标初态，另传三个完整文档
  `final`、`reference_initial`、`reference_final` 和 `reference_label`、
  `reference_value`、`solvent`、`standard_state`。程序检查温度、元素和电荷变化，
  使用四份原始 G，按目标反应减参比反应计算 ΔΔG。溶剂、标准态及方法一致性由调用者核对。
  `kind="pka"` 两组均按解离方向，`protons=-1`，参比值为 pKa。
  `kind="reduction"` 用正整数 `electrons` 表示得到的电子数，参比值为 V。
  `kind="pcet"` 还要求正整数 `protons`、`reference_ph` 和 `ph`，
  每升高一个 pH 单位，电位降低 (质子数/电子数) RT ln(10)/F。

ORCA 项目解析按输入核对 OptTS 优化收敛，联合频率任务要求一个虚频，反应模式及
IRC 端点仍需复核。单坐标等距松弛扫描逐点检查编号、优化和能量，其他网格保留为未核验。
NMR 和 TDDFT 分别检查屏蔽张量和激发能数量，缺失时查看 cclib 读取状态。

对 Gaussian 弛豫二面角扫描，用 `import` 加 `parameters={"relaxed_scan":true}`，
再把文档交给 `trajectory`。当唯一打印的扫描轴与各帧实测二面角一致时，
`scan_peak_review.branches` 按扫描方向拆分往返段；相邻角走最短圆弧，恰好相差
180° 或重复的点不跨接。可另给 `plot_path` 保存可编辑分支图，纵轴是相对全部
采样最低点的电子能（kJ/mol），不同于默认相对首帧的 `relative_energy_ev`。
`brackets` 中的 `rise_from_before_kj_mol` 和 `rise_from_after_kj_mol` 只从同一段内
峰两侧的采样低点算起。可按 `suggested_midpoints_degree` 在峰两侧加密。
分支极差不是过渡态势垒；不要把刚性扫描、中间优化步或未核实的角度混入曲线。

`trajectory` 的 `parameters` 可传 `contact_groups=[[0,1],[2,3]]` 和
`contact_cutoff_angstrom=3.5`，逐帧输出两组间阈值内的原子对及距离。几何接触
只能用于筛选。ORCA 原文提供的自旋期望值和带打印阈值的 Mayer 键级见
`tables.printed_electronic`。导出单个候选构型时使用 `export_data`、
`format="xyz"` 和 `parameters={"frame_index":1}`（从 0 编号），可供 ORCA
`xyzfile` 读取。省略帧号时导出所有帧。

两份已优化日志可用 `output_summaries` 准备 Gaussian QST2 端点。按反应物、产物
顺序传 `parameters.sources`，先设 `parameters.qst2_review={}`，查看 `frames` 里的末帧、
原子号、氢归属和成键初筛。后续将各自 `source` 合并回对应来源以固定文件和段。
例如零基反应物原子 5 从 1 转移到 2，可设
`qst2_review={"broken_bonds":[[1,5]],"formed_bonds":[[2,5]]}`，核对返回的候选对应。
这些编号始终按反应物顺序；重排、旋转、等价氢或采样坐标不能单独证明原子身份。
缺少唯一依据时保留多种假设，不自动取第一项。

核实后将按反应物顺序列出的产物原始零基行号填入同一对象的 `product_atom_mapping`。
工具以至少三个非共线重原子作刚体对齐，按声明断成键校验全图，不判断键级。
使用 `render_template.arguments`，补充核实过的 Å 单位 QST2 路线、资源和新输出路径，
再交 `gaussian_render_qst2`。不要再次重排产物行。只得到输入候选，未证明存在该路径或过渡态。

`irc_endpoints` 用同一引擎的两份单向路径输出（或一份 Gaussian 双向路径）与两份独立的优化频率输出核对端点。

只有一份双向 Gaussian 日志，可在研究入口用 `available_resources.log_path` 问“它的 IRC 连接目标两端了吗？”，
执行 `analysis_handoff.path_request`（`engine=gaussian`，`source_path`，`parameters.review_bidirectional=true`）。
有多段作业时，检查 `path_candidates`（最多列出 100 个带路径点标记的段）的路线和行号，
确认后用顶层 `segment_index` 和 `parameters.expected_sha256` 复读指定段，不默认最后一段。
`path_only` 只表示读到两支路径：`branches` 的首末帧按原始原子顺序，未验证目标、极小值或过渡态。
将返回的 `path_sources` 作为下面两个方向的来源，并补齐其余条件；已有两份目标日志时，
研究入口也可将三份文件按 `irc`、`reactant`、`product` 传入 `local_outputs`。

若四份日志已在项目内，可在研究入口问“这个过渡态到底连的是哪两个产物？”，用
`available_resources.local_outputs` 按下面四个角色给出路径。按 `analysis_handoff.summary_request`
复核候选极小值；上面涉及断成键的映射确认后，同一引擎的 `qst2_review.irc_endpoint_template`
已携带两端来源、原子对应和统一编号的键表。将 `path_sources` 合入其 `parameters.sources`，
为两支分别补齐经核实的原子映射、共同模型和几何判据，不按方向预设归属。
该模板不要求生成 QST2 输入；没有确认映射时勿强选，可直接按下述接口复核。
传入 `engine`，并在 `parameters` 内提供以下字段。

- `sources` 按 `forward`、`reverse`、`reactant`、`product` 分别提供项目相对
  `path`、从公共原子序号到该输出行号的零基排列 `atom_map` 和可选 `segment_index`。
- `atomnos`、`charge`、`multiplicity` 指定公共原子序数序列和电子态。
  `expected_bonds` 的 `reactant` 和 `product` 分别列出全部成键原子对。
- `bond_scale` 乘以 ASE 共价半径之和作为连通阈值。`max_rmsd_angstrom` 限制
  两路起点之间及末帧与相应极小值之间刚体对齐后的 RMSD。

仅接受可定位单向点号、末帧和完成标记的输出。相同元素标记的同构图不作区分，
构象异构和立体异构需另行复核。`result.status=matched` 仅表示上述检查通过。
核查映射、模式及势能面后再用于机理解释。单份路径门检保留点号诊断，无法单独验收端点。

`fragment_energies` 使用 `capabilities` 返回的 `fragment_energies_schema`。
指定 `complex_energy_kind="uncorrected_electronic"`，`complex` 填未校正总能。
`fragments` 为至少两个带唯一 label 的片段。每个片段的 `frozen` 为复合物构型下
自身基组的单体，`ghost` 在其余原子位置借用基函数，`relaxed` 为独立优化的单体。
每个能量项给出唯一来源、方法、基组、环境、电荷、多重度、能量和单位。实原子
`atom_indices` 为复合物零基编号，`atomnos` 和 `xyz_angstrom` 按同一顺序排列，
固定构型使用同一坐标系。`ghost_indices` 必须是其余全部原子的编号。

相互作用能等于复合物能量减各冻结单体能量之和。CP 校正量为各冻结单体自身基组
能量减 ghost 基组能量的总和。形变能为冻结单体与弛豫单体的能量差之和，结合能
为相互作用能加形变能。缺少全部弛豫单体时仅返回相互作用能。
可选 `source_path` 指向 Gaussian CP 输出，按摘要核对校正总能、BSSE 和已打印
的片段和，已有 ghost 能量时只作交叉核对。ORCA 仅核对独立复合物单点总能，
ghost 项须显式给出。组分身份为调用者声明，能量均为电子能。

### 从构象到输出归集

`conformer_inputs` 读取 `source_path` 的单帧或多帧 XYZ / extxyz。
可先用 `structure_conformer_search` 选择 RDKit 种子，再通过
`gaussian_prepare_conformers` 的 xTB/CREST 结果取得 candidates.extxyz。
指定 `output_stem`、`engine` 和 `parameters` 中的 `smiles`、`charge`、
`multiplicity`、`rmsd_angstrom`。Gaussian 另传 route、memory、nprocshared，
ORCA 另传 keywords、maxcore_mb、nprocs。保持 RDKit 加氢后的原子顺序。
核对三维立体化学，固定原子对应去重，保留原始帧号、候选 ID 和文件摘要。
几何去重次数不能直接作为热力学简并度。

`output_summaries` 使用 `parameters.sources` 数组。每项填写 engine、path、level，
可选 segment_index 和 candidate_id。Gaussian 的 SCF、MP2、CCSD、CCSD(T)、
ONIOM、CP 分别取对应输出字段。ORCA 的 FINAL 仅取唯一单点总能，选择
MP2、RI-MP2、CCSD(T)、DLPNO-CCSD(T) 或 DLPNO-CCSD(T1) 还要匹配回显。
workers 可取 1 至 4。相同内容与解析参数复用缓存，文件改变后重新解析。
失败项保留原因，修复后重跑原请求即可。通过 export_data 导出 XLSX 时保留各项来源。

### 构象与反应自由能

在 `visualization_molecular_analysis` 指定 `operation="reaction_free_energies"`，
每批选择一个 `engine`。将以下内容放入 `parameters`。

- `method`、`basis`、`environment` 和 `temperature_k` 必填。环境写 `gas`
  或输出回显中的完整溶剂关键词（如 `CPCM(water)`）。`reference` 和 `target`
  分别指定原始 G 与目标标准态，可用 `1atm`、`1M`。仅支持打印压力为 1 atm
  的单个热化学块。只有确认原始值已经作浓度换算时才把 reference 设为 1M。
- `species` 以物种名为键。每个物种提供 `atomnos`、`charge`、`multiplicity`、
  `role`（minimum 或 ts）和 `conformers`。每个构象需有项目相对 `path` 与
  正整数 `degeneracy`，可选 `segment_index`。用简并度表达重复构象。同一输出段
  需含优化收敛、完整频率、电子能和 G。Gaussian 使用 SCF 与热自由能总和，
  ORCA 使用 FINAL SINGLE POINT ENERGY 和 Final Gibbs free energy。
- 每个 TS 构象还需提供 `irc`，内容同上文 irc_endpoints 的 parameters。
  TS 要有一个虚频，双向起点与 TS 对齐，两个极小值需与反应两侧所用的构象
  文件摘要及段号一致。需另行复核虚频振动方向及方法细节。
- 可选的 `qh_cutoff_cm1` 和 `rrho_confirmed=true` 仅作用于正频率。
  在构象内填 `fragments` 时使用上文 fragment_energies 的参数格式。
  Gaussian 可加 `counterpoise={"path":"cp.log"}`；ORCA 需显式 ghost 项。
  仅给原始 G 加一次 BSSE。形变能单列用于解释结合能，避免再次计入 G。
- `reactions` 为数组，每项如
  `{"label":"R1","reactants":{"A":1},"products":{"B":1},"ts":"TS1"}`。
  可省略 ts 来单算反应自由能。活化自由能以 IRC 核实的两侧极小值为参照。

按简并度加权计算构象配分和，输出逐项权重及系综 G。缺失或失败的构象保留原因，
`partial` 仅表示可用子集估算。缺少 TS 证据时保留可算的反应自由能，势垒留空。
使用 `export_data`、`format="xlsx"` 并传入返回的 result 作为 document，
可导出反应、系综、构象、条件、路径和片段数据。所有反应与势垒数值以 kJ/mol 计。

在 reactions 中也可用 label 和 exchange 指定参比反应，initial、final、
reference_initial、reference_final 均填写已定义的物种名。其余电子、质子和
pH 参数与 tables 一致。使用同批溶剂及 1M 目标标准态，计算四个系综的相对值。

| 操作 | 语义 |
|---|---|
| orbitals | 分 restricted/alpha/beta 能级、占据和 HOMO/LUMO；轨道能隙不作光学带隙 |
| trajectory | 结构帧、内坐标与相对能参考；SCF/几何数量不同则不猜对应关系 |
| uv_vis | 单位面积 Gaussian/Lorentzian 核；缺 f 与 f=0 不混淆；FWHM 为 eV |
| raman | 显式激光波长、温度及 static/dynamic 活性定义；动态激光须一致 |
| vibration | 显式模式编号、位移定义、Å 振幅和帧数；原几何不变 |
| scene | 相机、帧、原子颜色/半径/标签、选择、测量、键与三角网格 |
| render / animation / sequence | PNG/PDF/SVG、GIF、逐帧图片；不改变当前帧与相机 |
| profile / slice / slice_export | CUBE 一维采样、二维切片、等高线和物理坐标出图 |
| combine / integrate | 对齐网格运算、区域积分、逐层电荷位移；拒绝降采样网格积分 |
| isosurface | 物理坐标等值面、面积、可选颜色映射 |
| export_data | JSON、XLSX、XYZ、CUBE、OBJ、PLY |
| load / save / revisions / restore | 共用文件版本；覆盖须给 base_sha256 |

`capabilities` 返回操作、参数签名、场景 schema 与后端配置状态。`uv_vis` 的 nm 视图
在 hc/λ 处显示 eV 域强度，纵轴仍是 f/eV，不冒充每 nm 密度。Raman 是相对强度，
激光/热占据因子使用原始频率，显示缩放另存。cclib SCF/轨道能为 eV，激发能为 cm⁻¹，
热化学总量为 hartree，熵为 hartree/K，温度 K，压力 atm。

```json
{"operation":"uv_vis","path":"04_分析/water.analysis.json",
 "parameters":{"fwhm":0.2,"axis":"eV","peak_shape":"gaussian","samples":1001},
 "plot_path":"04_分析/water.uv.plot.json"}
```

科学图使用既有 `ScientificPlot`：样式、叠加、标注、参考线、坐标范围、曲线/棒谱、
仿射显示变换和局部放大图存入同一文档。默认 600 DPI PNG 与矢量 PDF，另支持 SVG。
物理字号、线宽和外边距不随画布缩放。积分为网格节点矩形求和，输出单位含 Å³；
CUBE 未编码的标量单位须显式声明，不把 bohr⁻³ 悄悄当 Å⁻³。

Windows 提供 Multiwfn 后配置：

```powershell
$env:CHEM_COMPUTE_MULTIWFN_EXECUTABLE = 'C:\Science\Multiwfn\Multiwfn.exe'
```

科学绘图和 XLSX/等值面依赖列在安装副本的 `requirements-extras/visualization.txt`；
迁移时沿用管理环境安装该带 hash 的依赖清单。程序不分发 Multiwfn 可执行文件。

`convert_wavefunction` 对 ORCA gbw 调用显式配置的
`CHEM_COMPUTE_ORCA_2MKL_EXECUTABLE`，对 Gaussian chk 调用
`CHEM_COMPUTE_FORMCHK_EXECUTABLE`。转换在独占临时目录运行并核对可解析的
Molden/FCHK，再通过项目文件服务保存；未配置不会尝试猜测程序路径。

`multiwfn` 的 family 包括 wavefunction（电荷、键级、组成、Bader）、orbitals、surface
（ESP/ALIE/区域/分布）、grid（空间函数/盆/拓扑）、interaction（NCI/RDG、IRI、IGM、IGMH、
片段贡献）、hirshfeld（显式有限簇面与 dnorm）、excitation（NTO、空穴/电子）及 reactivity。
请求明确 `resources.threads` 和 `resources.memoryBudgetBytes`；
`native_operation`、parameters 与 source_descriptor 遵循上游相应 session 的数值请求。
输入/伴随文件使用项目相对路径，后端在本次独占快照目录执行，产物再通过文件服务写回项目。
参数、源内容、可执行文件和 settings 均进入身份。未配置时明确返回
`multiwfn_executable_not_configured`。可用 `capabilities.multiwfn.path_candidate`
查看 PATH 命中的候选入口。只有显式配置的路径或命令名用于执行。配置失效时分别返回
`multiwfn_executable_missing` 或 `multiwfn_executable_not_executable`。

17 个上游数值模块的固定来源、hash 和修改范围在 `chem_compute_core/_ester/SOURCE.json`，
许可随包保留；这是非官方接入。协议替身证明封装和产物交接，不是原生科学数值验收。
Windows 程序、DLL 与真实数值验收待用户提供后端后执行。

## PySCF 双构象溶剂单点（MCP，固定几何）

仅在接受固定几何电子能近似时，以 `engine=pyscf`、`operation=conformer_inputs`、
`parameters.review_only=true` 复核结构和去重。核对原子顺序、物种和闭壳层状态。
保留原请求，在 `parameters.single_point_review` 中放入返回的 `selection`
（`frame_indices` 选择两个不同代表，保留 `review_sha256`）和 `electronic_model`。
例：`{"method":"RHF","basis":"6-31g*","solvation_model":"ddCOSMO","epsilon":78.4}`。
这是用指定相对介电常数模拟水的例子，不自动选择溶剂或方法。

对缺日志的每个 `single_point_review.observations` 项，检查 `run_template`，另经授权后
补齐 `arguments.env_id` 和项目内独立空目录的绝对 `workdir`，用 `chem_compute_call_tool`
调用已有 `local-runtime.local_run_python_env`。使用已装 PySCF、无用户配置的可信环境，
不替换脚本、不要拼接数据到代码中。运行回执可能含坐标。
在 `single_point_review.sources` 按 `candidate_id` 填写项目相对路径 `path`（各自的
`ddcosmo.log`）、stdout 里的 `expected_sha256` 和执行回执的 `exit_code`，再发原复核请求。
两份记录及打印的模型、几何等一致后，`second_minus_first_kj_mol` 按所选顺序相减。
不自动加气相热修正，不代表溶液自由能或已优化的极小值。

已有双帧 XYZ 和一两份未归属的 PySCF ddCOSMO 输出时，可在研究入口用
`available_resources.source_path` 和 `local_outputs` 询问“这两种构象的水相单点哪些能复用？”
不需要先知道候选编号或摘要。按提示补齐 `geometry_template` 中的分子图、电荷、多重度、
去重尺度及必要映射。程序从 `single_point_review.unassigned_outputs` 复读日志，
按打印的原子行、Å 坐标和电子态查找匹配，不自动旋转或猜同元素对应。
`review_template` 仅建议来源；需核实项目归属、模型和运行回执，并逐项补入真实 `exit_code`
后才能替换原 `single_point_review` 复核。没有退出证据不等于计算失败或需要重算。

若已有同一对几何的两份气相 RHF 日志和两份 ddCOSMO 日志，研究入口可将四份
`local_outputs` 与同一双帧 `source_path` 交给上述流程。核实 `review_template` 的
`gas_sources`（气相）和 `sources`（溶剂）分别对应同样两个候选，并补齐四份退出回执。
`gas_comparison` 的两个差值均为 `selection.frame_indices` 的第二项减第一项，
`solvent_minus_gas_gap_kj_mol` 为溶剂差值减气相差值。只读同方法、基组、电子态和
几何上的收敛电子能；各自的 SCF 收敛阈值见 `observations` 及其 `gas_point`。
即便气相日志另含 Gibbs 能，也不与溶剂电子能相减。各相丰度还需相应的极小值、
热修正、构象覆盖与简并度，并明确温度和标准态。

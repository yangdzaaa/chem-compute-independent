# Gaussian / ORCA 高级分析与可迁移出图

唯一 `chem-compute` MCP 内的 `visualization_molecular_analysis` 与工作台
“高级分析与出图”调用同一 `ProjectAnalysisService`。HTTP 为
`/api/projects/{project_id}/analysis`；科学图为同项目 `/plots`。
分析、图形与场景不依赖浏览器、Electron、Qt 或 PySide。

`import` 读取 Gaussian log/out/fchk 和 ORCA out/hess；`segment_index` 从 0 开始，
省略时只选最后计算段。内容、解析器版本和选段决定缓存身份。`from_task` 直接复用
原项目任务保存的完整分析数组；旧记录缺数组时要求重新分析或导入对应输出。
`tables` 返回已有的原子属性、偶极、NMR/耦合张量、激发态、收敛与热化学。
缺失字段保持缺失，模式不从 Hessian 重算，HESS 不证明作业收敛。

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
`multiwfn_executable_not_configured`。

17 个上游数值模块的固定来源、hash 和修改范围在 `chem_compute_core/_ester/SOURCE.json`，
许可随包保留；这是非官方接入。协议替身证明封装和产物交接，不是原生科学数值验收。
Windows 程序、DLL 与真实数值验收待用户提供后端后执行。

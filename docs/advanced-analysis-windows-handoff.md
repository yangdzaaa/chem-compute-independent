# Windows 高级分析接续

> 历史开发交接。当前操作见[分子分析](advanced-molecular-analysis.md)和[本地工作台](local-project-workbench.md)。

本批集中在底层分析、场景、绘图及共享项目接口。当前简易网页只是共用服务的
验收入口，后续不需要围绕它继续开发。保留唯一 `chem-compute` MCP。

## 已接入的代码

- `chem_compute_core/molecular_analysis.py`：完整科学数据文档、分自旋轨道、
  UV-Vis/Raman、振动动画帧、轨迹/内坐标、热化学与原子属性表。
- `chem_compute_core/scalar_analysis.py`：斜网格采样、剖面、切片/等高线、
  运算、积分/电荷位移、等值面和离屏出图。
- `chem_compute_core/molecular_scene.py`：独立相机、样式、选帧、标签与网格，
  无窗口 PNG/PDF/SVG/GIF/序列导出。
- `chem_compute_core/scientific_plot*.py`：复用既有图形文档，增加棒谱、
  显示变换、局部放大及 SVG；原始数据和显示配置分离。
- `chem_compute_ops/project_analysis.py`：文件版本、缓存、项目文件保护、
  后端输入快照与结果/产物交接。`from_task` 复用已存在的任务分析。
- `chem_compute_gaussian/scientific_reader.py`、`chem_compute_orca/scientific_reader.py`、
  `chem_compute_orca/hess_reader.py`：引擎专用读取，显式选段与原始单位。
- `chem_compute_core/_ester/`：Ester Studio 2.2.3 的 17 个 Python 数值模块。
  仅调整包内相对导入、加来源标识及规范末尾空行，原始 hash 与集成 hash 在 `SOURCE.json`。
- `chem_compute_core/multiwfn_backend.py`：无桌面依赖的 Multiwfn 适配，
  8 个 family 共用输入身份、显式资源、程序/settings 身份和原生输出回收。
- `tools/mcp/servers/visualization.py`：统一 MCP 内按需发现
  `visualization_molecular_analysis`，继续复用 `visualization_scientific_plot`。

## 已有证据及其边界

本机通过真实归档 Gaussian H2 和已回收 ORCA 6.1.1 水分子输出进行解析/出图回放。
ORCA 原始总能量为 −74.96590119219 Eh；Gaussian 原始频率为 5481.1263 cm⁻¹。
ORCA HESS 完整 9 个模式可用于振动 GIF。未新增集群作业。
UV-Vis 用明确标记的合成跃迁补充数值回归，不作为真实 TD 计算结果。

工作台读取 MCP 生成的场景、修改相机/标签、保存再导出已验证；共享文件版本一致。
测试覆盖谱积分、缺失强度、占据、质量加权、斜网格、方法/源/后端变更失效、
原生会话关闭及产物交接。Multiwfn 测试使用协议替身，未执行原生程序。
NMR/跃迁张量只展示解析器确实提供的内容，缺失字段不生成替代数值。

macOS 开发环境为共享 `main-py312`，不要把它直接复制到 Windows；
安装副本中已有带 hash 的 `requirements.txt` 和
`requirements-extras/visualization.txt`。后者新增 scikit-image/openpyxl。

## Windows 上应接着完成

1. 在 Windows 对应环境安装同一项目，保留一个 `chem-compute` MCP。
   设置 `CHEM_COMPUTE_MULTIWFN_EXECUTABLE` 为用户提供的真实程序。
   通过 `capabilities` 核对后端路径、family 和参数。
2. 为 ORCA `gbw→Molden` 配置 `CHEM_COMPUTE_ORCA_2MKL_EXECUTABLE`；
   Gaussian `chk→fchk` 配置 `CHEM_COMPUTE_FORMCHK_EXECUTABLE`。
   `convert_wavefunction` 已接入独占目录与产物核验，真实程序转换尚未验收。
3. 用小体系逐项跑原生数值：先轨道/CUBE、电荷和键级，再 ESP/ALIE、
   NCI/RDG/IRI/IGMH、Hirshfeld 面、拓扑/Bader，最后激发态 NTO/空穴电子。
   保留原生 stdout、数值表、CUBE、程序/settings hash，与当前源一一对应。
4. 核对 Windows Multiwfn 版本菜单、settings、DLL、编码、路径含空格、
   原生进程退出和取消。若与固定上游协议不同，只修改对应 backend adapter，
   保持现有项目、文件版本、科学结果和场景文档。
5. 补真实 TD/NMR/Raman/开壳层、IRC/扫描/NEB 的代表样本，核对源字段、
   帧/态关联和单位；样本验证与软件实机验证分别记录。

Windows 数值验收未完成前，不把“源码和协议已接入”说成“全部科学方法已实机通过”。
无需先做前端优化或更换应用壳。操作和数据格式见 `advanced-molecular-analysis.md`。

<p align="center"><img src="docs/assets/mark.svg" width="84" alt=""></p>
<h1 align="center">Chem Compute</h1>
<p align="center">面向计算化学的科研工作台，在同一项目里建模、运行计算、分析结果。</p>
<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="docs/GETTING_STARTED.md">快速开始</a> ·
  <a href="docs/ENGINES.md">引擎支持</a> ·
  <a href="docs/README.md">文档导航</a>
</p>

[![本地工作台展示单层 MoS₂ 球棍模型和结构编辑控件](docs/assets/workbench.png)](docs/assets/workbench.png)

*[本地浏览器工作台](docs/local-project-workbench.md)实拍，打开的是 [90 原子 MoS₂ 示例](docs/assets/MoS2.xyz)。结构仅供演示，未经弛豫。*

## 从科研问题出发

- **材料与表面**　构建表面模型，检查 VASP 输入，跟踪可动原子受力。有投影态密度时，可进一步分析吸附位点附近的电子态。
- **分子与反应路径**　用 xTB 和 CREST 搜索构象，准备量化输入，再从 Gaussian 或 ORCA 输出检查振动频率与反应路径。
- **动力学与界面**　比较不同轨迹的密度分布和驻留时间。用相容的采样窗口估计自由能，检查窗口重叠。
- **机器学习**　用原子间势筛选候选结构。将描述符与标签配对训练模型，按材料类别留组检验外推表现。
- **反应网络**　在给定活度和位点约束下，对比平均场微观动力学与空间晶格 kMC。

[引擎支持矩阵](docs/ENGINES.md)涵盖 VASP 与 Phonopy、GROMACS 与 OpenMM、CP2K 与 Quantum ESPRESSO，以及 MACE、SevenNet 等机器学习势。可先[按场景选工作流](docs/WORKFLOWS.md)，再确认哪些环节需要外部软件。

## 一个项目，三种操作方式

在浏览器中查看和编辑结构，用 CLI 重复执行项目操作，或让 AI Agent 通过模型上下文协议（MCP）调用工具。连接同一项目和任务库后，可以换入口继续跟进作业。工作台可独立运行，无需 AI 服务。

![工作台、命令行及通过 MCP 接入的 Agent 共享项目文件、任务和结果，按需使用本机或 SSH 连接的 Slurm 集群](docs/assets/architecture.svg)

输入准备和小型计算可在本机完成。远端引擎配置好后，可以[跟踪 Slurm 作业](docs/MCP_USAGE.md#中途查看与保存结果)并回收结果。解读结果前，从引擎输出核对数值收敛情况。

## 快速开始

在源码根目录使用已具备便携依赖的 Python 3.12，选择仓库外的全新安装目录。首次配置请看[安装与示例](docs/GETTING_STARTED.md)。以下命令适用于 macOS 和 Linux 的 POSIX shell。

```sh
RT="$HOME/ChemCompute/runtime"
python tools/codex_install.py check
python tools/codex_install.py install --install-root "$RT"
python tools/codex_install.py verify --install-root "$RT"
export CHEM_COMPUTE_EVIDENCE_ROOT="$HOME/ChemCompute/evidence"
python -I "$RT/launch.py" --cli workbench open
```

把 [MoS2.xyz](docs/assets/MoS2.xyz) 复制到仓库外的新研究目录，在工作台添加该目录并打开文件。浏览示例无需集群账号。外部求解器和模型权重按需另行配置。

## 文档与贡献

[文档导航](docs/README.md) · [Agent 与 MCP](docs/MCP_USAGE.md) · [系统架构](docs/ARCHITECTURE_MAP.md) · [更新记录](CHANGELOG.md)

遇到故障或需要新方法，请带可分享的小算例[提交问题](https://github.com/yangdzaaa-afk/chem-compute-independent/issues/new/choose)。参与开发请先看[复现与测试说明](CONTRIBUTING.md)。

## 授权与引用

本项目为[内部专有科研软件](SECURITY.md)，使用和分发须在授权范围内。为便于复现，请记录 Chem Compute 提交号，并按各自要求引用实际使用的引擎、模型和数据集。

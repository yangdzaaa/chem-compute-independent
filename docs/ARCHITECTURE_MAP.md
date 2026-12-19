# Chem Compute 架构地图

[文档导航](README.md) · [开发流程](../CONTRIBUTING.md) · [近期变更](../CHANGELOG.md)

![工作台、CLI 和 MCP 共享项目数据，连接本地资源与远程集群](assets/architecture.svg)

工作台在本机浏览器中提供交互界面，CLI 提供脚本入口，MCP 将项目操作和各领域工具提供给 Agent。项目目录保存输入输出，任务库记录执行状态及来源。Ops 处理提交、观察与回收，具体计算能力由各引擎实现。只分析已有文件时可直接调用解析与可视化能力。

先按用户遇到的操作定位入口，再查涉及包的 `AGENTS.md`。下列路径按职责分组，实际调用关系以当前实现和测试为准。

## 从现象定位

- **工具不可见、schema 不匹配、安装版本不一致**　查看[安装器](../tools/codex_install.py)、[MCP 路由与适配](../tools/mcp/)和[路由测试](../packages/chem_compute_core/tests/test_project_mcp_router.py)。对照[安装指南](MCP_PORTABLE_INSTALL.md)区分源码、安装副本和活动会话。
- **命令行与项目操作不一致**　查看[命令行包](../packages/chem_compute_cli/)和[项目客户端测试](../packages/chem_compute_cli/tests/test_project_client.py)。公开入口为 `chem-compute`。
- **任务状态、准备、提交、回收或恢复异常**　从[日常流程测试](../packages/chem_compute_core/tests/test_project_execution_flow.py)对照项目入口和[共享运行时](../packages/chem_compute_core/)。具体引擎的输入、输出和科学检查回到对应包。
- **结果数值、单位、轨迹或图形异常**　先区分源文件、引擎解析和共享分析。分别查[分子分析](../packages/chem_compute_core/src/chem_compute_core/molecular_analysis.py)、[场景](../packages/chem_compute_core/src/chem_compute_core/molecular_scene.py)或[绘图测试](../packages/chem_compute_core/tests/test_scientific_plot.py)。
- **网页和 MCP 结果不一致**　按[工作台说明](local-project-workbench.md)核对项目、任务、文件版本和来源，再定位[应用](../apps/)与共享服务。

## 包与契约

[核心包](../packages/chem_compute_core/AGENTS.md)拥有领域模型、运行时、远端执行端口和插件注册。引擎包负责各自的输入、解析、恢复和科学检查。各引擎的约定见 [VASP](../packages/chem_compute_vasp/AGENTS.md)、[Gaussian](../packages/chem_compute_gaussian/AGENTS.md)、[ORCA](../packages/chem_compute_orca/AGENTS.md)、[MD](../packages/chem_compute_md/AGENTS.md)、[ML](../packages/chem_compute_ml/AGENTS.md)。

涉及既有跨引擎编排、知识、文献或运维时，分别查 [campaign](../packages/chem_compute_campaign/)、[knowledge](../packages/chem_compute_knowledge/)、[lit](../packages/chem_compute_lit/) 和 [ops](../packages/chem_compute_ops/)。普通 `assist` 和 `reproducible` 调用沿用日常项目流程。

按需参考[架构约束](02_ARCHITECTURE_INVARIANTS.md)、[包边界](04_PACKAGE_BOUNDARIES.md)、[领域模型](05_DOMAIN_MODEL.md)、[插件契约](06_ENGINE_PLUGIN_CONTRACT.md)、[来源追溯](08_ARTIFACT_PROVENANCE_CONTRACT.md)和[科学检查](12_VALIDATION_AND_GATE_CONTRACT.md)。旧设计中的登记步骤见[历史说明](README.md#查设计沿革时)。

## 依赖边界

生产包不导入 `scripts`、`tools`、测试或示例。以下保留原架构中禁止的依赖方向和受控流程约束。

```text
engine -> database direct writes without core repository/service
engine -> another engine package
engine -> CLI business logic
engine -> scripts/tools
campaign -> raw VASP/Gaussian/MD command construction
controlled research orchestration -> executable TaskGraph or final domain input without ResearchDecisionPackage
production runtime -> desktop design tree / .kb vector index / Codex MCP registration
knowledge -> unregistered raw files
CLI -> direct scientific computation
```

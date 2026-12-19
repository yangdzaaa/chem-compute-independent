# Chem Compute 文档

[中文首页](../README.md) · [English overview](../README.en.md) · [更新记录](../CHANGELOG.md)

## 开始使用

- [Getting Started · 首次安装](GETTING_STARTED.md)　从下载到打开第一份三维结构。
- [User Guide · 工作台](local-project-workbench.md)　管理项目、编辑文件、查看任务。另见[结构编辑](weas-structure-workbench.md)和[命令行](13_CLI_CONTRACT.md)。
- [Computational Engines · 引擎支持矩阵](ENGINES.md)　按领域查询能执行的计算、外部依赖和适用范围。
- [Scientific Workflows · 科研工作流](WORKFLOWS.md)　从研究问题选择输入、方法和结果检查。
- [HPC & Remote Computing · 远程计算](MCP_PORTABLE_INSTALL.md#项目和远程配置)　配置站点，了解[提交](MCP_USAGE.md#集群-jobsub-提交)、[监控与回收](MCP_USAGE.md#中途查看与保存结果)和[恢复](MCP_USAGE.md#找回中止和恢复任务)。
- [AI Agent & MCP · 智能体协作](MCP_USAGE.md)　注册服务、发现工具、接续已有计算。

## 按问题查找

- **安装失败或版本不一致**　[依赖与版本切换](MCP_PORTABLE_INSTALL.md#诊断升级与回滚) · [凭据](17_SECURITY_AND_SECRETS.md)
- **准备 VASP 任务**　[阶段推进](usage/VASP_PROJECT_WORKFLOW.md) · [INCAR 标签](usage/VASP_INCAR_TAG_REFERENCE.md) · [方法配置](method_profiles/)
- **分析分子输出**　[初始结构](MCP_USAGE.md#分子初始结构) · [Gaussian](MCP_USAGE.md#从分子直接准备-gaussian-输入) · [ORCA](MCP_USAGE.md#orca) · [光谱、轨道与场](advanced-molecular-analysis.md)
- **分析已有轨迹**　[MD 统计](MCP_USAGE.md#md-辅助统计) · [采样诊断](MCP_USAGE.md#能量时间序列的采样诊断) · [均方位移](MCP_USAGE.md#已有轨迹的均方位移)

## 项目与开发

- [Architecture · 架构地图](ARCHITECTURE_MAP.md)　从用户操作定位入口、实现和测试。
- [Developer Guide · 贡献指南](../CONTRIBUTING.md)　复现问题、验证修改和提交贡献。
- [Changelog · 更新记录](../CHANGELOG.md)　查看主线对使用方式的影响。

<details>
<summary>维护者参考、开发约定与历史资料</summary>

## 修改项目时

[贡献指南](../CONTRIBUTING.md)说明如何复现和验证。[架构地图](ARCHITECTURE_MAP.md)按问题定位包、接口和测试。方法与流程选择遵循[科研经验调研与复用](23_OPEN_SOURCE_REUSE_POLICY.md)。修改调用方式时同步对应的操作说明和 Skill，修改模块职责时同步架构地图。新入口从本页链接，命令示例只在对应指南维护。

遇到说明冲突时，开发范围和远端操作遵循当前用户指令与适用的工作约定。源码行为查当前实现和测试，安装端可用参数查当前会话的工具 schema。安装版本、测试结果和真实作业证据分开核对。

## Codex 读取哪些约定

- [开发与计算规则](../AGENTS.md)统一规定任务范围。包内说明补充本包约束。[启动提示](../prompts/CODEX_START_HERE.md)、[会话恢复](03_CODEX_EXECUTION_PROTOCOL.md)和[代码阅读工具](20_CODEX_SUBAGENT_OPERATING_MODEL.md)用于继续工作。
- [跨引擎编排](../.codex/skills/chem-real-compute-orchestration/SKILL.md)配合 [VASP](../.codex/skills/chem-vasp-real-compute-runbook/SKILL.md)、[Gaussian](../.codex/skills/chem-gaussian-real-compute-runbook/SKILL.md)、[MD](../.codex/skills/chem-md-real-compute-runbook/SKILL.md)、[ML](../.codex/skills/chem-ml-real-compute-runbook/SKILL.md) 操作说明使用。ORCA 查[分子量化技能](../.codex/skills/chem-orca/SKILL.md)。查证依据用[知识检索](../.codex/skills/chem-knowledge/SKILL.md)和[科学审阅](../.codex/skills/chem-scientific-review/SKILL.md)。[VASP 科学参考](../.codex/skills/vasp-calculation-brain/SKILL.md)用于方法选择、诊断和证据评估。
- [计算授权范围](14_REAL_COMPUTE_AUTHORIZATION.md) · [故障定位](16_OBSERVABILITY_AND_OPERATIONS.md) · [验证结论](15_TEST_AND_EVIDENCE_CONTRACT.md)

## 程序与接口

- [命令行](13_CLI_CONTRACT.md) · [MCP 路由](../tools/mcp/README.md) · [VASP 与 Gaussian 生成参考](mcp/VASP_GAUSSIAN_TOOL_CONTRACTS.md)
- [项目范围](00_PROJECT_CHARTER.md) · [运行架构](01_TARGET_ARCHITECTURE.md) · [依赖约束](02_ARCHITECTURE_INVARIANTS.md) · [包职责](04_PACKAGE_BOUNDARIES.md) · [引擎适配](06_ENGINE_PLUGIN_CONTRACT.md)
- [来源追溯](08_ARTIFACT_PROVENANCE_CONTRACT.md) · [数据服务](09_DATA_PLATFORM_CONTRACT.md) · [开发部署](../deploy/README.md) · [凭据](17_SECURITY_AND_SECRETS.md)
- [领域模型](05_DOMAIN_MODEL.md) · [工作流](07_WORKFLOW_DAG_CONTRACT.md) · [知识与文献](10_KNOWLEDGE_OS_CONTRACT.md) · [科学方法](11_SCIENTIFIC_WORKFLOW_CONTRACT.md) · [验证规则](12_VALIDATION_AND_GATE_CONTRACT.md)
- [仓库检查](21_REPO_BOOTSTRAP_CHECKLIST.md) · [开发环境](24_DEVELOPMENT_BOOTSTRAP.md) · [代码与依赖](18_CODE_STYLE_AND_DEPENDENCY_POLICY.md) · [外部参考](19_EXTERNAL_REFERENCE_SOURCES.md) · [旧代码](22_LEGACY_TOOL_REUSE_POLICY.md)

## 查设计沿革时

[历史交接](ASTRA_HANDOFF.md) · [Windows 分析交接](advanced-analysis-windows-handoff.md)

[决策记录](adr/)用于解释设计取舍。[模板](templates/)按需使用。[科研目标场景](SCIENTIFIC_GOAL_CONTINUITY_PLAN.md)是回归测试输入。旧任务计划、逐任务日志和曾用安装方式可用 `git log -- <路径>` 追踪，整理前的快照为 `4739ae73`。

</details>

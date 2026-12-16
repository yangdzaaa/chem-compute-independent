# Chem Compute 文档导航

第一次使用可从安装或日常计算开始。接手开发先读[根目录工作约定](../AGENTS.md)，再看 [Astra 优化交接](ASTRA_HANDOFF.md)和涉及包的 `AGENTS.md`。

## 按操作查找

- **安装与升级**　[本机示例](../README.md) · [跨电脑安装、验证与版本切换](MCP_PORTABLE_INSTALL.md)
- **开始计算**　[日常调用](MCP_USAGE.md#日常调用) · [分子初始结构](MCP_USAGE.md#分子初始结构) · [ORCA](MCP_USAGE.md#orca) · [Gaussian 输入](MCP_USAGE.md#从分子直接准备-gaussian-输入) · [MD 输入](MCP_USAGE.md#从科研问题推进已准备的-md-输入)
- **VASP**　[项目流程与阶段推进](usage/VASP_PROJECT_WORKFLOW.md) · [INCAR 标签](usage/VASP_INCAR_TAG_REFERENCE.md) · [方法配置](method_profiles/)
- **跟踪已有作业**　[中途查看与保存结果](MCP_USAGE.md#中途查看与保存结果) · [找回、中止和恢复任务](MCP_USAGE.md#找回中止和恢复任务) · [失败处理](MCP_USAGE.md#失败处理与边界)
- **查看与分析**　[本地工作台](local-project-workbench.md) · [结构工作台](weas-structure-workbench.md) · [Gaussian / ORCA 高级分析](advanced-molecular-analysis.md) · [MD 辅助统计](MCP_USAGE.md#md-辅助统计)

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

[决策记录](adr/)用于解释设计取舍。[模板](templates/)按需使用。[科研目标场景](SCIENTIFIC_GOAL_CONTINUITY_PLAN.md)是回归测试输入。旧任务计划、逐任务日志和曾用安装方式可用 `git log -- <路径>` 追踪，整理前的快照为 `4739ae73`。

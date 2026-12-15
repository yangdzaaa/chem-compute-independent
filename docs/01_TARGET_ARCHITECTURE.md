# 运行架构

## 入口和运行副本

- Codex 连接一个 `chem-compute` MCP。项目操作由项目工具承接，领域工具由路由器发现和调用。见 [MCP 实现](../tools/mcp/README.md)。
- [CLI 项目客户端](../packages/chem_compute_cli/src/chem_compute_cli/project_client.py)解析 manager 位置，用安装端的 MCP 会话调用项目工具。源码变更需要同步安装后才能影响该副本。
- [本地工作台](local-project-workbench.md)通过本地服务访问项目文件和任务记录。浏览器使用[已构建资源](../apps/research_workbench/)，无需在每个项目启动独立的 Codex。

## 一次计算的数据流

1. 根据项目和任务身份恢复记录，确定当前引擎、目录、输入、授权范围和阶段。
2. 引擎适配器检查输入和资源。项目入口组织准备与提交，共享运行时承接远程操作。任务记录保存尝试和调度器标识。
3. 状态与日志分别反映调度进展和程序进展。收集核对来源、文件集合及摘要。解析使用与本次计算匹配的文件。
4. 原始结果、分析、科学检查和图形分别保留来源。后续工作复用已有记录，修订文件时核对原版本。

项目任务存储、文件和可选服务见[数据边界](09_DATA_PLATFORM_CONTRACT.md)。[包职责](04_PACKAGE_BOUNDARIES.md)规定依赖方向，[架构地图](ARCHITECTURE_MAP.md)用于定位源码与测试。

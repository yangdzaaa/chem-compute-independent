# 开发环境与独立运行环境

[用户安装入口](GETTING_STARTED.md) · [贡献指南](../CONTRIBUTING.md)

完整工作区按 Python 3.12 锁定。MatGL 1.x 与当前 Qdrant 客户端在更高版本 Python 上的 NumPy 依赖要求存在冲突。`chem-compute-vasp` 的 `modeling` 与 `ml-relax` extras 分环境安装。源码位于 exFAT 外置盘时，`uv sync` 可加 `--link-mode=copy`。

完整 workspace 使用 Python 3.12 和 [uv 工作区](../pyproject.toml)。当前 Mac 复用 `~/Python/environments/main-py312`。检查或安装库前读 `~/Python/AGENT-INVENTORY.md`。冲突的科学依赖按登记环境隔离。

开发源码、安装副本、项目目录、证据和数据库分别管理。源码测试使用[贡献指南](../CONTRIBUTING.md)中的入口。便携安装依赖见[运行锁文件](../tools/mcp/portable-requirements.lock)，使用[安装器](MCP_PORTABLE_INSTALL.md)核对已有目录和活动版本。不要用便携核心的兼容性推断完整科学环境的兼容性。

代码阅读使用[两个 MCP](20_CODEX_SUBAGENT_OPERATING_MODEL.md)。计算调用遵循[执行范围](14_REAL_COMPUTE_AUTHORIZATION.md)。

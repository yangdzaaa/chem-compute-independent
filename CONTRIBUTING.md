# 参与 Chem Compute 开发

先读[根目录工作约定](AGENTS.md)和涉及包的 `AGENTS.md`。从[交接说明](docs/ASTRA_HANDOFF.md)了解近期变更，用[架构地图](docs/ARCHITECTURE_MAP.md)定位责任包。科学功能扩展与日常故障修复均从可复现的用户操作出发。

## 复现与修改

1. 确认仓库根目录、当前提交与 `git status --short`，保留已有修改。记录失败操作、输入、预期结果和实际回执。
2. 优先用现有测试复现，必要时补最小回归用例。核对现有实现和可复用库，保持跨包边界与科学默认值。
3. 只改任务涉及的路径。科学功能应通过现有入口验证正常输入、异常或不完整证据及下游结果。操作方式变化时更新[相应指南](docs/README.md)。

## 本机验证

使用仓库外的 Python 3.12 环境。以下以日常项目流程为例，按实际改动替换测试路径。

```bash
PY="$HOME/Python/environments/main-py312/bin/python"
CHEM_COMPUTE_TEST_PYTHON="$PY" "$PY" tools/run_focused_tests.py packages/chem_compute_core/tests/test_project_execution_flow.py
```

- PostgreSQL 集成回归使用 `~/.local/bin/chem-compute-test <测试路径>`，连接专用测试库。
- 对改动的 Python 文件运行 `"$PY" -m ruff check <文件路径>`。涉及包边界或仓库契约时运行 `"$PY" tools/verify_repo_contracts.py`，同时遵循包级验证要求。
- 仅改文档时核对本地链接、示例路径和 `git diff --check`。核对新文件时也检查暂存区差异。
- 需要真实计算时，每项操作先用匹配的 Chem Compute MCP 工具。按[日常计算流程](docs/MCP_USAGE.md)和当前授权执行，证据写入仓库外的 `CHEM_COMPUTE_EVIDENCE_ROOT`。

## 交付

审阅差异，只提交本次修改。并行任务使用独立工作区和分支，先分别验证，再在隔离工作区联合验收。按用户授权合并后，按[安装说明](docs/MCP_PORTABLE_INSTALL.md)同步交付版本并执行 `verify`。普通副本使用安装器的 `--overwrite`，manager/release 布局走对应升级流程。保留现有 MCP 配置，单独核对会话实际加载的版本。

用中文报告用户可见结果、验证范围、剩余限制和提交状态。提交说明与最终汇报保留开发记录。

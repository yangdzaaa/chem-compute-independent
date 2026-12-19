# 参与 Chem Compute 开发

[文档导航](docs/README.md) · [架构地图](docs/ARCHITECTURE_MAP.md) · [近期变更](CHANGELOG.md)

遇到使用问题，可先[提交可复现的故障或科学需求](https://github.com/yangdzaaa-afk/chem-compute-independent/issues/new/choose)。优先提供小型公开算例和预期结果，敏感问题按[安全说明](SECURITY.md)私下反馈。

开发前读[根目录工作约定](AGENTS.md)和涉及包的 `AGENTS.md`。科学功能扩展与日常故障修复均从可复现的用户操作出发。

## 复现与修改

1. 确认仓库根目录、当前提交与 `git status --short`，保留已有修改。记录失败操作、输入、预期结果和实际回执。
2. 从现有实现、测试和实际使用场景建立对照。按[科研经验调研与复用](docs/23_OPEN_SOURCE_REUSE_POLICY.md)核实方法或实践依据。明确哪项判断可能出错、哪一步成本最高、简化后仍须保留什么证据。查证入口见[外部参考](docs/19_EXTERNAL_REFERENCE_SOURCES.md)。
3. 优先复现问题，再改归属包。用同一输入验证正常、失败、证据不完整和下游使用。科学改动对照解析解、独立实现或可信样本，性能改动对照端到端开销及结果等价性。既有实现更合适时保留并补测。操作方式变化时更新[相应指南](docs/README.md)。

## MCP 与 Skill 同步验收

新增或修改 MCP 功能时，以下五项一起验收。对已有入口的修复同样适用。

1. 从用户要完成的科研操作复现问题，修改实现并覆盖正常和异常路径。优先打通现有入口。涉及调用效率时，在相同输入和可比环境下对照从工具发现到结果使用的调用次数、耗时或回包大小。复用有效结果，按需展开明细和诊断，默认保留单位、参考态、关键限制及恢复线索。
2. 从本次源码启动 MCP，通过 `chem_compute_list_servers` 和 `chem_compute_list_tools` 核对实际注册、工具发现、完整参数定义和返回行为。检查默认值、单位和限制是否与实现一致。接口未变时复验原定义，无需重复注册。
3. 直接更新 `.codex/skills/` 下负责该操作的 Skill 或其已链接参考，写清适用目标、必要输入、最小调用、结果如何交给下一步。共用操作只写一处。参数细节由实时 schema 提供，示例不限定工具选择或执行顺序。
4. 写清科学适用范围、证据与单位、可得和不可得的结论、缺证与失败的处理方式。让 Agent 在已有授权内按实际状态自主推进至结果交付。操作结果不明先对账，避免重复提交。只有确需新授权或关键判断时才询问。
5. 在现有聚焦测试中用真实 MCP 协议执行新增或改动的示例。域工具经 `chem_compute_call_tool`，直接工具按发现结果调用。断言关键返回值、科学状态和下游使用，覆盖相关失败与恢复。使用隔离样本或授权预览，真实提交和科学资格须有各自证据。仅调用内部函数、查询 schema 或模拟成功不能替代示例实跑。

可直接把示例参数写在 Skill 的 `json mcp=工具名` 围栏中，用现有 [skill_example](packages/chem_compute_core/tests/_mcp_test_helpers.py) 读入。测试显式选择允许的操作，避免从文档自动执行任意命令。参见 [VASP 域调用](packages/chem_compute_core/tests/test_mcp_lightweight_reads.py) 和 [kMC 直接调用与续算](packages/chem_compute_core/tests/test_kmc_router.py)。复用现有测试夹具提供项目路径和动态回执，不复制完整 schema 或另建任务规范。

同一工具有多个示例时，保留真实工具名，用 `json mcp=工具名 case=示例名` 区分，在测试中传入对应的 `case`。示例名只供测试定位，调用时不传给 MCP。

## 本机验证

使用仓库外的 Python 3.12 环境。以下以日常项目流程为例，按实际改动替换测试路径。

```bash
PY="$HOME/Python/environments/main-py312/bin/python"
CHEM_COMPUTE_TEST_PYTHON="$PY" "$PY" tools/run_focused_tests.py packages/chem_compute_core/tests/test_project_execution_flow.py
```

- PostgreSQL 集成回归使用 `~/.local/bin/chem-compute-test <测试路径>`，连接专用测试库。
- 本机各工作树复用 `main-py312` 的 pytest 和 pytest-xdist，无需在项目内安装副本。多文件回归可用 `~/.local/bin/chem-compute-test <测试路径> -n 4 --dist loadfile`，按本机负载调整进程数。对共享资源敏感的用例单独串行复验。
- 对改动的 Python 文件运行 `"$PY" -m ruff check <文件路径>`。涉及包边界或仓库契约时运行 `"$PY" tools/verify_repo_contracts.py`，同时遵循包级验证要求。
- 仅改文档时核对本地链接、示例路径和 `git diff --check`。改动 Skill 调用示例仍须通过 MCP 实跑。核对新文件时也检查暂存区差异。
- 需要真实计算时，每项操作先用匹配的 Chem Compute MCP 工具。按[日常计算流程](docs/MCP_USAGE.md)和当前授权执行，证据写入仓库外的 `CHEM_COMPUTE_EVIDENCE_ROOT`。

## 交付

审阅差异，只提交本次修改。并行任务使用独立工作区和分支，先分别验证，再在隔离工作区联合验收。按用户授权合并后，按[安装说明](docs/MCP_PORTABLE_INSTALL.md)同步交付版本并执行 `verify`。普通副本使用安装器的 `--overwrite`，manager/release 布局走对应升级流程。保留现有 MCP 配置，单独核对会话实际加载的版本。

用中文报告用户可见结果、验证范围、剩余限制和提交状态。影响方法或流程的选择要能从测试、方法配置、提交或交接中追溯到关键出处、适用版本和实测取舍。并行开发时由各组在原会话或提交中保留细节，主会话复核关键来源和跨模块对照，简报无需重复全文。

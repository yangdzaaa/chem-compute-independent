# chem-compute 命令行

[入口注册](../packages/chem_compute_cli/pyproject.toml)指向 [Typer 应用](../packages/chem_compute_cli/src/chem_compute_cli/main.py)。用 `chem-compute --help` 和子命令的 `--help` 核对当前安装。

## 常用操作

```bash
chem-compute version
chem-compute project tasks --request /absolute/path/request.json
chem-compute workbench status
chem-compute services --help
```

`project` 接收动作名和 UTF-8 JSON 对象文件。查询已有任务时可使用 `{"project_root":"/absolute/path/to/project","view":"summary"}`，替换为实际项目。请求体直接传项目工具参数。manager 按 `--manager-root`、`CHEM_COMPUTE_MANAGER_ROOT`、平台默认路径解析。写入须满足执行参数和项目授权。

- 任务生命周期包括 `prepare`、`submit`、`status`、`collect`、`analyze`、`tasks`、`cancel`、`reconcile`、`recover`、`adopt`。
- 其他项目动作包括 `batch`、`workflow`、`advance`、`vasp_assess`、`route`、`free_energy`。各动作参数见[日常指南](MCP_DAILY_USE.md)。
- [工作台](local-project-workbench.md)支持 `start`、`status`、`open` 和 `stop`。[服务命令](../packages/chem_compute_cli/src/chem_compute_cli/services.py)管理连接、存储、检索和迁移。

## 开发与受控流程

`run submit/observe/logs/collect/cancel` 用于开发模拟。真实计算使用项目入口。其余命令组按源码注册如下。

- `dev verify`、`validate campaign-spec`、`campaign plan`、`campaign dry-run`
- `mission create`、`decision review`、`claim review`
- `artifact inspect`、`provenance trace`、`worker inspect`、`worker execute`
- `ops projection`、`ops report`、`ops repair-admit`、`ops repair-verify`、`ops repair-reenter`

插件发现命令使用当前仓库内置注册表，不执行 runner 或远端探测：

```bash
chem-compute plugin list
chem-compute plugin list --json
chem-compute plugin inspect --plugin-id PLUGIN_ID --json
chem-compute plugin inspect --json
```

`plugin list --json` 返回 `chem_compute.cli.plugin_inventory.v1`；单插件检查返回
`chem_compute.cli.plugin_inspect.v1`。这些输出只描述内置注册、引擎 family 和本地契约
能力，资格上限为 `engineering_validation`，并固定标记不可执行、未完成科学资格；它们
不能替代 runner、授权、科学门禁或 claim release。

命令退出状态、工具返回值和计算终态分别检查。项目客户端可能返回结构化错误，不能仅凭进程退出码判断作业成功。

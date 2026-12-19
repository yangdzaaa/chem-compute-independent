# Chem Compute MCP 实现

Codex 注册一个 `chem-compute` 入口。安装与更新见[安装说明](../../docs/MCP_PORTABLE_INSTALL.md)，任务操作见[日常指南](../../docs/MCP_USAGE.md)。

## 从调用定位实现

1. [服务入口](chem_mcp_server.py)组织工具，[路由目录](mcp_router_catalog.py)提供发现和转发。领域未知时先用 `chem_compute_list_servers`，用 `chem_compute_list_tools` 查目标领域，再按工具名取完整 schema。用 `chem_compute_call_tool` 发送领域、工具名和参数。
2. 对日常计算，优先使用现有项目工具。按操作查[准备](mcp_project_preparation.py)、[提交](mcp_project_submission.py)、[观察](mcp_project_observation.py)、[收集](mcp_project_collection.py)和[分析](mcp_project_analysis.py)。引擎实现见[包职责](../../docs/04_PACKAGE_BOUNDARIES.md)。
3. [项目目录](project_layout.py)和[迁移](project_layout_migration.py)维护文件身份。任务记录与计算文件分开处理，详见[数据服务](../../docs/09_DATA_PLATFORM_CONTRACT.md)。

## 检查工具说明

### Codex 回包预算与只读引用

目录查询默认返回 16 项和下一页调用。按名称查工具默认返回输入定义，`detail=full` 可展开说明。重复读取前保留 `schema_version` 和实际定义，条件查询使用 `if_schema_version`。已记录的准备、提交、回收和恢复回执超过 6 KiB 时优先显示任务状态和后续操作。适用时可传 `receipt_detail=full` 展开至总预算。

统一入口按 MCP 握手的客户端名识别 Codex。每个 `tools/call` 的 SDK 结果按紧凑 UTF-8 JSON 限制为 24 KiB，不计 JSON-RPC 外层和宿主追加的内容。超过 1 KiB 的重复文本默认缩为指向 `structuredContent` 的摘要。VASP 远端监控原始快照超过 4 KiB 时优先显示进度与队列范围。原始监控数据、任务记录、域内计算和数值判据保持原样。需要文本的其他客户端默认沿用完整响应。可通过服务端 `CHEM_COMPUTE_RESPONSE_MODE` 选择 `auto`、`bounded` 或 `full`。请求中的 `text_mode=full` 仍受 bounded 总预算约束。

出现 `delivery.inline=false` 时，按 `delivery.next_call` 读取对应版本，绝不重做写操作。可加 `result_path` 选键和零起始数组下标，例如 `["result","progress",0]`。长值连续拼接 `result.json_chunk`，偏移按 Unicode 码点，由 `result.next_call` 提供。用 `value_sha256` 校验所选值的 UTF-8 JSON，整份结果用 `delivery.sha256`。引用和内容摘要用途不同。

大结果在当前用户及配置作用域下保存至 `CHEM_COMPUTE_EVIDENCE_ROOT/mcp-replies`，仅限私有目录和文件，按写入时间保留至多 256 份、共 128 MiB 压缩数据。无安全目录时仅进程内短暂保留。原文超过 64 MiB 时 `retrievable=false`，应查原始证据或缩小只读查询。引用失效只说明无法取回该快照。

`python tools/mcp/generate_runbook_contract_refs.py` 从源码重新生成 [VASP 和 Gaussian 工具参考](../../docs/mcp/VASP_GAUSSIAN_TOOL_CONTRACTS.md)。该文件只覆盖这两个域。核对活动安装副本时使用会话返回的 schema。

## 计算项目的统一目录

MCP 接管的本机项目使用 `00_项目概览.md`、`01_资料`、`02_模型`、`03_计算`、
`04_分析`、`05_成果`、`06_脚本`、`回收站` 和 `.chem-compute`。
资料下固定 `文献调研/方法依据/用户提供`，成果下固定 `图表/结构/报告`，
脚本下固定 `建模/数据处理/绘图`。文献 PDF 交给 Zotero，项目保存引用与链接。
项目根目录不计层级；普通运行和分析直接在第二级保存文件，所有目录（含隐藏目录）
最多三级。第三级用于模型版本、NEB 图像及实际输入依赖。路径生成时检查深度。

`chem_compute_project_prepare/submit` 可提供 `display_name`（如
`Cu111_纯Cu_四层_结构优化`）和 `remote_name`（如 `Cu111_clean_4L_relax`）。
内部 `task_id` 与显示名称分离；名称和序号写入现有任务数据库，通过并发比较更新分配，
相同任务和准备重试复用同一路径。新的续算通过 `recover` 分配 `03_计算` 下的平级目录；
`advance` 为新用途分配平级运行。来源、检查点身份和原因写入任务记录。
路径迁移保留原计算身份和历史事件，不创建第二个科学任务。

远端项目在当前绑定根目录内固定使用 `calculations`、`analyses`、`exports`。
不再添加引擎/projects/campaign/stage/run 包装层，也不自动创建七角色子目录或
`layout_policy.json`。引擎原生输入、提交脚本和输出直接放在 `calculations/<英文名_次数>`。
`remote_task_layout_profile/path_plan/path_audit/materialize_dirs` 沿用现有入口并使用此布局。

收集默认回到对应运行目录。相同文件通过远端 SHA-256 与本机读回复用；
同名不同内容报告冲突并保留原文件。中途观察使用任务临时目录并及时清理，
不能覆盖最终结论的输入。VASPKIT/GROMACS 在远端 `analyses/<分析名_版本>`
保存小型分析结果，本机对应 `04_分析/<对象_用途_版本>`，大原始文件保持远端路径。
表格交付默认 `.xlsx`，程序原生格式继续保留。

项目整理复用 `chem_compute_project_tasks`：

- 指定多个任务时传入 `task_ids`，默认按请求顺序给出简短进展，缺项单列在 `missing_task_ids`。单个 `task_id` 可取下一步调用。`view="results"` 查保存的分析，`view="full"` 配合 `fields=["context.remote_workdir"]` 可按需取原始字段。核对 `missing_fields`。重复查询传入上次 `task_version` 作为 `if_task_version`，仅 `not_modified=true` 时沿用旧页。记录未变化不表示远端作业没有进展。
- `view="layout"` 只读盘点文件数量、字节数、超深目录和未归属材料。
- `view="organize"` 默认预览。`layout_moves` 每项提供 `source`、`destination`、`reason`，
  `execute=true` 执行。路径可相对项目根目录；同名目标自动分配简短序号，不覆盖。
- `legacy_record_paths` 指定要通过现有历史导入机制保存的 JSON/JSONL。
  `reference_files` 指定当前使用、需要更新的额外清单；原文保存在数据库迁移记录。
  历史执行 JSON/JSONL 不改写。分析与可复用脚本、相对链接和当前数据库路径同步更新。
- 旧根目录台账的人工内容整合入 `00_项目概览.md`，原文移至 `01_资料/方法依据`。
  概览分列当前运行、最近结束、已验收可复用；不以最大序号判断科学有效性。
- 退出使用的本机材料指定到 `回收站/<日期_整理用途>/<材料>`。
  深层历史可指定 `archive=true` 和 `.tar.gz` 目标，逐文件与归档成员核验后再移除原位置。
  仍被当前任务或项目链接引用的材料不能进入回收站。回收站不自动清空，也不参与输入发现。
- 远端使用 `remote_layout_moves`、当前项目 lease 和绑定 `target/remote_root`。
  它检查当前身份、路径归属与自己的活动队列，在数据库记录文件哈希后再移动。
  不下载全部历史，不删除远端历史。符号链接需要先提供明确迁移关系。

迁移过程在现有 SQLite/PostgreSQL 持久存储中记录，可中断重试。
活动目录和运行中的监视器路径保持稳定，返回待迁移项；观察与诊断仍可继续。
后台监视目录和组件键保留在仓库外证据根，迁移只更新已停止监视器的当前设置，
快照、事件、投递和已处理标记保持原身份。未知材料或超深目录未解决时返回
`migration_pending`，不会宣称接管完成。此功能不会自动整理用户未明确交给 MCP 的资料。

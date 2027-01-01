# Local Research Workbench

本目录包含可独立运行的**本地项目工作台**及既有只读结果区。项目入口是
`workbench.html`，由 `chem-compute workbench start --detach`
启动的 loopback 服务提供；不必指定项目。首页汇总现有任务库中的项目和任务，
Agent 使用新项目后，工作台先加载配置并恢复未完成的本地操作，再将项目列为可用。
加载失败的项目显示为不可用。网页也可添加尚无任务的本机目录。可选
`--project` 用于向已运行的入口追加目录，不要求重启。工作台进程独立于
Codex、MCP 和浏览器，日常操作不调用模型。安装副本携带已构建资源，运行时不需要
Node/npm 或公网。

首页的长任务列表每次显示 24 张卡片。可点“再显示”继续浏览，或“跳到项目列表”
直接找项目。搜索和状态计数涵盖已读取的全部任务，不限于已显示的卡片；展开更多
不会再次查询服务。刷新和返回总览保留展开范围，改变筛选条件后从第一批开始。

使用 `workbench start --no-host-profile` 启动的隔离工作台，在同一 evidence 目录
执行 `workbench open` 重新启动时会保留禁用主机配置的设置和监控间隔。显式环境变量
仍生效。上一次使用的端口已被占用时，自动选择可用的本机端口。显式指定的端口仍按
原值绑定。通过 `chem-compute project rebuild_projection --request <JSON文件>` 可从现有
任务重建结果视图，JSON 中提供 `project_root`。结构预筛选入口为
`chem-compute project structure_screen --request <JSON文件>`，参数与对应项目 MCP 一致。
`project` 命令遇到 MCP 调用错误时保留 JSON 并以状态码 1 退出，无法解析请求文件时
返回 2。查询成功仍需检查返回的计算状态和科学资格。提交回执不明时先核对任务记录。

文件页完整使用 JupyterLab 4.5.0 standalone FileBrowser/FileEditor 组件，保留目录
导航、文本标签页、新建、上传、下载、复制/移动、重命名、删除及检查点。autosave、
kernel/session 和 Jupyter 网络服务禁用。草稿按项目保留；显式保存才写入真实项目，
带文档最初加载的 `base_sha256`，并可与磁盘并排查看。外部/Agent 修改引起冲突时
保留草稿，允许重新读取或另存；保存前 metadata GET 不会偷换文档 base。

结构页完整使用 WEAS 0.2.10 原生 UI、操作搜索、几何操作和 Undo/Redo。文件解析、
格式写回、site mapping、版本核对与回读校验由后端科学 adapter 完成。WEAS 的轻量
文件导入/导出入口禁用，项目结构只通过“打开结构/保存结构/另存为”接缝读写。
相机、颜色和周期显示不改变输入；保存后 Undo 会产生一份新草稿。参数页保留原文、
未知字段与注释，不应用未声明科学默认值。不能无损表达的来源显示具体 blocker。

**从总览定位需要复核的任务。** 搜索框可组合项目路径、引擎、状态和本地更新日期，
例如 `vasp 已完成 未收敛`。调度器的“已完成”只描述作业；“记录未收敛”筛选的是
与本次计算对应的分析记录。搜“收敛未确认”可另查证据不足的记录，不能把它们当作
明确未收敛。出现“来源不一致”时先核对收回的文件和分析版本。单作业观察若标有
“记录身份待核对”，仍可按原观察值（如“内存不足”）搜索，但不计入已确认的运行、
排队或失败状态。点击卡片看任务详情，返回总览可继续原筛选。

**从总览继续回收与分析。** “待回收”包含已有部分回执的“待补齐”任务。
“待分析”指已经回收到本项目、记录中下一步是分析的任务。两者都可结合项目路径与
引擎筛选。点任务标题核对记录，按需点“回收”或“分析”，无需重新提交。回收受阻可搜
“回收待核对”。总览不读结果文件、也不查询队列；作业显示完成不代表文件齐全或计算收敛。

**下载完整产物。** 从任务详情的“结果文件”直接下载本地回收或导入的文件，不必再找工作目录。
“查看”仍只预览文本末尾；“下载”按任务回执核对文件大小和摘要，保留原始字节，不重新回收。
已变化或受保护的文件不会下载，文件大小沿用项目下载上限（默认 16 MiB）。

**刷新暂时中断时**，对照表保留筛选、页码和勾选项，暂停显示对照数值及导出。
点击“刷新任务”后核对原任务、分析和文件版本。若已删除或更换，需重新勾选；不会自动下载。

**跨页对照同一指标。** 在项目任务中点“已回收有分析值”，勾选要对照的任务。
在“全部列”中选一个指标（例如“记录 G (Eh)”）。选项标出有值的任务数与所选总数；
上方仅列所选任务，缺测不补零。点任务号复查详情，再展开“对比筛选结果”可继续。
“导出所选指标 CSV”重新核对当前任务回执，保留原值、单位、记录口径及项目、任务、
计算与分析 ID。不会重读源文件、重算或排序。不同条件的结果不能仅凭单位相同直接比较。
切回“全部列”可导出完整表；改变筛选清空勾选。

**从超时或失败的任务接续。** 在“中断与恢复”筛选中点任务号查看已有诊断。
若已有下一轮，可在同一行直接打开，不必再创建。点“返回来源任务”回到原筛选。
“已恢复输入 · 待准备”表示仅恢复了文件；用“准备新运行”生成检查版本，
“检查已保存输入”只读。已有有效检查版本的任务可直接“预览提交”。
原提交结果不明时先“核对提交”；已绑定作业的任务应查看原运行记录。
打开记录、预览和恢复输入都不会自动提交。

**关闭后继续准备。** 在对应项目的“检查 · 提交 · 跟踪”中展开“最近准备记录”，
可查看最近更新的 12 条工作台准备回执。按输入路径和任务号选择“打开已准备任务”；
若计算或检查版本不匹配，回到列表核对。读取回执不会再次准备或提交。
新任务发出后若响应中断，工作台会用本次自动生成的请求标识查找原回执，不会重发。
若未找到回执，或手工指定过请求标识，请先刷新“最近准备记录”，避免重复创建。
准备完成不等于已提交，处理中或待核对的请求不要重复发起。

任务页可用空格组合任务、作业号、引擎、标签和异常关键词筛选。打开“对比筛选结果”查看已记录的摘要，点击任务切到详情。存在完整受力帧时，打开“轨迹回放”按段查看离子步、电子收敛、活动力、全部力和指定原子对距离。越界、投影磁矩变号及 SCF 失败可逐帧定位。仅展示当前分析版本，缺测保留为空，不据此自动更改作业。

对比表分别显示有记录的 eV 和 Eh 能量、全部最大力与活动最大力。力阈值和活动力倍数只用于对应的弛豫判据，收敛状态独立显示。筛选“采样待复核”可查看部分可用或不可用的统计与 MSD 拟合原因。

任务页使用同一项目 authority 展示输入 revision、检查/准备、operation handle、
精确作业的调度器状态、资源/时长、日志、回收、解析及历史。申请、分配、已观察用量
分开，缺失显示 `Not provided`；科学资格独立显示。尚未绑定有效检查或配置的任务
不能提交。现有配置区可选择当前项目范围、核查配置和只读连接，并通过既有范围入口
明确记录新配置；不需要 Agent 在线。服务端继续执行已接收操作，关闭页面不取消作业。

结果页在单实例 iframe 中复用本目录原 `index.html` / `app.js` 的任务/结果/结构/图表，
Plotly 与 3Dmol 均为随包本地资源。`/results/index.html?project=<id>&task=<id>&api_base=/`
明确绑定项目与任务，原只读入口与固定离线报告继续兼容。
按任务打开时，投影中的任务标识通常带引擎前缀。页面先匹配完整标识，短标识
只能匹配唯一任务。任务未到达或有多个匹配时保留选择并等待更新，可手动改选
具体任务或“全部任务”。图表缺失时保留投影提供的原因，缺测说明单独计数。
在“结果与历史”里切换任务，页头和“高级分析与出图”跟随正在查看的结果，
不会改动“检查 · 提交 · 跟踪”的操作对象。要改看列表中选定的任务，请回列表
点击该任务，再进入“结果与历史”。

从项目页进入“高级分析与出图”会带入当前项目。切换项目会在该标签页内分别保留
各自的文档草稿与读取版本。保存冲突时保留编辑内容，可改填新路径另存，或核实
磁盘版本后重新读取。重新读取前先保存需要保留的草稿。浏览器关闭后草稿不会持久化。
恢复时先读取当前文档，从文件历史中选取目标版本的 `id`，在附加选项填写
`{"revision_id":"目标版本"}`。页面自动带上同一路径的读取版本，并在恢复后核对磁盘摘要。
如出现并发写入或读取中断，保留编辑区原文，先重新读取文件，避免重复恢复。
已有 Gaussian 或 ORCA 输出可在文件列表右键选“在高级分析中读取磁盘结果”。
支持 Gaussian 格式化检查点（.fchk、.fch）及 ORCA .hess。日志的 .log 或 .out
仅用于首选读取器；如识别到另一引擎的输出标记，快捷入口会用对应读取器再读一次。
手动指定的引擎不会被替换，混合输出需先核对。
同页换读本地日志、任务分析或 JSON 后，地址栏跟随成功读取的来源。重开链接只读取该项目
当前可用的文件或任务记录（显式指定的日志段号会保留），不会重复导出。需要固定版本时请另存快照。
读取后可直接在“保存到”填写 `snapshot.json` 并执行，保存带来源的本次结果。
若原始文件或任务分析已变化，保存会停止；清空“保存到”即可重新读取。
留空“保存到”查看“科学量与张量表”，再选“导出科学数据”，填写项目内新路径
（如 `results.xlsx`、`frames.xyz` 或 `full.json`）。扩展名决定格式，无需填写附加选项；
点击生成的文件链接下载。不重新提交计算。
对已读取的分子结果，也可以在“导出科学数据”中用“导出预填”选择 Excel、JSON 或
已有的 XYZ 坐标帧。预填仅提供可修改的项目内文件名与参数，点击“执行”才写入。
多段日志按已读取的段导出；“最后记录帧”是该段最后一次记录的坐标，不代表已收敛。
“读取 CUBE 场”和“等值面”保存的是 JSON；要导出 CUBE 或网格 OBJ/PLY，
先保存为 `.json`，点“打开已保存文件”，在新标签页选择“导出科学数据”。
场数据剖面全部落在网格外时，核对坐标单位、原点和晶胞后重新采样。

开发在本目录运行 `npm ci --no-audit --no-fund`、`npm run build`、`npm test`。
`npm run test:integration` 使用真实上游组件和内存 mock 验证 adapter，不能替代后端
科学和集群验收。可选的 `tests/workbench-live.cjs` 仅在显式指定 loopback URL、
外置 evidence 和该 evidence 下的隔离测试项目时执行真实本地 UI 验收，不提交远端作业。
版本、少量 adapter 修正、构建与完整版权说明见 [THIRD_PARTY.md](./THIRD_PARTY.md)，
发布文件与 hash 以 `workbench-assets/asset-manifest.json` 为准。

### 本机隔离浏览器验收

在本目录运行。使用独立外部临时目录，设置 `CHEM_COMPUTE_FRONTEND_EVIDENCE`
为其中的绝对目录，按需用 `CHEM_COMPUTE_BROWSER` 指定 Chromium 可执行文件。
执行 `node tests/live-fixture.cjs /绝对路径/全新目录` 可生成一份合成项目。
需要多个项目时分别指定未使用的路径。除纯视觉测试外，先用
`chem-compute workbench start --detach --no-host-profile --evidence-root <隔离路径>`
启动服务，按需用 `--project` 或总览登记样例，结束后用同一 evidence 路径停止服务。
隔离进程不应继承日常任务数据库连接或已有项目配置。

| npm run 命令 | 范围与必要条件 |
| --- | --- |
| `build:structure-harness`，然后 `test:structure:visual` | 本地测试页面和合成几何。默认覆盖 100 到 100000 个原子，另设 `CHEM_COMPUTE_STRUCTURE_BONDED=1` 检查周期成键。 |
| `test:structure:live` | 同一测试页面连接本机真实结构 API，检查构建、保存、属性与场数据。 |
| `test:structure:installed` | 打开服务实际提供的页面，核对运行包哈希、文件保存、结构另存与 PNG。只有服务实际从安装目录启动时才覆盖安装版。 |
| `test:analysis:live` | 从项目页进入高级分析，另用 `CHEM_COMPUTE_OTHER_PROJECT_ROOT` 指定第二个已登记样例。检查跨项目草稿、并发保存、场外采样恢复和 PNG/PDF 下载。 |
| `test:workbench:live` | `CHEM_COMPUTE_LIVE_URL` 和 `CHEM_COMPUTE_LIVE_PROJECT_ROOT` 指定服务和全新样例。会修改 README.md 和 water.gjf，准备本机任务并检查历史文件只读。项目放在前端证据目录内，或与 `frontend-*` 证据目录同一隔离根下。 |
| `test:hub:live` | `CHEM_COMPUTE_HUB_URL` 指向空服务。使用 `$CHEM_COMPUTE_HUB_EVIDENCE/integration/evidence` 作为服务 evidence 路径，设置 `CHEM_COMPUTE_HUB_EXPECT_EMPTY=1`。默认用工作树源码和 `CHEM_COMPUTE_TEST_PYTHON` 启动两个 stdio MCP 客户端，分别进行本机任务准备。 |

结构真实 API、安装页和高级分析测试共用 `CHEM_COMPUTE_WORKBENCH_URL`、
`CHEM_COMPUTE_WORKBENCH_PROJECT` 与 `CHEM_COMPUTE_WORKBENCH_PROJECT_ROOT`，
依次填写 loopback 服务地址、`/api/projects` 中的项目 ID 与样例绝对路径。
这些测试会在样例中写入新文件，不提交计算作业。

## Legacy read-only projection entry

The existing result page remains a read-only projection. For a real read-only
projection, start the bundled loopback service from the repository root:

```bash
python tools/serve_research_workbench.py \
  --projection /path/to/project/projection.json \
  --static-root apps/research_workbench \
  --port 4173
```

Portable snapshots also include these four runtime assets and verify their
hashes before dispatch. On the target computer, use
`python -I /path/to/snapshot/launch.py --workbench --projection /path/to/project/projection.json`.
The launcher selects its bundled static directory and reuses the same ops
server; it does not register an MCP, install libraries, or start a daemon.
Project data and development tests are excluded from the static payload.

同一个工作台可在侧栏切换多个科研项目。启动时重复传入 `--projection`，
每项对应一个明确指定的项目投影，最多 32 项；不自动扫描磁盘：

```bash
python tools/serve_research_workbench.py \
  --projection /path/to/project-a/projection.json \
  --projection /path/to/project-b/projection.json \
  --static-root apps/research_workbench
```

便携快照的 `launch.py --workbench` 同样支持重复的 `--projection`。这些参数由
Codex 根据已知项目路径组织，用户无需手工生成项目编号。侧栏汇总各项目的进行中、
需关注或不可读状态；选中后任务、图、结构、来源和报告只展示该项目。切换立即清空
上个项目视图、关闭旧事件连接并作废迟到响应；不恢复上个项目的任务选择或缩放。
未选中项目的文件变化也会更新侧栏摘要。文件缺失或损坏不回退其他项目或演示数据；
切换到不可读项目为空视图，文件恢复后自动重读。当前项目断线时仍按既有规则保留
该项目的上次结果并标为过期。

服务新增只含安全摘要的 `/projects`。`/health`、`/projection.json`、`/report.html`
和 `/events` 接受同一个 `project` 查询编号；未指定时保持原默认项目，空、未知或
重复编号明确拒绝。编号由服务映射到启动配置，API 不接受任意文件路径，也不返回
投影路径。页面 URL 保留所选编号，可用于重开该服务中仍配置的项目；同一解析后
绝对路径跨重启和配置重排保持编号，搬动路径会产生新编号。
在独立在线结果页选择具体任务及历史结果后，地址保留完整任务标识（通常含引擎前缀）
和 `history=1`。刷新保留这一筛选范围，不固定某个历史快照。切换项目会清除任务
及历史筛选。项目总评请在“全部任务”的当前结果中查看；选中任务时，只显示与
该任务和版本对应的检查摘要。工作台内嵌结果页的选择不会改变提交或取消的目标。

固定离线报告仍是单个项目的快照，隐藏项目切换且不连接实时服务。多项目入口只聚合
已配置的只读展示，不负责发现项目、跨项目资源调度、持续后台计算或多用户共享服务。

真实项目连接服务后，侧栏的“保存整个项目报告”可下载当前阶段的独立 HTML。
它在内存中读取一次校验通过的投影，复用同一科研图、任务筛选和结果说明，
并内嵌 Plotly 和固定版本 3Dmol.js；离线打开不访问 CDN、集群或工作台服务，不再接收更新。
已记录的分子/周期结构可继续旋转、缩放和按任务/版本切换，原始结构、版本/hash及
开源许可均保留。交互查看需要浏览器支持 WebGL；结构显示不代表几何或科学检查合格。
在线工作台也复用随程序携带的 3Dmol.js 2.5.5，避免结构查看依赖 CDN。
无效或演示投影不导出，已有过期提示、空点和用途边界原样保留。

Codex 也可调用公开命令（输出文件的父目录须已存在）：

```bash
chem-compute ops report \
  --projection /path/to/project/projection.json \
  --static-root /path/to/program/apps/research_workbench \
  --output /path/to/reports/stage-001.html
```

输出必须是新文件；程序拒绝覆盖和软链接输出路径。报告可下载完整投影 JSON、
图形精确数据 CSV、结果记录 CSV 和带生成时间/版本/哈希的报告记录。

“结果范围”在当前与来源待核查、历史结果之间切换，网页和固定离线报告使用
同一套组件。计算身份来自已登记任务事件，不随查询的操作编号变化；新输入、
作业或明确设置产生新的身份。未知来源有明确标注，不与当前点拼线；历史曲线
按计算来源分别绘制。这个标识只表达已记录的来源版本，不证明方法适用、收敛
或输入输出一致，也不持续监测未登记的文件变化。每任务界面至多保留最近 32 条
历史检查说明；详细事件仍在原任务证据目录，表格保持现有 256 行窗口。
CSV 保留任务、序列、空值、误差、单位和来源；以公式字符开头的文本加单引号，
完整原值保留在 JSON。报告保存全部任务，页内仍可按任务筛选。

VASP、Gaussian 和 GROMACS 曲线解析现绑定实际读取的文件字节。远端解析只读取
本次收集清单内的文件，目录残留不补入；缺失、哈希/大小不符或解析期间原文件变化
会阻止本次数字进入工作台。解析器使用独立临时副本，单文件上限 128 MB；大轨迹
的收集身份可流式校验，不受此解析副本上限约束。本地显式导入保持可用，但不声称
文件由某个作业生成。已有图在新解析失败时仍保留，不能当成本次成功结果。

运行中的单个 VASP/Gaussian 作业，在 Codex 活动会话调用项目状态查询时，默认尝试
读取一次中途输出（`include_intermediate=false` 或 `include_progress=false` 可关闭）。
该路径适用于 `assist`/`reproducible`，不对未知、等待、结束状态或多个作业编号猜测归属，
也不改变 `controlled` 流程。复用已有只读收集与解析，每次独占新目录，每文件最多
8 MB、每次远程调用最多 15 秒；文件正在变化、缺失或超限时提示本次不可用，保留此前
观察供查看。任务仍由调度器状态决定，中途解析不释放资源位或推进下一计算阶段。

能量和完整结构会更新已有图、表和查看器，标为“中途观察”；同一标量图仅保留本次
快照中的点，终态分析替换临时点，文件来源不会套用到较早的点。中途能量不会自动成为
自由能台阶，也不证明优化收敛或结果适用。状态查询需要会话继续调用，此功能不启动
后台监控。MD/ML 中途结果、轨迹/密度/NEB 动画仍不在本适配范围内。

结构视图默认跟随当前查看任务的最新输出，其他任务的新快照不会抢走视图。主动从
下拉框、图点或结果行选择某次结构后，刷新保留该快照；勾选“跟随最新”即可恢复。
观察快照带独立序号及“最新”标记，切换任务或计算版本后恢复默认跟随。

图形、能量点和分析数值可含 `analysis_id`、`input_identity`、`output_identity`、
`output_origin`；文件身份仅含安全文件名、SHA-256、字节数。解析身份由计算、输出、
来源、解析契约与选项共同生成；同一次计算重复分析相同字节保持稳定。状态查询保留
绑定，新计算清空旧绑定。图下及数值表可展开查看，刷新保留同一来源的展开状态。
离线报告复用这些信息，图形 CSV 也保留对应列。旧投影默认空字段并标注来源待核查，
新字段需配套当前服务和网页。哈希一致只证明字节身份，不证明作业生成关系、输入
参数实际生效、收敛或科学资格。

这是结果审阅快照，不是原始文件备份或正式科学报告发布。它不跟随来源路径读取
原始文件，未打包完整输入/输出/日志和方法参数；已有来源引用仅作为追溯标识。
结构原文和三维查看器已打包；原始计算证据与科学资格仍需核查。

The service binds to `127.0.0.1`, validates the projection schema, serves
`/health`, `/projection.json`, `/report.html`, and `/events`, and never runs an engine or writes
authoritative task state. The page can be opened directly, but it waits for a
real projection and shows an unavailable state when none is present; it never
creates illustrative tasks, structures, values, or figures. Historical
projections may still declare `projection_state: "demo"`, which remains a
compatibility label rather than a product fallback. The page uses Plotly.js
for scientific charts and 3Dmol.js for the structure viewer; the application
code owns only the workbench state, task aggregation, and links between result
points and source structures.

The page first checks the local service and then tries an optional
`projection.json` beside `index.html` using the
`chem_compute.ops.research_workbench.v1` schema. A connected service with a
missing or invalid projection shows an unavailable state; it does not silently
replace real work with the fixture. The service sends an update event when the
projection file changes, so partial results appear without generating a new page
or chart implementation.

Gaussian molecular preparation now supplies the complete checked initial XYZ model once the prepared input is bound. Project Gaussian analysis reuses cclib's complete last observed geometry and XYZ writer; VASP analysis carries CONTCAR from the same verified output snapshot. The operation adapter accepts bounded inline `visualization_structures` (`role`, `format`, `data`, `source_name`) only with the corresponding input/output file identity. It never opens a path from presentation data. Structure IDs bind task, calculation, role, original file hash and displayed data, and result rows/free-energy points link to that exact structure. New Gaussian analysis records use parser contract `chem.compute.gaussian.text-summary.v2`.

“查看结构” switches initial and observed models without recreating the viewer. The existing task and history selectors apply to structures as well. Incomplete or unbound geometry is omitted with a notice; no atoms are silently truncated (XYZ preview limit: 10,000 atoms and 2 MB). A missing viewer or failed model leaves other figures and results usable. These are observed geometries, not scientific acceptance; remote intermediate snapshots still require an active session to collect/analyze them. Offline reports retain structure text and identities but do not bundle the 3D viewer.

The sidebar starts at “全部任务”. Selecting a task filters its figures, result
rows, and structures together. Optional `task_ids` on figures, series, points,
and structures identify ownership; a point's explicit ownership overrides its
container. Historical data without ownership remain visible under all tasks
with a notice. The operation adapter assigns stable engine/task identities and
keeps unrelated absolute-energy observations in separate figures. Ownership
alone does not establish scientific comparability or a shared reference state.

Incremental updates retain the selected task, expansion state, Plotly zoom and
legend state, and the camera for an unchanged structure. Removed tasks reset
the view to all tasks; a workspace change resets the previous selection. A
disconnected service marks retained data stale. When the bundled chart library is
unavailable, native SVG retains missing categories and breaks lines at absent
values; it does not replace Plotly's interactive controls or SVG export.

The output layer follows publication-style figure conventions: a white figure
surface, explicit axis names and units, restrained line weights, direct state
labels, a stable series legend, and SVG export. The surrounding task navigation
is intentionally lightweight so it does not visually compete with the figure.
Additional result families should add a reusable renderer against the same
projection instead of generating page code per result.

结果说明将操作进度、现有输出证据和后续检查分别显示。全部任务默认收起说明，选中
任务后展开；原始诊断、来源和记录时间仍可查看。已知 MD 统计未评估仅作信息，未知
诊断、错误和未收敛仍提示复核；Gaussian 虚频按稳定态或过渡态目的判断。该展示层
不设置收敛阈值，也不根据正常终止或调度完成自动认定科学成功。

Gaussian 日常结果说明直接读取日志中观察到的方法/基组、电荷与自旋多重度、
优化和频率标记、热化学温度/压力及八项校正/总量。多段计算保留有界的计算说明历史，
热化学量只取最新阶段、最新温压块，缺项保持空缺。能量图仍显示原始 SCF 总能量，
不会用热化学自由能自动替换；未请求频率的单点任务不因缺少热化学量而误报。
复杂计算说明无法明确识别单一方法/基组时不猜测。工作台和固定报告共用同一结果说明；
已有旧结果需要重新分析原日志后才会获得这些新字段。

新投影在分析阶段增加可选 `result_note`，任务增加 `current_run_id`，操作提示通过
`notice_task_ids` 归属任务。旧投影可读取；新字段需使用同一版本的服务和网页。
后续状态查询保留既有说明，新运行将不同来源的旧说明标为历史记录。正常事件流
重连先读取当前数据；实际读取失败保留上次真实数据、标明过期，并保留更新时间。
初次读取失败不会把内置演示当作真实历史。无数据的结构和自由能面板自动收起。

GROMACS 项目分析在回收并核实 XVG 的哈希后，复用现有时间序列组件展示。
标题、坐标和系列名读取 Grace 头；无头文件明确显示单位未标注，不猜单位或换算。
一个点即可展示，后续完整快照在同一任务、观察量和坐标单位下替换旧点；不同任务、
观察量或单位分别保留。文件不能解析时保留原文件及上次图，并在任务提示中说明曲线
未更新。普通 XY/NXY 支持最多 32 个系列，每系列最多展示 10000 个原始代表点；
大文件保留首尾和极值，并标明总点数与展示点数，不平滑。多数据集和误差列格式暂不
自动绘制。观察曲线不代表统计收敛或科学结论。

图模型的可选字段 `point_update` 默认为 `merge`，保持既有局部点追加行为；
`replace` 表示生产者提供完整曲线快照，连同删除的尾部一起替换。源 XVG 适配器使用
`replace`，前端仍只消费统一投影，不按文件路径读取计算结果。

Projection files should be produced by the project task/evidence pipeline. They
are a read-only presentation layer: `projection_state`, `stale`, `blockers`,
`warnings`, `evidence_refs`, `authoritative_refs`, `result_state`,
`qualification_ceiling`, and the derived `result_explanation`
must be shown as boundaries, not interpreted as scientific success or publication
approval.

`result_state` is a derived presentation boundary. It distinguishes running
observations, review, non-convergence, failure, cancellation, engineering-only
output, and internal review; it does not perform claim release or raise the
scientific qualification ceiling.

`result_explanation` is a versioned, read-only explanation derived from
`result_state`, `qualification_ceiling`, and `next_actions`. It is shared by the
project-local projection, browser workbench, and fixed HTML report. Older
projections without this field are upgraded in memory; the explanation never
raises the scientific qualification ceiling or performs claim release.

Its nested `qualification_basis` records the same projection's qualification
ceiling, evidence and authority references, diagnostic codes, and checks that
remain incomplete. This is an explanation of recorded facts and missing review
work; it is not a scientific evaluator, acceptance decision, or publication
approval.

VASP 项目分析新增 `analysis_kind="dos"`，只读解析收回的 `vasprun.xml`。
`dos_projection` 可选 `total`、`spd`、`element_spd`；最后一种配合 `dos_elements`
指定最多四个元素。复用已有可选建模库 pymatgen，不读取 POTCAR、不计算新能量。
坐标为 E - E_F (eV)，纵轴为 states/eV/cell（所选原子在计算晶胞内的总和）。
自旋通道保留原始数值；同一轨道同色、上下自旋实虚线区分，不镜像、不平滑、不归一化。
图示 E_F=0 参考线，保留来源及输出原始 E_F 数值；该数值沿用原文件的能量参考，
不代表真空能级对齐。各任务各自归零不等于共有绝对能量参考。
投影总和不保证等于总 DOS。多曲线图使用整行图幅；图例、悬停、缩放和 SVG 导出
沿用现有组件，CDN 不可用时仍有带有限刻度和换行图例的原生 SVG。

DOS 解析前后核实 SHA-256，文件最多 128 MB、每系列 10000 点、32 系列，
单幅最多 50000 点；超限明确提示，不暗中丢点。缺少费米能或投影、坏 XML、
非有限值和非共线/SOC 输出暂不绘制本次新图；保留原文件和上次有效图并显示诊断。
该能力是已有输出的解析展示；k 点、展宽、方法及科学资格仍需单独核查。
普通 `output` / `convergence` 分析和旧的 DOSCAR/EIGENVAL 摘要入口保持兼容。

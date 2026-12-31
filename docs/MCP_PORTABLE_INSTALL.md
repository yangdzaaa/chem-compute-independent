# MCP 跨电脑独立安装

日常运行从仓库外的发行目录加载程序。长期在同一台电脑上使用时可以共享解释器和科研资料。需要搬迁到另一台电脑时使用独立安装。

开发仓库只用于修改代码。安装目录保存程序，实际项目目录保存任务，外部证据目录保存授权和执行证据。这三个目录应分开；程序会拒绝把源码或安装目录及其子目录当作实际项目。

## 监控与原会话连接

监控直发使用发行依赖中的 `aiohttp` 访问当前用户持有的本机 Unix 套接字。默认检查
`$CODEX_HOME/app-server-control/app-server-control.sock`（未设置 `CODEX_HOME` 时使用 `~/.codex`）。
若已有持有原会话的 [Codex App Server](https://developers.openai.com/codex/app-server/)，可在启动 MCP 的环境中设置
`CHEM_COMPUTE_CODEX_APP_SERVER_SOCKET` 为该私有套接字的绝对路径。不要传网络地址，也不要为接管已打开的会话另起服务。
worker 只检查原会话及活动轮次，忙时调用 `turn/steer` 并校验轮次 ID，空闲时调用 `turn/start`。不会创建替代会话、强制恢复未加载的会话或中断其他工作。

桌面宿主未开放套接字时，绑定会话的 MCP 服务与 worker 在相同用户、临时目录和 `CHEM_COMPUTE_EVIDENCE_ROOT` 下可以通过一次性本机连接把提醒带入下一次工具回执。窗口最长 25 秒。已接入控制套接字的直发和显式排队不等待该窗口。
未能接入时按[投递与确认](MCP_USAGE.md)处理。安装不会启用桌面钩子，也不会强制重启旧进程。

## 本机托管安装

本机 macOS 使用现有共享 Python，不为每次升级创建环境。在主工作区执行以下命令，每次使用新的发行目录。

```sh
PY="$HOME/Python/environments/main-py312/bin/python"
BASE="$HOME/Chem_Compute"
R="$BASE/releases/$(git rev-parse --short=8 HEAD)"
"$PY" tools/codex_install.py install --managed --install-root "$R" &&
"$PY" tools/codex_install.py verify --install-root "$R" &&
"$PY" "$R/manage.py" activate --manager-root "$BASE/manager" --release "$R" --python "$PY" &&
"$PY" tools/codex_install.py verify --install-root "$BASE/mcp-session-safe-20261118"
```

保留已注册的入口。新会话加载当前发行，已有进程继续使用各自的版本。发行目录包含程序、工作台资源、运行参考和校验清单。清单的 `shared_skills_root` 指向主工作区的 `.codex/skills`，各版共用其下的 ChemExpert 和 VASP 资料。保持该路径稳定，切勿指向临时工作树。资料单独维护，不随程序冻结。复现检索时记录资料快照。

若激活回执同时给出 `status=ok` 和 `retirement_status=deferred`，新版已生效，旧版清理进程暂时未能启动。可正常使用新版。下次启动或对同一发行目录重新执行 `activate` 时会继续检查占用情况。若返回 `active_state_invalid_shape`，请保留原有指针与发行目录，按提示核对状态文件中的记录。

托管模式不设回滚指针。切版后 `active-release.json` 的 `retiring` 仅记录待清理的旧发行。清理进程等待运行锁和本机进程占用解除，再核对发行身份、文件清单及内容。重启后下次启动可接续。若占用无法确认、文件被改动或多出非缓存文件，保留目录供核查。需要切回某份源码时从对应提交重新安装并启用。不要对活动目录使用 `--overwrite`。

下文的独立安装和回滚操作适用于未启用 `--managed` 的独立环境。跨机副本带有技能指南，也排除个人索引、手册和原始记录，数据准备见[知识库说明](../.codex/skills/chem-knowledge/SKILL.md)。

### 独立安装的 macOS 目录示例

在本机使用默认账户目录变量 `$HOME`，建议按以下职责放置文件，所有 Chem Compute 文件均位于源码仓库之外：

| 内容 | 本机路径 | 用途 |
|---|---|---|
| `uv` 命令 | `$HOME/.local/bin/uv` | 管理 Python 版本、工作区和锁定依赖 |
| uv 管理的 Python 3.12 | `$HOME/.local/share/uv/python/` | 开发与运行环境共用的基础解释器；不在该解释器中直接安装项目依赖 |
| uv 下载缓存 | `$HOME/Library/Caches/uv/` | 可重建的下载和构建缓存 |
| 开发虚拟环境 | `$HOME/Library/Application Support/ChemCompute/environments/dev-py312/` | 安装全部 workspace 包和开发工具，服务源码开发与测试 |
| MCP 管理目录 | `$HOME/Library/Application Support/ChemCompute/manager/` | 保存当前/上一发行版本指针和管理入口 |
| MCP 程序发行副本 | `$HOME/Library/Application Support/ChemCompute/releases/<版本或提交号>/` | 保存安装器从源码生成的独立、可核验程序副本 |
| MCP 运行虚拟环境 | `$HOME/Library/Application Support/ChemCompute/environments/runtime-py312/` | 只安装运行锁文件依赖，供已安装副本启动 |
| 可选科学环境 | `$HOME/Library/Application Support/ChemCompute/environments/<能力名>-py312/` | 按需隔离结构、缺陷、声子、ML 势或渲染依赖；互斥 extras 使用不同环境 |
| 实际研究项目 | `$HOME/Documents/ChemCompute/projects/<项目名>/` | 保存用户输入、任务材料和项目输出 |
| 执行证据 | `$HOME/Documents/ChemCompute/evidence/<项目名>/` | 保存真实执行授权、运行记录和收集证据，与程序和源码分离 |

### Manager root 路径契约

`chem-compute project <action>` 按显式 `--manager-root`、环境变量
`CHEM_COMPUTE_MANAGER_ROOT`、当前平台默认路径的顺序解析 manager root。显式参数和环境变量
都支持 `~` 展开；文档及 Codex 注册建议使用绝对路径。平台默认值如下：

| 平台 | 默认 manager root |
|---|---|
| macOS | `$HOME/Library/Application Support/ChemCompute/manager/` |
| Linux | `${XDG_DATA_HOME:-$HOME/.local/share}/chem-compute/manager/` |
| Windows | `%LOCALAPPDATA%\ChemCompute\manager\`；缺少 `LOCALAPPDATA` 时使用 `%APPDATA%`，再缺少时使用 `%USERPROFILE%\AppData\Local` |

为兼容旧安装，若平台默认目录尚不存在，而 `$HOME/.local/share/chem-compute/` 中已有
`active-release.json` 或 `launch_active.py`，resolver 会继续使用该旧目录；不会自动搬迁或改写
release。若平台默认目录已经存在，即使里面尚无 active pointer，也不会静默切回旧目录。
`--manager-root` 优先级最高，可显式选择旧目录或其他位置。

基础 Python 可由开发和运行环境共用，但两套虚拟环境不要合并：开发环境依赖随源码变化，运行环境则对应一个固定程序发行副本。可选科学库按实际功能增加，不放入通用运行环境。用户数据和执行证据不放进程序安装目录、虚拟环境或开发仓库。

## 安装

### Codex 安装接口

Codex 应优先调用仓库根目录的 `tools/codex_install.py`，而不是拼接多条安装命令。该接口只管理当前 Chem Compute 项目：它检查 Python 和项目运行依赖、复制独立项目副本、验证安装清单，并以文本或 JSON 返回下一步。它不会安装 VASP、Gaussian、Slurm、MPI、GROMACS、ML 软件，不会自动安装缺失的 Python 库，也不会修改 Codex 全局配置。

先检查目标电脑：

```text
python tools/codex_install.py check --json
```

如返回 `missing_python_dependencies`，接口只提示用户安装锁定清单中的依赖；命令不会由接口自动执行。Python 库由用户按实际环境决定是否安装。

安装当前项目的独立副本：

```text
python tools/codex_install.py install \
  --install-root "/absolute/path/to/chem-mcp" \
  --json
```

安装完成后验证：

```text
python tools/codex_install.py verify \
  --install-root "/absolute/path/to/chem-mcp" \
  --json
```

三个动作都不会注册 MCP。若将来确实要让某个 Codex 客户端使用该副本，再由用户明确执行客户端自己的注册步骤；安装接口不提供隐式注册入口。

返回结果保留所调用虚拟环境的 Python 路径；Codex 可直接使用 `launch_argv`、
`verify_argv` 和依赖提示中的 `argv` 参数数组。文本命令按当前系统引用空格和特殊字符，
Windows 使用 PowerShell 字面量参数。源码目录不完整时检查不会报告就绪；验证超过
120 秒或启动失败时返回结构化诊断。已注册的 `launch.py` 可以直接链接到仓外的
`launch_active.py`。验证器识别本平台生成的 manager 启动器，核对生效发行的标识、
清单摘要、文件和导入。链式链接、循环和未知启动器返回 `installed_launcher_unsafe`。
若旧绑定缺少清单摘要，可用当前发行的 `manage.py activate` 核验并刷新 manager。
若验证期间入口或绑定变化，`manager_registered_binding_changed` 表示应核对切换结果后重试。
`check` 检查 Python 范围和依赖发行包是否存在，不能替代安装后的清单与导入验证；
它不证明所有可选科学软件或其版本已经兼容。`verify` 会分别报告源码完整性
(`source_integrity_status=not_checked`)、安装清单结构和文件哈希
(`manifest_integrity_verified`、`installed_integrity_verified`)及运行依赖导入；它不会重新比较
当前源码树，也不会执行 MCP `initialize`/`list_tools` 握手。成功的 `status=verified` 只表示
安装副本清单、文件哈希和指定运行依赖导入验证通过，`runtime_handshake_status` 仍为
`not_checked`。清单记录来源提交和 dirty 状态，但不带数字签名。

新安装在目标同级目录构建并核验文件，再发布到目标路径。普通副本的 `--overwrite`
保留现有 `mcp-config.json`。遇到未登记的用户资源时停止替换并报告相对路径，可在新的
同级目录安装后再检查旧资源。相同路径上的并发安装会返回 `install_in_progress`。
新启动器使用同级本地 SQLite 文件持有读锁，普通覆盖遇到运行中的会话会返回
`install_runtime_in_use`。等会话正常退出后重试。首次从没有会话锁的旧版升级时，
先确认旧会话已结束。需要同时保留旧、新会话时，使用下文的独立发行目录和 manager。
隐藏锁文件可留在原处，进程退出后操作系统释放锁。候选复制、空间或校验失败时可修复后重试。

若强制终止发生在普通覆盖安装的两次目录重命名之间，原路径可能缺失。
`install_recovery_required` 的 `recovery_candidates` 会列出同级备份路径。
选定已知副本后恢复原路径：

```text
python tools/codex_install.py recover --install-root "/absolute/path/to/chem-mcp" \
  --backup "/absolute/path/to/.chem-mcp.backup-selected" --json
```

恢复会核验选定副本，仅在原路径空缺时还原，不会删除其他候选。
若清单解析或完整性检查失败，回执会给出 `install_recovery_backup_integrity_failed`
及 `integrity_detail`。保留该备份供核查，修复或改选已验证候选后再恢复。
如果新路径已经发布，先验证当前副本。成功回执的 `retained_backup_paths` 会列出遗留备份，
可保留供核查。新启动器也会核对
清单和启动器的发行标识，二者不一致时返回 `manifest_launcher_release_mismatch`。
SQLite 锁用于本机文件系统，运行中的发行目录及其同级锁文件都需保留。
[SQLite 回滚日志模式锁语义](https://www.sqlite.org/lockingv3.html)

下文的环境目录是新机器布局示例。现有开发机使用已配置的 `main-py312`，无需另建同用途环境。

本机 Mac 同时可以作为开发机和程序用户机。开发工作使用源码仓库外的开发虚拟环境；日常使用按上方目录规划建立独立安装副本和运行环境。安装接口仍不会修改 Codex 全局配置；需要在 Codex 中使用时，再由用户明确完成客户端注册步骤。实际 Windows/Linux 安装应在相应目标系统上验证。

### 安装副本中的科研工作台

日常打开[可编辑的本地项目工作台](local-project-workbench.md)请使用 `python -I /absolute/install/launch.py --cli workbench open`，首次安装见[结构浏览示例](GETTING_STARTED.md)。下面的只读投影视图用于单独展示已有结果。

#### 只读投影视图

新副本包含工作台的 HTML、CSS 和 JavaScript，文件纳入同一份哈希清单；开发测试、
临时投影和真实项目结果不随程序打包。工作台复用已有只读服务，启动时明确选择项目
生成的投影文件：

```text
"/path/to/venv/bin/python" -I "/path/to/chem-mcp/launch.py" --workbench --projection "/path/to/project/projection.json" --port 4173
```

Codex 也可以取安装结果中的 `workbench_argv`，追加 `--projection` 和绝对路径后调用。
服务默认只监听 `127.0.0.1`，运行期间网页可在浏览器或应用内网页面板打开；停止该进程
即停止服务。接口不自动启动服务或打开客户端面板。已有旧副本需要生成包含此入口的
新副本，禁止直接修改旧副本绕过清单。它不会把真实结果带进安装目录。

需要 Python 3.12 或更新版本。先在源码仓库之外准备 Python 虚拟环境，使用该环境的 Python 运行安装器：

```text
python tools/mcp/install_portable_mcp.py --install-root "/absolute/path/to/chem-mcp"
python -m pip install --require-hashes -r "/absolute/path/to/chem-mcp/requirements.txt"
python "/absolute/path/to/chem-mcp/launch.py" --verify-install
```

Windows 路径可以使用 `C:/...`；macOS/Linux 使用 `/...`。目标目录必须尚不存在，不能位于源码仓库中。命令中的 `python` 应始终是同一个独立环境的解释器。安装器不复制虚拟环境、凭据、开发机配置、历史审计资料或真实项目数据，也不会修改 Codex 全局配置。缺少科学软件时，仍可启动 MCP；需要该软件的具体工具应单独配置。

安装后通过以下入口运行；源码仓库可以移动或移除：

```text
python /absolute/path/to/chem-mcp/launch.py
```

安装目录中的 `mcp-config.json` 提供 MCP 客户端连接片段。Codex 配置使用其中同样的 `command` 和 `args` 值，例如：

```toml
[mcp_servers.chem-compute]
command = "/absolute/path/to/environment/bin/python"
args = ["-I", "/absolute/path/to/chem-mcp/launch.py"]
startup_timeout_sec = 120
tool_timeout_sec = 300
```

Windows 的解释器通常位于独立环境的 `Scripts/python.exe`。客户端配置中的绝对路径是这台电脑的安装位置，不是源码内的固定默认值。换电脑应重新建立 Python 环境并安装依赖；移动安装目录后应更新客户端入口路径，不要跨系统复制虚拟环境。

安装目录包含 `install-manifest.json`，记录来源提交、工作树是否有改动、包版本、程序文件大小与 SHA-256。启动器每次启动检查文件清单。文件缺失、内容改变、未登记的 Python 模块或包目录均会拒绝启动；结构化验证结果提供 `affected_file`。工作树和安装程序均查验选中的路径，复制源中的符号链接或外部目录会被拒绝。`mcp-config.json` 是本机连接配置，移动目录后可调整它。清单验证范围是安装副本完整性，发布者身份需通过另行验证的来源确认。

核心依赖使用带版本和分发文件哈希的通用锁定清单，适用范围为 Python 3.12/3.13。当前工具注册方式使用 MCP SDK 1.x，依赖范围明确限制为 `mcp>=1.28.0,<2`；SDK 2.x 需要另行迁移，不能直接升级。开发者修改运行依赖后，应更新 `tools/mcp/portable-requirements.in`，再用 `uv pip compile ... --universal --python-version 3.12 --generate-hashes` 重新生成 `portable-requirements.lock`。安装器会检查声明依赖是否与输入清单一致。

PostgreSQL 状态存储同时需要 `psycopg` 和独立发行包 `psycopg-pool`。只安装前者时，`check` 会列出缺失的 `psycopg-pool`，安装版的 `verify` 会报告导入模块 `psycopg_pool` 缺失，并保留文件完整性检查结果。用实际绑定的 Python 和锁定依赖修复后重新验证。[Psycopg 连接池安装](https://www.psycopg.org/psycopg3/docs/basic/install.html#installing-the-connection-pool) · [psycopg-pool 3.3.4](https://pypi.org/project/psycopg-pool/3.3.4/)

随包提供 `docs/MCP_USAGE.md` 和 `skills/` 中的项目技能，其中 `vasp-calculation-brain` 是 VASP 科学规划与证据审查补充包，包含检索索引和辅助脚本。该技能中的来源资料按其 `NOTICE` 和来源许可说明保留，未完成逐来源再分发审查前仅限本项目内部使用，不得作为公开发行包发布。科学可选依赖按当前包声明导出到 `requirements-extras/`，每组都有版本和分发文件哈希锁，包含结构建模与 Materials Project 的 `mp-api` SDK、缺陷、声子、机器学习势、搜索、结构审查、Gaussian 的 cclib 解析和可视化。MP 工具使用时仍需配置 `CHEM_COMPUTE_MATERIALS_PROJECT_API_KEY`；未安装 SDK 不影响 MCP 启动，`chem_compute_mp_status` 会报告 MP 能力当前不可用。只在隔离科学环境中用 `python -m pip install --require-hashes -r <选择的文件>` 安装实际需要的集合。锁文件不代表对应平台或科学流程已经验收；互斥依赖应保留独立环境。更新包的可选依赖时也要更新 `tools/mcp/portable-extras/` 中对应的 `.in` 与 `.lock`，安装器拒绝过期声明。

### 科学库的平台兼容

结构依赖会根据平台选择 RDKit：Intel Mac 固定使用 `2025.9.3`，其他平台保留 `>=2026.3.4,<2027`。实际版本由锁定清单确定；跨版本比较构象或分子结果时保留对应软件版本，不能将安装兼容解释成科学结果一致。晶体搜索依赖同时包含 `setuptools>=75,<81`，为 PyXtal 0.6.7 提供其仍在使用的 `pkg_resources`。

Intel Mac 开发验证中的 `phonopy==2.48.0` 从官方源码分发包构建时，使用以下包级构建设置解决旧构建参数兼容及 OpenMP 工具链缺失问题：

```text
uv pip install --python /absolute/path/dev-env/bin/python phonopy==2.48.0 \
  --config-settings-package phonopy:cmake.verbose=false \
  --config-settings-package phonopy:build.verbose=true \
  --config-settings-package phonopy:cmake.define.PHONOPY_USE_OMP=OFF
```

这只是该平台和版本的已验证构建方式；其他平台按锁定清单安装，不统一关闭 OpenMP。开发验证环境安装这些库不会安装或注册 Chem Compute MCP。正式计算继续记录实际 Python、科学库和外部计算软件的版本。

独立结构渲染依赖也按平台区分：Intel Mac 使用官方提供安装包的 `ovito==3.11.3`，对应单独的兼容配置 `OVITO_INTEL_MAC_RENDER_PROFILE`；其他平台保留原有 `ovito>=3.15.5,<3.16` 范围与默认 3.15.5 渲染配置。配置结构审查时，程序通过已指定的渲染 Python 探测版本，将同一配置绑定到任务要求和实际渲染后端；未知版本会被拒绝。直接调用双渲染后端时也可以显式传入 `ovito_profile=OVITO_INTEL_MAC_RENDER_PROFILE`。兼容配置保留实际版本和独立标识，仍检查四视图、图像完整性和结构解析一致性，不自动提升正式科研资格。

当前锁定的渲染依赖要求 macOS 14 或更新版本；Linux x86_64 的已验证解析目标为 glibc 2.34 或更新版本。跨平台预解析应设置准确的系统下限：`uv` 默认按 macOS 13 解析，检查本清单时需对该命令设置 `MACOSX_DEPLOYMENT_TARGET=14.0`。完整依赖包含从源码构建的纯 Python 包，不应对整套清单强制使用 `--only-binary :all:`。这些是可选渲染环境的要求，不是主程序或远端计算软件的统一系统要求。

渲染审计保留虚拟环境中的 Python 启动路径，避免解析软链接后丢失该环境的库。不同虚拟环境即使共享同一个基础 Python，也不能相互替代。开发测试默认使用当前 Python；如渲染库位于独立环境，通过 `CHEM_COMPUTE_RENDER_PYTHON` 指定对应解释器，不再依赖 Windows 开发机的固定路径。

## 诊断、升级与回滚

### 保留 Codex 已注册的普通入口

已有 `python -I /…/旧安装/launch.py` 时，可以保留这条注册命令并切换到 manager。
准备两个尚不存在的仓外目录，分别存放 manager 和两个独立发行。执行前确认选中的是安装副本。

```text
python tools/codex_install.py migrate --install-root "/absolute/path/to/旧安装" \
  --manager-root "/absolute/path/to/manager" \
  --releases-root "/absolute/path/to/releases" --json
python tools/codex_install.py verify --install-root "/absolute/path/to/旧安装" --json
```

安装器从旧清单复制并核验回滚发行，再验证新发行。最后原子替换旧路径的 `launch.py` 为转接入口。
已在运行的进程继续从原目录加载旧模块，因而原目录及其程序文件须保留。
迁移期间刚启动的客户端若收到完整性或发行不一致错误，等迁移完成后重连。
转接前中断时原入口仍在。若发行目录中已有 `.migration-ready.json`，可以使用原命令重试。
安装器会重新核验两份发行，并确认原启动器、原清单及 manager 指针仍与准备记录一致，再发布转接入口。
若中断发生在准备记录写入前，保留回执指出的候选目录，另选两处尚不存在的仓外目录重试。
若记录已损坏或绑定已改变，先核对当前生效路径和保留的发行，再决定要继续的绑定。
转接后使用 manager 的 `activate` 和 `rollback`。普通 `--overwrite` 会拒绝 manager、转接路径及已启用过的发行目录。

`verify` 的 `binding_layout` 标明检查的是直接发行、manager 还是已注册的转接入口。
新发行的 `launcher.release_root` 给出实际核验的目录，`release_id` 和 `runtime_sha256` 可用于跟踪当前版本。
外部解释器生成的标准 `__pycache__` 若有已登记源码，安装器保留缓存。已登记的 Python 模块每次首次导入时，
启动器重新核对将要编译的源码字节。若运行期间源码发生变化，导入会报告
`installed_source_changed_since_verification` 和受影响路径。恢复已核验的发行后重新连接。
孤立字节码、链接、额外模块和同长度修改仍会被拒绝。
新版 manager 的 `.activation.lock` 可留存，切换进程退出即释放锁。如果见到旧版 `.activation-lock` 目录，
先确认旧版切换已结束，再将旧锁目录移到保留位置。

CPython 的 `-I` 会忽略 `PYTHON*` 环境变量。启动器在进程内禁止写入字节码，并对所部署
的模块从源码构造代码对象。标准非隔离子进程还会继承禁止写入的环境选项。
[CPython 3.12 命令行](https://docs.python.org/3.12/using/cmdline.html#cmdoption-I) ·
[CPython 3.12 importlib](https://docs.python.org/3.12/library/importlib.html#importlib.util.source_from_cache)

### 从独立发行目录启动

安装副本带有 `manage.py`。管理目录、每个不可变发行目录和 Python 环境都在开发仓库之外。首次启用或升级先建立新的发行目录和对应环境，再执行：

```text
python /absolute/path/release/manage.py diagnose --release /absolute/path/release --python /absolute/path/env/bin/python
python /absolute/path/release/manage.py activate --manager-root /absolute/path/manager --release /absolute/path/release --python /absolute/path/env/bin/python
```

诊断核对启动器及其发行标识，并由启动器在新进程校验完整文件清单及运行依赖。使用发行目录的实际路径。
`--python` 可填解释器路径或 PATH 中的名字。启用时记录诊断实际使用的绝对路径，保留虚拟环境的解释器入口。
如果 `dependency` 指出核心依赖缺失或导入失败，用该解释器核对锁定依赖，再执行诊断。可选科学库由实际域工具报告。
恢复命令遇到 `install_recovery_backup_integrity_failed`、`install_recovery_backup_not_a_candidate`
或 `install_recovery_root_occupied` 时，先按错误字段核对备份和原路径，不要改名或覆盖未知目录。
独立安装启用时记录当前与上一发行的路径、解释器和清单 SHA-256，并以独占锁保护原子指针切换。本机托管安装仅记录当前版本与待清理项。
较早绑定位可能缺少清单摘要。用新版 manager 重新启用并核验该发行后，后续启动会核对清单和启动器字节。
重复启用同一发行保留回滚目标。若启动报 `manager_release_manifest_mismatch`，或回滚报
`rollback_release_identity_mismatch`，用 `verify` 核对生效入口，再对照原发行的清单和回执。
可恢复与原绑定相符的发行，或将完整的可信发行安装到独立路径并启用。
下一次启动才使用新副本，已经运行的客户端继续从各自的发行目录加载。回滚会重新验证上一副本：

写入 manager 指针、迁移准备记录和转接启动器时，先同步临时文件再原子替换。支持目录同步的 POSIX
文件系统还会同步这些文件的父目录。若返回 `publication_sync_failed`，替换可能已经对新进程可见。
先核对当前入口和生效版本，再选择重试或回滚。若返回 `insufficient_storage`，先释放目标卷空间并核对
当前绑定或保留的候选目录。整个发行目录的落盘仍取决于文件系统及存储设备。进程中断回归覆盖进程和目录切换，
断电后应先用 `verify` 复查实际发行。 [Linux fsync(2)](https://man7.org/linux/man-pages/man2/fsync.2.html) · [Apple fsync(2)](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fsync.2.html)

`diagnose`、`activate`、`rollback` 的运行错误在 stdout 返回 JSON，字段包括稳定的
`status`、`error_code` 和可行动的 `repair_hint`，错误时退出码为 2 且 stderr 不输出 traceback；
成功退出码为 0。manifest schema、`source_commit`、`source_tree_dirty` 缺失或不支持会返回独立
错误码。manager diagnose 和 Codex `verify` 都不证明 MCP 握手。

```text
python /absolute/path/release/manage.py rollback --manager-root /absolute/path/manager
```

把 MCP 客户端的入口固定为 `/absolute/path/manager/launch_active.py`，保留 `-I`；后续升级只需切换管理指针。Codex 支持 `codex mcp add chem-compute --env CHEM_COMPUTE_EVIDENCE_ROOT=/absolute/path/evidence -- /absolute/path/env/bin/python -I /absolute/path/manager/launch_active.py`，配置后按客户端提示重新载入。不要把真实项目或集群设成源码中的默认值。官方说明见 [Codex MCP 配置](https://developers.openai.com/codex/mcp)。安装器本身不会修改客户端配置，注册需明确执行该步骤。

命令行的 `chem-compute project <action> --request /absolute/path/request.json [--manager-root /absolute/path/manager]` 使用同一已安装 MCP 项目入口，支持准备、提交、状态、回收、分析、列任务、取消、核查和恢复。未提供 flag 时也可用 `CHEM_COMPUTE_MANAGER_ROOT`；两者都未设置时采用上方平台默认与旧路径回退规则。便携副本也可直接运行 `python -I /absolute/path/manager/launch_active.py --cli project tasks --request /absolute/path/request.json`；JSON 中仍需明确项目范围，写入仍检查许可。`chem-compute run` 仅为开发模拟，不生成真实计算证据。

持续验证脚本 `tools/portable_install_smoke.py` 用官方 MCP Python SDK 在隔离环境启动源码、迁移后的 `launch.py` 和 manager 入口。它比较全域工具与完整定义，解析并绑定项目 Skill 的已标记 JSON。实际调用由测试中的固定清单选择，包含 MD 自由能和输运、周期构型统计、成本回执、路由纠正及 ML 目录恢复。复用令牌同一部署跨进程验证，跨部署时重新取定义。切换和回滚时分别查询旧、新进程首次加载的域，记录实际版本和安装、验证、首查、切换、回滚耗时。`verify` 的 `runtime_sha256` 前 12 位对应新进程报告的运行版本后缀，`source_commit` 记录安装时的源码提交。构造输入验证工具行为和量的单位。科学资格仍需独立证据。自动工作流配置了 macOS、Windows 和 Linux 的 Python 3.12、3.13、3.14，验收以对应 runner 的实际执行为准。 [MCP 2025-11-25 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) · [Python SDK 1.30](https://github.com/modelcontextprotocol/python-sdk/tree/v1.30.0)

分支期可运行 `test_portable_science_workflows.py::test_source_skill_templates_match_live_catalog`。
此测试启动源码 stdio，从实时工具目录取得 schema 并检查 Skill 示例绑定。
例如 `supported-intervals` 的构造矩阵沿用示例中的候选 ID，避免把区间上下文绑定到其他样本。空回归表按示例特征顺序填入带独立分组的样本，TreeSHAP 的占位样本 ID 取自同一回归表。

`test_portable_science_workflows.py` 还包含源码与隔离发行的 Optuna 检查点恢复、TreeSHAP 回执与加和检验、SISSO++ 拟合与公式重放，以及 CP2K 和 VASP 格式的 AIMD 多流恢复。Optuna 和 SHAP 运行对应的本机可选库。SISSO++ 测试需要提供 `CHEM_COMPUTE_SISSOPP_EXECUTABLE` 和独立核验的 `CHEM_COMPUTE_SISSOPP_SHA256`，使用 v1.2.6 的原生单进程后端。AIMD 用构造的引擎输出回放，核对 eV/Å 力、eV/Å³ 应力和 Å/fs 速度。样本用于验证软件结果、单位和恢复。 [Optuna Study](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html) · [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [SISSO++](https://doi.org/10.21105/joss.03960) · [CP2K MD](https://www.cp2k.org/howto:md)

### 验证运行会话并接续到活动发行

运行摘要涵盖 MCP 处理程序和各包的 Python 实现。顶层安装与版本管理脚本由发行清单单独校验。托管版会按实际位置比对 `manage.py`、`requirements.in` 和 `requirements.txt`，并在 `packaging_only` 列出该布局省略的安装材料。普通副本仍逐项对比完整目录。出现 `missing`、`unexpected` 或 `drifted` 时排查具体路径，不能只看版本号。

1. 在原会话调用 `chem_compute_list_servers`，传入 `{"compact":true}`，记录返回的 `server_version`。若有写请求正在执行，保留请求和任务标识。
2. 用同一个注册脚本和解释器检查后续进程会加载的发行。迁移后仍使用原注册的 `launch.py`。直接绑定 manager 的客户端使用 `launch_active.py`。

   ```sh
   python tools/mcp/runtime_parity.py tools/mcp /absolute/path/to/launch.py \\
     --python /absolute/path/to/env/bin/python --session-version "$SESSION_VERSION"
   ```

3. 检查 `fresh_process.probed_release` 与 `fresh_process.active_binding`。`confirmed` 表示探测到的发行目录、解释器、发行标识和已登记的清单摘要与读取的活动绑定相符。若返回 `retry_probe`，等切换完成后重查。若返回 `fresh_launch_unverified`，用 `verify` 定位生效入口或发行故障。`legacy_probe` 表示旧发行仅提供来源路径等早期探测字段。命令退出码仍按源码与新进程的一致性判定。
   报告中的 `runtime_content_sha256` 覆盖 `tools/mcp` 和各包的 Python 源码。两端均提供摘要时，`runtime_content_match` 表示摘要一致。新版发行的 `--runtime-probe` 使用与 `--verify-install` 相同的核心依赖导入检查。若 `fresh_process.error_code` 为 `runtime_dependency_missing`，查看 `missing_dependency` 与 `python`，修复该解释器环境后重试。旧发行的探测若只返回退出码，可用 `verify --install-root` 检查核心依赖。
   更新后的 manager 也会为 `--runtime-probe` 返回结构化的绑定错误。若提示 `manager_active_interpreter_unavailable`，先核对 `python`，再用可用解释器验证并启用发行。Windows 环境通常使用 `Scripts/python.exe`，Linux 和 macOS 使用 `bin/python`。从调用目录给出的相对解释器路径会在切换到发行目录前转换为绝对路径，以保留虚拟环境入口。
4. `session_version_differs` 时，通过现有注册打开一条新的 MCP 连接。对于把 stdio 子进程共享给多个聊天的宿主，使用客户端提供的重新连接或 MCP 重载功能。也可打开独立客户端进程，原连接可等在途请求完成后退出。新连接先查 `chem_compute_list_servers`，确认与 `fresh_process.server_version` 一致，再对需要的域调用 `chem_compute_list_tools`，指定 `detail="full"`，按返回的游标继续。已有请求若结果不明，先用原任务标识查询状态再决定是否重试。

stdio 连接的读写流绑定到其子进程。已经连接的会话继续使用自己的代码和 schema。`same_runtime_version` 比对的是运行内容版本。路径、解释器和清单身份见 `probed_release`。安装探测与实际 MCP 握手分别报告。 [MCP stdio 传输](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) · [MCP 连接生命周期](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)

便携烟测在源码和搬迁发行各建立一条 stdio 会话，复用实时发现的 schema 检查三条恢复路径。AIMD 监控拒绝缺失的 CP2K attempt，改用正确 attempt 后读取最新步数，生命周期仍为 `exit_unconfirmed`，数值收敛为未知。QHA 拒绝来源与体积不符的输运记录，以同一参考晶胞的 Å³ 与 GPa 结果复核已提供的 W/m/K 张量。空间 kMC 拒绝电势网格外的请求，以 300 K 的 Eyring 速率复核 MKM 映射，并显式切回支持库存反馈的内部后端。manager 回滚后用新版 schema 令牌重查并重试定位同一 AIMD attempt。

`test_portable_science_workflows.py::test_scientific_workflows_across_release_switch` 在源码、搬迁发行、启用第二发行后和回滚后各建立一条 stdio 会话。每条连接一次分组获取六项完整定义，随后复用该连接运行五条链路。旧连接的 schema 令牌仍有效，切换后的新进程使用旧令牌会重新收到完整定义。

该测试使用 `h5py` 读取构造的输运张量，校核 300 K 和 600 K 的体积、张量、W/m/K 单位及文件摘要，并验证缺温度时保留已接受的行。同位素用例从构造的 Gaussian 输出取得映射质量和双向 IRC，对照 Eyring/Wigner 公式并验证低阶边界。多目标回归用 scikit-learn 在构造的分组矩阵上实际拟合，验证错误摘要拒绝、Pareto 选择、缓存刷新和重启读回。MKM/kMC 用内置模型，AIMD 用阶段回执。测试回执按入口记录初始化、发现、执行、调用数和 JSON 字节。 [Phonopy QHA](https://phonopy.github.io/phonopy/qha.html) · [Phono3py HDF5 输出](https://phonopy.github.io/phono3py/hdf5_howto.html) · [scikit-learn 分组交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

## 项目和远程配置

这些变量在 MCP 客户端环境中设置，不需要写进源码。项目目录必须存在，证据目录必须在开发仓库和安装目录之外。

| 配置 | 含义 |
|---|---|
| `CHEM_COMPUTE_PROJECT_ROOT` | 实际项目目录；也可按调用传入 `project_root`，或在独立项目目录启动 |
| `CHEM_COMPUTE_EVIDENCE_ROOT` | 真实执行前必须显式配置的外部证据目录；目录不存在时首次记录会创建 |
| `CHEM_REMOTE_SSH_TARGET` | 本机 SSH 配置中的目标别名；没有个人集群默认值 |
| `CHEM_REMOTE_PROJECT_ROOT` | 远程允许访问的绝对项目目录；缺失时拒绝路径访问 |
| `CHEM_REMOTE_PROJECT_ROOTS` | 可选 JSON 对象，为多个 SSH target 分别配置绝对项目根；未命中时回退到 `CHEM_REMOTE_PROJECT_ROOT` |
| `CHEM_REMOTE_PROFILE_ID` | 可选远程配置名称，默认 `remote-cluster` |
| `CHEM_COMPUTE_COMMAND_SSH` | 可选本机 SSH 程序覆盖；其他命令也可用 `CHEM_COMPUTE_COMMAND_<大写名称>`，横线替换为下划线 |
| `CHEM_COMPUTE_MAIN_PYTHON` | 可选科学 Python；未设置时使用启动 MCP 的 Python |
| `CHEM_COMPUTE_RUNTIME_ROOT` | 可选额外科学环境目录；普通安装无需设置 |
| `CHEM_COMPUTE_DEFECTS_PYTHON`, `CHEM_COMPUTE_MD_POST_PYTHON`, `CHEM_COMPUTE_PYPROCAR_PYTHON` | 可选独立科学环境解释器 |
| `CHEM_MLIP_RUNTIME_ROOT`, `CHEM_MLIP_REMOTE_ROOT` | 可选远程机器学习势环境和运行目录；后者默认是前者的 `runs` 子目录 |
| `CHEM_MLIP_MATGL_LIBRARY_PATH` | 特殊 MatGL 安装需要时显式指定动态库目录 |

多集群环境可按 SSH alias 配置不同项目根，例如：

```bash
export CHEM_REMOTE_PROJECT_ROOTS='{"cluster-a":"/home/user/projects/chem-a","cluster-b":"/scratch/user/projects/chem-b"}'
```

键可用 SSH alias 或已配置的标准化 SSH 目标；标准化后重复的键、非绝对路径、路径穿越和无效 JSON 都会被拒绝。调用时显式提供 `remote_root` 可只覆盖该次请求。`remote_cluster_profile`、`remote_task_layout_profile`、`remote_task_path_plan`、`remote_vasp_progress`、`remote_vasp_monitor_snapshot` 和 `remote_tail_file` 按 target 选根，并继续拒绝目标根以外的路径。`remote_slurm_queue` 收到 `user` 时在远端运行 `squeue -u <user>`；成功的空结果会报告 `no_jobs`。

旧变量 `CHEM_REMOTE_YZW_SSH_TARGET` 的显式配置仍可读取；新变量优先。旧审计文件不再决定实际执行的程序路径。本机命令默认按当前系统 `PATH` 查找，Windows 由标准库处理可执行扩展名；可选环境使用对应系统的 `bin` 或 `Scripts` 布局。

以下为历史安装记录，当前副本需单独核验。此前验证包括 macOS 上的独立安装、移动目录后启动、清除 `CHEM_*` 和 `PYTHONPATH` 后的工具发现、安装副本模块来源检查、目录隔离和只读 SSH。Windows 路径布局有回归覆盖，尚未在真实 Windows 主机重新安装验收。没有提交科学计算、更新远程运行脚本、发布科学结果或提升能力等级。

实现依据为 Python 官方的 [命令查找](https://docs.python.org/3.12/library/shutil.html#shutil.which)、[虚拟环境布局](https://docs.python.org/3.12/library/venv.html)和[解释器信息](https://docs.python.org/3.12/library/sys.html)。

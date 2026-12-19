# 第一次使用 Chem Compute

[文档导航](README.md) · [安装与升级](MCP_PORTABLE_INSTALL.md) · [工作台手册](local-project-workbench.md)

从浏览一个结构开始。这个示例只需要本机浏览器和便携运行环境，不使用计算账号、模型权重或商业求解器。

## 1. 准备环境

已有安装的读者可直接到第 3 步。新安装请先取得仓库访问权限，进入源码根目录。以下命令使用 macOS 或 Linux 的 POSIX shell。Windows 用户可参考[跨平台安装](MCP_PORTABLE_INSTALL.md#安装)。

```sh
git clone https://github.com/yangdzaaa-afk/chem-compute-independent.git
cd chem-compute-independent
```

推荐 Python 3.12。已有匹配的科学环境可直接使用。需要从空环境安装时，在仓库外执行以下环境配置，之后仍从源码根目录运行安装器。

```sh
python3.12 -m venv "$HOME/ChemCompute/venv"
. "$HOME/ChemCompute/venv/bin/activate"
python -m pip install --require-hashes -r tools/mcp/portable-requirements.lock
```

便携核心与完整开发环境的依赖范围不同。声子、机器学习势等功能另需[对应的软件或模型](ENGINES.md)。安装器不改客户端注册或集群软件。

## 2. 安装并启动

以下示例使用一个新目录。如果已有 manager 管理的发行版，请使用[版本切换与回滚](MCP_PORTABLE_INSTALL.md#诊断升级与回滚)。检查命令提示缺少运行依赖时，先确认正在使用上一步的 Python。

```sh
RT="$HOME/ChemCompute/runtime"
python tools/codex_install.py check
python tools/codex_install.py install --install-root "$RT"
python tools/codex_install.py verify --install-root "$RT"
export CHEM_COMPUTE_EVIDENCE_ROOT="$HOME/ChemCompute/evidence"
python -I "$RT/launch.py" --cli workbench open
```

`verify` 成功表示安装清单、文件和运行依赖通过检查。工作台在本机回环地址打开，后续可以直接使用同一解释器和 `launch.py`。已有 CLI 的用户可运行 `chem-compute workbench open`。

## 3. 打开第一份结构

从源码目录复制示例到一个新的研究目录。也可直接下载 [MoS2.xyz](assets/MoS2.xyz)。项目文件、安装副本和执行记录分开保存，编辑操作会写入真实文件。

```sh
DEMO=$(mktemp -d "$HOME/ChemCompute/demo.XXXXXX")
cp docs/assets/MoS2.xyz "$DEMO/"
echo "$DEMO"
```

在工作台添加输出的目录，打开 `MoS2.xyz`，旋转结构并测量一对近邻 Mo 与 S 的距离。图例应显示 **30 个 Mo 和 60 个 S**，近邻距离约 **2.40 Å**。XYZ 只提供坐标，未定义周期晶胞、真空层或边界条件。用于周期计算前需另行建模。

[![三维工作台中的 MoS₂ 片层](assets/workbench.png)](assets/workbench.png)

关闭浏览器后本地服务仍可用。查看地址或停止自己启动的实例见[启动与停止](local-project-workbench.md#启动与停止)。

## 4. 选择下一步

- **浏览或分析已有结果**　从[科研工作流](WORKFLOWS.md)选择输入和分析方法。
- **编写脚本**　使用[项目 CLI](13_CLI_CONTRACT.md)。`chem-compute run` 是开发模拟入口。实际项目操作使用 `chem-compute project` 和已配置的 manager。
- **让 Agent 接手**　用[安装指南](MCP_PORTABLE_INSTALL.md#codex-安装接口)中的启动参数注册一个 `chem-compute` MCP 服务，再按[工具发现](MCP_USAGE.md#工具发现与结果分析)确认可用范围。
- **连接集群**　先做[站点与项目配置](MCP_PORTABLE_INSTALL.md#项目和远程配置)。如已有作业，先核对工作目录和调度编号，避免重复提交。

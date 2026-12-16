# Codex 项目维护交接

2026-12-15 由 Codex 接续整理，供 Astra 开始下一轮维护时查阅。接手时的源码基线为 `4739ae73`（2026-12-09）。后续从 `git log --oneline 4739ae73..HEAD` 查看增量，先用 `git status --short` 识别本地改动。

本页记录历史交接。新增能力、日常修复和优化均以当前用户要求和[项目约定](../AGENTS.md)为准。旧计划中的任务号、完成标记和历史集群授权不能单独决定下一项工作。

## 最近交付与复查入口

以下按提交记录整理。测试链接用于定位回归用例，本页不记录本轮运行结果。

- **统一 MCP 入口**（`019b16c3`、`1e1acd76`）。先发现工具，再获取所选工具的 schema。遇到工具缺失或参数不符，先核对客户端绑定的版本，再查[路由测试](../packages/chem_compute_core/tests/test_project_mcp_router.py)和[安装接口测试](../packages/chem_compute_core/tests/test_codex_install_interface.py)。
- **复用已核验的收集结果**（`bd7f8ab3`）。遇到重复下载、分析丢失来源或阶段推进失败，先核对原任务、输入目录和收集清单，参见 [VASP 项目流程](usage/VASP_PROJECT_WORKFLOW.md)与[日常流程测试](../packages/chem_compute_core/tests/test_project_execution_flow.py)。
- **Gaussian / ORCA 高级分析**（`4739ae73`）。按[操作说明](advanced-molecular-analysis.md)核对源文件、单位、帧和导出结果，参见[分子分析测试](../packages/chem_compute_core/tests/test_molecular_analysis.py)和[科学绘图测试](../packages/chem_compute_core/tests/test_scientific_plot.py)。

## 尚待核实的实机结果

[Windows 交接记录](advanced-analysis-windows-handoff.md)注明 Multiwfn 仅用协议替身测试，原生数值、ORCA `gbw → Molden`、Gaussian `chk → fchk` 转换仍待实机验证。若下一项工作涉及这些路径，先核对目标机版本和真实样本。单独记录程序执行、文件转换与数值对照结果。

## 接手开发时

1. 明确科研目标或复现具体故障，按[科研经验调研与复用](23_OPEN_SOURCE_REUSE_POLICY.md)核对现有行为和实践依据。若涉及已有作业，先按项目与任务 ID 核对状态，尤其注意提交结果不明确的情况。
2. 用[架构地图](ARCHITECTURE_MAP.md)选定责任包。先复现，再做最小修改。按[贡献指南](../CONTRIBUTING.md)验证和同步安装。
3. 用原操作复查用户可见结果。报告修复前后差异、实际运行的检查、未验证范围与提交号。真实计算另按[工作约定](../AGENTS.md)区分执行、回收、解析和科学资格。

# 科研计算工作流

[文档导航](README.md) · [计算引擎](ENGINES.md) · [任务操作](MCP_USAGE.md)

![准备输入、执行、检查并分析。检查发现问题时，修改输入再运行。](assets/workflow.svg)

有现成输出时，可以直接从检查和分析开始。需要补算时先找出缺失的结构、采样窗口或计算阶段，保留已经可用的结果。

## 表面吸附与电子结构

1. 在[结构工作台](weas-structure-workbench.md)查看晶胞、吸附位点和固定层。用[项目流程](usage/VASP_PROJECT_WORKFLOW.md)准备结构、参数和 k 点，核对元素顺序与赝势。
2. 提交后[查看进度](MCP_USAGE.md#中途查看与保存结果)。几何优化先看最后完整离子步可动原子的最大力及趋势。负 `EDIFFG` 使用力判据，正值使用能量变化判据，另查电子收敛。
3. 用确认过的几何做静态分析。比较不同材料的 PDOS 时统一投影、能窗和能量零点。缺少分波投影时仍可画总 DOS，无法据此还原位点 d 带中心。

## 分子构象与光谱

先[准备分子](MCP_USAGE.md#分子初始结构)，保留电荷、自旋多重度和原子顺序。按适用元素选择构象搜索和预筛方法，随后准备 [Gaussian](MCP_USAGE.md#从分子直接准备-gaussian-输入) 或 [ORCA](MCP_USAGE.md#orca) 输入。比较自由能时核对温度、标准态与溶剂模型。检查虚频对应的振动方向和 IRC 端点后，再判断路径归属。

### 本地构象搜索与势函数

本机已安装模型通过 `~/.config/chem-compute/local-models.json` 登记。可用 `CHEM_LOCAL_MODELS_CONFIG` 指定其他配置，安装目录的 `config/local-models.json` 优先于用户默认路径。配置的 `handoff_path` 指向安装事实 JSON，`models` 保存原有模型的本地路径、哈希和环境映射，`config_sha256` 保存 AIMNet2 配置哈希。`chem_compute_ml.local_catalog.configuration_from_handoff` 可从交接清单生成此配置。权重和环境保留在原位置，安装器不复制模型或改动 Codex 配置。

通过 `chem_compute_call_tool(server="mlip", tool="mlip_runtime_profile", arguments={"execution_site":"local"})` 查看本机目录，不加载模型。`mlip_score_structure`、`mlip_relax_short` 和 `mlip_select_model_weight` 同样支持 `execution_site="local"`。省略时保留原有远端语义。评分和短优化接受项目内的绝对 `structure` 路径，分子显式给出 `charge`、`multiplicity`。`weight_ref` 绑定精确权重，MACE 的 `head` 仅允许本地 checkpoint 实际包含的头。`all_frames=true` 对同组成构象逐帧评分，复用一次模型加载，返回相对能量和从零开始的帧排序。调用默认预览，`dry_run=false` 执行，真实执行须设置仓库外的 `CHEM_COMPUTE_EVIDENCE_ROOT`。

本机自动分流使用 `chem.local-model-routing.v1`，普通分子选择 AIMNet2，开壳层选择 NSE，超出元素覆盖转到 OrbMol。Pd 模型需要 `solvent_reference="cpcm_thf"`，RXN 仅接受中性 H/C/N/O。材料按 `reference_level="pbe"|"r2scan"` 选择 MATPES，相应表面/界面候选可用 `purpose="surface"|"interface"` 选择 PET-MAD。计算设备与权重支持取决于运行环境，按回执核对实际设备。

日常项目入口也可调用本机评分，`chem_compute_project_submit` 保留必填的 `task_id` 和项目路径，使用 `engine="ml"`、`backend="local"`，在 `parameters` 中传入 `structure`、可选 `weight_ref`、电荷和自旋。`operation="relax_short"` 另需新的 `output` 路径。`execute=true` 执行，短优化最多 50 步并返回是否收敛。现有 `chem_compute_project_structure_screen` 的 `local_mlip` 增加 Orb、UPET 及 MACE `variant="mp"`、`head`、`dtype`。原有未指定参数的默认值保留。

`gaussian_prepare_conformers`（`server="gaussian"`）使用已安装 xTB/CREST，在项目下新的 `workdir` 中执行有界优化/构象搜索。必须给出 `structure`、`project_root`、`workdir`、`charge`、`multiplicity`。默认预览，`dry_run=false` 执行。输出 `candidates.extxyz` 可直接交给本机 `mlip_score_structure(all_frames=true)` 重排。可选 `gaussian_route` 导出候选 `.gjf`。保存各阶段命令、退出码、收敛/正常终止检查和日志哈希。这些结果用于构象准备和预筛。

光谱、轨道、振动和电子密度的输入格式、单位及 Multiwfn 配置见[分子分析](advanced-molecular-analysis.md)。

## 轨迹、自由能与反应速率

- 对[已准备的 MD 输入](MCP_USAGE.md#从科研问题推进已准备的-md-输入)，先核对力场、拓扑、时间步长和边界条件。拼接时检查重叠帧，按[采样诊断](MCP_USAGE.md#能量时间序列的采样诊断)选取平衡区间。
- 解释扩散时检查坐标解包、漂移和拟合区间。用 TI、BAR 或 MBAR 分析自由能时，核对状态顺序、能量单位、独立样本及相邻窗口重叠。单个窗口只能说明该窗口的观测。
- 将界面浓度用于[动力学](../.codex/skills/chem-reaction-kinetics/SKILL.md)时，说明浓度到活度的假设、标准态、位点定义和速率单位。比较 MKM 与空间 kMC 的差异前，核对边界供给和时间窗口。

## 结构筛选与机器学习

用同一批候选比较初始受力、短优化后的几何和模型间分歧。保留有争议的候选用于独立计算。合并电子描述符与标签时按样本身份、来源和能量参考匹配，按母结构或材料留组，避免近重复构型跨训练集与测试集。下一步可[检查模型和筛选配置](../.codex/skills/chem-ml-real-compute-runbook/SKILL.md)。

## 作业中断时

先[找回原任务](MCP_USAGE.md#找回中止和恢复任务)，区分排队、提交回执丢失、进程退出、传输未完成和数值未收敛。提交状态不明时先查调度器和原目录。已有完整输出可直接分析，缺文件优先补回收，需要调整输入时用新任务保留原计算。

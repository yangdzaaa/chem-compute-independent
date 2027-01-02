---
name: chem-reaction-kinetics
description: Design and execute reaction-kinetics models through Chem Compute, distinguishing spatial kMC, microkinetic ODEs and scientific rate/coverage evidence. Cantera 均相气体反应生成与消耗、项目内表面机理 YAML、不同温度下的净生成速率、基元反应速率、稳态覆盖度、选择性及空间采样。电解产物分电流、法拉第效率与电流密度比较。仅比较吸附能不建动力学网络。
---

# Reaction kinetics: MKM and kMC

## 按问题选读

只比较吸附自由能或限制电位时转[电催化](../chem-electrocatalysis/SKILL.md)。需要从势垒、速率或实验时间序列推断动力学时，先核对文末的守恒、参照和统计条件，再从[工作流](references/workflows.md)按以下标题选读，不必通读。

- 单步净生成转负但总量仍增加？先核边界。封闭单池用 `closed_flux.py --window-s` 分清物种总通量和覆盖度差；固定进料表面改查 `cantera-history-window`。封闭网络中产物何时开始净消耗：用[已存瞬态记录](references/workflows.md#closed-flux)查变号区间并导出散点图，不插值。
- 已有分段图，要确认是否仍代表当前数据：查[两表与图档复核](references/workflows.md#verify-sample-plot)，用 `--plot` 从图档还原带摘要的原核算请求。
- FE 降低但净生成速率不变，或电位、面积改变后需比较分电流和电流密度：查[工作流](references/workflows.md#batch-current)。已有两份批次回执或两组气液回执用 `--currents`，不必重做积分。
- 液相取样、补液后的浓度与电流记录转法拉第效率：查[工作流](references/workflows.md#flow-basis)的 `liquid_inventory`，无需转录净量。
- 已有反应器进出口流量、想核对论文选择性：查[流量与分母](references/workflows.md#flow-basis)。实测流量不是 Cantera 的界面速率。
- 已有机理和成组能量，比较中间体稳定化与过渡态势垒变化对分流的影响：查[工作流](references/workflows.md)的 `cantera-compare-conditions`，沿用 `handoff.cantera_compare`。
- 均相气体混合，在不同温度下哪些反应生成或消耗目标物种：查[均相进料](references/workflows.md#cantera-gas)的 `cantera-gas`。先核实气相机理、压力、组成和温度，别把初态当稳态。
- 已有 Cantera 温扫回执，问升温后进料消耗是否加快：在[工作流](references/workflows.md)查 `cantera-rate-plot`，再用同一份回执查 `cantera-reaction-flux`。项目 JSON 可直接用 `prediction.archive.path`，后续传回完整 `prediction_archive` 固定文件与项目。净消耗是负的净生成速率取反；通量分项不能代替扰动灵敏度。
- 已有表面反应机理文件，比较不同温度下的产物速率：查 `cantera-project-surface`（项目 YAML）。用 `cantera_surface`，不要把文件路径填进结构化网络用的 `cantera_mapped`。
- 反应证据、项目谱系与成本：`Check reaction evidence`、`Inspect the cost`、`Closed single-site`。
- 晶格事件、空间关联、续算：`Run and resume spatial kMC`。
- 吸附自由能接入覆盖度网格：`Candidate-specific CHE`。
- 电位扫描、产物选择性、实验拟合与复用：`Fit and replay kinetic conditions`，再按小标题选段。
- 过渡态、表观反应级数、活化能与其他后端：`Method references and other interfaces`。

只找一次调用时，在当前绑定的 [知识检索](../chem-knowledge/SKILL.md) 目录运行
`python3 -B guide.py --skill chem-reaction-kinetics --examples "复用已保存的动力学覆盖度扫描" --limit 1 --json`，
再用 `--example <id> --json` 读取单条。示例是合成数据，不代表项目证据。实际调用遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)，复核实时参数与内部结果状态。

## Searchable method references

- Use the lattice and MKM rate entries when mapping calculated energies to kinetic inputs. [Local kMC detailed balance](references/kmc-local-detailed-balance.md) · [DFT energies and MKM rate constants](references/mkm-dft-to-rate.md)
- Use the sampling entry when choosing observation windows or interpreting event counts. [kMC observation and independent replicas](references/kmc-observation-and-replicas.md)

Use `services_search_import` with `format=scientific_guides` and `source=reaction-kinetics` to index these cards. Query the returned index ID and verify source hashes.

The cards use Chinese prose and Chinese/English search terms. For repeated lookups, reuse the companion VASP Brain SQLite FTS5 scripts. Run the example from the project Skill directory (`.codex/skills`) or from the installed directory containing both Skill folders. Set `/path/to/kinetics.sqlite3` to a writable file in a user-owned directory outside the source tree.

```sh
python vasp-calculation-brain/scripts/build_index.py --input-root chem-reaction-kinetics/references --output /path/to/kinetics.sqlite3
python vasp-calculation-brain/scripts/query_index.py --db /path/to/kinetics.sqlite3 --query "局域 势垒" --workflow lattice_kmc --version chem.compute.lattice-kmc-input.v1 --json
python vasp-calculation-brain/scripts/query_index.py --db /path/to/kinetics.sqlite3 --query "transition state standard state" --workflow mkm --version chem.compute.microkinetics-input.v1 --json
```

Rebuild the small index when updating the cards. The results contain source URLs, card hashes, applicability and the exact input-contract version. Read the linked card in full and check its conditions against the actual network and rate sources.

If a backend is missing, state the precise unimplemented execution stage and continue independent preparation or analysis. Never present this scientific coverage guide as proof that every target engine or kinetics method is already implemented.

## Local scientific references

先按问题查[判断与复算](references/decisions.md)。KIN01–08 建立能垒与速率式，KIN09–16 求稳态、验守恒和辨识参数，KIN17–24 核对晶格事件、相互作用与 kMC 统计。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

先用[知识检索](../chem-knowledge/SKILL.md)核对 `review:R04`、`review:R05`、`review:R22` 与 `paper:K01`。查当前项目可用求解器和输入契约。明确模型假设与已经实际完成的计算。

1. 列出物种、空位、独立位点池、占位数、基元步骤和正逆方向。检查元素、电荷、位点和速率单位。电子或质子储库只计一次。记录活度、标准态、电位标尺、温度和初始覆盖度。
2. 速率由势垒推导时，追溯过渡态和两侧自由能的参照及校正。核对正逆速率之比和闭合回路。热力学平衡检查详细平衡，受驱稳态检查净流和残差。
3. 平均场模型检查覆盖度、独立守恒量、初态与积分窗口敏感性。空间 kMC 记录晶格邻接、事件条件、周期连接、随机种子、独立副本、平衡期、观察时间、尺寸效应和吸收态。
4. 报告通量、TOF 分母、选择性定义和不确定度。速率控制度说明固定变量、成对扰动和步长检验。Tafel 斜率附电位窗口和拟合误差。没有动力学证据时保留竞争解释。

---
name: chem-electrocatalysis
description: Use for electrocatalysis, electrode potentials, adsorption energies, CHE, CO2RR, NO3RR, HER/OER/ORR, activity or selectivity comparisons in Chem Compute. 吸附自由能、电极电势、限制电位与实验对照。只算热力学不能推出速率。
---

# 电催化证据核对

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-electrocatalysis`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

先按问题查[判断与复算](references/decisions.md)。EC01–09 选参照、计量与自由能模型，EC10–16 核对电位、传质和选择性，EC17–22 处理归一化、机理及稳定性。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

1. 经[知识检索](../chem-knowledge/SKILL.md)找同体系、同晶面、同覆盖度的资料。用 `kind=reaction` 和 `related` 查反应及其结构。先确认电解质、pH、温度、电位标尺、参考电极、表面组成和溶剂模型。支持不足的条件写为未知。
2. 从反应式重建计量。ΔE 按产物总能减反应物总能计算。逐一检查原子差、电荷、空位、模型中的实际吸附物数及各能量的计算设置。对多吸附物晶胞核实按整个晶胞、每个吸附物或逐步加料报告。读 `review:R01` 和 `review:R02`。
3. 按 `review:R19`、`review:R20` 区分热力学电位修正和显式控势。说明质子和电子计数、零点能、熵和溶剂项的来源，逐项避免重复。NEB 图像最大值只提供离散路径信息。活化能、反应自由能和限制电位需要各自证据。
4. 查 `review:R03`、`review:R06`、`review:R24`。实验比较注明电流符号、面积或位点归一、电阻补偿、传质、产物定量窗口、对照与重复。电荷不闭合时报告缺口。用 `kind=curve` 检查原始列名和重复标签。
5. 交付包含来源的条件对照表、能量拆分和不可比项。动力学推论转至[反应动力学](../chem-reaction-kinetics/SKILL.md)。

## 在同一裸载体上比较单原子与团簇

按 n M/S → Mₙ/S + (n−1) S 计算聚集能，取团簇形成能减 n 倍单原子形成能。每个金属各用一个单原子和一个按原子计的参照。先核对裸板、超胞、缺陷、约束与计算设置，见 [EC01–EC03](references/decisions.md)。下面是两个 Ni 在 MgO 上的合成算例。

```json mcp=chem_compute_project_free_energy case=supported-aggregation
{
  "method_profile":"fixture", "temperature_k":300,
  "site_comparison":{"support_id":"surface","support_formula":"MgO","monomers":{"Ni":"single"},"energy_kind":"gibbs"},
  "reference_stoichiometry":{"single":{"bulk-Ni":-1},"pair":{"bulk-Ni":-2}},
  "states":[
    {"state_id":"single","support_id":"surface","support_formula":"Mg2O2","net_formula":"Ni",
     "reference_formulas":{"bulk-Ni":"Ni"},"reference_state":"bulk-Ni","energy_kind":"gibbs",
     "method_profile":"fixture","temperature_k":300,"unit":"eV",
     "delta_static_ev":-4.5,"delta_frequency_ev":0.03,"delta_reference_ev":4.0,"evidence":["synthetic single"]},
    {"state_id":"pair","support_id":"surface","support_formula":"OMg","net_formula":"Ni2",
     "reference_formulas":{"bulk-Ni":"Ni"},"reference_state":"bulk-Ni","energy_kind":"gibbs",
     "method_profile":"fixture","temperature_k":300,"unit":"eV",
     "delta_static_ev":-9.3,"delta_frequency_ev":0.10,"delta_reference_ev":8.0,"evidence":["synthetic pair"]}
  ]
}
```

读 `site_comparison.rows`，两项形成自由能应为 −0.47、−1.20 eV，聚集自由能为 −0.26 eV，每个 Ni 为 −0.13 eV。由此不能判断迁移速率或主反应路径。

载体式按元素比例核对，允许正整数下标及不带括号的小数占位。相同比例不能证明超胞相同。可在状态给 `support_formula`，或在 `static_sources.support` 给 `formula`。缺两者时核对 `site_comparison.evidence.formula_unconfirmed_states`，数值以声明的共同载体为前提。原始输出缺失时 `common_support_frame` 为 null。将第二项载体改成 `MgO2` 应阻断，核对真实基底后恢复原例重试。

在状态和比较层使用 `electronic` 或 `gibbs`，原始电子能类型写在各静态来源内。电子能比较需明确给零振动项。Gibbs 计算允许有依据的零修正，见 `zero_frequency_correction_states`，模型不会据此确认做过振动计算。缺修正或末态物种改变时，先单独读取已收敛的电子能，再依据实际物种补齐所需项。

## 过氧化氢的原子映射和氢归属

下面用合成数据检查完整 H₂O₂。两个端点的 `atomic_numbers` 按相同顺序列出整张分子图，`bonds` 用从 0 开始的索引。若轨迹只记录吸附物的全体系索引，应提供对应的完整原子顺序，不能直接套用局部编号。按原始帧核对原子映射和周期边界后，再比较连接图。

```json mcp=chem_compute_project_free_energy case=mapped-peroxide
{
  "method_profile":"synthetic", "temperature_k":298,
  "reference_stoichiometry":{"peroxide":{"H2":-1,"O2":-1}},
  "states":[{"state_id":"peroxide","method_profile":"synthetic","temperature_k":298,
    "net_formula":"H2O2","charge":0,"unit":"eV","delta_static_ev":-1,
    "delta_frequency_ev":0.125,"delta_reference_ev":0,"evidence":["synthetic graph"],
    "trajectory":{"identity":"graph_preserved","retain_original_label":true,
      "initial":{"atomic_numbers":[8,8,1,1],"bonds":[[0,1],[0,2],[1,3]]},
      "final":{"atomic_numbers":[8,8,1,1],"bonds":[[0,1],[0,2],[1,3]]}}}]
}
```

预期合计 −0.875 eV。删掉末态 O–O 键得到两个片段，改为 `[[1,2],[1,3]]` 时可识别水分子片段，两种情况分别返回 `target_dissociated` 和 `target_water_formed`。保留原始完整态与重排后的观测量，重排态单独命名并重新核对物种。换锚和位点迁移可保持内部连接，若声明了特定位点，还要核对末态 `site`。接触丢失不能单独证明解离。用独立 DFT 终态验证模型的结构判定。

## 混合候选批次与氢吸附参考 · 用已算结果求吸附自由能，先核对裸面与参照态

先写出吸附反应，核对裸表面、吸附物及参照的计量和热修正。下例的半个氢分子只适用于这里的氢吸附反应。换吸附物时按实际反应重选参照，参照不明时先补齐，不直接套用算例。

单独复核已收敛且带有 `dissociated=true` 的 `total_energy` 时，`periodic_review` 可返回电子能并标注 `original_species_metric_eligible=false`。下例中将 H₂ 静态参照单独按此条件送审，保留该数值和来源后原样回填，应阻断 H₂ 参照的使用。换回已核对的完整分子参照才能继续。SCF 失败或缺少输出时没有可回填的电子能。

同一批次先保留每个候选的原始能量、结构身份和日志。用 `chem_compute_campaign_plan_followups` 的 `task_family=bridge_batch` 提交独立的 `periodic_review` 条目，给每条记录唯一的 `task_id`。单个电子总能条目的 `handoff` 可用下例 `static_sources.references.H2` 的格式。总能以 `total_energy` 记录，保留原始能量类型。SCF 失败标 `electronic_converged=false`，解离标 `dissociated=true`，输出缺失标 `missing_output=true`。按条检查 `rows` 和 `details`，只允许通过的候选沿原物种路径继续。解离结构另以实际产物重新定名。不要用既有电子能填补缺失的热修正。

以下数值、方法名、来源哈希和表面结构均为教学夹具。把同一方法和能量基准下的 H* 体系、裸表面和气相参考逐项代入，ΔE = E(H*) − E(*) − ½E(H₂)。`artifact_sha256` 对应原始输出，轨迹多帧时连同 `frame_id` 一起放进 `evidence`。实际应用应单独核实构型、覆盖度、同一计算设置及振动和参考修正。这里只示范固定温度和电位参考点。

```json mcp=chem_compute_project_free_energy case=adsorption-backfill
{
  "method_profile": "test",
  "temperature_k": 300,
  "reference_stoichiometry": {"H*":{"H2":-0.5}},
  "states": [
    {
      "state_id": "H*",
      "unit": "eV",
      "temperature_k": 300,
      "method_profile": "test",
      "delta_static_ev": -0.05,
      "delta_frequency_ev": 0.03,
      "delta_reference_ev": 0.01,
      "net_formula": "H",
      "evidence": [
        "6d6eb2face2145538f3c77c48ba2a77c096745fa86c88e1059a957b32c1c867a",
        "5933e4b5b39bd85a2a458c9908e756662a5a15bae34979bdf7212efdfd5e20cf",
        "ae1a64d34d1c58553d436923cc6eb2386a63892c0bdd3f1a924eb7f7a30ae975",
        "synthetic frequency shift",
        "synthetic reference shift"
      ],
      "system_ref": "fixture-h",
      "charge": 0,
      "sites": {"M":1},
      "imaginary_modes": 0,
      "reference_state": "CHE",
      "trajectory": {"identity":"graph_preserved","retain_original_label":true,"initial":{"bonds":[]},"final":{"bonds":[]}},
      "static_sources": {
        "adsorbed": {
          "energy_kind": "total_energy",
          "energy_ev": -115.91,
          "energy_unit": "eV",
          "artifact_sha256": "6d6eb2face2145538f3c77c48ba2a77c096745fa86c88e1059a957b32c1c867a",
          "electronic_converged": true,
          "method_profile": "test",
          "energy_reference": "test",
          "system_ref": "fixture-h",
          "state_id": "H*"
        },
        "support": {
          "energy_kind": "total_energy",
          "energy_ev": -100,
          "energy_unit": "eV",
          "artifact_sha256": "5933e4b5b39bd85a2a458c9908e756662a5a15bae34979bdf7212efdfd5e20cf",
          "electronic_converged": true,
          "method_profile": "test",
          "energy_reference": "test",
          "system_ref": "fixture-h"
        },
        "references": {
          "H2": {
            "energy_kind": "total_energy",
            "energy_ev": -31.72,
            "energy_unit": "eV",
            "artifact_sha256": "ae1a64d34d1c58553d436923cc6eb2386a63892c0bdd3f1a924eb7f7a30ae975",
            "electronic_converged": true,
            "method_profile": "test",
            "energy_reference": "test"
          }
        }
      }
    }
  ]
}
```

每个候选单独调用，读取本例 ΔE = −0.05 eV、ΔG = −0.01 eV 和 `state_checks`。有 `static_sources` 时，入口和回放都要复算吸附态减裸表面加有符号参考项。任一来源明确标注 `scf_converged=false`、能量单位冲突或总和不符时，回到该构型的原始电子能及其日志重新核对。

参照项若带 `state_id`，应与化学计量和 `references` 中的键一致，例如 `H2`。保留各分项声明的 `method_version` 和 `energy_reference`。对同一帧核对原始能量、设置、原子顺序和约束。不同体系不能靠更换标签或混用 TOTEN 与 σ→0 能量对齐。

复用时，`status` 描述这条能量来源本身。历史分项没有状态字段时保留原有核算方式。明确标为 `cancelled`、`nonconverged`、`not_converged`、`pending`、`running` 或 `unknown` 的来源不能参与计算。检查 `scientific_assessment`、`numerical_convergence`、`summary` 和 `electronic` 中互相矛盾的记录，外层成功不抵消内层失败。静态计算可有 `ionic=null`，弛豫的数值评估还需确认离子收敛。独立重算的调度快照与旧结果分开保存，不用新作业状态改写旧能量。只有能明确追溯到原结构、原输出和原方法的量才能继续复用。

复验时在上例 `static_sources.references.H2` 内加入 `"scientific_assessment":{"status":"accepted","electronic":{"scf_converged":false}}`，应返回 `blocked`，缺失能量不填零。回到原始记录核查，换回完整有效的同级参考后重新计算。普通 CHE 能级图缺少必需态时整图不可用。下方 `peroxide-paths` 示例若仅将 OOH* 的来源状态改为 `pending`，应返回 `partial`，查看 `unavailable_states` 和各路径的 `status`。涉及 OOH* 的路径不再给出限制电位，独立可用的能级仍保留。

把当前采用的回执放在 `energy_source`，已有的非空来源名称也可保留。数值核验覆盖该回执的 `electronic_cycles`、`summary` 和 `numerical_evidence`。已结束的一次重试若仍有 `last_cycle_converged=false` 或 `all_cycles_converged=false`，不可只凭外层 `completed` 沿用。更早的独立尝试留在历史中，不能把它的状态复制进当前回执。对 `adsorption-backfill` 的 H* 加入 `"energy_source":{"status":"failed"}`，应得到 `blocked`。恢复原例只在确认输入、方法、原始输出和构型一致后进行。

弛豫要核实末轮完整力表和活动自由度上的最大力。负 EDIFFG 对应的力必须严格小于阈值。例如活动最大力 0.04 eV/Å、阈值 0.05 eV/Å，力比为 0.8。固定原子上的较大力不替代活动力。标为 `last_complete_step_only` 的旧力表或未达标的终步不能证明收敛。静态单点不要求满足弛豫力阈值。
同一末帧的阈值和力可能分别位于评估主记录、`summary` 和 `numerical_evidence`。同时有 `scientific_spec` 单独声明的活动力上限时，还需满足该上限（可取等号）。保留各自来源，力比按对应阈值核算。

裸总能可作为独立观测保留。吸附态、裸表面或参考分子的来源若明确不再保留原物种身份，不能以旧标签计算吸附自由能。按基底、周期映射和键连证据核对几何变化。弛豫后的真实迁移需按新位点复核，垂直能仍须使用同一几何。核对同一来源时，`total_energy` 对照 `total_energy_ev`，`e_0_energy` 对照 `energy_sigma0_ev`。两种能量可有差异，同一分项求和须统一定义。

先将完整结果作为 `periodic_review` 的 `handoff` 复核，再交给[动力学示例](../chem-reaction-kinetics/SKILL.md) 的 `adsorption-che-grid`。不要在 `g_ev` 再填一次 ΔG。缺势垒时保留自由能及来源，覆盖度和选择性仍未知。只改变电位或 pH 时可复用同一参考态的完整回执。

## 从已回收任务或静态目录直接算路径

用户问某一步在给定电位下的自由能时，先确认是否采用固定电荷 CHE。通过 `chem_compute_research_orchestrate` 的 `available_resources.free_energy` 传入下例，项目根目录沿用外层 `project_root`。按 `clarification_requests` 补齐后回传完整对象。比如 O* 到 OH* 只看出净增一个 H，不能由此替作者指定氢库、标尺或校正。若声明反应是 O* + H⁺ + e⁻ → OH*，写入 `che_profile.pathways[].steps[].stoichiometry` 的是 O* −1、OH* +1；质子、电子由两态累计数之差各给一次。参照计量按各态独立核算，不重复扣氢。显式为零的校正也应保留依据。

只问能级图可省略路径。图中相邻平台不表示配平反应；只有目标条件下 `series[].pathways[].steps[]` 对应方向、计量且 `status=balanced` 时才读该步 `delta_g_ev`。外层调用完成不表示每步已配平。

同一项目的裸表面和分子参照只列一次。在 `chem_compute_project_free_energy` 的 `vasp_sources.supports` 按 `system_ref` 指定裸表面，在 `references` 按计量名称指定分子参照，每行只给本态的 `vasp_static`。三种位置都可以填：

- 已回收的静态任务：`{"task_id":"my-static"}`。读取本项目当前计算的留存文件、原输入和最后一次复核条件。没有绑定或文件已变化时不会改读同名目录。
- 原始静态档案：`{"source_dir":"相对项目目录","scientific_spec":{...}}`。使用原静态复核程序核对 POSCAR、INCAR、OUTCAR 和可用的伴随文件。按真实几何给出键长、氢归属等核查，键长单位 Å，索引从 1 开始。若只有一个能量或末帧、物种未获核实，不能据此自动回填。静态键长不证明弛豫历史或吸附位点未变。

以下为合成算例，原子按 Pt₂、H₂、Pt₂H、Pt₂H₂ 分别放在 clean、H2、one、two 四个目录中，沿 x 每隔 1 Å 排列。距离与能量均为接口测试值，不是计算参数建议。导入的是 OUTCAR 中的 `energy(sigma->0)`（eV），不会拿 TOTEN 代替。**不填** `delta_static_ev`、`delta_g_ev` 或 `static_sources`。仍要提供带符号的振动与参照修正及其证据；若已验证为零须显式填 0。

```json mcp=chem_compute_project_free_energy case=archived-static-path
{
  "project_root":"/path/to/project",
  "method_profile":"test",
  "temperature_k":300,
  "vasp_sources":{"energy_reference":"common","method_version":"1","supports":{"surface":{"source_dir":"clean","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1}]}}},"references":{"H2":{"source_dir":"H2","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1}]}}}},
  "reference_stoichiometry":{"H*":{"H2":"-1/2"},"H2*":{"H2":-1}},
  "states":[{"state_id":"H*","system_ref":"surface","net_formula":"H","sites":{"M":1},"charge":0,"reference_state":"CHE","imaginary_modes":0,"delta_frequency_ev":0.1,"delta_reference_ev":0.01,"evidence":["synthetic corrections"],"vasp_static":{"source_dir":"one","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1},{"i_1based":2,"j_1based":3,"min_ang":0.6,"max_ang":1.1}]}}},{"state_id":"H2*","system_ref":"surface","net_formula":"H2","sites":{"M":1},"charge":0,"reference_state":"CHE","imaginary_modes":0,"delta_frequency_ev":0.2,"delta_reference_ev":0.02,"evidence":["synthetic corrections"],"vasp_static":{"source_dir":"two","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1},{"i_1based":2,"j_1based":3,"min_ang":0.6,"max_ang":1.1},{"i_1based":3,"j_1based":4,"min_ang":0.6,"max_ang":1.1}]}}}],
  "che_profile":{"basis":"cumulative_from_common_reference","reference_ref":"CHE","reference":{"scale":"RHE","potential_v":0,"ph":0},"conditions":[{"scale":"RHE","potential_v":0.15,"ph":7}],"counts":{"H*":{"electrons":1,"protons":1},"H2*":{"electrons":2,"protons":2}},"plot_path_id":"add","pathways":[{"path_id":"add","steps":[{"step_id":"second","stoichiometry":{"H*":-1,"H2*":1}}]}]}
}
```

静态能依次为 −100、−10、−105.2、−110.6 eV 时，两态静态差分别为 −0.20、−0.60 eV，加热校正后为 −0.09、−0.38 eV。在 0.15 V vs RHE，第二次加氢的 ΔG 为 −0.14 eV。读取 `rows[].static_sources` 的目录、来源与 SHA-256；路径图中按 `datasets[].source.analysis_input_identity[态名].static_origins` 回查。相同来源只在单次调用内复用。检查方法、参考能标、裸表面组成和实际超胞、晶面、覆盖度；元素数吻合不等于结构相同。自动给出的收敛状态只针对静态电子步，不验证热修正或弛豫收敛。

### 对照整胞、平均与第 n 个吸附物的增量

在上述 `che_profile` 内加入下列可选字段。以下假定每胞有四个可用位置，
每个 H 占一个位置；这与反应守恒账中把整个晶胞记为一个 M 池不同。
按真实构型明确给出单位组成、分子数和位点规则，不从标签猜覆盖度。

```json
{"coverage_series":{"unit_formula":"H","sites_per_cell":4,"sites_per_adsorbate":1,
 "site_basis_ref":"synthetic four sites","adsorbate_counts":{"H*":1,"H2*":2}}}
```

查看 `che_profile.coverage_energy_table.rows`。同一胞的能量只计一次；
静态与各工况自由能分别报告整胞、除以 n 的平均值及与 n−1 态的差值。
例如 0.15 V vs RHE 的 H₂* 结果为 −0.08、−0.04、−0.14 eV。只有第
六个吸附态而缺第五个时，可仅给该态，平均值可用但增量为空。
同一计数允许多个已选构型；若 n−1 不唯一，在 `coverage_series` 内用
`"predecessors":{"H2*":"H*"}` 选实际前态，否则不报该增量。该差值
属于指定构型，不表示自动找到了最低能排布、过渡态或平衡覆盖度。
不同晶胞尺寸、位点规则或温度分开制表。

**出图和交接**：在 `coverage_series` 内加 `"plot":"incremental_g_ev"`
（或选 `average_g_ev`、`cell_g_ev` 之一）。读取
`che_profile.coverage_energy_table.plot.document`，不要取外层的路径或能级图。
横轴为已占位点比例，纵轴为所选自由能（eV），同一覆盖度的不同构型各保留一点。
只画 `conditions` 的显式工况；参考条件如也要画，加入该列表。缺前态的增量留空，
所有增量都缺失时无图。用 `visualization_scientific_plot` 的 `save` 将该文档
存到项目相对路径 `coverage.plot.json`；可用 `load` 重开、改样式后按返回的
`sha256` 作为 `base_sha256` 保存。以下为导出参数片段（另给同一 `project_root`）：

```json
{"operation":"export","path":"coverage.plot.json","output_stem":"coverage","format":"csv"}
```

得到 `coverage.csv`，另一次把 `"format":"csv"` 换成 `"formats":["svg","pdf"]`
出图。源表按保存的输入重验原始坐标和来源，不采用显示偏移、缩放或隐藏设置，
不重新读取 OUTCAR，也不证明原文件没有更新。用 `point_id` 在首组
`source.input_identity.coverage.baseline.rows` 中回查对应 `state_id`、校正与原始档案；
改动点值后不能冒充原计算表导出。

### 从裸面起算第一步，不另填零能量态

沿用上面已核验的合成例，在 `che_profile` 中加入
`"support_zero":{"state_id":"*","from_state":"H*","sites":{"M":1},"charge":0}`。
在 `counts` 中补 `"*":{"electrons":0,"protons":0}`，并在 `add` 路径的
`steps` 开头插入 `{"step_id":"first","stoichiometry":{"*":-1,"H*":1}}`。
不用在 `states` 填假行。此处 * 是 **整份已计算的裸面晶胞**，相同裸面
自减为零，不是测得了绝对 G 或频率，也不是覆盖度为 1。明确给出该模型中
的电荷和守恒位点计数。分子气体不占表面位点；路径里的各表面态需引用同一
裸面来源。在 0.15 V vs RHE，阶梯从 0 到 +0.06 再到 −0.08 eV；
反向净变化为 +0.08 eV。核对 `che_profile.support_zero.support` 中的实际
化学式、原始能量、方法、几何和文件摘要。该零点不是可重用的独立计算结果。

### 多个覆盖度共用气相参照修正

若已知与静态参照同一物种、同一计量单位的 **G° − E(σ→0)**，可在
`vasp_sources.references.H2` 的原 `task_id` 或 `source_dir` 旁加一项：

```json
{"thermal_correction":{"kind":"standard_gibbs_minus_electronic","formula":"H2",
 "value":-0.02,"unit":"eV","temperature_k":300,"reference_state":"CHE",
 "standard_state":"gas 1 bar","evidence_ref":"synthetic gas table"}}
```

从引用此参照的各行删除 `delta_reference_ev`。一行涉及多种参照时，每项
都要提供可追查的修正，不能把未知项当零。上面是合成测试值；单位按整份
参照化学式用 eV 或 kJ/mol。半个 H₂ 的系数是 −1/2，故修正为 +0.01 eV；
整份为 +0.02 eV，不能再乘吸附数或电荷。不要填总 G、吸附态振动项或
电位/pH 修正。标准态由使用者给定，不据文字自动换算压力或浓度。查看
`rows[].reference_corrections` 和图中同名来源核对原值、静态文件摘要、
`coefficient` 与 `signed_ev`。若同时用下述局域频率，两部分各自提供证据；
否则保留手填振动项的证据。

### 扫描理想气体分压与吸附覆盖度

在上面的中性吸附档案中，先确认每个构型都相对于同一裸表面和同一份气相
G°。仅在没有隐含 H⁺ 或电子交换时使用；各构型的 `counts` 必须均为零。
不要把电化学 H⁺ + e⁻ 改成零来模拟真实氢气。例中只考虑指定构型与气相
H₂ 的热力学差，不是平衡吸附等温线。

**Fixture:** 使用 `archived-static-path` 的四份合成静态档案及测试方法
（`method_profile=test`、`method_version=1`），但此处按中性气相吸附计量。
将 `project_root` 改为该测试项目根目录即可独立调用，无需再合并字段。
真实计算须从同一方法档案核实方法版本、共同能标与几何，另核实热修正、
位点数及标准压力；不要沿用测试值或重复填 `delta_reference_ev`。

```json mcp=chem_compute_project_free_energy case=coverage-gas-pressure
{
  "project_root":"/path/to/project",
  "method_profile":"test",
  "temperature_k":300,
  "vasp_sources":{
    "energy_reference":"common","method_version":"1",
    "supports":{"surface":{"source_dir":"clean","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1}]}}},
    "references":{"H2":{
      "source_dir":"H2","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1}]},
      "thermal_correction":{
        "kind":"standard_gibbs_minus_electronic","formula":"H2","temperature_k":300,
        "value":-0.02,"unit":"eV","reference_state":"CHE","standard_state":"gas 2 bar",
        "standard_pressure_bar":2,"evidence_ref":"synthetic gas table"}}}
  },
  "reference_stoichiometry":{"H*":{"H2":"-1/2"},"H2*":{"H2":-1}},
  "states":[
    {"state_id":"H*","system_ref":"surface","net_formula":"H","sites":{"M":1},"charge":0,"reference_state":"CHE","imaginary_modes":0,"delta_frequency_ev":0.1,"evidence":["synthetic corrections"],"vasp_static":{"source_dir":"one","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1},{"i_1based":2,"j_1based":3,"min_ang":0.6,"max_ang":1.1}]}}},
    {"state_id":"H2*","system_ref":"surface","net_formula":"H2","sites":{"M":1},"charge":0,"reference_state":"CHE","imaginary_modes":0,"delta_frequency_ev":0.2,"evidence":["synthetic corrections"],"vasp_static":{"source_dir":"two","scientific_spec":{"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.1},{"i_1based":2,"j_1based":3,"min_ang":0.6,"max_ang":1.1},{"i_1based":3,"j_1based":4,"min_ang":0.6,"max_ang":1.1}]}}}
  ],
  "che_profile":{
    "basis":"cumulative_from_common_reference","reference_ref":"CHE",
    "reference":{"scale":"RHE","potential_v":0,"ph":0},
    "conditions":[{"scale":"RHE","potential_v":0,"ph":0}],
    "counts":{"H*":{"electrons":0,"protons":0},"H2*":{"electrons":0,"protons":0}},
    "coverage_series":{"unit_formula":"H","sites_per_cell":4,"sites_per_adsorbate":1,
      "site_basis_ref":"synthetic four sites","adsorbate_counts":{"H*":1,"H2*":2},
      "plot":"incremental_g_ev",
      "ideal_gas_sweep":{"reference_id":"H2","partial_pressures_bar":[0.2,2,20]}}
  }
}
```

在 2 bar 下，H* 和 H₂* 的整胞自由能分别为 −0.09 和 −0.38 eV，
第二个 H 的增量为 −0.29 eV。
在 `coverage_energy_table.rows[].gas_conditions` 核对每个**分压**对应的修正。
原表 `conditions` 不变；覆盖度图只画明确选择的分压。保持温度及其余参考
不变，每晶胞只加一次 ν kBT ln(p/p°)：消耗半份 H₂ 时 ν=−0.5，生成一份
时 ν=+1，p=p° 时无修正。图稿与 CSV 的 `cell_shift_ev` 是整胞位移，
`metric_shift_ev` 才是所选纵轴位移。不得重复加入已含分压的 μ，非理想
气体与溶液不适用；未给出标准压力时不从标签推断。

### 用已存覆盖度图比较气体分压影响并导出 CSV

已有本项目的覆盖度散点图 `coverage.plot.json` 时，无须重传能量表和计算目录。
通过 `chem_compute_call_tool` 指定源图和**新**输出路径。只复算已保存账本
对应的构型，保留温度、参考、位点规则及选定的相邻构型。不是重新运行 DFT。

**Recorded:** 仅限已存的中性吸附覆盖度图，须已绑定理想气体参照和标准压。替换项目、源图、新表路径和分压（bar），保留原图的平均或增量口径。用 source_revision 回查源图。

```json mcp=visualization_scientific_plot case=coverage-replot-pressure
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{
 "operation":"save","project_root":"/path/to/project","path":"pressure.csv","format":"csv",
 "task":{"source_plot":"coverage.plot.json","partial_pressures_bar":[0.2,2,20]}
}}
```

### 已有吸附能图，换个电位比较覆盖度自由能

**Recorded:** 仅限带 CHE 账本的已存覆盖度图。替换项目、源图、新表路径、实际电位标尺与 pH；沿用原指标。不适用于气体分压图或反应阶梯图。用 source_revision 回查源图。

```json mcp=visualization_scientific_plot case=coverage-replot-potential
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{
 "operation":"save","project_root":"/path/to/project","path":"potential.csv","format":"csv",
 "task":{"source_plot":"coverage.plot.json","conditions":[
    {"potential_v":0,"scale":"RHE","ph":0},{"potential_v":0.15,"scale":"RHE","ph":0}]}
}}
```

两例均省略 `plot` 以保留原指标。将 `path` 换成新的 `updated.plot.json`、去掉
`format` 即生成可编辑图，之后可按原方法 `export`。核对返回的
`source_revision`、`source_figure_identity` 和 `derived_from:stored_coverage_ledger`。
源图若只有曲线、缺少账本或点值与账本不符，不能作为计算证据。

### 用冻结基底的局域频率取代手录振动项

在上例中，若 one-freq 以同一 Pt₂H 结构固定前两个 Pt，仅 H 的三个方向可动，可从 H* 行删除 `delta_frequency_ev` 和 `imaginary_modes`，加入以下字段。H₂* 行同理，改用 two-freq、索引 [3,4]。保留 `vasp_static`、`delta_reference_ev` 及其独立证据。

```json
{"vasp_adsorbate_harmonics":{"source_dir":"one-freq"},"adsorbate_indices_1based":[3]}
```

- 也可写 `"vasp_adsorbate_harmonics":{"task_id":"my-frequency"}`。频率任务沿用已存复核条件；原始目录按本表温度和方法复核，可用 `scientific_spec` 指明原设置。核实有序元素、晶胞及未位移的坐标与静态态一致，允许两份 POSCAR 的冻结标记不同。必须是局域 IBRION=5 且指定吸附质恰有 3N 个自由方向；不适用部分方向受限、基底也活动或气相分子。
- 只加一次 ASE 谐振子 **F_vib = U_vib − T S_vib**（eV，含零点能）。裸基底振动按冻结近似抵消；不使用频率计算的 TOTEN、电子能或已加修正的总 G。气相平动、转动、振动和标准态等非本项贡献仍由用户按参照计量带符号合入 `delta_reference_ev`，不要重复加吸附态零点能或目标电位、pH 修正。
- 查看 `rows[].adsorbate_harmonics` 及路径图同名来源，含输入/输出摘要、温度、模式数、最低波数和校正分解。要求无虚频，即使原复核允许小虚频取绝对值也不据此认定极小值。正低频沿用原谐振子模型，不做截断，需另查熵与受阻运动近似的敏感性。仅对给定子空间有效，不能据此确认完整势能面极小值。

## 按反应计量求分步自由能和限制电位：不同电位下比较反应路径，改变电位后各步上坡、下坡与速率的区别

已有 CHE 记录，问两条路径哪条更有利时，不必重建结构。工具目录用 `potential_comparison` 找到 `chem_compute_project_free_energy`；已有完整回执则直接查 `che_profile.series[].pathways`。先核对反应起终态、方向、`net_stoichiometry`、净电子和质子数及共同参照。相同净反应在同条件的总 ΔG 应一致；分别比较各路径最大的书写步 ΔG 和所有步骤都不上坡的电位范围，不按总 ΔG 排快慢。若一条路径只到中间体，只与另一条路径到同一中间体的等计量段比较，不能拿整条反应的总量去比。

先按同一反应方向看各电位的 `delta_g_sign` 是否由 `uphill` 变为 `near_zero` 或 `downhill`。在下例中加入 `plot_path_id` 可直接画路径图。相同物理电位换标尺时，用 U(RHE) = U(SHE) + (kBT/e) ln(10) pH；保持温度、pH 和原始基准不变，只改目标 `scale` 和 `potential_v`，不要再改输入自由能。ΔG 不再为正只说明该步热力学上不再上坡。要判断是否更快，还需要同条件的活化自由能、速率模型和相应覆盖度或活度。

先查 `chem_compute_project_free_energy` 的完整 schema。选用 `che_profile.pathways` 时，`states` 各行采用同一温度、方法和参考态，`reference_state` 与 `reference_ref` 一致。同一位点池的表面态如用行级 `standard_state` 标明自由能标准态约定，须统一；不同气体的独立热修正仍按各自标准态记录。未标明不代表标准态已核实。写明 `net_formula`、整数 `charge`、占用的位点池 `sites`（体相为 `{}`）、收敛记录 `converged`、极小值虚频数 `imaginary_modes` 和可追溯证据。三项有符号能量均用 eV，零修正必须有依据。每步 `stoichiometry` 中反应物为负，产物为正，可用分数系数。各态的 `counts` 从共同原点累计，程序按计量求差得到本步净消耗的 H⁺ 与电子，负数表示释放。请勿在能量中重复加入目标电位和 pH 的位移。

若提供 `method_version`、`energy_reference`，各态需使用一致的非空字符串。共用位点池的 `support_id`、`system_ref` 也要一致。核对所选能量来源（含 `summary`、`selected_frame`）里的这些标识；历史 `attempts` 不参与比较。若所选帧的 `reference_state` 与本行冲突，查 `unavailable_states`，换回同一参考态的数据再算。出现 `reaction_reference_mismatch` 时从同一方法和体系取得可比数据。缺少标识不能证明体系相同。

多个表面共用静态参照时，给每条路径独立的 `path_id`。同一参照文件的不同帧要标出 `frame_id`，不能只靠 H₂ 这样的名称判断复用。若已选气相或裸表面参照被明确撤销，检查返回的 `reference_impacts`：同一 `artifact_sha256`、同一帧的引用合并列出，`states` 对应受影响的态，`affected_steps` 按路径和步骤定位。另查 `unavailable_states` 和各步 `state_issues`。独立步骤仍可读；有缺口的路径不能沿用总反应能或限制电位。历史 `attempts` 不是本次采用的参照。该检查仅对本次提交的记录生效，不会在线查询其它项目的撤销状态。

下面是两电子还原的合成对照。以 Pt 代表同一裸位点，O₂、OOH*、H₂O₂ 均计入该位点，4.92 和 3.52 eV 为本例给定的端点。缺少 O* 与水的组合态，解离分支应保持未决。

**Fixture:** 合成反应路径示例，不是项目实测数据。已有带账本的覆盖度图只需更换条件时，改查 coverage-replot-potential。

```json mcp=chem_compute_project_free_energy case=peroxide-paths
{
  "method_profile":"synthetic-CHE", "temperature_k":298.15,
  "reference_stoichiometry":{"O2+*":{"Pt":-1,"H2O":-2,"H2":2},"OOH*":{"Pt":-1,"H2O":-2,"H2":1.5},"H2O2+*":{"Pt":-1,"H2O":-2,"H2":1}},
  "states":[
    {"state_id":"O2+*","method_profile":"synthetic-CHE","temperature_k":298.15,"unit":"eV","reference_state":"water-H2","net_formula":"PtO2","sites":{"M":1},"charge":0,"converged":true,"imaginary_modes":0,"delta_static_ev":4.92,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["fixture-0"]},
    {"state_id":"OOH*","method_profile":"synthetic-CHE","temperature_k":298.15,"unit":"eV","reference_state":"water-H2","net_formula":"PtO2H","sites":{"M":1},"charge":0,"converged":true,"imaginary_modes":0,"delta_static_ev":4.12,"delta_frequency_ev":0.1,"delta_reference_ev":0,"evidence":["fixture-1"]},
    {"state_id":"H2O2+*","method_profile":"synthetic-CHE","temperature_k":298.15,"unit":"eV","reference_state":"water-H2","net_formula":"PtO2H2","sites":{"M":1},"charge":0,"converged":true,"imaginary_modes":0,"delta_static_ev":3.52,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["fixture-2"]}
  ],
  "che_profile":{
    "basis":"cumulative_from_common_reference", "reference_ref":"water-H2",
    "reference":{"scale":"RHE","potential_v":0,"ph":0},
    "conditions":[{"scale":"RHE","potential_v":0.6,"ph":0},{"scale":"RHE","potential_v":0.6,"ph":7}],
    "counts":{"O2+*":{"electrons":0,"protons":0},"OOH*":{"electrons":1,"protons":1},"H2O2+*":{"electrons":2,"protons":2}},
    "pathways":[
      {"path_id":"peroxide","steps":[{"step_id":"form","stoichiometry":{"O2+*":-1,"OOH*":1}},{"step_id":"release","stoichiometry":{"OOH*":-1,"H2O2+*":1}}]},
      {"path_id":"cleavage","steps":[{"step_id":"split","stoichiometry":{"OOH*":-1,"O*+H2O":1}}]}
    ]
  }
}
```

### 用同一份热校正表画指定路径

保留上述输入，只在 `che_profile` 内增加 `"plot_path_id":"peroxide"`。原 `chem_compute_project_free_energy` 入口按步的计量和方向直接出图，不必重排 `states`、手算 ΔG 或再加电位修正。不指定时，图按输入行显示各态自由能，并非路径累计值。若任意行的能量基准与其它行明确冲突，不生成共轴图，原因见 `che_profile.state_plot.blockers`；仍可指定基准一致的路径单独出图。

- 读取 `che_profile.path_plot.levels`：初始组合为零，`after_step` 标明刚完成的步，`amounts` 是各态的量，含后续消耗、因此起点即需具备的共反应物。按每态累计计量的最大缺口确定最小起始量；这是物料记账，不是覆盖度。循环中同名态可以多次出现，按 `index` 复查。
- 逐级相加 `delta_static_ev`、`delta_frequency_ev`、`delta_reference_ev` 得到相对起点的 `reference_ev`。在 `path_plot.series` 按 `condition` 选曲线：同下标的 `electron_ev`、`proton_ev` **已计入** `energies_ev`。图含声明的基准条件；若目标已包含该条件，不再重复。此例基准平台为 0、−0.70、−1.40 eV；0.60 V vs RHE 时为 0、−0.10、−0.20 eV。所有反应系数加倍，平台差亦加倍，限制电位不变。
- 选 `"cleavage"` 时缺物种，查 `path_plot.unresolved_steps` 和相应步骤的 `state_issues`，不返回该路径的 `document`。参考冲突时也不画跨基准的路径。已算出的独立态和其它分支仍可查看。路径图可以显示上坡反应，是否存在可行电位另看该条件下的 `pathways[].status`。
- 将 `che_profile.document` 交给 `visualization_scientific_plot` 的 `validate`、`save` 和 `export`，核对 `figure_identity`。点位可追溯至热校正分项及来源；横平台之间的断开不表示存在或不存在活化势垒。
- 取已存路径的步骤数据时，用同一绘图工具传 `operation:"export", format:"csv", project_root, path, output_stem`，无须再次传图。每种条件各一组：`relative_g_ev` 相对起始组合，`step_delta_g_ev` 是本步带符号反应自由能（初始行留空），包含同列出的静态、频率、参照、电子和质子分项。按路径原计量，非势垒。表仅复核图内账本与平台，不替代原计算核验。
- 比较不同 pH 时先核对每条图例的电位及标度。`max dG` 和 CSV 的 `is_largest_step` 表示本条件下自由能变化最大的步骤（含并列），即使都下坡也存在最大值。它不等于限制电位对应步或速率控制步。`U-independent uphill`、`potential_independent_uphill=True` 表示固定 pH 时该步不消耗或释放电子且上坡，调电位不能消除该上坡。旧图缺 `electrons_consumed` 时该判据留空，不能根据某一电位下的零修正推断零电子。

逐个读取 `che_profile.series[].pathways`。在 0.60 V vs RHE，pH 0 与 7 下两步均为 −0.10 eV，限制电位上界为 0.70 V，两个步骤并列。把 OOH* 的静态项分别改为 4.32、3.92 eV，保持振动项 +0.10 eV，较差步骤分别为形成、释放，均为 +0.10 eV，上界降至 0.50 V。该 0.20 eV 扰动只用于敏感性检查。

复核每一步时，直接读取 `reference_delta_g_ev`（声明的基准条件，不一定是零电位）、`electron_shift_ev`、`proton_shift_ev`。三项相加就是该条件的 `delta_g_ev`，不要再对 `energies_ev` 叠加位移。以本例的第一步为例，基准为 −0.70 eV；pH 7、0.60 V vs RHE 时电子项约 +0.186 eV、质子项约 +0.414 eV。核对整条路径的 `net_electrons_consumed` 和 `net_protons_consumed`，本例均为 2；反向书写则均为 −2。若首尾采用不同的 `energy_reference`，中间态又未标注该字段，单步仍可查看，但整条路径的 `blockers` 会指出冲突，不能用它求总反应能或限制电位。按共同参考重建矛盾的能量后再计算。

依据[电催化判断 EC06](references/decisions.md)，在固定 pH 下求各步 ΔG(U) + nₑ(U′−U) ≤ 0 的交集。消耗电子给上界，释放电子给下界，混合方向读 `potential_interval_v`，空端点表示该侧不受限。纯化学上坡步可能使交集为空。模型 `fixed_charge_che.v1` 采用 10⁻¹² V 判别数值并列，按最大计量系数缩放 10⁻¹² eV 作为化学步数值容差。对电子和质子分别求和，正负项抵消后的余量若不超过双精度机器精度乘以各项绝对值之和，按零处理。另行评估能量不确定性。

缺振动修正或未收敛时，`partial` 的 `unavailable_states` 说明哪些行被排除。全部不可用时返回 `blocked`。即使能量表为 `ok`，也要逐路径核对 `status`。缺态或不守恒时返回 `unresolved`，根据 `state_issues` 或 `blockers` 补齐同一构型和参考态的资料。热力学上不存在可行电位时返回 `no_feasible_potential`。只使用已闭合的分支，不能用未决分支推断竞争选择性。每步自由能不提供活化能，进入动力学前按[反应动力学 Skill](../chem-reaction-kinetics/SKILL.md)另核对过渡态、方向与速率来源。

有已声明路径时，缺能量行的物种标为 `missing_state`。已知能量但缺累计计数的物种标为 `che_counts_missing`，保留基准态能量，列入 `unshifted_states`。按 `state_order` 读取各条件下的能量，不能按原始行号猜测。无关的计数标签仍须纠正。

### 比较指定窗口内的电位响应

若问换电位后哪一步转为上坡，在同一申请的 `che_profile.conditions` 列出各电位，保持 pH 和标尺一致。按 `path_id`、`step_id` 及反应方向读取 `series[].pathways[].steps[]` 的 `delta_g_ev` 和 `delta_g_sign`（`uphill`、`downhill`、`near_zero`）。`sign_tolerance_ev` 只处理数值舍入，不能代表物理不确定度。未配平或缺校正的步骤没有符号。相同电子计数的两步可能先后过零，但始终是同一步 ΔG 最大。

沿用 `peroxide-paths`，在 `che_profile` 内增加：

```json
{"potential_comparison":{"condition_index":0,"window_v":[0.1,0.7],"plot":"largest_step_delta_g_ev"}}
```

- `condition_index` 从 0 起，在该条件的 pH、温度和电位标尺上平移各步，不再重复修正基准。读取 `che_profile.potential_comparison.pathways`。逐路径区别全局 `limiting_potential_v` 与窗口内是否可达（`limit_in_window`）；`feasible_window_v` 是所有步非上坡的电位区间与所选窗口的交集。非电化学恒上坡步无可行电位，混合方向可有上下界但无单一限制电位。缺步骤证据的路径保持未决，不参与绘图。
- 跨材料比较时给各表面独立的 `state_id`、`system_ref` 和位点池。按 `pathways[].state_sources` 查中间体、来源和标准态，对齐 `reference`、`condition` 和净反应后再比较同方向限制电位。`differing_surface_conventions` 指出已声明的表面约定差异，需先核实或换算；空列表不代表缺失的约定已核实。
- 在 `pathways[].step_responses[]` 读取固定 pH 下各步的 `zero_in_window_v`。沿电位数值增大方向，`uphill_side_of_zero=above` 表示高于零点为上坡，`below` 表示低于零点为上坡；反写反应会换侧。窗口内没有唯一零点时读数为空，斜率为零时改读 `delta_g_at_condition_ev`，不要用路径的限制电位代替。
- `switches_v` 只列窗口内部最大书写步 ΔG 的主导步切换点，`intervals` 标出各区间对应步，`points` 给端点和拐点值。它不是反应活化能、动力学速控步、实验起始电位或选择性。先审查反应净计量和比较基准：整条路径倍增不改变限制电位，但 ΔG 按倍数变化；不自动换算为每个电子或产物的能量。
- 合成自检：将 OOH* 静态项改成 4.02 eV，仅把 release 系数改成 −2 和 +2，两条线为 −0.8 + U 和 −1.2 + 2U，0.40 V 切换，0.60 V 为上界。此时净反应还消耗一份 OOH*，不要与原净反应等同。
- `plot` 改成 `net_delta_g_ev` 画路径净反应自由能；省略则只给数表。将 `potential_comparison.document` 交给原绘图工具校验、保存、导出，不影响原阶梯图。

### 同一表面的竞争路径

若两条路径最大上坡相同，先核对起始组合（含气体、位点）、净反应计量、标准态、温度、pH 和电位标尺。共用态只录一次，两条路径分别列入 `che_profile.pathways`。按 `series[].pathways[].steps[]` 并列各步有向计量、质子与电子消耗数和 ΔG。即使最大上坡来自相同末步，分叉处一条先转移质子、另一条同时转移一个质子和一个电子，固定 pH 下两步的电位斜率仍分别是 0 和 +1 eV/V。它们不是同一反应，不能强行配对，也不能用最大上坡或分叉能差推断选择性。

### 比较路径快慢前，先核对已有势垒

已给 `available_resources.free_energy.che_profile` 并声明路径时，读 `che_profile.barrier_review.steps`。按路径、步骤和有向端点核对，不按同分子式或同名步骤合并。这里查的是 CHE 能量表，未搜索其他过渡态；`new_calculations_required=null` 表示未知，不是零，也不是每步都要重算。

- `carrier_transfer_model`：按正负电子、质子数明确供受体、电位参照和势垒模型。不能把跨库的两个吸附构型直接交给普通 NEB。多物种、非单胞计量先构造原子守恒的完整端点，未配平步骤先补证据。
- `review_fixed_composition_hop`：先核对晶胞、原子映射、位点和电荷。用 `chem_compute_campaign_plan_followups` 的 `bridge_batch` → `snapshot_page.inspect.kinetic_channel` 复查已存同组成路径，逐跳声明过渡态或 `null`。只有方向、端点和温度等相符时才复用 `mapped` 势垒；`missing_transition` 是未映射，`mapped_endpoints_differ` 是端点不符。核查已有档案、鞍点振动、下坡连接和热修正后再列待补项，不把离散峰值或 ΔG 当速率证据。

### 两种催化剂的已存 CHE 路径：多个电位下逐步自由能对照表

用 `chem_compute_campaign_plan_followups` 传 `{"task":{"task_family":"periodic_review","schema":"che_step_comparison"}}` 查字段。选各自的路径，明确写出左到右的一对一状态对应关系，包含气体和空位。只有当表面行的 `net_formula` 包含一整份基底时才给 `included_support`，例如 PtO₂ 对 PdO₂；若已扣除基底则省略。先人工核对中间体构型与位点，不能用化学式或步骤同名代替。

**Fragment:** 用项目里已保存的完整 `chem_compute_project_free_energy` 返回对象替换每个空对象，不传路径字符串、截图或仅有图稿的摘要。每侧 `receipts` 可给多个有独立来源名的温度或电位批次。只使用已有通过记录的任务门状态。

```json mcp=chem_compute_campaign_plan_followups case=stored-che-step-comparison
{"task":{"task_family":"periodic_review","task_id":"compare-che","gate_status":"PASS",
 "handoff":{"che_step_comparison":{
 "left":{"path_id":"Pt","included_support":"Pt","receipts":{"Pt-run":{}}},
 "right":{"path_id":"Pd","included_support":"Pd","receipts":{"Pd-run":{}}},
 "state_map":{"Pt:O2+*":"Pd:O2+*","Pt:OOH*":"Pd:OOH*","Pt:H2O2+*":"Pd:H2O2+*"}}}}}
```

查 `required_followups[0].pairs`，逐行读两侧 `condition`、`stoichiometry`、`delta_g_ev` 及 `right_minus_left_ev`。只有温度、pH、电位值和标度相同、映射后有向计量和载流子数一致的步骤才比较。不插值，不自动换标度。按 `sources` 的来源名和回执摘要回查。查看 `unmatched` 的异参照、重复候选、缺条件或缺态；未声明的标准态并未核实。局部步骤可用不代表整条路径可用，勿由步差排名催化速率。

**只知道要比到哪个中间体？** 从完整回执的 `rows` 核对两侧 `state_id`、体系、组成、电荷、位点及证据；同名或同分子式不能代替身份确认。确认路径起点和目标映射后，在 `che_step_comparison` 与 `state_map` 同层给 `segment_to="OOH*"`（左侧状态 ID）。工具沿两条指定路径从各自首步取到生成该状态及其映射态的步骤，无需填写步骤编号。检查返回的 `segment_steps` 和净计量。目标未生成、多次生成或前缀回到已有状态时查 `unmatched`，不要默认取第一次。

**要指定起点或消解循环时，改用显式片段。** 在上述左右两侧分别增设 `segment_steps`，按原方向列出连续的步骤 ID。例：两侧复用同一完整回执，左侧 `path_id="peroxide",segment_steps=["form"]`，右侧 `path_id="ET-PT",segment_steps=["ET","PT"]`，明确 `state_map={"O2+*":"O2+*","OOH*":"OOH*"}`。此例要求原档实际含这两条路径。只在段内抵消标识相同的中间体；所有未抵消的共反应物和产物都要映射。不能倒序、跳步或将原图标签当作同物种证据。两种选段方式均未指定时仍逐步比较。

逐侧查 `components` 回看原步骤、位置和计量，`delta_g_ev` 为该段净变化，`largest_step_delta_g_ev` 是书写方向各步最大 ΔG（可为负）；`right_minus_left_ev` 比的是净变化，不是最大步之差。相同起终态、条件和共同基准时两段净变化应相同，不说明动力学等效。不能沿用整条路径的限制电位作为截取段的限制电位。

同一反应的写法不同也可能留在 `unmatched`。同一条件下，若映射后各物种、电子、质子和参照项按同一正倍数变化，且双方只有一个对应候选，`different_reaction_extent` 保留原式总 `delta_g_ev`，另列以左侧方程式为一份的 `extent_relative_to_left` 与 `delta_g_per_left_extent_ev`。例如右式写两份、总变化 +0.20 eV，换至左式一份为 +0.10 eV，不代表每电子或每产物。反向书写标为 `opposite_reaction_direction`，不自动翻号。相同温度和 pH 下，若仅电位标度不同而按 CHE 换至 SHE 相差不超过 10⁻¹² V，标为 `equivalent_potential_different_scale`。保留两个原始电位，不将两者自动合并；先核实 `counterpart` 指向的原记录。

## 双位点解离的无电荷转移对照

用下面的合成 H₂ + 2* ⇌ 2H* 算例核对位点数和储库。采用冻结自由能，H₂ 参考压强为 1 bar。这里人为令振动和参考修正为零。没有电子和质子交换，改变电位或 pH 不改变反应自由能。

```json mcp=chem_compute_project_free_energy case=h2-pair-thermodynamics
{"method_profile":"frozen_fixture","temperature_k":300,
 "reference_stoichiometry":{"H2_g":{"H2":-1},"s":{"Pt":-1},"H_s":{"Pt":-1,"H2":-0.5}},
 "states":[
  {"state_id":"H2_g","method_profile":"frozen_fixture","temperature_k":300,"unit":"eV","reference_state":"1 bar","net_formula":"H2","sites":{},"charge":0,"converged":true,"imaginary_modes":0,"delta_static_ev":0,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["synthetic frozen H2"]},
  {"state_id":"s","method_profile":"frozen_fixture","temperature_k":300,"unit":"eV","reference_state":"1 bar","net_formula":"Pt","sites":{"M":1},"charge":0,"converged":true,"imaginary_modes":0,"delta_static_ev":0,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["synthetic bare Pt"]},
  {"state_id":"H_s","method_profile":"frozen_fixture","temperature_k":300,"unit":"eV","reference_state":"1 bar","net_formula":"PtH","sites":{"M":1},"charge":0,"converged":true,"imaginary_modes":0,"delta_static_ev":-0.015,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["synthetic adsorbed H"]}],
 "che_profile":{"basis":"cumulative_from_common_reference","reference_ref":"1 bar",
  "reference":{"scale":"SHE","ph":0,"potential_v":0},
  "conditions":[{"scale":"SHE","ph":0,"potential_v":0},{"scale":"RHE","ph":7,"potential_v":0.3}],
  "counts":{"H2_g":{"electrons":0,"protons":0},"s":{"electrons":0,"protons":0},"H_s":{"electrons":0,"protons":0}},
  "pathways":[{"path_id":"split","steps":[{"step_id":"dissociation","stoichiometry":{"H2_g":-1,"s":-2,"H_s":2}}]}]}}
```

两种条件均应返回 −0.030 eV 和空限制电位。只有本例的 Pt 是位点标记，转为动力学输入时用 `sites` 记账，气相、空位、吸附氢的分子式分别为 H₂、空字符串、H。逐行取 `delta_g_ev` 作为基准能量。独立给定正垒 0.76 eV 时逆垒为 0.79 eV。气相压强只在速率中通过活度计入一次。继续执行[动力学对照](../chem-reaction-kinetics/references/workflows.md#frozen-hydrogen-dissociation)，跨温测试同时更新各行和网络温度。

## 分步质子和电子转移

先用 `chem_compute_list_tools` 核对 `compute` 下的 `chem_compute_campaign_plan_followups`。以下教学模型从 pH 2、0.10 V vs RHE 切换到 pH 1、0.05 V vs SHE。质子转移使吸附态带一个正电荷，电子转移恢复电中性。固定储库活度为 1，已知条件下的位移由 `che` 统一施加。各步共享参考温度、能量和标准态。

```json mcp=chem_compute_campaign_plan_followups case=split_che
{
  "task": {
    "task_id": "split-che",
    "task_family": "microkinetics",
    "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "pools": {"A":1},
      "initial": {"*":1,"H*":0,"Hp*":0},
      "time_s": 1,
      "residual_tolerance_s_inv": 0.000001,
      "species": {
        "*": {"formula":"","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
        "H*": {"formula":"H","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
        "e": {"formula":"","charge":-1,"sites":{},"g_ev":0,"activity":1,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
        "H+": {"formula":"H","charge":1,"sites":{},"g_ev":0,"activity":1,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
        "Hp*": {"formula":"H","charge":1,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"}
      },
      "steps": [
        {
          "ts": "p",
          "reactants": {"*":1,"H+":1},
          "products": {"Hp*":1},
          "forward_barrier_ev": 0.64,
          "imaginary_modes": 1,
          "connectivity_evidence": "analytic",
          "unit": "eV",
          "temperature_k": 300,
          "method_profile": "analytic",
          "reference_state": "1bar"
        },
        {
          "ts": "e-transfer",
          "reactants": {"Hp*":1,"e":1},
          "products": {"H*":1},
          "forward_barrier_ev": 0.64,
          "imaginary_modes": 1,
          "connectivity_evidence": "analytic",
          "unit": "eV",
          "temperature_k": 300,
          "method_profile": "analytic",
          "reference_state": "1bar"
        }
      ],
      "che": {
        "model": "linear_free_energy",
        "temperature_k": 300,
        "reference_ref": "synthetic CHE",
        "electron": "e",
        "proton": "H+",
        "convention": {"potential_scale":"SHE","potential_reference_scale":"RHE"},
        "ph": 1,
        "ph_reference": 2,
        "potential_v": 0.05,
        "potential_reference_v": 0.1,
        "transfer_coefficients": {"p":0.3,"e-transfer":0.6},
        "ph_range": [0,14]
      }
    }
  }
}
```

读 `required_followups[0].rates`。在 300 K，两个 `reaction_ev` 依次为 −0.059526 和 +0.069053 eV。用正向势垒减去逆向势垒逐步复核，再用 `yield_per_site` 检查电子、质子与表面物种的收支。参考态与目标态的双向势垒均须满足本模型的非负约束。若出现 `negative_directional_barrier_at_reference`，先核对原始过渡态、反应方向和能量基准。每一步的转移系数仅为示例，不能据此解释实际催化剂的机理。真实界面可能存在独立的 pH 响应，见 [Liu 等的界面研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC11008240/)。空间模型使用[动力学 Skill 的分段 CHE 算例](../chem-reaction-kinetics/SKILL.md)。

在动力学网络中反写同一基元步骤时，交换反应物与产物，使用原逆向参考势垒，并把线性模型的转移系数 α 换为 1−α。程序按计量给出带符号的 `electrons_consumed` 和 `protons_consumed`。例如空间算例中取 H* 参考自由能 −0.03 eV、其余为零，正向参考势垒 0.76 eV、α 为 0.3，反写时使用 0.79 eV 和 0.7。各段双向速率应互换，`local_balance.delta_omega_ev` 也要反号。电化学标签工具的消耗计数仍要求非负，需按其声明的反应方向提供。

比较平均场与空间模型时，用相同时间窗。可把上面的分步转移网络映射到四个互相独立的位点，固定 0.05 V vs SHE，在 pH 1、0、1、0 下各保持 0.02 s。初态全空，不舍弃预平衡时间。用三态主方程积分得到空位、Hp*、H* 的时间平均占比分别约为 0.09505、0.84872、0.05623。核对平均场各段 `history` 的积分和 kMC 的 `windows.production.coverage`，避免拿末帧覆盖度与整段平均值比较。有限次 kMC 轨迹仍有抽样误差。

重放 `split_che` 时，先把物种、反应两侧和过渡态的标识符按去除首尾空白后的名称逐一匹配。重名会触发 `duplicate_normalized_kinetic_key`。回查计量和占位，避免直接覆盖一项。每个交换电子或质子的步骤都要有对应的转移系数。示例中电子步骤的正逆势垒约为 0.6814317152 和 0.6123788565 eV。反写该步时取参考势垒 0.64 eV 和 α = 0.4，再检查正逆速率互换。接近平衡时，净通量是两个相近通量的差，数值误差应结合两项单向通量的量级判断。同时核对表面总占位为 1、氢和电荷的积分收支接近零。

若改用随电位变化的巨势能数据，参考[动力学 Skill](../chem-reaction-kinetics/SKILL.md) 的 `spatial_fixed_potential`，从同一未移位网络分别计算平均场和格点速率。网格外的电位需要补充同一参考态的原始数据或回到采样区间。插值结果没有验证恒电位条件，不能再叠加 CHE 位移。

## 分段电位下的净反应量与有限薄膜

将下方的薄膜网络用于参数拟合时，保留每个工况的膜初始活度、交换速率和单位活度库存。用 `sample_replay.require_training_marginal_support=true` 检查各轴范围。例如训练位点池容量均为 10⁻¹⁴、预测容量为 8×10⁻¹⁴ 时，查看 `extrapolation.outside` 里的 `pools/` 和 `initial/` 条目。即使归一化覆盖度相近，也要保留容量外推标记。各观测终点和格点模拟终点分别核对。薄膜交换需要显式动力学，不能直接换成固定储库速率。

稳态检查采用 `site_capacity_v1`。将各物种变化率和数值分辨下限分别除以对应的容量尺度，尺度取 1 与容量中的小值，取最严格的分量判定。查看原始 `surface_residual_per_site_s`、`film_residual_per_site_s` 和归一后的 `residual_s_inv`。薄膜初始无反应物时，表面变化率即使为零，库存仍可能在增加。旧版稀少位点或低库存结果需从原始输入重算后再判断稳态。

少数活性位实验中要同时给出位点池容量和初始占位量，逐池按占位数加权核对守恒。用每个物种的占位量除以相应的容量比较不同尺度。读取各段 `solver_tolerances.surface_atol` 和 `film_inventory_atol`，两者分别对应表面物种量和薄膜库存。切断进料后，仍要把膜内残留物与向体相的净交换计入收支。覆盖效应的参考占位量超过位点容量时，回查原始分母和多位点占用数，再从最后一致的状态恢复。可用[动力学 Skill](../chem-reaction-kinetics/SKILL.md) 的 `cantera-pathway` 对照小容量极限。

先向 `chem_compute_campaign_plan_followups` 传入 `{"task":{"task_family":"microkinetics","schema":"potential_protocol"}}` 核对当前字段。以下合成模型用两个不同的 CO 储库 A、B 表示进料与产物。三段电位依次为 0.05、0.20、0 V vs SHE，每段 3 s。吸附态间存在排斥，过渡态能量随覆盖度变化。末段切断 A 的体相进料，薄膜内的剩余 A 仍可参与反应。电位网格只提供插值，`constant_potential_verified` 保持为 `false`。本例没有独立的质子和电子储库。

```json mcp=chem_compute_campaign_plan_followups case=film-pathway
{"task":{"task_id":"film-pathway","task_family":"microkinetics","gate_status":"PASS",
 "handoff":{
  "model":"open","pools":{"M":1},"initial":{"*":1,"X":0},"residual_tolerance_s_inv":1e-8,
  "species":{
    "*":{"formula":"","charge":0,"sites":{"M":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
    "X":{"formula":"CO","charge":0,"sites":{"M":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
    "A":{"formula":"CO","charge":0,"sites":{},"g_ev":0,"evidence":"analytic","pressure_bar":0.75,"standard_pressure_bar":0.5,"unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
    "B":{"formula":"CO","charge":0,"sites":{},"g_ev":0,"evidence":"analytic","pressure_bar":0,"standard_pressure_bar":2,"unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"}},
  "steps":[
    {"ts":"ads","reactants":{"A":1,"*":1},"products":{"X":1},"forward_barrier_ev":0.76,"imaginary_modes":1,"connectivity_evidence":"synthetic A to X","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas","coverage_barrier":{"slope_ev_per_amount":{"X":0.06},"reference_amount_per_site":{"X":0.25},"evidence":"synthetic saddle shift"}},
    {"ts":"release","reactants":{"X":1},"products":{"B":1,"*":1},"forward_barrier_ev":0.79,"imaginary_modes":1,"connectivity_evidence":"synthetic X to B","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"}],
  "lateral_interactions":{"model":"quadratic_mean_field","interactions_ev_per_amount":{"X":{"X":0.04}},"evidence":"synthetic X repulsion"},
  "film_boundary":{"A":{"initial_activity":0.1,"exchange_s_inv":0.5,"amount_per_site_per_activity":1.5,"evidence":"synthetic neutral film"}},
  "potential_response":{"model":"linear_grand_free_energy_interpolation","potential_scale":"SHE",
    "temperature_k":300,"reference_state":"gas","method_profile":"test",
    "potential_v":0,"reference_potential_v":0,"points":[
      {"potential_v":0,"surface_ev":{"*":0,"X":0},"transition_ev":{"ads":0.76,"release":0.79},"evidence":"synthetic zero"},
      {"potential_v":0.2,"surface_ev":{"*":0,"X":-0.06},"transition_ev":{"ads":0.73,"release":0.77},"evidence":"synthetic high"}]},
  "potential_protocol":{"track_extents":true,"detail":"summary","evidence":"synthetic pulses",
    "stages":[
      {"duration_s":3,"potential_v":0.05,"sample_times_s":[0,3]},
      {"duration_s":3,"potential_v":0.2,"sample_times_s":[0,3]},
      {"duration_s":3,"potential_v":0,"sample_times_s":[0,3],"reservoir":{"activities":{"A":0},"evidence":"cut feed"}}]}
 }}}
```

读取各段 `prediction.extent_per_site` 和总计 `extent_per_site`。按 `reaction_pathway.reference_steps` 的方向积分正、逆通量之差，每个参考位点累计吸附约 1.35490，释放约 1.19570，差值与末态 X 覆盖度 0.15920 一致。末段吸附量约 −0.05577，说明该段净解吸。累计体相流入量与反应交换量之和应等于薄膜库存变化，见 `film_inventory.A`。若出现收支错误，核对库存单位、各段的衔接状态及物种计量。若出现 `potential_outside_sampled_grid_or_reference_missing`，补齐有依据的参考点和采样区间后重算，禁止用外推填补。

分步 CHE 算例也可去掉顶层 `time_s` 和 `sample_times_s`，增加 `"potential_protocol":{"track_extents":true,"evidence":"synthetic pH step","stages":[{"duration_s":0.02},{"duration_s":0.02,"ph":0}]}`。按质子和电子储库分别核对 `p` 和 `e-transfer` 的净反应量与带符号产量。恒定电位下 pH 变化仍会影响本例的质子转移。

## 参考态与振动修正

从 NEB 接入动力学时，分别核对反应方向、端点身份、过渡态虚频与反应坐标、各态能量单位及热修正来源。仅有电子能路径时保留路径与势垒，缺失的温度或振动证据须从相应结构补齐后再计算自由能速率。对齐参考态后，正逆自由能势垒之差应等于该方向的反应自由能。

在分步 CHE 算例中检查 `integrated_balance_error` 的 `elements_per_site` 和 `charge_e_per_site`。它们以每个参考位点为单位，合并表面覆盖度变化与储库净产量。分段计算还会用初始覆盖度、最后覆盖度及累计产量检查整个过程。接近零表示该模型的收支闭合，仍须独立检查真实物种和反应方向。

等温扫描可在上述 `handoff` 加入 `"condition_sweep":{"potentials_v":[0,0.1]},"page":{"limit":1,"detail":"full"}`。从首行的同级结果取 `next_cursor` 作为下一页的 `page.cursor`。逐项核对电位标尺及温度。若 `che` 或 `potential_response` 与物种、反应步的温度不一致，`sweep_electrochemical_temperature_mismatch` 会阻止等温扫描。返回原始热力学校正统一温度后移除旧游标。仅在 CHE 变温扫描中使用逐温度给出的完整物种和势垒数据。

用 `vasp_electrochemistry_derive_label` 核对 v4/v5 标签时，逐项检查 `reaction_bookkeeping_result` 和 `correction_accounting_result`。物理分量标识 `component_ref` 忽略首尾空白。电子和质子条件位移由程序计算，零位移也占用对应分量。若提示 `automatic energy component` 或 `energy_component_counted_more_than_once`，回查基准能、态修正与反应修正的实际覆盖范围，去除重复项后重新生成标签。保留原始来源标识。

固定电荷 CHE 比较先确认基准态与目标态各自的电位标尺。以消耗为正时，每个反应的电位项为 `n_e ΔU_SHE`，pH 项为 `n_H kT ln(10) ΔpH`，单位为 eV。两个端点分别换算 `U_SHE = U_RHE − kT ln(10) pH/e`。理想模型中，固定 RHE 电位且电子与质子等量时，两项的 pH 依赖相消。界面的充电、吸附和溶剂响应会改变这一关系，参见 [Groß 对两种电位标尺的讨论](https://hiu-batteries.de/publications/reversible-vs-standard-hydrogen-electrode-scale-in-interfacial-electrochemistry-from-a-theoreticians-atomistic-point-of-view/)。

v5 标签可用同一来源的扰动核对 `uncertainty_result.source_responses`。例如在 298.15 K 消耗一对电子和质子，参考态固定，令目标电位和 pH 的同源载荷分别为 +0.01 V 和 −0.20。RHE 目标的能量响应为 +0.01000 eV，SHE 目标约为 −0.00183 eV。用同样的偏移重新推导标签，相减可检查响应符号。`standard_uncertainty` 取非负值，未知来源不能当作零，`scientifically_calibrated=false` 表示未做实验校准。

下例用两个基准能相同的教学态检查标尺与取值范围。换成实际目录后通过 `chem_compute_call_tool` 运行。在 0 V、pH 为 0、7 和 14 时均应并列，0.2 V 上界应保留。这里的零容差用于验证代数关系。实际比较按计算误差设定容差。

```json mcp=vasp_task_family_check case=che_rhe_closed_bounds
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/project/04_分析","task_family":"slab","surface_phase_diagram":{"baseline":{"reference_ref":"H2-300K","surface_ref":"model-surface","method_ref":"fixed-charge-PBE","solvent_ref":"vacuum","temperature_k":300,"potential_v":0,"ph":7,"potential_scale":"RHE"},"potential_scale":"RHE","potential_bounds_v":[-1,0.2],"ph_bounds":[0,14],"tie_tolerance_ev_per_angstrom2":0,"phases":[{"id":"clean","source_ref":"example-clean","electrons_consumed":0,"protons_consumed":0,"reference_ref":"H2-300K","surface_ref":"model-surface","method_ref":"fixed-charge-PBE","solvent_ref":"vacuum","temperature_k":300,"energy_model":"fixed_charge_che","exposed_area_angstrom2":10,"reference_surface_free_energy_ev":0},{"id":"H*","source_ref":"example-H","electrons_consumed":1,"protons_consumed":1,"reference_ref":"H2-300K","surface_ref":"model-surface","method_ref":"fixed-charge-PBE","solvent_ref":"vacuum","temperature_k":300,"energy_model":"fixed_charge_che","exposed_area_angstrom2":10,"reference_surface_free_energy_ev":0}],"conditions":[{"potential_v":0.2,"ph":7},{"potential_v":0,"ph":0},{"potential_v":0,"ph":7},{"potential_v":0,"ph":14}]}}}
```

将 `vasp_parse_phonon` 的 `harmonic_thermochemistry.correction_term` 绑定到对应状态，检查几何、虚频、有效模式数和温度。修正已包含零点能。用 `vasp_electrochemistry_source_context` 确认来源，结合收敛和结构复核后以 `vasp_electrochemistry_bind_state` 绑定回收文件。用 `vasp_electrochemistry_derive_label` 生成反应标签时，勿在反应项重复加入同一状态的振动谱。独立溶剂修正可按来源叠加。导入 `ml_data_freeze_dataset` 时若出现 `harmonic_source_double_count_across_state_and_edge` 或温度不一致，回到原始谱和反应定义重新生成标签，并核对新快照的来源哈希。

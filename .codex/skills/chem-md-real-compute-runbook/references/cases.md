# MD 运行案例与历史审阅笔记

```json mcp=md_engine_aimd_run case=local-qe-nvt-prepare
{
  "project_root": "/absolute/project",
  "operation": "prepare",
  "protocol": {
    "task": "md", "ensemble": "NVT", "thermostat": "berendsen",
    "steps": 2, "timestep_fs": 0.5, "temperature_k": 100,
    "expected_version": "7.6", "method_ref": "qe-berendsen-h2",
    "geometry": {
      "symbols": ["H", "H"],
      "positions_angstrom": [[2.5, 3, 3], [3.45, 3, 3]],
      "cell_angstrom": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]
    },
    "method": {
      "engine": "qe", "cutoff_ry": 35, "density_cutoff_ry": 280,
      "kinds": {"H": {"mass_amu": 1.008, "potential": {
        "path": "H.upf",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
      }}}
    }
  }
}
```

## 本机 CP2K Quickstep 与 Quantum ESPRESSO PWscf

本机 CP2K MD 的首段和续段均检查预期末步。若引擎生成 `aimd-1.ener`，回执的 `ingest_segment.thermo_path` 会自动带入这份能量表。用 `frame` 读取同一步的 `temperature_k`、`kinetic_ev` 和 `cp2k_conserved_ev`。缺少能量表时保留已有结构与力，不用初始温度代替观测值。能量表与轨迹步数、时间或势能冲突时，用同次运行的完整文件复核。

本机 CP2K MD 每个积分步都应有输出。新段从 0 开始，续段从父步或经核实的下一步开始。即使末步正确，中间缺步仍会得到 `output_unverified`，旧回执回放也会复核首末步和帧数。保留原始输出，先核对 XYZ、力、能量和日志，再从前一个完整检查点恢复。重复的粒子坐标或速度段会使检查点不可用，查看 `checkpoint_diagnostic`。Nose–Hoover 链内部的同名段另行核验。

CP2K 恒温示例沿用下方 `local-aimd-prepare` 的 H₂，按本机版本填入 `expected_version`，第二个 H 的 x 设为 0.95 Å。改为 `task="md"`、`ensemble="NVT"`、`thermostat="csvr"`、`thermostat_tau_fs=25`、`temperature_k=100`、`timestep_fs=0.5`、`steps=2`。在 `input_text` 中同时确认 `TYPE CSVR` 和 `&CSVR`。按 [CP2K 7.1 手册](https://manual.cp2k.org/cp2k-7_1-branch/CP2K_INPUT/MOTION/MD/THERMOSTAT.html#TYPE)，仅声明子段时默认类型仍为 NOSE。

执行后核对 `inspection.log.thermostat_type`。CP2K 7.1 的 CSVR 显示为 `Canonical Sampling/Velocity Rescaling`。若报告为 `Nose-Hoover-Chains`、没有类型或与请求冲突，保留原始输出，核对输入和版本后用新 ID 运行。切勿将该轨迹作为 CSVR 接续。

用 `md_analysis_aimd` 的 `inspect_engine_run` 复核 `input.sampling_declarations.thermostat`。`kind_source` 区分显式 `TYPE` 与 `cp2k_default`。`inactive_parameter_sections` 列出的时间常数不参与所选控温。出现 `cp2k_input_output_thermostat_conflict` 时先核对文件配对。旧缓存提示 `parser_refresh_from_segment` 时，用同一组原始文件执行 `ingest`，设置 `replace_changed_suffix=true`，核对重读段的 `thermostat.kind`。

在 `md-engine` 发现 `md_engine_aimd_run` 和完整 schema。用 `prepare` 检查结构及计算协议。素材须位于项目目录内，以 SHA-256 指定基组、CP2K 势文件或每元素的 QE UPF 文件。准备结果中的 `input_text` 可核对 PBE、采样、周期、自旋和打印设置。QE 单点默认固定占据，只有明确选择高斯展宽时才填正数 `protocol.method.gaussian_smearing_ry`（Ry）。对应能量是每胞展宽电子自由能，不能与固定占据或不同展宽混比。单点用 `task="single_point"`，MD 用 `"md"` 并传 `steps`、`timestep_fs` 和 `temperature_k`，固定晶胞优化用 `"optimization"` 和 `steps`。这里的温度用于 NVE 的初始速度。小体系、单线程和最多 20 步用于验收与故障诊断。基组、赝势、截断、电子态及采样适用性须按科研目标核对。

**QE 固定胞两位点的 k 点复核。** 在已有 `md_engine_aimd_run` 的 `operation="status"` 请求中加 `qe_gap_scan`，填写正数 `tolerance_mev_per_cell` 和按粗到密排列的 `pairs`。每行示意 `{"current":{"run_id":"n2","attempt":1,"receipt_sha256":"<N回执摘要>"},"reference":{"run_id":"b2","attempt":1,"receipt_sha256":"<B回执摘要>"}}`。最后一行 current 必须是所查的 run_id、attempt。每组同网格、固定占据且原生 XML 与 stdout 核对；每一列固定几何、方法和程序，各轴不变稀，至少一轴增加，偏移不变，真空轴始终 1 点零偏移。

读 `qe_gap_scan.rows` 的 `gap_mev_per_cell`（N−B）及 `drift_mev_per_cell`（此组减上组），不要以总能漂移代替。仅当所列配对全可比且至少三组，才用**末三组有符号能差的极差**与容差比较。例：−0.652、−2.304、−0.519 meV/胞，极差约 1.785，在 1 meV 下仍需加密，2 meV 下只满足这段局部检查。`last_three_refined_axes` 仅列实际加密方向，不代表独立检验每个方向或全局收敛。不自动选择位点。缺件或错配时查 `reason` 和各行回执，补齐后重查；无法识别未列入清单的计算。

`mesh_followup.minimum_additional_pairs` 是**按原顺序追加时最早可能满足末三组规则**的配对数下界，不是作业数或误差保证。上例末两组相差 1.785 meV/胞，追加一对仍会保留这两组，所以 1 meV 目标至少再需两对，2 meV 目标在当前窗口不需追加。看 `reusable_tail_rows_1based`（从 1 编号）；先找已有更密网格的同设置两态结果，只补缺失构型，每添一对即重查。真空轴不加密。缺件或错配时先修复，不按缺项猜补算数。

只预览下一对时，在 `qe_gap_scan` 内加 `"preview":{"mesh":[5,3,1],"upf_paths":{"B.upf":"B.upf","N.upf":"N.upf","H.upf":"H.upf"}}`。这是从 4×2×1 加密的示例，不是推荐精度。按末对封存文件名逐项指定项目内 UPF 路径，两态须命中原哈希。读取 `mesh_preview`：仅当 `status="prepared"` 时，将 `current` 与 `reference` 的 `prepare_arguments` 分别原样传给本工具，对照各自 `input_sha256`、输入文本、坐标和 k 点。这是只读预览，不是执行。若缺项目 UPF、原输入不能精确重建或有 VASP 来源映射待保留，查 `reason` 并沿原协议准备，不用其他赝势代替；旧能差仍可查。

若要复用同一对末行输入只改截断，把 `preview` 中的 `mesh` 换成两个明确值，如 `"cutoff_ry":45,"density_cutoff_ry":200`，保留 `upf_paths`。只有一对归档也可传一行；不据此声称网格已收敛。看 `cutoff_preview` 的 `contrast`、`changed_cutoffs` 和两份输入：从 40/200 Ry 到 45/200 仅改 ecutwfc，40/240 仅改 ecutrho，48/240 只能评估联合影响。两值相同于原设置、密度截断不足波函数截断四倍时不生成新计划。以上为示例，不是推荐值。预览的 `baseline_gap_mev_per_cell` 来自原归档，没有新差值。

网格检查不能判断截断误差。`cutoff_review` 标记未测试，给出可复用的末组行号与输入中的 ecutwfc、ecutrho（Ry）。要单独看截断敏感性，在该网格找一对较高截断的同构型记录，保持赝势、偏移及其他方法不变，记录两项截断如何调整。不要混入网格序列。

**已有两档截断结果。** 重开项目后用 `status` 读回四项 run_id、attempt、receipt_sha256。按上文配对格式传 `qe_gap_scan={"axis":"cutoff","pairs":[基准对,对照对]}`，保持 current 和 reference 的构型次序不变，外层查第二对 current；不传网格容差或预览。核对 `rows` 的原始截断、网格、偏移、XML 与输入摘要。仅在 `status="compared"` 时读 `gap_change_mev_per_cell`，即第二对（current − reference）减第一对，不是任一构型总能漂移。两项截断都变时 `contrast="joint"`，不能归因单项。单侧改值、交换位点或换赝势时查看逐行差异和 `reason`。一次对照不是截断收敛证明。

回读 QE 展宽单点，先在 `md_analysis_aimd` 的 `inspect_engine_run` 查看 `log.qe_smearing`；归档后 `frame` 和 `label` 中的 `qe_smearing` 区分输入 `input_degauss_ry` 与输出原文 `stdout.width_ry`。例如 `0.02004` 和 `0.0200` 只在打印精度内相容，不等于两个输入的展宽相同。未核实（`unverified`）时查原始输入或 XML；冲突（`conflict`）时保留诊断帧，核对文件配对后再导出 `electronic_free_energy_ev` 标签。旧缓存提示 `parser_refresh_from_segment` 时按原始文件用 `replace_changed_suffix=true` 刷新。

```json mcp=md_engine_aimd_run case=local-aimd-prepare
{
  "project_root": "/absolute/project",
  "operation": "prepare",
  "protocol": {
    "task": "single_point",
    "expected_version": "2025.1",
    "method_ref": "cp2k-pbe-h2",
    "geometry": {
      "symbols": ["H", "H"],
      "positions_angstrom": [[0, 0, 0], [0.74, 0, 0]],
      "cell_angstrom": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]
    },
    "method": {
      "engine": "cp2k",
      "basis": {"path": "BASIS_MOLOPT", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"},
      "potential": {"path": "GTH_POTENTIALS", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"},
      "kinds": {"H": {"basis": "DZVP-MOLOPT-GTH", "potential": "GTH-PBE-q1"}},
      "cutoff_ry": 280,
      "relative_cutoff_ry": 40
    }
  }
}
```

将示例中的文件摘要换为实际摘要。QE 的 `method` 使用 `engine="qe"`，每个 `kinds` 项提供 `potential` 与 `mass_amu`，同时声明波函数和密度截断 `cutoff_ry`、`density_cutoff_ry`。QE 的 UPF 头可用 `PBE` 或 [QE 定义的完整分量](https://github.com/QEF/q-e/blob/qe-6.6/Modules/funct.f90) `SLA PW PBX PBC`，不能靠文件名确认。单点完成后用 `status` 查看 `qe_force_review` 和电子收敛；`optimization_termination=not_applicable` 不能解读为几何已优化。本机需在 MCP 进程的 PATH 中提供可信原生可执行文件，并声明精确版本。收到准备结果后，向同一工具提交原 `protocol`、`operation="run"`、`execute=true`、新 `run_id` 及 `expected_input_sha256`。证据根由 `CHEM_COMPUTE_EVIDENCE_ROOT` 指定，且应位于源码工作区之外。每次运行使用独立目录、固定引擎参数、单线程和受限的超时及文件大小。

```json mcp=md_engine_aimd_run case=local-aimd-status
{
  "project_root": "/absolute/project",
  "operation": "status",
  "run_id": "h2-scf",
  "attempt": 1
}
```

比较两种 QE 吸附初态，先用 `status.compare_qe_to.kind="configuration"` 核对同网格能差，再按两边 `qe_force_review.atoms[].pwscf_atom_number` 查笛卡尔力（eV/Å）。单点低能或法向力都不能判定弛豫后的稳定性。准备固定胞弛豫时，复用核过的原输入坐标、顺序、晶胞、物理周期轴、UPF 和参数，改为 `task="optimization"` 并给 `steps`。仅在明确指定整原子固定时填 `method.fixed_atom_indices_1based`；按输入行从 1 起数，不是从 0 起的 `atom_index`。检查 `prepare.input_text` 中对应行的 `0 0 0`、其余行自由、网格与偏移；未给则不固定，不推断或替代部分轴约束。此处仅固定占据，弛豫用 `nosym=.true.`，不能假定不可约点数不变。

从另一条连接用 `status` 查询运行。原入口重发同一尝试也只返回已有状态。进程退出未确认时保留原目录并查询回执。已有明确失败的回执时，用同一输入、上次 `receipt_sha256` 和下一个 `attempt` 重试原任务。状态查询发现已发布文件被替换时会撤下导入参数。

接续固定胞 NVE 时先确认父回执有 `checkpoint`。给新 `prepare` 和 `run` 请求加入 `continuation={"run_id":"parent-md","attempt":1,"receipt_sha256":"<父回执 SHA-256>"}`。保持原始输入几何、精确版本、基组或赝势、时间步、方法和显式初速度一致，使用新的 `run_id`。CP2K 用 `EXT_RESTART` 恢复位置、速度和步数。PWscf 用 `restart_mode='restart'`，核对原生 XML、电荷密度、波函数与位置 Verlet 的两个坐标层。PWscf 的 `steps` 是本次新增步数。其检查点位置在下一次力评估之前，因此 `checkpoint.native_step` 比 `parsed_trajectory.last_native_step` 多一步。续段首个力评估须和该检查点的原子顺序、位置、步数与时间相符。把两份 `ingest_segment` 的文件路径解析到各自尝试目录后，按父段在前导入，保留已有 `trajectory_id`。 [CP2K EXT_RESTART](https://manual.cp2k.org/cp2k-2025_1-branch/CP2K_INPUT/EXT_RESTART.html) · [QE restart_mode](https://www.quantum-espresso.org/Doc/INPUT_PW.html#restart_mode)

下面用确定的笛卡尔初速度准备 QE H₂ NVE 对照。替换 UPF 路径和摘要，先核对 `input_text`。显式速度单位为 Å/fs，顺序同原子，工具转换到 PWscf 的 Rydberg 原子单位。提供显式速度时，`temperature_k` 不用于重新生成速度。比较停机续跑和连续计算时，两支应使用同一份初速度。跨引擎各自检查同一方法内部的有限差分、应力符号和原子映射，两套赝势的总能参考点需各自保留。

```json mcp=md_engine_aimd_run case=local-qe-md-prepare
{
  "project_root": "/absolute/project", "operation": "prepare",
  "protocol": {
    "task": "md", "steps": 8, "timestep_fs": 0.5, "temperature_k": 100,
    "initial_velocities_angstrom_fs": [[0.003, 0.001, 0], [-0.003, -0.001, 0]],
    "expected_version": "7.6", "method_ref": "qe-pbe-h2",
    "geometry": {
      "symbols": ["H", "H"],
      "positions_angstrom": [[2.5, 3, 3], [3.45, 3, 3]],
      "cell_angstrom": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]
    },
    "method": {
      "engine": "qe", "cutoff_ry": 35, "density_cutoff_ry": 280,
      "kinds": {"H": {"mass_amu": 1.008, "potential": {
        "path": "H.upf", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
      }}}
    }
  }
}
```

对于仍在运行的本机 PWscf MD，从另一连接用 `status` 查阅已报告的步号，再使用同一输入摘要请求受控停机。该请求只写入本尝试的 `aimd.EXIT`。用 `status` 复查发布的回执，查看 `state="stopped"`、XML 的 `native_exit_status=255` 和实际 `checkpoint`。成功发出停机请求与引擎完成写盘是两个状态。二进制项丢失、摘要变化或末尾没有完整原生证据时，保留能绑定的已评估帧。可以用其几何发起新 run，从步 0 开始并建立新的母轨迹 ID。此做法重新初始化动力学，禁止用来把旧新两段当作连续时间序列。

```json mcp=md_engine_aimd_run case=local-qe-md-stop
{
  "project_root": "/absolute/project", "operation": "stop",
  "run_id": "parent-md", "attempt": 1, "execute": true,
  "expected_input_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
}
```

运行回执将进程退出码、全日志检查和科学资格分别记录。用 `attempt_path` 作分析项目根，把 `inspect_request` 交给 `md_analysis_aimd`。核对输出摘要后，将 `ingest_segment` 放入 `ingest.segments`，以新项目内缓存执行导入。用 `frame` 查力、应力、单位和 SCF 证据。PWscf 重启片段必须带 `qe_xml_path`，因为 stdout 的开头坐标可能仍是旧输入。XML 的 `step` 与 stdout 的能量、力和拉伸为正的规范化应力相互核查。只对已完成力评估的帧做选帧与标注。优化看 `inspection.log.optimization_termination`，并核对末态收敛判据。QE 定胞 `relax` 达步数上限时可能同时输出 `JOB DONE.` 和退出码 3。若失败回执中有 `step_limit` 与 `ingest_segment`，仍可按上述方式导入，按 `parsed_trajectory.last_native_step` 查看已评估几何、SCF、能量和力。末尾坐标或 XML 的 output 可能已是下一试探构型，不得直接与上一帧能量、力配对。CP2K BFGS 将优化步的 SCF 和应力与其原生能量行对齐。短 MD 可核验连续性和字段配对，平衡和采样充分性须单独判断。 [CP2K 2025.1 TRAJECTORY](https://manual.cp2k.org/cp2k-2025_1-branch/CP2K_INPUT/MOTION/PRINT/TRAJECTORY.html) · [QE Dynamics](https://github.com/QEF/q-e/blob/master/PW/src/dynamics_module.f90)

归档已结束的 QE 单点或固定胞优化，先查 `md_engine_aimd_run` 的 `status`。按 `qe_retention.required` 相对 `attempt_path` 保留原文件和子目录：`started.json`、`receipt.json` 和全部 `output_artifacts`，包括空的 `version.log`、`version.err` 或 `stdout.err`。另存原项目根、证据根、运行 ID、尝试编号、回执摘要和准备请求；原位复验依赖相同绝对路径，清单本身不复制文件。只为重开此类状态，不需要未列出的波函数、密度和重复 UPF；用于独立核对试探步的 XML 即使未列也建议保留。不要套用到 MD 检查点或需要恢复波函数的计算。

`integrity` 仅指本次文件核验，不能把 `recorded_state` 当作当前状态或优化已收敛。`matched` 仅列对上原摘要、路径与大小的产物；检查 `missing`、`changed`、`unverified`，不要用集合差判定完整性。缺件只恢复原件，不能补空文件或从别的计算借日志。仍可单独诊断留存的输入和输出，不等同于原回执验证。

若 `status` 报告 `evidence_changed`，先对照 `output_artifacts` 的大小和摘要检查源文件及缺失记录。只有复核通过的回执可交给 `ingest` 和续算。启动记录与回执身份不一致时核对项目根、运行 ID 和尝试编号，保留原目录，不用相同标识覆盖。

本机 CP2K 固定胞 NVT 支持 `csvr` 和 `nose_hoover`，省略 `thermostat_tau_fs` 时使用 100 fs。续算须保持目标温度、控温器及时间常数一致。对照检查点中的 [CSVR 能量及随机数流](https://manual.cp2k.org/cp2k-7_1-branch/CP2K_INPUT/MOTION/MD/THERMOSTAT/CSVR.html)或 [Nose–Hoover 链的坐标、速度、力和质量](https://manual.cp2k.org/cp2k-7_1-branch/CP2K_INPUT/MOTION/MD/THERMOSTAT/NOSE.html)。`RESTART_AVERAGES` 和 `RESTART_THERMOSTAT T` 不能单独证明状态完整。检查 `checkpoint_diagnostic`。已完成轨迹缺少检查点时仍可分析和选帧。恢复需原生状态和续算日志中的 `PARTICLE THERMOSTAT` 确认，未知格式保留为未验证。

上述 2 步示例按同一协议再续 2 步，另用新 ID 连续运行 4 步作对照。分别改用 `nose_hoover` 重复。本机 CP2K 7.1 实测两组对照的最大坐标差均小于 4.5×10⁻⁸ Å，CSVR 末步随机数流记录一致。`checkpoint.thermostat_state="exact"` 表示原生恒温器状态已核对，整条轨迹仍有数值差异。也可将两段均改为 1 步并省略 `thermostat_tau_fs`，本机两种控温器均按默认 100 fs 续到第 2 步。更改温度或时间常数另起新轨迹。QE 的 `berendsen` 不接受指定时间常数，本地位置 Verlet 文件缺少恒温器内部变量，NVT 续接会拒绝。短轨不证明热化或系综采样资格。

`inspection.input.sampling_declarations` 和导入后的伴随证据会保留字面约束与偏置声明。CP2K 报告 `CONSTRAINT`、`RESTRAINT`、`METADYN` 和 `USE_PLUMED`。PWscf 报告 `CONSTRAINTS` 卡、固定笛卡尔分量所涉及的原子和离子动力学设置。波函数、电荷和轨迹的恢复验证限本机单 rank 固定胞 NVE；变胞、外部偏置、约束积分器、硬停机和不同二进制须分别验证。自由能与偏置分析仍需时间对齐的观测量和适用的再加权证据。 [QE INPUT_PW](https://www.quantum-espresso.org/Doc/INPUT_PW.html)

Blue Moon 的 `gradient_uncertainty` 来自约束乘子和几何度量修正后的连续块均值。`relative_free_energy_uncertainty_kj_mol` 假设各窗口独立，先合并同一窗口在相邻梯形中的系数，再传播标准误。首点相对自身为零，缺少块误差时受影响积分点的误差为 null。检查各窗口的独立轨迹、SCF、坐标、约束观测量及原子顺序。`metric_weight_ess` 只反映权重集中度。`ordinary_mean_force_comparison="not_provided"` 表明尚未与普通无约束平均力交叉验证。伞形窗口返回 `evidence_layer="harmonic_bias_window"`，PLUMED well-tempered COLVAR 返回 `evidence_layer="well_tempered_bias"`。

已知要复算的优化步可用 `static_steps` 精确导出，即使原输出没有物理时间。选择前用 `frame` 核对步号、SCF 和原子顺序，避免把优化帧当作 MD 样本。SCF 证据不足时先改选有证据的步或重新回收源日志。

本机续算示例中，先按原生时间轴将所有 `ingest_segment` 导入同一缓存。用 `frame` 查看末个有力和 SCF 收敛证据的步，再以 `static_steps` 选择并发布至新目录。CP2K 7.1 的 NVE 2+2 步实例选第 4 步，QE 7.6 的 14 步位置 Verlet 实例选第 13 步。QE 检查点的下一步坐标尚无对应静态力。读取 CP2K 的 XYZ 并附上清单晶胞，或读取 QE 的晶胞和位置卡。按相同电子结构参数运行独立单点，移除 MD 专有设置，重新导入单帧缓存，传 `label_step=0`、`energy_kind="potential_ev"`、`source_to_label_atom_index=[0,1]` 和全部 `expected_artifact_hashes`。核对下游 EXTXYZ 的母轨迹、eV、eV/Å 及拉伸为正的 eV/Å³ 应力。

QE 高斯展宽单点改用 `energy_kind="electronic_free_energy_ev"`。用 `bind` 核对 `qe_smearing_contract`、`rejected` 及 EXTXYZ 的 `free_energy`（每胞 eV）、`qe_degauss_ry`。按输入精确展宽分批，即使两次输出都打印 0.0200 Ry，也不要合并输入 0.02000 和 0.02004 Ry 的标签。首批混有不同宽度时不会按顺序择一；续批按上次清单的已知宽度核对。旧清单缺宽度时从已核实原文件新建批次。不同批次请分配不同的方法或能量参照标识，不要绕过清单按文件名混拼。

按 [ML 静态标签示例](../../chem-ml-real-compute-runbook/references/methods.md) 的 `native_static_label`，将 `bind` 输出的 `manifest.json` 路径和摘要传入 `ml_train_mlp` 的 `import_aimd`。每种方法分别导入，保留原有 `trajectory_id`、`split` 和对应的 `energy_reference`。再用 `mlp_read_receipt` 的 `inspect`、`section="frames"` 对照静态帧的 `energy`、`forces`、`stress`、单位和 `source.source_sha256`。本机测试每种引擎各导入 1 帧，只验证数据交接。

跨尝试合并时，先用 `md_engine_aimd_run` 的 `status` 重查每次运行。父段、续段、静态标签的 `trajectory_ingest.project_root` 必须一致。用这个目录作 `md_analysis_aimd` 的 `project_root`，将同一条轨迹的 `trajectory_ingest.segment` 按时间顺序传入 `ingest.segments`。它已带运行 ID 和尝试目录。每次单点标签另建缓存，不能拼入 MD 时间序列。单个尝试的 `ingest_segment` 仍相对于 `attempt_path`。若没有跨段回执，先查 `state` 和缺失产物，避免在共用目录中猜测同名输出。

对 `finished` 的尝试，`trajectory_ingest.segment.expected_last_step` 保留原定末步，未预设末步的单点等使用已解析的末个原生步号。旧缓存提示解析器更新时，重新查询 `status`，再按完整分段和 `replace_changed_suffix=true` 重放。该末步只界定文件范围，仍需检查 SCF、优化收敛及采样资格。不能按目标步数为提前停止的轨迹补齐末帧。

```json mcp=md_analysis_aimd case=local-aimd-static-step
{
  "project_root": "/absolute/attempt", "execute": true,
  "request": {
    "operation": "select", "store_path": "aimd.db", "destination": "static-label-input",
    "options": {"static_steps": [1], "static_geometry_format": "cp2k", "converged_only": true}
  }
}
```

用于复核标签时，从同一几何发起新的单点，并保留原始 `method_ref` 和原子映射。绑定输入的力、应力和能量单位以 `frame` 返回和标签回执为准。若优化末帧重复打印，按实际评估的步号选帧。

## 快照 73 既有 AI 审阅笔记，待人工确认

## review:R09 · 周期边界下的扩散分析

MDAnalysis 的 MSD 模块要求轨迹在跨过周期边界后保持连续。文档给出用 NoJump 处理逐帧坐标的示例。

**适用限制**　检查盒子信息、时间顺序和输出间隔是否足以分辨跨界。把每一帧独立折回主晶胞会造成跳变，仅凭展开不能确认已进入扩散区间。缺帧时，一张构型通常无法确定此前跨界的次数。

定位 2026-12-13 / R09 · DOI 未登记

文件 `integration/objects/f7/f7a94b8f550340efe1a5c286a3bd5fa05f0261af12cc104daffc0286e5a3fbf1` · 记录指纹 `866410103bfafef5be796537cad6ea61419f609d15a52cdc4d41461976cd5fa4`

用 `python3 -B search.py --mode lexical --action trace review:R09 --json` 核对绑定来源。

## review:R10 · GROMACS 扩散系数拟合

gmx msd 在指定区间对均方位移做线性拟合，横轴为相对于参考位置的滞后时间。所存版本在两个拟合参数均为 −1 时使用 10% 至 90% 的区间。

**适用限制**　默认窗口未必处于线性扩散区。报告拟合起止、维数和单位，比较相邻窗口并检查长滞后时可用的参考时间数。还需明确跟踪原子还是分子质心。

定位 2026-12-13 / R10 · DOI 未登记

文件 `integration/objects/79/79a725325f29840b3a4018377d560a4232da3f18428974c8acf85d67da20a0ac` · 记录指纹 `c6647f501ab4f845e19a8d20c7e1971081472361e79723e3109f8a3e167895f5`

用 `python3 -B search.py --mode lexical --action trace review:R10 --json` 核对绑定来源。

## review:R11 · 轨迹有效样本数

PyMBAR 的 detect_equilibration 对给定序列估计截断起点、统计低效因子及保留后的有效样本数。示例先剔除初期片段，再对生产段按相关性抽样。

**适用限制**　结果依赖所选可观测量。应比较多个慢变量和独立重复，不能由一个序列的有效样本数推断全系统已达到平衡。

定位 2026-12-13 / R11 · DOI 未登记

文件 `integration/objects/e5/e55eb33d5ef9e218373c06e36e141a564dd7a4fec57fc0c3d5d22a665bf299a1` · 记录指纹 `b5bfaa1441e0e070ad4c216ae562a4580eb7491b31b250f48754e9e698ac9abb`

用 `python3 -B search.py --mode lexical --action trace review:R11 --json` 核对绑定来源。

## review:R29 · 分块均值与误差

gmx analyze 的 -ee 按块求均值。若有 m 个块且块均值为 Bᵢ，文档给出的均值误差平方为各块均值相对均值的离差平方和除以 m(m−1)，并考察误差随块长的变化。

**适用限制**　需有多个有效块，检查块间相关、生产段长度和误差是否稳定。该误差与原始逐帧观测值的标准差含义不同。若另用文档的双指数相关模型拟合，应检查其适用性。

定位 2026-12-13 / R29 · DOI 未登记

文件 `integration/objects/64/648d35a6110412ddc819624b15d4b911a5ca0233b39b7a366cfe7f086b367b14` · 记录指纹 `525ef2f2ea69992726e9b19173394e016801e386edc616a8879f8f3f48c38a88`

用 `python3 -B search.py --mode lexical --action trace review:R29 --json` 核对绑定来源。

## review:R30 · 随机种子与计算平台

PyTorch 可复现性说明指出，不同发行版、提交或平台之间的结果可能不同。即使使用同一个种子，CPU 与 GPU 运算也可能产生差异。

**适用限制**　保存软件和硬件信息、数据顺序、各随机数源和确定性设置。测试时预先说明要求逐位一致还是在数值容差内一致。重复运行可用于估计本机波动。

定位 2026-12-13 / R30 · DOI 未登记

文件 `integration/objects/bd/bd279f95fbed7ad2218d73d53ff88510af641ae8332506be53f22e73c09ce303` · 记录指纹 `35a3f1b328e87bcd6b0a2577bccbbd8ea14585a0e7ae208f805ef5e3deecfd7e`

用 `python3 -B search.py --mode lexical --action trace review:R30 --json` 核对绑定来源。

## review:R32 · 约束警告的根因判断

GROMACS 文档指出，体系因受力发散而不稳定时，LINCS、SETTLE 或 SHAKE 的约束可能首先失效。约束警告本身不能确定失稳起因。

**适用限制**　复核警告之前的构型和能量变化，再查初始接触、拓扑、时间步长和预平衡。不能仅凭警告消失断定体系已恢复。缺少出错前轨迹和输入时，保留原因未定。

定位 2026-12-13 / R32 · DOI 未登记

文件 `integration/objects/27/27a5b32cdc8600f53b0ff6f7d4316d187de17077f9dbbac42f047c1a3c2cc7ba` · 记录指纹 `a0803fe5f238acfd7784eaad78f0b2d168b641eff042e35a3417a55fe0bb1961`

用 `python3 -B search.py --mode lexical --action trace review:R32 --json` 核对绑定来源。

## review:R37 · 轨迹上的可观察量收敛

作者把去相关曲线的平台作为特定可观察量平衡的工作判据，并给出时间尺度分离可能造成表观平台的反例。

**适用限制**　一个量的平台无法证明全部自由度平衡。检查多个起点、慢模和更长时间窗，不能直接把蛋白体系的时长用于电极界面。

定位 Abstract (part 0) · Conclusions · ¶40 (part 41) · Conclusions · ¶41 (part 42) · DOI 10.1038/s42004-024-01114-5

文件 `integration/objects/44/44828251c0e33c8bf0e76f8229f19f86805d123a768c34a1ede8f1345a5db73f` · 记录指纹 `d6b0206307f15134c05857d9fc51475799766bd90919e4e2eadb22d0918be9e7`

用 `python3 -B search.py --mode lexical --action trace review:R37 --json` 核对绑定来源。

## review:R38 · 热导率估算中的取样尺度

稀氩研究中，采样间隔与关联长度共同决定 Green–Kubo 的物理时间窗。加长窗口后不同方向的离散度可能增大。

**适用限制**　分别扫描关联窗口和非平衡体系尺寸。单个估计接近参考值并不足以说明统计收敛。

定位 Abstract (part 0) · 5. Conclusions · ¶55 (part 55) · DOI 10.3390/nano16191241

文件 `integration/objects/2c/2cc9ca4cfb42735af8f8cae024ad189ebb659f8cb9c2902bb4d7804a39c3eb54` · 记录指纹 `c9f20ddfca20e07621f197798698ec95c42535b720596be95f592d2d3662b7d3`

用 `python3 -B search.py --mode lexical --action trace review:R38 --json` 核对绑定来源。

## review:R39 · 偏置轨迹的自由能面收敛

作者把集体变量空间的平均力误差与已探索体积结合，以同时检查采样覆盖和概率估计。

**适用限制**　在所选集体变量之外可能存在隐藏慢模。需要检查独立初态和不同偏置历史下的重叠与差异。

定位 Abstract (part 0) · Conclusions · ¶54 (part 54) · DOI 10.1021/acs.jctc.4c00091

文件 `integration/objects/b7/b7c99f137c0b0ed440e195fb3b139b19390bb62816ebedba254daf6ccc90ecd2` · 记录指纹 `7890369efb2af4ac9feca797ca79c9084a49dbdcc2256b4e97a5fd83cd607c8c`

用 `python3 -B search.py --mode lexical --action trace review:R39 --json` 核对绑定来源。

## review:R40 · 扩散估算方法的同条件比较

论文在给定密度和温度下将超额熵标度与 Einstein–Helfand 和 Green–Kubo 估计随时间的变化进行对比。

**适用限制**　样本方差较小并不保证新体系无偏。需要留出独立状态点，比较长时参考值与不同初态的方差。

定位 Abstract (part 0) · Results and Discussion · ¶11 (part 11) · DOI 10.1021/acs.jctc.4c00760

文件 `integration/objects/98/98002e06a1ae354be35308d6e05adad6d1acffde1c071702a23f4f97bd85ecee` · 记录指纹 `2eeec6e83f6cb843b2fb8f38aeff8d27d4af17b07c37cc0b4583d8ec6fc967e5`

用 `python3 -B search.py --mode lexical --action trace review:R40 --json` 核对绑定来源。

## review:R57 · 石墨嵌锂的初态与构型采样

作者在不同锂浓度和初始分布下用副本交换分子动力学探索构型，讨论石墨堆叠和层间距与锂聚集的关系。

**适用限制**　副本交换产生的构型分布不能直接给出真实时间的扩散速率。需要核对交换统计、目标温度重采样和不同起点的一致性。

定位 Abstract (part 0) · Conclusions · ¶26 (part 26) · DOI 10.1039/d3sc06107h

文件 `integration/objects/c0/c0b4e4a9c01e294788554249a5490993b72cd6923d778d2007064aed6ba85c66` · 记录指纹 `6e879ce241e57533288335361611f0bdf4ae7fe7ef5f62d7f7e7b7fa4fcdf999`

用 `python3 -B search.py --mode lexical --action trace review:R57 --json` 核对绑定来源。

## review:R58 · 受限剪切黏度与体相对照

论文在赤铁矿夹层内比较润滑剂的非平衡分子动力学结果，考察外压与两套力场。受限结果和体相的偏差随条件变化。

**适用限制**　比较前明确间隙、壁面、温控、压力和剪切速率。不能用一个固定修正系数把受限黏度换算为体相值。

定位 Abstract (part 0) · Discussion · ¶24 (part 24) · L-OPLS-AA · ¶32 (part 33) · DOI 10.1039/d3ra06929j

文件 `integration/objects/85/854777c003bc0c6456c188e500053f5e68e412c6b3f0ddcd3be9d8a49adda43e` · 记录指纹 `9af147683d575650885791cceaa2304b6ac18074866303e97eb75921495eb514`

用 `python3 -B search.py --mode lexical --action trace review:R58 --json` 核对绑定来源。

## review:R59 · 离子相关与锂迁移数的参照

该研究按聚合度与浓度讨论锂离子迁移数，并用 Onsager 系数分解不同离子相关贡献。特定体系的迁移数会随浓度改变符号。

**适用限制**　需说明参照系、电解液配方和交叉相关项。只用自扩散系数构造的估计不能直接替代这里的迁移数。

定位 Abstract (part 0) · Quantifying ion correlation contributions via Onsager coefficients · ¶35 (part 35) · Concentration effects · ¶36 (part 36) · Conclusion · ¶37 (part 37) · DOI 10.1039/d3sc01224g

文件 `integration/objects/69/695541dcd2a86c5537b0b601d88fbcdc5c4d59554f6e6738ebf97ba160645826` · 记录指纹 `46ed773d14dadbd1f8ebf3af92a27a7b0a6b23f748049576cdef4dcbacd018f0`

用 `python3 -B search.py --mode lexical --action trace review:R59 --json` 核对绑定来源。

## review:R75 · 甲烷密度的 MD 与 MC 比较中有符号百分差和表值方向不一致

表 4 将 1800 个甲烷分子的两种模拟并列。表头 MathML 的分子为 MD 密度减 MC 密度后乘 100，分母为 MC 密度。按打印值复算，截断 11.4 Å 和 12.5 Å 时分别约 −0.02022% 和 −0.03164%，原列为正的 0.021 和 0.032。24 Å 时约 +0.00532%，与表中的 0.0053 一致。

**适用限制**　保留原列和有符号复算量。舍入会影响末位，不能解释前两项符号方向。是否有意按绝对值展示需核对作者约定。u 按文中 95% 置信区间解读，不能直接当成独立标准差使用。24 Å 仅是该研究的长截断参照。

定位 Methane–TraPPE · ¶62 (part 63) · Methane–TraPPE · ¶63 (part 64) · Methane–TraPPE · ¶64 (part 65) · DOI 10.1021/acs.jced.5c00010

文件 `integration/objects/99/995cb447b157e0c4b162d6fca38efa309c6db5dde47201c94b76aeb1186c397a` · 记录指纹 `952fdcdac97a01118ad2ba9e8254a5bd0f773975bdf35cd989a6b70cc4d262ab`

用 `python3 -B search.py --mode lexical --action trace review:R75 --json` 核对绑定来源。

## review:R83 · 分子模拟轨迹复用需要的元数据与固定拓扑边界

作者把系统、自由度、力场、采样器、软件和边界条件列为解释轨迹的必要上下文。归档时需要保留坐标文件以外的模型、单位和采样信息，并能定位相应输入和软件版本。

**适用限制**　论文的讨论范围以经典固定拓扑为主。反应性模拟另需核验随时间变化的原子身份和拓扑，不能只沿用固定键表。

定位 Abstract (part 0) · Introduction · ¶3 (part 3) · Requirements · ¶7 (part 7) · DOI 10.1021/acs.jcim.4c01301

文件 `integration/objects/0e/0e5b46556f1bf07f55d4eb9d9a2503401272c0d90358cb9adcdf090a7e4e6bf8` · 记录指纹 `4e7232c9df3097de76584e6d6557c0e33b3aecc076a95d4e1fe31e4edc776ac6`

用 `python3 -B search.py --mode lexical --action trace review:R83 --json` 核对绑定来源。

## review:R114 · 硅压缩轨迹的体积、瞬时温压与采样窗口

252 帧各含 10000 个硅原子，首末帧分别约 20.60366 和 11.98151 Å³/原子。后续发布的 LAMMPS 日志采用 metal 单位制，压力量纲是 bar。255 行中三对交界步重复，合并后按顺序逐帧核对晶胞体积。第 150000 步瞬时压力 9.9823158 GPa，窗口平均 9.9641354 GPa。末步瞬时为 19.848996 GPa，窗口平均 19.980312 GPa。首步平均栏未形成有效窗口。

**适用限制**　轨迹无独立步号，6 帧单按体积有多个候选。保留对齐依据与歧义。日志用 MLIP，文件名指向 MTP，具体权重未核实。GAP-18 用于参考晶体优化，随机结构集合另计。未重跑动力学或复算 SOAP，不能从体积独自判别相变。

定位 2026-12-13 / R114 · DOI 未登记

文件 `integration/objects/d2/d2f0b373eeb5807e28faddd53900037f9ccb023ee8806469b4311fe4f225acaa` · 记录指纹 `abd269b113cf19185f677c843a21c73193a3a849fbd403b14cb35be9f7d30095`

用 `python3 -B search.py --mode lexical --action trace review:R114 --json` 核对绑定来源。

## review:R120 · 膜内碳纳米管的转动扩散 · 拟合窗与周期盒尺寸效应

POPC 膜内碳纳米管的面内转角须累计相邻帧的增量。用角均方位移拟合 a + 2Dt，斜率除以 2 得转动扩散系数。文中碳纳米管采用 3 至 7 ns 拟合窗，按 60 至 80 ns 分块估算误差。图 5 固定流体动力学半径 0.72 nm，仅拟合无限盒极限 D₀。

**适用限制**　拟合窗、分块长度与有限尺寸修正依赖具体体系。小盒中镜像距离很短，流体力学以外的作用可能占主导。4 nm 盒的轻微偏低须与均方位移噪声一同评估。不能把转动扩散斜率用于二维平移，也不能据此假定其他盒长无偏。

定位 2026-12-13 / R120 · DOI 10.1021/acs.jpcb.9b01656

文件 `integration/objects/42/42cf64fbc36a0d44f7736a09804b62dcddc8bdd05cb2c26248b96c678429ecc1` · 记录指纹 `675f638593979444a03c6474af1f24cd6e78b84f2edaa09c2d88958578bce37f`

用 `python3 -B search.py --mode lexical --action trace review:R120 --json` 核对绑定来源。

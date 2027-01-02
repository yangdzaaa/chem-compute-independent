# Chem Compute operations and executable examples

## Recover observation and ambiguous submissions

Keep one authorized remote root throughout staging, transfer and recovery.
If a submission disconnects, check `scheduler_submit_outcome_known`,
`scheduler_submission_confirmed`, `resubmission_permitted` and the script
hash, then use `chem_compute_project_reconcile` against the original task.
On a transfer conflict preserve the verified copy and check the source again.
After a cancellation request, `cancel_requested` and `cancel_unconfirmed`
require scheduler reconciliation. Never repeat the request on that evidence.
The same applies to `queue_update_unconfirmed`. A truncated error, a timeout,
or a log quoting a guard message cannot establish that a request was skipped.
Use `only_pending=true` to skip a running job and check each batch row.
Read `observations_by_job` for each requested job. A controller miss can
be resolved by accounting (`resolved_by`). `failed_by_job` lists unresolved
reads in current receipts and all reads in older ones.

```json mcp=remote_job_detail case=bounded_reconciliation
{"server":"remote-cluster","tool":"remote_job_detail","arguments":{"target":"my-cluster","job_ids":["123","456"],"include_sacct":true},"fields":["jobs.ExitCode"]}
```

Check `reconciliation_required_job_ids` even when the query succeeded.
Compare the controller, accounting allocation and batch step separately
in `exit_code_sources`. A batch step has its own exit code. For
`exit_conflicts`, incomplete reads or `reconciliation_required`, recheck
only the affected jobs read-only with full fields. Check allocation,
WorkDir, submit and start times in the scheduler time zone. Retain
conflicting readings and scientific outputs. Do not resubmit, cancel
or infer numerical convergence from a scheduler observation.
When a preview shows `reconciliation_required_job_ids_count`, use its
cache call with `result_path=["result","reconciliation_required_job_ids"]`
to recover the affected IDs before making another scheduler query.

PBS requires the full server-qualified job ID, the original
`Jobs[job_id].ctime` from JSON qstat as `pbs_ctime`, a matching physical
working directory and authorization. Check the terminal state before any
authorized task-specific scratch cleanup. Verify `cleanup_confirmed`.

Preview an indexed pending-only cancellation with the exact project, task
and job. This preview does not check the live queue or change it.

```json mcp=chem_compute_project_cancel case=pending_only_preview
{"project_root":"/project","task_id":"water-sp","job_id":"123","only_pending":true,"execute":false}
```

For an expired, incomplete monitor with `completion_reason=deadline_reached`,
verify the task bindings and recover the same monitor with a new duration in
seconds. Use at least 60 seconds and one poll interval, at most 604800 seconds.
This keeps past events and resumes observation only.

```json mcp=chem_compute_background_monitor case=renew_expired_observation
{"action":"recover","project_root":"/project","monitor_id":"monitor.test","max_seconds":86400}
```

## Use the selected VASP structure

Use `input_path` for the exact structure, including a relaxation's CONTCAR.
Keep it with the intended INCAR and KPOINTS in the project calculation folder.
When generating POTCAR remotely, compare `prepare_stages.selected_structure`
(name, SHA-256 and byte count) with that file. The remote name is POSCAR.
Preview does not upload files. On execution verify POSCAR readback against the
selection before submitting. If the selection changed, inspect the source and
prepare an explicit revision. Do not substitute a sibling POSCAR.

```json mcp=chem_compute_project_prepare case=selected_contcar
{"engine":"vasp","task_id":"slab-static","backend":"remote","target":"test-cluster","remote_root":"/scratch/project","remote_workdir":"/scratch/project/calculations/slab_static_01","task_family":"static","input_path":"03_计算/slab/CONTCAR","execute":false}
```

## 构象优化后还差哪些频率或单点

用户问“已有一批构象结果，还差多少？改介质能沿用哪些？”时，先区分已写输入、已核验结果和活动作业。Gaussian 或 ORCA 的 `visualization_molecular_analysis(operation="conformer_inputs")` 可保留原来的 `selection`、`output_stem`、纯 Opt 路由和资源，用 `parameters.review_only=true` 与 `workload_review` 只读复盘。不要把 PySCF、其他引擎或不同介质的输出算在内。

- `workload_review` 传原来的 `electronic_model`、`geometry_review.rmsd_angstrom`、显式 Opt `sources`（初始候选 ID、engine、level、path），按需传 `spin_tolerance` 和同介质的 `single_point_model`。
- 已有子任务时加 `child_review={max_rmsd_angstrom,sources}`。从优化后候选的 `review_sources.frequency` 或 `.single_point` 复制 engine、level 和优化后 ID，补上同角色 `artifacts` 的路径为 `input_path`、输出的 `path` 或已分析的 `task_id`。固定版本时沿用 `expected_sha256` 和段落信息。不要用初始 ID 代替优化后 ID。
- 若个别优化返回 `optimization_route_mismatch`，先查那一项是否拿错了旧输出。它不参与当前几何分组，但不影响其他同条件代表的频率和单点核销。即使现有代表的 `unverified_representative_jobs` 已空，未决优化仍可能产生新代表，不能把预算上限当作必跑清单。
- `child_inventory` 分项解释，`unverified_representative_jobs` 只列已有代表几何的证据缺口。优化未决时，`additional_job_upper_bounds` 仍包含最坏情形。写出输入不是执行，缺结果不是重投授权；查活动作业与回收状态再安排计算。更换溶剂时用新模型与对应路由重新复核。复用频率只认振动证据，不表示温压、自由能或论文结论已核验。

**只想在已优化的气相结构上比较溶剂单点电子能？** 这是固定几何近似，不是溶液优化、溶液自由能或溶液布居。仅当用户选择此近似时，保留气相 Opt 路由、`electronic_model.environment="gas"` 和原始几何审查；在 `workload_review` 中加 `single_point_approximation="solvent_on_gas_geometry"`，并在 `single_point_model` 中明确受支持的相关方法、基组、`solvation_model="CPCM"` 和命名溶剂（例如 `environment="Water"`）。同一溶剂内按同一计算模型比较。不要自行把全溶液任务降为这个近似。

- `required_child_roles` 此时仅含单点。已核验的气相频率仍可盘点，但不要求补做频率。旧气相单点、另一种溶剂的单点或仅有输入文件均不能抵扣本次单点。先查活动作业和未回收输出。
- 仅在获准准备缺项时，通过 `conformer_inputs` 单独传入已核验代表的 `optimization_source`、图与电子态、资源、同样的两级模型和近似标识，设 `followup_kind="single_point"`，使用新 `output_stem` 避免覆盖旧输入。收到结果后按上面的 `child_review` 回填。不要将该单点与气相频率拼成已核验溶液热化学。

## Local molecular single point

“用 PBE/def2-SVP 算一下气相中性单重态 H₂ 在 0.74 Å 的单点总能量”指定了模型，没指定程序。先核对已有输入、输出、项目约定和授权。如已指定 Gaussian、ORCA 或要求与旧结果可比，不擅自换引擎。若只需读现成输出，不运行新计算。

- 只有 XYZ 时，先用 `structure_check_connectivity(structure_path=...)` 只读查看 `identity_record`。多帧要明确 `frame`；核对来源摘要、单位、元素与顺序、周期性和电荷、多重度声明。缺失或冲突时先问清，不凭连通性推断中性单重态，不擅自去掉周期性。
- 例如确认选用 Gaussian 后，先用 `gaussian_audit_charge_multiplicity` 核对 `charge`、`multiplicity` 和扣除电荷后的 `electron_count`。奇偶相容不证明基态。用确认的方法和基组、SP 路由、电子态及 `source_atom_mapping` 中依次排列的元素和 Å 坐标组成输入文本，交 `gaussian_audit_input(text=...)` 只读预览；不要传 XYZ 前两行或把写文件的渲染当成预览。此时还没有能量结果。
- 研究入口预览的 `needs_information` 不是软件清单。复核原问题里的物种、构型、单位、电荷、自旋和目标，不重复询问已明确的条件。PySCF 不是该入口的自动配方。
- 用 `chem_compute_list_tools(query="分子单点能")` 查候选；通过 `chem_compute_call_tool` 查询 `local-runtime.local_list_python_envs`。工具可见不代表库可用。获准本地运行后，在干净、隔离的绝对工作目录用 `local_run_python_env` 核实所选环境的 PySCF 版本及导入；不自动安装、不绕过受控权限。模型支持、资源和精度合适时才选用，并说明选择理由。
- 将核实的原子符号和数值坐标、单位、电荷、`spin=2S` 作为 JSON 数据随 `args` 传给固定库调用，绝不拼接用户文本为代码。例中两 H 相距 0.74 Å，电荷和 spin 均为 0，可用 `gto.Mole.build(parse_arg=False, verbose=4, ...)`、`dft.RKS` 和明确的泛函与基组。不要把此闭壳层示例套给开壳层。无需为独立分子伪造轨迹。
- 独占新建日志，核对退出码、`solver.converged`、打印结构、模型、总能量和单位，保留版本与日志摘要。若已有 `chem_compute_campaign_plan_followups` 的 `fragments.pyscf`，复用它，并把日志路径、SHA-256、片段摘要和退出码放回原 `handoff.output_files.pyscf` 核对 `printed_input_check`。单点不证明极小值，也不是自由能。

**只预览，不启动进程。** 以明确指定气相 PBE/STO-3G 的中性单重态水为例：核对非周期、O 和两个 H、10 电子，使用用户声明的电荷与多重度（与文件冲突先澄清）。展示来源摘要、帧号及拟用的 PySCF RKS、泛函、基组和单位。若未指定方法且只是想初看能量，AI 可提议 PBE/def2-SVP，说明它比极小基 STO-3G 有更多描述极化的自由度，建议后续用更大基组检查敏感性；有原对照时优先沿用其条件。不要让用户挑执行命令，也不把示例当默认值。

拟给 `local_run_python_env` 的参数只展示、不调用：`env_id` 取上面登记的候选（未核实依赖时标明），`workdir` 为拟用的隔离绝对目录，`args` 为一个字符串的列表，该字符串是 JSON 编码的 `[[element,coordinates_angstrom],...]`，逐行取自 `identity_record.source_atom_mapping`，不改排序。`code` 固定如下，仅适用于该水分子和指定模型：

```python
import json, sys
from pyscf import gto, dft
mol = gto.Mole()
mol.build(parse_arg=False, atom=json.loads(sys.argv[1]), unit="Angstrom",
          charge=0, spin=0, basis="sto-3g", verbose=4)
solver = dft.RKS(mol)
solver.xc = "PBE"
energy = solver.kernel()
if not solver.converged:
    raise RuntimeError("SCF not converged")
print("Total energy (Hartree):", energy)
```

**重开与手动登记。** `local_run_python_env` 的进程回执不是项目任务。先用 `chem_compute_project_tasks(view="results",engine="pyscf")` 核对任务和 `output_identity`（需要时用 `view="full"`）；命中后读原值，不按文件名重复导入。对尚未登记的单份外部 SCF 日志，用 `chem_compute_project_analyze` 传新 `task_id`、`engine="pyscf"`、项目内 `log_path` 和 `analyze_arguments`。其中 `expected_sha256` 取完整原始 stdout 的摘要（保存时不得截断或改行尾），`exit_code` 取原回执，`pyscf_fragment` 从原运行输入取 `atom`（上述 JSON 解码值）、`unit="Angstrom"`、`charge`、`spin`。只有日志没有这些依据时，不猜退出码，不声称已绑定。预览只检查参数；确认登记后 `execute=true` 对照打印坐标与电子态并记录已收敛的 SCF 观察，不启动 PySCF。用 `view="full"` 核对 `operation_results.analyze.analysis_result` 的源路径、版本和实际打印方法；不把外部导入算作新投递或自动验收。

### 优化到谐频

以气相中性单重态水为例，若目标是低成本核查几何和振动模式，可在上述已核验的本地环境运行 PySCF 的 RHF/def2-SVP（不代替用户指定方法）。优化全部原子的笛卡尔坐标时，SciPy BFGS 用 Bohr，返回每一步的 SCF 总能量和解析梯度（Ha/Bohr）。逐步检查 SCF 收敛。用最终几何重新计算梯度并核对优化器退出原因；只达到迭代上限时保留几何和诊断，不判为极小值。

在同一终态和模型上算 `mf.Hessian().kernel()`，用 `pyscf.hessian.thermo.harmonic_analysis(..., imaginary_freq=False)` 投影平移和转动，保留带符号波数与所用质量。非线性水分子应有 3 个振动模式；梯度收敛且三者显著为正才支持该模型下的局部极小值。谐频不是实测峰位，未计算偶极导数就没有 IR 强度。只作峰位示意时可将 `freq_wavenumber` 按 `frequency` 交给 `spectroscopy_broaden_ir`，按全体峰位选择范围，不要假定 4000 cm⁻¹ 足够；缺强度的单位峰高不可拿来比强弱。

### 室温下，两个初始构象是否对应不同极小值，哪个更稳？

先说明温度和介质的假设。气相中性单重态甲酸的低成本复核例：用 PySCF RHF/6-31G*，按 Å 输入 C(0,0,0)、羟基 O(1.34,0,0)、羰基 O(−0.59,1.05,0)、碳上 H(−0.58,−0.92,0)、羟基 H(1.66,±0.90,0)。两种起点分别做上述无约束优化，逐步 SCF 收敛阈值 1e−11 Ha，最终最大绝对梯度分量小于 1e−5 Ha/Bohr。此模型是探索示例，不覆盖用户指定条件。

只有结构时，先用 `structure_conformer_search(write_converged_sdf=true)` 筛选。将返回的 `output_receipt.project_relative_path` 作 `source_path`，把 `candidate_preview_parameters` 补上已核对的多重度、`rmsd_angstrom` 和适用的 `symmetry_aware`，交给 `visualization_molecular_analysis(operation="conformer_inputs", engine="pyscf")` 只读预览。按 `selection.frame_indices` 取 `pyscf_start` 作为优化的起点数据，不是热化学证据。检查关键扭转是否覆盖：例如上述顺序的甲酸用 `preview_scene={"coordinate":[3,0,1,4]}`。若多次起点都聚在 180°，不能据此排除 0° 的构象；先找已有另一构象的计算，没有再补不同扭转的起点。力场能不是量化自由能。

怀疑两个代表帧互为镜像时，不要把反射放进去重。先看 `duplicate_of_frame_index` 与 `duplicate_atom_map` 区分副本或可经正旋转重合的帧。对未标记、无约束、同一立体化学的分子，保留已核实参数并在 `review_only=true, symmetry_aware=true` 下，给 `preview_scene` 传两个代表的 `frame_indices` 和 `mirror_environment`（`isolated_gas`、`achiral_isotropic`、`chiral_or_external_field` 或 `unknown`）。`mirror_review` 在同一组图对称置换下分别给出正旋转、反演加正旋转的全原子 RMSD 与左到右零基映射（按输入预览中的分子顺序）。`mirror_candidate` 只表示在本次距离阈值内仅反射后可重合。起点近似镜像不证明末态；只有在整个模型和所求标量对镜像不变、确认极小值关系后才考虑复用，手性介质、外场或条件不清时分开核查。不要用文件数推断简并度，也不要把镜像伙伴既单列又重复计权。

1. 比较**终态**。按相同原子顺序保留显式氢，核对连接关系、对称等价原子配准后的全原子 RMSD 和 H–C–O–H 二面角（0° 与 360° 等价）。本例只看重原子会漏掉羟基翻转。以下 PySCF 布居入口会直接核对终态构象，已有日志无需预览其他程序的输入。收敛到同一构象的重复起点不增加简并度。
2. 对每个不同终态检查 9 个正振动模式。用 `from pyscf.hessian import thermo`，将上一步谐频结果的 **`freq_au` 而非 cm⁻¹** 交给 `thermo.thermo(mf, modes["freq_au"], temperature=298.15, pressure=101325)`（K、Pa）。读取 `G_tot[0]`（Eh，已含电子能），复核 G = H − TS。只在质量、物种、电子态、模型、介质、温压和热修正一致时对唯一构象做差，分开报 ΔE 和 ΔG。
3. 有虚频先看方向，必要时沿模式扰动并重新优化；有合格几何但无频率时先补该点 Hessian。缺温度但已有完整同态模式、质量、几何和电子能时可重算热项，不必重新优化。近简并或有软模式时检查模型和转子处理的敏感性。两点气相 RRHO 比较不代表溶液或实验丰度。

**从原生日志交给已有布居入口**：目前仅支持一个物种的气相 RHF 闭壳层 RRHO。每个已优化构象单独保留一份终态 `verbose=4` 日志，包含原子表、唯一一次收敛的 SCF、`mf.nuc_grad_method().kernel()`、`thermo.dump_normal_mode(mol, modes)`、`thermo.dump_thermo(mol, results)`。不要把整个优化循环、独立单点或手填 G 值拼成频率日志。只缺模式时优先寻找已有 Hessian 或原始频率文件。日志含机器信息，应留在授权项目内。

用 `visualization_molecular_analysis(operation="reaction_free_energies", engine="pyscf")`；参数沿用 `ensemble_only=true`，本例为 `method="RHF", basis="6-31g*", environment="gas", temperature_k=298.15, reference="1atm", target="1atm"`。在 `species` 下给一个物种，设 `role="minimum", smiles="C(O)=O", atomnos=[6,8,8,1,1], charge=0, multiplicity=1, rmsd_angstrom=0.1`。其 `conformers` 每项从原计算记录带入项目内 `path`、`expected_sha256`、`exit_code`、`degeneracy`（本例为 1）和 `pyscf_fragment`（传给终态计算的 `atom, unit="Angstrom", charge, spin`，不是起始几何）。核对每项的 `segment`、`reason` 和有效项数，`partial` 只代表已接受子集。原生 G 表仅印至 0.00001 Eh，两项相减的舍入误差可达约 0.0263 kJ/mol。不要将小于该尺度的差异解读成可靠排序。

**只改温度，例如 298.15 → 320 K**：在上述布居请求中保留全部已核对的日志、终态和简并度，设置 `temperature_k=320, recompute_rrho_at_temperature=true`。仅适用于同一气相 1 atm 参考与目标、天然丰度质量、相同电子态与模型。每个构象先用 ASE 刚性转子谐振子模型从正频率、几何、电子能及转动对称数回算原温度 H、G，核对打印精度，再用目标温度计算热项。检查 `observed_temperature_k` 和 `printed_g_hartree`（来源）与 `recomputed_rrho` 和 `g_hartree`（重算）的区别。无需重新优化、SCF 或 Hessian。源条件无法复核时查质量、频率、对称数与标准态；不要把原表改标签或拿筛选帧出现次数当简并度。结果是模型估计，不是实测。

### 从振动模式到红外强度

“水的哪条红外带最强？”不能只看频率。对上面的孤立中性水，可用同一 PySCF 模型做双谐近似：势能取二阶，偶极矩取一阶。要求实际计算 IR 强度时不要用等高曲线代替。

1. 使用同一终态、原子顺序和质量。PySCF 的 `norm_mode` 已含质量因子，不再除以质量平方根。沿每个模式在固定坐标系中用 `x ± h * norm_mode` 位移（x 用 Bohr，h 用 Bohr·√u），不重新优化或转轴。分别收敛 SCF，用 `dip_moment(unit="Debye", verbose=0)` 取总偶极三分量。显式关闭这项打印以免混入 JSON。
2. 用中心差分求导，分母为 `2 * h * BOHR`（`pyscf.data.nist.BOHR` 为 Å/Bohr）。三个分量的导数平方和单位为 D²/(Å²·u)。例中比较 h=0.002 与 0.001。弱峰需看绝对误差，步长敏感时先检查 SCF 精度。可用 [ASE Infrared](https://docs.ase-lib.org/_modules/ase/vibrations/infrared.html) 独立对笛卡尔力和偶极作差分核对模式及强度，输入力为 eV/Å，偶极为 eÅ；其 `intensity_prefactor("km/mol")` 可换算积分强度。这不是独立电子结构方法或实验验证。
3. `spectroscopy_broaden_ir` 接收峰高。用相同半高全宽时，可除以最大非零强度，按模式一一传 `frequency` 和 `intensity`，显式保留零强度，纵轴标为相对强度。全零时不归一化。宽度不同则不能直接用积分强度代峰高。区分离散强度与重叠后曲线峰高，说明模型、质量、未缩放谐频和展宽设置。

**复用已存的 PySCF 正负位移偶极，不再算电子结构。** 仅有优化结构和波数（即使还有 Hessian）不能求红外强度。先查原始积分强度、带单位的偶极导数或以下成对偶极。都没有时，可只传不带 intensity 的峰位给 `spectroscopy_broaden_ir`，注明 `missing_intensity_unit_height_preview` 是等高示意；不要将真实强度和占位值混画。若需补算，只补缺的偶极响应，保留每次 SCF 收敛与计算条件证据。

已有下列三件套时，用 [ir_from_dipoles.py](../scripts/ir_from_dipoles.py) 复核。不是任意引擎日志解析器。先查原始回执，确认同一孤立分子、同级同态同原子序、无约束收敛末帧、同质量、固定坐标轴，且所有位移 SCF 成功。文件摘要绑定不能替代这些核查。

- 末行是 JSON 的优化记录：`method,basis,charge,spin,converged,initial.atom,final_A,masses,frequencies_cm1`。初始 atom 仅用于原子数；末帧坐标 Å、质量 u、波数未缩放。
- PySCF 数值 `.npy` Hessian，形状 (N,N,3,3)，单位 Eh/Bohr²。
- 偶极 JSON：`inputs` 为以上两文件原文件名到 SHA256 的映射；`rows` 每模式包含 `mode_1based,wavenumber_cm1,q`（原始 norm_mode）及 `values` 数组。每项含 `step_bohr_sqrt_u,plus_D,minus_D`，后两者各三分量；至少两个不同正步长。脚本重算导数而不采信缓存强度。

把已核三文件原样置于授权干净工作目录；用现有 `local_run_python_env` 选有 PySCF 的环境，code 只传已审核的上述 Skill 脚本全文，不加载项目代码。args 仅一个 JSON 字符串，字段 `log,hessian,dipoles` 取三个本地文件名，`sha256` 为三文件名到原回执摘要的映射，`model` 为原方法记录中的 `method,basis,charge,spin`。检查退出码与 stdout 未截断，失败按提示复核缺项、模式混合或步长敏感性，不按排序凑对。保留返回的 `lines`（cm⁻¹、km/mol）和来源，直接将 `peaks` 传入 `spectroscopy_broaden_ir`，统一半高宽、覆盖所有峰位；`spectroscopy_export_xy` 导出的是相对曲线，另记展宽与单位，不是实测吸光度。

**两构象已有频率与偶极，想对比强度而非各谱归一。** 逐构象按上述方式复核，给脚本显式传相同正数 `fwhm` (cm⁻¹)。保留原始 `lines`；将每次返回的 `broaden_arguments` 原样交给 `spectroscopy_broaden_ir`，仅另补两边相同的 `x_min,x_max,step`，不要再改线宽或把 km/mol 当峰高。脚本将面积除以 FWHM × √(π/(4 ln 2)) 得到高斯峰高；保留相同纵轴和足够宽、足够密的网格，复核每条曲线积分与所含强度之和。导出 XY 后以完整四边框叠图。标明模型、波数与展宽，纵轴为强度密度 (km/mol)/(cm⁻¹)。没有布居权重，不从文件数推简并度。

**只有 SMILES，想追溯一支键伸缩峰。** 先按原子序、键连接、构象、方法、电荷/自旋和环境查找已存优化末帧与模式，不能仅凭 SMILES 认领。没有记录才从 `structure_conformer_search` 生成候选并按上文验证极小值。重开项目后若已有下述单模式格式的 `log,hessian,directions`，沿用这三份摘要和 `model`，在同一脚本参数中添加 `plan_dipoles` 对象。其 `bond` 是核实过的末帧原子下标对（零基，可取同源 `stretch_review.left.bond`），`steps_bohr_sqrt_u` 是两档不同正步长（如 [0.001,0.002]，须复核数值稳定性）。键不唯一先明确目标，不猜模式号。已有完整或部分选定模式偶极时，同时传 `dipoles` 和对应摘要；仅收录已核验同级同态收敛的三分量，缺失方向填 null。

**O–H 换成 O–D 后会移多少？** 若有同一无约束极小值的 PySCF 末帧记录（含 `initial,final,masses,frequencies_cm1`）、原始 Hessian 和全精度方向，复用上述脚本的 `log,hessian,directions,model,sha256`，只加 `isotope_stretch`：`bond` 是核实过的两个零基原子索引，`atom_index` 是其中要换质量的核，`target_mass_u` 取有来源的同位素质量（u，例如用 RDKit 元素表核实氘质量），`unconstrained=true` 须有记录支持。不带偶极或缩放选项。原质量以存档为准；元素平均质量不是纯同位素质量。固定几何和电子 Hessian，重算质心与平动转动投影。按同一键伸缩投影和方向绝对重叠核对 `left,right`（模式号从 1 起）；`delta_frequency_cm1` 为新减旧，未缩放。不按频率顺序配对。非正频率、方向不符、混合或相邻模式过近时复核原始模式子空间；脚本的 1 cm⁻¹ 隔离检查不是仪器分辨率。只作谐频候选，不迁移原强度，不以位移证明实验归属。

同位素回放的原件在项目子目录时，无须搬到根目录。在可导入已安装的 Chem Compute 与 PySCF 的受信环境中，以授权项目根为工作目录，不加载项目代码。沿用总控的 `replay_template`：`log,hessian,directions` 和 `sha256` 的键保留完整项目相对路径，不按同名文件替换。脚本经 `ProjectFileStore` 重读、核摘要；遇到链接、越界或原件变化就停止。仅在独立确认无约束后才设置 `unconstrained=true`。

**两构象要完整谐振谱，还缺几次计算？** 对每个独立构象分别用同一脚本及上述 `log,hessian,directions,model,sha256`，给 `plan_dipoles={"inventory":["a.json","b.json"],"steps_bohr_sqrt_u":[0.001,0.002]}`，不另给 `dipoles`。列表是经核实的单模式偶极原始回执（没有则空列表），各文件摘要也填入 `sha256`；不是展宽曲线或峰表。同一模式多份回执先核实整合，禁止混用不同构象。两档步长只是示例。每行 `modes` 给出可交回单模式规划的 `mode`、已有 `dipoles` 文件名及仍缺正负步长。仅对有缺项的行按原步长调用上述单模式规划，无文件则省略 `dipoles`。核对 `missing_single_points`，它只计这套有限差分方案缺的固定几何偶极，不含重做优化或 Hessian。空缺为零不等于强度已通过复核；完整谱还需逐模式检查导数步长稳定性和覆盖，近简并方向需人工复核。不能从部分强峰推断全谱或混合比例。

**两支独立补算的指纹峰，展宽后还能分开吗？** 按下文逐构象核对模式清单和已存偶极。核实同物种、同模型、同介质及不同构象后，可直接给 `spectroscopy_broaden_ir` 传 `project_root`、`computed_ir_files`（两份项目相对路径，原始单模式 JSON 或含 replay、xy 的存档）、统一 `fwhm` 和 `x_min,x_max,step`。不要另传 peaks。更换宽度时仅重建线形，不重算量化。检查 `spectra` 的来源、原波数、积分强度与 `sampled_area_km_mol`，网格裁切或过疏时先扩大窗口或减小步长。

只交付两条独立模拟线时，可在上述 `spectroscopy_broaden_ir` 请求加 `overlay=true`，将 `overlay_document` 原样交给 `visualization_scientific_plot` 保存，按保存路径重开导出。图例 1、2 按 `computed_ir_files` 的顺序，图注按各自 `source_sha256`、`source_ref`、`spectrum_parameters` 核对构象身份、介质与模型后标注。仅展示两个所选模式的未缩放、未归一、未按布居加权的理论曲线；不含实测和求和线。图例 km/mol 是各选定模式的积分强度，不是纵轴峰高。不与 `equilibrium_scenario` 混用；无绘图文档先看 warnings。

高斯核面积为 1，乘各自积分强度后曲线面积不再是 1；谱线未逐条归一。增大线宽会降低峰高，不改变积分强度。仅做等量假设对照时显式传 `equal_amounts_preview=true`，计算两支线各一份的和并查 `strict_maxima_cm1`。比较不同合理线宽和更细网格；即使两中心间隔大于半高全宽，强峰尾部仍可能掩盖弱峰。这不是全谱、实测可见性或构象丰度。

**用已核对的两构象气相布居做条件预览。** 仅在有理由采用热平衡或明确做假设对照时使用。保留上文 PySCF 气相 `reaction_free_energies` 原请求的 `parameters`（同一物种、两个不同极小值、各自显式正整数简并度）和完整结果的 `analysis_id`。简并度或平衡不明时只展示分谱，或说明每个假设如何改变结果。不能据重复文件数或起始帧镜像推断权重。

在上述双文件展宽请求中去掉 `equal_amounts_preview`，加 `equilibrium_scenario={parameters, analysis_id, mode_sources}`。`mode_sources` 为两份已在单模式回执中固定摘要的终态 JSON 项目相对路径（含 final 与 frequencies_cm1）。工具只读重放原热化学日志，按摘要、终态几何和整列频率关联，不按文件顺序或振动编号配对。核查 `equilibrium_scenario.rows` 的 `weight` 与 `weighted_km_mol`；权重已包含简并度，不再乘一次。`spectra` 是未加权单线，合成曲线为 `equilibrium_scenario.xy`，取样不足时先调整网格。假设下的局部极大值不保证实验可见，尤其还缺其他模式强度时。

**指纹区的混合振动。** 先在同法、同态、同缩放下检查候选与两个构象全部邻峰的间距，包括窗口外近邻；统一 FWHM 下半高区间不交仅代表位置上较孤立，不能保证有强度或能分辨。无实算强度不根据等高预览选最强峰。

只知道计算峰的大致波数时，可在上述清单的 `plan_dipoles` 内加 `window_cm1: [下限, 上限]`，使用未缩放波数、两端包含。研究入口对单个整数“附近”暂给 ±0.5 cm⁻¹ 分箱，先确认搜索范围，不能当作实验误差或展宽。保留 `frequency_source` 及原频率日志的摘要，核实同一末帧、模型、全精度模式档案后再查。即便只有一份偶极回执，也先在所有模式中查找：无候选或多候选不计补算数，不选最近。仅一个候选时复核其位移，按 `missing` 中原序 Bohr 结构、原方法和电荷自旋准备缺失的单点，正负方向看 `signed_step_bohr_sqrt_u`。窗口内只有一个模式且所需点齐全时，把返回的 `replay_request` 作为同一脚本的新参数原样重放（不与原计划合并）。以重放通过两档差分检查后的 `lines[].km_mol` 为准，不能将缺项为零当成强度合格。只有需要展宽时才加 `fwhm`（cm⁻¹）。

只想核实某支已检查过方向的振动是否有强度时，可把 `plan_dipoles.bond` 替换为 `plan_dipoles.mode` 对象，保留两档步长。给出同一 `log` 文件的 `log_sha256`（含优化末帧）、`mode_1based`（去平移转动后原始振动序列从 1 起）及 `wavenumber_cm1`（同一行完整未缩放值）。逐构象独立选择，不凭编号跨文件配对。脚本核对来源、原频率和所存方向，近简并先复核；`bond_assigned=false` 不声称是孤立键伸缩。

脚本只读重对角化，按键选择时另筛查孤立伸缩，保留所存方向的符号。按 `missing` 复核每个固定几何片段（Bohr）、步长正负及原方法，不重复优化或求 Hessian。获准后才补缺失的同级偶极单点，不旋转或重排。按 `signed_step_bohr_sqrt_u` 的绝对值及 `field` 把 Debye 三分量交回 `receipt_template.values`，保留 SCF 日志。空清单仅代表已提供数值，不代表通过强度验证；去掉 `plan_dipoles`，用补全回执和更新的摘要按下文复核两档差分。

若只补了**选定模式**的偶极，仍用同一脚本，另给 `directions`（全套 PySCF norm_mode 数值 .npy，形状为模式数 × N × 3）并绑定四份摘要。此时 `log` 是末帧 JSON，包含 `method,basis,converged,masses,frequencies_cm1` 和各含 `atom,unit,charge,spin` 的 `initial,final`（坐标 Å，unit=Angstrom）。`dipoles` 是单个上述模式对象，含 `inputs` 绑定 log 与 directions，`q` 符号须与所存方向一致。核对 Hessian 重对角化与两档差分。输出 `scope=selected_mode_only` 表示仅有这一支线，不能冒充完整谱；不同构象须按对应键及位移核对，勿凭相同模式号认领。不同模型、物种或质量不可归因为单纯构象效应。

## Preserve Research Intent Before Project Tasks

Match the operation before selecting an engine. Keep explicit exclusions in the
question. If caller-supplied `steps` conflict with a status read, output analysis,
input preview or selected engine, inspect `requested_operation_conflict` or
`requested_engine_conflict` and correct the steps before proceeding.
For a native ORCA single point, supply the project-relative .inp as
`available_resources.input_path` and specify `engine=orca`. Check that every
stage uses ORCA. A VASP input-only check uses a single preparation preview with
`execute=false`. A queue-only request reads recorded project jobs without
scanning other users. A continuation previews recovery of the named task.
Check the source task, new task ID and any requested NSW before resuming.
For a diffusion coefficient from an existing trajectory, use MSD with the
matching topology, selection, time range and fit window. Check that no new
simulation appears in the plan. For “从已有 GROMACS 轨迹估算 diffusivity，不再启动模拟”,
expect only an MSD analysis step when the required inputs are supplied. If a
new simulation is explicitly requested, verify the simulation precedes MSD.
For metal dispersion versus aggregation on a support, use the site comparison
example in [methods](methods.md). Match the support and reference states before
interpreting the comparison. Missing reference energies remain missing.

For existing Gaussian logs, inspect `analysis_result.thermochemistry` and
`scientific_warnings`. If the thermal correction is absent, retain the SCF
energy and leave Gibbs energy unknown. A completed read only reports parsing.
An explicit queue read or input preview refreshes the observation. Reopening
a local Gaussian or VASP analysis checks the parser input hashes, including
new VASP files. Changed data get a separate plan linked to the original.
Restore missing files or select the correct source before reading a result.

For an existing ORCA output, the plan contains only local analysis. Supply the
project-relative log path. Check the selected FINAL energy in hartree and
source hash. Missing thermochemistry leaves the electronic energy available.
Use [ORCA](../../chem-orca/SKILL.md) for batch or segment checks.

```json mcp=chem_compute_research_orchestrate case=existing_orca_energy
{"research_question":"只从已完成 ORCA 的输出取最终电子能量，不再提交","available_resources":{"engine":"orca","log_path":"water.out"},"execute":true}
```

For an ORCA single point, inspect the preview, then use the same resources
and task with `execute=true`. Set `available_resources.background_monitor=false`
when the calling session will follow the job directly. A verified `prepared`
receipt binds the input and permits submission. A `waiting` response keeps the
job ID. Pass its plan and resume token to `chem_compute_research_continue`.
At `analyzed`, check output identity, integrity, normal termination and the
reported SCF energy. A single point supplies no optimization or frequency check.

```json mcp=chem_compute_research_orchestrate case=existing_gaussian_gibbs
{"research_question":"从已有 Gaussian 日志提取自由能","available_resources":{"engine":"gaussian","log_path":"water.log"},"execute":true}
```

指定只读 DOSCAR 时，传本地目录。核对 `parser=doscar`、`dos_projection=spd`、工作台总量和投影曲线及单文件哈希。投影列不明确时单独读总 DOS，不能推断元素身份或数值收敛。

```json mcp=chem_compute_research_orchestrate case=existing_doscar
{"research_question":"只读取本地 DOSCAR，画 DOS 和 PDOS","available_resources":{"engine":"vasp","vasp_output_dir":"Si"},"execute":true}
```

### 静态转频率前的检查

先用已收回的静态任务预览，按实际输入补齐继承参数的理由。斜晶胞部分固定轴在弛豫和有限差分中可能代表不同位移方向。出现 `cartesian_hessian_differs_from_relaxation_subspace` 时，静态能仍可读取，`submit_next=false` 可保留输入供检查。`submit_next=true` 会在生成子任务前返回 `review_displacement_axes`。先核对研究需要的方向，不自动取消固定或把不同方向的振动当作原自由度的热修正。

```json mcp=chem_compute_project_advance case=frequency_axis_preview
{
  "task_id":"static","new_task_id":"frequency-check","stage":"static",
  "stage_incar_overrides":{"IBRION":5,"NSW":1,"NFREE":2,"POTIM":0.015,"ISTART":0,"ICHARG":2},
  "parameter_reasons":{"IBRION":"仅位移选定坐标。","NSW":"启用有限差分。","NFREE":"正负位移中心差分。","POTIM":"用小位移检查振动响应。","ISTART":"不读取未核实的波函数。","ICHARG":"从原子电荷叠加开始。"},
  "execute":false,"submit_next":false
}
```

### 接续已提交的阶段

推进收到 `status=uncertain` 或 `next_action=reconcile` 时，取 `next_task.task_id` 和相应目录调用 `chem_compute_project_reconcile`，保留原回执，不另建任务。工作流恢复会比对当前计算、目标、目录、父计算和阶段。出现 `workflow_stage_identity_requires_reconciliation` 时核对当前任务，`interrupted_stage_advance_requires_reconciliation` 时核对子任务。确认接续后重新读取子任务的输出，不能沿用父任务回收目录。

For relaxation → static → frequency, first confirm the initial VASP job and
its registered task ID and remote directory. Supply explicit stage parameters
appropriate to the structure and its movable atoms. The example previews the
chain. Replace the example paths with three distinct paths under the same
project. No second relaxation is submitted. “VASP 的几何弛豫结束了，沿用末态先求单点能，
然后求振动频率” uses this same order. If the order differs or a stage is
excluded, do not start this three-stage workflow.

```json mcp=chem_compute_research_orchestrate case=continue_vasp_chain
{
  "research_question": "用 VASP 优化这个结构，完成后接静态单点，再算频率",
  "available_resources": {
    "workflow_id": "surface-chain",
    "max_seconds": 172800,
    "start_on_create": false,
    "stages": [
      {"stage":"relax","task_id":"relax","remote_workdir":"/project/calculations/relax_01"},
      {"stage":"static","task_id":"static","remote_workdir":"/project/calculations/static_01",
       "stage_incar_overrides":{"IBRION":-1,"NSW":0,"ISTART":0,"ICHARG":2},
       "parameter_reasons":{"IBRION":"Hold relaxed coordinates.","NSW":"No ionic updates.","ISTART":"No verified wave function.","ICHARG":"Start from atomic densities."}},
      {"stage":"frequency","task_id":"freq","remote_workdir":"/project/calculations/frequency_01",
       "stage_incar_overrides":{"IBRION":5,"NSW":1},
       "parameter_reasons":{"IBRION":"Displace selected ionic coordinates.","NSW":"One finite displacement calculation."}}
    ]
  },
  "execute": false
}
```

Explicit preview requests such as `只做预览` or `preview only` disable execution
and auto-start even with a previously saved launch flag. For “暂不提交，等我确认”
or “do not submit”, inspect existing results or run a read-only preflight.
Do not resume a saved launch or queued recipe. If the request changes, use
the new instruction to replan and reconcile existing jobs before dispatch.
If a stage was
excluded or the order changed, resolve `vasp_workflow_stage_conflict`
by selecting the intended stages separately. Do not replay the old chain.
For “先不跑，等我的确认后再执行” or “no jobs should be launched”, use
`execute=false` and `start_on_create=false`. These instructions override saved
launch flags. A held preview creates no workflow or resume token. Inspect the
original receipt with `chem_compute_research_list_plans` or inspect a waiting
plan with its token and `chem_compute_research_continue(execute=false)`. After
an explicit change, reconcile existing jobs and replan from the updated request.

With `execute=true` the default saves a workflow. A `created` receipt only
confirms registration. Use `chem_compute_project_workflow` with the same
`workflow_id`, `action=start` and `execute=true` to start it. Alternatively,
enable `start_on_create` on the original execution to launch and observe.
Continue a waiting plan with its resume token. Inspect `progression_status`
and each branch result. An expired or interrupted worker needs reconciliation.
Check the final frequency modes before applying a thermal correction.

At the first project call, read `chem_compute_research_list_plans(project_root)`.
If no applicable objective exists, call `chem_compute_research_orchestrate` with the user's
complete original words in `research_question`, `execute=false`, and the explicit project root.
Persist this before preparing inputs or submitting any task. The canonical source is
`ResearchPlanStore`; never copy the complete research goal into project task authority or create
another JSON ledger. Goal text has a 65536 UTF-8 byte limit and fails explicitly above it.
Summaries have a separate 1024 byte budget; the summary never replaces the original words.

As the current agent, interpret the scope into `scope_manifest`: comparisons, causal relationships,
branches with stable `branch_ref` and `research_question_ref`, questions, depth and required status,
exclusions, `uncovered_scope`, and `blocking_unknowns`. Preserve all unrecognized or unsupported
scope with specific reasons and next steps. Classification is a routing hint. An adsorption route
does not cover dehalogenation, coupling, radical supply/consumption, competing paths or a yield
explanation. Distinguish broad screening from deep paths for a subset; do not expand or shrink
the user's scope. Missing identity, structure, electronic state or conditions are unknowns to
resolve from project evidence, not facts to invent. Methods remain the agent's scientific choice.

Bind each new local task to `objective_ref`, `branch_ref`, and `research_question_ref` on first
prepare/submit. Multi-branch orchestration must explicitly choose the local branch or put these
references on each step. `task_intent` is only a short local purpose and `stop_after`.
Task events feed execution facts back to their branch; job completion, collection, parsing and
local qualification do not answer a branch or complete the objective. Record an explicit branch
review through `chem_compute_research_orchestrate` with the same objective and original goal,
`objective_update_only=true`, `branch_updates`, and `execute=false`. Answered branches require
`conclusion`, `evidence_refs` and no `remaining_gaps`; a user deferral requires `source="user"`
and `reason`. Only update the named branch. User goal revisions retain the same objective and
use `goal_revision_source` to record their source; agent method changes do not rewrite user words.
Request `complete_objective=true` only after all required branches are answered or explicitly
deferred by the user, with no uncovered scope or unresolved blocking unknowns.

After compact, read the objective details referenced in the recovery card before continuing.
In a new session use explicit `project_root` then `objective_ref` with
`chem_compute_research_list_plans`; this reads the goal, plans and linked task cards independently
of the old Codex thread ID. List multiple objectives separately and choose the requested one.
`plan_details` follows the visible page and status filter. `objective.plan_refs` retains history.
For `has_more`, pass `next_cursor` as `cursor` with the same root, objective and status.
On `research_plan_cursor_stale`, discard the partial list and restart discovery.

```json mcp=chem_compute_research_list_plans case=bounded-discovery
{"project_root":"/path/to/project","limit":10}
```

To inspect a waiting plan, pass its `plan_id`, `resume_token` and explicit `execute=false`
to `chem_compute_research_continue`. Direct continuations default to advance. Queued
continuations advance only with `execute=true`. On `research_plan_scope_revised`, read
the current goal before replanning. On `research_objective_refresh_failed`, preserve
the original receipt and token and reconcile before retrying.
Read recovery never executes or submits. Observe existing jobs first; `submission_uncertain`
requires `chem_compute_project_reconcile` before considering another submission. Reuse saved
`plan_id`, `parent_plan_id`, `resume_token` and `chem_compute_research_continue` for existing
execution; do not create a second research executor. Old unbound tasks/plans remain
`legacy_unbound`; never invent their historical goals.

For a queued local structure screen, `dispatch_limit=0` enqueues without running a stage.
Use the saved plan and token with `execute=true` and `dispatch_limit=1` to advance one stage.
For a stopped queue workflow with plans A and B, use `chem_compute_project_workflow`
with the original `workflow_id`, `action=resume`, `plan_ids=[B]` (the saved ID), and
`execute=false`. Inspect `selected_plans[0].next_call` for B alone. To advance B,
call that `chem_compute_research_continue` with `execute=true`. A subset never restarts
the group: even with `execute=true` on resume, the group action is blocked and returns
individual calls for waiting plans. Keep all other plans paused.
Replaying the same continuation returns its saved result. Inspect the completed screening
stage's `result_summary.ranking` in eV and `selected_candidate_ids`. Pass its unchanged
`candidate_prepare_preview` and one selected ID as `selected_candidate_id` to the candidate
lifecycle. Preserve the input and model hashes. Retrieve a large reply via
`delivery.next_call` with `result_path` pointing at the relevant stage's `result_summary`.
An old digest-only receipt cannot supply the structure. Recover the original preview or
run a fresh local screen if it is missing or expired. `ase.emt` and `local.mlip` rank
candidates within one model. Neither establishes DFT convergence.

After an interrupted submit, cancel or queue adjustment, call the project reconciler
with the same project and task. A Slurm submit receipt identifies the allocated job.
Queue acceptance, current settings, and terminal accounting are separate observations.

Check `chem_compute_authority_status` in the session that will run the task.
`not_required` is expected in assist mode. In controlled mode verify that the
decision resolver and the execution store are ready before changing state.

```json mcp=chem_compute_authority_status case=execution-context
{}
```

For a controlled domain sequence through `chem_compute_call_tool`, put
`execution_binding` alongside `server`, `tool`, `arguments` and `decision_context`.
Use a single call per action. Keep the same attempt, authorization and input identity,
and set the appropriate action kind and action ID for each step. On binding drift
compare the stored attempt to the original input before proceeding. If an older
client created multiple attempts, reconcile those records before trying to submit again.

Only top-level `execute=true` requests submission. A top-level or nested
`dry_run=true` keeps `chem_compute_project_submit` in preview.
Pass the complete `input_identity` from
preparation as `expected_input_identity` when pinning the version. If it
differs, check the task and its inputs before continuing. A submit preview
also checks for an existing run. On `submission_reused=true` continue that
run via `next_action`. On `next_action=reconcile` resolve the original attempt
first. If the connection drops during dispatch, null execution or side-effect
flags mean the outcome is unknown. Never infer that the job was unsent.
Neither response grants permission to submit again. Use a separate
task for a changed calculation.

Remote VASP preparation returns `prepared` and `can_submit=true` once staging
and the submission preflight agree. The nested scheduler dry run stays
`planned`. No job has been sent. A mismatch (`prepared_vasp_input_readback_changed`)
requires checking the staged files and preparing again before submission.
Use one spelling of each INCAR tag per source. Give each override a Chinese
reason in `parameter_reasons`. A restored NEB task uses the image tree for
default output analysis. Retain the image-level diagnostics when endpoint
outputs or convergence evidence are absent.

For a prepared remote bundle, check `readback_verified` and the per-file
byte counts and SHA-256 digests. `remote_input_staging_not_verified` blocks
dispatch even when the visible checksums match. Inspect the execution record
for a missing, truncated, timed-out or nonzero transport receipt. If dispatch
never began, use the same prepared task and verify the existing directory
against the complete input set. Preserve conflicting files. An interrupted
retained upload needs a matching readback before the next file can proceed.
New VASP staging directories are private. Existing directory permissions are preserved.
Repeated file digests, conflicting byte counts and malformed reuse markers require
a fresh check against the prepared inputs.
On `output_manifest_*` errors compare the declared source and destination,
byte count and SHA-256 for every file. Keep conflicting versions separate.
A blocked active version cannot supply results. If the original collection
was independently verified, analyze the retained task again and check the
returned file identities before requesting a new transfer.
If a lease, internal ticket or execution record is damaged, check its project,
target, directory and original authorization before continuing. Keep the
original records intact and never reuse a run ID for a different attempt.
For an SSH fallback already executed under a ticket, replaying an identical
receipt reuses the original record even when it has no task ID. A damaged
log or a conflicting job number requires checking the original submission
before recording anything further.

On a POSIX host configured with an absolute `CHEM_COMPUTE_LOCAL_ORCA_EXECUTABLE`,
prepare a native ORCA `.inp` inside the project with `backend="local"`.
Supply one node, the input's process count, a memory budget, a finite walltime
and a partition label for the shared preparation check. For local execution the
partition label has no scheduling effect and the memory budget checks the input's
`%maxcore`. ORCA runs directly in the sealed run directory. The status has a
`local_run_id` and no Slurm allocation. If the reply is lost, the worker state
is unclear or persistence fails, reconcile the same task before taking further
action. The reconciler only reads local execution evidence and records it in the
task authority. A missing worker and exit receipt leaves the attempt uncertain.
The exit receipt must identify the same run and contain a nonempty primary
output for a successful exit. An invalid receipt keeps collection blocked.
After recovering the original evidence, reconcile before collecting and
compare the output size and SHA-256 with the recorded values.

Preview an indexed restart by its own task ID. A stored child restores its
directory, resource plan and checkpoint identities. Resolve any context conflict
against the child record. A preview does not submit or reserve a job.

```json mcp=chem_compute_project_submit case=recorded_restart_preview
{"task_id":"H2-restart","engine":"vasp","execute":false}
```

```json mcp=chem_compute_project_submit case=local_orca_checked_input
{
  "task_id": "water-local",
  "engine": "orca",
  "backend": "local",
  "execute": true
}
```

```json mcp=chem_compute_project_reconcile case=local_orca_lost_reply
{
  "task_id": "water-local",
  "execute": true
}
```

Poll `chem_compute_project_status` while the process runs. After a successful
exit, collect the verified output with `chem_compute_project_collect`, then use
`chem_compute_project_analyze` to check ORCA's own termination and method
evidence. The exit code reports process outcome. An energy in Hartree or other
scientific result requires a complete native output and the engine's analysis.
After a confirmed failed or timed-out run, `chem_compute_project_recover` with
a new task ID can prepare another run from the verified original inputs.
The parent script approval belongs to its working directory. For original-input,
final-geometry and electronic recovery, let the child generate its own Slurm
script from the resource request, or explicitly supply a newly reviewed script
and matching digest when preparing or submitting the child.
Recovery also leaves the parent's Slurm dependency behind. Pass an explicit
`scheduler_dependency` at preparation or submission only if the new run must
wait for another job. Reuse the returned local and remote paths on retry.

Discover monitoring actions with `chem_compute_list_tools` using
`server="chem-compute"` and `stage="monitor"`. The installed CLI also accepts
`chem-compute project monitor --request request.json` with the same project
arguments. A partial snapshot can include jobs without current observations.
Read the per-task results before deciding which tasks require a new query.
提交或上传回执不明时先核对原任务。作业号、账号、目录或时间冲突时不要重提或引用该作业日志。监控 `partial` 保留已核验帧，只重读失败来源。`resource_fields_available=false` 表示资源用量未知。回收不完整时按 `next_action=collect` 补齐并复核内容。调度终态与数值收敛分开判断。
Keep each array child ID and its original work directory, including non-ASCII
characters. Batch status frames measure payloads in bytes.
For a VASP task, read `job_summary.inspection.scheduler.state` first.
Match the job and directory to `monitor.last_summary.scientific_progress`.
Report `active_max_force_ev_per_ang` and `active_max_force_atom_1based` with
`active_force_trend.recent_ev_per_ang` from up to five complete steps.
For negative EDIFFG include `force_threshold_ev_per_ang` and
`force_to_threshold_ratio`. The all-atom `max_force_ev_per_ang` and
`max_force_atom_1based` include fixed atoms. When the constraint mask or cell
cannot be verified, leave active force unknown and recheck POSCAR, INCAR and
OUTCAR. Flag an incomplete last block and date the last complete observation.
The project overview reports the same bound force under `numerical_evidence`.
A live force window does not confirm final convergence. Static, frequency and
MD steps can report forces without an optimization threshold. If multiple
allocations share a directory, use the individual job receipts to identify
the output before interpreting it. A job leaving the live queue is not a
reason to resubmit. Check accounting and the matching terminal observation.
If a scheduler reply conflicts with the selected site, job or directory,
the snapshot keeps it under `unmatched_job_observations`. Inspect
`scheduler_mismatch` and reconcile that allocation before declaring it terminal.
Slurm accounting can show a cancelled allocation with `exit_code="0:0"`.
When available, `batch_exit_code` reports the separate, uniquely matched
`.batch` step. A zero allocation code cannot override cancellation.
Use the transport source for observation provenance only. Collect partial
outputs for diagnosis and check completeness before choosing a restart.

For an existing Slurm monitor, update the poll interval in place. This example
disables wakeups. Omit `wake_on` to preserve the current notification policy.

```json mcp=chem_compute_background_monitor case=update_slurm_poll
{"action":"update","monitor_id":"monitor.test","project_root":"/project","poll_seconds":45,"wake_on":[]}
```

Keep the original project and thread binding. A settings update preserves the
deadline. A replacement worker can resume an interrupted monitor on startup.
Expiry ends monitoring only. Read the final events, acknowledge their IDs and
verify the scheduler independently before continuing. An explicit stop remains
in effect after restart and leaves the scheduler job untouched.
If a later registration reports `monitor_registration_binding_changed`, read
the current job IDs before reusing the monitor. Requeued jobs need fresh
output. A provisional Slurm start time or earlier convergence in the same
directory does not establish progress. For `cancelled_before_start`, inspect
`scheduler.unallocated_receipt` for the original accounting fields.
Compare scheduler times using `scheduler_timezone`. Status probes use UTC
and full worker snapshots may use `site_local`. Only reuse cross-zone evidence
when the site offset is known and the allocation timestamps agree.
`action="status"` summarizes the stall detector's history as
`trend_sample_counts` per directory. Use `latest_snapshot_ref` or a specific
event ID with `action="snapshot"` to inspect a calculation observation.
Acknowledgement is idempotent and removes handled events from pending delivery.
If the worker exited unexpectedly, use `action="recover"` with the original
monitor ID. A failed worker launch does not invalidate a submission receipt.

提交时同时检查 `call_status`、`result_status` 和 `submission_diagnostics`。模拟回执不登记真实作业。作业号、集群或退出码冲突，传输不完整或调度受理未确认时，`reported_job_ids` 和 `unconfirmed_job_ids` 仅供查询。遇到 `next_action=reconcile` 或 `retry_permitted=false`，先按目标、目录、用户和提交时间核对队列与计费，禁止盲目重投。已明确受理但 `persistence_status` 为 `failed` 或 `unknown` 时，保留作业号并补核记录，重新打开任务后仍需对账。读取缓存还需检查 `source_status`、`source_result_status` 和 `source_diagnostics`。

For one bounded observation across a non-VASP project task, use
`chem_compute_project_monitor`. It performs one scheduler or local-process
observation, keeps the latest parser step and explicit convergence markers
separate from lifecycle state, and returns collection readiness, failure markers,
site identity, and a recovery card. It never resubmits or creates a child task.
Use the returned `next_action` to choose `monitor`, `collect`, `analyze`,
`reconcile`, or an explicit `chem_compute_project_recover` call with a new task
ID. A missing parser marker remains `unknown` and is not treated as convergence.

For the existing local CP2K or Quantum ESPRESSO AIMD runner, pass
`aimd_run_id` and optional `aimd_attempt` to the same monitor. It calls the
native `md_engine_aimd_run(operation="status")` reader once and reports the
bounded tail step, receipt state, checkpoint identity and output-verification
diagnostic. `exit_unconfirmed` means process liveness and exit are both unknown.
A failed receipt can supply `recovery.retry` for the next attempt of the same
run with the exact original protocol and input digest. A
finished or deliberately stopped MD attempt with a usable checkpoint exposes
`recovery.continuation`. Pass it unchanged (including the attempt number)
to `md_engine_aimd_run` with `operation=prepare` and the same physical protocol.
Use the resulting input digest and a new run ID for an authorized run.
If the card is absent, inspect the checkpoint diagnostic and the process state.
QE thermostat state cannot be resumed here. A stopped segment is partial.
Normal termination alone leaves numerical convergence unknown.

重开已登记的本地计算时，用 `chem_compute_project_tasks(task_id=...)` 查看摘要。
若 `next_call` 指向 `md_engine_aimd_run` 的 `status`，只把 `next_call.arguments`
交给 `chem_compute_call_tool`。比对返回的 `receipt_sha256` 和
`next_call.compare_receipt_sha256`；摘要一致仍须确认产物未变；正常完成的计算使用 `trajectory_ingest`。
不符、缺失或 `evidence_changed` 时先核对原尝试，不改用其他尝试的同名文件。
QE 单点从 `qe_force_review` 读能量和逐原子力，按 `qe_boundary_review` 核对分析周期轴。
若旧库周期轴不符，经确认后用返回的 `trajectory_ingest.project_root` 和
`segment` 导入新库，勿覆盖旧库或重新提交。

优化达到步数上限时，`monitor.collection.status=partial_optimization` 表示有可检查的片段，
不是收敛结果。若旧任务卡只提示重试，先用原任务 ID 重新监控本地档案。
按上面的只读 `status` 核对回执、`inspection.log.optimization_termination=step_limit`
和 `ingest_segment`。失败的尝试没有跨段 `trajectory_ingest`；只用该次
`attempt_path` 作 `md_analysis_aimd` 的项目根。优先读取已核对来源的现有库；
若需新导入，先获确认，再将原 `ingest_segment` 单独传入 `ingest.segments`。
从库的 `last_step` 倒查 `frame`，核对原生步号、同帧坐标、能量和逐原子力；
缺项就退到更早的完整帧并说明差异。勿用日志末尾未评估的试探坐标，
勿把电子 SCF 收敛当成几何优化收敛。

For an unindexed CP2K or PWscf attempt, supply a new project task ID and the exact
native run ID. A verified start identity binds the task to the run. An absent
attempt creates no task, and a different task cannot claim a bound run.
If output verification fails, recheck the native attempt before using its
trajectory or checkpoint. The reported native step is a step index. A live tail
step is an excerpt observation, while the published trajectory contains verified
frame indices. Keep simulation time and convergence evidence with the engine.

Use `chem_compute_project_collect` with the bound task ID and explicit file
names from `output_artifacts`. It revalidates the current attempt and records
the selected hashes and existing local paths. Use the returned `ingest_segment`
for trajectory analysis. QE files with native nested paths travel through
that engine handoff. If collection reports changed output, monitor again
before choosing a continuation or using any previously recorded output.

For VASP use `chem_compute_project_collect` with `parse=true` and the verified
artifact names. The compact receipt retains the task and analysis references.
Read `backend` for the calculation location and `source_mode` for the parser
source. A local parse can reuse a remote job's collected files. Check
`files_written` separately. For DOS, follow `details_call` when
`plot_data_available` is true to read the saved curves without resubmission.
If unavailable, check the XML, requested projection and parser warnings.
An observed DOS or parsed NEB path alone does not establish convergence.

For local OpenMM, use a lowercase task ID and pass the original seeds to the
monitor. Call with `execute=false` to get the project's `output_dir` for the
original runner. Set `execute=true` to verify existing checkpoints and bind the
run to the task. Later calls can use the task ID alone.
The monitor checks each completed segment in order against the recorded
checkpoint, trajectory and thermodynamic file hashes. It reports the latest
verified step and time in ps per replica. `checkpoint_chain.status=verified_parents`
confirms the recorded parent links. For older segments, inspect
`unrecorded_parents` and `unverified_parent_end_steps`. Neither proves bitwise
continuation, a live process or ensemble convergence. Missing or damaged segments
and inconsistent parent hashes suppress continuation for the affected replica.
Resume a returned seed with the original
coordinate, topology, protocol and output directory through `md_engine_openmm_run`.
The runner verifies the full checkpoint chain before continuing. Binary
checkpoints require a compatible OpenMM version, platform and system.

Older classical MD tasks may have only saved segment metadata. Verify those
files with the engine before continuing.

To compare saved monitor observations together, pass `task_ids` in the intended
order. Add `execute=true` to refresh the registered local tasks in the same
request. The batch returns compact rows. Read `last_attempt` for newer
observation failures, and refresh the individual task before acting on a stale
recovery card. Missing and unobserved tasks remain visible.
Live rows use only the current call. A failed refresh or failed write marks
that row stale and omits the saved reference and recovery action. Retry the
affected task after checking its input identity or restoring the connection.
Omit execute to inspect the last saved observation separately.
Preserve case in task IDs. For live VASP arrays call project_status with
the indexed child task_ids. Slurm reports the array control directory,
while each child's output must resolve inside its own recorded run directory.
If either identity or the output timestamp cannot be verified, reconcile the
child before treating the data as current. Scheduler completion alone does
not establish electronic or ionic convergence.

```json mcp=chem_compute_project_monitor case=saved_monitor_batch
{
  "project_root": "/path/to/project",
  "task_ids": ["water-local", "cp2k-md"]
}
```

```json mcp=chem_compute_project_monitor case=one_shot_non_vasp_monitor
{
  "project_root": "/path/to/project",
  "task_id": "water-local",
  "include_progress": true,
  "include_logs": true,
  "execute": true
}
```

```json mcp=chem_compute_project_monitor case=local_cp2k_snapshot
{
  "project_root": "/path/to/project",
  "task_id": "cp2k-md",
  "engine": "md",
  "backend": "local",
  "aimd_run_id": "cp2k-md",
  "aimd_attempt": 1,
  "execute": true
}
```

```json mcp=chem_compute_project_collect case=local_aimd_outputs
{
  "project_root": "/path/to/project",
  "task_id": "cp2k-md",
  "artifact_names": ["stdout.log"],
  "execute": true
}
```

```json mcp=chem_compute_project_monitor case=local_openmm_checkpoint
{
  "project_root": "/path/to/project",
  "task_id": "argon-local",
  "openmm_seeds": [11, 19],
  "execute": true
}
```

For local Gaussian 16, configure `CHEM_COMPUTE_LOCAL_GAUSSIAN_EXECUTABLE` with
an absolute executable or site wrapper. Prepare each directional IRC as its
own task using the same checked transition-state geometry and electronic method.
Use an explicit `IRC=(CalcFC,Forward)` or `IRC=(CalcFC,Reverse)` when calculating
the initial force constants. Use a task-local checkpoint with the same stem as
the input. Set the checked CPU and memory resources to match Link 0. Gaussian
reads the prepared `.gjf` or `.com` via stdin and writes a `.log`.

```json mcp=chem_compute_project_submit case=local_gaussian_irc
{
  "task_id": "irc-local",
  "engine": "gaussian",
  "backend": "local",
  "execute": true
}
```

Use `include_progress=true` on `chem_compute_project_status` to see the most
recent directional points. The bounded excerpt can omit early points. Reconcile
using the same task after a lost receipt, then collect the verified log and use
the Gaussian parser for complete directional evidence. Check convergence,
mapped endpoints, and stationary-point frequency evidence before assigning
reactants and products. Forward and reverse labels depend on the mode phase.
Original-input recovery creates a new task for the same direction. A checkpoint
continuation requires a separate checked input referencing the verified checkpoint.
[Gaussian IRC keyword](https://gaussian.com/irc/)

Use `chem_compute_project_tasks` with `view="results"` and `task_ids` for one
read of recorded stages across local and remote tasks. Check each row's backend,
target, process or job identity, and observation time. Use single-task status
or reconciliation to refresh an unresolved row.

When the receipt survived but the task write failed, preserve its job ID and check
accounting against the owner and scheduler work directory. A recorded submission
time also distinguishes reused job IDs. Slurm can reset that time when requeuing.
An active allocation with a different submission time leaves the older terminal
record unresolved for the task. Queue and accounting probes are local to the
task's recorded site. A truncated response leaves reconciliation pending.
Treat a truncated submit reply as unknown even if the visible part is numeric.
When only a UTC submission receipt time survived, a new Slurm binding requires
a valid scheduler submit time within ten minutes of that receipt. This window
does not replace a known exact submission time. A matching job number, owner
and directory can still refer to an older run. Recheck the recorded site
and time on a conflict. Queue outages can leave independent logs readable
while scheduler completion remains unknown.
After a lost submission reply, wait for a complete queue probe before
attaching an accounting row to the task. The same ID in an older accounting
row can belong to a previous run. If the
result is `submission_not_dispatched`, the local reservation proves dispatch had
not begun. A fresh submission can then use the same task. Cancel and queue
adjustment share the same task/job reservation while either outcome is pending.
An active job in the same directory is only a candidate while the submit
receipt and exact submit lock are both missing. Locate the original receipt.
For a separately verified existing VASP job, use adoption with all four
input hashes. Keep other uncertain submissions pending until the receipt
or exact submit lock is available.
For arrays, match `ArrayJobID`, `ArrayTaskID`, cluster, `SLUID`,
`OriginalSLUID` and `Restarts` when the scheduler returns them. A changed submit
time can be reconciled after accounting confirms the same cluster and original
SLUID, a different run SLUID and a higher restart count. Other conflicting
allocations remain unresolved. Inspect `allocation_conflict_job_ids` for
the exact jobs to recheck. Heterogeneous component IDs such as `123+1` can
be adopted and reconciled individually. A verified requeue supersedes the
prior attempt's terminal and output evidence. Recollect results for the
current attempt. Queue adjustments accept a concrete component ID. Project
cancellation accepts a nonzero component after it starts. Slurm cancellation
of component zero affects the whole heterogeneous job. A recorded cluster
or run SLUID must match the current local scheduler before cancellation or
adjustment. If the scheduler cannot affirm the allocation, reconcile before
trying again. A local queue match confirms only the local allocation. The
cancel tool returns `federated_cancel_scope_unverified` when Slurm reports
a federated origin, because cancellation can reach other siblings.
[Slurm heterogeneous jobs](https://slurm.schedmd.com/heterogeneous_jobs.html)
[Slurm squeue](https://slurm.schedmd.com/squeue.html)
[Slurm scancel](https://slurm.schedmd.com/scancel.html)
[Slurm federation](https://slurm.schedmd.com/federation.html)
Continue only the independent items permitted by the batch failure policy.
For `submission_mode="independent"`, set the engine and site on each task
when a batch spans several engines or targets. Each row follows its own
engine preparation and submission contract. Input order controls dispatch.
Leave `scheduler_dependency` unset unless the user explicitly requests a scheduler dependency.
Check parent outputs before preparing a downstream calculation. Do not chain jobs
to enforce submission order or a node budget. Native project arrays use VASP.
Check each preparation and submission result. Missing, denied, uncertain or
blocked preparation never starts a job. An array requires distinct task and
control paths and one scheduler configuration after restoring saved tasks.
The prepare event for the new private control directory (mode 0700) must
identify `array_workdir` as its sole path. Each submission event retains its
child directory. On a control-path conflict, reconcile before retrying.
Large array requests stream the guarded shell group through SSH standard
input. The script sent to [sbatch](https://slurm.schedmd.com/sbatch.html)
retains the individual startup checks. A lost SSH response still requires
reconciliation with the array control lock and each child ID.
For remote VASP a planned scheduler check can accompany real preparation.
Require verified readback, input identity and a passing submission preflight.
Only a separate scheduler receipt identifies a submitted job.
If a concurrent submission wins, reconcile the listed tasks before retry.
For an accepted array, check each child job ID and persistence status.
Keep the top-level `job_id` as the array submission receipt. For monitoring
use the exact element IDs in `tasks[].job_id`. The automatic monitor tracks
these IDs in `background_monitor.job_ids`, excluding their common parent.
Concurrent requests for the same project, target, jobs and thread can share
one monitor. On `registration_reused=true` check its status before waiting.
Reconcile only the children listed in `reconcile_task_ids`.
`monitor_recording_failed_task_ids` means monitor metadata could not be
saved. Check the returned monitor ID and exact child job statuses before
restoring monitoring. Do not submit the array again.
To read a shared array script, pass the child's `array_submission_record_ref`
as `record_ref` to `chem_compute_project_tasks` with `view="full"`.
Verify `operation_results.submit.slurm_script` against the child's
`slurm_script_sha256`. Each child retains its own job ID and input identity.

For VASP, `chem_compute_recommend_engine_settings` passes the selected
`structure_path` and `atom_indices_index_base` to the engine. Verify the
path and hash under `recommendation_result` before previewing a new input
set. See the [structure selection example](../../chem-vasp-real-compute-runbook/SKILL.md#select-the-structure-before-reviewing-settings).

For independent submissions, reconcile each ID in `progress.reconcile_task_ids`
before retrying. An unknown scheduler outcome or an unconfirmed receipt
requires reconciliation even if the reply contains a job ID. With
`failure_policy="isolate"` the remaining independent tasks can proceed.
`"stop"` stops the page at the affected task. Never replay the whole page.

```json mcp=chem_compute_project_batch case=independent_mixed_preview
{
  "submission_mode": "independent",
  "execute": false,
  "tasks": [
    {"task_id": "vasp-relax", "engine": "vasp", "target": "site-a",
     "remote_root": "/scratch/project", "remote_workdir": "/scratch/project/vasp-relax"},
    {"task_id": "orca-relax", "engine": "orca", "target": "site-b",
     "remote_root": "/scratch/project", "remote_workdir": "/scratch/project/orca-relax"}
  ]
}
```

For an unsubmitted task, supply the new primary source with a revision reason.
The old primary entry is removed from inherited input_paths. Supply input_paths
explicitly to change dependencies. A sealed bundle is immutable. If the file
contents changed, prepare a fresh task ID with the revised inputs and original
scientific settings, leaving the sealed run intact.

```json mcp=chem_compute_project_prepare case=revised_orca_input
{"task_id":"water-sp","engine":"orca","backend":"local","input_path":"02_模型/water.inp","input_revision_reason":"Move primary input to the model folder","execute":true}
```

```json mcp=chem_compute_project_reconcile case=scheduler_receipt
{
  "task_id": "vasp-relax",
  "execute": true
}
```

For `submission_mode="adopt"`, use the same ordered task list and the returned
`progress.next_offset`. Existing bindings can be reused from task authority.
An unbound task requires scheduler evidence. VASP batch adoption also requires
the four input hashes. ORCA, Gaussian and MD jobs use their own engine identity
and do not require VASP files. A row may override the batch target and remote
root. Consult `progress.reconcile_task_ids` for conflicting or uncertain
bindings. Use `progress.retry_adoption_task_ids` to repeat the read-only
scheduler verification and local binding for a failed persistence attempt.
In both cases the adoption tool issues no submission. A scheduler receipt
alone establishes no numerical convergence or scientific qualification.
[Slurm sbatch 25.05](https://slurm.schedmd.com/archive/slurm-25.05.0/sbatch.html)
[Slurm sacct 25.05](https://slurm.schedmd.com/archive/slurm-25.05.0/sacct.html)

接管历史 Slurm 作业时，按原回执逐项填写 `expected_job_identity`，例如 `submit_time`、`owner`、`cluster`、`sluid`、`original_sluid` 或工作目录。首次导入使用站点时间，已有 UTC 回执沿用 UTC。已接管任务只复用本地记录时，`live_state_verified=false`。提供预期身份或显式继承授权时重新查询，已绑定提交时间或 SLUID 的作业可据此更新阶段。完成后查看回收建议，失败、取消或超时先复查原因。退出码与完成状态冲突、时间无效或作业身份不明时先对账，禁止重投。确认重新排队后旧标签只留在历史中。

历史记录不授予权限。若需要保留已授权范围，显式给出当前 `project_lease_path` 或 `lease_id` 和 `inherit_lease_for`（例如 `collect`）。撤销、过期、目标变更后重新核对，取消或调队还需要可核对的提交时间。通用 shell 写操作仍需匹配具体命令的票据。

续做摘要的 `authorization_scope.lease_id` 优先显示当前任务绑定。只有新路径而没有已核实的标识时不显示旧标识。原准备计划保留原值供追溯，执行前仍须核实当前操作范围。

```json mcp=chem_compute_project_batch case=adopt_scheduler_receipts
{
  "submission_mode": "adopt",
  "execute": true,
  "failure_policy": "isolate",
  "tasks": [
    {"task_id": "gaussian-parent", "engine": "gaussian", "target": "site-a",
     "job_id": "123", "remote_root": "/scratch/project", "remote_workdir": "/scratch/project/gaussian-a"},
    {"task_id": "orca-parent", "engine": "orca", "target": "site-b",
     "job_id": "123", "remote_root": "/scratch/project", "remote_workdir": "/scratch/project/orca-b"}
  ]
}
```

批量复盘时可在 `view=annotate` 的 `note` 旁加 `labels`（键值均为字符串），只对该计算生效。按阶段、任务族、标签或异常筛选已记录结果。不同条件同时满足，同一字段内任一值命中即可。按 `selection.task_ids` 复核，`total` 是筛选前数量，即便当前页为空也要跟随 `next_cursor`。此操作不读取新的源文件，不执行任何作业变更。

可按 `check_blocked`（见 `blocked_checks`）、`termination_incomplete`、`imaginary_modes`、`sampling_review` 或 `dos_unavailable` 筛选。结合任务目标判断虚频，区分末次 SCF、所选电子能和指定温压的吉布斯能。热化学缺项不抹去已解析的电子能。扩散系数候选值仍须核实拟合区间和采样质量。

按 `sampling_review` 查部分可用或无法估计的结果，查看 `review.observations` 中的 `sampling_status`、`msd_fit_status` 和对应的 `_reason`。检查收敛还可筛选 `not_converged`、`convergence_unverified`、`runtime_error`、`output_incomplete`、`alignment_unverified`、`kpoints_mismatch`。区分 `energy_ev`、全部最大力与活动最大力。弛豫过程中可用活动力除以负 EDIFFG 的绝对值判断还差多少。比值低于 1 也要核实末步完整性和电子收敛。

```json mcp=chem_compute_project_tasks case=review_observations
{"project_root":"/path/to/project","view":"results","review_filter":{"findings":["distance_outside","electronic_failure","partial_collection","reconcile"]},"limit":50}
```

### 分子末态恢复

用父任务的引擎和已回收输出预览。远端任务另传专用项目根下未占用的 `new_remote_workdir`。ORCA 用 `engine=orca` 和对应的父子标识。核对来源和生成文件的摘要后再设 `execute=true`，这一步只准备新输入。

```json mcp=chem_compute_project_recover case=molecular_final_geometry
{
  "task_id": "water-opt",
  "engine": "gaussian",
  "new_task_id": "water-continued",
  "recovery_mode": "final_geometry",
  "execute": false
}
```

### Reusing a recovered task

Pass the current project lease when recovering remote inputs. If an existing
unsubmitted child returns `execution_configuration_changed_check_stale`, run
`chem_compute_project_prepare` on that child with the new `project_lease_path`
and verify the unchanged input hashes. Follow the child card for a submitted
job. Reconcile uncertain submissions first.

For native final-geometry recovery, an identical request reuses the recorded child
after verifying the parent artifact, lineage, and child input hashes. Inspect the
child task card for current progress. If the inputs or requested INCAR settings
change, use a fresh child task and review its recovery report before submitting.
For a VASP relaxation, use the explicit parameter overrides and reasons from
the current request. The recovery report preserves input provenance and does
not establish convergence of the parent or child.

远端 VASP 末态恢复后，用子任务 ID 调用 `chem_compute_project_prepare`。程序会按已记录的四个摘要在子目录原位回读，勿传父任务的本地输入路径。出现 `recovery_input_identity_mismatch` 时先核对恢复回执与子任务记录。已提交的计算从对应阶段接续，按子任务 ID、作业号和目录核实后回收，无需重投。

```json mcp=chem_compute_project_recover case=vasp_relaxation_replay
{
  "task_id": "vasp-relax",
  "new_task_id": "vasp-relax-continued",
  "recovery_mode": "final_geometry",
  "incar_overrides": {"IBRION": 1, "NSW": 60},
  "parameter_reasons": {
    "IBRION": "Use the requested ionic algorithm for the continuation.",
    "NSW": "Use the requested maximum of sixty ionic steps."
  },
  "execute": true
}
```

To set selective dynamics in the same call, add `selective_dynamics_policy`
for a native VASP task with a collected, hash-bound CONTCAR. The MCP prepares
a geometry-only draft in a staging directory and runs local VASPKIT 402 when
the policy fixes atoms. Specify groups with zero-based indices in the collected
atom order, with every atom assigned to one group. The tool preserves existing fixed directions and verifies the full
flag mask and geometry. Inspect `recovery_report.selective_dynamics` and the
child POSCAR digest before submission. A preview has no final POSCAR digest
when 402 is needed. If constraints or geometry verification fails, correct
the policy or recover the original CONTCAR before retrying. An identical
request reuses the saved child after verifying its inputs. This is a geometry
relaxation with a fresh electronic start. For AIMD, use the continuation entry
that preserves ionic state. [VASPKIT 1.5 selective dynamics](https://vaspkit.com/tutorials.html#fix-atoms-by-layers)

```json mcp=chem_compute_project_recover case=vasp_relaxation_vaspkit
{
  "task_id": "vasp-relax",
  "new_task_id": "vasp-relax-constrained",
  "recovery_mode": "final_geometry",
  "incar_overrides": {"IBRION": 1, "NSW": 60},
  "parameter_reasons": {
    "IBRION": "Use the requested ionic algorithm for the continuation.",
    "NSW": "Use the requested maximum of sixty ionic steps."
  },
  "selective_dynamics_policy": {
    "groups": [
      {"name": "support", "role": "support", "indices": [0], "constraint": "fixed"},
      {"name": "remaining", "role": "other", "indices": [1, 2], "constraint": "mobile"}
    ]
  },
  "execute": true
}
```

`00_项目概览.md` is a rebuildable projection. Read any new human instructions there and save
a sourced user revision before refreshing it; preserve all human prose outside the machine block.

## Background Follow-Up

Choose monitor notification policy as the Agent; do not ask the user to choose from a menu.
On submit use `monitor_options` with `notification_profile`, `delivery_mode`, a short `notification_reason`, and a readable `display_name`.
The default profile `auto` resolves to `quiet_science` for VASP and `quiet_end` for scheduler-only monitoring.
`monitoring_intent=short/at_risk/diagnostic/milestones/queue` selects quiet_end/balanced/debug/milestones/queue_watch.
Routine checkpoints, initial SCF progress and one-off identity suspicions stay in the database without waking the chat.
Use debug only for an actual diagnostic task. Use `action=update` to tune an existing supported worker in place,
retaining its ID, deadline, bindings, snapshots and delivery/handled history. Status records the effective policy and counters.
An already-running legacy worker reports `worker_upgrade_required`; do not claim it adopted new behavior or stop it implicitly.
New monitors default to `delivery_mode=auto`. Of the selected events, terminal, convergence, abnormal, stalled,
identity, walltime and monitoring alerts request immediate attention. Progress and milestones queue.
Choose `direct` for immediate delivery of every selected event or `queue` for the original CLI queue.
Pass the mode at the top level on start or update. An update never restarts a job.

```json mcp=chem_compute_background_monitor case=update_delivery_mode
{"action":"update","project_root":"/project","monitor_id":"monitor.test","delivery_mode":"direct"}
```

Direct targets the original active turn (`steered`) or starts a turn in the same idle thread (`started`).
Without a control socket, a matching MCP response within 25 seconds can carry an extra alert text block. Check the original
event IDs before acting. If no message was sent, the worker can fall back to `queued`. Check
`monitor.last_wakeup` for transport, fallback reason and resume warning. For `uncertain`, reconcile on
the bound thread and never resend blindly. Only a fully acknowledged batch increases `wake_count`.
Use `action=acknowledge` with the same project, monitor and only the IDs actually handled.
For a detached workflow's own completion, set `monitor_options.delivery_mode` when creating the workflow.
Check `completion` and the branch results with `chem_compute_project_workflow(action=status)`.
In the original thread, acknowledge the single `completion.event_id` on the same workflow, separately from job events.

```json mcp=chem_compute_project_workflow case=acknowledge_workflow_completion
{"action":"acknowledge","project_root":"/project","workflow_id":"screen","event_ids":["completion-event-id"]}
```

Wake messages start with readable Chinese facts and a next step; retain tool hints and exact references below.
`status` exposes `sampled_count`, `suppressed_event_count`, `wake_count`, `last_sampled_at`, `last_notified_at`,
`effective_notification_profile`, and `latest_snapshot_ref`. Suppression counts cover the most recent retained 10,000
events and include acknowledged events. Pass the latest reference directly to `action=snapshot`. Event snapshot
references from `events` are SHA-256 verified too. After debounce, an event snapshot identifies the confirming sample
and retains the first-observation hash. Read details only when needed, then acknowledge handled events. A
`scientific_converged` event confirms the supported
monitoring criteria, not formal result qualification; terminal notifications with unknown convergence need output review.

## Project Material Layout

For MCP-managed projects, keep the existing project root and use only these local top-level names:
`00_项目概览.md`, `01_资料`, `02_模型`, `03_计算`, `04_分析`, `05_成果`, `06_脚本`, `回收站`, `.chem-compute`.
Keep literature PDFs in Zotero; save references/links in `01_资料`. Use readable system/purpose names,
model versions under `02_模型/<system>/版本01`, sibling runs under `03_计算/<system_purpose_01>`,
and sibling analysis versions under `04_分析/<object_purpose_版本01>`. Tables delivered to the user default to XLSX.
Supply the stable `display_name` and English `remote_name` on first prepare/submit; reuse their database binding.
Remote projects use `calculations/<english_run_01>`, `analyses/<english_analysis_01>`, and `exports`.
Place native input/output files directly in the run; no engine/projects/campaign nesting or role wrappers.
All directories including hidden ones must fit three levels below the project root; reserve level three for
model versions, NEB images and real dependencies. Use recover/advance for new sibling runs and inherit only required files.
Task identity is stored separately from the display path; prepare/staging retries reuse the binding, and two tasks cannot
claim the same target and remote calculation path. Collect directly into the bound run without `collected/`, date or UUID
wrappers; reuse identical bytes, preserve conflicts, and keep temporary observations separate.
For reorganization, use the existing project_tasks `view=layout/organize` and its mapping preview, legacy import,
reference update and resumable database journal. Preserve human overview content and historical evidence.
For a remote move, preview `remote_layout_moves` with the exact target and root. Use
disjoint source and destination directories under the same project lease. Both paths
must be idle. The first pass inventories the source. An existing destination is
eligible for recovery only with the matching saved inventory on that site.
After an interrupted move, retry the same mapping. Inspect `moves`, `inventory_status`
and `takeover_complete` before relying on the new paths. Preserve conflicting paths
and reconcile any changed bytes, missing ownership evidence or incomplete scan.
Move retired local project material to `回收站/<date_purpose>/...`; never empty it or discover it as an input.
Archive and verify deep retired trees when necessary. Keep active job/monitor paths stable and list pending moves.
Do not report takeover complete while unresolved material or pending moves remain. Reorganization is performed only
when requested; program development uses isolated samples rather than moving the user's live projects.

## Updated User Authorization

The user's latest applicable instruction can revise an earlier authorization. Natural-language authorization in the conversation is sufficient for ordinary work; a ticket records it and cannot overrule it. Do not ask again for an adjustment the user has already authorized. Distinguish an explicit user limit from a resource choice or conservative default previously selected by the agent. Update only the dimensions the user changed and retain the remaining scope.

If the user delegates flexible node/core selection according to idle capacity, choose a suitable bounded configuration from actual scheduler availability and record the selected ranks, nodes, partition, memory, walltime, and concurrency. Do not keep an obsolete CPU/partition cap solely because an old ticket contains it. Permission to change only a partition while retaining an explicit CPU cap does not remove that cap. Ask a focused question only if the conversation leaves a material part of the change unresolved.

For MCP, use the existing `authorization_create_project_lease` with a new unique `lease_id` and the updated scope, then pass the returned `lease_path` explicitly as `project_lease_path` on subsequent calls. Preserve the previous lease and its execution evidence, do not edit an existing lease, and do not derive an operation ticket for ordinary project work. Automatic discovery alone may select the wrong lease when several coexist. Encode supported machine-readable budgets with keys such as `nodes<=1; ntasks<=104` and a walltime value like `00:30:00`; those numbers are examples, not defaults or authorization. Keep structured limits consistent with the latest scope. If MCP cannot express the already authorized adjustment, ordinary work can use the authorized direct route and record the discrepancy. This does not bypass an operating-system/site access denial or a required `controlled` scientific gate, and does not itself authorize cancelling or resubmitting an existing job.

## Controlled Authorization Packet

For `controlled` work, require a durable authorization record with:

| Field | Requirement |
|---|---|
| purpose | Why this run is needed |
| operator | Human/operator identity |
| code version | commit or explicit working-tree state |
| runner profile | local/remote/cluster target |
| allowed commands | exact commands or templates |
| resource budget | walltime, CPU/GPU/node/storage limits |
| expected artifacts | files and roles |
| stop condition | budget, safety, error, or scope cutoff |
| audit destination | registry or authorization record |

Use `chem-authorization.authorization_create_ticket`, `authorization_check_ticket`, `authorization_side_effect_preview`, and `authorization_record_execution` when required by the controlled execution contract. For ordinary project work, follow the router's project-scope authorization flow. For bounded developer validation, follow the current repository developer authorization and isolated-directory protocol; neither case requires inventing a second manual ticket.

## Cross-Engine Lifecycle

For Gaussian `chem_compute_real_run_preflight`, provide the actual task
`manifest_path` and required task references in `preflight_arguments`.
Setting `include_remote_environment=false` skips live module and scratch checks.
An offline pass does not authorize a launch. Treat a partial, blocked or ambiguous
preflight as incomplete.

After `chem_compute_real_run_submit`, check `scheduler_submission_confirmed` before
monitoring the exact returned ID. A Gaussian `REVIEW` with a confirmed ID can mean
the post-submit check failed. Keep that job and inspect the diagnostic. If
`scheduler_submit_outcome_known=false`, reconcile the existing attempt and directory
before any retry. Never infer a second job from an ambiguous response.

Every real run must move through this lifecycle:

```text
planned
prepared
authorized
staged
submitted
running
scheduler_completed
collected
parsed
qualified
recorded
blocked
failed
cancelled
```

The lifecycle is a developer/operator coordination view, not product TaskCenter/StateCenter. For facade and router responses, inspect `stage_response` and `blockers`: top-level `status=ok`, a generated plan, or scheduler acceptance does not imply collected output, successful parsing, scientific qualification, evidence recording, or claim release.

For bounded developer validation, distinguish read-only environment/path discovery, real execution in the authorized isolated test directory, MCP or public CLI acceptance, and scientific qualification. For user calculations, record whether execution used MCP or SSH/shell and keep that evidence distinct from product MCP acceptance. In either case, SSH/shell proves only the actions and outputs directly observed; it does not prove scientific qualification. Record the actual command/tool, target path, job ID and scheduler state when applicable, exit code, concise stdout/stderr result, artifact paths and hashes, and cleanup outcome in `CHEM_COMPUTE_EVIDENCE_ROOT` outside the repository.

Use `chem_compute_campaign_plan_followups` with a passing source gate to evaluate a local handoff. A `periodic_review` accepts a complete electronic-energy observation in eV with its artifact digest. Keep `can_promote_to_success` and the scientific qualification flags when passing results downstream.

交接时沿用来源的非空 `task_id`。同时传 `gate_status` 和 `gate.status` 时两者需一致。核实两层的 `blockers`、撤回记录和调度状态。来源冲突只影响该项及依赖项。旧批次分页提示 `source_recheck_required_resend_empty_changes` 时，沿用原批次和 `since_token`，去掉 `snapshot_page`，传 `changes=[]`，再用返回的 `snapshot_token` 翻页。续算沿用检查点对应的输入和数据类型。

```json mcp=chem_compute_campaign_plan_followups case=static-observation
{
  "task": {
    "task_id": "static-observation",
    "task_family": "periodic_review",
    "gate_status": "PASS",
    "handoff": {
      "energy_kind": "e_0_energy",
      "energy_unit": "eV",
      "energy_ev": -1.0,
      "artifact_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    }
  }
}
```

This synthetic example tests observation intake. For a real source preserve the artifact digest and the task's evidence. In a `bridge_batch`, declare `depends_on`, use the same `system_ref` on the batch and its items when binding one system, and inspect `details` for the requested item IDs. For persistent replay, submit a baseline and send later deltas with its `snapshot_token`. Use `retry_ids` for selected blocked items under the same baseline. Unchanged blocked items outside that selection keep their recorded status. Use `resume_ids` for checkpointed solvers and retain the original problem and matching parents.

```json mcp=chem_compute_campaign_plan_followups case=retry-baseline
{
  "task": {
    "task_family": "bridge_batch",
    "batch_ref": "static-retry",
    "project_id": "isolated-example",
    "source_ref": "synthetic",
    "changes_only": true,
    "items": [
      {
        "task_id": "parent",
        "task_family": "periodic_review",
        "gate_status": "PENDING",
        "handoff": {
          "energy_kind": "e_0_energy",
          "energy_unit": "eV",
          "energy_ev": -1.0,
          "artifact_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        }
      },
      {
        "task_id": "dependent",
        "task_family": "periodic_review",
        "gate_status": "PASS",
        "depends_on": ["parent"],
        "handoff": {
          "energy_kind": "e_0_energy",
          "energy_unit": "eV",
          "energy_ev": -2.0,
          "artifact_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        }
      }
    ]
  }
}
```

The synthetic baseline blocks both rows. To verify recovery, keep its batch, source and project values, send the returned token as `since_token`, and replace `items` with `changes` containing only the parent with `gate_status=PASS`. Set `retry_ids` to `["parent"]` and `detail_ids` to `["dependent"]`. The recovered child exposes the observation and the batch reports two evaluations. A delta with an unavailable token requires the full inputs to establish a baseline.

Use `summary_limit` to cap the initial or delta reply. Check `matching_row_count` and `rows_truncated` before using that reply as a complete change list. To browse recorded statuses, supply the resulting token as `since_token` and keep it fixed for each page. The page reads the saved batch and can include requested `detail_ids`. A fresh evaluation requires a separate replay.

The snapshot index supports summary pages even when some detail records are unavailable. Use `snapshot_page.unavailable_only=true` with the original token to find the inputs needed for recovery. Omit `detail_ids` and `compare_to_token` for this view. The check verifies all compressed detail shards and lists task IDs from the indexes of the missing or damaged shards. Include every unavailable input in `changes` or explicitly remove its ID. When this affects a small subset, recovery decodes the affected details and the dependencies it needs. It reevaluates descendants if recovered parent identities change. A missing manifest or required index requires full inputs. Read `snapshot_io` for bytes read and written separately from the solver count.

Snapshots store compressed detail and index shards with separate content hashes. A compact warm replay of an unchanged batch still hashes the stored bytes. It skips decompression and evaluation only when the previous batch passed without mutable inputs. For a small delta, send `changes`, optional `removed_ids` and only the `detail_ids` you need. The same scoped load supports `retry_ids` and `resume_ids`. The bridge loads changed inputs, their dependency closure and any failed, paused or mutable inputs that require rechecks. Unaffected records can be reused without decoding their details. A corrupt index requires the full submitted items to rebuild the baseline. Read `snapshot_io` as stored bytes transferred to or from the filesystem. Changes to replay semantics can invalidate tokens even when the storage format is unchanged. Resend the full batch to establish a new baseline and use its token for subsequent changes.

```json mcp=chem_compute_campaign_plan_followups case=unavailable-records
{
  "task": {
    "task_family": "bridge_batch",
    "batch_ref": "static-retry",
    "project_id": "isolated-example",
    "source_ref": "synthetic",
    "changes_only": true,
    "since_token": "replace-with-snapshot-token",
    "snapshot_page": {"limit": 25, "unavailable_only": true}
  }
}
```

```json mcp=chem_compute_campaign_plan_followups case=retry-page
{
  "task": {
    "task_family": "bridge_batch",
    "batch_ref": "static-retry",
    "project_id": "isolated-example",
    "source_ref": "synthetic",
    "changes_only": true,
    "since_token": "replace-with-recovered-token",
    "snapshot_page": {"limit": 1, "compare_to_token": "replace-with-original-token"},
    "detail_ids": ["dependent"]
  }
}
```

Set `compare_to_token` to the original baseline to page changes only. Keep both tokens fixed across pages. Deleted IDs appear in `removed_ids`. Dependency invalidations can appear even when a summary still has the same numerical value. Omit the comparison token to browse the entire recorded result.

Pass `next_cursor` back as `snapshot_page.cursor`, keeping the snapshot and comparison tokens and the view fixed. Read `removed_ids` from the first page when using this cursor. A new publication leaves earlier tokens readable. Restart an unavailable-records view from its first page if a shard was repaired or became unavailable between pages.

Add `snapshot_page.md_source_path` to scope the recorded status or change view to a declared MD trajectory or topology path and its dependent tasks. Use the exact path string from the original handoff. A comparison includes both snapshots so a removed dependency remains visible. This view reports recorded dependencies and reads no trajectory data. Send the corrected source receipt to replay; use the resulting task IDs to filter matching cost receipts.

```json mcp=chem_compute_campaign_plan_followups case=md-source-changes
{
  "task": {
    "task_family": "bridge_batch",
    "batch_ref": "md-inspection",
    "project_id": "isolated-example",
    "source_ref": "synthetic",
    "changes_only": true,
    "since_token": "replace-with-recovered-token",
    "snapshot_page": {
      "limit": 1, "compare_to_token": "replace-with-original-token",
      "md_source_path": "replace-with-recorded-trajectory-path"
    }
  }
}
```

Use `snapshot_page.inspect` with a single `task_id` to retrieve the recorded status, caveats and parent fingerprints in one call. Add `input=true` to retrieve the submitted item for replay. The returned input retains evidence references and can depend on input files and parent items. A damaged record returns `detail_status=shard_unavailable` alongside its recorded status.

```json mcp=chem_compute_campaign_plan_followups case=inspect-attempt
{
  "task": {
    "task_family": "bridge_batch",
    "batch_ref": "static-retry",
    "project_id": "isolated-example",
    "source_ref": "synthetic",
    "changes_only": true,
    "since_token": "replace-with-snapshot-token",
    "snapshot_page": {"inspect": {"task_id": "dependent", "input": true}}
  }
}
```

For a completed MD-backed MKM item, add `md_elapsed` to the inspection. This example uses the synthetic condition `condition-a`; replace the token with its recorded result. Use an exact layer from the saved profile and a recorded seed. Set the next `offset` to `next_offset` while keeping the token, seed and layer fixed. The default projection includes only that layer's block values. `paired=true` includes the matching kinetic condition and propagated uncertainty when that layer drove the model. Charge retains its recorded verification status, and missing charge is omitted. Concentration rederived from complete coordinates is reported in mol/L.

```json mcp=chem_compute_campaign_plan_followups case=md-layer
{
  "task": {
    "task_family": "bridge_batch",
    "batch_ref": "md-inspection",
    "project_id": "isolated-example",
    "source_ref": "synthetic",
    "changes_only": true,
    "since_token": "replace-with-snapshot-token",
    "snapshot_page": {
      "inspect": {
        "task_id": "condition-a",
        "md_elapsed": {"seed": 2, "layer_nm": [0, 0.25], "limit": 1, "paired": true}
      }
    }
  }
}
```

For a time-resolved local-exposure prediction, use `snapshot_page.inspect.local_exposure` to retrieve one site and common window in ps. It carries the recorded profiles, sampling reference and per-replica censoring if retained. Request up to 16 named paired fields to return their covariance in request order. If the estimate lacked independent samples, the projection retains the recorded reason. Use the exact site and window from the stored result. Repair a missing detail shard with the recovery inputs listed by `unavailable_only` before repeating the inspection.

```json mcp=chem_compute_campaign_plan_followups case=inspect-local-exposure
{
  "task": {
    "task_family": "bridge_batch", "batch_ref": "local-exposure", "project_id": "fixture",
    "source_ref": "synthetic", "changes_only": true, "since_token": "replace-with-snapshot-token",
    "snapshot_page": {"inspect": {
      "task_id": "windows",
      "local_exposure": {
        "site_particle_id": 1, "window_ps": [1.0, 4.0],
        "paired_fields": ["concentration_mol_L:C", "concentration_mol_L:N"]
      }
    }}
  }
}
```

Persistent replay rechecks MD source hashes and resolved paths for reusable open networks. Conditions with unchanged submitted inputs, sources and dependencies reuse their recorded result. Use changed task IDs as `efficiency.focus_system_ids` in `chem_compute_campaign_evidence_matrix` only when the receipt `system_id` refers to the same condition. The focused view counts observed attempts and distinguishes missing receipts from measured costs. Solver calls and cache hits describe local replay work.

For an open network bound through a passing MD-to-periodic parent, the bridge can reuse its recorded prediction after that parent is rechecked and the parent fingerprints match. Check `solver_invocations` for the parent-render and solver evaluations in the current call. A changed parent, a separate inline artifact, or an unavailable parent blocks this reuse.

Set `handoff.replica_seed` on an MD interface parent when the condition consumes one specific trajectory from a multi-replica receipt. Keep the full source receipt in the request and choose the seed explicitly. Its frame and downstream open-network exposure use that replica only. The ensemble uncertainty and other replicas' evidence are outside that condition. Use a whole-ensemble parent to estimate a replica-level uncertainty. A changed or missing selected trajectory requires a refreshed receipt for its seed before retry.

For a short local MLP trajectory, use `mlp_read_receipt` with `section="trajectory_extxyz"`, offset zero and a limit covering the full segment. Save the returned text byte for byte as the local extxyz input to `md_analysis_interface`. Run interface analysis with a declared fs timestep and step grid, joint source digests and coordinates for all analyzed frames. Put the read tool's result in `handoff.md_analysis.mlp_trajectory`. The bridge checks page coverage, byte identity, model and parent IDs, time and step, periodic cell and coordinates. The compact lineage follows the selected frame and the spatial prediction. The geometry is labeled `unlabeled_geometry`; reaction energies and rates still require their own accepted input. Retry a mismatch with the original complete page and a fresh interface result for those same bytes. This route handles one segment with up to 128 saved frames.

```json mcp=chem_compute_campaign_plan_followups case=mlp-trajectory-source
{
  "task": {"handoff": {"md_analysis": {"mlp_trajectory": {
    "section": "trajectory_extxyz"
  }}}}
}
```

If `md_analysis_interface` returns `partial` with `incomplete_replicas` after isolating failures, a seed-specific condition can use a surviving complete member with joint source digests. Select the member by its actual seed. A failed seed and an ensemble analysis remain blocked until the trajectory is recovered. Verify the selected member's native path and digest before reusing downstream observations.

```json mcp=chem_compute_campaign_plan_followups case=select-md-replica
{
  "task": {
    "task_family": "md_interface",
    "gate_status": "PASS",
    "handoff": {"replica_seed": 2}
  }
}
```

For conformer thermochemistry, supply `gibbs_entropy_evidence` alongside `enthalpy_evidence` using the same digest and segment keys. Each pair contains `gibbs` in kJ/mol and `entropy` in J/mol/K at the enthalpy temperature and reference state. The bridge checks both the individual and ensemble H−TS closures and applies conformer degeneracy to the mixing entropy once. For periodic frequencies, pass the producer's harmonic `temperature_rows` unchanged in the NEB receipt. The grid is an audit of the fixed-geometry vibrational contribution. Kinetic inputs remain tied to the independently checked endpoint temperature.

For elapsed profiles, `conditional_concentration_mol_L` is the time-weighted concentration given joint occupancy. Zero occupancy leaves it undefined. The paired delete-one covariance also includes signed net elementary-step fluxes. The conditional concentrations are diagnostics alongside the marginal concentrations used by the declared activity model.

Pass the MD request's `charge_profile` input as `md_analysis.charge_mapping` when verifying charge from full coordinates. Keep the signed topology-order `charges_e` and `source_ref`. The bridge checks signed charge density in e/nm³, cumulative charge in e/nm² and the C/N paired volume and occupancy in each elapsed window. Complete and right-censored residence entries belong to the block where the entry was observed, even when the residence crosses a block boundary. The left-censored initial episode has no observed entry.

Read `md_source.joint_blocks[].elapsed` for blocks and verification status. With full coordinates and the charge mapping, charge is recomputed. Missing charge stays missing. Without the mapping, a supplied charge profile can be checked for internal consistency. Partial coordinate extracts support a sampled-frame MKM point estimate and summary checks. Elapsed-time kinetics and spatial mappings require complete verified coordinates. Verified charge can enter the paired covariance as an observed quantity. Electrostatic potential and activity require their own model and evidence.

Use `local_activity.activity_scenarios` for named activity-coefficient scenarios at the same solution 1 M standard state. Each scenario supplies a `gamma`, concentration range and evidence for both markers. The bridge applies the same omitted trajectory group across scenarios to estimate covariance of activities, elementary-step fluxes, product fluxes and resolved selectivities. Covariance is conditional on the specified coefficients. When independence among the sampling units is unverified, the scenario points remain available and covariance is withheld.

Add the following `local_activity` fields to a complete open-network task with the verified MD profile and an independently justified group partition. These coefficient values serve only the synthetic test.

```json mcp=chem_compute_campaign_plan_followups case=paired-activity-scenarios
{
  "task": {
    "task_id": "paired-activity-scenarios",
    "task_family": "microkinetics",
    "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "local_activity": {
        "activity_scenarios": {
          "carbon": {
            "C": {"gamma": 2.0, "range_mol_L": [0, 1], "evidence": "synthetic coefficient"},
            "N": {"gamma": 1.0, "range_mol_L": [0, 1], "evidence": "synthetic coefficient"}
          },
          "nitrogen": {
            "C": {"gamma": 1.0, "range_mol_L": [0, 1], "evidence": "synthetic coefficient"},
            "N": {"gamma": 2.0, "range_mol_L": [0, 1], "evidence": "synthetic coefficient"}
          }
        }
      }
    }
  }
}
```

For nonuniform MD frames, request joint blocks with the declared time grid and supply the full coordinates. Set `local_activity.weighting` to `elapsed_time` for per-replica time integration. When some replicas share a source, give a partition of the seeds in `replica_groups`. The model weights groups equally after averaging replicas within each group. Supply `independent_groups_ref` only when independence between groups is established. The bridge propagates paired concentration changes to net product rates and selectivity. Shared samples or absent independence evidence can leave the uncertainty unresolved. On snapshot version changes, keep the original evidence and send the full batch once to establish the new baseline.

The bridge checks elapsed ensemble summaries against the verified per-replica blocks. For a collected AIMD handoff, preserve the representative frame and the input digests when supplying the observation. Read `trajectory_segment_parameters` for the validated first step, step interval and timestep when the parser provides them. Recompute the MD receipt against the actual trajectory and retain its digest before using downstream exposures.

Set `aimd_from_task_id` on the open MKM item alongside `md_from_task_id` and list both parents in `depends_on`. The AIMD observation must have the same selected frame and POSCAR digest as the MD-to-DFT handoff plus valid trajectory segment parameters. The observation travels to the spatial result as provenance. Use independently analyzed coordinates for activity estimates. With elapsed profiles, inspect `uncertainty.paired_observations` for the joint marker-count, bin-volume, occupancy, activity and output covariance. Boundary-censored co-occupancy episodes are retained in the source summary. At least three independently justified sampling units are needed for propagated covariance.

Spatial comparisons use the difference of cumulative MKM production at the requested endpoints divided by seconds, on the same per-site basis as kMC. Use `mean_field_window_selectivity` to inspect the denominator and withhold selectivity when a product has net consumption or the total is unresolved. Fit bootstrap intervals at fixed activity appear in `mean_field_fit_window_uncertainty`. MD sampling, fit and kMC errors require matched joint samples to estimate their combined uncertainty.

For isotopic molecular thermal alignment, supply the electronic source's mapped `isotope_masses_amu` in the stationary receipt's atom order. Inspect both IRC directions and the matched endpoint records before accepting forward and reverse Eyring rates. The composite single-point isotope check is recorded by the molecular producer.

For molecular enthalpy, pass `enthalpy_evidence` keyed by stationary SHA-256 and then by segment index as a string. Each entry declares `kind=standard_enthalpy`, `temperature_k`, `reference_state`, `source_sha256`, `evidence_ref`, `unit` and either `value` or `components`. Components use `electronic`, `zero_point` and `thermal_enthalpy_excluding_zpe` on the same energy basis. With rotor or quasi-harmonic corrections, supply independent total H consistent with the corrected model. For periodic NEB supply independently established total H under `steps[].neb.enthalpy_evidence`, keyed by initial, transition and final and bound to the frequency receipts. Use the same electronic zero, standard state and thermodynamic basis across all three states. Check that the activation enthalpy difference closes to reaction enthalpy. Eyring continues to use activation Gibbs free energies.

With a molecular parent, attach independent H/G/S evidence to that parent and reference it through `molecular_from_task_id`. Use the same `system_ref` on the parent and child. Keep the child's alignment and stationary digest. The bridge transfers the verified H and G onto the same aligned electronic zero and records entropy in eV/K for the mapped molecule. Missing independent H or S remains null in the open-network receipt. Reusing a correction at a different temperature or standard state requires new source evidence. Restore or replace the affected parent receipt to unblock its dependents.

For a periodic channel, optional `steps[].neb.gibbs_entropy_evidence` contains initial, transition and final pairs alongside the matched H evidence. Supply G in kJ/mol on the network's free-energy zero and S in J/mol/K. Compare the checked activation entropies under `thermal_closure`. A source, temperature, standard-state or H−TS mismatch blocks that channel. Supply new evidence for the same states before retry.

Store the unchanged `vasp_neb_qualify_barrier` result as `handoff.neb_qualification` on a periodic review item. The open-network item lists this dependency in `depends_on` and maps its transition-state label through `neb_from_task_ids`. Give the same explicit `system_ref` to the child and source handoff. In the network, supply the endpoint species and standard-state mapping in the step's `neb` block. Use a distinct qualification for each periodic channel. The bridge imports the report, method version and qualification ID. A changed receipt affects its consumers through that dependency. The report's review ceiling and lack of constant-potential verification still apply.

```json mcp=chem_compute_campaign_plan_followups case=neb-channel-parent
{
  "task": {
    "task_family": "bridge_batch", "project_id": "isolated-example",
    "source_ref": "fixture-path", "batch_ref": "neb-binding", "changes_only": true,
    "detail_ids": ["mkm"],
    "items": [
      {"task_id": "saddle", "task_family": "periodic_review", "gate_status": "PASS",
       "handoff": {"system_ref": "same-system", "neb_qualification": {}}},
      {"task_id": "mkm", "task_family": "microkinetics", "gate_status": "PASS",
       "system_ref": "same-system", "depends_on": ["saddle"],
       "neb_from_task_ids": {"diffusion": "saddle"}, "handoff": {"model": "open"}},
      {"task_id": "control", "task_family": "periodic_review", "gate_status": "PASS",
       "handoff": {"energy_kind": "e_0_energy", "energy_unit": "eV", "energy_ev": -2,
                   "artifact_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}
    ]
  }
}
```

An unmodified molecular analysis or cycle case with `enthalpy_evidence_status=complete` already contains its enthalpy records. Pass it as `molecular` and choose the case when applicable. When mapping a molecular thermal correction, `required_environment` requires the same environment label in the producer conditions. Report the environment and temperature together with the standard state. Keep missing enthalpy visible and resolve conflicting evidence at the source.

If the network writes a reversible NEB channel in the opposite direction from its source receipt, keep `initial` and `final` in source order and set `direction` to `reverse`. The top-level network rate and barrier fields follow network order in s⁻¹ and eV. The producer's temperature grid, downhill checks and enthalpy retain source order. The derived `thermal_grid.network_tst` gives both network directions at the reported temperatures for unit-transmission unimolecular harmonic TST. Unresolved directions leave both rates null. These rows use the same fixed geometry and vibrational model and carry no constant-potential qualification. Check `network_forward_source_direction` and `source_endpoint_species` before comparing directions. A direction mismatch blocks the channel. Correct the endpoint mapping and retry with the original receipt.

When independent G, H and S close at the same standard state, the rate row
also gives reaction and activation entropies in J/(mol K) in network order.
For the reverse binding the reaction entropy changes sign and the two
activation entropies swap. The original thermal_closure keeps source order.
Check ΔG‡ = ΔH‡ − TΔS‡ with consistent units. Missing entropy is unknown.

```json mcp=chem_compute_campaign_plan_followups case=reverse-neb-channel
{
  "task": {"handoff": {"steps": [
    {"ts": "diffusion", "reactants": {"H_bridge": 1}, "products": {"H_top": 1},
     "neb": {"initial": "H_top", "final": "H_bridge", "direction": "reverse"}}
  ]}}
}
```

For a periodic producer's fixed-cell enthalpy, the bridge reads the three records from `harmonic_barriers.enthalpy_evidence` and retains the pressure, common pV term and energy basis. It checks the absolute state enthalpies and both activation enthalpies at the working temperature and every supplied grid point. The open-network rate rows report reaction and activation enthalpies in kJ/mol in network order, including when the NEB channel is reversed. The original three-state evidence stays in producer order. A missing independent enthalpy leaves the reaction enthalpy null. The spatial comparison reports the recorded reference state, temperature and any participating reservoir activities alongside that reaction enthalpy. Activities affect the mapped rates through the reaction stoichiometry. Use independently aligned G/S evidence when the absolute H and kinetic G share a common zero. A distinct caller H record requires resolving the discrepancy before replay.

To pair fit and kMC draws, select a converged draw with `fit_from_task.bootstrap_index` for each forward item and give its spatial item separate replica seeds. A batch item with `spatial_bootstrap=true`, `handoff.model=lattice_kmc` and those spatial items as dependencies groups results by condition. Within each condition, use the same spatial design and at least three eligible draw indices. Inspect conditional simulation variance and between-draw variation before interpreting the estimated parameter contribution. The Fieller interval applies to the ratio of ensemble production rates and can be unbounded near a zero denominator. A paused kMC draw can be resumed through `resume_ids` before repeating aggregation.

## Preferred MCP Pattern

Start from the research question, current evidence and authorized scope. Discover the live tools and use the shortest supported route, including new or combined operations. The stages below describe outcomes to check. Skip work already proven by matching receipts and reuse complete outputs. Continue through interpretation, export and the next authorized step without asking again. On partial results, identify missing evidence and recover only the affected work. Reconcile uncertain writes before retrying. Ask only when a new permission, missing input or scientific decision actually blocks progress.

| Stage | Preferred behavior | Common MCP surfaces |
|---|---|---|
| plan | Identify engine, task family, inputs, expected artifacts, and budget; add decision refs for `controlled` work or formal claim qualification | `chem-compute` router, engine profile tools |
| prepare | Run engine-specific source/input/readiness gates | `structure`, `vasp`, `gaussian`, `md-engine`, `mlip` via `chem_compute_call_tool` |
| authorize | For a new side effect, check/reuse the applicable project scope and preview it; create a ticket only when the current workflow requires one | `chem-authorization`, project facade |
| stage | Package and transfer inputs with manifests | `remote-transfer` via `chem_compute_call_tool` |
| submit | Prefer engine-specific authorized MCP submit; for ordinary user-authorized work, use direct SSH/shell/scheduler execution if MCP cannot perform the operation | `vasp`, `gaussian`, `remote-cluster` via `chem_compute_call_tool` |
| monitor | Check scheduler plus engine progress files | `remote-cluster` via `chem_compute_call_tool` |
| collect | Collect artifacts with hashes/manifests | `remote-transfer` via `chem_compute_call_tool` |
| parse | Use engine parser tools or mature parser adapters | engine MCP tools |
| qualify | Run result/scientific gates separate from parsing | engine qualification tools |
| record | Record commands, job IDs, artifacts, status, usage, outcome | `chem-authorization`, compute run registry |

For resumable downloads, discover `remote_transfer_get` on `remote-transfer` and invoke it through `chem_compute_call_tool`. Use `incremental: true` for a regular-file snapshot, or supply an independently known `expected_sha256` for a fixed revision. Use SCP or SFTP. Supply the authorized source path and a destination under `allowed_local_root`. The timeout is a single read budget in seconds for source probes, transfer, and retry backoff. Keep the same destination to resume after an interruption or to reuse a verified complete file. Use a new destination for a new source revision. If an earlier local snapshot is available, `previous_local_path` can seed the download after source-prefix verification.

Do not publish a staged copy from a missing or contradictory transport receipt.
For a partial collection, retry the original file set and recheck the outputs
against the current source manifest. Already verified matching files can be
reused. An output missing on retry keeps the collection incomplete.

```json mcp=remote_transfer_get case=resumable_file_snapshot
{
  "server": "remote-transfer",
  "tool": "remote_transfer_get",
  "arguments": {
    "target": "fixture",
    "remote_root": "/authorized/project",
    "remote_path": "/authorized/project/OUTCAR",
    "allowed_local_root": "/local/collection",
    "local_path": "OUTCAR",
    "method": "sftp",
    "incremental": true,
    "timeout_seconds": 30
  }
}
```

Replace the example target and roots with those of the authorized collection. Inspect `bytes_present`, `expected_bytes`, `resume_offset`, and `next_action` on partial responses. Use `resolve_result` for probe failures. Permission or source-policy failures need their cause resolved before repeating the read. If the source grew, `snapshot_current: false` and `observed_source_size` describe the newer source. The resulting artifact covers the verified prefix only. Before parsing, check that the transfer completed and that the receipt's artifact SHA-256 matches `local_sha256` and `source_sha256`. Resolve uncertain writes before retrying them.

For an explicit multi-file collection, pass `files` with up to 10,000 unique relative names. The source and destination are directories. Each file uses the snapshot verification and resume procedure under one common timeout. Use a destination filesystem that supports atomic publication without replacement. Set `file_timeout_seconds` if a slow file should yield to other files before the plan deadline.

```json mcp=remote_transfer_get case=resumable_file_plan
{
  "server": "remote-transfer",
  "tool": "remote_transfer_get",
  "arguments": {
    "target": "fixture",
    "remote_root": "/authorized/project",
    "remote_path": "/authorized/project",
    "allowed_local_root": "/local/collection",
    "local_path": "run-results",
    "files": ["OUTCAR", "OSZICAR", "vasprun.xml"],
    "method": "sftp",
    "create_parents": true,
    "timeout_seconds": 30,
    "file_timeout_seconds": 10,
    "report": "full",
    "file_page": {"offset": 0, "limit": 3}
  }
}
```

For a partial plan, `artifacts` contains the verified paths, sizes in bytes and SHA-256 hashes. `parser_inputs` gives parser-ready logical names, paths, byte sizes and digests for those same files. Inspect `failures` for affected files and `deferred` for files awaiting an attempt. Repeat the same plan to reuse complete files and continue partial files. Pass a verified path and digest to the parser and check that all inputs it needs appear in `parser_inputs`. If the source changed, use a fresh destination for the new revision. Each artifact is a separately verified snapshot. For a consistent set of final outputs, collect after the producer has finished. The receipt establishes file integrity.

Use `report="changes"` to return newly verified parser inputs, failures and counts. Supply the previous `page_sha256` as `if_page_sha256` when polling the same plan and slice. A fresh match returns `not_modified: true` and omits repeated failure details. A partial page still has `status: "partial"`. Omit the comparison digest to retrieve its current failures again. For a complete list, use `report="full"` and follow `file_page.next_offset` with the same ordered list and page limit. Each page checks source and local bytes during that call. Match `plan_sha256` across pages to check plan identity. Optional `collection_identity` binds the supplied project, task, input SHA-256 and source version to the plan identity. A changed source digest appears as a destination conflict when the path already holds verified bytes.

Use `file_sha256` to pin named files to independently established digests, such as an output manifest bound to the task. A mismatch blocks that file before transfer. Without a pin, the receipt verifies bytes against the source snapshot observed during collection. The project VASP collector reuses verified transfer results while the local file identity still matches. When a source grows during project collection, the collector keeps the staged bytes and leaves the final path available for a retry.

When a large private staging file is corrupt or belongs to an older revision, the transfer can verify and retain its contiguous prefix against authoritative segment hashes. Resume from `verified_prefix_bytes` when present. Bytes at and after the first damaged segment are read again, and the assembled file still needs a complete SHA-256 match. Segment hashes apply to the stored bytes, including compressed files. When segment evidence is unavailable, recovery uses the whole-file digest.

Set `batch_small_files=true` to group read-only source requests for files through 3,072 bytes. The source needs Python with zlib and the destination needs a filesystem that supports pinned atomic publication. An explicit `file_timeout_seconds` uses individual transfers. Use `repair_ranges=true` for large staged regular files with random access. Recovery checks existing blocks against the observed source revision, reads damaged blocks and verifies the assembled SHA-256 before publication. Files with standard gzip, bzip2, xz, Zstandard or ZIP extensions use the normal resume path. The transfer summary reports logical payload bytes and the encoded response size for the small-file batches. For a destination conflict, compare `source_sha256` with `local_sha256` and choose a new destination for the new version. `page_sha256` binds the verified files, reported failures and deferred names on that page.

For project VASP collection, `timeout_seconds` covers path probes, transfers and checksum reads across the request. Each started transfer retains its measured `transfer_seconds`. On timeout, keep verified artifacts and inspect `deferred` for files that have yet to be attempted. A path, checksum or local readback timeout is reported as a file-specific blocker and stops the remaining files from starting. A partial XML file cannot establish convergence.

The transfer call shares one private SSH connection across source probes, SFTP and guarded range reads on POSIX. The transfer budget reserves time for closing this connection. If the MCP process exits abruptly, OpenSSH closes the private master after its five-second idle limit.

When a range repair times out or reports `permission` or `local_storage_exhausted`, the staged file is retained for another verified attempt. Free space or restore file access before retrying a storage or permission failure.

This conditional page example uses a placeholder digest. Replace it with the previous response's `page_sha256`.

```json mcp=remote_transfer_get case=conditional_collection_page
{
  "server": "remote-transfer",
  "tool": "remote_transfer_get",
  "arguments": {
    "target": "fixture",
    "remote_root": "/authorized/project",
    "remote_path": "/authorized/project",
    "allowed_local_root": "/local/collection",
    "local_path": ".",
    "files": ["OSZICAR", "vasprun.xml"],
    "file_page": {"offset": 0, "limit": 1},
    "report": "changes",
    "if_page_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "method": "sftp",
    "batch_small_files": true
  }
}
```

```json mcp=remote_transfer_get case=batched_file_recovery
{
  "server": "remote-transfer",
  "tool": "remote_transfer_get",
  "arguments": {
    "target": "fixture",
    "remote_root": "/authorized/project",
    "remote_path": "/authorized/project",
    "allowed_local_root": "/local/collection",
    "local_path": ".",
    "files": ["OSZICAR", "vasprun.xml"],
    "method": "sftp",
    "batch_small_files": true,
    "repair_ranges": true,
    "timeout_seconds": 30
  }
}
```

For `CHEM_REMOTE_PROJECT_ROOTS`, use one unambiguous key per destination and a dedicated absolute directory with one leading slash. Duplicate keys, aliases resolving to one target, and paths resolving to the filesystem root block the operation. Correct the mapping before retrying.

For multiple SSH targets, resolve project roots with `CHEM_REMOTE_PROJECT_ROOTS` (a JSON object keyed by SSH alias or normalized destination); unmatched targets use the legacy `CHEM_REMOTE_PROJECT_ROOT`. A per-call `remote_root` overrides only that call, and the remote profile/layout/path-plan, VASP progress, monitor snapshot, and `remote_tail_file` routes enforce the chosen root. A `remote_slurm_queue` call with `user` runs `squeue -u <user>` remotely, avoiding transfer of unrelated account queues. `remote_vasp_monitor_snapshot` can request parser files and, independently, stable bounded `POSCAR`/`CONTCAR` reads for multiple workdirs; structure reads follow command-size-bounded batches, while parser reads remain one workdir per batch. Missing or rejected files are reported against their own paths, preserving other readable workdirs and shared scheduler observations.

For active Slurm step usage, call `remote_scheduler` with `scheduler_command="sstat"` and one job or step ID. The response reports each step's AllocCPUS, MaxRSS, AveRSS and AveCPU with raw values, units, observation time, and an explicit `available`, `partial`, or `no_statistics` status. Missing metrics remain missing; these step measurements are not node capacity or requested memory.

## Missing MCP Means Product Gap

When the user authorizes jobs without a walltime cap, use
`walltime_budget="UNLIMITED"` in the project lease. Keep applicable node, CPU,
GPU and storage limits in `resource_limits` and omit `max_walltime_minutes`.
Use `resources.walltime="UNLIMITED"` to request no limit explicitly. A review
interval in the stop condition is a reminder. Slurm reads and MCP calls can
still have their own operation timeouts. Read back the actual Slurm `TimeLimit`
and continue monitoring the job for failure or stalled progress.

For scheduler observations, inspect both the invocation status and the inner
`completeness`. A partial queue cannot establish that an omitted job has ended or
that no duplicate exists. Scope scheduler reads to the remote account and exact
project/job set. Prefer bounded task files before optional topology/accounting
sources; retain successful observations when another source fails. A progressing
first SCF without a CONTCAR is startup evidence, not an ionic stall. Diagnose from
unchanged electronic/output progress or an actual convergence/error condition.

For a successful SSH submit, retain the exact executed command and digest and use
the actual command receipt (`submitted` or `completed`, return code zero, concrete
job ID). Scheduler completion remains a separate observation. A verified task may
record a site script such as `sbatch --parsable do.pbs`, whose resources are declared
in the script. Keep the recorded target, directory and resources within the current
project lease. If an old adopted task lacks input identity, repeat the existing
adopt operation with its same job/target/directory and complete four-input hashes;
the service verifies those files remotely before binding them to that same task.
Do not create a replacement calculation merely to repair this record.

When a runbook needs a tool or gate that is absent from the live router catalog, fails in the current implementation, or whose schema cannot express the required operation, record the product gap using this shape. First check current tool discovery/schema and the actual blocker; an old skill or documentation list is not proof that a tool is absent. For ordinary work, MCP being incomplete is not by itself a reason to stop: continue over SSH/shell/scp and the scheduler when the user's existing authorization covers the same target, path, action and resources. Do not bypass a genuine authorization, technical or `controlled`-mode gate.

When the task has a durable task record, append a clearly labeled `MCP gap (not scientific evidence)` note with `chem_compute_project_tasks(view=annotate)` and reference the observed MCP tool/schema response in `evidence_refs`. Include the gap and direct-route outcome in the completion report too. If no appropriate task record exists, report the gap in the completion report; do not create a parallel JSON/event log or claim the product received feedback through an external tracker.

```json
{
  "gap_type": "mcp_acceptance_gap",
  "engine": "vasp|gaussian|md|ml",
  "lifecycle_stage": "prepared|authorized|submitted|collected|parsed|qualified",
  "missing_tool_or_gate": "tool_name",
  "observed_blocker": "Exact MCP schema or runtime limitation",
  "required_behavior": "Concrete behavior needed before this step can be considered safe.",
  "candidate_test": "test_name",
  "direct_route_outcome": "Used authorized SSH/shell, or not applicable"
}
```

These gaps define the next MCP optimization batch. A skill can mention future tools, but it must not pretend those tools already exist. Direct execution proves only the direct path; it does not prove MCP acceptance.

## Engine-Specific Entry Skills

Use the engine runbook after this cross-engine skill:

| Engine | Use skill |
|---|---|
| VASP | `chem-vasp-real-compute-runbook` |
| Gaussian | `chem-gaussian-real-compute-runbook` |
| MD | `chem-md-real-compute-runbook`; use current `md-engine` / `md-analysis` schemas |
| ML/MLIP | `chem-ml-real-compute-runbook`; predictions remain screening evidence |

## Real-Compute Stop Conditions

For a side-effecting run, stop immediately when any of these appear:

- no applicable authorization for the requested write, execution, transfer, cancellation, or cleanup (read-only inspection does not require a run ticket)
- requested action or resources outside the latest applicable user authorization; an obsolete ticket alone requires updating the record, not asking for the same authorization again
- remote target/account/project mismatch
- budget or walltime beyond the latest applicable user-authorized scope or site limit
- requested operation deletes artifacts, cleans scratch, cancels jobs, or mutates shared data without explicit authorization
- missing decision refs when `controlled` submission or formal claim qualification requires them
- missing artifact manifest or checksum after transfer
- parser success being used as scientific acceptance
- POTCAR content exposure
- credentials or secrets appear in output

## Status Language

Use precise status language:

| Do say | Do not say |
|---|---|
| `scheduler_completed` | `scientifically successful` |
| `parser_success=true` | `validated result` |
| `result_qualification_gate=PASS` | `publication ready` |
| `mlip_screening` | `final DFT evidence` |
| `authorization_ticket_valid=true` | `safe forever` |

Use `chem_compute_project_status` for a batch overview. The summary includes counts, pending reasons and dependency coverage, with anomalies and changes first. `receipt_detail="full"` includes unchanged pending jobs. Page with `page_token` and `next_offset` using the same selectors and view. A page remains available across one refresh of the same scope. For changes, pass the latest token as `since_token` with `changes_only=true`. A project list can change between observations. Read `binding_change` for additions, removals, job ID reuse or allocation restarts. Reuse and restart detection require dated allocation evidence. A removed binding describes cohort membership. Inspect each job's `observed_at`, scheduler source, identity and warnings. With `resume_token`, use `since_token`, `changes_only=true` and a nonzero `max_age_seconds` to retry only unresolved batches within the accepted observation age. Resume results carry mixed observation times. Set `max_age_seconds=0` for a fresh read. Restart from the original selectors without a token after a missing, corrupt or superseded observation.

When `next_page_cursor` is present, use it as `page_cursor` with the same `project_root` and execution mode. It retains the original filter, detail and page size. It expires with its snapshot. Restart with your original selectors after an expired cursor or corrupt snapshot.

Independent clients can pass the same `since_token` and a positive `max_age_seconds` to consume a retained complete delta when the current task bindings still match. The replay has the same `page_token` as the original delta, which consumers can use to recognize duplicate receipts. Page reads use the saved observation without reopening the task index. Restart with a fresh observation when the requested baseline has expired.

For VASP, `progress` reports bounded iteration and trend evidence. `runtime_evidence` may include the last visible electronic iteration and last printed scalar total moment in Bohr magnetons. The excerpt hash and modification time identify the source. Read `numerical_evidence` for the latest complete active force and explicit force threshold in eV/Å, the dimensionless ratio, and the scope of electronic convergence. These values depend on the allocation, complete force table, POSCAR constraints and INCAR criterion. Check `missing` and `newer_force_block_incomplete` before interpreting the ratio. A bounded optimizer summary can show a force trend while exact active forces and the criterion remain unknown. When the snapshot carries native convergence evidence, its output digest identifies the source. Set `include_progress=false` for a scheduler-only overview.

Read a saved VASP monitor through this same status tool. Supply your project path and monitor ID. This reads the saved snapshot and worker heartbeat. Check `age_seconds`, `worker_heartbeat`, `monitor_status`, and `snapshot_sha256` before relying on the evidence. A stale snapshot or unhealthy monitor leaves current progress unconfirmed. Use a fresh status query against the exact job binding to recheck it.

For a saved Slurm-only monitor, set `include_progress=false`. Its `identity_scope` confirms the scheduler allocation. The work directory is reported by Slurm and carries no independent project path binding.

Use `task_ids` with one ID to narrow the same overview to a recorded task. Its monitor health is read from the recorded worker when the scope matches. A recent monitor's force evidence can fill a missing live field when the allocation epoch and work directory match. Full detail provides a bounded `read_evidence` request for native VASP evidence at the matching job and directory. Its terminal scan requires a native output marker. When local output is available under the project, this single call uses the incremental OUTCAR parser. The exact ratio requires the executed negative EDIFFG and a complete force table with verified POSCAR constraints. Read `progress.read_strategy` and `bytes_read` to distinguish a cold scan, append or reuse. A run header resets the observed segment.

Use `include_intermediate=true` with an explicit `timeout_seconds` on a VASP overview to spend the remaining time on native evidence for matched running or terminal allocations. The overview groups up to eight work directories per read. Check `native_evidence_reads` for coverage and `read_evidence` in a full receipt for a focused follow-up. A timeout or missing native marker leaves the force criterion unresolved.

Check `numerical_evidence.observed_at` and `age_at_observation_seconds` when the overview combines evidence collected at different times. A visible new run header limits force and SCF evidence to that segment. A verified AIMD run with `IBRION=0` can report the last complete active force as a diagnostic. Its relaxation force threshold and ratio are unavailable because that stopping criterion does not apply.

```json mcp=chem_compute_project_status case=bounded_native_status
{
  "target": "offline-fixture",
  "remote_root": "/calc",
  "expected_jobs": {"0": "0", "1": "1"},
  "include_intermediate": true,
  "timeout_seconds": 30,
  "receipt_detail": "full"
}
```

For a recorded project spanning engines or sites, use `engine="all"` with `status_scope="project"` or `task_ids`. Equal Slurm IDs at different sites have distinct allocation keys. Each site's scheduler observation uses the shared deadline. `recorded_evidence` exposes available Gaussian, ORCA and MD progress, failure or collection evidence with its original time and task reference. This evidence is historical. Read each job's scheduler observation and scientific status separately.

Check `skipped_tasks` before interpreting counts. With `engine="all"`, a malformed job ID or a directory outside the allowed root leaves other valid tasks visible. Conflicting job IDs or normalized work directories on one target are skipped across engines. Reconcile those task records against the original submission receipts and repeat the query. A skipped task has no verified live result and does not justify resubmission.

For a partial multi-site observation, `site_observations[].pending_batches` gives the unfinished probe counts by site and kind. Use the `resume_token` to continue. A live engine-log probe can reuse parsed evidence from the same allocation when the files retain their verified signatures. `engine_log_bytes_read` measures new file content read. Scheduler and file metadata probes can still be present.

Each observed file retains `size_bytes`, `mtime_ns` and `file_version`.
Reuse requires a matching allocation, parser and file identity. In a
changes-only query `engine_log_bytes_read=0` can mean all versions matched.
A rotated log must be read again even if its size and modification time match.

Use `include_intermediate=true` with an explicit timeout to read bounded live Gaussian, ORCA and GROMACS output after matching its job and directory. `engine_evidence.files` identifies the excerpt and records its timestamp, checksum and truncation. Gaussian and ORCA report progress in the last visible segment. GROMACS reports the last complete step/time pair in ps and whether the expected checkpoint file was observed. Checkpoint observations describe file presence. For terminal failures, `startup_symptoms` reports recognized stderr markers with their source. Treat those markers as clues to the failure. A missing, older or incomplete output leaves progress unresolved. For retryable read gaps, resume with the returned `resume_token`. Inspect the resulting observation times before comparing progress across jobs.

Set `anomalies_only=true` or select specific `anomaly_reasons` available in the schema. `total`, `counts` and `anomaly_reason_counts` describe the whole observed cohort. `selected_count` describes the filtered view, and `progress_counts` distinguishes unavailable and unrequested progress. With `changes_only=true`, `cleared_anomaly_reasons` requires evidence from the same allocation. `unconfirmed_anomaly_reasons` marks observations that could not settle a prior anomaly. A removed or restarted allocation carries its reasons in `previous_allocation_anomaly_reasons`. Use `receipt_detail="full"` to inspect evidence or get a focused `read_evidence` request when available. Recorded native LAMMPS linear-deck jobs can report the latest complete thermo step from `log.lammps`.

```json mcp=chem_compute_project_status case=project_cursor
{
  "project_root": "/absolute/project",
  "status_scope": "project",
  "receipt_detail": "full",
  "include_progress": false,
  "limit": 2
}
```

### 计算任务中断后准备恢复或续算：跨引擎只读核对作业状态与已有记录

先确认原任务和作业是否仍在运行。已知任务号可用 `task_ids` 缩小范围。历史记录不能代替当前状态；若提交结果不明，先对账，不要重投。确认作业结束后，再按引擎核实检查点是否可用。

```json mcp=chem_compute_project_status case=multi_engine_status
{
  "project_root": "/absolute/project",
  "status_scope": "project",
  "engine": "all",
  "timeout_seconds": 30
}
```

### Live engine anomalies and saved observations

同一任务的日志只有在分配身份、启动时间、读取路径、文件版本和解析器版本吻合时才复用。调度器显示完成但 LAMMPS 日志出现 `ERROR on proc` 时，按 `engine_error` 排查对应进程，不能仅凭结束时间认定成功。日志读取超时或返回损坏时，沿用同一批任务的恢复标记补读，保留其他任务的有效观测，勿重投。

```json mcp=chem_compute_project_status case=live_engine_anomalies
{
  "project_root": "/absolute/project",
  "status_scope": "project",
  "engine": "all",
  "include_intermediate": true,
  "timeout_seconds": 30,
  "anomalies_only": true,
  "anomaly_reasons": ["engine_error", "progress_unavailable", "evidence_stale"],
  "receipt_detail": "full",
  "limit": 1
}
```

Compare the current OUTCAR segment with the workbench sample for the same job and timestamp. Static, vibrational and molecular dynamics runs can report forces without an optimization threshold. Check `numerical_evidence.force_criterion_status`. A ratio from the last complete step does not establish convergence of a newer incomplete step.

```json mcp=chem_compute_project_status case=local_vasp_progress
{
  "project_root": "/absolute/project",
  "backend": "local",
  "engine": "vasp",
  "status_scope": "project",
  "workdir": "run"
}
```

```json mcp=chem_compute_project_status case=saved_status_overview
{
  "project_root": "/absolute/project",
  "monitor_id": "vasp-monitor-id",
  "receipt_detail": "summary",
  "limit": 10
}
```

For a retained VASP collection with a saved scientific specification, reassess the same task without submitting it again.

Reassessment and advancement apply the supplied `scientific_spec` keys to the last criteria for this attempt, including a blocked assessment. Omitted keys keep their values. Pass an explicit empty list to clear a list of checks. The input record remains unchanged. A workflow branch can explicitly override the first stage. Later stages use their own task records. Keep `endpoint_alignment` on the relaxation and check its result before advancing.

```json mcp=chem_compute_project_vasp_assess case=retained_assessment
{
  "project_root": "/absolute/project",
  "task_id": "relax-01",
  "execute": true
}
```

For an accepted, recorded assessment, `stage_response` describes local verification of the collected files. Compare `output_hash` with the OUTCAR digest in `output_identity`. The assessment does not start a job or establish scheduler acceptance. Its ceiling is `engineering_validation`, with no claim release. If the files or task binding changed, check the original receipt and collect the correct outputs before reassessing. A stricter failed assessment supersedes the prior qualification.

Default final statement for real-compute tool results:

```text
This is execution evidence for the stated MCP or SSH/operator path only. It does not prove the other path, promote capability maturity, release a scientific claim, or make the result publication-ready.
```

## Current MCP Capability Checks

For a managed release, `packaging_only` lists deliberately omitted installation files.
Check the remapped manager and dependency files for drift. A runtime digest match
does not replace the full installation integrity check or a fresh MCP handshake.

Do not keep a fixed list of supposedly missing tools in this skill. Recheck the live router catalog and operation schema for each task. A registered audit tool may report a gate without being wired into submission; distinguish an explicit audit result from an enforced prepare/submit blocker. If a needed operation is genuinely absent, record the concrete gap and continue through an already authorized direct execution path for ordinary work when possible. Keep `controlled` workflow gates intact.

For an installation check, use the target interpreter with `-I launch.py --verify-install` and read the integrity and import fields. Check `affected_file` for payload errors and reinstall from the trusted source if a file is missing or changed. Use a fresh directory if an overwrite reports an unmanaged resource. For runtime acceptance, start the temporary copy with `-I launch.py`, run SDK `initialize` and discover the tools below. Schema reuse tokens are scoped to the running deployment and project. After moving or switching a release, request complete definitions if the old token no longer matches. A manager switch affects subsequent launches. Verify the server identity in a fresh process before relying on the new release. The installation check and constructed fixture calls establish software behavior. Run-specific numerical convergence and scientific qualification require their own evidence.

On `install_runtime_in_use`, leave the current session on its installed bytes and retry after it exits. Use the manager and a new release directory when an active session needs to continue across the upgrade. On `install_recovery_required`, verify the listed sibling backups and pass the exact selected backup to `tools/codex_install.py recover --install-root ... --backup ...` while the original path is vacant. If recovery returns `install_recovery_backup_integrity_failed`, retain that backup and inspect `integrity_detail` before selecting another candidate. On `manifest_launcher_release_mismatch`, verify the bound path and inspect the source and release IDs before reinstalling from the intended source.

For a running session, call `chem_compute_list_servers` with `{"compact":true}` and pass its `server_version` to `tools/mcp/runtime_parity.py tools/mcp <registered launcher> --python <registered interpreter> --session-version <server_version>`. If it returns `session_version_differs`, let pending calls finish and connect again through the same registered launcher. Check the version on the new connection, then request complete definitions for the affected domains. On `retry_probe` repeat the check after activation or rollback finishes. On `fresh_launch_unverified` run the installation check before reconnecting. Reconcile an uncertain write with its task status before replaying it.

Read `runtime_content_match` and `runtime_content_sha256` in the parity report when package handlers changed. If a launch fails before the probe, preserve the returned JSON fields and inspect `missing_dependency` with the interpreter recorded by the report. A missing `psycopg_pool` requires repairing that selected environment and repeating `verify`, while the release files remain usable for integrity inspection.

The compact `chem_compute_list_servers` reply can include `session_binding`. It compares
managed release paths only. For `different_release`, leave in-flight calls alone,
reconnect with the registered launcher, compare `server_version` with a fresh probe
and refresh only the required schemas. Reconcile uncertain writes before retrying.

On `insufficient_storage`, free space on the affected volume and check the existing binding before retrying. On `publication_sync_failed`, verify the original registered path and check which release is visible before repeating a switch or rollback. For an unavailable interpreter or a reported core `dependency`, diagnose using the intended absolute virtual-environment entrypoint and verify again after restoring imports. Optional scientific libraries are checked through the tool that uses them.

For a bound plain `launch.py`, use `tools/codex_install.py migrate --install-root ... --manager-root ... --releases-root ...` to preserve the registration while moving new launches to an independent release. Keep the original program directory while any earlier session may still load its modules. If publication stops after `.migration-ready.json` is written, retry with the same paths. If it stops earlier, keep the candidate directories and choose two new paths. Verify the registered path, inspect `binding_layout` and `launcher.release_root`, then initialize a fresh stdio session and compare versions. Verify manager rollback against the retained independent release. For `manager_release_manifest_mismatch`, `rollback_release_identity_mismatch`, or `installed_source_changed_since_verification`, inspect the reported release and use a verified copy before reconnecting.

A missing Qdrant client leaves MCP discovery and local document retrieval available. With the local retrieval profile, use the following call after importing the documents. Replace the path with the project root. Inspect each result's source reference before drawing a conclusion from the matched text. If a Qdrant-specific operation fails to import its client, verify that dependency in the interpreter running the MCP server and retry that operation.

```json mcp=services_search_query case=local-without-qdrant
{
  "project_root": "/absolute/project",
  "query": "copper adsorption",
  "mode": "lexical",
  "top_k": 3
}
```

For known tools on multiple servers, request their complete schemas in one discovery call. The example checks a direct project tool and a routed VASP tool together.

```json mcp=chem_compute_list_tools case=grouped-schema-reuse
{
  "selections": {
    "compute": ["chem_compute_project_status"],
    "vasp": ["vasp_kpoints_plan"]
  },
  "detail": "full"
}
```

- For the identical request, pass its top-level `schema_version` as `if_schema_version` when you still hold its complete response. A `not_modified` response confirms that response can be reused.
- For a changed selection, pass `known_tool_versions` as a map of server to canonical tool name to per-tool `schema_version`. Declare only rows you still hold and use the original detail and mode. `tools` contains complete rows for entries that need to be read again. Insert the locally held rows listed in `reused_tools` at their zero-based `position` values. Keep the returned routing metadata and check all inputs before invoking a tool. Use one of the two version parameters per request.
- When you lack a retained schema, omit its version to fetch the whole row. Use the discovery `next_call` to find a missing tool or server. Use `refresh=true` on the affected domain to rebuild its catalog and return the requested definitions in full. Other domains can still use their cached definitions. Server-side `schema_cache_hits` counts cached definitions and says nothing about the client's retained rows or authorization to execute.
- In the next session, send the revised `selections` and the versions of the rows you retained. `invalidated_tools` identifies changed definitions and names unavailable in the inspected servers. Replace changed definitions with the returned rows, discard unavailable ones, and use `position` to restore the requested order. A missing requested name returns `unknown_tool`. Inspect `missing_tools` for corrections and use `next_call` to recover the remaining selection or open a suggested exact schema. Keep `index`, `summary`, `input` and `full` versions distinct.

For named selections assembled from older tool names, set `allow_partial=true` to receive the exact matches in the same call even when a name is absent. On `status="partial"`, use only the verified rows and inspect `error.details.missing_tools` before following a suggested correction. Reuse positions count the successfully matched tools in request order.

```json mcp=chem_compute_list_tools case=partial-named-selection
{
  "selections": {
    "vasp": ["vasp_kpoints_plan"],
    "spectroscopy": ["spectroscopy_broaden_iir"]
  },
  "detail": "full",
  "allow_partial": true,
  "text_mode": "summary"
}
```

Use `search_servers`, `stage` or `query` to narrow a catalog search before opening complete schemas. `limit` bounds each page. Continue with `next_call`, which pins the ordered catalog selection and carries held versions for the remaining matches. Pages above `detail="index"` also bind the registered schema definitions. Apply any invalidations as you read each page. If a cursor expires after a change, use the returned restart call and add the versions you still hold for the new selection. Reuse positions are relative to the current page. If a grouped exact request returns `correction_call`, it can retrieve the proposed definitions together. Check the canonical names and routes before invocation.

In an `analyze` search, `md` resolves to `md-analysis`. Use the canonical server and tool from the returned row when requesting exact schemas and running the operation.

```json mcp=chem_compute_list_tools case=paged-capability-search
{
  "search_servers": ["chem-compute", "vasp"],
  "stage": "prepare",
  "detail": "index",
  "limit": 2
}
```

Use the following exact selection with clients that read `structuredContent`. It retains the full input definitions and returns a short status in the text block. Text-only clients use the default `text_mode="full"`. Paged summaries include the `next_call` cursor in both response channels. Use `detail="contract"` for complete input and output definitions with annotations. Use `detail="full"` for examples, extracted defaults and aliases as well. A `partial` result identifies a catalog that could not be loaded under `unavailable_servers`. Keep successful entries and retain held versions for unavailable domains. Retry those domains using `retry_call` for paged searches or `next_call` for exact selections. Catalog visibility is separate from execution authorization.

```json mcp=chem_compute_list_tools case=structured-schema-reuse
{
  "selections": {
    "compute": ["chem_compute_project_status"],
    "vasp": ["vasp_kpoints_plan"]
  },
  "detail": "input",
  "text_mode": "summary"
}
```

For an eligible local read, `chem_compute_call_tool` also accepts `text_mode="summary"` when the client reads `structuredContent`. Successful reads retain their units, diagnostics and provenance in the structured result. A mixed batch also includes full failed rows under `unsuccessful_items` in the text summary. Other calls retain full text. For a local batch, use `result_versions=true` on the first call. On a later call pass `known_result_versions` for batch IDs whose complete `result` bodies you still hold. Each item follows the current validation and execution path. A matching item has `result_reused=true` and a null `result`; combine its retained body with the current item metadata. Omit the held versions to recover bodies you no longer have.

To recover full diagnostics for one row, send only that row in `batch` with the original common arguments. Omit `fields` and `known_result_versions`. A text-only client can request `text_mode="full"`.

Use per-row `server`, canonical `tool` and `arguments` to combine independent local reads in one request. Fetch their full definitions with `selections` and confirm `local_batch=true` for each tool. A mixed batch rejects remote operations, output writes and VASP persistent cursors per row. Read each row's routing identity and stage response, then retry only the failed IDs after correction. In assist and reproducible mode, `reuse_execution=true` may cache eligible inline calculations across processes. A row without that capability returns `execution_reuse_unavailable`. Retry it separately with `reuse_execution=false`. Result versions apply separately to each routed row. The example gives a dimensionless mesh and a broadened trace on an input wavenumber grid in cm⁻¹. These local operations provide planning and numerical postprocessing evidence.

```json mcp=chem_compute_call_tool case=mixed-local-reads
{
  "batch": [
    {"id": "mesh", "server": "vasp", "tool": "vasp_kpoints_plan", "arguments": {"strategy": "gamma", "mesh": [2, 2, 1]}},
    {"id": "trace", "server": "spectroscopy", "tool": "spectroscopy_broaden_ir", "arguments": {"peaks": [{"frequency": 1000, "intensity": 2}], "fwhm": 20, "x_min": 980, "x_max": 1020, "step": 1}}
  ],
  "max_workers": 2,
  "result_versions": true,
  "reuse_execution": true,
  "text_mode": "summary"
}
```

On a client deadline, send MCP `notifications/cancelled` for the outstanding local read if the client supports it. An already running synchronous read may finish its cleanup. Retry the affected read through the same tool after reconnecting. A saturated server returns `local_batch_busy` before running any item. Retry that batch after an outstanding batch finishes. Cluster jobs have their own cancellation workflow and are outside this local batch path.

If an execution row reports `domain_catalog_unavailable`, use its `next_call` to refresh and verify the selected tool before retrying those rows.

Check `execution_reuse_available` in the exact definition. Set `reuse_execution=true` for POSIX local batches of inline `vasp_kpoints_plan`, `md_analysis_diffusion_from_msd`, or `spectroscopy_broaden_ir` calls in assist or reproducible mode. This opts into reuse under the current project and evidence root. If `execution_cache_available=false`, the batch used the normal handler path. Each item passes current argument validation and authorization. A cache hit has a fresh `run_id`, `execution_reused=true`, and `handler_executed=false`. Use `result_versions` independently to track reply bodies. Omit `fields` to recover all diagnostics. Set `reuse_execution=false` to run the handler again. The KPOINTS plan gives the requested mesh and shift. MSD diagnostics preserve the declared units, fit window and limitations. Scientific qualification requires evidence from the underlying calculation.

If a local batch definition lacks `execution_reuse_available`, do not request reuse. A request with `reuse_execution=true` fails before any item handler runs with `execution_reuse_unavailable` and `error.details.retry_with.reuse_execution=false`. Retry the same validated batch with `reuse_execution=false` when normal local parsing or validation is appropriate.

For IR broadening, supply peak positions, widths and grid coordinates in the same wavenumber units. The example uses cm⁻¹ and a peak intensity of 2 in the input intensity units. Use the projected point count to check the grid and retrieve `xy` for plotting. This operation generates a numerical broadening trace. Peak identity, calibration and experimental agreement require separate evidence. Correct invalid grid or work-budget errors before retrying the affected item.

```json mcp=spectroscopy_broaden_ir case=inline-infrared-batch
{
  "server": "spectroscopy",
  "tool": "spectroscopy_broaden_ir",
  "arguments": {
    "peaks": [{"frequency": 1000, "intensity": 2}],
    "fwhm": 20,
    "x_min": 980,
    "x_max": 1020
  },
  "batch": [
    {"id": "fine", "arguments": {"step": 1}},
    {"id": "coarse", "arguments": {"step": 2}}
  ],
  "fields": ["point_count"],
  "max_workers": 2,
  "reuse_execution": true,
  "result_versions": true,
  "text_mode": "summary"
}
```

For VASP live parsing, batches can resume with `incremental=true` and `persistent_cursor=true`. Send each path's last `observation_version` as `if_observation_version`. If the router rejects a combination with `result_versions` or `known_result_versions`, omit both router options and retry. Persistent cursors track parser progress under `CHEM_COMPUTE_EVIDENCE_ROOT`. An unchanged observation alone cannot establish convergence.

```json mcp=vasp_kpoints_plan case=versioned-local-read-batch
{
  "server": "vasp",
  "tool": "vasp_kpoints_plan",
  "arguments": {"strategy": "gamma"},
  "batch": [
    {"id": "small", "arguments": {"mesh": [2, 2, 1]}},
    {"id": "large", "arguments": {"mesh": [4, 4, 1]}}
  ],
  "max_workers": 2,
  "result_versions": true,
  "text_mode": "summary"
}
```

```json mcp=md_analysis_diffusion_from_msd case=reusable-inline-msd
{
  "server": "md-analysis",
  "tool": "md_analysis_diffusion_from_msd",
  "arguments": {
    "time": [0, 1, 2, 3, 4],
    "dimensions": 3,
    "time_unit": "ps",
    "msd_unit": "angstrom^2",
    "fit_start": 0,
    "fit_end": 4
  },
  "batch": [
    {"id": "first", "arguments": {"msd": [0, 1, 2, 3, 4]}},
    {"id": "second", "arguments": {"msd": [0, 1, 2, 3, 4]}}
  ],
  "max_workers": 2,
  "reuse_execution": true,
  "result_versions": true
}
```

## Preview a fixed-frame batch before submission

Call `chem_compute_campaign_evidence_matrix` on `compute` with `tasks=[]` and
`efficiency.budget`. This local preview neither submits work nor modifies a lease.
Supply one demand ID per consumer. Use the SHA-256 of the exact input frame
(atom order, coordinates and cell), the engine and version, full method including
basis, potentials and numerical settings, environment including solvent and
boundary conditions, constraints, charge and spin multiplicity. For more complex
spin initialization include the settings in the method identity. Use explicit
“none” or “gas” only when established. Separate methods or frames need separate
items. A stage list requests independent counts on that frame. When a downstream
stage needs optimized coordinates, replan using the actual final frame before
considering reuse. Do not claim chemical equivalence from a formula or filename.
Use `input_sha256` for an exact input revision, `boundary` for the physical
boundary conditions, and `reference_state` for the reference convention.
These optional bindings apply per item or through defaults. A missing binding
does not match an explicit one. Omit unspecified fields, never clear a default
with null. If an ID has conflicting or malformed copies, correct all copies
before counting that consumer or deducting its reviewed work.

```json mcp=chem_compute_campaign_evidence_matrix case=budget-shared
{
  "tasks": [],
  "efficiency": {
    "budget": {
      "defaults": {"engine":"orca","version":"6.0","method":"PBE0/def2-SVP TightSCF","environment":"gas","boundary":"isolated","reference_state":"gas:1bar","constraints":"none","charge":0,"multiplicity":1},
      "items": [
        {"id":"A","structure_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","stages":["optimization","single_point","vibration"]},
        {"id":"ref-A","role":"reference","structure_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","input_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","stages":["single_point"]},
        {"id":"ref-B","role":"reference","structure_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","input_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","stages":["single_point"]}
      ],
      "rates": {"currency":"CNY","source_ref":"illustrative quote","minor_per_stage":{"optimization":100,"single_point":20,"vibration":300}}
    }
  }
}
```

This synthetic quote gives five demands and four unique jobs, including one
shared reference. The estimate is 440 fen. Use documented per-stage prices in
the currency's minor unit. An absent price leaves the affected total unknown.
Put the previous `items` and their own `defaults` in `previous` to see added,
removed and retained jobs at the same rates. A solvent replacement can leave
`net_change` at zero while all changed jobs incur a new cost. Use `added`
for the new work relative to that plan and `required` for all work still
without verified results. A retained plan never counts as a completed job.

Review `details` with `offset` and `detail_limit` (default 20, maximum 200).
New jobs appear first with `unit_fee_minor` and `required_fee_minor`. Review
`removed_details` using `next_removed_offset` separately. Use `detail_limit=0`
for counts and prices alone. Each job lists up to ten consumer IDs.
To estimate savings, supply one current
review per key in `receipts` with `key`, `structure_sha256`, `result_id`,
`source_ref`, `accepted`, `integrity_passed`, `artifact_sha256` and independently
rechecked `observed_sha256`. Only a matching accepted result with verified
integrity and no withdrawal reduces the count. The preview checks supplied
evidence and does not open artifacts. For `partial`, inspect `errors` and
`next_error_offset`, repair ambiguous IDs or evidence and rerun. Counts for
valid items alone do not establish a full budget. Before actual execution,
reconcile pending jobs separately against the project and scheduler.

Before estimating a run from a node snapshot, distinguish the nominal
`node_class` from `effective_cpus` after reservations and
`schedulable_idle_cpus` at observation time. Null values remain unverified.
Never subtract reservations twice. In this fixture the first node has no
available CPU, the middle two match running work, and only the last has 20
available CPUs. Recheck the current queue and lease before acting.

核对节点内存时读取 `remote_node_status` 的 `slurm_real_memory_mib`。这是调度器配置的 [RealMemory](https://slurm.schedmd.com/slurm.conf.html#OPT_RealMemory)，单位 MiB。系统空闲内存不能替代它，分区限制、系统保留量和其他分配仍会压低可用值。声明 `minimum_real_memory_mib` 时，只保留有明确容量且不低于所需单节点内存的节点。缺省时保持原筛选条件。提交回执不明确时，先核对专用目录中的提交锁、队列和账务，不能据报错或空队列直接重投。

旧版调度器没有可调度核数时，资源策略仍从 Slurm `%C` 读取空闲核上限 `idle_cpu_upper_bound`。上限为零或节点已分配完时不列入当前可用候选。上限大于零可能包含保留核，不能据此认定立即可运行。核数和内存分别核对。

- VASP 和 Gaussian 的 `node_strategy.memory_capacity` 中，`within_capacity` 只表示请求未超过配置上限，`unknown` 表示缺少可靠上限，`not_requested` 表示未显式申请内存。查 `memory_rejections` 逐节点核对。空闲内存、空闲核和允许排队都不能豁免容量限制。
- VASP 固定单节点时，`mem_per_cpu` 按 `ntasks × cpus_per_task` 折算到每节点。多节点、整节点或显式覆盖 jobsub 使用 `mem`。原生模板已有 `--mem-per-cpu` 时保留它，不叠加 `--mem`。
- Gaussian 批量清单按分配核数计算内存总量并核对 Link0。指定节点执行前复用一次只读快照，显式 `only_idle_nodes` 的预览也会查询。查看单项 `resource_contract` 和 `blockers` 排查冲突。
- 作业号相同但数组、重启或集群标识冲突时，保留控制器状态，先对账再计费。回收不全时只补传缺项，核实完整性后再分析。

节点策略的开关使用布尔值。同一节点多条记录合并分区，核数或状态矛盾时查看 `rejected_nodes`。实测可用分区为空时不选该节点。`partition_evidence=unknown` 表示尚未取得分区信息，提交前仍需核实。

```json mcp=chem_compute_campaign_evaluate_resource_policy case=memory-capacity
{"nodes":[{"node":"small","cpus":4,"slurm_real_memory_mib":1},{"node":"big","cpus":4,"slurm_real_memory_mib":1024},{"node":"unknown","cpus":4}],"policy":{"minimum_real_memory_mib":1024}}
```

```json mcp=chem_compute_campaign_evaluate_resource_policy case=budget-capacity
{
  "policy":{"only_idle_nodes":true,"avoid_nodes_with_running_jobs":true},
  "nodes":[
    {"node":"cpu01","state":"idle","cpus":24,"effective_cpus":20,"schedulable_idle_cpus":0},
    {"node":"cpu02","state":"idle","cpus":24},
    {"node":"cpu03","state":"idle","cpus":24},
    {"node":"cpu04","state":"idle","cpus":24,"effective_cpus":20,"schedulable_idle_cpus":20}
  ],
  "active_jobs":[{"JobState":"RUNNING","NodeList":"cpu[02-03]"}]
}
```

## Reconcile interrupted work and count costs

An uncertain submission takes precedence over a prepared stage or a monitor
hint. Check `chem_compute_campaign_idempotency_check` against the supplied
task, ledger and active jobs before considering a replacement. A clear result
covers only that input snapshot and grants no authority. This example must
block even though the ledger still says prepared.

已有作业编号时同时传入任务的 `target`、`job_id` 或 `job_ids` 以及调度状态。保留当前提交回执和监控快照。提交结果未知、回执持久化失败、快照与任务目标或编号不一致时，重试和下游推进都要先对账。只给出编号而没有终态时，补充同一目标、同一编号的账务记录。数组父号下仍有运行子任务时，先逐项对账。

传入已知的 `WorkDir`、`SubmitTime`、`SLUID` 和退出证据。同号记录互相矛盾或目录含 `..` 时，先核实身份。队列中的[数组范围](https://slurm.schedmd.com/job_array.html)只用于防重复，不能据此接管或撤单。多作业中仅部分有终态且无其他冲突时，按 `existing_job.job_ids` 补查尚缺的编号。

```json mcp=chem_compute_campaign_idempotency_check case=budget-pending
{"task":{"task_id":"calc-A","workdir":"/batch/A"},"ledger_tasks":[{"task_id":"calc-A","state":"PREPARED","submission_uncertain":true}]}
```

核对批次时，`chem_compute_campaign_validate_ledger` 和 `chem_compute_campaign_plan_dag` 沿 `deps` 中的任务 ID 逐级核对上游证据。即使直接父项留有完成回执，更早的结果被撤回或缺失时，下游仍须等候。查看依赖图的 `task_blockers` 和 `dependency_blockers`，遇到 `dependency_ancestor_blocked` 就沿父项查到最早的异常。核实身份和回执后重新规划，不重复提交已完成的计算。

下例只有 `independent` 就绪。把同一组 `ledger.tasks` 作为 `tasks` 传给依赖图入口可核对原因。

```json mcp=chem_compute_campaign_validate_ledger case=chain-review
{"ledger":{"tasks":[{"task_id":"relax","engine":"vasp","workdir":"/batch/relax","state":"RUNNING"},{"task_id":"static","engine":"vasp","workdir":"/batch/static","state":"PREPARED","deps":["relax"]},{"task_id":"independent","engine":"orca","workdir":"/batch/mol","state":"READY"}]}}
```

使用上游结果时传入原始 `completion_receipt`，保留任务、运行、尝试、输出引用顺序和签发时间。可选的 `produced_evidence_refs` 用非空字符串组成的数组。出现 `dependency_completion_receipt_mismatch` 或 `dependency_completion_output_invalid` 时，从原任务重新读取回执与产物清单，不要替换路径、手改编号或重投。队列在列出和领取任务时分别复核整条依赖链。文件内容仍由回收环节验证，回执一致不代表计算收敛。

`chem_compute_campaign_plan_followups` 的 `bridge_batch` 则用 `depends_on`。发现 `dependency_cycle_in_lineage` 时检查本项及其上游的环，遇到 `unique_dependency_ids_required` 时改为不重复的非空 ID 数组。独立项照常处理。用上次的 `snapshot_token` 作为 `since_token`，只在 `changes` 中提交修正项，复查受影响的分支。

任务表使用非空文本填写 `task_id`、`engine`、`workdir` 和 `state`。显式阻断项或失败的 `gate` 优先于 `READY`。未开始任务可使用 `PENDING` 表示尚待检查。父任务有完成回执但判定待核、冲突或已撤回时，查看 `dependency_blockers`，核实后再推进依赖项。调度快照传对象，作业编号传正整数或非空文本。

Use `chem_compute_project_reconcile` first if a dispatch reply was lost. A
different owner, start time for an established allocation, or conflicting
numeric raw job ID requires independent verification before using the cost,
reading that job's logs or retrying. The raw scheduler observation remains
available for investigation. A verified new allocation must have its own
cost evidence. A new lease never changes earlier execution records.
For an offline history binding conflict, the matrix blocks the aggregate.
Inspect `history_diagnostics.unaffected` separately and correct the conflicting
receipts (first 20 IDs shown) before publishing a historical snapshot.
Clipped states do not close a cost window. An explicit nonzero exit status
or signal contradicts a successful result even on a completed allocation.
Keep its measured cost and investigate the exit before claiming success.

For remote project collection, request full receipts. After a partial copy,
repeat collection for the original file set. Verified local files are reused.
Supply the full native receipts in one attempt's `collection_receipt` array
to `chem_compute_campaign_evidence_matrix` with `efficiency={}`. Use only
events with the same calculation, job, target and directory. Duplicate event
IDs count once. `transfer_bytes_bounds` and `transfer_s_bounds` cover verified
payload bytes and copy time, with unknown upper bounds for per-call evidence.
Discarded fragments, protocol overhead and missing calls remain unmeasured.

When recording recovery, state the modified inputs explicitly. A change to
the medium or spin changes the scientific comparison. Replan with the
replacement settings even if the job count stays constant. A false change
flag alone never establishes reuse.

记录替代任务时分别传原任务和新任务的 `task_id`、`target` 与工作目录。原任务原地续算沿用原历史，不生成指向自身的替代关系。`changed_parameters` 可按层级填写方法、环境、约束和自旋等变化，调度核数或时限调整单独放在 `resources` 下。

`changed_scientific_fields` 列出已声明或已比出的变化。仅一侧有值的字段见 `unpaired_scientific_fields`。如果没有其他确定变化，`scientific_system_changed=null`，需从对应版本的输入补证。路径相同不能证明科学设置相同。

```json mcp=chem_compute_campaign_record_recovery_lineage case=budget-medium
{"parent_task":{"task_id":"A"},"recovery_task":{"task_id":"B"},"changed_parameters":{"environment":"CPCM(water)"}}
```

When a worker exits, check its heartbeat, the recorded job and the scheduler separately. Resume monitoring through the existing monitor. Reconcile unknown dispatches against the recorded work directory, input hashes and job ID before dispatching any remaining batch items. Preserve accepted receipts on local record failures and never replay uncertain mutations.

Use `chem_compute_campaign_evidence_matrix` for read-only evaluation. Supply matching project and allocation receipts, one row per attempt, with distinct result IDs for physically distinct accepted results. Report pending outcomes and bounds. Keep ML CPU, GPU, DFT, queuing, transfer and delivery times separate. To test an intervention, match A/B/C runs by original geometry, method, acceptance rule and environment, reserve metals and parent groups, and retain failures. Check recall, false exclusions and identity before interpreting cost per accepted result.

下例两次共用 4 核时。第二个任务的判定冲突，结果为待核，保留原耗时，只有第一个结果计入 `unique_valid`。查看 `rows[].blockers` 并回查原始证据。若一项分析输入无效，按 `section_errors` 定位。依赖无效效率输入的配对比较暂停，独立的帧比较仍可读取。

```json mcp=chem_compute_campaign_evidence_matrix case=receipt-conflict
{
  "tasks": [
    {"task_id":"a","system_id":"A","attempt":1,"state":"COMPLETED","accepted":true,"result_id":"ra","dft_core_hours":2},
    {"task_id":"b","system_id":"B","attempt":1,"state":"COMPLETED","accepted":true,"result_id":"rb","dft_core_hours":2,"gate_status":"BLOCK","gate":{"status":"PASS"}}
  ],
  "efficiency":{"closed":true}
}
```

The efficiency report exposes `C_valid` and `P_first` explicitly. `C_valid.value` counts distinct accepted `result_id` values. The count bounds allow unresolved outcomes to add distinct results. `C_valid.rate_bounds` instead uses the count of systems with a valid result divided by the number of supplied systems. Repeated attempts for one system can change the distinct result count. They contribute at most one system to the coverage rate. For first submission, skip only a contiguous sequence of earlier attempts explicitly marked `submitted=false`. Count each submitted system once. A missing scheduler acknowledgement stays pending in `first_scheduler_acceptance`; scheduler acceptance does not establish scientific acceptance. A submission with missing first-attempt evidence enters `P_first` as pending, even when a later retry passed. A closed window with no pending outcomes can provide a final rate. `cost_per_valid_result_bounds` keeps DFT/MLIP allocation hours, GPU-hours, transfer seconds, queue seconds and human seconds as separate quantities. An open accounting window withholds upper cost bounds.

For A/B/C, keep `rotation_group` in the same metal split even when rotated files have different hashes. Geometry and rotation identities shared across parent names within the split form one statistical unit for uncertainty. Use `per_stratum` and `seed` for uniform draws within the metal × facet × adsorbate strata. Set `stratify_by` to add available design dimensions such as site, generator, model version, weight hash, settings, acceptance rule, environment or hardware. Each selected dimension must be present on every origin. Fine strata can increase the draw to a census and enlarge the result payload, so check the returned inclusion probabilities and selected roster before interpreting cost or uncertainty. `finite_roster` reweights each stratum by its population and provides a finite-population sampling standard error when each incomplete stratum has at least two measured pairs. This targets the supplied roster of configurations. The parent-weighted statistic targets parent means. Missing sampled outcomes withhold the roster estimate, and a partial roster cannot establish a full near-degenerate top-k set or trigger a workflow priority. [Stratified sampling](https://online.stat.psu.edu/stat506/Lesson06)

`paired-dft.v2` retains the latest scheduler state, the first still-supported `acceptance_attempt`, first-force evidence and per-arm retry cost bounds. A withdrawn acceptance requires `withdrawal_source_ref` and removes the result from scientific counts while retaining its resource use. `decision_reasons` explains why a trial remains observational or cannot be prioritized. `roster_bounds` on binary outcomes bounds acceptance or identity differences over the full supplied roster when only a sample is labelled. A cost comparison with mixed hardware, resource profile or shared-clean-reference evidence remains unqualified. For `mixed_dft_cost_basis`, compare actual `allocated_cpus` and `allocated_gpus` on every attempt, including failed retries. Keep their costs even when no strategy can be ranked. Use actual execution receipts, not a preview or cost-only row, for accepted endpoints.

Give each attempt a positive integer starting at one. Keep system, demand and result IDs as nonblank text. Keep event and fault IDs in a single encoding, either nonblank text or integers. Count a task event once across attempts. Give a fresh collection its own event ID. Use JSON booleans or `null` for predictions, reviews, acceptance, verification, replacement, recurrence and follow-up flags.

For each fault, check the latest attempt and its continuous history. When a follow-up deadline is supplied, use finite nonnegative seconds on one clock and require `observed_s >= followup_until_s`. A later success preserves an earlier recurrence. An empty denominator gives `final_rate=null`. A reported replacement without a `result_id` cannot complete a workflow. With `paired.from_tasks`, record costs on the corresponding task. `observed_core_hours` is a lower bound before allocation. Screening metadata cannot fill missing cost observations.

### Independent endpoint checks

Read each comparison's `status` and `reason` in a partial reply. A frame marked `not_evaluated` contributes no score. When `raw_forces_available=false`, use only `groups.<name>.active` and `rigid.active` where supplied. Recover the original raw vectors before calibration, training-label export or ranking. See the [ML runbook](../../chem-ml-real-compute-runbook/SKILL.md) for an active-only projection example.

Evaluate independent endpoints with `validation.frames` on `chem_compute_campaign_evidence_matrix`. The synthetic example tracks an OH group on a single Cu site. Expect one site match, one dissociation match and a 0.1 eV drop. Change only `dft.converged` to `false` to check recovery. The response becomes `partial`, retains the geometry with `geometry_only`, removes the energy difference and excludes the observation from both accuracy denominators. Restore verified evidence before recomputing. A confirmed change of species can still supply an independent dissociation label.

For a second check, change only `dft.energy_kind` to `sigma_zero_energy`. Expect `partial` with `dft_relaxation_drop_issue=mixed_dft_energy_conventions` and both independent labels intact. Recover values on the same energy convention before subtracting. A screening `energy_conflict_count` leaves affected ranks unknown while retaining the observed sample and its validity counts.

For force calibration, keep parent IDs, material IDs, rotation groups and sample source hashes consistent. Linked samples count once. Use distinct model versions for distinct weights and compare one DFT setup within each group. Resolve conflicting provenance before requesting advice.

Give each DFT frame a stable `dft.observation_id`. It is global when used alone or local to the 64-digit hexadecimal `dft.artifact_sha256` when both are present. Keep both fields unchanged on replay. Force calibration links these observations across splits. Repeated values count once per model version. Conflicting bins, spreads or errors require checking the source. For endpoint scores, each observation carries equal weight after averaging distinct model votes. Inspect `endpoint_observations` for repeats and conflicts. Without a frame ID, eligible rows count only in `unkeyed` and `unkeyed_correct` or `calibration.unkeyed_observations`. They make the matrix `partial` and contribute neither independent votes nor calibration errors. [Recover frame IDs](../../chem-ml-real-compute-runbook/references/workflows.md#恢复-dft-帧的独立计数) from the original run. A contradictory label or a changed vote from the same model excludes only that observation from the affected metric. The frame comparisons remain available.

```json mcp=chem_compute_campaign_evidence_matrix case=independent-endpoint
{
  "tasks": [],
  "validation": {"frames": [{
    "candidate_id": "ads-01", "endpoint": true, "stable_substrate": [0],
    "atom_map": [0, 1, 2], "geometry_tolerance_angstrom": 0.000001,
    "ml": {"geometry":{"species":["Cu","O","H"],"cell_angstrom":[[3,0,0],[0,3,0],[0,0,12]],"pbc":[true,true,false],"positions_angstrom":[[0,0,0],[0,0,2],[0,0,3]]},"active_mask":[[0,0,0],[1,1,1],[1,1,1]],"charge":0,"magnetic_state":"ISPIN=1","site":"top","dissociated":false,"dft_settings_hash":"pbe-fixed","dft_single_point_ev":-5,"dft_energy_unit":"eV","dft_energy_kind":"free_energy","dft_energy_reference":"same_cell"},
    "dft": {"observation_id":"example-relaxation:final","geometry":{"species":["Cu","O","H"],"cell_angstrom":[[3,0,0],[0,3,0],[0,0,12]],"pbc":[true,true,false],"positions_angstrom":[[0,0,0],[0,0,1.9],[0,0,2.9]]},"active_mask":[[0,0,0],[1,1,1],[1,1,1]],"charge":0,"magnetic_state":"ISPIN=1","converged":true,"settings_hash":"pbe-fixed","energy_ev":-5.1,"energy_unit":"eV","energy_kind":"free_energy","energy_reference":"same_cell","independent_label":true,"site":"top","dissociated":false}
  }]}
}
```

### Sampled cost comparison

The following A/B/C example pairs rotated members within the same holdout partition. Inspect the per-parent differences and unobserved results before comparing costs.

```json mcp=chem_compute_campaign_evidence_matrix case=paired-sampled-cost
{
  "paired": {
    "holdout_metals": ["Cu"],
    "per_stratum": 1,
    "seed": 5,
    "stratify_by": ["metal", "facet", "adsorbate", "model_version"],
    "origins": [
      {"pair_id":"one","parent_id":"p1","initial_hash":"sha1","rotation_group":"rot1","metal":"Cu","facet":"111","adsorbate":"NO","model_version":"m1","dft_settings_hash":"s","acceptance_rule":"intact","environment":"cpu"},
      {"pair_id":"two","parent_id":"p2","initial_hash":"sha2","model_version":"m1","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"s","acceptance_rule":"intact","environment":"cpu"},
      {"pair_id":"three","parent_id":"p3","initial_hash":"sha3","model_version":"m1","metal":"Cu","facet":"100","adsorbate":"NO","dft_settings_hash":"s","acceptance_rule":"intact","environment":"cpu"}
    ],
    "runs": []
  }
}
```

Declare `window_complete=false` for an incomplete workflow accounting window. Each bound gives a supported lower and upper value. A null upper value indicates missing evidence. Supply `upper_bounds` inside the workflow only for documented ceilings that cover the full accounting scope. The supported fields are `elapsed_s`, `fee` in the workflow currency, `dft_core_hours`, `mlip_cpu_hours`, `gpu_hours`, `queue_s`, `transfer_s` and `human_s`. Use `cost_only=true` for shared clean-substrate or one-time model-load systems. These rows count toward resource totals and workflow stages, while `C_valid`, `P_first` and scientific acceptance counts exclude them. Give `value` and `source_ref` for each ceiling. A cap below known observations blocks the request. A complete accounting window can establish measured resource costs even when all attempts failed or scientific review is pending. Count measured resources from cancelled and retried attempts. For accepted reuse, record a separate verified replacement and its incremental costs. Supply an explicit zero when the accounting evidence confirms zero consumption. Report delivery from first preparation through the first scientific acceptance of each required stage, including elapsed time spent on earlier attempts. Successive jobs still contribute costs if they run after an accepted result. [Nextflow execution trace](https://docs.seqera.io/nextflow/reports)

Use stable result IDs across duplicate accepted outcomes. With `closed=true` and a contiguous attempt history, `unique_valid_bounds` counts identified results at the lower end and allows at most one new result per unknown outcome or accepted attempt without an identifier. These are bounds conditional on the supplied cohort. If the cohort is open or an attempt is missing, the upper end is unknown. The exact `dft_core_hours_per_valid` requires complete DFT accounting and resolved outcomes. The upper end of each `cost_per_valid_result_bounds` entry divides the known total by the number of already identified accepted results, which can still be computed with reviews pending. `queue_s` is the recorded subtotal of closed episodes. Supply each episode with `queued_s` and `started_s` or `cancelled_s`. For an open episode use `observed_s` so its wait contributes only to the lower end of `queue_s_bounds`. Record requeues as separate episodes from the original timestamps. Slurm's `Submit` can reset on requeue. [Slurm sacct fields](https://slurm.schedmd.com/sacct.html)

For `focus_system_ids`, `missing_receipts` means no supplied attempt matched the ID and `missing_costs` means attempts matched but all displayed costs were unknown. The attempt-level `reuse` fraction describes verified replacement flags. Check `verified_reuse_with_result_id` and the workflow's `reused` stages for replacements that carry a result identity.

For Slurm allocation receipts, CPU core-hours use the `AllocCPUS` count and GPU hours use the explicit aggregate `gres/gpu` in `AllocTRES`. Multiply each count by `ElapsedRaw` in seconds and divide by 3600. These metrics measure allocated resource time. Keep `TotalCPU` and scheduler-step times separate. An absent aggregate leaves GPU hours unknown unless the caller supplies trusted allocation or consumption evidence. [Slurm accounting examples](https://jhpce.jhu.edu/slurm/tips-sacct/)

Set `report_execution=true` on a workflow to distinguish the union of the observed execution intervals from the delivery span. Supply `execution_started_s` and `execution_stopped_s` in the same clock as `prepared_s`. An ongoing attempt uses `observed_s` as a lower-bound endpoint. Use `execution_skipped=true` only with verified evidence that an attempt never ran. Hardware groups keep physical CPU and GPU consumption identifiable. Paired screening compares measured execution-union wall time only where both arms have fully evidenced windows on a comparable hardware basis.

For offline history use `efficiency.history` with `inputs`, `receipts` and optional saved `snapshot`, `allocations` and independent `reviews`. The archive contains relative input and submission paths. Match the absolute snapshot and allocation directory under the same `remote_root`. Supply `snapshot_observed_s` as Unix seconds and preserve any `snapshot_error`. Add local `observed_hashes` to an input only after reading those files. The archive reports local hash coverage and excludes `00_clean` references from adsorption counts. A review names the job, absolute workdir, manifest `poscar_sha256`, review `source_ref` and status `accepted`, `rejected` or `pending_review`. A resolved review also requires the `artifact_sha256` for its checked output. An archived queue label or a local input match alone leaves scientific review missing.

Choose `history.group_by` from metal, facet, adsorbate, anchor, site, generator, model_version, weights_sha256, dft_settings_hash, environment and hardware. Populate these labels in the original manifest, or populate hardware on the corresponding allocation. Unknown labels retain their own group. Use `detail_ids` to trace selected jobs to original supplied records. Supply `group_limit` to bound the number of groups returned. Replay the same archived evidence and group selection with `group_cursor` set to the returned `next_group_cursor`. Totals always cover the supplied cohort. After an input correction, allocation change or review withdrawal, omit the old cursor to start a new traversal. For identity conflicts, check the exact job, root, submitted input hash and review artifact against their sources before submitting a corrected read request. If an accounting export contains multiple conflicting rows under the same job ID, reconcile the allocations before using a total.

For repeated or large reads, publish the validated archive with `save_snapshot=true` using the existing private bridge snapshot store under an absolute `CHEM_COMPUTE_EVIDENCE_ROOT`. Use the returned `snapshot_ref`, `group_cursor`, `group_limit` and requested `detail_ids` on subsequent reads. The default returns 20 groups, with 0 for totals or original-row lookup and a maximum of 500 per page. Keep the project and reference fixed. Send revisions as `changes` containing `collection`, `id` and `action`, with a complete `row` for an upsert. Remove a review or allocation to withdraw that evidence. Send the updated observation timestamp or error in `snapshot_metadata` when the archived observation changes. Distinct revisions can share a parent and keep earlier references readable. Use `compare_to_ref` to identify changed or removed original records and pass `next_change_cursor` back as `change_cursor` with both references fixed. If a snapshot file is unavailable, resend its original archive, including its grouping. These receipts describe a historical observation.

Supply `as_of_s` and `max_observation_age_s` together to assess snapshot age against the caller's time budget. The view reports `stale`, `within_age_budget` or `unknown` and retains any recorded refresh error. Replaying a snapshot leaves its observation time unchanged.

A revision with only `snapshot_metadata` reuses the saved accounting and scientific record shards. If the scheduler or accounting records changed, include those rows in `changes`. Only advance the observation time for the same cohort when the source provides a new observation.

History results include `report_boundary` and `evidence_coverage`. Inspect the counts of submission records, archived scheduler snapshots, accounting receipts, final CPU/GPU measurements and resolved independent scientific reviews. Zero coverage is a count of available evidence. The corresponding unmeasured cost or outcome stays unknown.

For resized allocations, put independently evidenced resource intervals in `scheduler_receipt.allocation_segments` with `segment_id`, relative `start_s` and `end_s`, and segment-specific `AllocCPUS` and/or `AllocTRES`. Declare `allocation_segments_complete=true` only for continuous coverage of `ElapsedRaw`. Partial segments contribute observed lower bounds. Use individual array task IDs such as `123_4`, and bind requeues to distinct scheduler-proven `SLUID` values or normalized `allocation_epoch` identifiers. Charge monetary fees only from explicit fee evidence in its currency. Slurm Billing TRES is a site-defined weighted resource measure. [Slurm accounting](https://slurm.schedmd.com/accounting.html) · [Slurm sacct](https://slurm.schedmd.com/sacct.html)

For cumulative `accounting_observations`, key the wrapper and every observation by the same `JobId`, `WorkDir`, optional target and allocation epoch. Give each observation `observed_s` and `source_ref`. The most recent observation through `as_of_s` replaces the earlier version in full, including its segments. An empty incomplete segment list records a withdrawal. Equal-time conflicts block evaluation. Nested steps carry diagnostic evidence and contribute zero additional allocation charge. For an explicitly shared allocation use `allocation_share` with `fraction` and one common attribution `source_ref` on each task. The shares apply to allocated CPU and GPU hours. Their sum may be less than one if the cohort covers only part of the allocation. [Slurm job arrays](https://slurm.schedmd.com/job_array.html)

Use task-bound `collection_receipt`, `mlip_receipt` with `mlip_output_hash`, and `intervention_events` with their original event IDs and source references to attach recorded expenses. Model load time is wall time. Conversion to CPU/GPU hours requires allocation evidence. `comparison_window` uses a common `start_s` and `end_s` across A/B/C. Supply attempt preparation and observation timestamps in the same clock and method, hardware and parent identity on each arm. Compare only the pairs with complete comparable evidence.

On a saved history, `group_filter` selects exact values from its declared grouping. The cursor binds the filter and reference. `matching_totals` reports the selected receipts across all matching pages. Cohort totals refer to the whole archive. To repair a damaged record shard, supply `repair_records` with its shard identifier and all original rows in that shard, keyed by collection. The shard identifier is the first two hexadecimal digits of SHA-256 of the UTF-8 record ID. The reconstructed bytes must match the saved digest before the tool restores the shard.

When reconciling scheduler costs, `SLUID`, `sluid` and `allocation_epoch` identify the same allocation. Supply nonempty strings when known. Resolve conflicting records against the scheduler before totaling costs. Keep separate allocations after requeue distinct from cumulative observations of a single allocation.

```json mcp=chem_compute_campaign_evidence_matrix case=allocation-observations
{
  "tasks": [{
    "system_id": "static", "task_id": "static", "attempt": 1, "engine": "vasp",
    "job_id": "12_3", "remote_workdir": "/offline-archive/run",
    "scheduler_receipt": {
      "JobId": "12_3", "WorkDir": "/offline-archive/run", "SLUID": "allocation-1",
      "as_of_s": 30,
      "accounting_observations": [
        {"JobId": "12_3", "WorkDir": "/offline-archive/run", "SLUID": "allocation-1",
         "observed_s": 10, "source_ref": "accounting-10", "JobState": "RUNNING",
         "AllocCPUS": 4, "ElapsedRaw": 900},
        {"JobId": "12_3", "WorkDir": "/offline-archive/run", "SLUID": "allocation-1",
         "observed_s": 20, "source_ref": "accounting-20", "JobState": "COMPLETED",
         "AllocCPUS": 4, "ElapsedRaw": 1800}
      ]
    }
  }],
  "efficiency": {"closed": true, "focus_system_ids": ["static"]}
}
```

To retract scientific acceptance on an attempt, set `acceptance_withdrawn=true` and include `withdrawal_source_ref`. Resource use remains counted. Diagnostic precision and miss rates summarize paired predictions and reviews. The bounds cover unlabeled events conditional on a closed supplied event roster. Intervention seconds retain missing values and expose an observed lower bound in an open window.

```json mcp=chem_compute_campaign_evidence_matrix case=allocation-resize
{
  "tasks": [{
    "system_id": "static", "attempt": 1, "engine": "vasp", "job_id": "12_3",
    "remote_workdir": "/offline-archive/run", "accepted": true, "result_id": "static-result",
    "scheduler_receipt": {
      "JobId": "12_3", "WorkDir": "/offline-archive/run", "JobState": "COMPLETED",
      "ElapsedRaw": 1800, "allocation_segments_complete": true,
      "allocation_segments": [
        {"segment_id": "first", "start_s": 0, "end_s": 900, "AllocCPUS": 4, "AllocTRES": "gres/gpu=0"},
        {"segment_id": "second", "start_s": 900, "end_s": 1800, "AllocCPUS": 8, "AllocTRES": "gres/gpu=2"}
      ]
    }
  }],
  "efficiency": {"closed": true}
}
```

When reopening an archive without job numbers, use `efficiency.history` with
`snapshot_ref`, `group_limit: 0`, and `handoff_limit: 100`. Keep the same
`group_filter` and pass `next_handoff_cursor` as `handoff_cursor` until null.
The `handoff` rows identify relative input directories and available job IDs;
pass those IDs to `detail_ids` for original receipts. The counts cover the
selection, not each page. These are historical attempts, not live job states.
A failed attempt may have been retried. No submission receipt means the
submission is unverified, not that the input was never run.

For the latest **recorded** project actions, group rows by `target` and call
`chem_compute_project_tasks` with `project_root`, `target`, up to 100 unique
`job_ids`, and `view: "results"`. Require a unique `job_matches` entry with the
same full `remote_workdir`, target and any retained task ID. Check the original
receipts and full scheduler identity if the allocation may have changed.
Never infer a match from a relative suffix. Missing/conflicting bindings
require reconciliation, not submission. Use the matched card's `next_action`:
`monitor` for rechecking, `collect` for outstanding retrieval, or `analyze`
for retrieved outputs. Do not repeat collection because an old snapshot says
pending. The lookup neither checks the live queue nor authorizes execution.

```json mcp=chem_compute_campaign_evidence_matrix case=historical-snapshot-read
{
  "efficiency": {
    "history": {
      "snapshot_ref": "<published-snapshot-sha256>",
      "group_limit": 0,
      "detail_ids": ["12"]
    }
  }
}
```

Use the full expected candidate roster and preserve unverified rejections. Pair metrics at the independent parent level, keep rotations in their parent's split, and check a held-out metal separately. Ties within the predeclared energy tolerance belong in the recall target when there is a complete valid DFT reference. With selective verification, preserve each sampled probability and the rejected stratum sizes. The sampled false-elimination estimate covers the stated population and design. With incomplete reference labels report unknown recall and withhold causal savings. [AdsorbML benchmark and splits](https://arxiv.org/html/2211.16486v3) · [Verification bias](https://pubmed.ncbi.nlm.nih.gov/6871349/) · [Grouped holdout](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)

```json mcp=chem_compute_campaign_evidence_matrix case=delivery-queue
{
  "tasks": [
    {"system_id": "dft", "attempt": 1, "state": "CANCELLED", "prepared_s": 0,
      "submitted": true, "scheduler_accepted": true, "dft_core_hours": 0,
      "queue_episodes": [{"episode_id": "first", "queued_s": 0, "cancelled_s": 4}]},
    {"system_id": "dft", "attempt": 2, "state": "COMPLETED", "prepared_s": 7,
      "accepted_s": 24, "accepted": true, "result_id": "stable-result",
      "dft_core_hours": 3, "submitted": true,
      "queue_episodes": [{"episode_id": "retry", "queued_s": 7, "started_s": 10}]}
  ],
  "efficiency": {
    "closed": true,
    "workflows": [{"id": "delivery", "stages": ["dft"], "currency": "CNY"}]
  }
}
```

```json mcp=chem_compute_campaign_evidence_matrix case=historical-pagination
{
  "efficiency": {
    "history": {
      "remote_root": "/offline-archive",
      "snapshot_observed_s": 100,
      "snapshot_error": "latest import unavailable",
      "group_by": ["metal", "site"],
      "group_limit": 1,
      "detail_ids": ["12"],
      "inputs": [
        {"rel": "Cu_FCC111/00_clean"},
        {"rel": "Cu_FCC111/01_NO3", "site": "bridge", "hashes": {
          "POSCAR": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        }, "observed_hashes": {
          "POSCAR": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        }},
        {"rel": "Ag_FCC111/01_NO3", "site": "top"}
      ],
      "receipts": [
        {"workdir": "Cu_FCC111/01_NO3", "job_id": "12"},
        {"workdir": "Ag_FCC111/01_NO3", "job_id": "13"}
      ],
      "snapshot": [
        {"workdir": "/offline-archive/Cu_FCC111/01_NO3", "job_id": "12", "state": "PENDING"}
      ],
      "allocations": [
        {"WorkDir": "/offline-archive/Cu_FCC111/01_NO3", "JobId": "12",
          "JobState": "COMPLETED", "AllocCPUS": 4, "ElapsedRaw": 900, "AllocTRES": "gres/gpu=0"}
      ],
      "reviews": [
        {"workdir": "/offline-archive/Cu_FCC111/01_NO3", "job_id": "12",
          "poscar_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          "artifact_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
          "source_ref": "independent-review-12", "status": "accepted"}
      ]
    }
  }
}
```

```json mcp=chem_compute_campaign_evidence_matrix case=execution-overlap
{
  "tasks": [
    {
      "system_id": "static", "attempt": 1, "state": "CANCELLED",
      "prepared_s": 10, "execution_started_s": 11, "execution_stopped_s": 21,
      "hardware": "cpu-a", "dft_core_hours": 1
    },
    {
      "system_id": "static", "attempt": 2, "state": "RUNNING",
      "prepared_s": 14, "execution_started_s": 15, "observed_s": 25,
      "hardware": "cpu-b", "dft_core_hours": 2
    }
  ],
  "efficiency": {
    "workflows": [{
      "id": "static-review", "stages": ["static"], "currency": "CNY",
      "report_execution": true, "window_complete": false
    }]
  }
}
```

```json mcp=chem_compute_campaign_evidence_matrix case=allocation-bounds
{
  "tasks": [
    {
      "system_id": "static",
      "attempt": 1,
      "state": "RUNNING",
      "prepared_s": 10,
      "observed_s": 14,
      "dft_core_hours": 1,
      "gpu_hours": 0.5
    }
  ],
  "efficiency": {
    "workflows": [
      {
        "id": "static-review",
        "stages": ["static"],
        "currency": "CNY",
        "window_complete": false,
        "upper_bounds": {
          "dft_core_hours": {"value": 3, "source_ref": "synthetic-allocation-ceiling"},
          "gpu_hours": {"value": 2, "source_ref": "synthetic-gpu-ceiling"}
        }
      }
    ]
  }
}
```

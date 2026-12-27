# 离线候选与结构读回

调用 `chem_compute_list_tools` 核对现场参数。以下请求经 `chem_compute_call_tool` 执行。示例结构用于复核几何和数据交接，换体系时整体替换快照，包括原子身份、周期边界、约束和内容哈希。路径 `/project` 替换为已核实的本机项目根，每次选新的输出路径。

## Atomsk 超胞和周期边界

使用本机已配置的 Atomsk，在空目录中生成铜超胞。程序找不到时先检查本机命令路径，必要时显式设置 `CHEM_COMPUTE_COMMAND_ATOMSK`。保留已有同名结构。命令成功后独立读回 POSCAR，核对 8 个 Cu、边长 7.2、3.6、3.6 Å 和最近邻距离约 2.546 Å。示例晶格常数仅用于验证几何。

```json mcp=structure_run_atomsk case=cu_supercell
{"server":"structure","tool":"structure_run_atomsk","arguments":{"workdir":"/project/copper","args":["--create","fcc","3.60","Cu","-duplicate","2","1","1","POSCAR"],"expected_outputs":["POSCAR"],"timeout_seconds":30}}
```

在已创建的绝对路径 `workdir` 内为每个输出指定未占用的文件名。`--create` 必须列出 `expected_outputs`，同名文件和符号链接会触发 `local_output_exists`。不使用覆盖选项。其他命令若未声明输出，只能证明进程状态。Atomsk 可能遇到参数错误仍返回退出码 0。检查 `status` 和每项 `artifacts`，确认全部预期文件在本次运行中生成且非空。`atomsk_reported_error` 表示程序报告错误，`atomsk_expected_output_missing_or_empty` 表示无法确认有效新文件。保留残留文件，核对晶格常数、元素、复制数和输出名，再用空目录重试。

## 单结构几何预览

先用上例的铜超胞检查本机双渲染。预览只接受 `manual` 和项目内的单个本地结构，必须指定 `preview_system_kind`。可选 `bulk`、`generic`、`defect`、`slab` 或 `adsorption`，吸附体系用后者使 TOP 沿表面法向。需要本机可用的 OVITO 和 PyVista 环境，可用 `CHEM_COMPUTE_RENDER_PYTHON` 指向匹配的解释器。

```json mcp=structure_review_prepare_vasp case=copper_preview
{"server":"structure","tool":"structure_review_prepare_vasp","arguments":{"project_root":"/project/copper","request_id":"copper-geometry","invocation_kind":"manual","mode":"geometry_preview","preview_system_kind":"bulk","review_subject_locator":"/project/copper/POSCAR"}}
```

按需传 `expected_hashes.review_subject` 锁定原文件 SHA-256。对照同一候选的导出件时，提供 `input_candidate_locator` 和可选的 `expected_hashes.input_candidate`。仅在晶胞、有序元素、折回分数坐标和约束一致时继续。发生错序或哈希变化，先恢复原子映射、核对文件来源。不要把弛豫前后的不同坐标当作同一导出件。Selective dynamics 逐行用三个 T/F，按 Direct 方向读锁定分量。

成功时 `status=geometry_preview`，核对 `geometry` 中的哈希、元素计数、全冻结及部分冻结行数，并查看两张四视图 PNG。两张图从左至右、从上至下均为 TOP、SIDE-U、SIDE-V、OBLIQUE。检查 CO 顶视遮挡时，`geometry.occlusions_by_view` 给出各方向完全被遮住的中心探测区数量，以及前 24 对零基行号 `[被遮挡行,前景行]`。投影按实际折回后的晶胞计算。用侧视、斜视和原始坐标交叉核对。前景缺失、裁切、解析分歧或渲染失败时，保留原构型，按阻断原因检查输入、环境与图像。

预览的 `qualification_ceiling=unsigned_geometry_only`。它不创建审查准备记录或签名凭据，无法证明收敛、放行结构或授权执行。需要正式审查时另用默认 `authority_review` 流程，去掉预览参数。配置缺失时保留阻断，恢复受信配置后重新准备并按审查流程独立复核。

单结构正式准备成功会返回 `prepared_for_codex_review`，应包含同一审查包的 `preparation_ref`、三份独立审阅提示和两个后端各四张 PNG。预览的联系图和哈希不能充当这一引用。若后端版本、视角、图像摘要或源文件变化，保留已有证据，核对原子顺序和当前文件后重新准备。不要提交预览引用或代填审核结果。

调用 `structure_review_finalize_vasp` 时使用原项目和正式准备引用。`reviewer_outputs` 必须包含三个角色各自返回的 `reviewer_role`、`outcome` 和 `findings`。逐条核对发现中的 `evidence_refs` 能回到本次审查包。遇到 `schema_validation_failed` 时按返回的数组下标和字段路径复核原意见。缺字段、缺证据或收到 `invalid_structure_review_outputs` 时，交回对应审阅者补全。没有审查回执时不得放行，审查通过也不授予任务提交权限。

部署检查受阻时，先核对安装清单、受保护身份和设置文件的完整性。初次配置失败只回退本次尚未发布的身份和新建空目录。发现已存在的身份或设置时，不删除、不覆盖，按既有部署流程核对原绑定后再更新。运行时恢复后仍需从受信存储重新核验准备记录，缺少评审意见不能放行。

## Cu(111) 和 CO

先用 `structure_python_probe` 复核主要库版本以及 `ase.Atoms`、`pymatgen.core.Structure` 能否导入。离线核对来源时可将已知 POSCAR 作为 `structure_resolve_source_record` 的 `fixture.content`，设置 `fixture.content_format="poscar"`、`write_source_artifact=true` 和新的 `source_artifact_dir`。文本快照保留空白和换行。把返回的 `source_record` 与 `task_family="slab"` 交给 `structure_prepare_canonical_package`，核对原件哈希和规范结构的元素。哈希冲突时保留现存文件，核实原件后在新目录重新建立记录。`fixture_replay` 只代表本地回放。

```json mcp=structure_python_probe case=local_imports
{"server":"structure","tool":"structure_python_probe","arguments":{}}
```

```json mcp=vasp_modeling_slab_candidates case=cu_surface
{"server":"vasp","tool":"vasp_modeling_slab_candidates","arguments":{"request_id":"cu111","source_structure":{"structure_id":"Cu","species":["Cu","Cu","Cu","Cu"],"lattice_angstrom":[[3.6,0,0],[0,3.6,0],[0,0,3.6]],"fractional_coordinates":[[0,0,0],[0,0.5,0.5],[0.5,0,0.5],[0.5,0.5,0]],"pbc":[true,true,true],"constraints":[],"atom_identity":[{"source_index":0,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":1,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":2,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":3,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"}],"content_sha256":"690ce7bd7f56287aa8e1ead323d021d8ae4f1ae5de78908f99d79f93e884d9d9"},"miller_index":[1,1,1],"min_slab_size_angstrom":5,"min_vacuum_size_angstrom":18}}
```

1. 选定返回的终止面，将 `candidates[i].structure` 作为 `slab`。按表面法向投影选底层，再用含约束和对应哈希的新快照。将沿分子局部 +z 的 CO 作为非周期 `adsorbate`，C、O 距离 1.14 Å，C 在原点。
2. 对 `vasp_modeling_adsorption_sites` 和 `vasp_modeling_adsorbate_candidates` 使用同一组 `request_id`、`slab`、`adsorbate`，设置 `distance_angstrom=1.8`、`orientation_anchor_index=0`、`site_kinds=["ontop"]`、`surface_supercell=[3,3,1]` 和 `symm_reduce=0`。位点分数坐标对应返回的扩胞晶格。先数位点，再给生成工具 `coverage_fractions=[0.1111111111111111]`、`max_configurations=2`、`retain_equivalent_seeds=true`，本例九选一，保留两个种子用于读回。核对 `enumeration.unsampled`，示例未穷举。
3. 覆盖分数的分母是实际枚举的位点数。若所得原子团数不是整数，调整扩胞、对称约化或分数。预算至少覆盖每个非零覆盖度和方位角组合，空表面只计一次。比较面积密度要读 `adsorbates_per_nm2`。仅在能辨认下层堆垛的密排面使用 fcc/hcp 标签，`subsurface` 表示次表层投影对应的吸附位置。吸附物有冻结约束时，需明确旋转后基底和吸附物的索引，再应用约束。
4. 用新 POSCAR 读回原子顺序、晶格和 Selective dynamics。本例为 27 个 Cu 加 CO，底层冻结 9 个 Cu。交给 `structure_adsorption_batch_preflight`，以实际零基行号传入 `slab_indices`、`fixed_layer_indices`、`adsorbate_indices=[27,28]` 和 `adsorbate_bond_pairs=[[27,28]]`。缺少键对时先补映射，再检查高度、镜像间距和真空。筛选清单必须绑定候选哈希，并在转入 VASP 前复核元素顺序和冻结标记。

沿 c 跨胞的周期薄板应先按 a、b 的法向找最大周期空隙。吸附位查找与 `vasp_task_family_check` 真空扫描按整根 c 向量平移跨界原子，保留倾斜方向的横向偏移。若需重新切分且最大空隙并列，先明确薄板的连续周期像。真空扫描的 `values` 是整个胞的法向总空隙（Å）。用 `mode="preflight"` 读回每个 `points[].input_bundle_arguments.poscar_content`，核对法向厚度、层间距离与冻结行。

## 本地读回已回收的 MLIP 预优化

用 `vasp_modeling_import_remote_mlip_relaxation` 读取已有文件。给出 `project_root`、项目内的 `allowed_local_root`、`input_path`、`output_path`、`candidate_id`、原始 `source_structure`、未改动的 `summary`、`model`、`model_ref`、`model_version` 和 `model_weights_sha256`。本步骤不运行模型。核对权重来源和文件对应关系，v1 回执无法单独证明两者。

以固定第 0 行的 Cu–O 薄板为例，令 `pbc=[true,true,false]`。两份文件应各有一帧，保留整行冻结标记，Cu 应保持位置，允许相差整数个 a、b 晶格向量。沿非周期 c 轴平移一胞会改变几何。若有多帧、丢失冻结标记或固定原子移动，回到原始记录核对实际输入及最终帧。若原件含部分冻结，保留其原生表示，不要将其转成整行冻结。

现有 MLIP 调度脚本（源码 `tools/mcp/runtime/mlip_relax_dispatch.py`）的 `yzw_mlip_relax.v1` 需要明确的 `schema_version`、`status="executed"` 和 `cpu_only=true`。其 `abs(forces).max()` 是最大绝对笛卡尔分量，记录在 `record.metadata.force_max_ev_per_ang`（eV/Å），`record.max_force_ev_per_angstrom` 留空。用完整力向量和可动自由度复核原子力阈值，导入成功只说明预筛记录可读。

## 随机晶体、缺陷与筛选

用 `vasp_modeling_supercell` 时提供 `request_id`、`source_structure` 和三行整数 `scaling_matrix`。输出晶格为 `scaling_matrix @ A`。例如 `[[2,0,0],[0,0,1],[0,1,0]]` 使 a 加倍并交换 b、c，周期标记由 [是,是,否] 变成 [是,否,是]。复核父原子索引及复制后的冻结行。若变换使原周期子空间无法由新轴表示，改用保留该子空间的整数矩阵。

```json mcp=vasp_modeling_pyxtal_candidates case=seeded_cu
{"server":"vasp","tool":"vasp_modeling_pyxtal_candidates","arguments":{"request_id":"random","species":["Cu"],"atom_counts":[4],"space_group":1,"candidate_count":1,"random_seed":25}}
```

记录 PyXtal 版本、`generation_seed` 和结构哈希。同版本复跑可核对可重复性，随机初始构型仍需消除短接触并弛豫。

```json mcp=vasp_modeling_defect_candidates case=nickel_substitution
{"server":"vasp","tool":"vasp_modeling_defect_candidates","arguments":{"request_id":"nickel","source_structure":{"structure_id":"Cu","species":["Cu","Cu","Cu","Cu"],"lattice_angstrom":[[3.6,0,0],[0,3.6,0],[0,0,3.6]],"fractional_coordinates":[[0,0,0],[0,0.5,0.5],[0.5,0,0.5],[0.5,0.5,0]],"pbc":[true,true,true],"constraints":[],"atom_identity":[{"source_index":0,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":1,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":2,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":3,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"}],"content_sha256":"690ce7bd7f56287aa8e1ead323d021d8ae4f1ae5de78908f99d79f93e884d9d9"},"defect_kind":"substitution","target_species":"Cu","substitute_species":"Ni","charge_states":[0]}}
```

空位使用 `defect_kind="vacancy"` 并移除 `substitute_species`。冻结或部分周期结构按原位点展开，核对 `site_index`、`source_index`、剩余固定行与 `symmetry_reduced`。带电候选只标明待验证的电荷态，形成能需要化学势、电子参考态和适用的校正证据。

```json mcp=vasp_modeling_profile case=local_calculator
{"server":"vasp","tool":"vasp_modeling_profile","arguments":{}}
```

- 用 `local_emt.calculator_spec` 调用 `vasp_modeling_geometry_preoptimize`，给出 `request_id`、`source_structure` 和步数上限 `max_steps`。批量预优化向 `vasp_modeling_preoptimize_candidates` 传入 `request_id`、完整 `candidates`、`max_steps` 和展开的 `local_emt` 全部字段。EMT 是 ASE 局部预筛势，参数版本或哈希不符时重新读取，带电缺陷不能用 EMT。最大力取可动自由度上各原子力的模长最大值（eV/Å），同时核对步数、阈值和 `converged`。异组成、周期边界或固定组成不同的批次保留输入顺序。
- 受控 `vasp_modeling_neb_optimize` 使用同一计算器声明和身份一致的端点。`vasp_modeling_genetic_search` 把计算器和参数表身份分别传给 `fitness_calculator_*` 与 `fitness_model_*`，固定晶胞交叉要求相同晶胞、组成和周期性，不能使用冻结结构。以原始和小幅扰动的两个 Cu 晶胞为 `initial_structures`，令 `population_size=2`、`generations=1`。续算保持输入和决策绑定不变，传回完整的 `session` 作为 `resume_session`，把 `generations` 改为目标总代数 2，核对 `resumed_from_generation=1`。断点哈希、版本或上下文不符时保留原件并恢复对应版本，勿手改断点。局部带优化和遗传搜索只提供下一步候选。
- `vasp_modeling_reevaluation_render` 使用与 `record` 相同的决策上下文和校验过的优化结构哈希。无绑定记录需在对应上下文内重新生成。内存渲染回执仍需核对实际赝势和最终输入，不能据此认定已提交或收敛。

```json mcp=vasp_modeling_rank_candidates case=finite_ties
{"server":"vasp","tool":"vasp_modeling_rank_candidates","arguments":{"request_id":"rank","candidate_scores_ev":{"c":-2.02,"b":-2.15,"a":-2.15},"ranking_policy_ref":"total-energy-ev.v1"}}
```

示例分值为合成数据。仅传相同组成、参考态、约束、模型和精度下可比的有限 eV 数值，工具无法从单个分值判断可比性。按能量升序，同分按候选 ID 排列，预期为 a、b、c。异组成比较先构造物理上相符的形成能或吸附能。

## 斜晶胞应变

```json mcp=vasp_modeling_elastic_strains case=cartesian_cu
{"server":"vasp","tool":"vasp_modeling_elastic_strains","arguments":{"request_id":"cu-strain","source_structure":{"structure_id":"Cu-primitive","species":["Cu"],"lattice_angstrom":[[0,1.8,1.8],[1.8,0,1.8],[1.8,1.8,0]],"fractional_coordinates":[[0,0,0]],"pbc":[true,true,true],"constraints":[],"atom_identity":[{"source_index":0,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"}],"content_sha256":"1cff670e3baba103a2de7cc539f51085bbf60e96791691109c1eb1ff2b94bc31"},"deformation_convention":"cartesian","strain_matrices":[[[1.01,0,0],[0,1,0],[0,0,1]]]}}
```

晶格向量按行排列，分数坐标固定。生成端传含单位阵的完整形变梯度 F。默认 `lattice_left` 采用 `F @ A`，显式 `cartesian` 使用 `A @ F.T`，与 pymatgen 的 `Deformation.apply_to_structure` 一致。上例只放大笛卡尔 x 分量，核对第二和第三个晶格向量的 x 分量均为 1.818 Å。切勿将两种约定的结果混排。

静态弹性系列中，非轴对齐立方晶胞须显式选 `cartesian`。使用至少六个独立、对称且各增量绝对值不超过 0.02 的小形变，建议正负成对并检查线性范围。按生成顺序匹配未形变基准和各应力。独立调用 `vasp_modeling_elastic_analyze` 时，传对称应变增量 F − I（张量剪切分量）及扣除基准应力后的拉伸为正的 GPa 张量。静态系列交接会执行这两次相减，勿重复扣除。检查拟合残差、条件数与稳定性。

## 普通 XYZ 单帧与位移

以两帧 CO 为例，C 固定在原点，O 沿 z 的坐标依次为 1.14 和 1.50 Å。使用每行仅含元素和三坐标的 XYZ。扩展帧、晶胞或冻结信息要用可保留这些信息的结构入口。

```json mcp=structure_extract_scan_endpoint case=first_frame
{"server":"structure","tool":"structure_extract_scan_endpoint","arguments":{"trajectory_path":"/project/scan.xyz","frame_index":0,"output_path":"/project/CO.xyz"}}
```

```json mcp=structure_displace_along_imaginary_mode case=zero_reference
{"server":"structure","tool":"structure_displace_along_imaginary_mode","arguments":{"structure_path":"/project/CO.xyz","mode_vectors":[[0,0,0],[0,0,1]],"amplitude":0,"output_path":"/project/reference.xyz"}}
```

帧号从零开始，−1 表示末帧。零振幅应保持第一帧结构不变。真实位移按原子顺序给笛卡尔向量，核对向量归一化和振幅单位，使乘积为 Å。正负扰动后分别核对连通性与端点，不能仅凭位移确定反应路径。

```json mcp=structure_build_surface_adsorbate case=finite_cluster
{"server":"structure","tool":"structure_build_surface_adsorbate","arguments":{"slab_path":"/project/Cu4.xyz","adsorbate_path":"/project/CO.xyz","output_dir":"/project/cluster","site_types":["top","bridge","hollow"],"height":1.8}}
```

此例只适用有限簇。上层三个不共线的 Cu 用坐标 (0,0,2)、(2.5,0,2)、(1.25,2.165,2)，底层一个 Cu 在 (1.25,0.72,0)。检查 `site_indices`。XYZ 原点放在最高层上方，桥位取相邻两原子，空心位取三原子重心。无限表面请使用周期结构入口。

```json mcp=structure_check_clashes case=periodic_pair
{"server":"structure","tool":"structure_check_clashes","arguments":{"structure_path":"/project/POSCAR","input_format":"vasp"}}
```

`structure_check_clashes`、`structure_check_bond_lengths` 与 `structure_check_connectivity` 可用同一路径和格式。检查原子对数、最短距离和最小镜像标记。接触和按共价半径推测的连接关系无法确定键级或质子化。重排到 XYZ 的 `structure_align_atom_order` 仅接受两份普通单帧 XYZ，周期结构保留原生格式。

---
name: chem-scientific-modeling
description: Build and edit molecules, crystals, surfaces, adsorption structures and constraints using Chem Compute shared scientific objects. 构建分子、晶胞、表面、吸附构型及约束。只建模不启动优化。
---

# Scientific structure modeling

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-scientific-modeling`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

Use the program's shared structure operations and engine adapters; discover their current schemas. Reuse ASE, pymatgen, RDKit or other mature installed libraries through the shared services. Importing or embedding another full application's native UI is not a modeling capability.

Preserve atom IDs, species order, units, periodicity, cell and Cartesian/fractional conventions. Explicitly model molecular charge/spin, crystal symmetry, surface termination, stoichiometry, vacuum, adsorption site/orientation/coverage and fixed degrees of freedom. Replication or fragment extraction must map parent atoms and constraints one to one. Minimum-image separation and bond connectivity checks must use the cell, not raw Cartesian differences.

In a native structure document, select two, three, or four coordinate-table rows and open geometry measurement. Row order defines the distance, angle, or dihedral atom sequence. Periodic measurements default to the minimum image. Clear that option to measure the displayed Cartesian coordinates.

For optimization-derived children use the accepted parent's actual structure and transformation identity. A placeholder geometry or scheduler dependency is not scientific parent acceptance. Separate structural validity, method accuracy, numerical convergence and chemical identity. Use versioned edits, undo/save and shared task/data operations; never overwrite unrelated structures or silently relax a user's constraint.

用[离线候选与结构读回](references/workflows.md)核对 Atomsk 产物、缺陷行号、扩胞后的吸附位、局部预优化、能量排序和斜晶胞形变。手动检查单个 POSCAR 的遮挡和约束时，按同页示例显式选用 `structure_review_prepare_vasp` 的 `geometry_preview` 模式。预览无法用于签审、提交或恢复。处理 XYZ 扫描轨迹、振动位移或碰撞检查时，先按同页示例选定单帧。

## 从常规晶胞切面

用 `chem_compute_list_tools` 核实 structure 域参数，将示例路径替换为本项目下未占用的输出，再调用 `chem_compute_call_tool`。已有常规晶胞时跳过体相生成。下例采用 3.60 Å 的 fcc Cu 作几何测试，实际研究须另行确定晶格常数。

```json mcp=structure_build_bulk_with_ase case=cubic_cu
{"server":"structure","tool":"structure_build_bulk_with_ase","arguments":{"symbol":"Cu","crystalstructure":"fcc","a":3.60,"cubic":true,"output_path":"/project/POSCAR.bulk","output_format":"vasp"}}
```

ASE 默认生成原胞。此例应得到四个 Cu、三条 3.60 Å 的正交基矢。若原胞直接沿用常规晶胞的 Miller 指数，实际晶面可能改变。不支持立方晶胞的晶体应提供经核实的常规晶胞。省略 `a` 时 ASE 会尝试查参考值，须复核其来源和适用性。

```json mcp=structure_build_slab case=bulk_cut
{"server":"structure","tool":"structure_build_slab","arguments":{"input_path":"/project/POSCAR.bulk","output_path":"/project/POSCAR.slab","miller_index":[1,0,0],"layers":2,"vacuum":8}}
```

从 CIF 切面先看 `cif_selection`。多块文件不默认取最后一块。按 `frames` 选择零起点 `frame_index` 并以 `frame` 回传，同时用 `expected_source_sha256` 绑定该次 `source_sha256`。`block_index` 计入非结构块，块名可能重复；有原子字段但坐标残缺的块保留槽位。检查占位和常规晶胞，确认 Miller 指数对应的是所选晶胞。对称展开后的原子及切面产生的副本各有自己的 POSCAR 行号，不要把母位点编号当作吸附位点编号。

`layers` 按 ASE 的等效层计数。此例每侧留 8 Å，原子间的周期真空间隙共 16 Å。确认 `constraint_round_trip=verified` 并检查终止面、层数和实际真空。全冻结位点按来源复制到每个等效层，若只需冻结底层，应从无约束的体相参考开始，在切面后按层指定。切面会重排基矢并旋转坐标，部分冻结触发 `slab_partial_constraints_require_remapping`，请保留原件，使用独立的体相参考，按新晶格明确重设约束。`structure_batch_generate_candidates` 的 `slab` 模式遇到阻断也会返回空候选，不生成清单。

此 (100) 样例的横向重复距离仅为 3.60 Å。放置 CO 后，预检会报告 `adsorbate_periodic_image_too_close`。在放置前沿 a、b 各扩两倍可得到 7.20 Å 的重复距离，需重新选择扩胞后的位点和底层索引。预检通过仍需另行评估覆盖度和横向相互作用。

批量入口使用新的输出目录。默认切 (111) 面、3 个等效层、每侧 15 Å。核对清单中的文件确实存在，若已有清单，先查此前输出，避免覆盖。

```json mcp=structure_batch_generate_candidates case=bulk_batch
{"server":"structure","tool":"structure_batch_generate_candidates","arguments":{"structure_path":"/project/POSCAR.bulk","output_dir":"/project/slabs","task_family":"slab"}}
```

切面或转换 CIF 时先复核位点占据。下例使用单帧、有序且满占位的晶体，读回后核对元素数目和实际晶格。保留原始 CIF，POSCAR 不保存原始对称操作、精修字段或占位统计。

```json mcp=structure_convert_with_ase case=ordered_cif
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/bulk.cif","input_format":"cif","output_path":"/project/POSCAR.bulk","output_format":"vasp"}}
```

检测到混占或部分占位时，`cif_disordered_or_partial_occupancy_requires_explicit_ordered_model` 会阻止写出。保留原件，明确选择有序占位或超胞模型后另行转换，并记录其组成与代表性。不能把 ASE 返回的主元素当作该位点唯一元素。查看 `cif_selection.nonunit_sites` 对照原始占位，并保留 CIF。若出现 `cif_symmetry_merges_distinct_species`，表示空间群展开会把不同元素归入同一等价位置，应检查原始行和对称操作；`symmetry_representatives_only` 表示同种元素的等价行已合并，展开原子的来源行是代表行，并非唯一反向映射。

## 在指定的跨胞桥位定向放置 CO

通过 `chem_compute_list_servers` 和 `chem_compute_list_tools` 核对 structure 域，再把以下对象传给 `chem_compute_call_tool`。替换为同一项目下的输入和未占用的输出路径。本例是几何回归样本，底物为带倾角的 Cu/O 小晶胞，原始第 2、3 个原子跨 a 边界，分子按 C、O 排列且 C→O 沿 +x。原始文件内容见 `test_structure_directed_adsorption.py` 的 `directed_inputs`。

```json mcp=structure_build_adsorption_sites case=directed_bridge
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR","adsorbate_path":"/project/CO.xyz","output_dir":"/project/bridge","placement":{"site_indices":[1,2],"molecule_index":0,"molecule_axis":[1,0,0],"direction":"surface_normal"},"height":1.8,"freeze_policy":{"mode":"bottom_layers","layer_count":1}}}
```

两个输入分别从 0 编号。`placement` 与 `site_types` 互斥。按 1、2、3 或 4 个不同底物原子指定顶位、桥位、三重或四重空位。程序按最大真空间隙展开层，选择相对首原子的面内最近镜像，取几何中心，再沿朝向 c 的 a×b 单位法向把结合原子抬高 `height` Å。曲面或台阶用 [placement.local_frame](references/interface-poses.md) 改沿局部外法向。分子围绕它刚性旋转，目标也可为非零笛卡尔向量。单一轴不能指定全部扭转自由度，等距镜像、多台阶或重构表面须检查实际坐标。没有 `placement` 的自动位点仅供初筛。

确认 `constraint_verification.status=verified`，核对 `placement.binding_poscar_index`、`atom_identity_map` 和 POSCAR 哈希。按输出编号把 `adsorbate_indices`、`substrate_indices`（对应 `slab_indices`）、全冻结原子和键对交给 `structure_adsorption_preflight`。示例 C、O 分别是 5、4，冻结 0、3。高度和真空沿法向检查，面内重复长度是同一原子到自身镜像的距离。出现跨层、太近、真空不明或键长异常时先检查晶胞、单帧分子、方向及源索引，修正后另用空目录生成。部分冻结要逐分量检查，POSCAR 的 F 表示冻结晶格分量。转 ExtXYZ 时仅等价的活动子空间可无损转换，有损项须复核后显式确认。候选可交给本机 MLIP 打分，结果不能证明 VASP 收敛或位点稳定。

自动模式查看 `automatic_placement.height_reference`。普通 XYZ 和 POSCAR 吸附物沿用 v3，倾斜晶胞或按层冻结时按最低原子距顶层的法向高度放置，水平表面保留原约束时按原点距最高 z 放置。有限 ExtXYZ（包括带 Properties 的 .xyz）和显式氢的三维 SDF/MOL 使用 v4，首原子投影对准位点，最低原子距顶层 `height` Å。多帧用 `adsorbate_frame` 选一条记录，索引从 0 开始，-1 表示末帧。多组分先按[成环示例](references/workflows.md#成环产物选取与表面交接)分离。自动名称不能证明配位数或区分 fcc 与 hcp，需要指定结合原子时使用 `placement`。

同一调用的重复位点请求共用候选，按 `selection_policy.request_to_candidate` 查对应行。生成中途出错时先核实输出目录，清单最后生成。若文件名已被占用，换新目录重试，不覆盖原件。核对 `potcar_order`、`species_counts`、赝势及逐元素参数。原生 POSCAR 含同元素多块或零计数时，先核实各块用途，不能直接按元素合并。用 `mapped_adsorbate.source_to_target` 将分子行映射到末态，不能把按 POSCAR 排列的 `adsorbate_indices` 当成分子原顺序。

`fixed_atom_indices` 含任何分量受限的原子，只有 `fully_fixed_atom_indices` 全冻结。若 `partially_fixed_atom_indices` 非空，单列全冻结编号不能证明约束完全一致，需按原子映射复查 Direct 分量。

预检用包含吸附物在内的全部原子计算周期法向最大间隙，按整条 c 晶格矢量展开后量距离，分层仅用底物。原始坐标显示仍按输入保留，`max_slab_z` 和 `min_adsorbate_z` 是笛卡尔 z，倾斜晶胞不能直接用两者相减判断高度。多块薄片或相近的多个真空间隙需要单独确认表面方向。

项目结构候选预览的 `adsorbate` 操作使用 `height_reference="site_centroid"` 和 `binding_site_ids` 指定 1–4 个底物稳定 ID，配合 `adsorbate_geometry`、`molecule_index`、`height`、`molecule_axis` 和 `direction`。不要同时传 `position_xy` 或 `binding_site_id`。原有 `surface_top` 仍按水平表面的最高 z 定位。面内周期、c 非周期的薄片不会跨 c 展开。

吸附候选分别用 `lineage.site_mapping` 和 `lineage.adsorbate_site_mapping` 追溯底物与分子。无晶胞的分子不能指定部分 Direct 冻结。

剪切或换轴扩胞后逐个核对 `lineage.site_mapping`。程序用变换矩阵的逆将允许位移映射到新 Direct 基底。若不能用三个分量独立表示原来的活动空间，扩胞会停止，需重新选取晶格变换或明确重新定义约束。极端剪切即使行列式很小，ASE 仍会枚举整个包围盒。超过 100 万个搜索点时预览会停止，可改用等价的短基矢后再核对映射。

## 从分子记录或周期载体开始

曲面、孔壁和台阶先核对局部法向。按[界面位姿与导出映射](references/interface-poses.md)生成候选，配对检查导出后的原子编号和位点，再交给轨迹分析。

先看[记录选帧、原子映射与化学组装](references/workflows.md#记录选帧原子映射与化学组装)。对 SDF/MOL 保留显式氢、原子顺序、键级和已声明的供体，对 ExtXYZ 按每个晶格方向核对周期性。多记录输入明确选 `frame`。用模板成环时保留副产物，用配位模式换金属时重新确定整个配合物的电荷与自旋。两种输出都还需要后续几何和电子态验证。

按[扫描选帧与端点对齐](references/workflows.md#普通-xyz-单帧与位移)核对每帧声明。电荷和多重度只使用明确的记录，重复字段或不相容的端点先回查原件。转换后区分输入行、粒子 ID 和父行索引，逐项核对映射、冻结轴和来源。

读取 SD 记录时分清来源文件、选取的帧和行映射，区分构象补氢与组装新增的金属。用[双锚接触与子任务分类示例](references/workflows.md)核对所需接触和意外接触。参考构型也要符合声明的结合方式。拟合后用唯一候选 ID 重新分组，保留发生分化的端点。

用 `vasp_modeling_adsorbate_candidates` 记录 `site_combination_index`、位点和角度。绕竖直 CO 的分子轴旋转时，多个角可能得到相同坐标。核对 `first_matching_azimuth_deg` 和 `enumeration.repeated_directions_at_same_sites`（同位点同原子顺序，坐标分量容差 10⁻⁸ Å）。重复方向、等价省略和未采样是不同统计，不能相加。需分别拟合时设 `retain_equivalent_seeds=true`。按 [fit_split_merge 示例](references/workflows.md) 分别核实分化和合并。

转换和编辑分子前核对 [XYZ 总电荷与来源帧](references/workflows.md#xyz-总电荷与来源帧)。分别确认帧头总电荷、原子局域电荷和多重度，不能把缺省电荷当零，也不能把通用 `spin` 直接填到分子多重度。

## 带冻结分量的格式转换

ASE 的长脚本在默认命令预览中显示字节数和 SHA-256。核对结构时使用原子映射、约束和输出文件摘要。需要脚本原文时按[编排指南](../chem-real-compute-orchestration/SKILL.md#任务查询与按需读取)在首次调用选取完整预览。

包含 Selective dynamics 时，每个原子行必须有三个大写 T/F。出现 `invalid_selective_dynamics_flags` 时保留原文件，按原始约束记录恢复 Direct 分量后再转换。追加多帧时任一输入的标记错误都会阻止整个输出。

优先把原始 POSCAR 或 CONTCAR 直接交给支持 VASP 约束的下游。必须转换时，向 `chem_compute_call_tool` 传入下例。将路径替换为实际输入和不存在的输出文件。

```json mcp=structure_convert_with_ase case=constrained_frame
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/CONTCAR","input_format":"vasp","output_path":"/project/snapshot.extxyz","output_format":"extxyz"}}
```

VASP 的选择性动力学始终按 Direct 分量解释，包括 Cartesian 坐标行。ExtXYZ 的 `move_mask` 表示允许移动的笛卡尔分量。例如斜晶胞中仅允许沿 a 移动的 T F F，若 a 指向 [0,1,1]，就不能用独立 x、y、z 开关表示。此时 `constraint_basis_not_representable_in_target` 表示未写出，改用原件或同时切换 `output_format` 为 `traj`、输出名为 `snapshot.traj`。对于带约束的输入，核对 `status=completed` 和 `constraint_round_trip=verified`，表明各帧几何、晶胞、周期性及约束已再读。它不证明能量、力标签或重启状态完整。

从 ASE `.traj` 选一帧转 POSCAR 时默认保留行序。若已确认同元素可共享赝势，可显式分组。XYZ/ExtXYZ 转 POSCAR 默认按首次出现顺序分组，要保留行序时给 `group_by_element=false`。该参数不能用于原生 VASP 输入、追加轨迹或其他输出格式。多帧缺少 `frame` 会阻止导出。若收到 `trajectory_changed_during_read`，待文件稳定后对同一版本重试。

```json mcp=structure_convert_with_ase case=grouped_trajectory
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/relax.traj","input_format":"traj","frame":-1,"group_by_element":true,"output_path":"/project/POSCAR.grouped","output_format":"vasp"}}
```

保存选帧及 `atom_mapping`，按 `source_to_output` 更新原子索引，按 `output_to_source` 重排逐原子数组。核对 `potcar_order`、`counts` 和每行 Direct 掩码。原轨迹未记录的标识不推断。几何文件不含能量时可作下一步结构输入，单独保存已核实的计算记录。

## Local scientific references

用 `structure_from_pubchem` 按名称查找唯一化合物。先核对 `pubchem_cid`、`source_smiles` 的手性、同位素和电荷。返回坐标由 RDKit 生成，只是初始构型。需要保存键和手性时选 SDF。遇到同名多条记录或缺少异构 SMILES 时，改用更明确的名称或核实过的 `structure_from_smiles`。示例使用未占用的输出路径，水的 CID 应为 962。

```json mcp=structure_from_pubchem case=water_identity
{"server":"structure","tool":"structure_from_pubchem","arguments":{"query":"water","output_path":"/project/water.sdf","output_format":"sdf","timeout_seconds":30}}
```

先按问题查[判断与复算](references/decisions.md)。MOD01–07 选分子状态、构象和电荷，MOD08–16 建晶胞、表面与路径，MOD17–24 检验界面、磁序、溶剂和边界条件。MOD25–32 查 XYZ、轨迹取帧、POSCAR 速度排序、CIF 占据与网格错位。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

经[知识检索](../chem-knowledge/SKILL.md)用 `kind=structure` 查原始结构，按 `related` 核对配套反应。优先复用项目结构操作和 ASE、pymatgen 或 RDKit。执行前核对共享业务服务的当前输入规范，保留父结构与变换记录。

- 分子核对键级、手性、质子化、总电荷和自旋多重度。读 `review:R31`，保存构象生成参数、随机种子、去重标准和筛选理由。
- 晶体记录元素顺序、占位、晶胞、长度单位、坐标系和周期边界。转换时保留原子 ID 映射。对比最小镜像距离并检查约束复制。
- 表面说明 Miller 指数、终止层、层数、真空、对称性、偶极和固定原子。读 `review:R25`，添加吸附物后重新量取真空和镜像间距。列出候选位点、朝向和覆盖度。
- 由优化结果派生结构时核实最终坐标与收敛记录。占位原子或缺失晶胞阻止对应的几何推断。输出结构来源、差异、几何检查与仍需验证的收敛参数。

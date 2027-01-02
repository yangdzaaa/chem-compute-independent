# 离线候选与结构读回

调用 `chem_compute_list_tools` 核对现场参数。以下请求经 `chem_compute_call_tool` 执行。示例结构用于复核几何和数据交接，换体系时整体替换快照，包括原子身份、周期边界、约束和内容哈希。路径 `/project` 替换为已核实的本机项目根，每次选新的输出路径。

## Materials Project 限量取数

先用 `mp_status` 分别核实网络与认证。mp-api 0.47 的 `MPCoreMCP.fetch_all` 跨 summary、similarity 和 robocrys 聚合整个集合。`mp_fetch_all` 和直接入口 `chem_compute_mp_fetch_all` 都不支持分页，不能传 `limit` 或材料编号限量。小批量查询应先选定 MP ID，再按 ID 分页。每次最多 100 个标识符，化学式和化学体系可能展开为更多结构。

```json mcp=mp_fetch_many case=two_ids
{"server":"structure","tool":"mp_fetch_many","arguments":{"str_idxs":"mp-149,mp-30"}}
```

按返回的 `id` 对账，不依赖顺序。mp-api 0.47 可能返回字母编号。保留原始请求和返回编号，按 emmet-core 的 `AlphaID` 数值核对，例如 `mp-149` 和 `mp-aaaaaaft` 同指一条记录。下例检查结构并写入新快照。缺少转换库时使用完全匹配的 ID。

```json mcp=structure_resolve_source_record case=si_alpha
{"server":"structure","tool":"structure_resolve_source_record","arguments":{"mode":"live","provider_id":"provider.materials-project","record_id":"mp-aaaaaaft","write_source_artifact":true,"source_artifact_dir":"/project/materials"}}
```

空结果或 `materials_project_no_match` 时检查标识符。请求失败保留已成功的批次，核实认证和网络后只重查缺失的 ID。核对 metadata 中的组成、晶胞、坐标和 POSCAR，未取得结构时不能进入建模。

查询项不能为空。`mp_fetch` 只接受单项，多项改用 `mp_fetch_many`。相图查询报告 `materials_project_phase_diagram_unavailable` 时，核对元素体系和所选热力学方案。不得将缺图解释为无稳定相，也不要把普通请求错误当成认证失败。

离线练习可用下面的本地 Si 样例。它只验证快照写入与读回，不能作为数据库检索证据。

```json mcp=structure_resolve_source_record case=offline_silicon
{"server":"structure","tool":"structure_resolve_source_record","arguments":{"provider_id":"provider.cod","record_id":"local-Si","fixture":{"record_id":"local-Si","content_format":"poscar","content":"Si2\n1\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n"},"write_source_artifact":true,"source_artifact_dir":"/project/records"}}
```

将返回的完整 `source_record` 和 `task_family="bulk"` 交给 `structure_prepare_canonical_package`。如另给 `structure_path`，其字节须与已绑定结构快照一致。核对记录标识、出处文件和摘要，摘要只能检查一致性。遇到 `source_artifact_provenance_required`，找回配套的 `.source.json` 和来源记录，或用 `source_record={}` 作为独立本地文件读入。遇到 `unbound_metadata_local_input`，按独立本地结构处理，不能沿用无结构内容的附件出处。`coordinate_basis` 只核对 POSCAR 中的实际坐标制，转换需另存后再读回。

将已核实的有序单结构 CIF 交给下游时保留原件。若已有来源记录，直接传该记录及其快照。下例从本机独立文件生成 POSCAR。

```json mcp=structure_prepare_canonical_package case=single_cif
{"server":"structure","tool":"structure_prepare_canonical_package","arguments":{"source_record":{},"structure_path":"/project/bulk.cif","task_family":"bulk"}}
```

核对 `structure_package.canonical_object` 的路径、组成和晶胞。CIF 转换在原件旁生成 Direct 坐标的 POSCAR。若报 `coordinate_basis_mismatch`，核实目标坐标制后重试。程序只复用内容完全相同的常规文件。若目标存在冲突，保留两个来源，在新目录重新转换。若来源记录已有 `raw_hash`，须提供对应原始快照，不能用派生文件替换。多结构或部分占位请先选择明确的有序模型，并记录筛选依据。

## 界面与快照

预先匹配膜和基底的 a、b 矢量，确认 c 正向的法向一致。检查两边的最大周期空隙确为外部真空，跨边界时按完整 c 矢量展开。程序不做晶格匹配或应变优化。下例接收预先准备的两块平板。

```json mcp=structure_build_interface case=matched_stack
{"server":"structure","tool":"structure_build_interface","arguments":{"film_path":"/project/POSCAR.film","substrate_path":"/project/POSCAR.sub","output_path":"/project/POSCAR.stack","gap":2.0}}
```

`gap` 是法向层间距，单位 Å。读回时按元素重排后的顺序核对膜与基底的冻结分量。遇到 `interface_constraint_basis_mismatch` 时保留原件并重新匹配基矢。用 `structure_scientific_preflight_by_task_family` 的 `slab` 或 `interface` 和显式 `min_vacuum_thickness` 检查最大周期法向空隙。内部空隙大于外部真空或没有唯一切分面时需单独复核。

```json mcp=structure_remote_adsorption_batch_preflight case=local_snapshot
{"server":"structure","tool":"structure_remote_adsorption_batch_preflight","arguments":{"workdirs":["/project/snapshot"],"structure_filename":"POSCAR.sub","remote_fixture_mode":"local_snapshot","model_type":"parent"}}
```

此例只查本机快照，不访问远端。文件名只能是普通结构文件的基名。显式指定的结构文件缺失、为符号链接或超过本机快照大小限制时检查对应目录，不能用其他结构代替。未指定文件名时优先 CONTCAR，缺失时用 POSCAR。敏感文件不读取正文，使用替代结构仅供诊断。快照失败时忽略残留文件。混合批次逐项核对 `problems`、实际采用的原子分组和冻结约束，统计只含成功解析的结构。母体的 review 状态不表示通过吸附审查。

## 吸附预检的阈值和分组

下例用于刻意研究高覆盖度的 Cu/C 小胞。第 0 行 Cu 全冻结，第 1 行 C 全可动，C 位于正向法线一侧。单原子吸附物的内部键列表为空。显式传入横向间距下限 0 Å 只为保留周期近邻，不能据此判断吸附物之间互不影响。

```json mcp=structure_scientific_preflight_by_task_family case=dense_layer
{"server":"structure","tool":"structure_scientific_preflight_by_task_family","arguments":{"task_family":"adsorption","structure_path":"/project/POSCAR","min_lateral_image_distance":0,"adsorbate_bond_pairs":[],"selective_dynamics_policy":{"groups":[{"name":"Cu","role":"support","indices":[0],"constraint":"fixed"},{"name":"C","role":"adsorbate","indices":[1],"constraint":"mobile"}]}}}
```

核对 `thresholds_angstrom`、实际横向距离及 `constraint_policy_audit`。横向距离默认下限 6 Å，真空间隙下限在任务族吸附入口默认为 10 Å，在单项及批量吸附入口默认为 12 Å。跨入口对照时显式传入相同阈值。高度有正负方向，距离和真空间隙下限需非负，所有阈值须有限。研究孤立吸附时若周期近邻过近，请扩大横向超胞并重新核对冻结行号。

## 金属表面吸附结构 · 在周期晶面上放置小分子，按位点生成 CO 初始吸附构型

用三层 Cu(111) 的 POSCAR.slab 和 C 位于 XYZ 原点、O 沿正 z 轴的 CO.xyz，生成三个几何初猜。

```json mcp=structure_build_adsorption_sites case=auto_sites
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR.slab","adsorbate_path":"/project/CO.xyz","output_dir":"/project/automatic","site_types":["top","bridge","hollow"],"height":1.8}}
```

`automatic_placement.v3` 在最大周期空隙处展开完整 c 矢量，水平无冻结策略时使用距最高原子 0.35 Å 以内的顶层。桥位取一个顶层原子与最近面内邻居的投影中点，空位取其周期 Voronoi 区域的一个近顶点。方法参考 pymatgen 的 AdsorbateSiteFinder 表面网格，采用对偶顶点以保留正方点阵的四重空位。与旧版整胞平均位置可能不同，沿用旧候选时保留原文件和摘要。对理想 Cu(111) 检查最近 Cu 周期像数依次为 1、2、3，对 Cu(100) 空位检查 4 个近邻。起伏或缺陷表面需复核层划分和配位。此入口每类只取一个初猜，不能据此区分 fcc、hcp 或确定最稳定吸附态。已知位点请用显式 `placement`。

## 含表面 O 的 OH 末态复核

如果分子来自多记录轨迹，先核对所选帧的坐标、元素顺序和键表。以下例子要求末条记录是 H、O 顺序的显式氢三维 OH，结合原子是 O，方向为 O→H 沿 +z。底物使用下文的 Cu、Cu、O。周期、带冻结的 ExtXYZ 吸附物必须先明确如何截取有限分子和处理约束。

```json mcp=structure_build_adsorption_sites case=selected_oh
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR.slab","adsorbate_path":"/project/trajectory.sdf","adsorbate_frame":-1,"output_dir":"/project/poses","height":1.8,"placement":{"site_indices":[0],"molecule_index":1,"molecule_axis":[0,0,1],"direction":"surface_normal"}}}
```

使用 `structure_build_adsorption_sites` 生成的原始 POSCAR 及同批 `adsorption_candidates.json`。示例顺序是 Cu、Cu、表面 O、吸附 O、H。传入清单后按原文件摘要及原子映射提取分组与全冻结行，`selective_dynamics.frozen_direct_axes` 给出零基 Direct 轴。全弛豫时冻结行为空。若没有可核实的映射，请先确认分组，不能按元素猜测。

```json mcp=structure_adsorption_batch_preflight case=oh_endpoints
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"structure_paths":["/project/CONTCAR.intact","/project/CONTCAR.broken","/project/CONTCAR.moved","/project/CONTCAR.lifted"],"candidate_manifest_path":"/project/poses/adsorption_candidates.json","reference":{"path":"/project/poses/POSCAR.ads_00_top","target_indices":[0,1,2,3,4]},"adsorption":{"ranges":{"Cu-Cu":[0.5,1.3],"Cu-O":[0.5,1.2],"Cu-H":[0.5,1.2],"H-O":[0.65,1.3],"O-O":[0.5,1.3]}}}}
```

`target_indices` 按参考行依次列出目标零基行号，批内需用同一映射。范围为距离与 ASE 共价半径和之比，仅供此小胞演示，应按研究模型指定。仅在参考键图可判定时从参考构型提取内部键。O–H 从 1.0 拉至 2.2 Å 时，检查 `endpoint_identity.events` 中的解离及原 H 归属变化，带冒号的 VASP 事件行号从 1 开始。迁移或失去接触时分子图可能保持，单看连接关系请查 `reference_comparison.endpoint_graph_matches_initial`。若出现 `initial_short`，按 `reference_comparison.initial.short` 复核参考几何与原子对范围；即使弛豫后过短距离已消失，也不能直接沿用原吸附态。使用 `endpoint_identity.retain_original_label` 判断原吸附态是否仍可沿用，false 或 null 时另存新标签和原始路径、摘要、能量及力表，不以原吸附态进入能量差。失去接触需复核是否脱附。预检只读，`geometry_ready_paths` 可独立进入下一步，仍需另验收敛及能量参考。

单个末态用 `structure_adsorption_preflight` 或 `structure_scientific_preflight_by_task_family` 的 `adsorption` 族，将 `structure_paths` 换为 `structure_path`。已有清单或参考映射时按原始坐标核对固定轴，不进行平移居中。若确需居中请保留原件，在新文件同步转换参考和目标，重新绑定清单。没有原始结构也没有父任务记录的空批次不能通过。

提供清单时检查 `mapped_adsorbate` 的供体编号、键方向和源行到目标行的映射。SD 声明图与参考几何的距离判据不符或缺少判据时，`declared_graph_check` 要求复核。这里比较连接关系，不能确认键级或电子态。批内如需参考几何分组，在 `adsorption` 下设置正数 `symprec_A`，可另给正数 `slab_symprec_A`（Å）。`equivalence.groups` 和 `skipped` 按原批次从 0 编号。跳过无效项，按角色、冻结分量及记录分开比较，`duplicate_fraction` 仅以实际比较项为分母。保留每个结构和已有的原始结果，不能凭几何等价转用能量。

SD 吸附物的 `mapped_adsorbate.source_ctab_atoms` 按输入顺序列出同位素、形式电荷、自由基电子数和原始标签。按 `target_index` 找目标行，`atom_map_number` 可稀疏，0 表示未标记。手性标签依赖源图邻接顺序。载体电荷和自旋描述输入分子，不能代替吸附后整个体系的电子态。

省略 `fixed_layer_indices` 时从已核对的清单读取，缺清单时不推断预期固定层。显式 `[]` 表示要求无固定行。部分固定另核对 `frozen_direct_axes`，斜胞中 Direct 轴沿晶格方向。约束分组须与载体和吸附物行号一致。映射失败时回查父结构、元素顺序、零基源行号和约束，重新生成匹配的清单，不能只更新校验和。

## 优化后分子转向、换吸附端还是解离 · 同一初态的末态对照

合成例：N 端吸附的 NO，初态行序 Cu、Cu、N、O，末态均重排成 O、N、Cu、Cu。按清单检查来源，映射填初态每一行在末态的编号；`axis` 按末态 N→O 填。不同映射分批检查。范围为此例的距离比，不是通用键长判据。

```json mcp=structure_adsorption_batch_preflight case=adsorption_end_changes
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"candidate_manifest_path":"/project/family/adsorption_candidates.json","structure_paths":["/project/CONTCAR.same","/project/CONTCAR.tilt","/project/CONTCAR.switch","/project/CONTCAR.split","/project/CONTCAR.recon"],"reference":{"path":"/project/family/POSCAR.ads_00_top","target_indices":[2,3,1,0]},"adsorption":{"axis":[1,0],"ranges":{"Cu-Cu":[0.65,1.2],"Cu-N":[0.65,1.2],"Cu-O":[0.65,1.2],"N-O":[0.65,1.2]}}}}
```

先看 `endpoint_identity.mapped_components` 和 `reference_comparison.events` 的断键与成键，再看接触边和 `orientation_change_deg`。跨胞倾斜 30°、N–Cu 接触不变时，仍可能有周期边界复核提示。翻转 180°、N–Cu 换成 O–Cu 且 N–O 保留时是 `anchor_switch`。N–O 断开后两端分别接触 Cu 时，`dissociation` 和 `anchor_switch` 可同时出现，此时轴夹角不再表示完整分子的转动。若只有 Cu–Cu 配位改变，按 `possible_reconstruction` 另存候选。已知结构可保留，不能把原标签直接用于这些变化后的构型。

## 从多个双齿初态批量复核各自的末态

同一候选清单中，两个 OCO 分别沿不同方向吸附。按任务记录用 `reference.paths_by_structure` 将每条末态路径原样对应到它自己的初始 POSCAR，不能按文件顺序、能量或末态相似性推断。只有确认所有行序未改时用 `same_order:true`；统一重排时改传 `target_indices`，映射不同则分批。不要混用共享 `reference.path`。配对由调用方声明，工具核对初始文件摘要、清单与分组，不证明计算来源。

```json mcp=structure_adsorption_batch_preflight case=paired_oco_endpoints
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"structure_paths":["/project/CONTCAR.second","/project/CONTCAR.move"],"candidate_manifest_path":"/project/poses/adsorption_candidates.json","reference":{"paths_by_structure":{"/project/CONTCAR.move":"/project/poses/POSCAR.ads_00_top","/project/CONTCAR.second":"/project/poses/POSCAR.ads_01_top"},"same_order":true},"adsorption":{"ranges":{"Cu-Cu":[0.5,1.35],"Cu-O":[0.55,1.2],"C-Cu":[0.6,1.1],"O-O":[0.45,1.25],"C-O":[0.65,1.17]}}}}
```

逐行核对 `results[].reference_path`、`endpoint_identity.reference_sha256` 和 `reference_comparison.initial`、`final` 的 `fragment_contacts`。同一片段初末齿数都为 2 且 `endpoint_identity.retain_original_label=true` 才列入原双齿保留组。齿数不变也可能换位，按 `events` 分列迁移、锚点变化与失去接触。单列缺文件、映射不明和几何复核项；不要把 `geometry_ready_paths` 当作保留清单。

末态去重时给上例的 `adsorption` 加 `"symprec_A":0.0001`（示例容差，Å）。按 `equivalence.groups` 的零基索引逐条回查 `results`：同一几何组可含保留、迁移或坐标跨胞的不同记录。例如两个末态都接触 Cu 0、2，其中一个从 Cu 0、1 换位，仍只计一组。保留各自的初态摘要、事件和复核标志，不能把组首的判定套给其他成员。跳过项另列未知；分组数不是已验证的能量极小值数。

## 双齿吸附物的末态复核：一个锚点离开表面、单齿位姿与脱附

以下示例用三行 Cu 和 O、C、O 三行吸附物，底层第 2 行全冻结。两端分别接触第 0、1 行 Cu。使用实际体系的物种、位点和结合方式确定接触范围。示例的 `ranges` 为距离与 ASE 共价半径和之比。局部修正用 `pair_ranges`，键由升序的两个零基行号拼成，如 `"1-5"`。每条 `required_contacts` 按吸附物、底物的顺序填写。

```json mcp=structure_adsorption_preflight case=two_anchors
{"server":"structure","tool":"structure_adsorption_preflight","arguments":{"structure_path":"/project/POSCAR.OCO","slab_indices":[0,1,2],"adsorbate_indices":[3,4,5],"fixed_layer_indices":[2],"adsorbate_bond_pairs":[[3,4],[4,5]],"xy_centering_policy":"off","reference":{"path":"/project/POSCAR.OCO","target_indices":[0,1,2,3,4,5]},"adsorption":{"required_contacts":[[3,0],[5,1]],"ranges":{"Cu-Cu":[0.5,1.35],"Cu-O":[0.55,1.2],"Cu-N":[0.55,1.12],"C-Cu":[0.6,1.1],"O-O":[0.45,1.25],"N-O":[0.45,1.25],"C-O":[0.65,1.17],"C-N":[0.65,1.17]}}}}
```

示例用同一文件核对初态。比较末态时把 `structure_path` 改为末态路径，按行序更新映射、分组和各边的目标行号，保留初态参照与原要求。看 `reference_comparison.endpoint_contact_state` 和逐边的 `adsorption.contacts`、`lost_contacts`。例如 N/O 双齿分子的 N 远离、O 仍接触，分子图保持且齿数从 2 降到 1，属于 `contacted` 下的 `anchor_switch`，不能沿用原双齿标签，也不等于脱附。缺少 Cu–O 等接触判据时可能是 `unknown`；只有 `no_contact` 才表示按完整判据未见任何接触，仍需另核脱附。

保留初末态文件、摘要、原清单与比较报告。复核分子连接、剩余接触、意外接触和碰撞后，另开单齿候选：以末态为输入，显式给出核对后的目标行分组、固定行、分子键和新模式的 `required_contacts`，不传旧清单或旧参照。下一轮再用该末态作 `reference.path`，不能用自比通过替代原来的变化记录。

检查 `adsorption.fragment_contacts` 中的接触边数 `coordination` 和参与接触的吸附物原子数 `denticity`。同一个 O 桥联两个金属时两者分别为 2、1，两个 O 各接触一个金属时分别为 2、2。多分子用 `fragments` 分开声明。意外接触、断失接触或缺乏范围都要复核，即使参考结构也有同一偏差。周期像按法向真空间隙展开计算高度，原始越界仍会提示。

例如两个独立 O 占用第 3、4 行时，填 `"fragments":[[3],[4]]`，相应调整键、位点和参考行。每个原子只归入一个片段。`uncontacted_fragments` 列出按已给范围找不到接触的片段，先复核物种和结合模式，不能只凭距离宣称脱附。只给 `molecule_count` 大于 1 时可算面密度，但缺少分组就无法确认各分子接触和镜像距离。分子数不能超过吸附物原子数。

```json mcp=structure_adsorption_batch_preflight case=parent_evidence
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"structure_paths":[],"adsorbate_indices":[],"parent_review":{"parents":[{"task_id":"p","numerically_accepted":true,"identity_valid":true},{"task_id":"q","numerically_accepted":true,"identity_valid":true,"retain_original_label":false}],"cases":[{"task_id":"next-p","parent_task_id":"p"},{"task_id":"next-q","parent_task_id":"q"}]}}}
```

只分类子任务时用空路径列表。只有明确接受数值与物种身份且无重构或身份复核项的父记录才能让子项进入 `eligible_for_child_checks`。供体半径比不能单独证明身份。已有端点判定时将预检返回的 `endpoint_identity` 原样放入对应父记录的同名字段，也可将其中的 `original_species_status` 和 `retain_original_label` 一起填入父记录。端点证据不能代替数值或身份验收，内外字段冲突时不放行。若物种已变或尚未评估，即使旧记录标注了身份有效也要复核。例中 `next-q` 留在 `review_children`。两列不包含父任务，不执行撤单或提交。

## 缺陷行号和输出顺序

下例把两层 Ni 膜的第一行替换为 Cu。输入行号从零开始，最终按元素分组。按 `output_to_parent_indices` 逐行核对导出原子的母体编号、`symbols`、`counts` 和冻结标记。新增的间隙原子没有母体编号，记作 `null`。

```json mcp=structure_build_dopant case=first_row
{"server":"structure","tool":"structure_build_dopant","arguments":{"structure_path":"/project/POSCAR.film","site_index":0,"dopant_symbol":"Cu","output_path":"/project/POSCAR.doped"}}
```

`structure_build_vacancy_interstitial` 输出两个分别从同一母体出发的候选。空位编号不能重复或删尽全部原子，间隙位置为三个有限分数坐标。两条输出路径都需未占用。生成后仍需检查近邻、局部配位和电荷态。

## Packmol 内联输入

在新目录放入两原子 CO.xyz，键长 1.14 Å。Packmol 21 需要可回卷输入，内联文本自动暂存为独立输入文件。也可单独使用 `args=["-i","packmol.inp"]`。不得同时传入两种输入。

```json mcp=structure_run_packmol case=pack_co
{"server":"structure","tool":"structure_run_packmol","arguments":{"workdir":"/project/","stdin_text":"tolerance 2.0\nfiletype xyz\noutput packed.xyz\nstructure CO.xyz\n number 2\n inside box 0. 0. 0. 10. 10. 10.\nend structure\n","expected_outputs":["packed.xyz"],"timeout_seconds":30}}
```

在绝对工作目录内声明新的 `expected_outputs`，确认和输入脚本的输出名一致。未声明的输出不会自动核验。读回两个 CO，确认键长、分子间距、盒内范围和进程输出。若进程退出但文件缺失或未满足装填条件，保留诊断并在新目录调整输入重试。装填不提供平衡或能量证据。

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

单结构正式准备成功会返回 `prepared_for_codex_review`，应包含同一审查包的 `preparation_ref`、三份独立审阅提示和两个后端各四张 PNG。逐图核对紧邻图注的后端、视角和图像元数据，图注错位时停止分发并复核原始返回。预览的联系图和哈希不能充当这一引用。若后端版本、视角、图像摘要或源文件变化，保留已有证据，核对原子顺序和当前文件后重新准备。不要提交预览引用或代填审核结果。

例如核对硅结构和拟采用的候选文件。先确认项目中的 `POSCAR` 与 `CONTCAR` 对应同一待审构型。使用 Codex 主机审查时，准备后分发同一审查包给三个独立角色。

```json mcp=structure_review_prepare_vasp case=silicon_review
{"server":"structure","tool":"structure_review_prepare_vasp","arguments":{"project_root":"/project/silicon","request_id":"silicon-review","invocation_kind":"manual","review_subject_locator":"/project/silicon/POSCAR","input_candidate_locator":"/project/silicon/CONTCAR"}}
```

仅在已配置且获授权使用单次审查服务时，才按下例一次完成审查。返回 `structure_review_requires_prepare_finalize` 时使用上面的分步流程。

```json mcp=structure_review_vasp case=silicon_review
{"server":"structure","tool":"structure_review_vasp","arguments":{"project_root":"/project/silicon","request_id":"silicon-review","invocation_kind":"manual","review_subject_locator":"/project/silicon/POSCAR","input_candidate_locator":"/project/silicon/CONTCAR"}}
```

签发通过回执前会复核本地源文件和候选文件。遇到 `structure_review_input_changed` 时检查文件缺失、重定向及字节变化。遇到 `structure_review_request_mismatch` 或 `structure_review_packet_mismatch` 时检查请求与审查服务返回的证据是否串用。对当前构型重新准备并独立审查。使用回执前还需比对当前输入摘要、有效期和签发身份，不能只凭 `status=ok` 或同名请求复用。隔离测试签发仅验证协议，不能用作项目签审。

调用 `structure_review_finalize_vasp` 时使用原项目和正式准备引用。`reviewer_outputs` 必须包含三个角色各自返回的 `reviewer_role`、`outcome` 和 `findings`。逐条核对发现中的 `evidence_refs` 能回到本次审查包。遇到 `schema_validation_failed` 时按返回的数组下标和字段路径复核原意见。缺字段、缺证据或收到 `invalid_structure_review_outputs` 时，交回对应审阅者补全。没有审查回执时不得放行，审查通过也不授予任务提交权限。

遇到 `structure_review_candidate_mismatch`，核对晶胞、原子顺序、坐标和每行固定方向。弛豫后的新构型应作为新的审查对象。遇到 `structure_review_runtime_changed`，在当前项目、当前配置下重新准备并独立审查，不能把旧意见套到新任务类型。

部署检查受阻时，先核对安装清单、受保护身份和设置文件的完整性。初次配置失败只回退本次尚未发布的身份和新建空目录。发现已存在的身份或设置时，不删除、不覆盖，按既有部署流程核对原绑定后再更新。存储写入中断先核对签名索引，缺索引时从受信备份恢复，不把孤立文件当成回执。确保项目内的索引、对象库与渲染目录彼此独立，没有链接重定向。运行时恢复后仍需从受信存储重新核验准备记录，缺少评审意见不能放行。

有序 NEB 部署验收只在独立验收目录的内置样例副本进行。查 `vasp_neb_qualify_project` 时用 `detail="input"` 获取当前参数定义。样例文件发生同长度变化时应报 `neb_file_hash_mismatch`。核对 `drift_restored` 和 `candidate_replay_identical`，确认恢复后回到同一候选。恢复异常先检查文件归属与摘要，勿覆盖其他写入者的结果。此处的 `internal_review_candidate` 只说明验证链路可用，不能以样例代替真实路径收敛或独立审查。

验收时核对路由和业务状态、双后端八个独立图像引用及哈希、准备引用和回执编号。回执须与本次请求、输入摘要和审查包一致。安装清单、程序目录或身份配置发生重定向时，停止部署，核实真实路径和旧绑定后重试。隔离服务的三角色阻断回放预期返回 `outcome=fail`，仅验证传输、持久化和拒绝路径，不等同独立审查。

## Cu(111) 和 CO

### 检查本地 Python 建模环境

先用 `structure_python_probe` 复核主要库版本以及 `ase.Atoms`、`pymatgen.core.Structure` 能否导入。离线核对来源时可将已知 POSCAR 作为 `structure_resolve_source_record` 的 `fixture.content`，设置 `fixture.content_format="poscar"`、`write_source_artifact=true` 和新的 `source_artifact_dir`。文本快照保留空白和换行。把返回的 `source_record` 与 `task_family="slab"` 交给 `structure_prepare_canonical_package`，核对原件哈希和规范结构的元素。哈希冲突时保留现存文件，核实原件后在新目录重新建立记录。`fixture_replay` 只代表本地回放。

```json mcp=structure_python_probe case=local_imports
{"server":"structure","tool":"structure_python_probe","arguments":{}}
```

### 从铜晶胞切出 (111) 晶面

```json mcp=vasp_modeling_slab_candidates case=cu_surface
{"server":"vasp","tool":"vasp_modeling_slab_candidates","arguments":{"request_id":"cu111","source_structure":{"structure_id":"Cu","species":["Cu","Cu","Cu","Cu"],"lattice_angstrom":[[3.6,0,0],[0,3.6,0],[0,0,3.6]],"fractional_coordinates":[[0,0,0],[0,0.5,0.5],[0.5,0,0.5],[0.5,0.5,0]],"pbc":[true,true,true],"constraints":[],"atom_identity":[{"source_index":0,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":1,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":2,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"},{"source_index":3,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"}],"content_sha256":"690ce7bd7f56287aa8e1ead323d021d8ae4f1ae5de78908f99d79f93e884d9d9"},"miller_index":[1,1,1],"min_slab_size_angstrom":5,"min_vacuum_size_angstrom":18}}
```

上例的 3.60 Å 是演示晶格，不是实测或收敛结果。没有母体时先查项目结构，试摆可明确使用假设晶格，正式比较前再核实来源。

若要比较单个 CO 的不同起点，沿用下方 3×3×1 板层，改用 `site_kinds=["ontop","bridge","fcc","hcp"]` 和默认对称约化，先读回位点数 N，再用 `coverage_fractions=[1/N]`（传实际数值）。本例 N=4，表示每个构型放一个分子，不是 1/4 单层。候选按方位角和已枚举的位点类别组合分别做结构去重，避免把空心位并入桥位。不要叠加指定 `hollow` 与其细分类作为覆盖分母。若按 C、O 行顺序改为 O 端朝下，须将 O 放在原点、C 朝局部 +z，同时把锚点改为 1；只改锚点不会翻转分子。沿分子轴转动可能产生相同方向，查 `first_matching_azimuth_deg`。将选中候选原样交给 `vasp_recommend_task_settings.modeling_candidate`，以返回的 `application_plan.preview_parameters` 调用 `vasp_input_bundle_compile` 只读预览；这些是起始几何，不是弛豫后的稳定性排名。

若只放开三层板的最上层和 CO，逐条传入同一母板的 `modeling_candidate`，共用 `task_family="adsorption"`、`periodic_boundary_flags=[true,true,false]` 和 `fixed_layer_count=2`，不要复用上一条的原子编号。已有约束冲突时先对照 `recommendation.selective_dynamics.requested_layer_review`，保留原设置可省略层数，确需重选则从母结构重新生成。每条预览分别核对 `modeling_source` 中的一基原子角色和编译结果 `files.POSCAR.content` 的晶格、物种顺序及逐行标记，不能把推荐时的原始 `poscar_content` 当作已冻结。本例应有底两层 18 个 Cu 为 F F F，其余 9 个 Cu 和 C、O 为 T T T。`preview_requires_vaspkit_402` 表示只核过内存预览，未执行原生写入，不能把预览摘要当作落盘证明。

切面前先核对母结构的标记。快照的 `constraints` 是从 0 起算的整原子冻结行号组；母位点的每个周期副本都会被冻结，并不代表只冻底层。部分轴冻结须在切面与重定向后按最终晶格另行核对，不能把旧轴布尔值当行号或原样套用。若 `metadata.source_site_mapping=verified_replication`，每个副本有独立的 `atom_identity[].source_index`，其 `parent_source_index` 指向母位点。带标记的母结构若因原胞化无法保留一一对应，改用 `primitive=false` 重试；未标记的常规结构可保留 `unresolved` 的几何候选。裸表面全部冻结时不能直接转为结构优化。

1. 选定返回的终止面，将 `candidates[i].structure` 作为 `slab`。按表面法向投影选底层，再用含约束和对应哈希的新快照。将沿分子局部 +z 的 CO 作为非周期 `adsorbate`，C、O 距离 1.14 Å，C 在原点。
2. 对 `vasp_modeling_adsorption_sites` 和 `vasp_modeling_adsorbate_candidates` 使用同一组 `request_id`、`slab`、`adsorbate`，设置 `distance_angstrom=1.8`、`orientation_anchor_index=0`、`site_kinds=["ontop"]`、`surface_supercell=[3,3,1]` 和 `symm_reduce=0`。位点分数坐标对应返回的扩胞晶格。先数位点，再给生成工具 `coverage_fractions=[0.1111111111111111]`、`max_configurations=2`、`retain_equivalent_seeds=true`，本例九选一，保留两个种子用于读回。核对 `enumeration.unsampled`，示例未穷举。另看 `metadata.enumeration.collision_rejections`：碰撞的构型已计入 `visited`，不作为候选或等价结构。若 `periodic_self_image` 非空，吸附物与自身相邻周期副本的间距低于 `min_interatomic_distance_angstrom`，不是分子内部键长太短。可复核取向或扩大面内晶胞并重新确认覆盖度；所有尝试都碰撞时返回 `BLOCK`。通过该几何下限不表示镜像相互作用已经收敛。
3. 覆盖分数的分母是实际枚举的位点数。若所得原子团数不是整数，调整扩胞、对称约化或分数。预算至少覆盖每个非零覆盖度和方位角组合，空表面只计一次。比较面积密度要读 `adsorbates_per_nm2`。仅在能辨认下层堆垛的密排面使用 fcc/hcp 标签，`subsurface` 表示次表层投影对应的吸附位置。吸附物有冻结约束时，需明确旋转后基底和吸附物的索引，再应用约束。
4. 用新 POSCAR 读回原子顺序、晶格和 Selective dynamics。本例为 27 个 Cu 加 CO，底层冻结 9 个 Cu。交给 `structure_adsorption_batch_preflight`，以实际零基行号传入 `slab_indices`、`fixed_layer_indices`、`adsorbate_indices=[27,28]` 和 `adsorbate_bond_pairs=[[27,28]]`。缺少键对时先补映射，再检查高度、镜像间距和真空。筛选清单必须绑定候选哈希，并在转入 VASP 前复核元素顺序和冻结标记。

沿 c 跨胞的周期薄板应先按 a、b 的法向找最大周期空隙。吸附位查找与 `vasp_task_family_check` 真空扫描按整根 c 向量平移跨界原子，保留倾斜方向的横向偏移。若需重新切分且最大空隙并列，先明确薄板的连续周期像。真空扫描的 `values` 是整个胞的法向总空隙（Å）。用 `mode="preflight"` 读回每个 `points[].input_bundle_arguments.poscar_content`，核对法向厚度、层间距离与冻结行。

## 只把通过初态检查的位置交给 MLIP 预优化

1. **先选原件，不生成 DFT 输入。** 用 `structure_adsorption_batch_preflight` 对建模清单中的原 POSCAR 检查接触和键对。只取 `results[].status="ok"` 的行，以 `candidate_manifest_sha256` 和零基 `manifest_index` 定位，勿按筛选后行号或文件名重编号。若已有同判据的 VASP 推荐，再与其 `batch_preview_parameters.adsorption_batch.manifest_indices` 及 `preview` 行取交集。清单摘要不同、索引歧义或原件摘要不符，先重核；交集为空不回退为全选。例：Cu(111) 上 OH 的顶位、桥位是 0、1，空心位 2 报 `adsorption_uncontacted_fragments` 时保留其诊断，只送 0、1。
   交件前把同名副本交回同一份清单预检。对每个选中编号要求恰好一个匹配的合格行；再按用户选定的顺序取回，不能直接用批次返回顺序。位点名查原清单的 `candidates[manifest_index].site_type`，用 `adsorption.contacts` 核实际接触行，不从文件名猜。两份桥位副本即使都为 `ok`，编号 `[1,1]` 也不能交作 `[0,1]`；列出缺少的 0 和重复的 1，等核对原件，不自动补位。

2. **逐项保留来源。** 对照清单的 `constraint_verification.poscar_sha256`（带 `sha256:` 前缀）、预检的 `source_poscar_sha256` 和实际文件字节。保存每项的清单摘要、原编号、`atom_identity_map_sha256`、`adsorbate_indices`、`selective_dynamics.frozen_direct_axes`、输入摘要与交件路径。例中 27 Cu 后 O、H 为 27、28，底层 0–8 三轴冻结；按实际 POSCAR 读回，不套用示例编号。不得用丢失约束的普通 XYZ 替换，或把居中预览摘要当原件摘要。
3. **路径与文件摘要同步排序。** `mlip_prepare_batch_manifest` 不上传本地文件。用已核验的同一份清单和预选行，按目标路径映射生成两列参数，不手录摘要。例中用户选择 `[1,0]`，两列均为桥位在前、顶位在后。保留原编号对照表；MLIP 的 `structure_index_zero_based=0` 此时指原编号 1。下例 `rows` 是原 POSCAR 的预检结果行，`manifest_sha` 是已核对的建模清单摘要，`target_paths` 按原编号给出目标端绝对路径。

   ```python
   selected = []
   for i in [1, 0]:
       row, = [r for r in rows if r["status"] == "ok"
               and r.get("candidate_manifest_sha256") == manifest_sha
               and r.get("manifest_index") == i]  # 缺失或重复即停
       selected.append((target_paths[i], row["source_poscar_sha256"]))
   batch_inputs = {"structures": [path for path, _ in selected],
                   "structure_sha256": [sha for _, sha in selected]}
   ```

4. **区别计划和运行。** 按 [MLIP 受控批次说明](../../chem-ml-real-compute-runbook/SKILL.md#controlled-mlip-manifest)，在已授权的目标范围内给上述两列补新 `manifest_path`、`model`、`weight_ref`、`operation="relax_short"`、`steps`、`fmax`。逐项摘要为完整原件的 64 位小写十六进制；省略 `structure_sha256` 不会自动绑定输入。权重、环境或输入未核时只看 `dry_run=true` 计划，不提交。此时不读目标字节；即使生命周期显示 `prepared` 也不代表已写清单或运行模型。实际准备后查 `structure_sha256_checked=true` 和 `task_count`，重开时传回 `manifest_sha256`，这是 MLIP 清单摘要，不是建模清单或 POSCAR 的摘要。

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

从多帧 XYZ 提取带电子态的末帧时，保留原始头行和坐标，核对 `resolved_frame_index`、`output_sha256` 与 `declared_state`。带 Properties、晶胞或周期标记的帧要把输出名改成 `.extxyz`。下面用 H₂ 的两帧普通 XYZ，末帧声明 `Charge=1 Multiplicity=2`，参考端点亦为同一电荷和多重度。示例的行映射要求已确认两行氢的对应关系。

```json mcp=structure_extract_scan_endpoint case=selected_state
{"server":"structure","tool":"structure_extract_scan_endpoint","arguments":{"trajectory_path":"/project/scan.xyz","frame_index":-1,"output_path":"/project/product.xyz"}}
```

```json mcp=structure_align_qst_endpoints case=declared_endpoints
{"server":"structure","tool":"structure_align_qst_endpoints","arguments":{"reactant_path":"/project/reactant.xyz","product_path":"/project/product.xyz","product_atom_mapping":[1,0],"output_dir":"/project/aligned"}}
```

QST 各端点已声明的电荷和多重度必须相容。遇到 `qst_declared_state_mismatch` 时回到原记录核对体系及电子态，再用空目录重试。缺值仍未知，对齐完成后仍要检查计算输入。

```json mcp=structure_build_surface_adsorbate case=finite_cluster
{"server":"structure","tool":"structure_build_surface_adsorbate","arguments":{"slab_path":"/project/Cu4.xyz","adsorbate_path":"/project/CO.xyz","output_dir":"/project/cluster","site_types":["top","bridge","hollow"],"height":1.8}}
```

此例只适用有限簇。上层三个不共线的 Cu 用坐标 (0,0,2)、(2.5,0,2)、(1.25,2.165,2)，底层一个 Cu 在 (1.25,0.72,0)。检查 `site_indices`。XYZ 原点放在最高层上方，桥位取相邻两原子，空心位取三原子重心。无限表面请使用周期结构入口。

```json mcp=structure_check_clashes case=periodic_pair
{"server":"structure","tool":"structure_check_clashes","arguments":{"structure_path":"/project/POSCAR","input_format":"vasp"}}
```

`structure_check_clashes`、`structure_check_bond_lengths` 与 `structure_check_connectivity` 可用同一路径和格式。检查原子对数、最短距离和最小镜像标记。接触和按共价半径推测的连接关系无法确定键级或质子化。重排到 XYZ 的 `structure_align_atom_order` 仅接受两份普通单帧 XYZ，周期结构保留原生格式。

## 记录选帧、原子映射与化学组装

路径替换为已有输入和未占用的输出。通过 `chem_compute_call_tool` 读取 `result`。记录和原子行均从 0 开始，`frame=-1` 取末条。只选一帧时多记录文件必须指定 `frame`，检查返回的 `frame_index` 和 `frame_count`。追加整段轨迹用 `append_input_paths`，与选帧互斥。

```json mcp=structure_check_connectivity case=state_frame
{"server":"structure","tool":"structure_check_connectivity","arguments":{"structure_path":"/project/scan.xyz","frame":-1}}
```

对上述 H₂ 末帧核对 `identity_record.charge.value=1` 和 `spin_multiplicity.value=2`。XYZ 中 `charge`、`multiplicity`（或 `spin_multiplicity`）忽略键名大小写，可用引号。普通注释中的描述不能提供电荷。只在已知电荷、元素齐全的有限分子上核对电子数、多重度上限和奇偶性。SD 图按形式电荷和未列出的氢计数。周期结构不做孤立分子推断。重复声明、矛盾状态或非 Å 长度单位要回查原输入，确认单位后换算坐标及晶格，勿只改标签。未声明的多重度不能从键长猜测。

有 `atom_id` 或 `id` 的轨迹用 ExtXYZ 或 ASE traj 追加并核对 `identity_round_trip=verified`。各帧元素、周期和逐行 ID 必须一致，已声明的状态不得冲突。遇到映射失效时从未改动的源帧恢复，按每帧实际原子顺序重新建映射。POSCAR 需另存转换回执，在 `atom_mapping` 中区分 `output_to_source`（当前输入行）、`output_atom_ids`、`output_ids` 和 `output_source_indices`（上游父行），按 `potcar_order` 配赝势。核对 `source_declared_state`，POSCAR 本身不携带这些电子态字段。

```json mcp=structure_check_connectivity case=graph_record
{"server":"structure","tool":"structure_check_connectivity","arguments":{"structure_path":"/project/ligand.sdf","frame":0}}
```

SDF/MOL 的 `identity_record.scope=declared_molecular_graph` 使用 RDKit 解析的图，包括芳香性、键方向、同位素、显式氢及形式电荷。核对 `candidate_bonds`、`source_atom_mapping`、`donor_idx0` 和 `spin_multiplicity`。供体来自逗号分隔的零基 SD 字段，缺供体或多重度时返回空值。二维图只能用来检查连接。普通 XYZ、ExtXYZ 和 POSCAR 的距离近邻不能确认化学键。ExtXYZ 看 `periodic_boundary.pbc` 和 `move_mask_cartesian`，POSCAR 看 `move_mask_direct`，真值表示允许移动。

```json mcp=structure_convert_with_ase case=graph_carrier
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/ligand.sdf","frame":0,"output_path":"/project/ligand.extxyz","output_format":"extxyz"}}
```

```json mcp=structure_convert_with_ase case=graph_restore
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/ligand.extxyz","output_path":"/project/restored.sdf","output_format":"sdf"}}
```

ExtXYZ 头包含选中记录的完整 SD 内容，包括原有属性。只在可共享相同数据的范围内传递。检查 `sd_record_sha256` 与恢复文件的 `output_sha256` 一致。坐标、顺序、约束或记录不匹配时保留原件，改用对应真实新几何的分子记录。普通 XYZ 不能恢复键级。

`sd_origin_check=consistent` 表明来源摘要、选帧、总帧数及记录摘要内部一致，不能证明签发身份。旧文件可能返回 `legacy_unverified`，应与原始 SD 文件及其选帧核对。

### XYZ 总电荷与来源帧

XYZ、ExtXYZ 和 ASE 轨迹的帧头可用 `charge`、`total_charge` 或 `net_charge` 声明总电荷。字段不分大小写，同名不能重复，异名并列时数值必须相同。遇到 `conflicting_declared_charge`，回查实际选帧的生成记录，统一声明再试。没有声明时保持未知，零电荷显式写 `charge=0`。多重度用 `multiplicity` 或 `spin_multiplicity`。普通 `spin` 仅作注释，不能推断多重度。原生构象导出的 `spin` 使用多重度约定，须同时核对 `native_ensemble_sha256` 与非负的 `native_frame_index`，二者指向原始集合。缺项或损坏时回原始集合重导。

例中 `ions.extxyz` 的第二帧为 H₂⁺，头行含 `total_charge=1 multiplicity=2`。若还带原生集合摘要和来源行，核对 `source_native_frame`、`native_frame_round_trip`。输入文件的零基 `frame_index` 与原生帧序号可以不同。已绑定 SD 记录的载体不能再追加另一组原生帧标识。对普通 `spin`，核对 `source_spin_annotation` 和 `spin_annotation_transfer`。数值注释必须有限，收到 `invalid_spin_annotation` 时应回源核对，不能用零代替缺失值。`native_frame_transfer` 或 `spin_annotation_transfer` 为 `source_only` 时，对应字段只在源帧保留。

ExtXYZ 的 `id:I:1` 和 `atom_id:I:1` 使用十进制整数，`01` 与 `1` 视为同一 ID。若前导零或下划线属于标签本身，使用 `id:S:1` 或 `atom_id:S:1`。即使没有电荷或多重度，带原生帧标识的 XYZ 也要保持位点身份。换元素时新建候选并复核来源及电子态。

```json mcp=structure_convert_with_ase case=indexed_charge
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/ions.extxyz","output_path":"/project/selected.traj","output_format":"traj","frame":1}}
```

逐原子列与帧头分开处理。ASE 把列 `charge` 读为 `charges`，不要并列使用两者。`initial_charges`、`partial_charge`、`partial_charges` 保留各自含义。逐原子数值列即使叫 `net_charge`、`total_charge` 或 `formal_charge`，也不能用来推断帧头总电荷。大小写不同的自定义列如 `CHARGE` 按原名保存。转 ExtXYZ 或轨迹后核对 `local_charge_columns` 和 `local_charge_transfer=verified`。若 `state_transfer` 或 `local_charge_transfer` 为 `source_only`，相应数据未写入目标文件，保留源帧并核对下游输入。

工作台另存 XYZ 或 ExtXYZ 时，只有位点、对应元素和周期边界均保留才会传递已声明的电荷和多重度。重排保留的位点时，逐原子电荷列必须与位点同步移动。含这些列、帧标识或自旋注释的轨迹合并请用 ExtXYZ 或 ASE 轨迹。

有限 XYZ 或 ExtXYZ 通过 `structure_convert_with_ase` 显式指定 `output_format="xyz"` 时，会在第二行写回已知的电荷和多重度，核对 `state_round_trip=verified`。粒子属性另见回执 `source_particle_columns`。普通 XYZ 不承载固定轴、晶胞和 SD 图，需保留这些信息时选用对应的扩展或原生格式。工作台中保留的原子换序时要同时移动其 ID 及父行索引，绑定 SD 图的文件应先恢复到 SD 记录。

用 `structure_conformer_search` 或 `structure_mmff_optimize` 处理多记录 SDF 也要选帧。普通 XYZ 要提供显式氢顺序匹配的 SMILES。收到 `candidate_connectivity_changed` 或 `candidate_stereochemistry_changed` 时核对行号、距离和手性，距离判据不适用时用含真实键表的 SDF。保存为 SDF，核对 `output_to_source`，补加的 H 没有原始行号。构象优化不会沿用原记录的能量。

SD 电荷声明 `charge`、`formal_charge`、`total_charge`、`net_charge` 须逐项与图的形式电荷总和相符。`multiplicity` 或 `spin_multiplicity` 表示多重度。原件和无损载体按 `sd_spin` 提供 `spin` 注释，单独给出时不推断多重度。若英文态名（singlet 到 nonet）与多重度冲突，或数值在 S、2S、2S+1 三种解释下都不相容，先回查生成记录。生成新构象前明确多重度，派生构象不继承未定义约定的注释。带前缀的第三方注释不当作系统电荷或多重度。

恢复携带 SD 记录的 ExtXYZ 时，外层电荷、多重度与供体必须和内嵌记录一致。父记录与映射只从内嵌记录读取，不在外层重写。若实际改过物种、几何或行序，请从原始分子图重新生成并核对。

读取 `identity_record.declared_parent`（有声明时）。构象保留父文件的 `source_sha256`、`source_frame`（回执中为 `frame`）以及每行的 `output_to_source`。选取单组分时另存 `source_component_index`，仅新补氢可没有源行。组装产物以 `source_records` 和逐行的 [来源序号, 原子行] 追溯反应物，额外配位金属无旧行。两种格式不能混用。稀疏的 CTAB 原子映射号只作标签。来源损坏时退回原记录重建，不能通过删除部分字段或按元素猜测修补。声明内部一致仍需与真实父文件对照。

```json mcp=structure_conformer_search case=selected_conformer
{"server":"structure","tool":"structure_conformer_search","arguments":{"input_path":"/project/ensemble.sdf","frame":1,"num_conformers":2,"output_path":"/project/conformer.sdf"}}
```

按 `conformer_count` 核对 `conformers` 的实际返回条数，只在同一力场的收敛记录中比较能量。最低值应对应 `selected_conformer_id`。请求数是嵌入上限，力场排序不代表量子化学资格。ExtXYZ 必须包含元素及三列真实位置，不能用速度代替坐标。追加时各帧元素、周期性和已提供的原子 ID 顺序应相同。

XYZ 转换和分子电子态比较都按 Å 读取笛卡尔坐标。`periodic` 与 `pbc` 表示同一字段，只写一次。若 `coords`、`coordinate_mode` 或 `coord_type` 指明分数坐标，先用原晶胞转换。若 `position_units` 或 `distance_unit` 指明其他长度单位，先换算坐标和晶胞，再更新单位声明。

```json mcp=structure_convert_with_ase case=species_blocks
{"server":"structure","tool":"structure_convert_with_ase","arguments":{"input_path":"/project/support.extxyz","output_path":"/project/POSCAR","output_format":"vasp","frame":0}}
```

XYZ 或 ExtXYZ 转 VASP 按元素首次出现的顺序稳定分组。保存 `atom_mapping`，用 `source_to_output` 更新位点与冻结行，用 `output_to_source` 回查母结构。按 `potcar_order` 和 `counts` 重建并核对 POTCAR、逐元素参数和逐行 MAGMOM。此转换不生成赝势。VASP 强制三维周期，核对真空、镜像接触和约束读回。同元素使用多个不同赝势时保留原生 VASP 块。

```json mcp=structure_build_reaction_complex case=donor_metal
{"server":"structure","tool":"structure_build_reaction_complex","arguments":{"fragment_paths":["/project/ligand.sdf"],"assembly":{"frames":[0],"coordination":{"metal":"Fe","formal_charge":2,"position_angstrom":"donor_centroid"}},"output_path":"/project/complex.sdf"}}
```

单个三维配体可显式给 `coordination.donor_idx0`，也可沿用 SD 声明。金属位置可给 Å 三元组或明确请求供体几何中心。检查新金属的 `metal_index`、所有供体指向金属的 DATIVE 键和配位距离。输出为未优化 V3000 结构，不能由配体多重度推断金属自旋。
保留结构继续优化。`coordination_energy.status=not_evaluated` 且 `value=null`，配位能需要计算口径一致的配合物、配体和金属参照能量。

另一种闭环示例将两份 `[NH-]CCBr` 组装成含两个 NH 的中性环并保留两个 Br⁻。使用独立空目录，按文件列表位置区分内容相同的原料。总电荷 −2，选取中性产物时重新核对其电子态。该模板只验证图配平，不预测反应路径。

```json mcp=structure_build_reaction_complex case=two_nh
{"server":"structure","tool":"structure_build_reaction_complex","arguments":{"fragment_paths":["/project/precursor.sdf","/project/precursor.sdf"],"assembly":{"reaction_smarts":"[NH-:1][C:2][C:3][Br:4].[NH-:5][C:6][C:7][Br:8]>>[NH+0:1]1[C:2][C:3][NH+0:5][C:6][C:7]1.[Br-:4].[Br-:8]","max_matches":64},"output_path":"/project/rings.sdf"}}
```

下面的单分子成环示例改用 `[O-]CCBr`。

```json mcp=structure_build_reaction_complex case=close_ring
{"server":"structure","tool":"structure_build_reaction_complex","arguments":{"fragment_paths":["/project/precursor.sdf"],"assembly":{"reaction_smarts":"[O-:1]-[C:2]-[C:3]-[Br:4]>>[O+0:1]1-[C:2]-[C:3]-1.[Br-:4]","max_matches":64},"output_path":"/project/rings.sdf"}}
```

成环示例输入为 `[O-]CCBr`，输出包含环氧乙烷与溴离子。模板两侧每个原子都要有唯一且守恒的映射号，反应物顺序与 `fragment_paths` 一致。逐条检查元素、同位素、总氢数和总电荷，变更质子数或电子数时需重新配平。每个候选对应一条二维 SD 记录，`output_to_source` 给出片段号及行号，新增金属为空值。`candidate_id` 标识忽略映射号后的异构分子图，不区分同图不同构象。核对 `equivalent_mappings`、`unassigned_stereo_count` 和 `rejected_matches`。若 `enumeration_complete=false`，仅检查了部分匹配。未指明的立体中心需要另行指定，不能声称已经遍历全部异构体。

## 成环产物选取与表面交接

保留上例完整反应物和含 Br⁻ 的产物文件，按 `component_indices` 选择环氧乙烷。先选帧，再按该帧首原子出现顺序从 0 选择连通分量。三维输入可在 `structure_mmff_optimize` 使用同一参数。分离后按片段重新核对电荷、供体和自旋，不能沿用整体多重度、能量或力。

```json mcp=structure_conformer_search case=ring_component
{"server":"structure","tool":"structure_conformer_search","arguments":{"input_path":"/project/rings.sdf","frame":0,"component_index":0,"num_conformers":2,"output_path":"/project/product.sdf"}}
```

```json mcp=structure_build_adsorption_sites case=ring_surface
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR.slab","adsorbate_path":"/project/product.sdf","output_dir":"/project/ring_surface","site_types":["top"],"height":1.8}}
```

环上三行映回所选产物记录，补加的四个 H 对应 `null`。传候选文件与清单给吸附预检，按 `mapped_adsorbate.declared_parent.target_rows` 找回产物行，再通过成环记录的 `output_to_source` 回查反应物。父文件信息是 SD 声明，需独立核对文件摘要。三维构象只用于生成初猜，预检和局部预优化均不代表吸附计算收敛。

## 双片段周期搜索

以下用同一个 O、H 顺序的有限双帧 ExtXYZ，分别取首帧和末帧。也可用显式氢三维 SDF/MOL。每个 `axes` 从对应分子原始行号取锚点和方向原子。两个单帧文件可省略 `frames`，只有一侧需要选帧时，另一侧可填 `null`。

```json mcp=structure_build_reaction_complex case=two_selected_fragments
{"server":"structure","tool":"structure_build_reaction_complex","arguments":{"fragment_paths":["/project/OH.extxyz","/project/OH.extxyz"],"output_path":"/project/POSCAR.pair","periodic_search":{"slab_path":"/project/POSCAR.slab","frames":[0,-1],"site_depth_A":0.1,"budget":12,"seed":343,"axes":[[0,1],[0,1]],"heights_A":[2,2],"tilt_deg":0,"repeat":[2,1,1],"minimum_A":{"fragment":0.8,"image":2.1,"surface":1.9,"vacuum":3}}}}
```

示例阈值用于小胞交接测试，实际应按体系和目标覆盖度给定。使用右手晶胞，沿 c 展开跨界薄片，核对 `slab_c_image_shifts`。输出的 `slab_indices` 与 `slab_source_indices` 一一对应，`fragments` 逐片段保留源行顺序。按输出编号复核 `move_mask_direct`，按 `atom_mapping.potcar_order` 另核赝势。扩胞后另算洁净参考并检查 k 网格。没有通过的样本只说明本轮采样未找到解。

`best.site_rows` 只在筛出的表层子集内编号。将 `site_source_indices` 用于原底物，输出 POSCAR 中按 `site_output_indices` 查候选位点，按 `fragment_anchor_indices` 查对应分子锚点。存在横向扰动时，还需实测锚点到位点的偏移。

在 `structure_adsorption_batch_preflight` 中复核拟合前后的重复候选时，只传一个模板，明确给出 `adsorption.symprec_A`。每条 `fit_recheck` 记录需有唯一 `candidate_id`（非空且无首尾空白的字符串或非负整数），`rigid_A` 和 `fitted_A` 都用数值三元组表示笛卡尔坐标（Å），按同一 `adsorbate_indices` 顺序排列。未显式指定时先查模板预检返回的行序。保留 `retain_split_groups` 中拟合后分开的构型。匹配区分同元素上不同的 Direct 标记，几何分组不证明旋转后的约束子空间等价、吸附物手性相同或能量可复用。

沿用 `selected_oh` 的 Cu₂O 基底和所选 OH。下面三个坐标对用于演示几何复核。先用实际返回的模板路径、分子源行和目标行替换示例。模板按 H、O 顺序接受坐标，源行 0、1 分别落在目标行 4、3。

```json mcp=structure_adsorption_batch_preflight case=fit_split_merge
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"structure_paths":["/project/poses/POSCAR.ads_00_top"],"candidate_manifest_path":"/project/poses/adsorption_candidates.json","adsorbate_indices":[4,3],"adsorption":{"symprec_A":0.0001,"preserve_adsorbate_order":true,"proper_rotations_only":true,"ranges":{"Cu-Cu":[0.5,1.3],"Cu-O":[0.5,1.2],"Cu-H":[0.5,1.2],"H-O":[0.65,1.3],"O-O":[0.5,1.3]}},"fit_recheck":[{"candidate_id":"a","adsorbate_indices":[4,3],"adsorbate_symbols":["H","O"],"source_atom_indices":[0,1],"rigid_A":[[3,3,6.8],[3,3,5.8]],"fitted_A":[[3,3,6.8],[3,3,5.8]]},{"candidate_id":"b","adsorbate_indices":[4,3],"adsorbate_symbols":["H","O"],"source_atom_indices":[0,1],"rigid_A":[[6,3,6.8],[6,3,5.8]],"fitted_A":[[3,3,6.8],[3,3,5.8]]},{"candidate_id":"c","adsorbate_indices":[4,3],"adsorbate_symbols":["H","O"],"source_atom_indices":[0,1],"rigid_A":[[15,3,6.8],[15,3,5.8]],"fitted_A":[[6,3,6.8],[6,3,5.8]]}]}}
```

`a` 与 `c` 的刚体位置相差一个横向周期，拟合后分开。`a` 与 `b` 从不同位置汇聚。分别核对 `rigid_groups`、`retain_split_groups`、`fitted_groups` 和 `merged_fitted_groups`。重复率为重复样本数除以样本数。`merged_pair_fraction` 以刚体分组不同的无序候选对为分母，本例为 1/2，没有此类候选对时为 null。组内以首个代表为准，容差邻近关系没有传递性。

默认按元素和冻结标记做几何匹配。要求同元素原子也逐行对应时设 `adsorption.preserve_adsorbate_order=true`，保留镜像分支时设 `adsorption.proper_rotations_only=true`。如有模板原始字节的 `source_poscar_sha256`，也传给每条记录。绑定分子清单后可传 `record_sha256` 和 `source_atom_indices`。遇到 `fit_template_mismatch`，按模板和实际源行重排两套坐标后重试。看 `checked_declaration_counts` 区分已核对的声明与仅按所给顺序计算的行。几何分组不能替代逐端点接触、键、电子态和能量核验。

若缺少部分元素对范围，已知判据下观察到的断键或成键仍会报告 `declared_bond_change`，同时保留 `bond_evidence_gap`。核对 `reference_comparison.events` 中零基的 `broken` 和 `formed`。不要将缺少完整连接图的变化直接判为解离，也不要把变化后构型的能量沿用到原物种。

全结构参照下，先检查 `reference_composition_delta`（有差异时返回目标减参照的元素数，H 为 −1 表示少一个氢），修正输入后重新映射。用 `endpoint_identity.mapped_components.initial` 和 `final` 中的目标零基行号及元素数追查氢的去向。键判据不全时片段为 null。结合成键行确认两个 H 是否连到同一 O，并另查表面接触和电荷，不能凭片段组成认定已生成游离水。仅发生 `anchor_switch` 也应单独保存位点分支。

# 分子动力学专项操作与复验

[返回 MD 主入口](../SKILL.md)

## 界面轨迹与自由能调用

先用 `chem_compute_list_tools` 查看 `md-engine` 和 `md-analysis` 的完整输入。确认安装版是否有下列字段。开发分支验收通过本工作树的 stdio MCP 入口。

`md_analysis_interface` 的 `discard_ps` 保留起点帧。XTC/TRR 提供 `step_clock` 时按积分步选帧。例如 `origin_ps=0`、`dt_ps=0.0005`、从步 0 起每 20 步保存，指定 0.03 ps 时从步 60 开始，指定 0.0300000001 ps 时从步 80 开始，再应用 `stride`。未提供时钟时按单精度时间比较，可能无法区分这两个起点。

等间隔分析同时核对相邻间隔和相对首帧的累计时间。大时间原点下，XDR 的舍入误差可能接近保存间隔。提供实测 `step_clock` 后先按存储精度核对全部原始时间和整数步号，再按积分步计算时间、分块滞后和续读窗口。原始时间若已重合或倒退，先找回可区分的生产记录。无时钟且时间分辨率不足时，不能凭文件帧序号补时间。

例如保存时刻为 0、1、3、4 ps，整体平移也不能按等间隔分析。若这是预定的不等间隔输出，设 `sampling_tick_ps=1`、`max_interval_ps=2`、`stride=1` 并去掉固定步距和按帧滞后的参数。舍弃段同样检查。若计划每 1 ps 保存，则先恢复缺帧。外部热力学量须逐帧匹配裁剪后、抽样前的时刻，变电荷则匹配抽样后保留的时刻。

续段重叠区必须逐帧匹配时间、步号、坐标和晶胞。即使不声明步距，也不能把相同时间和坐标、步号不同的记录当作重复帧删除。遇到 `conflicting overlap` 时回查副本、检查点和源文件顺序。旧增量状态可能重读一次，查看 `cadence_unverified`、`discard_precision_changed` 或 `overlap_steps_unverified`，复核起始步、保留帧数和完整分块数。

若拼接报 `steps 48 -> 52`，且约定每 2 步存一帧，则应查步 50；`next observed gap` 仅在当前读批还有下一条记录时给出，不能单凭它断定丢帧还是保存间隔改变。若步号连续而 `stored` 与 `expected` 时间不符，核对续跑实际积分步长和时钟原点。先以 `saved_profiles` 读回旧 MSD 的 `runs[].msd_sampling`，区分已选范围和完整块范围。确有变更时按各自原始记录分段分析；不要改写旧时钟、跨缺口计算位移或把前缀算成独立副本。找回正确续段后可用原 `resume_state` 重试。

距离直方图按输入的十进制分箱，含左端、不含右端。下例的 0.3 落入 [0.3, 0.4)，0.4 不计入。输入距离须已应用所需的周期边界处理，所有长度取同一单位。原始计数尚未按球壳体积和粒子密度归一化。

```json mcp=md_analysis_rdf_from_distances case=decimal_edges
{"distances":[0.29,0.3,0.4],"bin_width":0.1,"r_max":0.4}
```

1. 用 `md_system_preflight` 的 `parameters.packmol` 指定盒长 nm、容差 Å、种子、各组分电荷和分子数或目标 mol/L。核对实际取整、电中性、拓扑顺序。可用 `openmm_check` 检查本机 GRO/TOP。初始装箱可加 `verify_packmol_positions=true`，查 `openmm.packing_placement` 中各组分与共享离子的原子区间和实际高度。该检查使用原配方和几何区域，适用于尚未平衡和扩散的装箱坐标。固定电极应另外核对其模板绝对位置。用 `gromacs_pipeline` 传 EM、NVT、NPT、生产 MDP 和独立种子。检查平衡区间、实际末步、检查点和日志，再将 `interface_inputs` 中的相对路径对照回收目录解析。
2. `md_analysis_interface` 接收 `paths`、`topology`、`surface`、`carbon`、`nitrogen`、`edges_nm`、`discard_ps`、`stride`、`block_frames`。索引从零开始，法向为 a×b。原子浓度按瞬时分箱体积计算。XTC/TRR 使用保存的 ps 和晶格。OpenMM DCD 传 `native.engine=openmm`。LAMMPS 周期文本 dump 须包含 id 和 element，或提供 type 列及 `native.type_symbols`。按 ID 排序后必须与拓扑元素顺序匹配。传 `first_step`、`step_interval` 和单步 `dt`，OpenMM 与 lammps_metal 用 ps，lammps_real 用 fs，时间原点按第 0 步为 0。AIMD 的 `frame_interval_fs` 是相邻保存帧的时间。
3. 同一副本按时间排序文件，检查 `step_interval` 和 `expected_last_step`。不同副本以 `seed` 和 `replicas` 分开。长轨迹用 `detail=density`，可加 RDF 和取向。末段增长时加 `growing=true`，保留历次路径顺序及完整 `resume_state`。核对 pending_bytes、pending_frames、重复帧和新增帧。缓存丢失时省略状态，从原始文件重建。前缀变化须重新确认来源。浓度仅计完整块，RDF 和取向含未满块。
4. 桥接用 full 输出，保留原始 result、topology、分副本 replica_paths、温度、元素与粒子 ID、采样和独立性依据。抽取 `extract` 指定的抽样后帧，核对 source_frame、step、cell_nm、whole_xyz_nm、原子序号及误差。检查 `sampling_diagnostics`、漂移和重复间标准误。分区扩散仅为连续留在区间内的条件估计。续算边界和删失规则见返回值。
5. `md_analysis_bias` 的 `trajectory_windows` 按中心递增，每项含 path、center（nm）、k（kJ/mol/nm²）。同时传共同 topology、distance_pair、time_range_ps、edges 和 temperature_k。设置 min_overlap，检查邻窗重叠、有效样本和时间范围。PLUMED 输入用具名 COLVAR 字段及 rbias、时间单位和能量单位。请求 blocks、reference_bin 时，区间依据各等长独立块对同一参考箱的自由能差。PMF 以所给网格内的归一化概率密度为基础，最小值移至零，未加径向雅可比修正。保留来源哈希、单位和缺采样箱。

模式示例使用本地隔离夹具。用实际轨迹和拓扑替换路径，按照文件中的步号与时间核对两段的重复边界。

对 OpenMM DCD、LAMMPS 和 AIMD，按声明的十进制步长和单位生成帧时间。把 `snapshots[].time_ps` 原样作为 `discard_ps` 回传会保留该帧。时间稍晚即从下一帧开始。核对 `joined_frame` 与原始步号，尤其是跨续段或将 fs 换成 ps 时。声明网格只表明时间的换算依据，仍需核对原始步号、日志和可用的文件头。

LAMMPS 轨迹含 type 列时，查 `lammps_type_evidence` 的检查帧数和 ID–type SHA-256。多个力场类型可以对应同一元素，type 变更仍视为不同的轨迹身份，应核对原输入后重新分析适用区间。若只保存 element，原子类型证据留缺。下例用三个粒子及 1 fs 的积分步长核验时间与原子映射。

原生 LAMMPS、OpenMM DCD 和 AIMD 的界面分析用 `detail="full"`（体相示踪位移、径向分布或氢键驻留可用下文 `detail="msd"`、`detail="rdf"`、`detail="hydrogen"`），省略 `resume_state`。若收到 `md_native_full_analysis_required`，按此修正后可用 `response_detail="compact"` 缩短回复。分箱边界可达各帧中最小法向高度的一半，法向高度为晶格矢量 c 在 a×b 单位法向上的投影。旧版 XTC/TRR 密度统计在首次恢复时可能从已核对的源轨迹重算一次。`recovery.reason="cell_projection_changed"` 表示晶胞投影算法更新，`minimum_image_changed` 表示重算依赖最短映像的位移、取向、距离或接触，单独统计浓度可继续沿用原状态。下次传回新的 `resume_state`。

长分子跨周期边界时，`detail="full"` 同时给 `molecules`（连通的 `bonds` 和按原子下标升序的 `masses_da`）与 `alignment`。例如九原子链给完整的 1–2、2–3、…、8–9 键，拟合可只选 `[9,4,1,6]`。检查 `aligned.image_policy="bond_graph"`，与快照的 `whole_xyz_nm` 一致。按首个保留帧等权刚体拟合，RMSD 逐帧、RMSF 按所选原子顺序，均为 nm。同一分子内的 `orientation` 端点也沿键图还原，前提是每根键的最近镜像都正确。未声明或跨多个分子的拟合仍取相对首选原子的最近像，长分子可能折叠；跨分子的取向仍按每对最近像计算。

界面取向例：在常规界面参数里加 `orientation=[[1,2]]`，以原子 1 所在的有符号层分箱，统计从 1 指向 2 的向量与 a×b 法向的夹角余弦。反转端点会同时改变方向和分箱锚点。流式 `detail="density"` 和全量模式均可传上文的 `molecules` 键图还原长链的两端，未声明连通或跨分子时仍使用每对最近像；核对每份条件的 `orientation.pairs`、`vectors` 和表面选取。不把平均余弦当作平均角度。

`profile_report` 自动保留各副本 `orientation.csv` 和取向散点（空箱无点），不混合副本。分母按向量帧数，包含未满块的帧；如给定有效时间格，可用 `profile_weighting="elapsed"` 按前一帧保持至下一帧的向量·ps 加权，末帧不外推。用 `saved_profiles` 及 `profile_edges_nm` 合并相邻整箱时，从余弦和与分母重算而非平均各箱余弦。旧版归档缺少分母，不能据此复原取向；有时间格的旧流式回执首次恢复可能从源文件重算（缺少时长为 `orientation_time_missing`，从最近像切换到键图为 `orientation_images_changed`）。

**短轨迹诊断。** 单条轨迹的 `alignment`、`msd` 与 `md_analysis_diffusion_from_msd` 的精简文本回执会保留判断限制和放得下的观测；长数组回查 `structuredContent` 或 `delivery.next_call`，勿把省略当无数据。受约束水分子拟合后的 RMSD 极小只说明该分子的内部几何基本不变，并不证明液体稳定。MSD 的绝对采样时段见 `msd_sampling`，拟合横轴是滞后时间。即使短窗线性拟合给出了候选值，若只有三个滞后点且双对数斜率接近 2，运动更像弹道段，不能据此报告扩散系数；应另查更长时间窗、平衡和独立采样。

只看构象而不分析表面时，XTC/TRR 用 `detail="alignment"`，给 `paths`、`topology`、`discard_ps`、`stride`、`alignment`，长链仍需 `molecules`。不填 `surface`、C/N、层边界或分块尺寸。建议明确 `step_interval`（原始帧之间积分步数），保留各副本自己的首个采样帧；重叠段须逐帧匹配，缺步应拆开分析。拟合按 `chunk_frames` 分批，检查点保留首帧、每原子的在线矩与完整时间/RMSD 列，不留整段坐标；和其他流式分析一样可用下文 `save_resume_state`、`resume_file` 续算。用报告中的 `max_rmsd_frame` 作为 `extract` 的零基采样序号，可按原种子和检查点回取该构型。报告自动带上述两项拟合曲线，至少保留两帧。

下例九原子链含八根键，拟合只用四个非共线原子。把 `project_root` 换成证据目录，按实际轨迹改采样步距与质量。

```json mcp=md_analysis_interface case=stream_alignment
{
  "project_root":"/evidence/project","execute":true,
  "detail":"alignment","topology":"chain.gro","paths":["part0.trr","part1.trr"],
  "discard_ps":0,"stride":1,"step_interval":1,"seed":23,
  "alignment":[9,4,1,6],
  "molecules":[{"bonds":[[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9]],"masses_da":[12,14,12,12,12,12,12,12,12]}],
  "response_detail":"compact",
  "profile_report":{"destination":"chain-fit","label":"Chain","save_resume_state":true}
}
```

要带走全量界面分析的拟合结果，在新计算及重开时均设 `profile_alignment=true`。首次给 `project_root`、`alignment`、`profile_report={label,destination}` 和 `execute=true`；`response_detail="compact"` 时逐帧、逐原子数组只进文件。各条件的 `profile-0.json` 与 `profile_sha256` 交给 `saved_profiles`，不必再传轨迹；只读查看 `runs[].alignment`，或指定新目录输出 `rmsd.csv`、`rmsf.csv`、PNG 和可编辑图。最多 16 条曲线，拟合原子集合与镜像策略须相同，跨拓扑另核对原子身份。每条均对齐自身首个保留帧，按原生时间 ps 显示 RMSD，RMSF 为相对拟合后均值的逐原子帧统计；不合并曲线或估计副本误差。表格完整，长图仅显示端点与分段极值。

分批 XTC/TRR 不想把大段状态贴回对话时，沿用 `md_analysis_interface` 和原分析参数（`detail` 为 `density`、`rdf`、`msd`、`alignment` 或 `hydrogen`）。首次给 `project_root`、`execute=true` 和 `"profile_report":{"label":"water","destination":"batch-1","save_resume_state":true}`。成功后保留 `profile_report.resume_file`（路径和 SHA-256），而非 `profile-0.json`。下一次给相同项目根、原设置与声明、包括旧段的完整有序路径，并把这个短对象作为顶层 `resume_file`，不同时传 `resume_state`、`resume_encoding` 或 `resume_response`。可以继续使用 `observable_segment_page` 等读数。只读时不带 `profile_report`、`execute`；`checkpoint_status=unchanged` 表示旧检查点仍对应当前状态，`not_saved` 表示新增进度未存。要保留新进度，在下一次调用内直接指定新目录（如 `batch-2`）并开启上述两个写入开关，确认 `checkpoint_status=saved` 和新回执；旧回执不会被覆盖。检查 `new_frames`、`duplicates_removed`、`recovery.processed_segments`。每份状态含所有种子，解压后不超过 32 MiB。大状态不会随文件模式回包。损坏时找回原件或从已核验的源文件重算，不改摘要。闭合文件的身份与原路径仍需匹配，检查点不能替代原轨迹；离线比较已测剖面继续用 `saved_profiles`。

跨客户端续算时，将 `resume_state`、`colvar_segment_state` 或 `gk_stream_state` 原样传回各自的工具。新回执会按 [JavaScript JSON 序列化](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/JSON/stringify)习惯写出可精确表示的整数值，避免 `1.0` 转成 `1` 触发全量重读。通过 `new_frames`、`reused_segments` 或 `stream_samples` 核对复用情况。旧回执若在转发时失去精度，应从原始数据重建，保留数值精度和来源校验。

[LAMMPS dump 文档](https://docs.lammps.org/dump.html)说明，坐标可能到重建邻居表时才回到周期盒内。例如 20 Å 盒中一段末帧的 x 为 20.015 Å，重启首帧可为 0.0150006 Å。只对两段都是 `x y z` 且没有展开坐标或映像列的转储核对周期平移。晶胞必须相同。平移分量按默认六位有效数字重现较大绝对值，舍入残差每分量最多 0.00005 Å。查 `lammps_type_evidence.periodic_restart_frames` 和 `duplicates_removed`，重复帧只保留一次。若报告冲突，核对原始步号、ID、类型、晶胞及写出精度。不得放宽位移容差拼接不同状态。

**LAMMPS 位移路径。** `detail="full"` 下，`xu yu zu`、`xsu ysu zsu` 直接给展开坐标；`x y z` 或 `xs ys zs` 配完整 `ix iy iz` 时，按原子 ID 排序，把映像整数乘以当帧三条晶格矢量（包括倾斜项），只展开一次。实验室系 MSD 包含盒运动；非仿射 MSD 用相对盒原点的展开分数坐标差，映射到到达帧晶胞。分子质心跟随首个原子的展开路径，再按键重建整分子。只有包裹坐标时才按相邻保存帧做最小像推断，不能恢复保存间隔内的多次穿越。

看 `lammps_coordinates` 区分显式路径与推断。重启前后保持坐标约定，重叠时展开位置也必须一致；核对无重叠的续段是否重置映像、倾斜盒是否发生基矢翻转。旧 LAMMPS 存档没有映像解析版本，可只读比较浓度；重新拟合区域 MSD 必须用原始 dump 重算，避免把真实大位移折回盒内。

交给 `chem_compute_campaign_plan_followups` 时，LAMMPS 的 `particle_ids` 原样取自 `result.lammps_ids`，保留 `declared_time_grid` 和每帧的 `joined_frame`。原子 ID 和 LAMMPS 时间网格必须成对提供。若缺失或引擎不符，从原始 dump 和运行输入重新提取，核对 `dt` 在 `lammps_real` 下为 fs，在 `lammps_metal` 下为 ps。XTC/TRR 若提供了 `step_clock`，保留返回的 `validated_step_clock`。交接会按步号复核时间和保存间隔，跳帧或标识不符时从源帧重新提取。弃去初期帧后，`first_step` 仍指原始首帧。

```json mcp=md_analysis_interface case=lammps_atom_types
{
  "paths": ["types.lammpstrj"],
  "topology": "top.gro",
  "surface": [0],
  "carbon": [1],
  "nitrogen": [2],
  "edges_nm": [0, 0.5],
  "discard_ps": 0,
  "stride": 1,
  "block_frames": 2,
  "expected_last_step": 30,
  "native": {"engine": "lammps_real", "first_step": 0, "step_interval": 10,
             "dt": 1, "type_symbols": ["Au", "C", "N", "C"]}
}
```

**从 LAMMPS 项目回收结果继续分析。** 例如两种原子类型依次为 Na、Cl，按现有 `read_data` 预检和项目流程，在开始采样前写：

```text
dump frames all custom 10 trace.lammpstrj id type element x y z
dump_modify frames element Na Cl
dump_modify frames sort id
```

每个已声明的类型按编号给一个真实元素（可以重复）；只给质量、使用二进制重启或无三维周期证据时不推断映射。对已解析的周期 data 和已回收的常规文件，把 `analysis_result.interface_inputs` 整体作为 `md_analysis_interface` 的轨迹参数，补上 `discard_ps`、`stride` 和所选分析项即可。不要再补 `topology`。分析时将所有帧的升序 ID/类型与准备阶段的 `native.expected_id_type_sha256` 对照，核对 `lammps_type_evidence.prepared_id_types_matched`；匹配不证明坐标或重启来源。旧项目若无此字段，按下面显式选择来源。

**只有 LAMMPS dump 时。** 可省略 `topology` 并在 `native` 中明确给 `"order_from_dump":true`。每帧必须有稳定正整数 `id`，并有真实元素 `element` 或数值 `type` 配合按类型号从 1 起的 `type_symbols`。不依据质量猜元素。所有 LAMMPS 结构分析均核对已有的 `ITEM: UNITS`（real 的 dt 用 fs，metal 用 ps）与 `ITEM: TIME`（须匹配步号 × dt）；无标记时使用显式声明，不从文件名推断。按 ID 升序使用零基下标，与文件行序无关；核对 `lammps_ids` 和 `lammps_dump_order`。多副本要求相同 ID 和元素次序。可作界面、RDF、MSD 和氢键分析，选择器只按元素或索引。快照 `atom_names` 是元素符号，`atom_serials` 是原 ID；不假设残基或连通关系。需要分子质心或长链取向仍应显式给键图及质量。

用原文件和 `extract`，在 `profile_report` 指定 `export_snapshots:true`（不填 `snapshot_elements`），即可取回按 ID 排序的周期 extxyz 与逐原子 CSV，记录 `lammps_id` 与 `topology_index`，不填残基。若同时指定 `static_geometry_format:"vasp"` 并重排物种，先用 `source_to_label_atom_index` 从单点输出还原源序，再按 CSV 对应原始 ID。静态几何不含原模拟速度、电荷或力场，不能当作重启文件。

同一条轨迹经过重启时，先验证重叠帧，再检查结合原子相对指定基底位点的位置。下例两段在第 30 步重叠，第二段第 1 帧对应第 40 步。核对 `duplicates_removed=1`、每帧的 `step`、`source_path`、`source_frame` 和 `site_tracking`。两个 C 按原始粒子 ID 区分。拓扑名取自实际读入的 `atom_names`，区分大小写。

```json mcp=md_analysis_interface case=restart_site
{
  "paths":["left/trace.lammpstrj","right/trace.lammpstrj"],
  "topology":"top.gro", "detail":"full", "surface":[0], "carbon":[1], "nitrogen":[2],
  "discard_ps":0, "stride":1, "block_frames":2, "edges_nm":[0,0.5],
  "expected_last_step":70, "extract":[0,3,4,7],
  "native":{"engine":"lammps_real","first_step":0,"step_interval":10,"dt":1,"type_symbols":["Au","C","N","C"]},
  "site_tracking":{"binding_index":1,"expected_atom_names":["AU","C","N","C"],"expected_ids":[1,2,3,4],
    "sites":[{"site_id":"anchor","binding_indices":[0]}]}
}
```

`site_tracking` 仅用于 full 模式，必须指定 `extract`，每个副本最多 32 个位点、4096 个帧与位点组合。索引从 0 开始。单原子锚点返回最短镜像位移和距离。多原子位点需要同属 `surface` 的三个有序 `frame_indices` 和笛卡尔向外提示 `outward_hint`。第一个原子必须在 1–4 个 `binding_indices` 中。参考[局部位姿](../../chem-scientific-modeling/references/interface-poses.md)把**导出后**的原子索引对应到轨迹拓扑。`local_nm` 依次为切向、次切向和有符号法向分量，单位 nm。用 `axis_index` 指定从结合原子指向另一原子的向量，查看它与局部法向的 `axis_cosine`。若两端属于同一份显式连通的 `molecules` 键图，`axis_source=bonded_path` 沿键重建端到端方向，允许全长跨过半盒。单键的最短镜像必须唯一。缺少同分子键图时 `axis_source=minimum_image` 采用两端最短镜像，不能据此判断跨半盒长链的取向。并列最近位点列在 `tied_sites`，离散抽帧不能证明跳跃、停留时间或吸附稳定性。

LAMMPS 使用按 ID 排序的原子。其他格式的 `expected_ids` 对应拓扑序号或扩展 XYZ 的 `id`（缺省时取 `atom_id`）。两列若同时存在都会检查。文件未提供稳定 ID 时省略 `expected_ids`，同元素身份仍须核对原始映射。扩展 XYZ 的 ID 改序、丢失、重复或时钟冲突会阻断该副本，即使坏帧未被抽取。核对源文件后修复继承关系，禁止通过跳帧或重编号消除矛盾。独立副本可用 `isolate_failures=true` 检查 `failed_replicas`。

OpenMM DCD 需要原始拓扑和来自运行日志的真实首步、输出步距、时间步长与预期末步。以下三原子示例从第 22 步起，保存到第 32 步，共 6 帧。

```json mcp=md_analysis_interface case=openmm_dcd
{
  "paths": ["production.dcd"], "topology": "input.gro",
  "surface": [0], "carbon": [1], "nitrogen": [2],
  "edges_nm": [-0.9, 0, 0.9], "discard_ps": 0, "stride": 1, "block_frames": 2,
  "expected_last_step": 32,
  "native": {"engine": "openmm", "first_step": 22, "step_interval": 2,
             "dt": 0.001, "check_header": true}
}
```

若报告 `inconsistent OpenMM DCD header steps`，说明头内首步、输出步距、帧数和末步不自洽。检查追加时是否改过步距或起点，按原始日志把各段独立回收分析。单改请求中的 `first_step` 不能修复混合时钟。

OpenMM 8.6 的 [DCDReporter](https://github.com/openmm/openmm/blob/master/wrappers/python/openmm/app/dcdreporter.py) 用输出步距初始化文件首步，从检查点接续时须按实际日志声明 `first_step`。`check_header` 核对相邻帧的时间间隔。对带 `Created by OpenMM` 标记的原生周期 DCD，读取前按 [DCDFile](https://github.com/openmm/openmm/blob/master/wrappers/python/openmm/app/dcdfile.py) 的头部帧数核对文件长度。发现不完整帧、额外尾部或读取时文件仍在变化，待写入关闭后重新回收并核验。头部和内容同步少写整帧时，仍需用独立的 `expected_last_step` 发现短缺。DCD 不逐帧存积分步号，无法仅凭总帧数排除中途跳步。

闭合 TRR 每个记录都要含原子坐标和周期盒。仅含速度或力的记录可以与坐标帧等长。遇到 `invalid TRR coordinate record`，从原始输出另取完整的坐标轨迹，按真实保存步距重新核验。不要把速度重命名为坐标，或把跳过的记录计为有效帧。旧闭合 TRR 密度回执首次复用时会以 `trr_coordinates_unverified` 为原因重读一次。保留更新的 `resume_state` 以便后续增量读取。

```json mcp=md_analysis_interface case=joined
{
  "paths": ["run0.xtc", "run1.xtc"],
  "topology": "top.gro",
  "surface": [0],
  "carbon": [1],
  "nitrogen": [2],
  "edges_nm": [0, 0.5],
  "discard_ps": 0,
  "stride": 1,
  "block_frames": 2,
  "step_interval": 100,
  "expected_last_step": 500,
  "joint_blocks": true,
  "charge_profile": {"charges_e": [0, 1, -1], "source_ref": "signed three-site fixture"},
  "species": [
    {"name": "orientation probe", "sites": [1], "tips": [[0, 2]],
     "condition": {"neighbors": [2], "cutoff_nm": 0.3}}
  ],
  "hbonds": {"triples": [[1, 2, 0]], "max_da_nm": 0.3, "min_angle_deg": 0},
  "layer_rdf_edges_nm": [0, 0.35],
  "sampling_tick_ps": 1,
  "max_interval_ps": 1,
  "transport_fit_ps": [0, 2],
  "extract": [0, 5]
}
```

**区分连续存留与返回。** 全帧分析中，C、N 的 `continuous_survival` 从首个起点统计是否始终位于所给最外两条高度边界之间。给 `max_lag_frames` 时，`survival_all_origins` 用所有保留起点，`intermittent_all_origins` 只看对应终点是否仍在区间内（允许离开再返回）。`stride` 只稀疏这些起点与输出滞后；连续存留仍核对中间每个已记录的输入帧。用 `survival_sampling.maximum_observed_gap_ps` 检查时间分辨率，`origin_lags_ps` 读实际滞后。旧结果若 stride>1 且无 `survival_sampling`，需重读轨迹核对。都无法排除未采样时刻的短暂离开。

**只需存留时，流式读 XTC/TRR。** `detail="density"` 用 `residence_lag_frames`，不要填包含横向 MSD 的 `max_lag_frames`。输入须等间隔，跨段可有一致的重叠帧。按原配置和有序路径续传 `resume_state`；时间、滞后、C/N 分母和连续/间歇配对数见 `residence_lags`。所有保留帧（含未成块帧）都参与，返回到已观察的滞后为止；首起点序列也截在所选最大滞后。仅保存有限尾窗与计数，不按起点数推断独立性。最大 1024 滞后，滞后数 × C/N 位点总数 ≤ 500000，单次按站点和滞后估算的操作量 ≤ 1 亿；超限时减少位点、缩短滞后或按短段续读。

```json mcp=md_analysis_interface case=streamed_survival
{
  "detail":"density", "paths":["a-0.trr","a-1.trr"], "topology":"top.gro",
  "surface":[0], "carbon":[1], "nitrogen":[2], "edges_nm":[0,0.5],
  "discard_ps":0, "stride":3, "block_frames":5, "residence_lag_frames":9
}
```

需留存时给上例加 `project_root`、`execute=true`、`profile_report={"destination":"res1","label":"A"}`。在该次或后续 `saved_profiles` 请求中指定 `profile_residence_marker="C"` 或 `"N"`，可取回全起点曲线。新全帧 `max_lag_frames` 的档案也可对照，要求最外两条高度边界相同。查 `residence.csv` 的实测起点、持续配对与离开后返回配对；`residence-retained` 和 `residence-endpoint` 分别画持续和允许返回的比例，不把不同采样间隔的原生点拼成均值，也不与首起点曲线混算。相同轨迹的不同抽样不是独立重复。

**查某一层的 C–N 配对。** 按上例给 `layer_rdf_edges_nm`，全帧报告会保存每层配对计数、参照和 C 暴露量；有采样时钟时另存左端保持的实测时长积分。在原调用或后续 `saved_profiles` 中加 `profile_layer_cn_nm`（原始连续两个高度边界，如 `[0,0.5]`），再用 `profile_weighting="frame"` 或 `"elapsed"`。查 `conditions[].layer_CN`、`layer-cn.csv` 和 `layer-cn-*.plot.json`；图中 g(r) 在径向箱中心，配位数在上边界。只统计同一高度层中的 C→N（含分子内），不重新划层。lateral 用瞬时面积归一侧向环；slab 用各 C 被层面裁切的三维壳体积和该帧 N 数密度。二者不混算。空层留空，不将无中心记成零配位。各副本等权，缺支撑不对剩余副本求均值。高度箱左闭右开，最后一箱含上边界；不同径向网格按原生点显示，不插值。

增量调用保留首轮 `resume_state`。先用首段计算，再用有序的完整段列表和旧状态调用。新增数据按实际 ps 加权，跨段时用上一观测值积分到下一有效观测点。

```json mcp=md_analysis_interface case=joint_density
{
  "paths": ["run0.xtc", "run1.xtc"],
  "topology": "top.gro",
  "surface": [0],
  "carbon": [1],
  "nitrogen": [2],
  "edges_nm": [0, 0.5],
  "discard_ps": 0,
  "stride": 1,
  "block_frames": 2,
  "sampling_tick_ps": 1,
  "max_interval_ps": 1,
  "detail": "density",
  "extract": [0, 3],
  "charge_profile": {"charges_e": [0, 1, -1], "source_ref": "signed three-site fixture"},
  "charge_segment_page": {"offset": 0, "limit": 1},
  "joint_blocks": true,
  "stream_joint_residence": true,
  "shell": {"center": 0, "radius_nm": 0.3},
  "molecules": [
    {"atom_index": 1, "masses_da": [12]},
    {"atom_index": 2, "masses_da": [14]}
  ],
  "species": [
    {"name": "orientation probe", "sites": [1], "tips": [[0, 2]],
     "condition": {"neighbors": [2], "cutoff_nm": 0.3}}
  ],
  "hbonds": {"triples": [[1, 2, 0]], "max_da_nm": 0.3, "min_angle_deg": 0}
}
```

核对 `new_frames`、`duplicates_removed` 和 `joint_elapsed` 的浓度乘积、协方差与联合时间比例。已关闭的段插入、变更或移除时，先核对修订后的有序路径，再用 `rebuild_changed=true` 恢复未变化前缀最近的检查点，重算其后的段。增长段即使保留同名及 inode，已消费前缀发生变化也会拒绝普通续读。核实修订后用同一开关从前一段恢复，检查 `growing_prefix_changed`。保留各副本的 `resume_state`。查看 `recovery.segment_reads` 中的解码帧和前缀校验字节，以及 `invalidated_previous_time_ps` 和 `replayed_time_ps`。`previous_dependency_time_ps` 将旧结果的失效边界向前包含上一段的末帧，真实时长权重可能在此开始改变。分段索引只在整份回执中保存一份。索引扫描另有成本。检查点达到 2 MiB 预算后，缺失的检查点会退回更早的前缀。

密度分析可用 `replica_workers=2` 并行读取两个独立副本，默认 1，最多 4，回包按请求种子顺序。配合 `isolate_failures=true` 保留其他副本的结果。声明 `expected_last_step` 严格拒绝不完整的副本。用 `extract` 从已校验的分段索引按页回读原始周期坐标。`indexed_snapshots` 保留原文件、源帧号、步号、时间和晶胞，帧号按去重、丢弃和 stride 后的序列解释。增长段在位置索引达到预算后加大间距，继续覆盖后续追加的记录。通过 `recovery.open_frame_index` 查看保留数、名义间距及末段顺读长度。实际抽帧读取量见 `indexed_anchor_seeks` 和 `indexed_frames_decoded`。桥接和连续解包坐标使用完整分析。氢键网络的真实时长均值见 `hydrogen_network.elapsed`。

各副本的生产终点不同时，其他副本在 `replicas[].expected_last_step` 声明各自末步。失败副本可能在 `carried_prior_state_seeds` 中出现，其 `resume_state` 条目仅供修复输入后重试，仍须通过来源核验。仅以 `replicas` 中本次成功处理的记录解释结果。

`resume_response=delta` 的首次调用返回完整状态。续读时在原先保留的种子映射上删除 `resume_state_delta.removed_seeds`，再应用 `upsert`。使用 `resume_encoding=gzip_base64` 时先解包非空的 `upsert`。单副本暖读的 `resume_state_reused=true` 表示直接保留原状态。丢失基准或合并不确定时改用完整回包，必要时从有序原轨重建。

```json mcp=md_analysis_interface case=replica_state_delta
{
  "paths": ["run0.xtc", "run1.xtc"], "seed": 23,
  "replicas": [{"paths": ["run2.trr"], "seed": 34}],
  "topology": "top.gro", "surface": [0], "carbon": [1], "nitrogen": [2],
  "edges_nm": [0, 0.5], "discard_ps": 0, "stride": 1, "block_frames": 2,
  "step_interval": 100, "detail": "density", "resume_response": "delta"
}
```

不同副本可在 `replicas[].extract` 指定自己的局部帧索引，空列表表示跳过该副本抽帧。密度快照附带 `seed`、零基拓扑 `atom_indices` 和 `nm_to_angstrom`，`coordinate_mode=as_saved` 指原文件保存的坐标。连续构型交接仍用完整分析并带全套来源和采样证据。续读回执按种子绑定，交换副本回执会拒绝。

增长轨迹的短重启重叠可与可信前段最后八帧的坐标和晶胞摘要核对，声明步长时也核对源步号。从核对完的新段字节位置继续解码，`overlap_fingerprint_frames` 给出摘要核对的重复帧数。重叠超出该范围时回读旧轨迹并记录 `overlap_reread_frames`。时间、坐标、晶胞或已声明步号冲突时，核对来源后重新提交正确的有序路径。文件变更仍按路径身份和增长前缀校验。

增长段按 XDR 记录声明的长度判定是否写完，完整记录解码失败或结构损坏时报告文件内字节位置。复原数据后用原状态重试；只有确定尚未写满的末帧才留在 `pending_bytes`。重叠已经逐帧对照时，`overlap_headers_skipped` 记录用于定位后续数据的头部数。XTC/TRR 本身没有逐帧校验和，已验前缀后续仍使用 SHA-256。末段还没有首个完整帧时保留上次回执，待完整后再加入路径。

若读取期间拓扑或轨迹身份变化，先稳定文件再重试。共用拓扑变化会使整个副本请求缺证，需重新核对原子映射，并用确认后的拓扑重建状态。

**从力场读取静态电荷。** 已有 GROMACS 流程只保存全体系坐标时，使用 `chem_compute_project_collect`，保留原 `task_id`，加 `collect_arguments={"collect_charge_profile":true}`；直接使用引擎 collect 时在原 `pipeline` 中加 `collect_charge_profile=true`。无需重跑或速度 TRR，但须留存生产 processed TOP 和原始校验记录。核对 `charge_profile_exclusions`。已启用 `collect_current` 的流程无需再选此项。按 `seed` 取一条 `charge_profile_inputs`，补上 `project_root`、表面和分组、分箱及采样参数，交给 `md_analysis_interface`；不同副本勿交换 TOP，坐标不能代替电流观测。

其他中性全体系 XTC/TRR，传 `project_root`、以同序 GRO 作 `topology`，并将 `charge_profile` 中的 `charges_e` 和 `source_ref` **同时替换**为 `processed_top={"path":"processed.top","coordinate_sha256":"…","topology_sha256":"…","same_atom_order":true}`。用项目内不含 include 或条件指令的预处理 TOP；两处省略号换为 GRO 和 TOP 的真实摘要，必须对应本次实际传入的文件；`trr_current` 的末帧 GRO 摘要不能替代 `interface_inputs.topology` 的初始 GRO 摘要。可继续给 `electrode_atoms`。支持 `full` 和 `density`，要求 OpenMM 可解析、无炼金扰动。静态剖面可含虚拟位点，轨迹必须逐帧保存其真实位置，工具不重建；速度电流仍不接受虚拟位点。若 XDR 经筛选或重排，不要确认 `same_atom_order`。工具检查 GRO/TOP 原子和残基顺序，不能用无标签的轨迹证明身份。核对 `charge_profile.fixed_charge_source` 的来源与有序电荷摘要；这是指定力场的静态输入，不是动态原子电荷，不能搭配 `time_dependent`。

**读取 LAMMPS 逐帧电荷。** 使用上方原生 LAMMPS `detail="full"`，声明 `native.engine` 为 `lammps_real`（dt 为 fs）或 `lammps_metal`（dt 为 ps）。若每帧皆有标准 `q` 列，例如 `dump frames all custom 10 trace.lammpstrj id type x y z q`，可给 `charge_profile={"lammps_q":true,"electrode_atoms":[0]}`；电极可省略，索引为按 ID 排序后的零基位置。两种单位制的 q 均以 e 计。逐帧核对 ID、元素、时步、重叠帧的电荷，以及可用的 `ITEM: UNITS` 和 `TIME`；无标签时以原生单位制和时钟声明为准。缺列不补零。先查全段后做去重、裁剪和抽帧；最多 500 万个原子位置，保留电荷不超过 100 万个原子帧。核对 `charge_profile.lammps_q_source` 的实际起始步、抽帧后步距和有序电荷摘要，以及 `time_dependent_charge` 的净电荷范围。不可混用静态电荷、外部逐帧电荷或将结果直接用作固定电荷电流。

**存档电荷剖面。** 初次运行带 `charge_profile` 和 `profile_report`，之后以 `saved_profiles` 读取归档，不再传电荷数组、TOP 或轨迹。看 `charge.csv`、`charge-density` 和 `charge-cumulative` 图稿。每个副本单列，带符号电荷密度按瞬时面积、层宽归一，绘于层中心（e/nm³）；累计面电荷从首条箱边取零，绘于实际箱边（e/nm²），不同积分起点分图，不是电势。用 `profile_edges_nm` 合并整箱时按宽度积分，仅保留原边界处可复用的累计误差，不用单箱误差猜测协方差。电荷均值包含未满块的帧；有未满块或按时长加权时不标电荷块标准误。核对 `runs[].charge_profile` 的电荷来源、中性、范围外电荷与电极选择。

电荷分页用 `charge_segment_page` 指定零基 `offset` 和 1–32 的 `limit`。同一组路径及状态可以直接用返回的 `next_offset` 取下页。每段按去重后选帧等权，累计面电荷仍从第一个空间箱边界积分。缺少相邻检查点时该段标为 `checkpoint_unavailable`。全轨真实时长加权量继续由 `charge_profile.elapsed` 给出。

要比较不同时窗，在同一密度请求和旧状态上加 `elapsed_window_ps=[3,5]`。两端须位于该副本实际观测区间，时间单位为 ps。返回 `elapsed_window` 中的 C/N 均值、已启用的联合矩和电荷。区间内按前一完整观测积分，区间端点跨越的采样间隔按实际重叠时长裁切。已有检查点间的积分直接相减，交界重读量见 `decoded_frames` 和 `replayed_segments`。需要重算的重叠边界仍按原轨迹验证。桥接使用完整分析的原始逐块输出。

多区间用 `elapsed_windows_ps=[[3.3,4.9],[3,5]]`，一次最多 16 个。短窗可按段分别定位，包括延伸到下一段开头的边界窗口。同段相隔较远的短窗分别定位，接近或重叠的窗口共享读取。较宽窗口继续利用检查点，`elapsed_windows.windows` 按请求顺序返回。多个副本比较同一时窗时，先从 `common_observed_time_range_ps` 取交集，随后显式提交选定区间。没有正长度交集时该字段留空。超出任一副本观测范围的区间会报错。

已封闭段的时窗回读按原生连续批读取，`native_batch_reads` 是批次数。若所有端点同处一个足够长的段且离段首较远，封闭段直接对时间记录做二分定位，开放段在已核对字节水位内利用稀疏位置二分定位，再从相邻观测开始积分。`time_search_reads` 和后续读取的帧都计入 `decoded_frames`。文件格式索引的字节扫描有额外成本，跨段查询继续利用边界检查点。`extract` 可重复指定相同帧号，同一页内只读取一次，回包仍保留请求的顺序和重复项。

已经保留状态并只需要回查结果时，`chem_compute_call_tool` 可用 `fields=["elapsed_windows.windows","elapsed_windows.decoded_frames"]` 缩小回包。检查 `selection.missing`，续读仍应使用上次完整保存的 `resume_state`。

跨会话传递密度续读状态时，可为 `joint_density` 加 `resume_encoding="gzip_base64"`，保留完整 `resume_state` 对象，包括 SHA-256 和压缩内容。新进程直接回传该对象，已验证的观察量和源身份按原规则复用。解包上限为 32 MiB，损坏时恢复上次回执或省略状态从有序原轨迹重建。需要继续传输压缩结果时，每次明确指定该选项。

需要同一时间窗内的 C/N 径向配位时，首轮加 `elapsed_rdf=true` 和 `rdf_edges_nm=[0,0.15,0.35]`。按帧间实际时长积分配对数和瞬时逆体积。配位用选定 C 的暴露时间归一，RDF 用整个周期盒的理想配对数归一。区间回包的 `atom_indices` 标记对应物种。此量采用三维最短镜像，分层薄片分析仍使用 `layer_rdf_edges_nm`。[MDAnalysis InterRDF](https://docs.mdanalysis.org/stable/documentation_pages/analysis/rdf.html)

首轮分析即声明 `residence_events={"kind":"hydrogen","index":0}`、`joint` 或 `shell`，随后可加 `residence_event_page={"offset":0,"limit":64}` 读取记录。更换记录对象时从原文件重建状态。结果保留观测起止 ps、首帧和末帧删失，以及 `next_offset`。事件最多记录 4096 个，超出部分的数量写在 `omitted_closed_events`，占有时间和生存曲线仍统计全部事件。不同副本和不同时间网格分别分页。

定位条件位点的转变可用 `residence_events={"kind":"species","index":0,"site_index":0}`，分别索引 `species` 和该物种的 `sites`。只要层、配位数或是否有氢键发生变化，就结束旧状态的驻留。分页记录给出发生变化前的状态。

**无需构造界面的氢键统计。** 只有水或溶液的 XTC/TRR，也可直接选 `detail="hydrogen"`。下例用两个三点水分子，按拓扑确认零基的供体 D、氢 H、受体 A 三元组和采样格后再替换为实际体系。网络只计所列三元组的无向供受体边；两条氢键共享同一对供受体时只计一条边。

```json mcp=md_analysis_interface case=bulk_hydrogen
{
  "detail":"hydrogen","topology":"water.gro","paths":["first.trr","second.trr"],
  "discard_ps":0,"stride":1,"sampling_tick_ps":0.25,"max_interval_ps":0.5,
  "hbonds":{"triples":[[0,1,3],[0,2,3]],"max_dh_nm":0.12,
            "max_da_nm":0.32,"min_angle_deg":150,"dynamics_max_lag_frames":3},
  "residence_events":{"kind":"hydrogen","index":0},
  "residence_event_page":{"offset":0,"limit":1},
  "residence_horizon_ps":0.5
}
```

**取同一对水的氢键变化前后帧。** 在同一条已核时间轴上，用 `residence_events.index` 选 `hbonds.triples` 中的零基序号（不是轨迹段号或原子号）。读 `residence_event_page.events`：左删失表示起点已占据，右删失的末帧不是退出；仅对已结束的占据段，`observed_end_ps` 是首次观测到不满足判据的时刻。取它和上一实际保存帧，核对源段、时间、步号，不跨缺口推定变化时刻。按下文双帧水壳流程传相同几何判据，固定中心和 `shell.nearest_water.fixed_oxygen_id`，核对 `hydrogen_network.triples[].present` 和两份候选的整水粒子号。跨过距离或角度阈值不等于更换受体；比较单点要固定电子态、方法与基组，孤立二聚体不含其余溶剂环境。

**消失后有没有再形成？** `hydrogen_residence[].residence_survival.exits_observed` 只计观测到进入后又退出的事件。首段左删失，即使看见它退出，该计数也可能是 0；完整驻留均值为 `null` 不是寿命为零。核对同一三元组的全部事件页，确认无遗漏。若出现下一段，将前段的 `observed_end_ps` 和下一段的 `observed_start_ps` 原值直接传给同一采样窗口的 `extract_times_ps`，不要用步长浮点乘法重建时钟。两时刻相差的是首次观测缺失到再次观测满足的间隔，不是精确断开时长。若到窗口末仍未见重现，只报已保存的缺失点及其时间跨度，不能推断帧间状态或何时恢复。

按保存帧统计 `hydrogen_network.mean_edges`；按相邻帧之间的真实时间、左端保持统计 `hydrogen_network.elapsed` 和 `hydrogen_residence[].time_occupancy`。续接和分页保留 `resume_state`，可改变事件页和共有随访时长，不要把首帧已有或末帧未退出的事件当作完整驻留。多副本只有实际滞后格一致时才在 `hydrogen_dynamics` 汇总逐点相关；不同采样格保留各自曲线。是否统计了完整氢键网络以及不同副本是否独立须另行确认。

**DCD、LAMMPS 和 AIMD/MLMD。** 也可在上例删除 `sampling_tick_ps`、`max_interval_ps`，更换输入为 `paths=["clock.dcd"]` 与 `native={"engine":"openmm","dt":0.0125,"first_step":0,"step_interval":20,"check_header":true}`，保留匹配的拓扑。此例 20 步 × 0.0125 ps，滞后每格 0.25 ps。LAMMPS real 的 `dt` 是 fs，metal 是 ps；三元组按排序后的拓扑零基索引填写，输出同步给出对应的 `lammps_ids`。XDATCAR 或带标签的 MLMD extxyz 用 `aimd` 代替 `native`，按 `frame_interval_fs` 声明保存帧间隔。不把未标记的时钟视为实测。以上均按声明的等距保存帧计算，`stride=1`，截取前最多 500 万原子位置，截取后至少两帧，三元组数 × 帧数 × 最大滞后格数（未要求时为 1）不超过一亿。不支持续算回执，重复比较改用存档。

**存档和对照。** 在上例增加 `project_root`、`execute=true`、`profile_report={"destination":"water-a","label":"A"}`，以及零基的 `profile_hydrogen_triple=[0,1,3]`（测了多组三元组时选一组，或使用下方 D–H 汇总）。`hydrogen.csv` 按副本列出占据时间、首尾截尾和完整驻留均值及其采样分辨率边界。请求了滞后统计时，`hydrogen-lags.csv` 保留每个物理滞后的占据原点数，图中只画分母非零的观测。连续存活要求沿途所有已存观测都成键，间歇相关允许断开后再次成键。

`profile-0.json` 保留所有三元组的统计，不含轨迹和续算状态。用 `saved_profiles` 及相应 `profile_sha256` 重新选三元组或叠加条件，无须再读轨迹。重画时用新目录，不再传轨迹参数或报告标签。自行核对跨条件的原子编号、几何阈值及采样分辨率，不能把重叠的滞后原点当独立重复。

新氢键档案还为各三元组保存已观察到进入的完成时长频表和右删失随访时间。给 `saved_profiles` 加同一个 `residence_horizon_ps`（例如 0.625）及 `profile_hydrogen_triple`，即可在不重读轨迹时按新时限重算 Kaplan–Meier 存留比例与限制平均驻留时间，查看 `runs[].hydrogen_residence.residence_at_horizon` 或 `hydrogen.csv`。初始就在场的左删失段不计；尾段若观察到进入但尚未离开，按末次观测右删失。超出该副本实际随访范围时返回 `insufficient_follow_up` 而非外推。与下方按所有占据起点计算的滞后相关不同，不跨受体合并，也不假设各段独立。

**同一 D–H 的原配对保留率。** 若同时测了 `[[0,1,3],[0,1,6]]` 等多组受体且有滞后统计，可用 `profile_hydrogen_pair=[0,1]` 替换 `profile_hydrogen_triple`，也可直接重开上述存档。对每条轨迹和每个实际滞后，先合计有实测终点的 D–H–A 占据起点数，再分别计算原受体连续保持或在终点仍成键（可中途断开）的比例。一次观测同时有两个受体，按两组原配对计数。即使始终有氢键，换了受体也不算保留。结果不是任一受体成键的概率或交换速率，不推测缺帧中的过程。

核对 `conditions[].runs[].measured_acceptors` 和 `same_acceptor`。`hydrogen.csv` 保留逐受体驻留，`hydrogen-same-acceptor-lags.csv` 列出占据起点分母、两个分子与比值。分母为零时比值留空、图中省略。不同条件或副本不合并。

氢键的周期像以 H 为中心，先各取最近的 D、A，再用这同一个三角形判定 D–H–A 夹角与全部距离阈值；不会把 D–A 单独再折回其他周期像。与 AIMD 接触事件一致，经典 MD 的距离用 nm。带 `max_da_nm` 的旧密度回执首次续接会核验源文件并重算（`hydrogen_images_changed`），因为网络、驻留和条件分组都可能受影响。

密度模式的 `hbonds.dynamics_max_lag_frames` 按声明的时间刻度累计连续存活及间歇相关，结果见各三元组的 `lag_correlations`。每对端点仅在后端点首次读到时计入，跨检查点保留有限时间尾巴。缺失采样刻度不插值，滞后无占据原点时留空。连续性仅针对中间已保存的观测。声明主副本的时间格后，其他副本可在 `replicas[].time_grid` 单独声明 `sampling_tick_ps` 和 `max_interval_ps`。不同副本分别保留物理滞后轴。

按研究定义从 `max_da_nm` 或 `max_ha_nm` 至少选一个，两个同传时取交集。可加 `max_dh_nm` 核对指定供氢对。距离限值和以 H 为顶点的最小夹角均包含边界。比较寿命时保留 `hydrogen_network.geometry` 和解析用的供体、氢、受体三元组。改变截断条件后从原轨迹重建对应状态。D–A 定义用显式三元组与 MDAnalysis 的几何量对照。[MDAnalysis HydrogenBondAnalysis](https://docs.mdanalysis.org/stable/documentation_pages/analysis/hydrogenbonds.html)

```json mcp=md_analysis_interface case=hydrogen_acceptor
{
  "paths": ["bond0.xtc", "bond1.trr"],
  "topology": "top.gro",
  "surface": [0],
  "carbon": [1],
  "nitrogen": [2],
  "edges_nm": [-0.5, 0.5],
  "discard_ps": 0,
  "stride": 1,
  "block_frames": 2,
  "detail": "density",
  "sampling_tick_ps": 1,
  "max_interval_ps": 2,
  "hbonds": {
    "triples": [[0, 1, 2]],
    "max_ha_nm": 0.15,
    "max_dh_nm": 0.12,
    "min_angle_deg": 150,
    "dynamics_max_lag_frames": 4
  }
}
```

**生产还没跑完，能先查两个窗口吗？** 原 OpenMM 无偏单种子任务用原参数、`execute=true,max_segments=0`，不导出。若已有父链核实的完整生产段且可换算温度，回执仍为 partial。将 `progress_thermo_inputs` 原样传给 `md_analysis_energy_table`，仅可选加 `thermo_window_ps=[起点,终点]`（绝对 ps，含两端，都必须是已保存的时刻）。只读、无插值、不导出；不与 `production_start_ps` 混用。查 `production_complete=false`、`progress_end_step` 和 `target_end_step`；`replicas[0].selected_segments` 仅包含选中记录，但会校验整段前缀。若有 `progress_msd_inputs`，可用同源 `extract_times_ps` 取对应时刻的局部结构；只取两个端点不代表窗内全部帧。每窗核对下段的来源和步距，比较等长同采样窗口。查看 `replicas[0].equilibration` 的预热终点，不要将其当作平衡证明。同一次恒温任务中实测均值不同不代表换温；先找另一目标温度的同模型记录和独立重复，不擅自改协议续跑。

**不同温度能放一起比较吗？** 对每个 OpenMM 运行，从同一份完成回执取 `thermo_inputs` 和各种子的 `interface_inputs`（保留绑定，加相同 RDF 选区和半径）。无需手填摘要。先按下段核对每个条件内部的来源和时钟，再比实际温度、生产系综、密度、模型和采样窗。遇到 `md_openmm_thermo_digest_mismatch` 找回指定段原热表；生产记录或清单冲突时恢复同一父链和完整回执；`md_trajectory_binding_mismatch` 按种子和原顺序核对 TRR。不要改摘要或移除绑定。单独的 XVG 即使温度、步长与另一条轨迹一致，也不能代替同源凭据。

**能当室温平衡轨迹吗？** OpenMM 的生产段标签不证明平衡。将归档的 `thermo_inputs` 传 `md_analysis_energy_table`，看每个种子的 `target_temperature_k` 与 `means.temperature_k`、`observed_temperature_range_k`、分段均值和 `sampling_diagnostics`。旧的 `profile_id` 是统计方法名；来源看 `source_engine`。与下面的 RDF 对照前，核对种子和 `selected_segments` 每个 `segment_index` 的 `recorded_trr_sha256` 是否对应 `openmm_binding.segments_sha256` 的同一项且绑定已验证（热力学入口仅读清单和 TSV，不核验 TRR 字节）。核对 `step_range`、`time_range_ps`、`saved_interval_steps` 和行数与 `rdf_sampling` 的选中步、时间、步距和 `frames`。筛掉前段时用相同绝对起点 `production_start_ps` 与 `discard_ps`，保留 stride=1。若实测偏离目标或统计不足，仍可描述这些帧中的几何和半径敏感性，不能据此报告室温平衡结构。

**水合层半径怎么选？** 先用 `md_analysis_interface` 的 `detail="rdf"`，以离子作 `rdf_sites.reference`、各水的氧作 `neighbors`，给 `rdf_edges_nm`，先不传截断和交换开关。读每条轨迹的 `rdf.first_minimum`。按帧等权、未经平滑的 g(r) 中，`peak_range_nm` 是首个内部局部峰所在分箱范围；`range_nm` 是随后第一次下降转上升的谷底分箱范围，平坦谷取整个区间，不插值。范围是分箱分辨率，不是置信区间。`no_interior_peak` 或 `no_post_peak_rise` 不能定位谷底；`empty_trough` 是空分箱，`binned_trough` 也仅表示观测到局部谷。看 `pair_count`、`coordination_at_edges`，改变分箱宽度并对不同时间段和独立副本复核，不把噪声或空隙自动当作第一层边界。

若返回 `md_rdf_radius_exceeds_cell`，核对 `requested_radius_nm` 与 `checked_batch_max_radius_nm`（nm）。后者只限触发错误的已读批次；变盒或斜盒应取全部选帧最小垂直盒高的一半作为共同上限，不是第一壳半径。工具不自动裁剪分箱。

若需检查敏感性，分别把 `range_nm` 的两个边界原值传给下述 `coordination_cutoff_nm`，保持原分箱、时钟、选区不变，改截断时勿沿用旧分析状态。核对 `requested_cutoff_nm` 与完整驻留数、删失及驻留界限。谷底不清楚仍可按另有依据的指定半径做条件分析，但不能声称已确定第一层寿命。参见[配位数的离散积分](decisions.md)。

**相同配位数是否意味着邻居不变？** 对下例的单个参考离子，给 `rdf_sites` 增加 `"coordination_cutoff_nm":0.25, "neighbor_exchange":true`（半径须等于实际的正值 RDF 边界），`stride=1`，`sampling_tick_ps` 与 `max_interval_ps` 均填实际保存间隔，建议同时给 `step_interval`。直接沿用带 `gromacs_binding` 或 `openmm_binding` 的 `interface_inputs` 时，保留 `step_clock`、`step_interval`、`expected_last_step` 和全部来源信息，可同时省略这两个 ps 字段；工具按积分步长与保存步距计算，并核对文件、步号和时间。不要以帧间最大允许缺口代替保存步距。上述时钟适用于 XTC/TRR；LAMMPS dump 改用 `native` 的实际步距、单位和步号，不额外传采样间隔。每帧按稳定 ID 排序并核对，`first_turnover` 同时给零基拓扑序号、示例原始 ID 及前后积分步。按持久原子索引判断进出；若要追踪水，每个水只选一个 O，而不是三个原子。内边界严格小于，只有最终边界含等号。核对各副本 `rdf.neighbor_exchange` 或报告 `neighbor-exchange.csv`：`turnover_intervals` 是同时有进入和离开的观测间隔，`first_turnover` 给前后保留帧号、时间和示例原子。首末截断的驻留不计作完整事件；采样间隔内的反复进出不可分辨，不能以此认定连续交换机理或把驻留当独立样本。

**邻居最后一次离开前后是什么结构？** 用上面的单条 XTC/TRR 配位请求读 `rdf.neighbor_exchange.last_exit`。这是所选窗口内最后一次观测到离开的相邻保存帧，不要求同一间隔有人进入。核对 `before_ps/after_ps` 和 `leaving_atoms`（零基拓扑序号，按邻居表顺序最多 128 个，另看 `omitted`），不是每个邻居各自的末次事件。若 `exits=0` 则没有可提取的离开帧；旧报告有离开次数却缺时刻时，用原始轨迹和原请求重读，可带旧 `resume_file`，不能用首次离开或最后两帧代替。

保持 `detail=rdf`、`neighbor_exchange=true`、拓扑、按序全部片段（含事件后的分支）、时钟、窗口、选区与截断不变；将 `rdf.last_exit_frames` **整对**原样传入 `extract_turnover`，不同时传 `extract`。核对 `indexed_snapshots` 的原片段、帧号、步数和盒。要写出文件，用新目标 `profile_report`、`export_snapshots=true`、可靠的 `snapshot_elements` 映射、`project_root` 和 `execute=true`。导出的是保留全体原子、盒和拓扑序号的周期 extxyz（Å），不是截断簇；用最小镜像量距离并换回 nm，离开者在后帧也保留。沿用分支不可只看相同的事件片段。区间内路径和化学反应未知。

**离开前后比较固定的完整水簇，不换成另一颗最近水。** 保持上面的 RDF 双帧 `extract_turnover` 请求，可复用 `resume_state` 或 `resume_file`；不用换成 MSD，也不用给扩散分块参数。加全体系的 `molecules` 或 `molecule_blocks`、可靠的元素来源（如显式 `topology_symbols`），以及 `shell.center`、`shell.radius_nm` 和 `shell.water_cluster.oxygen_ids`。若目标是离开的水，先核对 RDF 标记确为各水氧，再从 `last_exit.leaving_atoms` 选全局氧 ID，不含中心分子。两帧沿同一键图拼回各分子，按中心到最近原子的最小镜像平移整水。取簇半径是另一个显式参数，须覆盖两帧目标分子且不超半盒高；不能据此改动原 RDF 配位半径。

查 `rdf.last_exit_cluster`：`incomplete_selection` 时逐帧看 `indexed_snapshots[].shell.water_cluster.unmatched` 或 `missing`；`particle_mismatch` 不能作固定组比较。只有 `same_particles` 且 `both_handoffs=true` 才有两份同 ID 候选。给定孤立簇的 `charge`、`spin`（2S）和明示窗口起点 `equilibrated_after_ps` 后，将各帧 `water_cluster.handoff` 原样交给 `chem_compute_campaign_plan_followups` 的 `md_interface` 任务预览。核对来源、步数、时间和全部 O/H 粒子序号：盒内 `xyz_nm` 为原坐标，候选是整分子局部坐标（nm、非周期），PySCF 片段已转 Å。预览不代表已平衡或已有能量。

**首帧那几颗水还在吗，离开过又回来了吗？** 取一个离子作参考，每颗水只用一个已确认的氧作标记。给定半径不是最近排名，也不自动代表第一水合层。读 `rdf.neighbor_exchange.initial_neighbors`：按邻居列表顺序显示首个保留帧内至多 128 个标记（看 `count`、`omitted`），不是截取最近 128 颗。按 `members[].atom_index` 核对零基拓扑位置。首段左删失；`present_at_end=true` 仅表示最后一段右删失。看 `exits`、`returns` 和 `first_exit`、`first_return` 的前后帧与 ps 区间：即使首尾同在也可能多次离开。未观察到离开只覆盖 `start_ps` 至 `end_ps` 的保存时刻，不证明连续驻留或寿命。无首帧邻居时 `count=0`；旧续读状态缺此项或为 null 时，从原始轨迹重新分析，不用重跑模拟。

**固定空间薄层的进出与结构。** 单副本 XTC/TRR 的 `md_analysis_interface`，保留 `detail=msd`、时钟、拓扑和原分子图，可带 `resume_state`；用 `slab_exchange={"axis":"z","bounds_nm":[0.60,0.63],"basis":"molecule_marker","atom_indices":[0,3]}` 替换 `extract`，例中两颗水各用一个已核实的氧。按单原子改用 `basis=atom` 并列出粒子；按质心改用 `basis=molecular_com`、去掉 atom_indices，先按键还原分子再用给定质量。仅正交轴对齐盒，坐标折回各帧原胞，固定 nm 左闭右开区间，不随表面移动。多段需已绑定连续来源；无绑定分段查。索引读取 discard 和 stride 后全部保留帧（含尾部不足一块的帧，总计不超过 50,000 个原子位置），不会把扫描的坐标全部返回。

查看 `slab_exchange.initial/final` 和 `changes[].entered/left` 中的全局粒子 ID 组。前 100 个发生变化的相邻观测区间附带 `turnover_frames`，检查 omitted_intervals；把选中一对原样传给同一工具的 `extract_turnover`（去掉 slab_exchange），按 particle_ids 在 indexed_snapshots[].whole_molecules 取完整结构。首尾截断，跨帧或抽稀漏掉的再进出未知；相同端点不证明连续停留。仅报告观测时间夹区，不推断精确跃迁时刻、驻留寿命或收敛性。

**导出进出薄层的完整水结构。** 沿用上一步的分子图与原轨迹，取 `changes[i].turnover_frames` 作为 `extract_turnover`，把该事件 `entered` 或 `left` 的一组完整、有序全局 ID 原样填入 `profile_report.snapshot_molecule_ids`（例如 `[0,1,2]`，不要只填氧）。入口仍是 `md_analysis_interface`，`project_root` 下用相对文件路径，`execute=true`，`profile_report` 填新 destination、label、`export_snapshots=true` 和按已核拓扑逐项明确的 `snapshot_elements`。一次导出一个已声明的分子，保留所选的一帧或前后两帧。保留分子薄层事件的 `turnover_frames[].slab_event` 原始字段。导出时核对 ID 组属于 entered 或 left，再用所选端点的实际坐标核对代表原子或质心是否在层内。核验两端用原时间顺序；只取一个端点时 checked_endpoints=1，不代表独立复核了另一帧。若有意另选未进出的完整分子作对照，显式设 `profile_report.snapshot_molecule_role="reference"`。清单和分子文件的 selection_role 会标为 reference 而非 entered/left；旧版、原子事件或 RDF 帧没有分子薄层事件信息时标为 explicit_group_unverified_event，不据此推断进出。

`manifest.json` 的 `conditions[].snapshot_index[].isolated_molecule` 指向非周期 `*-molecule.extxyz`（Å），保留选中分子图与质量；文件内按 topology_index、源段和帧、步号、ps、轨迹及拓扑散列回查。按键还原单帧分子，不是连续轨迹，不含溶液环境、净电荷或自旋。另存的周期快照及可选静态几何仍是整盒原坐标，不要按未还原的跨盒坐标算键长。无需执行量化或动力学。

**把换水前后帧交给量化。** XTC/TRR 首次发生同时进出时，把单个副本的 `rdf.turnover_frames`（依次为前、后；也可只取其中一项，保留数组）原样传给 `detail=msd` 的 `extract_turnover`，替代整数 `extract`。保留相同文件、拓扑、seed、时钟和绑定，配合 `molecules` 和 `shell.nearest_water`。按去重后的 joined_frame 回查，并核对来源片段、局部帧、时间和文件散列；若被窗口或 stride 排除，恢复原 discard_ps 和 stride=1，不改用邻帧。整数 `extract` 始终表示当前窗口采样后的索引，可重复，不会沿用旧窗口的时刻。核对事件示例氧与候选水的 particle_ids；最近原子选中的水未必是发生交换的水。

**体相 RDF 与配位数。** 对等间隔 XTC/TRR，直接给 `md_analysis_interface` 两个零基原子组、从零起的半径边界（nm），不用准备表面和分层。下例是 1 个示意离子和 3 个水氧位点，实际索引由拓扑确定。

```json mcp=md_analysis_interface case=bulk_rdf
{
  "detail":"rdf","topology":"sites.gro","paths":["first.trr","second.trr"],
  "discard_ps":0,"stride":1,
  "rdf_sites":{"reference":[0],"neighbors":[1,2,3]},
  "rdf_edges_nm":[0,0.25,0.5,0.75],
  "sampling_tick_ps":0.25,"max_interval_ps":0.75
}
```

两组应互不重叠，或完全相同（例如两组都选水氧）。相同组排除自身，其余按有向对计数，N 个原子每帧有 N(N−1) 对；异组为两原子数乘积。不排除成键对。`rdf.g_r` 是各壳实测计数除以全胞均匀参考的期望计数：可用有向对数乘球壳体积再乘逐帧逆体积之和，不用平均体积倒数。最大半径不能超过任意所选帧最小胞高的一半。累计 `coordination` 是每个参考原子的邻居数，内边界含、外边界不含，唯最后一箱含末端。液滴或界面等空间不均匀体系不宜照搬这一均匀参考。显式采样时钟和最大间隔允许非均匀存帧（stride=1）；另看 `rdf.elapsed` 用左端帧代表相邻保存时间区间的统计，区别于逐帧等权。可沿用多副本与重启回执，不把原子对数当独立重复数。

**同一批轨迹的局域结构和运动能否对照？** 若仍有原始 XTC/TRR，沿用已核对的路径、拓扑、种子、副本、绑定和时钟，保留原 `discard_ps`、`stride`，把 MSD 专用选项换成上例的 RDF 位点与边界，不复用 MSD 的 `resume_state`。有步时钟且保存间隔经核对均匀时，逐种子对照 `rdf_sampling.selected_time_range_ps`、`selected_interval_ps` 与 `msd_sampling`（另核 `complete_block_time_range_ps`）；抽帧后末帧未必是末步。核对采样几何摘要、原子选择与分子质心定义。RDF 条件间 `shared_source_with` 标出共用的已核对轨迹段；不同筛帧不能当独立重复，未标出也不证明独立。旧简档可能缺少时窗或来源，单靠 MSD 曲线不能还原径向分布或邻居停留。

**曲线相同而配位数不同？** 比较多份 RDF 时先看 `matches_reference_selection`：与首条件逐方向对照原子索引集合和拓扑标签计数，忽略排列；图例 `[different sites]` 不代表结构发生变化。例如同一水轨迹的 O→H 和 H→O，g(r) 可相同，但配位数分别按 O 和 H 的个数归一，且包含分子内近邻。查 `rdf.csv` 和 `coordination-population.csv` 的 `reference_atoms`、`eligible_neighbors_per_reference`（同组扣除自身），再查各副本 `runs[].eligible_neighbor_density_nm3`，即每个中心的可配对原子数乘按当前权重平均的逆体积（nm⁻³），不是体系质量密度。即使选择一致，也要分别核对壳层边界、时窗、来源、实测温度和密度；不能仅凭图例或误差条推断两段独立或差异显著。

要在原轨迹离线后比较几批溶剂的结构演变，先按上文用 `detail="rdf"` 和 `profile_report.save_resume_state=true` 留下原报告。调用 `md_analysis_interface` 时只给 `project_root`、`saved_profiles`（此时每项 `label` 自取，`path` 是原报告 **manifest.json**，`sha256` 用 `profile_report.manifest_sha256`；保留同目录的 `profile-0.json` 与 `resume-state.json`），以及如 `"profile_rdf_progress_nm":[0.25,0.5]` 的两个实测壳层边界。读各条件 `rdf_progress.runs[].points` 的段末时间（ps）、累计值 `cumulative`、相邻检查点的新增观测 `increment`。g(r) 以给定壳层计数和逐帧逆体积求比，配位数从零累积至所给外边界，两个量都不是段末瞬时值。默认按保留帧计；`profile_weighting="elapsed"` 用时间积分差，跨段区间由前段末帧左持到后段首帧，末帧不外推。缺检查点不补点、不跨缺口算单段增量。最多 16 个副本、4096 个段末。另给 `execute=true` 和 `"profile_report":{"destination":"progress"}` 保存 `rdf-progress.csv` 和两张累计散点图；`response_detail="compact"` 可缩短返回。各前缀相互重叠，非独立重复；平台不能证明收敛。

**升温后冷却，是恢复还是仍有局部变化？** 用同一原子顺序和周期取像比较相对起点的拟合 RMSD，同时查同一选区、半径的配位增量和原邻居是否返回。按实际温度和时钟核对每段，不以累计值代替冷却段。分支对照中，`rdf_progress.runs[].shared_geometry_prefixes` 及 CSV 同名列按整条轨迹列出与其他条件或种子匹配的最长可核查前缀（至少两个保留帧，逐帧坐标与盒按序相同）。只比共同留档的检查点，单帧共同起点不提示。另查 `shared_source_with` 和原始时钟；几何相同不证明温度、来源相同，未命中也不证明独立。观察末端未恢复不等于不可逆，更不能从几何判定化学分解。

溶剂位点很多时，`rdf_sites.reference` 和 `neighbors` 可分别用索引数组或精确标签。例如 `"rdf_sites":{"reference":[0],"neighbors":{"residue_name":"HOH","atom_name":"O","expected_count":200}}`，不把配体同名氧算入水氧。至少给 `atom_name` 或 `element`，可加 `residue_name`；以解析后的拓扑名为准，区分大小写且所有字段同时匹配。AIMD/MLMD 只支持按元素（如 `{"element":"O"}`），无法从元素判断是否属于水分子。建议先给预期数 `expected_count`，零匹配或数量不符会拒绝。核对 `rdf.site_summary` 和 `rdf.resolved_groups`。标签匹配组超过 128 个位点时默认仅回传计数、前 8 个零基索引与完整索引 SHA-256（小端 int64）；`response_detail="full"` 或保存的 `profile-0.json` 保留全部解析索引。只缩短回复，不对 RDF 抽点。

若要区分“每个中心恰好 1 个邻居”和“一半 0、一半 2”，在 `rdf_sites` 内加 `"coordination_cutoff_nm":0.5`。明确选择 `rdf_edges_nm` 已列出的正上边界，不自动推断第一壳层。读 `rdf.coordination_population.states`：`neighbors` 是邻居**原子**数（按分子计时需每分子只选一个代表位点），`site_frames` 和 `probability` 按参考原子×保留帧等权，包含实际观测到的零邻居状态；如有显式时间权重，另看 `site_ps` 和 `elapsed_probability`。最后一帧不外推。`first_reference` 是首次例子的零基拓扑索引；把去重后的 `first_frame` 列表给同一选择条件的 `extract`。XTC/TRR 可同时传原 `resume_state`，按 `indexed_snapshots` 核对段号、源帧、时间、坐标及晶胞。首次例子仅便于复核，不能据其判断驻留时间或独立性。

已有原生周期轨迹也可用同一 `detail="rdf"` 和报告。将上例的 `paths` 换成实际文件，去掉 `sampling_tick_ps`、`max_interval_ps`，改用下列一种等间隔时钟。计数、半径（nm）、绝对起始时间 `discard_ps`（ps）和零基索引约定不变。原生读取在裁帧前每个副本最多 500 万个原子位置（帧数乘原子数），只做逐帧等权，不支持分块续读、时间加权或并行读副本。

- OpenMM 单个周期 DCD 或 LAMMPS dump 保留对应拓扑。例如 `"native":{"engine":"openmm","dt":0.002,"step_interval":100,"first_step":100,"check_header":true}`。这里 `dt` 是积分步长，OpenMM、`lammps_metal` 用 ps，`lammps_real` 用 fs。LAMMPS 的索引按原子 ID 升序对应拓扑，核对 `rdf.lammps_ids`，不是文件行号。
- 单个 XDATCAR、周期 extxyz 或同源连续带标签的 MLMD 分段 extxyz 自带元素序，省略 `topology`，例如 `"aimd":{"frame_interval_fs":250,"step_interval":20,"first_step":0,"first_time_ps":0}`。这里填保存帧间隔（fs），不是积分步长。坐标和胞从 Å 转至 nm。可用 `extract`（裁剪、抽帧后的零基序号）和报告中的 `export_snapshots:true` 导出带来源索引的 extxyz（Å）。MLMD 的时钟和标签核验不代表已验证检查点链。

要保留可复查的结果，在上例加 `project_root`、`"execute":true` 和 `"profile_report":{"destination":"rdf-review","label":"Hydration"}`。输出含 `rdf.csv`、原生计数与暴露量 `profile-0.json`、g(r) 和配位数两张图。若记录了指定边界的配位分布，另存 `coordination-population.csv`、离散柱图 PNG 和可编辑图；不同半径或边界包含规则分图，不从平均配位反推分布。重开改权重时，按原始位点帧数或位点时间重新归一，每个副本先单独计算再等权平均。即使合并径向箱，分布仍用原来记录的阈值；另选阈值需要原轨迹。后续用下文 `saved_profiles` 及对应 SHA-256，可按 `profile_weighting="elapsed"` 切换至已记录的时间权重。合并半径箱可传 `profile_edges_nm=[0,0.5,0.75]`，保留首末边界，只允许合并完整球壳。先合并有向对计数，再按合并后球壳体积归一，不能平均两个 g(r)。g(r) 标在半径中点，累计配位标在箱上边界。多种子先各自归一，再等权计算均值和副本 SEM；单条轨迹不从配对数推算 SEM。

**纯溶剂和体相示踪扩散。** 有等间隔 XTC/TRR 和对应拓扑，不需构造表面、C/N 或分箱，直接用 `md_analysis_interface` 的 `detail="msd"`。下例每个合成盒只有一个水分子，以零基索引 0 的氧为示踪原子；真实多分子水应按拓扑选取全部目标氧。勿把水中氢的转动、振动位移或所有原子的等权平均称作分子质心扩散。此入口不推断分子质心，不以标签自动识别物种。查看 `block_msd.mobile_atom_indices` 与 `mobile_site_summary` 再解释结果。

```json mcp=md_analysis_interface case=bulk_tracer_msd
{
  "detail":"msd","project_root":".","topology":"water.gro",
  "paths":["a-1.trr","a-2.trr"],"seed":11,
  "replicas":[{"seed":19,"paths":["b.trr"]}],
  "discard_ps":0,"stride":2,"block_frames":5,
  "msd_block_max_lag_frames":3,
  "msd_directional":{"mobile_atoms":[0],"fit_ps":[0.25,0.75]},
  "profile_report":{"label":"O tracer","destination":"water-review"},"execute":true
}
```

已有 OpenMM DCD 或 LAMMPS dump 时，换成相应的 `paths`，沿用原拓扑和上文的 `native` 时钟；XDATCAR 或带时钟的 MLMD extxyz 则传 `aimd`，不用另造拓扑。上述原生输入在丢弃前最多五百万个原子位置，按副本顺序完整读取，不传 `resume_state`、`chunk_frames` 或 `extract`。先用所有保留的原始帧跟踪跨胞位移，再按 `stride` 取样；`pending_frames` 不进入块平均。LAMMPS 请核对 `lammps_coordinates` 与 `block_msd.lammps_ids`（逐原子或逐分子列表时提供）：`explicit` 保留展开位移，非仿射分量扣除盒原点及晶胞形变；检查续算时 image 是否被重置。没有显式像时仍依赖相邻保存帧的最短镜像。可照用 `profile_report` 存档、用 `saved_profiles` 重开，不把帧数、块数或重启文件数当独立副本数。

要计算分子自扩散，删掉上例的 `mobile_atoms`，改在顶层传 `"molecules":[{"bonds":[[0,1],[0,2]],"masses_da":[16,1,1]}]`，另选新输出目录。示例采用合成质量；实际按拓扑中每个目标分子列出完整连通键图、按升序原子索引填写真实质量（Da），不能共享原子。每个保存帧先沿键按最短镜像重构完整分子，再求质量加权质心、跟踪跨胞路径，最后等权平均各分子的平方位移。此方法假定各键与相邻帧质心移动都可按最短镜像确定，无法恢复漏存的绕盒次数。检查 `observable="molecular_com_self_msd"` 和 `origin_molecule_pairs_per_block`，分子-时间原点对数不是独立样本数。

**从轨迹取孤立分子做 PySCF 单点。** 对带分子图的 TRR/XTC `detail="msd"` 输入（如 OpenMM 的 `analysis_inputs`），在 `md_analysis_interface` 加 `extract:[0,4]`（按实有帧选择）。每个 `indexed_snapshots` 保留原始 `xyz_nm`；另在 `whole_molecules` 按连接图逐帧还原跨盒键。以零基全局 `particle_ids` 锁定同一完整分子，不要混入相邻分子或虚拟位点。各图独立取像，不是连续解缠路径或溶剂簇。仅当 GRO 解析出的整列原子序数与 OpenMM 绑定的显式 TOP 摘要吻合才带 `symbols`。已完成的 GRO/TOP 作业即使没导出末帧，也可用原协议、`msd_handoff`、`execute=true,max_segments=0,export_final_frame=false` 只读核验。取新 `analysis_inputs` 整体使用；补入元素摘要后 `trajectory_sha256` 可与旧回执不同，应另核种子、拓扑、时钟和逐段摘要，勿混拼。缺失时仍可看坐标，转单点前另核元素顺序。

**按物理时刻取完整分子。** 一条 XTC/TRR 分子轨迹用 `detail="msd"`，保留原 `step_clock`、`step_interval` 和分子定义；多段需同一 OpenMM 或 GROMACS 绑定。用 `"extract_times_ps":[0.01,0.016]`（示例）替代 `extract` 或 `extract_turnover`，可与下文 `shell.water_cluster` 或 `fixed_molecule` 同用。按原时钟的绝对 ps 选取，不是从裁剪窗口重新计时。经去重、`discard_ps` 和 `stride` 后每个时刻必须唯一命中；未命中时看邻近保留时刻，核对原采样，不插值、不代选。用 `indexed_snapshots` 的 `time_ps`、`step`、`source_segment`、`source_frame` 复核请求顺序；重复提取不是重复实验。已有事件来源仍优先用 `extract_turnover` 同时核对摘要。

`extract` 是去重、丢弃起始段和抽帧后从零开始的索引；按原请求顺序返回，交接前按时间排序。以每个种子的 `source_segment` 和 `source_frame` 定位原文件及其中的零基帧号；若续段开头重复上一段末帧，保留前段那一帧，续段首个新帧在文件内的编号不一定为 0。可在 `source` 中写明轨迹摘要、种子、段号、对应的 `segments_sha256` 条目和文件内帧号，另保留 `joined_frame`、`step` 与 `time_ps`。

例如中性单重态水 O,H,H（ID 0,1,2），在 `chem_compute_campaign_plan_followups` 的 `md_interface` handoff 中记录来源轨迹摘要及拓扑，按时间升序传 `frames`：各帧取 `time_ps`、`joined_frame`、`step`、`cell=cell_nm` 和同一水的 `particle_ids`、`symbols`、`positions=positions_nm`。设 `length_unit="nm"`、`center=0`、`neighbors=[1,2]`、`cutoff_angstrom=1.25`，据实指定 `equilibrated_after_ps`；只对抽出的孤立分子设 `pbc=[false,false,false]`、`charge=0`、`spin=0`（2S）、`target="dft"`、`exports=["pyscf"]`。不要由力场分数电荷猜总电荷或自旋。将返回的 `fragments.pyscf` 传给 `local_run_python_env`，已换算为 Å，勿重复乘十。短轨迹选帧不证明平衡；气相定构型单点不含溶剂环境。

**同一颗水取多帧，不重抄坐标。** 在单条 XTC/TRR 分子 MSD 请求中，给 `extract` 和顶层 `fixed_molecule`，后者只填 `center`（分子内一个全局原子索引）即可。按原抽帧顺序查 `fixed_molecule.samples[].frame`、粒子 ID 和来源；既不用半径，也不逐帧找最近水。跨段须有轨迹绑定才能将同号分子交给下游。未核实元素时只读几何，另按可靠拓扑给全体系 `topology_symbols`。

若要生成孤立分子 PySCF 候选，在 `fixed_molecule` 内再明确 `charge`、`spin`（2S）、`equilibrated_after_ps`、`cutoff_angstrom`（仅用于分子内部接触计数，不裁原子）。有重复帧或所选帧早于声明起点时保留观测、不替换帧。核对 `fixed_molecule.batch.items` 中的来源、步时和电子态，按实际来源任务回执补每项 `gate_status`，不要凭几何自动填通过。将整个 `batch` 作为 `chem_compute_campaign_plan_followups` 的 `task`。逐项取 `details[task_id].required_followups[0].fragments.pyscf`，已为 Å。复查时给对应 `handoff.output_files.pyscf` 补原日志 path、sha256、fragment_sha256 和 exit_code，核对打印输入和模型；同一分子的连续帧不是独立样本，刚性水孤立单点的微小差值不代表溶液能量趋势。

**截取溶质和整分子近邻。** 上述 XTC/TRR 分子抽帧可增设 `"shell":{"center":6,"radius_nm":0.25}`（示意值）。先给全体系分子划分；单原子离子可用 `atom_index`。按中心原子到每个分子最近原子的周期距离选取，半径不超过最小盒高的一半，不是质心距离或自动判定的第一壳。每个 `indexed_snapshots[].shell` 包含中心所在整分子，每个近邻按最近原子平移整个键图、只留一个周期像。`members` 给出分子序号、最近原子和距离；仅含中心分子时没有近邻。取 `shell.particle_ids` 顺序的全部 `positions_nm` 和已核实的元素交接，不要用半径内的原子列表裁断分子。原始 `xyz_nm` 和分子 MSD 不随裁切变化。

例如在双水快照旁**人为添加** Na⁺ 测试位点 6，若选出 `[0,1,2,6]`（O,H,H,Na），以该帧时间和 `center=6,neighbors=[0,1,2]`、`cutoff_angstrom=2.5`、`length_unit="nm"` 交接；即使只接触 0 和 2，也要保留 1。仅对这个明确设为 Na⁺·H₂O 的孤立簇用 `charge=1,spin=0`、非周期边界。未知总电荷或 2S 时先保留几何，不猜测。截断簇不含外部溶剂与周期环境，衍生坐标不能当原始含盐轨迹。

### 近邻变了是换水还是排名变化

已知两个时刻时只需一次查询。复用同一副本的分子 MSD 分析参数（OpenMM 可从回执的 `analysis_inputs` 取），保留拓扑、分子定义、轨迹绑定、窗口和步幅。调用 `chem_compute_call_tool`，选 `server="md-analysis"`、`tool="md_analysis_interface"`。在 `arguments` 中设 `detail="msd"`、`extract_times_ps` 为两个已核实时刻（或 `extract` 为当前采样窗口中的零基索引），`shell` 内给中心原子全局索引 `center`、选定的 `radius_nm` 和 `"nearest_water":{}`。无已核实元素时另给全拓扑的 `nearest_water.symbols`。无需电子态。以下是与 `arguments` 同级的 `fields` 值：

```json
[
  "indexed_snapshots.time_ps",
  "indexed_snapshots.joined_frame",
  "indexed_snapshots.shell.nearest_water.water",
  "water_shell_change"
]
```

按时间对齐两条快照与 `water_shell_change.frames` 的来源，确认 `water_shell_change.status="observed"`。若已有 `water`，`nearest_water.status="needs_input"` 仅说明量化候选尚缺参数，不妨碍读取几何。最近水看 `water.particle_ids` 整组，不看 `nearest_particle_id`（一颗水的两个氢也可能互换远近）。`distance_nm` 是到最近原子的距离，不一定是到氧的距离。

- 最近水换了，但 `entered`、`left` 都空：只观察到排名变化，两颗水都还在壳内。
- 最近水没换，但 `left` 非空：有别的水离壳。即使中心到该水氧的距离略缩短，最近的氢也可能退到半径外。只有退出不能说有另一颗补入。排名和成员也可能同时变化，分开报告。
- `no_water_in_radius` 表示半径内没有候选，不扩大半径补齐；缺元素或跨段身份未验证时不能据缺失字段判断换水。

**先找哪些水值得看。** 对单条有完整分子图和已核元素的 XTC/TRR，用 `md_analysis_interface` 的 `detail="msd"`，保留原时钟与绑定，设 `discard_ps` 和 `stride=1`，以 `water_neighbor_scan={"radius_nm":0.31,"limit":5}` 代替 `extract` 与 `shell`（半径仅示例；先查 O–O RDF，至少另试相邻半径）。最多 50000 个入选原子位置，多段必须有延续绑定。用 `fields=["water_neighbor_scan","openmm_binding"]` 取小摘要。按周期 O–O 距离筛整水，`changed_centers` 数有成员进出的中心，不是水对数；`rank_only_centers` 仅排名变化。按发生变化的观测区间数排序，同分按全局氧 ID；每个候选给前两例，非寿命、显著性或因果排序。
复核时去掉 `water_neighbor_scan`，把某例 `candidates[].examples[].turnover_frames` 原样给 `extract_turnover`，并用该候选的 `center`、原 `radius_nm` 及 `nearest_water={"scan_changes":true}` 组成 `shell`。对照 `water_shell_events.changes[].oxygen` 而非 `any_atom`。只回提固定水时，可另给 `fixed_molecule.center` 为进出水氧 ID。抽稀或未检出变化都不能排除观测间进出。

**自动挑前后帧。** 不知道何时变化时，在 `shell.nearest_water` 加 `"scan_changes":true`，一次 `extract` 取窗口中连续多帧（分批时相邻批重叠一帧），用 `fields=["water_shell_events"]`。核对 `status` 和 `skipped`。按 joined_frame 排序去重，仅比较相邻选中观测；抽稀间隙未知。看 `sampling` 的最短、最长比较间隔（ps）、`endpoints_only` 区间数和 `unselected_frames` 帧数；即使未检出净变化，也要查看 `first_endpoints_only`。每个变化与双帧 `water_shell_change` 的 `interval.resolution` 区分相邻保存帧与仅比较端点。跳过的未绑定片段不计，保存帧之间的动态始终未知。读 `changes[]`：

- `any_atom` 和 `oxygen` 分别用中心到最近原子、中心到水氧的最小镜像距离，同一半径下各自决定入层和排名。只有中心为氧时后者才是 O–O。两者均按完整水身份比较，独立于固定分片选择。
- 找出层用 `left`，入层用 `entered`（均为氧 ID）；只找排名变化用 `rank_changed=true` 且这两个列表均为空。比较 `nearest_before/after`，任一端空壳不算换排名。两种变化可同时发生。
- 取所需事件的 `turnover_frames` 原样放入 `extract_turnover` 替代 `extract`，沿用来源与时钟，恢复上面的两帧字段；需要氧口径时同时保留 `water_shell_events`，普通 `water_shell_change` 成员按任一原子入层。只报告观测间净变化，不推断帧间过程或驻留寿命。

**跨段抽帧被阻断时。** 先读 `status=blocked` 的 `blockers`、`reason` 和 `next_action`，不是零事件，不原样重试。`md_trajectory_step_discontinuity`：对照相邻步号、保存间隔与原时钟，找回缺帧或按连续段的实际起止步分别分析，不能把缺口当连续驻留。`md_trajectory_binding_mismatch`：按原清单核对片段顺序（索引从 0 起）、拓扑和种子；不删绑定强拼。独立轨迹分别处理，或用 `replicas` 与 `isolate_failures=true`，`partial` 时只读已通过的副本，检查 `failed_replicas`，不做全组统计。

**分段回读。** 有固定 `step_clock`、`step_interval` 的小型 XTC/TRR 归档（2–32 文件、含拓扑合计不超过 32 MiB，非增量单副本）遇步号间断时，查看结构化回执的 `segment_ranges`。仅 `clock_checked` 给单文件保存步数范围、`saved_frames` 和按原 `discard_ps` 后各自重新起算 stride 的 `selected_frames`、`selected_time_ps`；不等于跨段帧号。核对拓扑和轨迹摘要。有 `shell_scan_overrides` 时，可用原参数副本，令 `paths=[原 paths[row.source_segment]]`，合入该行覆盖项，以 `fields=["frames","water_shell_events"]` 单独回读。此为首批局部帧（最多 64 帧）的新壳层诊断，可能缩短块长与最大滞后，不能当原 MSD 拟合或全段无事件。原清单有绑定时只列时钟与 `matches_segment_hash`（仅核对该位置的文件摘要），需另找匹配的分段绑定，不丢弃整组身份。

**比较两帧水合壳。** 以 `extract_turnover` 或整数 `extract` 取两帧，给 `shell.nearest_water` 和可靠元素表（无需电荷、自旋）。同一副本的 `water_shell_change` 按时间排序，用整颗水的粒子 ID 区分 `entered`、`left`、`retained`，不按最近水排名或几何置换重配。成员以任一原子入半径为准；`oxygen_id` 对应的中心–O 最小镜像距离是另一观测量，含壳外端点，`before_nm`、`after_nm`、`delta_nm`（后减前）均为 nm。固定拓扑顺序是前提；不同来源片段未经同一轨迹绑定时返回 `unverified_continuity`，不按号认作同一水。两端在壳内不意味着一直未离开，也不代表氢键未变。

**回取变化前后的同一颗水。** 在 `observed` 回执中，从 `entered`、`left` 或 `retained` 选目标水。沿用原分子定义与轨迹绑定，用 `water_shell_change.turnover_frames` 原样传给 `extract_turnover` 替换 `extract`（不是含步号的 `frames`），以目标的 `oxygen_id` 为顶层 `fixed_molecule.center`。保留原 `shell` 并在上述 `fields` 加 `"fixed_molecule"`，即可在同一回执核对最近者、进出和固定水的两份完整坐标（nm），包括壳外端点。核对整组 `particle_ids` 与所选记录一致；帧引用只锁定来源与时刻，不指定分子。若只比较最近者换位，按两次最近水的粒子组从 `retained` 各取一次。给定半径是操作定义，不自证第一水合层边界。

**固定水对是距离还是角度变了？** 在上述 `scan_changes=true` 请求中加顶层 `hbonds`，明确固定 D、H、A 的全局粒子号和几何判据，不传滞后参数。选至少两帧，每批请求帧数 × 三元组数 ≤ 4096。读 `water_shell_events.hydrogen_geometry`：`frames` 按 joined_frame 去重排序，携带原时间、步号、段和源帧；每个 `triples[]` 的 `da_nm`、`angle_deg` 和 `present` 与之逐点对应。即使壳外也追踪原三元组，D 与 A 各取离 H 最近的周期像，角顶点是 H，不再单独折回 D–A。

用 `visualization_scientific_plot` 的 save、export 分别画距离（nm）和角度（°），共用 `frames[].time_ps` 为横轴并在点来源保留 step。对于以氧为中心的水，用 `changes[].oxygen.rank_changed` 为真的 `interval.after_ps` 在两图加 x 参考线，注明前后氧 ID 和上次观测时间；这是首次看到新排名，不是精确交换时刻。排名按中心到氧的最小镜像距离，与 H 取像的固定三元组判据不同；不要把壳成员、排名、角度跨阈值混为同一事件或据此报告寿命。

**哪些水靠近时氢键数也变了？** 在上述双帧请求中直接加顶层 `hbonds`，沿用已有的 D–H–A 拓扑索引和距离、角度定义，不传滞后参数。仅测试显式提供的三元组，不推测其化学合理性。读 `water_shell_change.frames` 的时间及来源，`hydrogen_network.triples[].present` 按相同先后顺序给出周期最小镜像判定，`edges_per_frame` 合并同一无向 D–A 原子对。逐水对照 `delta_nm` 与 `hbond_edges`（前、后、后减前）；计入壳外伙伴，同一边可能关联两颗水，不能相加。未覆盖该氧返回 null，不是零。进出壳不代表断键或成键；端点不能说明中途过程或因果。全窗占据、相关与驻留另用 `detail=hydrogen` 和相同三元组、时钟。

**只取最近一整个水做量化候选。** 用 `chem_compute_list_tools` 短词 `轨迹 离子 水分子 量化` 定位 `md_analysis_interface`。在上述分子 MSD 抽帧的 `shell` 内显式加 `"nearest_water":{}`；不加时仍只返回整壳。只从半径内已声明为连通整分子且元素恰为 H₂O 的组中选取，排除中心分子。按中心原子到水中**任一原子**的最小周期距离排序，并非固定按氧；精确等距选最小全局原子编号较小的分子。中心分子也完整保留。没有水返回 `no_water_in_radius`，不自动扩大半径。

读 `indexed_snapshots[].shell.nearest_water`。无已核实 OpenMM 元素时需在请求中按**整个拓扑顺序**声明 `symbols`，不能从原子名或距离猜测；`caller_declared` 不等于文件认证。仅对上述人工 Na⁺ 例，可设 `"nearest_water":{"symbols":["O","H","H","O","H","H","Na"],"charge":1,"spin":0,"equilibrated_after_ps":0.4}`。缺净电荷、2S 或指定窗口时 `needs_input` 列出待补项；帧早于指定起点返回 `before_window`。保留原始壳和坐标，不补电子态。候选不证明已平衡。

`status=candidate` 时，直接把其中的 `handoff` 作为 `chem_compute_campaign_plan_followups` 的 `task.handoff`（`task_family=md_interface`），不要再改抄坐标或换算单位。逐帧核对 `source` 中的轨迹段和坐标拓扑 SHA-256、种子及零基段号/帧号；保留力场拓扑与人工衍生说明，坐标文件摘要本身不能证明化学身份。只生成非周期 PySCF 候选，不执行量化。

**只知道中心水，取最近几颗完整水。** 复用已有分子 MSD 参数和指定帧 `extract`，加 `"shell":{"center":0,"water_cluster":{"nearest_oxygen_count":3}}`（0 仅示意，换为中心水氧的全局编号）。用 `fields=["indexed_snapshots.shell.water_cluster"]`。按该帧中心原子至各水氧的最小镜像距离排序，整水取氧所在周期像；中心不是氧时不是 O–O 距离。无需先查邻居编号。不传半径时仅搜索最小盒高的一半，此为几何上限而非第一壳半径；显式 `radius_nm` 按氧距限选。不足时 `insufficient_waters` 不补齐。读 `ranking` 的 `oxygen_distance_nm`、整组粒子号、首个落选者与 `boundary_gap_nm`（无候补则为空）；近等距保留差值，等距按最小粒子号破同分，不能据此断言唯一近邻。每帧重新排序，若要跟踪同一组则改用 `oxygen_ids`，两种模式互斥。重新核对电子态和坐标，不能因帧号相同就复用另一组水的能量。

**这组水上次算过吗？** 在相同选区的 `shell.water_cluster` 中加 `compare_prior`，其 `handoff` 用旧回执中原始 MD 交接对象，`tolerance_nm` 按轨迹坐标精度显式给定。仍须给当前候选的电荷、2S 和取帧窗口。读 `prior_comparison`：按拓扑摘要、粒子号、元素与电子态核对，整水按当前抽帧周期像拼回后，比较每个原子相对中心的向量。只扣除共同平移，不逐原子折回旧气相输入、不旋转或置换。核对 `max_hydrogen_residual_nm` 与 `max_oxygen_residual_nm`，氧位相同不代表氢取向相同。`within_tolerance` 只提示先查旧档；`same_source_frame=false` 不能认定是同一来源。此步骤不读取旧日志。用 `chem_compute_campaign_plan_followups` 按旧 `md_interface` 请求及原 `output_files` 复查打印输入、方法、基组和收敛，不把旧能量挂到新片段上。

**给水对再加几颗完整近邻做量化。** 从同一帧 `shell.members` 与已核实的元素表辨认目标水氧，按全局零基 ID 传 `shell.water_cluster.oxygen_ids`，包含水对的另一颗和所需近邻，不包含中心所在分子。这里的壳按指定中心到任一原子的最小镜像距离定义，不自动并入另一侧的近邻。使用已核实的 OpenMM 元素或显式 `topology_symbols`。用 `fields=["indexed_snapshots.shell.water_cluster"]` 回读。若目标是氢、孤立氧或壳外水，核对 `unmatched`，不导出残缺簇。入选分子沿用整壳周期像，原子按拓扑顺序排列。缺少电子态时只读 `frame`（nm）、`waters` 及 `source`；为整个孤立簇单独声明 `charge`、`spin`（2S）与 `equilibrated_after_ps`，才将 `handoff` 原样交给 `md_interface` 预览。不能沿用二聚体的电子态或分片能量公式，不代表整个周期体系。

**固定同一对水跨帧比较。** 在同一条已核实的轨迹上保持 `shell.center` 和半径不变。用首帧选中的 `water.particle_ids` 在 `water_shell_change` 中匹配整组，取其 `oxygen_id`（不是最近的氢），传给 `shell.nearest_water.fixed_oxygen_id` 后重取两帧。检查 `selection="fixed_water"` 和两组完整粒子 ID；这会替代逐帧最近排名，不改变壳层进出统计。若指定编号不对应壳内另一颗完整水的氧，返回 `requested_water_not_in_shell`，不替换、不扩大半径。对每帧分别做下述冻结比较；若未固定且最近水换人，两帧能量差不是同一对水的变化。

**中心水与多水环境。** 仅有[整体水簇的一份关联回执](frozen-water-environment.md#只有整体水簇的一份关联回执)时，可按时间回提并核对原子顺序及取像。已有整体、中心水和其余整簇三份日志时，用[冻结水簇复核](frozen-water-environment.md)从原子身份与同帧打印输入复算三项差，不把多个单水能量之和当成环境能。

**这一对分子的冻结相互作用。** 对已选定的中性单重态水二聚体，在 `shell.nearest_water` 内保留二聚体的 charge、spin、equilibrated_after_ps，另给 `"frozen_monomers":{"center":{"charge":0,"spin":0},"water":{"charge":0,"spin":0}}`（仅本例的电子态，spin 为 2S）。`handoff` 是 AB；`frozen_monomers.handoffs.center`、`.water` 是 A、B。各自直接交给 `md_interface`。仅支持多原子中心分子；单体总电荷不符不生成单体候选，仍可查 AB。沿用 AB 已跨周期取像的原坐标和粒子顺序，不分别重包裹、优化或手抄。核验三份轨迹来源、时刻、全局 ID、打印坐标和相同电子结构方法、基组、能量单位。计算 `E(AB)−E(A)−E(B)` 是该孤立构型的电子相互作用能，未做基组叠加误差校正，不代表松弛结合能、自由能、整盒或统计平均。

**比较不同帧哪一对作用更强。** 以下三份日志的差未做 BSSE 校正。另有 ghost 单体或反校汇总时，按[水对反校复核](water-counterpoise.md)分列两种结果。

**三份日志同框核对。** 将上述三项 `md_interface` 各自带原 `handoff.output_files.pyscf` 回执，用 `chem_compute_campaign_plan_followups` 的内联 `task_family=bridge_batch`，在 `task` 下与 `items` 并列给 `"md_frozen_pair":{"dimer":"AB","center":"A","water":"B"}`（值为实际 task_id，不按数组顺序）。无需重跑，不能和持久 batch_ref 混用。读取 `md_frozen_pair` 而非仅看批次状态。仅对同来源哈希标识、步号、时间和 joined_frame 的非周期单帧、闭壳层 RKS 日志，核对打印的泛函、基组、电子态、坐标和电荷加和；由 AB 的完整 neighbors 而非截断半径内的 contact_ids 定义 B。只比较原坐标，不能用重优化后的单体。status=observed 时读 interaction_ha 和 interaction_kj_mol。缺失、错配或打印信息不足时看 components 和 reasons，不报差值。日志与交接声明相符不证明采样充分、所有积分选项相同或具备基组极限精度，不替代上游对原轨迹的绑定核验。

**丢了一份日志，先别重算。** 保留 `output_files`，按原请求回读该帧的三项。若父目录存在且仅一个已绑定的本地 PySCF 文件缺失，另外两份可核且模型相同，来源、冻结坐标和原输入摘要均匹配，读 `md_frozen_pair.missing_preview`。按 `expected_log_sha256` 先找原件；确实遗失才向用户展示这一项的 `task_id`、时刻、粒子、`pyscf` 输入及 `reference_model`（由幸存日志得到，非丢失结果的实测模型）。此时不执行，不能报相互作用能。若无预览，检查 `reasons` 和逐项 `rows[].reason`；不要把来源、方法、文件校验冲突当作缺档。恢复后重新核对原三项。

**氢键判据跨界时，水对作用是否也突变？** 从 `water_shell_change` 取两帧的来源、时间、同一 D–H–A 的 `present` 与 `hydrogen_network.geometry`。按上文分别回读每帧的三份日志，不把两个时刻混成一批。用 `md_frozen_pair.components.dimer` 的 source、step、joined_frame、time_ps 和 particle_ids 对账；用 `detail_ids` 保留二聚体的 `required_followups[].fragments.pyscf.atom`，按 ID 对应行核对已取像坐标，Å 转 nm 除以 10。确认两帧是同一对完整分子、同一模型和电子态，且两次均 observed，再列出各帧距离、角度、氢键判定和相互作用能，按后减前比较。跨阈值只改变几何分类；两帧不能证明能量突变、动力学机制或变化显著。

**逐帧比较。** 不指定时间时至少需两个保留帧，默认只导出最常见配位数（指定元素时为组成）首次出现的一帧。要算不同时间的单点，对同一组直接 `frames` 每次传一个 `frame_time_ps`，原样复制目标帧的 `time_ps`，不插值、不就近匹配；可仅传该帧，仍遵守设定的保留时间窗。未命中时不导出结构；`frame_lookup.retained_neighbors` 仅列出本次提交且在保留窗内的前后邻帧（可单侧或为空），不代表原轨迹全部可用帧。先向用户确认时刻，再用该帧原始 `time_ps` 重试，同步核对来源片段和日志归属。核对返回的 `source`、`joined_frame`、`step`、`time_ps` 和 `particle_ids`；`input_frame_index` 只是本次列表零基下标。来源帧号与步数由调用者从 MD 回执带入，不由 campaign 重读轨迹核实。单帧计数只描述该帧，不表示总体分布。每帧保存单独日志并按各自的 `fragment_sha256` 回读；PySCF 用 `verbose=4`，检查 `printed_input_check="matched"`。相同输入摘要不证明独立计算，平移或旋转导致的坐标差异也不等于内部构象变化。

示例每 0.125 ps 存帧，原始保存间隔先处理跨胞，隔帧取原点与终点。小盒和短拟合窗只做工程对照。默认 `msd_comparison` 为 nonaffine、total（三维）；需要 lab 或平行/法向时显式指定，平行/法向只相对起点晶胞 a×b。只读分析去掉 project_root、profile_report、execute，直接读取 msd_comparison；写报告时读取 profile_report.conditions 中的同名字段，保留独立 MSD 图表，无浓度输出。可用 saved_profiles 从带哈希的 profile-0.json 切换分量，不可事后改选原子。采样时钟、续段重叠、流式回执及拟合交接沿用下文规则。

**用已有 GROMACS 轨迹取水做量化。** 不重建工作区。给 `md_analysis_interface` 原 XTC/TRR、原时钟、`topology`（如同序 GRO）、已核对的分子划分和 `extract`；可带原 `resume_state`。只有裸轨迹时先索取同序拓扑，不能用元素表替代。依据配套 TPR 或处理后 TOP 复核两颗水各自的全局 ID、约束、质量及元素来源，不凭名称猜。按 `whole_molecules` 的粒子顺序将位置、盒（nm）、步、时间（ps）和来源散列交给 `md_interface`；孤立簇明确指定电荷、自旋和非周期性，避免提前换算为 Å。

**GRO 名称不等于元素。** 比如名为 `NA` 的粒子可能被坐标解析器标为 N，不要据此认定为氮，也不要统一改成 Na。XTC/TRR 的 `detail="rdf"` 或 `"msd"` 可用顶层 `topology_symbols` 声明全体系按拓扑顺序的元素，例 `["Na","N","C","O"]`；先核对来源 TOP/TPR。抽取最近水的 `shell.nearest_water.symbols` 或同次导出的 `profile_report.snapshot_elements` 也用于位点选择及摘要。多份声明须一致，不能覆盖已绑定 OpenMM TOP 的原子序数摘要。查看 `rdf.element_source` 或 `block_msd.element_source`：`caller_declared` 表示用户映射，`verified_openmm` 表示与绑定摘要一致；`parsed_unverified` 只表示解析标签，`unresolved_openmm_elements` 表示无法根据现有标签还原绑定的元素序列。未确认仍可按索引分析几何，但不向量化自动传入推测元素。质心始终按显式 `masses_da` 或已绑定的质量模板计算，不根据元素改质量。

**用拓扑组做位移分析。** `msd_directional.mobile_atoms` 和可选 `drift_atoms` 支持与上文 RDF 相同的精确位点选择，或继续给零基索引。例如 `"msd_directional":{"mobile_atoms":{"residue_name":"HOH","element":"O","expected_count":200}}`。指定漂移参考时，逐滞后减去与示踪组不相交的参考原子平均位移，不是自动扣除全体系质心运动。核对 `block_msd.mobile_site_summary`、`drift_site_summary` 和标签解析后的 `resolved_groups`。`response_detail="compact"` 仅精简标签组的回复索引，完整索引仍保存在报告，重开 `saved_profiles` 可加 `response_detail="full"`。原子选择不能替代分子质心或自动识别溶剂；AIMD 按元素选择会同时纳入其他组分中的同元素原子。原有每块 16384 个原子位置或质心的限制不变。

**不重读轨迹检查滞后窗。** 给 `saved_profiles` 请求加 `"msd_comparison":{"basis":"nonaffine","component":"total","fit_ps":[0.5,1.0]}`，前提是已存至 1 ps。只对方向 MSD 均值做描述性拟合；查看各副本 `fit` 和同网格 `mean_fit` 的实际 `measured_lag_ps`、`measured_window_ps`、`positive_log_lag_ps` 与 `log_log_exponent`。指数近 2 提示弹道运动，近 1 也不能单独证明扩散。点不足或原最大滞后不足时看 `reason`，正值不足时看 `exponent_unavailable`。默认不同网格不合并；确认是独立重复、拓扑和物理条件相同时，可在 `msd_comparison` 加 `"shared_lags_only":true`。各副本仍保留原生点，均值和副本 SEM 只用全部副本都实际观测到的相同 ps 滞后，不近似匹配或插值。例：0.25 与 0.5 ps 采样的两条轨迹各存到至少 1.5 ps 的滞后时，同时指定 `fit_ps:[0.5,1.5]`，只用 0.5、1、1.5 ps 三点重拟合，不混用原来的斜率。三点只是计算下限，不能证明已进入扩散区。图中竖线标示实际参与拟合的共同端点。此处不自动挑窗、不直接报扩散系数；斜率误差只来自副本间差异。若需新窗口的块斜率误差，必须从原轨迹用 `msd_directional.fit_ps` 再分析，不能用各滞后点 SEM 代替。

**跨引擎比较同一体系的位移。** 对 OpenMM TRR 和 GROMACS XTC 各自沿用原分析输入（如 OpenMM 的 `analysis_inputs`） 的拓扑、步时钟、存帧间隔和绑定，分别用同一分子图、质量及漂移约定做 `detail="msd"`。各条件独立保存；不要把续算或不同系综当独立副本。用带标签及摘要的 `saved_profiles` 和 `"msd_comparison":{"basis":"lab","component":"total","shared_lags_only":true}` 读回。先核对 `conditions[].runs[]` 的 `trajectory_source`、`validated_step_clock` 和 `msd_sampling`；检查弃帧、抽稀后的时间/步数及实际入块范围，旧档缺字段时回看原轨迹。再看 `profile_report.msd_common_lags` 的精确滞后交集与各条件 nm² 值。例如每 2 步 × 1 fs 和每 10 步 × 2 fs 存帧时，0.02 ps 滞后分别跨 10 帧和 1 帧，不能按行号对齐。这里不是比较绝对时间；不跨条件平均或插值，`fit_ps` 仍在各条件内部拟合。`matches_reference_selection` 只核对选区描述，不证明力场、温压控制或采样等价。
**同一拟合窗还缺多少数据？** 已验证等间隔步时钟的分块 MSD 显式给 `msd_comparison.fit_ps` 后，读 `msd_comparison.sampling_support`；多条件用 `shared_lags_only=true` 并读 `profile_report.msd_common_lags.sampling_support`。只数窗内实测共同滞后，不插值。`missing_to_three_lags` 是距离三个滞后点的缺口，不是缺帧数。若 `window_not_supported_on_grid`，当前取样格或 64 个滞后上限不支持该窗，仅延长没有用，先查原始保存间隔和 stride。否则按每条轨迹的 `required_max_lag_frames` 和 `minimum_block_frames` 对照原设置。先看已有保留帧（含尾块）能否在原轨迹重新分块；`additional_frames_for_two_current_blocks` 保留原块宽，`additional_frames_for_one_minimum_block` 和 `additional_frames_for_two_minimum_blocks` 是按容纳该窗的最小块宽估算的保留帧缺口，非原始积分步数。仍需满足每块位点上限，重新分块会改变原点统计。三点仅为描述性斜率的计算下限，两块仅为块间误差的计算下限，均不是精度、独立或达到扩散区的证明。不合计 `shared_source_with` 同源别名的缺口，不据此自动续跑。


若把两条轨迹当作续段拼在 `paths` 中收到 `md_trajectory_overlap_conflict`，先核文件是否完整、时钟是否重置，检查重叠帧的步号、时间、坐标和盒。不同任务应按各自时钟与选区分别分析再用 `saved_profiles` 比较；不要直接删去冲突帧、平移时间或假定两者独立。

多条件启用 `shared_lags_only` 时，`msd.csv` 的 `shared_lag` 和 `comparison_status` 只描述各条件内部的副本；跨条件对读看 `shared_across_conditions` 和 `cross_condition_status`。若 `no_shared_lags`，保留各自的曲线，不按帧号比较斜率；若条件均值不可用，跨条件标记留空。核查原始 TOP、非键处理和初态来源：即使 TOP 相同，从另一引擎末帧重建并把截断静电换成 PME，也不能据此认定模型等价或采样独立。

**能否把两组扩散结果当作独立对照？** 先看各条件 `shared_geometry`（相同采样几何摘要）和 `shared_source_with`（MSD 回执中有共同的已核对轨迹段或相同的首个完整采样块）。例如同一种子的 10 ps 进度和续算后的 20 ps 全程，整体摘要会改变，但共用前一段，不能作两次重复。共用文件未必选中相同帧；两列都空也不能证明独立，尤其是旧简档没有分段摘要、重分段或共用初始构型时。逐个核对种子、初始化、平衡和时窗。用同一物理滞后窗比较各副本斜率，再移动窗口复查斜率及双对数指数。三维总 MSD 的斜率（nm²/ps）乘 0.01 再除以 6 是 cm²/s 候选值；重叠时间原点不是独立重复。

**同源截短副本。** XTC/TRR 的有方向分块 MSD 会记录首个完整块全部采样坐标与晶胞的链式摘要。即使文件重分段、截短后换了名字和种子，也可识别相同前缀。对轴对齐正交盒，还逐帧按解码精度将坐标取模后核对首块（`first_block_wrapped_sha256`），只用于识别同一轨迹的不同周期镜像，不改位移计算。斜盒或重新编码引入舍入差时仍可能漏检，不能把重新包裹后的文件当作独立样本。副本间发现首块相同或已核对轨迹段复用时，`msd_comparison.status="shared_replica_samples"`，用 `shared_seed_pairs` 定位；保留各自曲线和诊断，不给副本均值、独立 SEM 或合并拟合交接。导出 CSV 看 `comparison_status`。另查 `block_msd.sample_prefix_sha256`：在双方各自前 32 个选中帧中，若一方的完整首块（含不同构型）能在另一方按固定间隔逐帧精确匹配原坐标和盒，即使起点错开或隔帧另存也按共用样本处理。例如一条原轨迹和从第六帧开始的截取应只用原轨迹，不能改种子作独立重复。旧简档、较长首块、超出前缀的重叠、非均匀抽样或重新编码仍可能漏检。单帧相同不是这一规则的证据；未命中也不证明独立。

**两份轨迹怎么放在一起。** 有同一次连续运行证据且拓扑、时钟和存帧间隔一致才顺序给 `paths`，核对 `duplicates_removed` 和 `msd_sampling`；步号或时间重置不要直接拼。独立初始化、同条件的不同种子走 `replicas`。来自其他引擎、改变步长或模型的结果先各自分析，再用 `saved_profiles` 并排查共同物理滞后，不按行号连接。

等间隔密度轨迹可用 `msd_block_max_lag_frames=1` 生成 `block_msd`。省略不均匀时间网格参数，声明 `block_frames` 大于所需滞后。每块内的时间原点单独统计，跨段保留尚未凑满的块。实验室 MSD 含变盒仿射运动，去仿射 MSD 累积到达晶胞中的最短镜像位移。查看 `image_sampling` 的近半盒跳跃和 `adjacent_block_dependence` 的相邻块相关。后者少于八对或序列恒定时留空，误差仍依赖块独立假设。扩散状态为未评估。启用 `rdf_edges_nm` 或 `orientation` 后，用 `observable_segment_page={"offset":0,"limit":1}` 从相邻检查点回查该段 RDF、累计配位或取向均值。RDF 使用逐帧逆体积，取向以该层命中次数归一。

`stride>1` 时，分块 MSD 先按丢弃时间后的每个原始保存间隔恢复跨胞运动，再按 stride 选取时间原点和终点。核对 `block_msd.image_sampling.before_stride` 与请求步距；此时跳跃诊断包括未凑满块和跨块的保存间隔。旧版按降采样后的端点判断镜像，续读会以 `recovery.reason="msd_images_before_stride"` 从源轨迹重建。例：2 nm 盒中每帧前进 0.625 nm，stride=3 后首个滞后的位移是 1.875 nm，而不是对端点重新取像的 −0.125 nm。原始保存间隔内的多次跨胞仍不能恢复；这个匀速对照只用于核对周期处理，非扩散样本。

上面的 `joined` 示例以 `transport_fit_ps` 检查层内横向 MSD。逐层查看 `fit_support` 中的拟合窗内滞后覆盖和最少原点数。始终留层与起始在层内的两组可各自产生描述性拟合，当两者有效滞后不一致时，差值及对应块区间留空或仅汇总有配对证据的块。缺少共同滞后时可缩短到共同覆盖的拟合窗，并核对是否仍有足够时长和原点支持扩散判断。`diffusion_status` 保留未评估，保存帧之间的未观测离层仍不可辨识。

**先核对面内/法向。** 对 `parallel`、`normal`，看 `msd_comparison.replicas[].origin_plane`：`first_normal_xyz` 为记录坐标系中首个起点的单位法向，`area_range_nm2` 是完整块内正滞后起点的 a×b 面积范围（nm²），不含各块末帧和待满块。比较归档时，`axis_vs_reference` 对照首组：`same_axis` 包括反号（平方投影相同），`different_axes` 表示轴不同，`varying_axis` 表示有轨迹的轴随起点变化，旧档缺依据为 `unknown`。选区和滞后相同不代表所测方向一致；换基矢或旋转样品后先核对晶胞、材料方向和面积，不把分量变化直接解释为扩散变化。

`msd_directional` 用于等间隔块分析。平行和法向相对于各起点晶胞的 a×b，二者的平方位移之和为三维 MSD。可声明与移动原子互不重叠的 `drift_atoms`，对每一时间原点和滞后扣除参考组的等权平均位移。只有明确给出 `fit_ps` 才计算描述性斜率和块区间，且同一窗须覆盖至少 3 个正滞后。时钟已核实的轨迹若拟合点不足或上限超出实测范围，仍返回整条 MSD，见 `block_msd.directional.fit_unavailable` 的原窗、窗内实测滞后和原因，不会自动缩窗或给斜率。可按上文用 `msd_comparison.fit_ps` 复查其他窗口。邻块斜率相关在有 8 对时才有可能估计。区间以块独立为前提，若区间跨零则对应扩散系数的区间留空。核对平衡、线性区间、块长敏感性及周期跳跃后再判断扩散。示例用均匀平移夹具核对位移和去漂移。[MDAnalysis EinsteinMSD](https://docs.mdanalysis.org/stable/documentation_pages/analysis/msd.html)

```json mcp=md_analysis_interface case=directional_msd
{
  "paths": ["directional.trr"],
  "topology": "top.gro",
  "surface": [0],
  "carbon": [1],
  "nitrogen": [2],
  "edges_nm": [-0.5, 0.5],
  "discard_ps": 0,
  "stride": 1,
  "block_frames": 5,
  "detail": "density",
  "msd_block_max_lag_frames": 3,
  "msd_directional": {"drift_atoms": [0], "fit_ps": [0.5, 1.5]}
}
```

密度模式在 `conditioned_species` 返回条件取向、驻留和删失，在 `hydrogen_residence` 返回逐供氢体–氢–受体三元组的占据和驻留。`shell_residence` 使用和整读一样的全分子壳层定义，需提供完整的分子划分。`stream_joint_residence` 将 C/N 同时占据的驻留写入 `joint_elapsed.joint_residence`。续读保存未结束事件的进入时间，末帧右删失随新增观测更新。跨源区间以前一观测加权，短暂离开仍受保存间隔限制。不同长度副本各自报告随访截断时间。等时长桥接块和坐标核验使用完整分析。增长轨迹的前缀或闭段修改后，先核对来源再重建相应状态。

用上面的 `joint_density` 示例续读后，在 `shell_residence.observed_exchange` 核对 `entries`、`exits` 和同时观察到入壳、离壳的 `turnover_intervals`。`mean_CN_atom_counts` 及 `joint_CN_time_fraction` 按保存观测间的实际时长计算。首帧在壳内和末帧仍在壳内的分子分别保留首尾删失。跨源的相同重启记录去重后，只统计一次前后观测变化。只有一个完整帧时，时长归一量留空。若旧状态缺少交换累积量，移除 `resume_state` 后从原始轨迹重建。

在 `shell_residence.residence` 和 `hydrogen_residence` 中，`mean_complete_residence_bounds_ps` 使用每次观测到的进入、离开两侧采样间隔，假设各间隔内只有一次转变。尚未结束或进入时刻未知的驻留仍按删失处理。完整事件不足时留空。这个范围反映保存间隔带来的时长分辨率。`residence_survival` 的 Greenwood 区间另用于点生存概率。若续读状态产生于加入时长边界之前，从原始轨迹重建。

完整分析同时指定 `charge_profile`、`joint_blocks` 和时间格时，`joint_blocks.elapsed.blocks` 带同一时间窗的电荷密度与累计面电荷。每块还记录从该块进入的完整与右删失联合驻留事件数，以及完整事件时长之和。事件可跨块并随访至离开或轨迹终点。桥接读取同窗 C/N 及全轨联合驻留，新增逐块电荷和驻留字段可随结果保留供独立复核。

`joint_contact_nm` 在相同空间层中按三维最短镜像判断 C/N 接触。用 `contact_time_ps` 除以 `coexposure_time_ps` 得到共同出现时的接触比例，并查看接触条件下的浓度、电荷密度及 C 的配位。分母为各层接触为真的观测期间所有选定 C 的原子时间。分别用两侧分箱解释结果，保留原始条件定义和力场电荷来源。整读提供等时长块和删除一块的标准误，移除任何一块后无暴露时区间留空。密度模式支持续读及时间窗回查，后者见 `elapsed_window.contact`。输入改变后按重建规则复验。

完整分析可在 `joint_contact` 示例追加 `thermo`。逐副本提供与轨迹对齐的 `time_ps`、`temperature_k`、`pressure_bar` 及各自的均值范围与半程漂移上限。选择 `weighting="elapsed_time"` 按真实时间积分，末帧之后没有观测时长。可选 `elapsed_blocks=4` 给出等时长块的标准误及每块覆盖的观测数。检查 `within_limits`、`sufficient_samples` 和块依赖性，短轨上通过人为限值只说明本次轨迹落在该范围。

对恒电位计算留存的逐帧电荷，可在 `charge_profile.time_dependent` 提供原子列与 ps 时间戳。电荷行按去重、裁剪和抽样后的轨迹帧顺序，覆盖 `atom_indices` 的固定电荷。读取 `time_dependent_charge.net_cell_charge_range_e` 核验逐帧中性，零平均电荷可能来自正负残差抵消。以全量模式分别分析每个独立副本。时间错配时修复电荷记录和轨迹对齐再重试。结果可用于层电荷和补偿诊断，恒电位算法是否生效仍需引擎与电位证据。

```json mcp=md_analysis_interface case=time_dependent_electrode_charge
{
  "paths": ["dwell-0.trr"],
  "topology": "sample.gro",
  "surface": [0], "carbon": [1], "nitrogen": [2],
  "edges_nm": [0, 0.5], "block_frames": 2, "stride": 1, "discard_ps": 0,
  "sampling_tick_ps": 0.25, "max_interval_ps": 3.5, "joint_blocks": true,
  "charge_profile": {
    "source_ref": "constructed-electrode-charge", "charges_e": [0, 0, 0],
    "electrode_atoms": [0],
    "time_dependent": {
      "atom_indices": [0, 2], "time_ps": [0, 1, 2, 3, 4, 7.5],
      "charges_e": [[1, -1], [2, -2], [3, -3], [4, -4], [5, -5], [6, -6]]
    }
  }
}
```

```json mcp=md_analysis_interface case=joint_contact
{
  "paths": ["contact0.xtc", "contact1.trr"],
  "topology": "top.gro",
  "surface": [0],
  "carbon": [1],
  "nitrogen": [2],
  "edges_nm": [-0.5, -0.05, 0.05, 0.5],
  "discard_ps": 0,
  "stride": 1,
  "block_frames": 2,
  "sampling_tick_ps": 1,
  "max_interval_ps": 2,
  "joint_blocks": true,
  "joint_contact_nm": 0.2,
  "charge_profile": {"charges_e": [-0.5, 1.5, -1], "source_ref": "neutral constructed charge fixture"}
}
```

`charge_profile.charges_e` 按拓扑原子顺序给出整盒力场部分电荷，`source_ref` 记录参数来源。核对 `net_cell_charge_e`、`cell_neutral` 和积分范围外电荷。以 `a×b` 为法向，每帧按瞬时分箱体积计算 `density_e_nm3`，`cumulative_e_nm2` 从第一个箱边界置零。计算电势还需要独立的电静力模型和边界条件。密度模式的电荷均值纳入所有已选帧，标准误采用已完成的帧块。启用时间格时还返回观测时长加权的电荷均值。

在水的 `species` 项加 `condition={"neighbors":[...],"cutoff_nm":...}`，并给每个氧位点提供 `tips` 和对应的 `hbonds.triples`。上例用三位点夹具演示，实际水样应按力场核对 O、H、受体和氢键角度。按层检查配位数、是否参与指定氢键、取向分布及同一联合状态的驻留。末帧用于删失标记，观测间隔按前一状态计时。用 `response_detail=full` 读取 `joint_blocks.elapsed.blocks` 中连续等时长窗口内的平均原子数、瞬时体积均值、共同占据比例和浓度协方差。桥接继续核验完整坐标和来源哈希。

先查 `duplicates_removed` 和快照的 `step`。增长段即使还含未完成末帧，仍可验证与前段重叠的完整帧。给定 `step_interval` 时，重复帧步号也须一致。截断输出可用 `expected_last_step` 识别。恢复后保留新的轨迹和来源哈希。对非均匀采样，`transport_fit_ps` 使用实际存在的滞后端点并按等时长区间分块。检查 `block_frame_counts`、各滞后的 `surviving_origins` 和成功拟合块数。`image_sampling` 标记接近晶胞最小半高的跳跃，长间隔的实际跨盒次数仍需更密记录。用 `response_detail=full` 读队列随滞后的变化。`layer_CN.time_coordination` 以观测时长加权配对数和 C 位点暴露量，缺暴露层留空。`time_rdf` 同时按每帧有效几何体积加权参考计数。配位须声明层厚、截断半径和面内或薄层体积归一化。

`residence_survival` 对已观测进入的事件估计驻留。左删失事件排除，右删失随访截止末帧。把 `restricted_mean_ps` 连同 `horizon_ps`、事件数和状态读取。只有共同截断时间才可比较不同副本的受限均值。`survival_at_horizon_ci95` 是截断点生存概率的 Greenwood 点区间，条件为事件独立，估计落在 0 或 1 时留空。读取 `initially_occupied_origins`、`reentered_origins` 和 `retained_origin_fraction` 检查离层偏差。两种拟合都有支持时，`survivor_minus_cohort_cm2_s` 给出同块配对差及其区间。记录间的瞬时退出与重入需要更密采样。

**保留原始表头的 MSD。** 调用 `md_analysis_diffusion_from_msd`，没有项目文件时可传入完整的 `xvg_text`（最多一百万字符）或同长度的滞后时间与均方位移数组。多列用 `xvg_series_index` 指定从零开始的 Grace 序号，时间列不计入。例中 s1 是 xy 平面两维之和，拟合区间与原始横轴均用 ns，候选值约为 1e-8 cm²/s。

```json mcp=md_analysis_diffusion_from_msd case=xvg_series
{
  "xvg_text": "@ xaxis label \"Time (ns)\"\n@ yaxis label \"MSD (nm\\S2\\N)\"\n@ s0 legend \"MSD (x)\"\n@ s1 legend \"MSD (xy)\"\n0 0 0\n1 .002 .004\n2 .004 .008\n3 .006 .012\n",
  "xvg_series_index": 1,
  "time_unit": "ns",
  "msd_unit": "nm^2",
  "dimensions": 2,
  "fit_start": 0,
  "fit_end": 3
}
```

核对 `plot_data` 和 `msd_fit_diagnostics.header_evidence`。单位必须由调用者声明，缺表头时从生成命令或来源记录核实。标签与声明冲突、混入 RMSD、时间回退或多列未指定时，工具返回 `blocked`，保留可读曲线，拟合为 `unavailable`。先查原始文件、来源与续算段，按同一参考时刻和单位重新导出。遇到 `&` 分隔的独立数据集时分开处理，不要拼接副本。只用原始点回归，图形抽样点不可重拟合。拟合窗包含两端，允许相邻浮点数带来的端点舍入。时间精度不足时用原始步号和经过核对的时钟重建。四点仅演示换算。

**从 GROMACS 原生分析交接。** `md_engine_gromacs_run` 的 `operation=analyze`、`analysis_kind=msd` 成功后，将 `analysis_result.msd_inputs` 作为 `md_analysis_diffusion_from_msd` 的参数，补上 `project_root`，把各 `xvg_files[].path` 改为回收后项目内的相对路径。保留 `expected_sha256` 与 `gromacs_source`；传入的是三维原子组 MSD（ps、nm²），`fit_start/fit_end` 是滞后时间，不能填绝对轨迹起止时刻。仍需核对所选原子是否代表所研究的运动。独立回归用实际文件的原始行，不沿用图例中的扩散数值。

多份分析可合并 `xvg_files`，明确指定共同拟合窗。来自同一输入轨迹的不同切窗，即使文件名、`trajectory_ref` 和 `replica_id` 都不同，也不计算副本标准误。输入轨迹摘要不同不证明母轨迹独立；仍须声明这两项，并核对体系、采样和选择组。仅部分文件带来源、组名或索引摘要不一致、时间原点间距不同时，仅保留各自拟合。

**从项目里的多份 MSD 曲线复核斜率。** 无需复制 XVG 文本或读回整条轨迹。用下例的 `project_root` 和 `xvg_files` 代替内联数据；单文件亦可。每次只比较相同物理条件、相同观测量和相同粒子组。可按文件覆盖单位、零基 `xvg_series_index` 和提供 `expected_sha256`。窗口端点一律用顶层 time_unit，下面两份文件分别用 1–4 ns、1000–4000 ps。每份文件至多 64 MiB，沿用原始统计行数与标量数限制。

```json mcp=md_analysis_diffusion_from_msd case=xvg_replicas
{
  "project_root": ".", "dimensions": 2,
  "time_unit": "ns", "msd_unit": "nm^2", "fit_start": 1, "fit_end": 4,
  "xvg_files": [
    {"path":"a.xvg","replica_id":"seed-11","trajectory_ref":"run-11"},
    {"path":"b.xvg","replica_id":"seed-19","trajectory_ref":"run-19",
     "time_unit":"ps","msd_unit":"angstrom^2"}
  ]
}
```

逐份查 replicas 的来源哈希、原始单位、表头、display 和 msd_fit_diagnostics；显示点可能抽样，不可重拟合。trajectory_ref 指未裁剪的母轨迹，同一条轨迹的所有续段、时间窗与改名副本都必须用同一个标识；replica_id 对应独立初始化的副本，均不能从文件名猜。两者缺失、重复，或有效拟合网格、曲线标识不一致时仅保留各自结果。单位归一后拟合区间的信号完全相同时也不计算副本 SEM。replica_summary 等权统计有符号斜率；任一非正斜率时不报合并 D。只有来源确实独立且比较条件一致时 SEM 才有意义；工具不能从 XVG 证明轨迹独立、平衡或扩散区间合格。单条轨迹无法据此估计副本误差。

默认只读。在上例加 `"execute":true,"msd_report":{"destination":"msd-review","compact":true}` 写入项目内新目录。查看 msd-0.png 和可编辑 msd-0.plot.json，每六条曲线一页，统一横轴 ps、纵轴 nm²。图中标号从 1 起，对照 manifest.json 的文件和源哈希。可用的共同拟合端点用竖线标出，不代表窗内逐点网格相同。图形抽样保留局部极值和拟合端点；无插值或合并误差棒。msd-fits.csv 是按完整原始窗计算的斜率与候选 D；源单位和诊断在 analysis.json，compact 仅精简返回。文件已有、来源校验失败或遇到单位冲突时不写入。

完整轨迹与流式续算用同一个 `step_clock` 核对滞后点。改拟合窗或旧状态记录的滞后点与当前时钟不符时，从第一段重读。只存有低精度时间戳时，区间边缘的帧归属可能仍然不明。

`md_analysis_energy_table` 遇到 `xvg_metadata_conflict` 时，先按原始数据段拆分和核对表头。只有横轴冲突时，仍可查看所选列的数值摘要，`time_window` 留空。MSD 各滞后点共享时间原点，不能当作平稳能量样本估计有效样本量。

对均匀体相、三维周期边界和固定立方胞，在 `md_analysis_diffusion_from_msd` 增加 `finite_size` 可比较 Yeh–Hummer 流体力学项与候选 D 的量级。提交三根盒矢量（nm）、同态温度和有来源的切变黏度（mPa s）。返回 `additive_term_cm2_s` 和 `term_over_candidate`，候选 D 仍使用显式区间的原始 MSD 拟合。界面、变胞、非立方胞和分方向 MSD 需要相应的有限尺寸模型。轨迹太短或拟合区间超出时间支持时，先补数据，不外推修正后的扩散系数。[Yeh–Hummer](https://doi.org/10.1021/jp0477147)

```json mcp=md_analysis_diffusion_from_msd case=cubic_finite_size
{
  "time": [1, 2, 3, 4],
  "msd": [0.006, 0.012, 0.018, 0.024],
  "dimensions": 3,
  "time_unit": "ps",
  "msd_unit": "nm^2",
  "fit_start": 1,
  "fit_end": 4,
  "finite_size": {
    "geometry": "homogeneous_bulk_cubic_pbc",
    "cell_nm": [[12, 0, 0], [0, 12, 0], [0, 0, 12]],
    "temperature_k": 300,
    "shear_viscosity_mpa_s": 1,
    "viscosity_source_ref": "analytic test viscosity",
    "cell_source_ref": "analytic cubic cell"
  }
}
```

密度模式可在保留状态后追加 `residence_horizon_ps=2.5` 查询共同随访期限。分别读取各副本 `residence_at_horizon` 的 `restricted_mean_ps`、`administratively_censored` 和 `observed_follow_up_limit_ps`。多副本顶层 `residence_at_horizon` 在共同随访可用时按种子等权汇总联合层、壳层、氢键及条件物种状态，区间以种子独立和各副本删失机制为前提。任一副本缺随访支持时保留该种子编号，合计均值和区间留空。共同期限内没有退出事件时仅报告均值及对应状态，区间留空。重复查询不重新解码轨迹。

比较 `transport_fit_ps` 时，核对各块或种子的 `fit_support.survivor_lags_ps` 和 `cohort_lags_ps`。相同区间端点仍可能包含不同的实际滞后点。`different_lag_support` 时保留各自斜率，组合均值和区间留空；用共同观测网格重新分析后再比较。

双界面按电极分别传 `surface`，保留两侧法向和分箱。NaCl 与 MgCl₂ 分区共用 Cl⁻ 时核对 `packing_regions`、拓扑电荷、约束和生产段步号。声明了时间格的氢键网络提供 `hydrogen_network.elapsed`，多副本按副本等权汇总。块误差以块独立为前提。

查看分箱参考面自身的运动时，在 `joined` 或 `joint_density` 示例加 `surface_motion=true` 并保持 `stride=1`。`wrapped_fraction_endpoints` 给出周期内起止高度，`candidate_nonaffine_displacement_nm` 累加每步最短周期分数位移乘末帧法向盒高。`time_mean_displacement_nm` 和 `time_rms_displacement_nm` 按实际间隔左持积分，原点为首个保留帧。变盒时核对 `near_half_period_intervals` 及 `largest_step_fraction`，短间隔仍可能漏过整周期跳跃。不同副本或两侧电极分别查看结果。密度模式保存上一帧状态，重启重复帧通过原有身份校验后去重。参考面的运动和相对于该面的 C/N 分箱是不同观测量。

在 `charge_profile` 加 `electrode_atoms` 可查询一侧电极及其邻近层的电荷补偿。用覆盖该电极的 `edges_nm` 并核对 `compensation` 中实际纳入的电极原子数、所选电极和同一空间范围内其余原子的面电荷（e/nm²）。两种贡献都使用瞬时面积，各自平均后再计算带符号的补偿比例。电极原子超出范围或其面电荷平均接近零时，比例留空。按实际时长解释 `elapsed` 及 `elapsed_window.charge_profile`，整读的逐块补偿可用于检查差异。中性全盒与局部补偿是不同观测量；计算电势还需额外的边界条件与模型。

多副本 WHAM 使用现有 `windows`、`trajectory_windows` 或 `colvar_windows`。按副本连续输入完全相同的有序窗中心和力常数，每副本内中心递增。声明共同的 `reference_bin`。可选的 `blocks` 在每副本分别分块，块内覆盖也须连通。以下合成占据数用两个副本说明参考箱和区间。

```json mcp=md_analysis_bias case=replica_counts
{
  "edges": [0, 1, 2],
  "cv_unit": "nm",
  "temperature_k": 300,
  "reference_bin": 0,
  "blocks": 2,
  "contrast_path_bins": [0, 1],
  "windows": [
    {"center": 0.5, "k": 1, "samples": [0.5, 0.5, 1.5, 0.5, 0.5, 1.5]},
    {"center": 1.5, "k": 1, "samples": [0.5, 1.5, 1.5, 0.5, 1.5, 1.5]},
    {"center": 0.5, "k": 1, "samples": [0.5, 0.5, 1.5, 0.5, 0.5, 1.5]},
    {"center": 1.5, "k": 1, "samples": [0.5, 1.5, 1.5, 0.5, 1.5, 1.5]}
  ]
}
```

主 `pmf_kj_mol` 合并同窗样本。查看 `replica_uncertainty` 获取等权副本估计、逐箱贡献数和 Student t 区间。副本内的 `time_blocks` 给出分块区间。检查文件输入的 `effective_samples` 与自相关，并评估块长敏感性。缺箱时相应区间留空。窗覆盖不连通、参考箱缺失或数值未收敛时查看报错副本和块，核对对应来源、单位、重叠与选定的平衡后区间。相同合成占据数仅用于验收调用。

有明确研究容差时，在 `replica_counts` 示例加 `replica_pmf_tolerance_kj_mol`。各副本对齐同一参考箱后，检查 `replica_uncertainty.consistency` 的 `outside_tolerance_bins`（跨度超差）和 `missing_replica_support_bins`（仅部分副本有观测）。对照顶层 `empty_bins` 找出所有副本均无观测的箱。指定 `blocks` 后，看各副本 `time_blocks.contributing_blocks` 的逐箱计数；在所有副本中均有观测但并非每个时间块均有观测的箱列在 `missing_block_support_bins`。对应块间置信区间保持空值。

`status` 优先提示超差或缺少副本支持。即使跨度达标，仍可能返回 `insufficient_common_bins`、`unobserved_bins` 或 `missing_block_support`。`within_tolerance` 仅说明指定网格在已检查的层次上都有观测且跨度达标。判断收敛仍需核对各窗的有效样本、块长和独立重复。

`consistency.supported_bin_ranges` 给出副本跨度达标且各副本和已请求时间块都有观测的连续箱号闭区间，从零计数，周期首尾分列。`reference_interval.edges` 给出含参考箱的连续区间边界，仅剩参考箱时 `reference_interval` 为空。按不同块长、分箱及时间段复查。MBAR 合并求解前按总帧数乘以单套窗数加一所得的因子检查两百万项上限。

副本整段的 PMF 可以相互吻合，同时各自仍在漂移。对 WHAM 和 MBAR 的重复窗网格，指定 `blocks` 后查看 `replica_uncertainty.replicas[i].time_blocks`。每块先减该块参考箱的 PMF，再用 `span_kj_mol` 检查最大值减最小值，用 `last_minus_first_kj_mol` 看末块减首块的方向。若中间块变化后返回起点，后者可以为零。任一块缺箱时两项都留空。`replica_uncertainty.max_within_replica_block_span_kj_mol` 取各副本内跨度的最大值，要求每个副本的所有块都有观测。上面的 `replica_counts` 例中首末块相同，最大跨度应为 `[0, 0]`。参考箱的相对差恒为零。副本容差只约束整段副本间跨度，不能用 `reference_interval` 或 `within_tolerance` 宣称时间收敛。

`estimator=mbar` 使用各样本实际 CV 构建谐和偏置的约化能量，再将无偏权重归入指定 PMF 网格。要求同一温度、相同 CV 单位、共同的无偏 Hamiltonian 及连通采样支持。周期 CV 使用最短周期距离。检查 `weight_ess` 和时间序列诊断，权重 ESS 只衡量权重集中程度。该入口使用提供的样本，样本去相关与块长依据仍需独立提供。单次求解约化能量矩阵上限为 200 万项。`overlap_only` 可定位直方图缺口。MBAR 另报告 `state_overlap`，包括采样态重叠矩阵的谱隙及相邻窗双向重叠的几何均值，周期体系最后一项对应跨缝相邻窗。若谱隙在数值精度内为零，即使样本落入同一箱也拒绝报告 PMF。核对报错中重叠最弱的窗及其偏置强度，补充过渡区采样后重试。`contrast_bootstrap` 适用于 WHAM。以下两状态例的样本离箱中心 15°，MBAR 使用实际样本位置。[PyMBAR MBAR](https://pymbar.readthedocs.io/en/latest/mbar.html)

`md_analysis_free_energy` 用 kJ/mol 接收 A→B 正向功和 B→A 反向功，输出统一为 A→B。反向 FEP 可单独传反向样本。BAR 按两方向样本数比修正，并交叉报告正反向 FEP。可为按采样顺序排列且已选定平衡段的功启用 `decorrelate_work`。查看保留数与统计低效率。若选择连续原始功数据的 `blocks`，检查块独立性、双向重叠以及区间敏感性。科学资格字段保留 false。[PyMBAR 时间序列](https://pymbar.readthedocs.io/en/4.0.3/timeseries.html)

```json mcp=md_analysis_free_energy case=bar_bidirectional
{
  "method": "bar",
  "temperature_k": 300,
  "forward_delta_u_kj_mol": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  "reverse_delta_u_kj_mol": [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
  "blocks": 4
}
```

检查 `work_weight_diagnostics` 的权重有效样本量及最大归一化权重，定位被少数功值主导的 FEP。BAR 的 `two_state_overlap` 使用 PyMBAR 两态重叠标量，同向的重复采样仍需单独考虑。单向 FEP 与失败的双向交叉检查可以同时返回。此时使用 `bar_crosscheck_diagnostic` 定位需要补采样的证据。[PyMBAR BAR](https://pymbar.readthedocs.io/en/4.0.3/other_estimators.html)

用 alchemlyb 复核 TI 时，先按实际采样时间分块，再用各独立块均值构造对照。直接归并不等间隔原始点会改变积分权重。BAR 和 MBAR 对照时保持同一温度、状态和采样列顺序。alchemlyb 的 BAR 和 MBAR 也调用 PyMBAR，因此主要核验状态组织、符号与换算。[alchemlyb 估计器](https://alchemlyb.readthedocs.io/en/latest/estimators.html)

`method=ti` 可对 `lambda` 和 `dudlambda_kj_mol` 均值积分。需要误差估计时，改传包含实际时间和同步导数的 `ti_windows`。用每窗的 `time_range_ps` 裁去热化段，用 `max_sample_gap_ps` 拒绝穿越记录空档的积分。每窗按物理时长分块，边界内插后计算时间均值，再传播各窗方差。区间假定窗口彼此独立、块足够长，且不含积分离散误差。时间回退或分块样本不足时，修正窗口输入。只提供窗口均值时省略 `blocks`。以下非均匀示例的积分为 3 kJ/mol。

GROMACS `dhdl.xvg` 可用 `gromacs_dhdl_windows` 直接接入。对只有数值列的 TI 导出，每个窗口显式给出 `lambda`、`time_column`、`dudlambda_column` 和 `time_unit`，默认列号为 0 和 1，时间单位为 ps，导数按 kJ/mol 读取。下例使用两份构造的单导数列文件。

按列读取时，不同 λ 窗口不能重复使用同一文件的同一导数列。宽表可分别指定不同列。不要同时传导数数组和文件。原生 MBAR 在抽稀前按热力学状态顺序核对所选外态能量差序列（`selected_delta_h_sha256`）。同一状态下完全相同的非恒定序列即使改了文件头、列顺序、时间原点或副本名也会被拒绝。保留原始输出并核对随机种子、重启父段和采样区间。部分重叠和恒定序列需要另查来源，摘要不同不能证明独立。

原生 XVG 核对时间轴上的单一单位和能量轴的 `(kJ/mol)`，不要使用力或能量密度列。用 fs 记录时，9 fs 对应 0.009 ps，恰好落在时间窗端点的样本计入。若边界或单位不符，先回查原始轴标和导出选项，再检查各窗 `sample_count` 和分块是否足够。

```json mcp=md_analysis_free_energy case=gromacs_dhdl_ti
{
  "method": "ti",
  "temperature_k": 300,
  "blocks": 2,
  "gromacs_dhdl_windows": [
    {"path": "lambda0.dhdl.xvg", "lambda": 0},
    {"path": "lambda1.dhdl.xvg", "lambda": 1}
  ]
}
```

在已授权的集群工作区为每个 λ 窗准备独立的运行目录。生产 MDP 声明 `free-energy=yes`、`init-lambda-state`、λ 序列及 `nstdhdl`。分阶段入口在预览中返回 `alchemical_output`，按种子保存 `r<seed>_production.dhdl.xvg`，并与 EDR 一同列入回收清单。已有 TPR 的单任务可在 `artifact_names` 显式追加 `<deffnm>.dhdl.xvg`。提交前核对输出间隔及 `calc-lambda-neighbors`。生产阶段从检查点续算时必须保留已有 DHDL 文件，入口记录续算前字节数并拒绝续算后文件缩短，以防窗口数据被静默截断。计算停止时查看阶段日志、Slurm stderr 和已回收的产物，修正首个失败阶段后依现有检查点规则恢复。

从集群回收原始 XVG 后，给出 `gromacs_lambda_states` 和各文件的 `state_index`。状态索引按 GROMACS 运行输入顺序，向量数值和分量顺序与 XVG 显示的标签一致。工具核对温度、采样态和外态列，并保留文件 SHA-256 和实际时间范围。可用原生标记的单分量导数或完整的多分量导数接 TI。BAR 需要每对相邻窗两个方向的外态能量列，返回逐对估计和区间，跨窗总误差需另评共享样本的协方差。MBAR 需要每个采样窗都能回评所有状态，通常使用 `calc-lambda-neighbors=-1`。同温、同系综和相同压强设定下，每帧共同的能量基线在态间相消。核对集群各窗的拓扑、热力学条件和重启来源。 [GROMACS 2022 MDP 手册](https://manual.gromacs.org/2022/user-guide/mdp-options.html)

原生固定态 XVG 各窗口及续段需同温，按同一 λ 分量顺序标注。能量总轴必须是 kJ/mol；若单列图例另写 kcal/mol、eV 等冲突单位，按诊断中的文件、状态、系列编号和列号（时间列为 0）检查原导出，不自动替换或换算。

**直接复用多份固定态回执。** 在 `md_analysis_free_energy` 传共同的 `project_root`、`method`（ti、bar 或 mbar）、`temperature_k` 和 `gromacs_dhdl_collections`。数组每个元素只取一份回收结果的 `workdir` 和 `dhdl_inputs`，无需手改逐文件路径，也不要另传 `gromacs_lambda_states` 或 `gromacs_dhdl_windows`。每个目录只能对应一个状态，多种子时在该元素显式指定 `seed`。若仅部分种子可核实，原样保留 `dhdl_inputs.excluded_seeds`，即使只剩一个可用种子也须在该元素显式选择（如 `"seed":7`）。先核对回收状态及排除原因，不自动挑选幸存者；按状态和种子复查结果及 `analysis.json` 中的 `dhdl_exclusions`。局部分析不会把整批失败改成成功，也不能排除选择偏差。以各回执中完全相同的原生状态顺序计算，不按目录或 λ 值排序。默认使用完整记录，不自动删除平衡段。仅在有明确选择依据时，在每个元素中与 `workdir` 同级给出绝对时钟的 `"time_range_ps":[100,300]`，不改回执；可用 `expected_last_time_ps` 核对裁剪前末帧、`max_sample_gap_ps` 检查采样间隙。TI 对区间边界插值积分，BAR/MBAR 仅选区间内真实样本。`windows.csv` 分列记录源文件时间范围、请求范围与抽稀前的实测首末时刻。声明独立的重复 MBAR 采样仍走显式窗口入口。可出 `dhdl_report`，在 `windows.csv` 核对生产种子和绑定摘要。

**由固定态流水线回收。** 每个 λ 状态在独立工作目录用原生产参数调用 `md_engine_gromacs_run` 的 `collect`。普通项目的 `chem_compute_project_collect` 也可直接使用已验的输入与生产回执，XVG 相对本次返回的 `workdir`，无需再下载。如果输出有 `dhdl_inputs`，它是**单个状态**的一组窗口。两种入口均要核对最初 GRO 和 NVT 种子，先查 `interface_exclusions`；输入清单中的 MDP 摘要须匹配本次生产参数，TPR 须匹配回收摘要，XVG 须匹配该副本的输出清单。缺清单、启用 PLUMED、退火等情形不自动交接。回收摘要不等于本地已下载或已核对拓扑与哈密顿量。

把各目录原始 XVG 转到同一项目不同子目录后，用一份相同的 `gromacs_lambda_states`，合并各状态的 `gromacs_dhdl_windows` 列表，只在各 `path` 前加本地子目录，保留 `expected_sha256`、`production` 和 `production_binding_sha256`。给 `md_analysis_free_energy` 加 `project_root`、`method` 和实测文件声明的 `temperature_k`。工具逐份核对 XVG、状态编号、分量名及完整路径顺序；不拼接带此绑定的文件。TI/BAR 每态选一条，MBAR 只有在确认同态窗口确为独立重复后才分别补 `replica_id`，种子号本身不能证明独立性。

以 `time_range_ps` 裁去平衡段。均匀采样可选 `gromacs_decorrelate`，按每个副本中相关性最强的已记录导数或能量差下采样。查看 `sampling`，有需要时启用 `include_sample_indices` 回查原始数值行。独立的 MBAR 重复窗须提供不同 `replica_id`。同一重复的原生 XVG 续算文件放在同一窗口的 `continuations`，不能当作另一个副本。可用回收清单的 `expected_sha256` 和已核实的 `expected_last_time_ps` 检出文件替换和截短。查看 `missing_state_indices` 补缺窗，查看 `missing_target_indices` 补外态回评。纯回评态可显式列入 `gromacs_unsampled_target_indices`，以 `gromacs_dhdl.result_state_indices` 映射矩阵行列。

对原生 XVG 的 `expected_last_time_ps` 同时核对时间输出精度和末帧间隔，偏差达到最后一个间隔的一半时拒绝。按实际保存频率给出 `max_sample_gap_ps`。工具会计入相邻时间戳的存储舍入误差。若 `gromacs_decorrelate` 报时钟无法分辨或采样不均匀，回查各副本原始步号和完整记录，恢复精度或补齐断档后再分析。

```json mcp=md_analysis_free_energy case=gromacs_dhdl_native_mbar
{
  "method": "mbar",
  "temperature_k": 300,
  "gromacs_lambda_states": [[0], [0.5], [1]],
  "gromacs_dhdl_windows": [
    {"path": "lambda0.dhdl.xvg", "state_index": 0, "time_range_ps": [1, 6]},
    {"path": "lambda1.dhdl.xvg", "state_index": 1, "time_range_ps": [1, 6]},
    {"path": "lambda2.dhdl.xvg", "state_index": 2, "time_range_ps": [1, 6]}
  ],
  "include_sample_indices": true
}
```

**多段续算不必抄表。** 下例第 0 窗第一段用 ps，第二段用 fs，第三段恢复 ps。每一段都要有完整原生表头、相同温度、同一 λ 态和相同列定义，至少两行数据。首段和续段分别可给 `expected_sha256`；`expected_last_time_ps` 指合并后的终点。续段不写单位时沿用首段。每个续算窗口必填 `max_sample_gap_ps`，按保存频率核验所有段，先核验再裁时间范围。最多 128 段；合并后每窗最多 25 万行，所有窗口含重复记录合计最多 200 万个数值。

```json mcp=md_analysis_free_energy case=gromacs_dhdl_restart
{
  "method":"mbar", "temperature_k":300,
  "gromacs_lambda_states":[[0],[0.5],[1]],
  "gromacs_dhdl_windows":[
    {"state_index":0,"path":"initial.xvg",
     "continuations":[{"path":"more.xvg","time_unit":"fs"},{"path":"last.xvg"}],
     "max_sample_gap_ps":1,"time_range_ps":[1,6],"expected_last_time_ps":7},
    {"state_index":1,"path":"middle.xvg","time_range_ps":[1,6]},
    {"state_index":2,"path":"end.xvg","time_range_ps":[1,6]}
  ],
  "include_sample_indices":true
}
```

仅在时间与所有数值列完全一致时去掉跨文件重复前缀，冲突、重置或没有新增记录则停下核对原始输出。按合并后的时间序列做分块或去相关，不跨缺口补点。`gromacs_dhdl.windows[].segments` 记录各段哈希、去重数及原始数值行至合并行的对应关系。BAR/MBAR 可用 `include_sample_indices` 查看各段保留的零基数值行号，不计注释和表头。连续时钟不证明重启因果链，也不证明副本独立、平衡或自由能收敛。

**带走估计与诊断。** 在原生 XVG 请求中加入 `project_root` 即可用项目内相对路径，默认只读。要导出，再传 `execute=true` 和 `dhdl_report={"destination":"review","compact":true}`；目录须为新目录。保留 `analysis.json`、`manifest.json`、`windows.csv`、`estimates.csv`、`dhdl.png` 与可编辑的 `dhdl.plot.json`，完整矩阵和已请求的行号存入分析文件，紧凑响应不重复传大表。

TI 图用实际 λ 和时间平均导数；BAR 是相邻态对的差值，不能把每对误差独立相加。两者的误差棒仅在请求分块且可用时表示块均值的标准误。MBAR 以首个采样态为参考，按原生状态编号标出采样态和只回评的目标态，误差棒用 PyMBAR 的标准不确定度。`state-pairs.csv` 按原生编号列出所有矩阵元素和有方向的重叠，不把回评态当作连通证据。权重有效样本数描述权重集中程度，不等于按时间自相关估计的独立样本数。

原生 MBAR 的 `native_endpoints` 直接报告最后一个原生态减第一个原生态（不是最后矩阵行减首行），并给出该对的标准不确定度、采样标记和权重有效样本数。若端点仅回评，先检查采样支持，不能由采样态连通就断言端点可靠。紧凑报告也保留这些值。原生窗口的最弱相邻采样链 `weakest_adjacent_link_state_indices` 是实际状态号，`weakest_adjacent_link_row_indices` 才是矩阵行；若采样态为 0、2 而 1 仅回评，行 0、1 就对应状态 0、2。旧报告若没有这些行号字段，按 `gromacs_dhdl.result_state_indices` 手工映射。逐副本去相关信息见 `gromacs_dhdl.windows[].sampling`，权重有效样本数不等于独立样本数。

**向量 TI。** 按原生状态编号提交实际走过的 λ 路径，分量顺序与 XVG 副标题一致。下例先改静电，再改范德华；不按某一列 λ 大小排序。每个窗口都要有每个变化分量唯一且明示名称的导数图例（如 `dH/dλ coul-lambda` 与 `dH/dλ vdw-lambda`），列顺序可因窗口而异。全程固定的分量不参与积分。不要填单一的 `dudlambda_column`，也不能用未标记的总导数替代多列。

```json mcp=md_analysis_free_energy case=gromacs_vector_ti
{
  "method":"ti","temperature_k":300,"blocks":2,
  "gromacs_lambda_states":[[0,0],[1,0],[1,1]],
  "gromacs_dhdl_windows":[
    {"state_index":2,"path":"end.xvg"},
    {"state_index":0,"path":"start.xvg"},
    {"state_index":1,"path":"corner.xvg"}
  ]
}
```

每段取两端时间平均梯度的均值，点乘该段有符号的 λ 向量增量。查看 `uncertainty.active_components` 与 `segments`，或导出 `path-segments.csv` 和逐分量导数图。转角处同一窗口同时贡献两段，先在同一时间块内按两段合成权重合并各分量，再估计窗口间独立假设下的总误差；不能将分量或相邻段的误差当独立量相加。多条路径不一致时还要检查路径离散、采样和滞后。

原生 TI 和 BAR 都报告末态减初态的自由能差。以下反向窗口按 1 → 0.5 → 0 积分，核对 `result_state_indices`、`uncertainty.lambda_values` 和导数列 `derivative_column`。带状态标记的 XVG 需按原生方式读取，以免误把势能列当成导数。若导数标签与窗身份不符，检查原始 MDP 和文件来源，必要时重新导出。无状态索引的均值、`ti_windows` 和纯数值 TI 仍从最小 λ 积分到最大 λ。分块区间不涵盖 λ 网格误差，短轨迹只用于流程验证。[GROMACS 自由能积分公式](https://manual.gromacs.org/2022.2/reference-manual/algorithms/free-energy-calculations.html#equation-eqdela)

```json mcp=md_analysis_free_energy case=gromacs_dhdl_reverse_ti
{
  "method": "ti",
  "temperature_k": 300,
  "blocks": 5,
  "gromacs_lambda_states": [[1], [0.5], [0]],
  "gromacs_dhdl_windows": [
    {"path": "r3300_production.dhdl.xvg", "state_index": 0, "time_range_ps": [5.09, 30.08]},
    {"path": "r3301_production.dhdl.xvg", "state_index": 1, "time_range_ps": [5.09, 30.08]},
    {"path": "r3302_production.dhdl.xvg", "state_index": 2, "time_range_ps": [5.09, 30.08]}
  ]
}
```

```json mcp=md_analysis_free_energy case=ti_timed_windows
{
  "method": "ti",
  "temperature_k": 300,
  "blocks": 2,
  "ti_windows": [
    {"lambda": 0, "time_ps": [-1, 0, 0.5, 1.5, 3, 4], "dudlambda_kj_mol": [20, 0, 0.5, 1.5, 3, 4], "time_range_ps": [0, 4], "max_sample_gap_ps": 1.5},
    {"lambda": 1, "time_ps": [10, 11, 12, 14], "dudlambda_kj_mol": [4, 4, 4, 4]}
  ]
}
```

`method=mbar` 使用同温的无量纲约化势。前 K 行为采样态，列按 `sample_counts` 的状态顺序分组。可追加零自采样目标态，例如无偏态。可指定各态的 `equilibration_start_indices`，也可传与原始列一一对应的 `decorrelation_observables`。查询 `selected_input_column_indices` 时设置 `include_sample_indices=true`。权重有效量用于检查目标态的样本权重是否集中，时间序列有效量用于诊断相关性。PyMBAR 的协方差误差以保留样本近似独立为前提。若采样态在指定重叠阈值下失联，检查相邻态证据、补采样再计算。返回的 `identifiability` 诊断区分显式 `minimum_sampled_overlap` 失联、浮点数值底失联和数值不稳定，并给出最弱相邻窗及补窗建议。诊断阻断应保留为科学状态，不把零区间或零误差当作精确结果。[PyMBAR MBAR](https://pymbar.readthedocs.io/en/4.0.3/mbar.html)
`method=bar` 或同时给出正反向样本时，输出 `hysteresis_kj_mol` 和 `cycle_closure_kj_mol`。它们是正向 FEP 与反向 FEP 的差值，用来检查双向采样一致性，不能替代区间估计。只有在平衡、重叠和独立重复均已核对后才可解释为迟滞诊断。
用 PyMBAR 重叠矩阵检查采样窗口能否通过中间窗口连通。每条边取两个方向概率的较小值，必须高于 `minimum_sampled_overlap` 和浮点数值底。零采样目标态不参与连通判断。下面的对称双势阱算例中，首尾没有显著直接重叠，中间态覆盖两端，首尾自由能差为零。

```json mcp=md_analysis_free_energy case=mbar_bridge
{
  "method": "mbar", "temperature_k": 300, "minimum_sampled_overlap": 0.1,
  "sample_counts": [4, 8, 4],
  "reduced_potentials": [
    [0,0,0,0,0,0,0,0,80,80,80,80,80,80,80,80],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [80,80,80,80,80,80,80,80,0,0,0,0,0,0,0,0]
  ]
}
```

阻断时读取 `result.identifiability.status`。若为 `numerically_disconnected` 或 `disconnected_at_requested_threshold`，检查窗口间的断点并补采样。成功时若 `overlap_diagnostics.identifiability=weak_overlap`，说明按最大保留样本数的倒数这一经验参考检查时网络断开。应复核有效样本和误差，连通本身不能证明采样收敛。

```json mcp=md_analysis_free_energy case=mbar_targets
{
  "method": "mbar",
  "temperature_k": 300,
  "sample_counts": [4, 4],
  "equilibration_start_indices": [1, 1],
  "include_sample_indices": true,
  "reduced_potentials": [
    [0, 0, 0, 0, 1, 1, 1, 1],
    [1, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 2, 2, 2, 2, 2, 2]
  ]
}
```

OpenMM 的 lambda 窗口可把每个窗口的平衡坐标在所有 lambda 势函数上回评为无量纲 `u_kn=U_k/(RT)`，按窗口顺序拼接列并传 `sample_counts`。同一组坐标可同时形成相邻 BAR 的正反向功和每个窗口的 `dudlambda`，再分别调用 MBAR、BAR 与 TI。合并独立重复时只池化同态的约化势列；时间块 TI 必须保留各重复自身连续的时间轴，不能在重复边界拼接出伪连续序列。下面的参数只定义接口形状，实际调用须用 OpenMM 版本、温度、积分步长和源哈希交接的真实样本替换。

```json mcp=md_analysis_free_energy case=openmm_lambda_windows
{
  "method": "mbar",
  "temperature_k": 300,
  "sample_counts": [4, 4, 4],
  "reduced_potentials": [
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
    [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0]
  ]
}
```

`md_analysis_transport_properties` 接收定体积的平衡段。Green–Kubo 的黏度输入应为 bar 剪切应力，电导输入应为 e·nm/ps 总电流，使用 `volume_nm3` 和 `temperature_k`。用 `plateau_window_ps` 核对至少三个滞后点的积分均值、斜率和端点变化。改变区间后核对结果及各块的一致性。变体积记录应选择独立的定体积平衡段分析。[GROMACS 参考手册](https://manual.gromacs.org/current/reference-manual/special/viscosity-calculation.html)

Green–Kubo 结果中，按 `components` 查看每个滞后的 `running_estimate`（黏度 mPa·s，电导率 S/m）。完整曲线末行与 estimate 一致；用 curve_page 取中间页时不要把页末当作积分终点。`correlation` 和 `cumulative_integral` 是按 correlation_components 返回的原始自相关与未乘系数的时间积分，其单位分别见 correlation_units 和 cumulative_integral_units；六分量张量仅对 xy、xz、yz 乘 integral_to_estimate_factor。lag_pair_counts 是每个滞后配对总数，不是独立样本量。副本比较时 `replica_summary.running` 只对同一页同一物理滞后给出等权均值和逐点 SEM；平台均值的 SEM 由各副本平台均值估算，不能把逐点误差再平均。

Green–Kubo 要求等时间隔。输入一个剪切分量、三个剪切分量 xy/xz/yz，或按 xx/yy/zz/xy/xz/yz 排列的应力，黏度只取剪切项。电导率输入一个或三个方向的总电流 Σqᵢvᵢ，先还原任何已除体积的电流密度。每块至少 16 帧且能覆盖相同的积分区间，否则延长采样或缩短 `max_lag`。以下构造数据只核对单位。

```json mcp=md_analysis_transport_properties case=green_kubo_viscosity
{
  "method": "green_kubo",
  "property": "viscosity",
  "temperature_k": 300,
  "volume_nm3": 8,
  "observable_unit": "bar",
  "time_ps": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  "observable": [[-1], [-1], [-1], [-1], [-1], [-1], [-1], [-1], [1], [1], [1], [1], [1], [1], [1], [1]],
  "max_lag": 1
}
```

**已有压力张量文件。** 项目内能量 XVG 可直接送入黏度分析。要求 Time (fs/ps/ns) 横轴、明确的 bar 纵轴及各唯一一次的 Pres-XY、Pres-XZ、Pres-YZ 图例；按名称取列，不依赖次序，不用标量 Pressure 或转置项替代。核对是定体积平衡段、张量对称约定和瞬时采样频率；经时间平均的压力可能丢失短时关联，表头本身不能证明适用。

```json mcp=md_analysis_transport_properties case=gk_shear_file
{
  "method":"green_kubo","property":"viscosity",
  "project_root":".","shear_xvg":{"path":"pressure.xvg","window_ps":[2,7.75]},
  "volume_nm3":8,"temperature_k":300,"max_lag":6,
  "plateau_window_ps":[0.5,1],"curve_page":{"limit":8}
}
```

LAMMPS 项目不需要先转 XVG。生产段应固定盒、等间隔，且每行同时输出剪切压强和总体积，例如 `thermo_style custom step time temp pxy pxz pyz vol`（分析列用 `Temp`）。在 `md_analysis_transport_properties` 选 `method="green_kubo"`、`property="viscosity"`，给 `project_root`、经确认的 `temperature_k` 与 `max_lag`（1–1024，至少 16 个样本且滞后须短于样本数减一）。将下文 LAMMPS 项目返回的 `thermo_inputs` 作为 `lammps_shear`，多段可在其中加入 `lammps_restarts`、`production_start_ps`。不要再传 `volume_nm3`、`shear_xvg` 或信号数组。

核对 `shear_source`：`Pxy/Pxz/Pyz` 取同一行，real 的 atm 转 bar，metal 已为 bar；`Volume` 由 Å³ 转 nm³。检查每个生产阶段与续接边界，拒绝压浴、变体积、缺失分量及不等间距。输出的积分步长与压力保存间隔不同，不能按积分步长积分稀疏存帧。是否为瞬时压力、温度代表性与平稳性仍由用户核查；保留原始三分量结果，不把三个分量当作独立重复。可用同一 `gk_report` 保存逐滞后积分与图。

用 `md_engine_gromacs_run` 的能量分析明确选 `analysis_selection="Pres-XY Pres-XZ Pres-YZ"`（只给这三个具名项，顺序不限）时，使用 `analysis_result.transport_inputs`。将 XVG 回收进项目，调整 `shear_xvg.path`，另给 `project_root`、`method`、`temperature_k`、已确认的固定 `volume_nm3` 及相应取值窗口。分析检查实际表头和三列，不能用标量总压替代。对多个文件，把各 `shear_xvg` 对象原样放入各次运行的 `segments`，保留 XVG 与 EDR 摘要；同一 EDR 的不同时间导出要放在同一条运行，分到不同运行时不合算副本误差。不同 EDR 摘要仍不能证明母轨迹独立。仅回收单个流状态时没有此文件来源核对，仍需按原母轨迹记录。

shear_xvg 可给 expected_sha256。省略 window_ps 使用全部；显式区间按原文件物理时间（ps，含端点）选择，不外推。以 shear_source 复核原单位、零基列号、文件哈希及实际窗口。曲线默认返回前 128 个滞后，计算仍用全窗。Green–Kubo 不接受非均匀采样；若按 Einstein–Helfand 检查，改 method 为 einstein_helfand，去掉平台参数并给 fit_start_ps、fit_end_ps；非均匀时用明确的 lags_ps、max_sample_gap_ps 代替 max_lag。下述续段方式也可逐份传入压力文件；每段记录各自的 shear_source，不能把同一母轨迹的分段当独立副本。

**多份剪切文件一次复查。** 已有完整序列时，按母轨迹分组并按时间列出各段；不需手工拼接时间或传输回执，单个 run 也可。首段可短；每个 run 按接缝去重后须至少有 max(16, max_lag + 2) 个观测，max_lag 在 1–1024。达到下限只表示能计算，不代表平台收敛。每个接缝须严格连续，或只重复一条完全相同的末行；起点重置、缺口或重叠更多行时回查来源。各段可不同列序或时间单位，总数最多 64。逐段的 segments 给出文件摘要、累计帧数 total、实际追加 appended 和重复行数 boundary_duplicates。按全文件三列剪切量在截窗前计算 shear_history_sha256；不同 run 复用同一记录（即使改名、换列序、换时间单位或取不同窗）不给副本 SEM。每段都要用同一物理张量定义。仅检查观测值连续性，不证明模拟实际从同一检查点推进。

```json mcp=md_analysis_transport_properties case=gk_pressure_runs
{
  "method":"green_kubo","property":"viscosity","project_root":".",
  "temperature_k":300,"volume_nm3":8,"max_lag":6,"plateau_window_ps":[0.5,1],
  "shear_xvg":{"runs":[
    {"replica_id":"A","trajectory_ref":"run-A","segments":[
      {"path":"pressure.xvg","window_ps":[2,7.75]},{"path":"restart.xvg"}
    ]},
    {"replica_id":"B","trajectory_ref":"run-B","segments":[{"path":"other.xvg"}]}
  ]}
}
```

**用 LAMMPS 的实测速度计算电导率。** 已回收含 `dump frames all custom 5 a.dump id type x y z q vx vy vz` 的等间隔全体系轨迹时，优先直接传入项目分析给出的 `lammps_current`。这是待核对的读取参数，不是电流已经验证的结论。旧记录可复制项目返回的 `trajectory`、`native` 和 `expected_last_step` 并补全 `particles`。有续段时在 `continuations` 按时间列出各段这三项。`particles` 用核对后的体系总原子数，不能只传溶质或单种离子；需恒定周期盒、固定电荷且体系电中性。不用位置差分代替速度，不把压浴或只含位置的轨迹交给该入口。

若回执含 `prepared_fixed_charge_sha256` 请一并保留。按升序 ID 逐粒子核对类型与 data 中的静态电荷（六位有效数字，兼容普通文本 dump），再逐帧检查原始 q 不变；电流始终使用 dump 中保存的值，不从准备输入补值。未提供该字段的手工来源只验证轨迹内部一致性。同样中性的另一套力场不等价。

```json mcp=md_analysis_transport_properties case=lammps_current
{
  "project_root":".","method":"green_kubo","property":"conductivity","temperature_k":300,
  "lammps_current":{
    "trajectory":"a.dump","particles":2,"production_start_ps":0.08,"by_atom_type":true,
    "native":{"engine":"lammps_real","dt":2,"step_interval":5,"first_step":0},
    "expected_last_step":155,
    "continuations":[{"trajectory":"b.dump","expected_last_step":315,
      "native":{"engine":"lammps_real","dt":2,"step_interval":5,"first_step":155}}]
  },
  "max_lag":8,"curve_page":{"limit":0},
  "execute":true,"gk_report":{"destination":"review"}
}
```

`dt` 是积分步长，real 用 fs、metal 用 ps；速度分别从 Å/fs 或 Å/ps 转成 nm/ps，汇总为 e nm/ps 的总电流。分析前按 ID 排序，核对每帧的电荷和类型，同一步的续段边界需逐原子速度完全一致、位置相同或仅差晶格平移（`periodic_restart`）才去重。接受标准文本 dump 的正交或受限三斜周期盒，最多 32 段、累计五百万个原子记录和 25 万个去重时间点。检查 `current_source` 中的文件哈希、时窗、盒体积及单位，`by_atom_type` 是按 2–32 种原子类型（不是分子或示踪粒子）拆分，最多一百万条类型–时间组合；交叉项包含两个方向。也可删掉 `execute` 和 `gk_report`，选择 `method="einstein_helfand"` 并指定拟合上下界。合成短序列仅示范读取和换算，不能证明平台或收敛。

**使用普通项目回收。** 已通过原生项目准备的 `parameters.gromacs_pipeline` 可走现有 `chem_compute_project_collect`。默认回收额外带上各阶段的小校验单，不重复传输大轨迹。完成后先检查回收状态，再查看顶层 `interface_inputs`、`interface_exclusions`，启用生产热力学导出时还有 `thermo_results`。用回收结果的 `workdir` 作为本地分析根目录（轨迹给 `project_root`，热力学给 `path`），无需从文件名推目录，也不必重新回收或下载。旧目录、定制文件子集或缺准备记录时可能只有文件或部分可核实的输入；“已回收”不是每个种子都可分析。

对 XTC/TRR 的 `detail="msd"`，若返回 `md_msd_incomplete_block`，查看 `sampling` 中拼接去重后帧数、筛选后帧数和 `block_frames`。先核对生产轨迹、时钟、`discard_ps` 和 `stride`，不要把最小化步号当物理时间，也不要自动缩短分块。缺帧数只指凑齐一个块，不是可靠估计扩散所需的采样量。

**从 GROMACS 回收核对每个种子的坐标轨迹。** 检查 `md_engine_gromacs_run` 的 `operation="collect"` 返回的整体状态、各种子退出码和 `interface_exclusions`。仅用结果顶层 `interface_inputs`，不要用计划中的同名路径模板代替已核验的回收。它依赖原始 GRO、初始化种子的 NVT MDP、生产 MDP/TPR 的准备记录及生产 XTC/TRR 摘要。旧任务缺少相关记录时不能自动绑定。手工转移完整的输入 GRO 和各条轨迹到同一本地目录；将 `interface_inputs` 原样传给 `md_analysis_interface`，另给 `project_root` 和实际所需分析选项，例如 `detail="msd"`、`msd_directional={"mobile_atoms":[0]}`、`block_frames=50`、`msd_block_max_lag_frames=10`、`discard_ps=0`、`stride=1`（按体系选择原子和时长）。不要混用其他批次或去掉 `gromacs_binding`。文件核对包括种子号、原始 GRO 字节、采样时钟和完整轨迹；不证明平衡、独立或模型相同，排除的种子不能算作成功。

**逐种子保留 GROMACS 生产热力学数据。** 从预检到提交、续算和回收，在相同的 `gromacs_pipeline` 或 `pipeline` 中保留 `"collect_thermo":["Temperature","Pressure","Density"]`（也可选 `Volume`，默认不导出）。固定盒（无压耦合、无非零形变）的 EDR 不含 `Density` 或 `Volume`，此时生产导出和 NVT 平衡检查只选 `Temperature`、`Pressure`。密度可另查 NPT 段，不能当作生产段观测值。按生产段实际 `nstenergy` 选择采样间隔，工具不改 MDP。每种量从该种子的生产 EDR 单独导出带单位 XVG，记录 EDR、生产 MDP 和 XVG 哈希；这不是平衡段尾窗检查。`complete` 只复核，不重做导出。收集 `operation="collect"` 返回清单而非下载文件。检查整体状态、`replica_results` 和 `thermo_results`；缺失项见 `missing_terms`。即使 EDR 和 XVG 齐全，若输入 GRO、NVT 种子或生产 MDP/TPR 凭据不符，`reason` 会标明是哪一步无法核实；不可用的种子不给分析输入，也不能把不完整回收说成全部成功。

若生产已结束，只是 `gmx energy` 导出中断，先确认原作业已停止且保留了 `r7_production.thermo-pending`。沿用原目录、输入和 `collect_thermo`，换新 `deffnm`，例如设置 `"resume":{"7":"thermo","9":"complete"}`。逐个列出所有种子：7 只核验并补导未完成的 XVG，9 只复核，不启动 `mdrun`；漏列的种子会从头运行。旧任务没有待导出凭据、来源或已有结果不符时不能这样恢复。

**旧固定盒任务因缺列而中断。** 若动力学已经完成、待导出凭据完整，且用户同意只补提原来请求中实际可用的量，保留原始 `collect_thermo` 和 MDP。例如原选四项、只有种子 7 时，设置 `"resume":{"7":"thermo"},"fixed_box_omissions":["Density","Volume"]`。所有列出的种子都须是 `thermo`，省略项须与原选中固定盒没有的项完全相同，至少留下温度或压力一项。先预览核对 `thermo_plan.exports` 和 `fixed_box_omissions`，确认原任务已停，再换新 `deffnm` 执行。仅核验和补导，不再运行模拟；原始凭据保留。收集时沿用该参数，`missing_terms` 只指保留项，另报 `fixed_box_omissions`。用同一次收集的 `interface_inputs` 与 `thermo_results` 分析轨迹和热力学，短样本可诊断，不足以证明平衡。

将成功种子的 XVG 原样传入本地项目，取该种子 `thermo_results[i].thermo_inputs.Temperature`，加本地 `path` 即可调用 `md_analysis_energy_table`；其他指标同理，不需重填列名或摘要。**一次对照多个种子**：把完整 `thermo_results` 原样传给 `md_analysis_energy_table`（最多 8 项），配 `path` 和同一 `column="Temperature"`（或其他已导出的指标）；不再传 `gromacs_energy`。可选绝对起点 `production_start_ps`。需要文件时，加 `execute=true` 和 `thermo_report={"destination":"temperatures"}`，得到逐种子完整 CSV、独立曲线、可编辑图和 `analysis.json`。核对 `complete`、`excluded_seeds`、`gromacs_runs` 内的时间范围、行数和样本诊断。回收失败或未请求该列的项不入图；已声明成功但本地 XVG 缺失或校验失败则停下检查文件，不给替代数值。不要把种子当连续时间段拼接，不按种子号推定独立或跨种子自动合并。

**从 GROMACS 计划保留速度和对应拓扑。** 在 `md_system_preflight` 的 `parameters.gromacs_pipeline`、项目准备与 `md_engine_gromacs_run` 的 `pipeline` 中从一开始明确设置 `collect_current=true`。默认关闭，不改变 MDP 和既有脚本的回收量。只用于无偏、定胞生产段；NPT 平衡后生产应设 `pcoupl=no`，显式给出 `nstvout`。例如 `dt=0.002`、`nstxout-compressed=10`、`nstxout=5`、`nstvout=5`、`nstfout=0` 时，XTC 每 0.02 ps 记录位置，另从 TRR 每 0.01 ps 读取速度。`nstxout` 和 `nstfout` 必须是 0 或速度间隔的正整数倍，确保每个 TRR 记录有速度；速度样本 16–250000 条。采样间隔应按体系验证，不能把 XTC 当速度或以位置差分替代实测速度。

核对每个种子的 `current_plan`，收集和恢复沿用同一设置。先查 `current_exclusions`，种子不符、生产前记录的 processed TOP 与回收版本不符时即使退出码为零也不能接入。完整回收清单通过校验后，`replica_results[].trr_current` 指向同一生产段的最终 GRO、`grompp -pp` 预处理 TOP 与速度 TRR，含实际应保存的末步、时钟和三类文件的 SHA-256。收集清单本身不等于文件已下载；将这些文件置于允许的项目路径，在下例中用对应种子的整个 `trr_current` 替换示例对象，仅按落盘位置更新相对路径，不改哈希。`expected_files_verified` 只说明本地字节匹配该清单。TRR 没有原子标签，需核对同一全体系顺序、力场、电荷、时间交错和固定盒，解析失败时不要改用初始 TOP 或其他种子的 GRO 来绕过检查。

普通项目启用 `collect_current` 后，`chem_compute_project_collect` 也按生成时的输入记录核对生产 TPR、MDP、processed TOP 和各自输出。先检查 `current_exclusions`，再使用 `replica_results` 中已核对的项；`project_root` 用回收结果的 `workdir`。仅一项有效时用其中的 `trr_current` 单独计算，不把缺失的种子算作副本。

**多副本电导率与复审。** 同次回收 2–16 个已完成种子时，给 `md_analysis_transport_properties` 传 `method="green_kubo"`、`property="conductivity"`、`project_root`、`temperature_k` 和 `max_lag`（1–1024）。用 `trr_collection.replica_results` 直接接收上游的 `replica_results` 数组，不再传单个 `trr_current`。每个种子的文件必须在允许的项目路径，保留原文件哈希、时钟、末步和 `production_mdp_sha256`。逐种子处理，不在副本之间拼接电流。可另给 `plateau_window_ps`；比较同窗 Einstein–Helfand 时再加 `paired_helfand=true` 并保留至少三个实际滞后点。

默认只看各自曲线。确认同条件独立重复后，在 `trr_collection` 内加 `"independent_replicas":true,"trajectory_refs":{"7":"parent-a","9":"parent-b"}`（键是实际种子号，值是稳定的母轨迹标识）。不同种子号不证明独立；共享源、信号重复、条件或积分网格不符时不给汇总误差。显式给 `execute=true`、`gk_report` 发布，复查时传 `report.gk_saved`，不再传 `trr_collection` 或原轨迹。复查仅对原始存档的总电流积分与已保存的配对矩重选窗口，不从总量反推分组估计。

**用 GROMACS 速度轨迹计算电导率。** `trr_current` 逐帧读取周期 TRR 的原始速度（nm/ps），从对应 GRO 和已预处理的独立 TOP 复核原子顺序、逐粒子电荷及整体电中性。TRR 没有元素或原子名；仅当你确认它与这份拓扑同序且为全体系时传 `same_atom_order=true`。不要求坐标块，不从坐标差分猜速度；仅含坐标的 XTC、TRR 均不适用。下例是两段合成数据，每 5 步存一次速度，步长 0.002 ps，首尾有一处重合；短窗仅供单位核对。

```json mcp=md_analysis_transport_properties case=trr_current
{
  "project_root":".","method":"green_kubo","property":"conductivity","temperature_k":300,
  "trr_current":{
    "coordinate":"ions.gro","topology":"ions.top","paths":["first.trr","second.trr"],
    "same_atom_order":true,"by_molecule_type":true,"production_start_ps":0.08,"expected_last_step":315,
    "step_clock":{"dt_ps":0.002,"origin_ps":0,"max_step_gap":5,"first_step":0}
  },
  "max_lag":8,"curve_page":{"limit":0},
  "execute":true,"gk_report":{"destination":"review"}
}
```

最多 32 个分段、合并后 25 万条速度记录，边界允许一行步数、时间、速度及所存坐标一致的重叠。要求恒定盒和等间隔；TOP 不含 include、宏、虚拟点或扰动电荷。由所有粒子的实际部分电荷计算 Σqᵢvᵢ，不是除以体积后的电流密度，也不是仅对游离离子或分子质心求和。核对 `current_source` 的盒体积、步号范围、时钟、各段摘要和分子电荷。输出按 x、y、z 给出 S/m，温度由调用方确认；复核积分器的速度半步定义、采样频率、平衡与平台。只读检查时去掉 `execute` 和 `gk_report`。

可选 `by_molecule_type=true` 按 TOP 的分子类型分解，2–32 种，抽帧前合计不超过 100 万条类型和帧组合。检查 `current_decomposition`：同类型的电流先求和再算自相关，故各组 `contributor_auto` 已含同组不同分子的交叉项；`aggregate_cross` 包含不同组之间的两个方向。按 `statistic` 区分末端值或平台均值，并非逐离子自项。若用同一轨迹对照 Einstein–Helfand，改为 `method="einstein_helfand"`，去掉 `execute`、`gk_report` 与平台相关字段，加 `fit_start_ps`、`fit_end_ps`（例如本示例的 0.02、0.08）。该方法保留电流漂移，分解默认是拟合斜率，比较 S/m 时读取 `current_decomposition.converted`。两种估计来自同一批帧，不是独立副本。

Green–Kubo 可以用 `gk_stream_state={}` 从第一段开始。明确固定的 `max_lag`，保留返回的状态，下次只传相邻新样本，可带一个值完全相同的边界重复行。用 `stream_samples` 查累计及新增行数。状态保留跨段配对所需的边界信号与有限滞后矩，同一观测量、单位、温度和体积应保持一致。各独立种子单独续算。流式状态当前用于总信号端点或平台的估计。块误差和离子分解使用整段输入。发现时间缺口、旧段重写或状态损坏时，先恢复对应源和原状态，必要时整读重建。

建议从第一段起携带稳定的 `topology_ref`、`force_field_ref`、`method_profile_ref`、`sampling_ref`，并为每个流设置独立的 `trajectory_ref` 和字符串 `replica_id`。后两项绑定单条 Green–Kubo 流，后续也用于比较流式回执。以下示例可先原样运行，再从空状态加入这些标识重跑。续接时标识的值和是否提供都要保持一致。拒绝后改回原声明及对应信号，重用上一次成功的回执。版本 1 只记录了采样来源，可以按原有字段续读。需要补充其他来源时从首行重建。标识只核对调用方的声明，无法证明原始信号确实来自该组文件。

等间隔的 Green–Kubo 和 Einstein–Helfand 用完整时段估计采样间隔，按存储精度检查相邻间隔、累计时间和拟合端点。不能分辨相邻时刻时从原始步号和时间步恢复，避免直接平移或插值掩盖失帧。COLVAR 的 `time_unit` 对整个续段列表生效，fs、ns 在转为 ps 时保留原文本精度。程序在裁剪和统计前检查完整拼接时钟，包含复用的缓存行。时钟转换和采样判据更新后，旧分段缓存首次会重新读取。

续段报 `continuation_mismatch` 时按 `error.expected_fields` 核对回执、来源和边界样本。`error.details.next_action=restore_or_rebuild` 表示应恢复上次成功的回执及其配套输入，确实要更换力场、轨迹或副本时从第一段重建。不要重算摘要后强行拼接。

```json mcp=md_analysis_transport_properties case=gk_stream
{
  "method": "green_kubo",
  "property": "viscosity",
  "temperature_k": 300,
  "volume_nm3": 8,
  "observable_unit": "bar",
  "time_ps": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  "observable": [[-1], [-1], [-1], [-1], [-1], [-1], [-1], [-1], [1], [1], [1], [1], [1], [1], [1], [1]],
  "max_lag": 1,
  "curve_page": {"limit": 1},
  "gk_stream_state": {}
}
```

**直接比较已算完的 Green–Kubo 回执。** 每个独立副本各自用上例开始，首次即填不同的 replica_id 与母轨迹 trajectory_ref，续段保留原标识。取各副本最后的 `gk_stream_state` 原对象，按顺序组成 `gk_stream_states` 数组，交给原 `md_analysis_transport_properties`，另传 `method="green_kubo"`、property、temperature_k 和 observable_unit。无需重发 time_ps 或 observable，也不追加样本。受控模式仍传与回执相符的引用。

默认比较各流积分端点；若原来保存了足够滞后，可改用共同的 `plateau_window_ps`（至少三个滞后）复查平台。用 `curve_page={"limit":0}` 可只拿统计量。查 `replica_summary.lag_bounds_ps` 所用积分区间和 `plateau_lag_bounds_ps` 实际平均区间。回执损坏或绑定冲突时恢复原回执；缺少或重复母轨迹、副本标识，物理设置或滞后不匹配，或有效通量矩重复时保留逐流结果，不给合并 SEM。回执只存统计矩，不能单凭这些矩证明不同副本独立；同一母轨迹拆窗不能当独立副本。

**带单位的输运对照图。** 已有 gk_stream_states 或 shear_xvg 文件（单文件或 runs，显式 max_lag≤1024）时，可给项目根和 `"execute":true,"gk_report":{"destination":"gk-review"}` 发布到新目录；默认不写。单个未完成流先收齐原文件，或取多副本回执复查，不要把一段续算当作完整来源。报告保存全部计算滞后，`curve_page={"limit":0}` 只精简回复。核对 analysis.json 的实际平台与来源，green-kubo.csv 区分原始自相关、未换算积分、带单位运行系数和支持配对数。每个分量有独立 PNG 和可编辑 `gk-*.plot.json`；运行编号对应请求顺序，竖线是共同平台端点，仅可匹配的副本组均值有逐点误差棒。未通过平台判据也保留有符号曲线；作图不代表收敛或证明各向同性。

**单份数据核对两种估值。** 单次输入 `lammps_current`、`trr_current`、`lammps_shear` 或单文件 `shear_xvg`，可在 `method="green_kubo"` 下加 `"paired_helfand":true,"plateau_window_ps":[0.02,0.08]`（示例单位 ps；按数据另选），显式给 `max_lag`（2–1024）。不要另给拟合窗。比较 `paired_helfand.estimate` 与 `plateau.mean`，`estimate_minus_green_kubo` 是前者减后者，按分量与 `units` 读取，并非末点积分差、重复误差或收敛证明。查看实际 `fit_lag_bounds_ps`、支持点数、原点数及 `fit_support`。GK 扣除均值，EH 保留原始通量漂移；若净漂移导致二次增长，不应把拟合斜率解释为平衡输运系数。`gk_report` 同时保存 `helfand.csv`、`helfand.plot.json` 和 PNG，纵轴是积分通量增量的均方，不是输运系数。用 `gk_saved` 改选窗口时，默认仅重算 GK，原 EH 对照保留在 `recorded_statistics`，不能当作新窗结果。

**无需重读轨迹，另选 GK 取值窗口。** 已有单轨迹文件分析的 `gk_report`（一次只分析一个 `trr_current`、`lammps_current`、`lammps_shear` 或单个 `shear_xvg`）时，用 `md_analysis_transport_properties` 传 `method="green_kubo"`、原 `property`、`project_root` 和 `gk_saved.runs`。每行给出 `replica_id`、项目内 `analysis.json` 的 `path` 和原回复的 `report.file_sha256["analysis.json"]` 作为 `sha256`，不是 manifest 的哈希。最多 16 份、合计 32 MiB。不要重填温度、体积、最大滞后或原始信号。用 `plateau_window_ps=[0.75,1.5]` 等显式窗口重算描述性均值；不填则看原积分末点，不自动判定平台。先核对 `recorded_statistics`，原分块误差和电流分解只适用于原统计量。仍可给 `execute=true` 和新 `gk_report.destination` 出图，或用 `curve_page` 只回看部分点。

如果每份报告都保存了完整 EH 矩，复查时可另给 `paired_helfand=true` 和 `plateau_window_ps`，无需再给 `max_lag`。只重拟合总量，不能从总量反推原分组或分块误差。`paired-estimates.csv` 按请求顺序列出每份报告实际使用的窗口、估计和差值。仅在满足下方副本条件时，`replica_summary.paired_helfand.estimate_minus_green_kubo` 给出逐副本先相减、再统计的均值与标准误，不是两种方法标准误的平方和开根号。未存矩的报告可去掉 `paired_helfand` 单独复查 GK。

对于 `shear_xvg.runs` 或 `trr_collection` 生成的多副本报告，或已复查并另存的 `gk_saved` 比较报告，直接将 `report.gk_saved` 作为新的 `gk_saved` 参数。旧报告也可用 `gk_saved.ensemble` 给单个 `analysis.json` 相对路径 `path` 和对应 `sha256`，不再按副本拆表。单条多段剪切记录若给过 `replica_id`，也可直接传 `report.gk_saved`（内含 `runs`）；旧档或未命名的记录仍可按上文填写 `gk_saved.runs`。若档案已记录母轨迹，省略 `trajectory_ref` 即沿用，不能改填其他标识。把同一母轨迹的不同段另起名称也不能作为独立重复。工具检查各段实测范围、边界去重数、总样本数与积分曲线；每条使用原始副本和母轨迹标识，完整的旧平台统计与新计算分开。不从均值曲线恢复单个副本，也不支持缺原文件来源的纯流状态拼成的报告。

对照不同条件的多副本报告（也包括 OpenMM 的 `transport_inputs` 结果）时，把 2 至 8 个 `report.gk_saved.ensemble` 各加一个不同的短 `label`，放入 `gk_saved.ensembles`。例如比较稀溶液和浓溶液，取 `dilute`、`dense`，各 `path` 用共同项目根目录下相对路径，`sha256` 保留原值。合计最多 16 条曲线、32 MiB。工具按原生滞后点分别重算所选窗口，并保留各组同名种子。各组共用窗口须落在每份数据内，各自至少包含 3 个点；不插值、不跨条件计算平均或 SEM。只有每份都存过完整矩曲线才能一并复查 `paired_helfand`。另存后重开仍是条件对照，不能变成独立重复。

默认逐条复查。仅当确知是同一条件下的独立重复时，才给每行不同的母轨迹标识 `trajectory_ref` 并设 `gk_saved.independent_replicas=true`。同一轨迹裁出的多个时间窗仍是一个来源。已见来源复用、条件或积分网格不符，不给合并误差；未检出重复不等价于已证明独立。`replica_summary.sem` 是各副本取值之间的标准误，图中误差是逐滞后副本间标准误，均不是重叠时间原点的误差。

Einstein–Helfand 对通量做梯形积分，对所有可用时间原点计算平方增量均值。以 `fit_start_ps`、`fit_end_ps` 设定线性拟合区间，检查 `origin_counts`、`helfand_msd` 和 `mean_flux` 是否支持该区间。`fit_support` 报告最长滞后的原点数、对数斜率与两半区间的拟合斜率。最长滞后仅一个原点或拟合对区间敏感时，检查更长的独立序列及共同滞后区间。`fit_slope` 的单位为通量平方乘以 ps，给定体积时也输出 mPa·s 或 S/m。输入保留漂移，重叠原点存在相关性。`blocks` 在不相交序列块上复用拟合窗并给出描述性 t 区间，块长须覆盖同一拟合窗。电导可传 `current_contributors`，要求逐帧相加得到总电流。每条序列对应单离子时，自项与交叉项按离子分解。若按物种提供电流，物种自相关同时包含种内离子交叉项。以下常量电流示例的对数斜率为 2，用于复核二次增长诊断和单位换算。

```json mcp=md_analysis_transport_properties case=helfand_origins
{
  "method": "einstein_helfand",
  "property": "conductivity",
  "temperature_k": 300,
  "volume_nm3": 8,
  "flux_unit": "e_nm_ps",
  "time_ps": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  "flux": [[1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1]],
  "fit_start_ps": 2,
  "fit_end_ps": 4,
  "max_lag": 5
}
```

Einstein–Helfand 对不等间隔序列可指定从 0 开始的 `lags_ps` 和原始采样最长允许间隔 `max_sample_gap_ps`。每个滞后以观测帧为起点，对线性内插的通量积分。密采区域贡献更多起点，块按观测帧数划分，逐块核对拟合窗覆盖。拒绝的空档应以连续原始段恢复。Green–Kubo 仍使用均匀网格。若给出 `plateau_tolerance`，用对应输出单位比较指定区间内每个分量的峰谷差，保留独立收敛判断。用 `curve_page` 限制两个方法的曲线回包，可传 `limit=0` 仅取摘要。分页计算仍使用全部输入，各页应沿用同一信号与设置。

```json mcp=md_analysis_transport_properties case=helfand_irregular_page
{
  "method": "einstein_helfand",
  "property": "conductivity",
  "temperature_k": 300,
  "volume_nm3": 8,
  "flux_unit": "e_nm_ps",
  "time_ps": [0, 0.5, 1.2, 1.8, 2.2, 2.9, 3.4, 4, 4.6, 5.2, 5.8, 6.4, 7, 7.6, 8.2, 9],
  "flux": [[1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1]],
  "fit_start_ps": 0.4,
  "fit_end_ps": 1.2,
  "lags_ps": [0, 0.4, 0.8, 1.2],
  "max_sample_gap_ps": 0.81,
  "curve_page": {"offset": 2, "limit": 2}
}
```

独立种子可用 `replicas` 分别提交时间轴、通量和可选的实测定容体积。汇总对相同滞后支持、分量和单位的副本等权计算均值及描述性 t 区间。一个副本出错时，其他副本结果仍可读取。修正失败输入后复算整组。使用相同物理窗口与滞后网格复核 `different_lag_support_or_components`。下例的两个信号仅用于核对端点积分和分页摘要。

用下例核对重复输入时，可把第二个副本的 `observable` 换成第一个副本的完整序列。即使时间原点不同，`replica_summary_status=reused_signal` 仍会列出 `repeated_replica_ids`，保留单副本结果并省略组间区间。Einstein–Helfand 对 `flux` 同样检查。恢复独立轨迹后复算。序列不同也需另查共同母段、松弛和相关时间。

```json mcp=md_analysis_transport_properties case=gk_replicas
{
  "method": "green_kubo",
  "property": "viscosity",
  "temperature_k": 300,
  "volume_nm3": 8,
  "observable_unit": "bar",
  "max_lag": 1,
  "curve_page": {"limit": 0},
  "replicas": [
    {"id": "11", "time_ps": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
     "observable": [[-1], [-1], [-1], [-1], [-1], [-1], [-1], [-1], [1], [1], [1], [1], [1], [1], [1], [1]]},
    {"id": "19", "time_ps": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35],
     "observable": [[-2], [-2], [-2], [-2], [-2], [-2], [-2], [-2], [2], [2], [2], [2], [2], [2], [2], [2]]}
  ]
}
```

```json mcp=md_analysis_bias case=periodic_mbar
{
  "edges": [-180, -90, 0, 90, 180],
  "period": 360,
  "cv_unit": "deg",
  "temperature_k": 300,
  "estimator": "mbar",
  "contrast_path_bins": [0, 3],
  "windows": [
    {"center": -135, "k": 0.0003201747956468878, "samples": [240, 240, 240, 240, 240, 240, 120]},
    {"center": 135, "k": 0.0003201747956468878, "samples": [-120, -120, -120, -240, -240]}
  ]
}
```

`contrast_path_bins` 按顺序列出连续箱，可跨周期缝。输出终箱减起箱的自由能差和路径最大值减起箱的离散势垒。路径含空箱时势垒留空。区间用同一副本或同一时间块内的成对差值计算，按各块独立解释。势垒分辨率受反应坐标和分箱限制。

在同一观测帧上有两个反应坐标时，用 `surface.axes` 声明各自单位、网格和周期。数组外层按第一轴分箱，内层按第二轴分箱。`surface.windows` 支持同温、同一无偏 Hamiltonian 的可分离双轴谐和窗，每个 `k` 对应 kJ/mol/该轴单位²。求解在原始 CV 对上进行，输出两轴联合概率质量及按箱面积归一的 PMF。空格留空。报告 `state_overlap` 的谱隙和窗口矩阵，若窗口失联，按报错的窗编号核对二维覆盖与偏置强度。补窗后使用上次的 `colvar_segment_state` 重用未变的闭合来源，再重解耦合 MBAR 权重。缓存以 `{}` 启用，使用 `colvar_state_encoding="gzip_base64"` 可压缩跨会话回执。下次传完整对象；校验失败时恢复正确回执或传 `{}` 重读。窗口编号按输入顺序。

下例使用相同的显式平衡后时窗读取两列 COLVAR。续段可用 `continuations`，任一非周期 CV、周期等价值或 `rbias` 在重复时间戳不一致时都须先核对重启源。若已有 `V-c(t)`，可改用 `surface.reweight.colvar` 声明 `bias` 和 `energy_unit`。也可直接输入成对 `samples` 与 `rbias_kj_mol`，时间筛选限于文件来源。`weight_ess` 衡量权重集中，另查每轴时间相关诊断。声明 `blocks` 和 `surface.reference_cell` 可得到成对块区间，仍需验证各块独立、覆盖及平衡性。[PyMBAR FES](https://pymbar.readthedocs.io/en/master/fes_with_pymbar.html)

```json mcp=md_analysis_bias case=two_cv_surface
{
  "temperature_k": 300,
  "time_range_ps": [0, 6],
  "colvar_segment_state": {},
  "surface": {
    "axes": [
      {"name": "phi", "unit": "deg", "edges": [-180, 0, 180], "period": 360},
      {"name": "z", "unit": "nm", "edges": [0, 1, 2]}
    ],
    "windows": [
      {"center": [-135, 0.5], "k": [0.0003201747956468878, 3.457887792986388], "colvar": {"path": "left.colvar", "time_unit": "ps"}},
      {"center": [135, 1.5], "k": [0.0003201747956468878, 3.457887792986388], "colvar": {"path": "right.colvar", "time_unit": "ps"}}
    ]
  }
}
```

单套谐和窗也可用 `contrast_bootstrap={"draws":64,"seed":17}` 对 PMF 差和势垒做分块重采样。提供 `contrast_path_bins`、`reference_bin` 和至少 4 个完整连续块。各窗独立重抽整块，留住块内时间相关。检查有效样本量和块长敏感性，块间及窗口间独立性需由采样设计支持。少于 90% 的重采样结果支持某项差值时，该项区间留空。

在文件伞窗的首轮请求传 `colvar_segment_state={}` 开启分段复用。闭合文件的新增续段放入各窗的 `continuations`。添加窗口时提交更新后的完整有序中心列表，并沿用前次状态。多副本须为每个副本同时补齐相同窗格。查看每窗的 `reused_segments`、`duplicates_removed` 和 `effective_samples`。延长共同时间区间前核查每窗覆盖。更新后重新评估自相关、窗口重叠并求解 WHAM。状态损坏或超过样本预算时可从源文件重读。

同一中心和力常数的 COLVAR 窗若选中完全相同的有序 CV，重新分段、切换时间单位或按周期绕回也不能形成独立副本。出现 `reused COLVAR sample sequence` 时检查各段来源和分辨率。低分辨率下若序列碰巧相同，需补充原始精度或延长采样。直接给出的 `windows[].samples` 可用于计数算例，无法据此核实轨迹来源。

### 一维与二维 PMF 结果包

已有一维 WHAM、MBAR、rbias 或二维 `surface` 请求可直接加上 `project_root`、`execute=true` 和 `report`，不用再抄求解结果或单位。默认不写文件。导出要求 CV 单位明确，所有输入位于项目内，目标为父目录已存在的新目录。不能与仅检查重叠的 `overlap_only=true` 合用。下面演示两窗、首窗分段，替换成实际文件、网格、约束和共同平衡时段。k 的单位是 kJ/mol/nm²，文件时钟为 fs，筛选区间用 ps。

```json mcp=md_analysis_bias case=pmf_report
{
  "project_root": "/absolute/project", "execute": true,
  "report": {"destination": "pmf-report", "compact": true},
  "estimator": "mbar", "temperature_k": 300, "cv_unit": "nm",
  "edges": [0, 0.2, 0.4, 0.6, 0.8, 1.0],
  "time_range_ps": [0, 127], "blocks": 2, "reference_bin": 0,
  "colvar_windows": [
    {"path": "left.colvar", "continuations": ["left-next.colvar"], "center": 0.3, "k": 20, "cv": "z", "time_unit": "fs"},
    {"path": "right.colvar", "center": 0.7, "k": 20, "cv": "z", "time_unit": "fs"}
  ]
}
```

核对 `report.manifest_sha256` 与清单里的文件摘要。打开 `pmf.png`，一维曲线编辑用 `pmf.plot.json`，逐箱复查用 `pmf.csv`。图示为密度 PMF，最低值为零；空箱断线，CSV 留空。参考箱只用于相对差；区间针对等长块或副本差值的均值，不能直接当作图中曲线的误差条。`analysis.json` 的 `inputs` 保留求解输入，`result` 包含完整诊断。按输入顺序核对各窗 `sources` 中的哈希、去重、时间范围及可用的有效样本估计。重要性权重 ESS 不代表时间独立。短块示例不证明收敛。`compact=true` 只缩短回复；显式请求的续算状态仍随回复返回，不写入结果包。

二维示例沿用上方 `two_cv_surface` 请求，只添加相同的 `project_root`、`execute` 和 `report`。横轴为第一维，纵轴为第二维，按原始箱边界绘制，周期轴只展示声明的一周。颜色表示按面积归一的 PMF，最低值为零，白色缺格不插值。加号标记可选的差值参考格，不改变色标零点。二维没有折线编辑文件；重画时取 `analysis.json` 的 `result.axes` 和 `result.pmf_kj_mol[x][y]`，或读取 `pmf.csv` 中从零计的 x、y 箱号和各轴实际边界。缺格以 PMF 空值为准，不用四舍五入后的零概率判断。

```json mcp=md_analysis_bias case=periodic_colvar_cache
{
  "edges": [-180, 0, 180],
  "cv_unit": "deg",
  "period": 360,
  "temperature_k": 300,
  "time_range_ps": [0, 31],
  "colvar_segment_state": {},
  "colvar_windows": [
    {"path": "left.colvar", "center": -90, "k": 0.0001, "cv": "phi", "time_unit": "ps", "temperature_k": 300, "cv_unit": "deg"},
    {"path": "right.colvar", "center": 90, "k": 0.0001, "cv": "phi", "time_unit": "ps"}
  ]
}
```

同一 CV、时间窗、分箱和分块设置下，`sources[].histograms_reused` 标记已复用的窗直方图。未变化时间序列的自相关诊断可通过 `sampling_reused` 确认。改变数据的窗重新分箱并估计有效样本数。在窗口中声明实际温度和 CV 单位，有差异的数据用独立分析。若低于 `min_overlap`，按回执中的窗中心及实测重叠定位缺口。断开时回执给出各连通组的窗中心。补齐采样后带完整窗列表重试。

补窗前可在 `replica_counts` 示例加 `overlap_only=true`，分别查看各副本的连通组和弱重叠。用 `window_indices` 的零基索引定位原始窗或对应 `sources` 行。周期缝单独标记，`candidate_center` 是用于检查覆盖的几何中点，新增后仍须检验采样及力常数。`pmf_computed=false` 表明仅完成了重叠检查。若报 `free energy block`，按从 1 开始的块号定位分块覆盖不足，再检查同一窗内的平衡区间和相关性。[GROMACS WHAM 手册](https://manual.gromacs.org/current/onlinehelp/gmx-wham.html)

PLUMED 良调谐元动力学读取已经生成的 `rbias=V-c(t)`。使用 `colvar_segment_state` 复用已关闭的 COLVAR 段。一个续段可覆盖多段旧记录，逐段核对周期等价的 CV 和相同的时间、`rbias`。窗口延长后按新区间重新归一化权重。若源在读取期间变更，待文件稳定后用相同的有序路径重试。读 `weight_ess` 检查权重退化，再结合 `source.effective_samples` 查时间相关性。[PLUMED REWEIGHT_METAD](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_w_e_i_g_h_t__m_e_t_a_d.html)

`time_unit` 按文件填写，`time_range_ps` 始终用 ps，包含两端。换算时保留端点的浮点舍入误差范围。例如 0、350、700 fs 在 [0, 0.7] ps 内应有三条记录，检查 `source.samples` 与 `duplicates_removed`。续段缺帧时先补齐原始文件。仅凭均匀记录不能检出整条轨迹按固定倍数漏采，还要对照原始 PRINT 间隔和积分步长。

```json mcp=md_analysis_bias case=periodic_reweight_resume
{
  "edges": [-180, 0, 180],
  "period": 360,
  "cv_unit": "deg",
  "temperature_k": 300,
  "time_range_ps": [0, 1],
  "colvar_segment_state": {},
  "colvar": {"path": "meta.colvar", "cv": "phi", "bias": "metad.rbias", "time_unit": "ps", "cv_unit": "deg", "energy_unit": "kJ/mol"}
}
```

### 界面复验和恢复

OpenMM 本地双种子调用共用解析后的输入，每个种子独立构造积分器和 barostat。恢复时核对输入哈希、OpenMM 与平台、系统指纹、步骤时间及已提交输出哈希。新运行的 `equilibration.endpoint_evidence` 记录 NVT/NPT 末端温度、势能和体积。判断平衡还需温压与能量序列、漂移及有效样本。若某种子的检查点损坏，恢复其原始产物后重试，其他种子可继续复用。[OpenMM Simulation API](https://docs.openmm.org/latest/api-python/generated/openmm.app.simulation.Simulation.html#openmm.app.simulation.Simulation.loadCheckpoint)

无偏生产默认沿用 NPT。要在固定盒中测量，可在下方 `local_checkpoint` 的 `protocol` 中设 `"production_ensemble":"nvt"`，使用新输出目录。每个种子仍执行 EM、NVT、NPT；随后冻结该种子 `equilibration.endpoint_evidence.NPT.cell_nm`，保留热浴，关掉调压（`checkpoint_chain.barostat.status=disabled_nvt`），跨段续算也不再调盒。复核时用原设置和 `max_segments=0`，不可把旧 NPT 段接成 NVT。将 `thermo_inputs` 的 `column` 改为 `pressure_bar` 可查瞬时压力，但此时 `pressure_bar` 设定值只用于预平衡，生产图不画调压目标。先核对各副本体积，不同种子可能冻结在不同密度；单个末态不能证明达到平衡。距离伞窗仍只用 NPT。

用 OpenMM 做电流诊断时，从新目录开始，在 `protocol` 同时设 `"production_ensemble":"nvt","record_current":true`；固定部分电荷、整体电中性、不含虚拟位点。按 `output_stride` 直接从 LangevinMiddle 速度求全体系 Σqᵢvᵢ，`thermo.tsv` 追加 `velocity_time_ps=(step−0.5)×dt_ps` 和三个电流分量（e nm/ps）。不保存全量速度，不从位置 TRR 差分，也不是电流密度。只有完整生产段才返回 `transport_inputs`。原样传给 `md_analysis_transport_properties`，另填 `max_lag`（帧，至多 1024）；可在 `openmm_current.production_start_ps` 按绝对速度时间裁掉热化段。分析核对记录与 TSV 摘要，逐种子使用固定体积和温度设定值，无需再读二进制。查看同窗 GK 和 Einstein–Helfand 时另给 `paired_helfand=true` 及 `plateau_window_ps`；`execute=true` 与 `gk_report.destination` 保存完整曲线。上面的短控制例不足估算物性；先检查电荷模型、截断、热浴摩擦、采样间隔与平台稳定性，不把两种估计当成独立重复。

每个新段的 `context_restarted` 记录是否在该段起点新建上下文续算。`checkpoint_chain.status=verified_parents` 只核对检查点的父子关系。`barostat` 内的 `scheduled_attempts` 与 `continuous_attempts` 分别估计现有分段和连续生产时的调压尝试次数。旧段缺少记录时前者为 null。`no_production_attempts` 或 `shifted_schedule` 时查看 `interrupted_intervals_at_steps`。要复核压力采样，可在新目录让 NPT 及每次调用的生产步数均为 `barostat_interval` 的整数倍，并尽量在一次调用内完成生产。已有结果仍可作轨迹诊断。

对照 [OpenMM 8.6.1 的压强控制实现](https://github.com/openmm/openmm/blob/b399af4725573963b46d6c1083fdcf7a37615857/openmmapi/src/MonteCarloBarostatImpl.cpp)和[检查点实现](https://github.com/openmm/openmm/blob/b399af4725573963b46d6c1083fdcf7a37615857/openmmapi/src/ContextImpl.cpp)，新上下文可能重置调压相位和自适应体积步幅。即使尝试次数相同，`adaptation_unverified` 仍提示步幅恢复未验证。短轨哈希相同不能外推更长轨迹，`bitwise_continuation_verified` 保持 false。

用下方 `ideal_distance` 的第一个窗核对调压时钟。取种子 714，设 `nvt_steps=50`、`npt_steps=100`、`barostat_interval=100`、`production_steps=400`、`segment_steps=50`、`output_stride=5`。在四个独立目录内分别一次跑 8 段、每次 1 段、先 3 后 5 段、先 4 后 4 段。预期调压尝试次数依次为 4、0、3、4。本机逐段检查 `thermo.tsv`，第三组只在第 250、400、500 步观察到体积变化。其他体系可能拒绝调压提议，不能从体积未变反推没有尝试。

**刚性水最小化为什么仍报力过大？** `md_engine_openmm_run` 仍按原始最大原子力（kJ/mol/nm）与 `max_force_kj_mol_nm` 比较。拒绝时可读 `replicas[].minimization_diagnostic`：`max_relative_constraint_error` 是所有约束的最大相对长度误差。满足积分器的 `constraint_tolerance` 时，另列 `tangent_max_force_kj_mol_nm`。它逐分子用距离约束雅可比的行空间扣除法向分量，取允许方向的最大原子力（笛卡尔正交投影，非质量加权动力学力）。若仍大，先查接触和迭代是否充分；若仅原始力大，可能主要来自约束方向，不能据此直接放宽阈值、声明收敛或续跑。此诊断限最多 256 个同质量序列、同约束长度的三点正质量残基，各有完整三角形距离约束；混合约束、退化几何或大体系可无此项，缺项不等于零。

文本摘要也保留该诊断和 `next_action`。旧回执中若曾提示 `max_segments=0`，先看具体种子：最小化拒绝的种子没有生成可续算检查点；别重做已有检查点的其他种子。约束满足但切向残差仍高时，先查局部接触；如获授权，可在新目录保持原阈值和输入、仅增加最小化迭代预算作对照。切向残差小时先核查约束法向分量和原始力判据，不是放行。

以下两种子参数用于微型氩夹具。先用 `execute=false` 检查 `topology.topology_sources`，其中包含 OpenMM 实际展开的各级 include 及其 SHA-256。使用隔离目录的绝对路径后执行，并重复调用续跑。若报告某个种子正在运行，待该进程结束后再续算同一副本。若 include 的参数变化影响了系统指纹，恢复原文件后可继续原检查点。确认使用修订参数时，应在独立输出目录起算。注释变化会更新来源哈希，受力参数相同仍可继续。

多组分界面需保留每个种子的 `interface_inputs.openmm_binding`。见[续算、位点跟踪及裸态与吸附态配对示例](interface-pairs.md)。`site_tracking.representative_pair` 用显式分子图和原子身份从抽取帧中选择一个实际构型。

```json mcp=md_engine_openmm_run case=local_checkpoint
{
  "coordinate": "input.gro",
  "topology": "test.top",
  "output_dir": "output",
  "seeds": [11, 19],
  "export_final_frame": true,
  "execute": true,
  "protocol": {
    "temperature_k": 300.0,
    "pressure_bar": 1.0,
    "dt_ps": 0.001,
    "friction_per_ps": 1.0,
    "cutoff_nm": 0.8,
    "max_force_kj_mol_nm": 10.0,
    "em_iterations": 30,
    "nvt_steps": 4,
    "npt_steps": 4,
    "barostat_interval": 2,
    "production_steps": 16,
    "segment_steps": 8,
    "output_stride": 2,
    "platform": "CPU"
  }
}
```

`platform` 可选 `Reference`、`CPU`、`CUDA` 或 `OpenCL`，默认是 `Reference`。选择 `CPU`、`CUDA` 或 `OpenCL` 前通过 `md_engine_profile` 或本机探测确认平台可用。平台名称会写入运行身份和检查点链，续算时改变平台会被视为不同输入。CPU 运行最多使用 8 个线程，可通过正整数 `OPENMM_CPU_THREADS` 进一步限制。GPU 运行的数值差异需按同一平台的续算链解释。

`export_final_frame` 默认为 `false`。上例启用它，需要 ASE 和每个粒子明确的原子序数。若拓扑缺少原子序数或含虚拟位点，先核实真实原子映射，可关闭导出保留原生 TRR 分析。每个种子生产完成后核对末段帧数、末步、时间、坐标和晶胞。仅在 `replicas[].final_frame.status=verified` 时用 `path` 和 `sha256` 交接。ExtXYZ 的坐标和行晶格矢量从 TRR 的 nm 转为 Å，保留三向周期、原子顺序和原始映像；`md_step`、`md_time_ps` 和 `source_trr_sha256` 标明来源。可用 ASE 读取构型，跨胞分子按拓扑恢复后再截取。文件没有速度、能量和力标签，继续积分仍用原始检查点。

若后续还需要沿用 GRO/TOP，用下面完整的单种子示例（与上例平台不同，请使用独立目录；同种子、同协议和同目录可复用已完成的段）：

```json mcp=md_engine_openmm_run case=final_gro
{
  "coordinate": "input.gro", "topology": "test.top", "output_dir": "output",
  "seeds": [11], "execute": true, "max_segments": 2, "export_final_gro": true,
  "protocol": {
    "temperature_k": 300, "pressure_bar": 1, "dt_ps": 0.001,
    "friction_per_ps": 1, "cutoff_nm": 0.8, "max_force_kj_mol_nm": 10,
    "em_iterations": 30, "nvt_steps": 4, "npt_steps": 4, "barostat_interval": 2,
    "production_steps": 16, "segment_steps": 8, "output_stride": 2, "platform": "Reference"
  }
}
```

`export_final_gro` 默认关闭，限单帧 GRO 配套 TOP；不要求猜测元素。GRO 原子名整列须按序匹配 TOP 原名（如 OW/HW1/HW2）或 OpenMM 规范名。若仅规范名匹配，导出按已核对的 TOP 顺序恢复原生残基名和原子名（`label_source=resolved_top_replacing_openmm_aliases`），另存 `final.top.gro`，不改旧档；从已有完整检查点重调即可补导出。勿用 `-maxwarn` 绕过名字冲突。若有 `virtual_site_blocks`，相应速度列只是占位，不能当作实测速率；半步速度仅适用于正质量粒子。核对 `final_gro.status=verified`，用 `structure_inputs` 覆盖原请求的坐标和拓扑，**更换输出目录并设 execute=false** 复核新起点。保留原 TOP 与各级 include、核对 `topology_sources`。原生产段仍用原 `interface_inputs` 分析，不替换其拓扑或时钟。若文件冲突或固定列溢出会报告 blocked，保留检查点，不截断数字。

若要用末帧开始新的 GROMACS 计算，将 `structure_inputs.coordinate`、`structure_inputs.topology` 分别传给 `md_system_preflight` 的 `coordinate_ref`、`topology_ref`，并在 `parameters` 中同时给出 `openmm_check=true` 和 `gromacs_pipeline`。对本地路径的独立 GRO/TOP 文件对，核对 `pipeline.staging.engine_inputs.expected_input_identity` 与导出摘要，再将 `engine_inputs` 合入 `md_engine_gromacs_run` 的 `operation=preview` 请求。预览不会暂存或提交；项目准备前先把项目外的原件导入项目，含 include 的 TOP 须核对并另行暂存依赖。这不是延续 OpenMM 检查点。

**同一力场标签不代表同一模型。** 在上述预检的 `parameters.openmm_final_gro` 原样传入所选副本的 `final_gro`。检查 `identity.coordinate_matches_export`、`topology_matches_export` 和 `warnings`，而非只读 PASS。它们比较本地文件与所给回执的字节摘要，不独立认证旧回执。若只改了残基名也会改变 TOP 摘要；改动 LJ 参数后仍可合法重建，但不能沿用旧模型结论。没有可用的导出摘要时匹配结果为 null。核对 `identity.export_nonbonded_method`、`export_cutoff_nm` 和 `declared_nonbonded` 各阶段显式 MDP 选项；后者不是处理后的默认值。旧回执没记录原非键方案时保持未知，不能拿预检建模的 NoCutoff 替代实际运行设置。即使文件一致，也须核查处理后 TOP、TPR、约束和耦合；例如 CutoffPeriodic 改用 PME 不能把两段当同一条连续轨迹。

**非键设置究竟差在哪？** 在同一预检读 `identity.production_nonbonded_comparison`。它只对比所给导出与生产 MDP 的明确声明，未读 TPR。两边 `rcoulomb`、`rvdw` 的距离与导出截断同为 `same_value` 时，[OpenMM CutoffPeriodic 的反应场](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#coulomb-interaction) 与 PME 的静电处理仍为 `different`。核对 `export_reaction_field_dielectric`（仅反应场时比较 `epsilon-rf`）、`export_use_dispersion_correction` 和 [GROMACS DispCorr](https://manual.gromacs.org/2025.2/user-guide/mdp-options.html#mdp-DispCorr)。`same_family_only`、`same_switch_only` 分别只指同类方法、势能色散修正开关相同，不证明排除项、势移位、压力修正或实际能量一致。旧导出或 MDP 缺字段时 `unknown` 不等于关闭；请另查处理后输入和实际 TPR，不用预检默认值补空。 若已有两侧原生结果，可[只读对账同一帧的势能和力](single-frame.md)。

按 [GROMACS GRO 约定](https://manual.gromacs.org/2022/reference-manual/file-formats.html#gro) 保留输入残基号与原子号，保存末步晶胞及坐标（nm，分辨率 0.001）、检查点速度（nm/ps，分辨率 0.0001）。标题时间对应坐标；[LangevinMiddle](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.LangevinMiddleIntegrator.html) 返回半步速度，不是整步速度。新 OpenMM 运行最小化后重新生成速度，从零计时。跨引擎使用前复核半步约定、约束、偏置、温压耦合及参数并重编 TPR；这不是连续重启或无损交接。只核查（max_segments=0）或选择部分种子推进时，两种导出均须关闭。

已完成的同一运行可开启导出重调，无须重新积分。`max_segments` 默认每种子每次新算一段。`execution_performed` 表示本次启动了最小化或积分，`execution_completed` 表示所有种子已跑完，`files_written` 表示本次写入了检查点段或构型。只补导出时可见 `false / true / true`，再读同一结果则为 `false / true / false`。若 `complete=true` 且 `final_frame.status=blocked`，按诊断检查环境和同名文件，程序保留原文件。核实来源并解决冲突后复用原参数重试。若检查点本身损坏，先恢复原始段及对应记录。

转为周期结构起点时，调用 `structure_convert_with_ase`，把已核验的 `final_frame.path` 传给 `input_path`，指定 `input_format="extxyz"`、`frame=0`、`output_format="vasp"`，用尚不存在的 POSCAR 绝对路径作为 `output_path`。回读并逐项对照元素顺序、晶胞和笛卡尔坐标。混合体系正式建模前还需核对元素分组、赝势顺序及原子映射，重新设置约束、电荷和自旋。

- 在 `parameters.packmol.components` 中，固定电极使用 `fixed=true`、`count=1` 和已定位的 PDB。流动组分可指定 `z_nm=[lo,hi]`，按接触留边前的区域几何体积取整。对照区域浓度 `region_mol_L` 和整盒浓度 `nominal_mol_L`。Packmol 盒为正交盒。记录版本和线程数；Packmol.jl 100.4.0 多线程混盐装箱若报 NaN，可保留同一种子和几何约束，在空目录备齐模板后用 `JULIA_NUM_THREADS=1 packmol < packmol.inp` 重试，仍需复核坐标与最小间距。即使 editconf 或 grompp 返回成功，坐标也可能含 NaN；若报 `nonfinite GRO` 或 `INVALID_GRO_NUMBERS`，核查初帧坐标、速度与盒，回到上游修正，不补零。固定块或分层装箱时请保留 `conversion_argv` 的 `-noc`，避免 editconf 重新居中。已有倾斜 GRO 可单独配合 TOP 和 `parameters.cutoff_nm` 核验最低盒高、约束和力场类型。查看 `atom_blocks` 的零基起点和不含终点的索引范围。

#### 已知模型的纯水 GRO 缺 TOP

有匹配的 TOP 时优先复用原件。只有来源记录明确为 OpenMM 内置 `spce.xml` 或 `tip3p.xml` 的刚性纯水，且要从坐标新起算时，才用 `md-engine` 的 `md_engine_water_topology`。不可凭原子名或几何选择模型。混合物、重氢、虚拟点、其他参数集或未知来源须恢复原拓扑或另行参数化。

```json mcp=md_engine_water_topology
{"coordinate":"final.gro","model":"spce.xml","destination":"water-inputs","discard_velocities":true}
```

先预览，换成实际路径和已知模型。仅接受单帧正交周期盒，逐分子依次为 O/H1/H2 或 OW/HW1/HW2。检查分子数、晶胞、源摘要和模型版本。按最小镜像核对 O–H 和 H–H，容差 0.002 nm 覆盖 GRO 三位小数舍入，不证明模型身份或不存在分子间重叠。输出使用安装版 OpenMM 的质量、电荷、LJ 和刚性约束，按 [GROMACS TOP](https://manual.gromacs.org/2025.2/reference-manual/topologies/topology-file-formats.html) 写 SETTLE 与分子内排除。含速度时须明确同意丢弃，不能把半步速度当作续算状态。

授权写入时加 `execute=true`，在证据根下新建目录，不覆盖已有文件。将返回的 `preflight_inputs` 原样传入 `md_system_preflight`，核对两文件摘要；可在其 `parameters` 增加实际 `cutoff_nm`、`gromacs_pipeline`。检查 grompp、能量最小化、速度初始化、平衡及生产统计，文件检查通过不代表可直接产出科学结论。

#### 比较已保存的生产时序报告

没有原始轨迹或大表时，可用 `md_analysis_energy_table` 对照 2–6 份先前 `thermo_report` 中的 `analysis.json`。把 `path` 指向项目根；`thermo_saved` 的每项给简短唯一 `label`（如 `npt1`）、相对 `path`（如 `review/analysis.json`）与对应的 `sha256`（取 `report.file_sha256["analysis.json"]`，不是清单摘要）。`column` 选 `temperature_k` 或 `pressure_bar`（OpenMM、LAMMPS、GROMACS），也支持 `volume_nm3` 和 `density_kg_m3`（OpenMM、LAMMPS、GROMACS）。各报告必须已经分析该量，不能直接混比能量零点或每原子与总量。

读 `series` 中每条时序的原始时窗、均值、有效样本数和考虑自相关的均值标准误；缺估计不是零。加 `"execute":true,"thermo_report":{"destination":"contrast"}` 写出逐条 `means.csv`、可编辑散点与 PNG，同一组各点横向错开以免遮挡，误差棒仅表示该条时序的标准误。`conditions` 给原报告均值和对首份报告的描述性差值；OpenMM 原报告中的跨种子标准误单列。不同时间窗可来自同一轨迹，不能计作独立重复，不能重切时窗、合并样本或由差值断言显著。核对系综、体系大小及引擎的压力与温度定义。

若原始轨迹已离线、各份报告的截断时间不同，增加 `thermo_window_ps=[10,50]`，将每项 `thermo_saved` 换成归档 `manifest.json` 的路径及其 `manifest_sha256`。报告目录内还需原有 `analysis.json` 和 `dynamics.csv` 或 `seed-*.csv`（单表不超过 64 MiB 和 25 万行）。此时 OpenMM 可从同份报告重新选取已留存且带单位的温度、压力、体积或密度列，例如把原温度图的 `column` 改为 `pressure_bar`；`conditions[].original_column` 保留原绘图列。区间默认按绝对模拟时间 ps、两端包含，不恢复原报告已舍弃的行，每条轨迹至少两点。核对实际首末时间及从零起的 `first_data_row`、`last_data_row`。均值按本身采样点等权，缺帧不插值，不把两条曲线对成逐点差；自相关误差重新估计，副本误差只在同一 OpenMM 报告内另算。无论是否重选窗口，`conditions[].shared_source_with` 标记共享逐条回执、LAMMPS 日志、GROMACS XVG 或已记录 EDR 哈希的其他条件。共源不代表时间窗重叠；未标记也不证明独立。

从 `thermo_results` 生成的 GROMACS 多种子报告也可按上面两种方式传给 `thermo_saved`（例如原生列 `Temperature` 在比较时选 `temperature_k`）。每个有效种子单独出点；重选时间窗时需要各自的 `seed-*.csv`，不读原 XVG。条件内的 `excluded_seeds`、`shared_seed_sources` 标出未纳入的种子与已知同源；不返回合并均值、相对该组的差值或跨种子 SEM，数值见 `series`。

各条记录绝对时钟不同时，可在同一请求加 `"thermo_window_origin":"first_retained"`。例如 `"thermo_window_ps":[0,10]` 取每条原报告首个留存观测起的 10 ps（含端点），不必手工改时间或重新读轨迹。核对逐条的 `first_retained_ps`、换算的绝对请求窗 `requested_absolute_window_ps`、实际绝对起止 `start_ps/end_ps` 和实测相对起止 `observed_elapsed_ps`。原报告舍弃长度可不同，首个留存观测并非已平衡点；相同相对窗不证明不同条件可比。

#### 复核 GROMACS 生产段的能量和温压

使用 `md_engine_gromacs_run`（`operation=analyze`、`analysis_kind=energy`，三列剪切压强交接见 `transport_inputs`）成功后，先回收 `analysis_result.output_path` 的原始 XVG，再把 `analysis_result.thermo_inputs` 传给 `md_analysis_energy_table`，补上本地项目根 `path`。如果使用数字、组合或非标准菜单选择，须另给单个支持的 `column`；命名选择也须与实际图例、单位一致。移动到项目子目录后只调整条目中的相对路径。工具会核验 XVG 的 `expected_sha256`；`source_edr_sha256` 留存上游 EDR 来源，不代表重新读过 EDR，也不表示远端文件已自动下载。

同一条轨迹先后回收的 `gmx energy -xvg xmgrace` 文件，在 `md_analysis_energy_table` 用 `path` 指定项目根、`column` 给准确图例，例如 `"column":"Potential","gromacs_energy":[{"path":"part1.xvg"},{"path":"part2.xvg"}],"production_start_ps":1.0`。可为每段加 `expected_sha256`。纵轴单位取自文件标注，时间轴 fs/ps/ns 统一为 ps。支持单一物理单位的文件：Potential、Kinetic-En.、Total-Energy、Conserved-En.、Enthalpy（kJ/mol），Temperature（K），Pressure（bar），Volume（nm³），Density（kg/m³）。混合单位建议按量分别导出；不猜测无图例的 `-xvg none` 表。

最多 32 段共 25 万个去重记录。按原时钟顺序，一条相同时间且所选列相同的边界记录仅计一次，不能拼接重置时钟、重复区间或独立重复。`production_start_ps` 是含端点绝对时刻。显式加 `"execute":true,"thermo_report":{"destination":"review"}` 写入新目录。读 `dynamics.csv` 中的段号、原始数据行号（均零基）、原时间、ps 和选择标记；`analysis.json` 保留来源哈希与时间单位。不等间隔只按实测行等权汇总并用散点展示，不填缺口或给自相关误差。采样统计取全部选中记录，长图保留分组极值；均匀存帧不证明已平衡或检查点连续。

#### 从 LAMMPS 项目回收生产时序

已准备并回收日志的线性 LAMMPS 项目，可把分析结果里的 `thermo_inputs` 整体传给 `md_analysis_energy_table`。不修改运行目录。逐份核对 `log.lammps`，解析器读取同次校验生成的私有临时快照（最多 32 MiB，解析后清理），不依赖文件时间戳判定内容。核对文件摘要与准备时记录的时间步、单位、阶段范围；不重读 dump 或重启二进制。旧版没有分阶段归一方式记录的准备计划不会生成交接参数。没有交接记录时仍可用 `lammps_final_step`、`lammps_units` 单独检查日志分段均值；不能由 dump 输出间隔反推积分步长。另核对 stdout 和 stderr 中有无引擎错误。

- 只拼接声明 dump 后的各个 run，排除此前的最小化、预热。若后续项目明确从 restart 续算，把各自的 `thermo_inputs` 按顺序放进首份请求的 `lammps_restarts`（最多再接 15 份，所有日志共不超过 32 MiB）。各段选同一列 `column`，例如 `Press`、`Temp` 或 `TotEng`。要求同一单位制、固定积分步长、阶段端点吻合且相邻边界实测值一致，公共端点只计一次。无法核对时分开分析；边界一致不证明重启链真实连续，也不构成独立副本。
- 三维全周期 `read_data` 项目，可在 `thermo_style custom step time temp vol density` 记录整盒体积和密度。使用含 `periodic_3d=true` 的交接参数，取 `column=Volume`（Å³ 转 nm³）或 `Density`（g/cm³ 转 kg/m³）。仅用实际日志中的测量值，不从平均体积倒算。二进制 restart 可恢复不同维度，裸日志、未核定维度或非周期边界不提供此换算。
- 使用原始整数步号，零步对应 0 ps，`real` 积分步长按 fs、`metal` 按 ps。可传绝对 `production_start_ps`（含端点）。压强换算为 bar，温度 K，能量 kJ/mol，保留是否按原子归一。均值按实测行等权；非均匀时钟不给等间隔采样诊断，不补点。
- 默认只读。额外给 `"execute":true,"thermo_report":{"destination":"review"}` 才写入首份运行目录下的新目录。查看 `dynamics.csv` 的原值、换算值、`selected` 与阶段号，和 `analysis.json` 的 `stages`（零基对应日志和原表序号）。`thermo.plot.json`、`thermo.png` 显示选中记录，非均匀时只画散点；超 1024 点时仅显示首尾和分组极值，CSV 与统计仍使用原始记录。

#### 复核 OpenMM 生产段温压和能量

无偏运行的全部种子完成、检查点父链齐全时，直接把 `md_engine_openmm_run` 返回的 `thermo_inputs` 作为 `md_analysis_energy_table` 参数。旧输出可按原协议 `execute=true,max_segments=0` 核验后取回，不再积分。分析只读对应运行目录的逐段 `record.json` 和 `thermo.tsv`，核对种子、父链记录、各行步数、时间和文件哈希；不重新读取 TRR 或检查点二进制。不要将普通 TSV 单表统计当成多段回收。

周期体系可取 `column=density_kg_m3`。使用含 `total_mass_da` 的新版 `thermo_inputs`（旧项目按上方 `max_segments=0` 获取），按每帧模拟总质量除以整盒即时体积，再对密度取平均。质量沿用 System 的同位素或力场赋值，不等同于实测物理质量；不是溶剂局部或可达体积密度。非虚拟零质量固定点或非周期体系不提供此量。NVT 各种子体积固定，恒定密度不代表已有独立波动样本。

默认按引擎报告的自由度将动能换算为 `temperature_k`（无正自由度时默认势能）。也可改 `column` 为 `pressure_bar`、`potential_kj_mol`、`kinetic_kj_mol` 或 `volume_nm3`。需要截去已判定的初始过渡时段时，传 `production_start_ps`，按包含预热的绝对时钟选取不早于该值的生产记录；不自动选平衡段。检查每副本实际步数和时间范围、各列 `means` 与所选列后半减前半的差值（奇数行跳过中点）。各种子等权，`replica_sem` 是副本间差异。单次运行的 `sampling_diagnostics` 沿用能量采样诊断，少于 32 行不估计时间相关 SEM；两者都不是收敛证明。

**温度偏离设定值时如何继续？** 先分清 `equilibration.endpoint_evidence` 的 NVT/NPT 末点和生产记录。逐种子核对 `target_temperature_k` 与 `selected_segments[].means` 中的 `temperature_k`、`density_kg_m3`（有质量依据时），检查实际入选步号、时间和行数。例：双水示例若预热 8 步、生产每 8 步一段、每 2 步存一帧、步长 0.001 ps，`production_start_ps=0.014` 只保留首段最后两行和次段四行；全窗统计按保留观测等权，不能等权平均这两个段均值。`segment_count` 是原生产段数，`selected_segment_count` 才是有入选观测的段数。同一种子的相邻段不是独立重复。均温偏离或短序列缺误差都不是自动改温控参数的理由。若原计划未完成，核对检查点和剩余步数，按已授权的原协议续跑；若已完成，重复提交不延长生产，先核对模型、预热、盒体与采样长度，若需更长协议另用新目录，不修改旧回执。

需要可复核的温压曲线时，额外加 `"execute":true,"thermo_report":{"destination":"review"}`。只写运行目录下新的非种子子目录，默认不写。每种子 CSV 保留所有生产记录，`segment_index` 从零起，对应 `selected_segments` 中的原段号；`recorded_time_ps` 是原表时间，`time_ps` 由已核验的步数时钟换算，`selected` 标示统计所用时窗。`thermo.plot.json` 与 `thermo.png` 显示所选列；温度、压力的水平线是协议设定值，不是实测均值。每种子超 1024 点时图中只显示首尾和按时间分组的原始极值，完整 CSV 与统计不抽点。用 `manifest.json` 核对文件哈希。

#### OpenMM 多副本直接计算溶剂质心 MSD

对无偏 GRO/TOP 运行，保留原 `md_engine_openmm_run` 的输入、协议和种子，在请求中加入 `"msd_handoff":{"molecule_type":"SOL","block_frames":4,"msd_block_max_lag_frames":3,"fit_ps":[0.002,0.006]}`，名称必须是 TOP 中真实的 `[ moleculetype ]`，不是 GRO 残基名。这里假设每 0.002 ps 存帧，极短窗只用于检查交接。这里的 `fit_ps` 仅请求均值斜率和对数指数诊断，不直接给出扩散系数；省略即不拟合。每块的分子数乘帧数不超过 16384。仅支持正质量、由实际键或约束连通的完整分子。

1. `execute=false` 检查 `msd_plan.molecule_blocks`：全局起始索引、重复数、分子内零基键和实际粒子质量（Da）。四点水的 `virtual_sites_local` 为零基虚拟位点，保留其原始序号但不计入质心质量。不要按元素名猜质量。对不超过单帧抽取上限（50,000 粒子）且 TOP 全部显式声明原子序数的体系，保留交接中的 `topology_symbols`。抽帧时按全局顺序核对 OpenMM 原子序数摘要，不能靠 GRO 的 AR、NA 等名称推断元素。缺项时不猜，也不能从摘要反推。
2. 只核验已有段时改为 `execute=true, max_segments=0`，禁用末帧导出且不传 `advance_seeds`。核验并读取检查点，不重新最小化、积分或追加段。新运行也可一开始就传 `msd_handoff`，全部副本齐备后才返回 `analysis_inputs`。
3. 把 `analysis_inputs` 原样交给 `md_analysis_interface`，不要把分块模板逐副本展开。核对各副本 `openmm_binding.status`（核验轨迹和时钟，不认证手工改过的选组），检查 `msd_comparison` 的分子数、误差、滞后支持和有无扩散区间。此处使用全部生产帧，不认定已平衡；可按上文加只写新目录的 `profile_report`。

如已指定 `fit_ps` 且全部种子完成并核验父链，可选择 `msd_block_review` 复核同一窗口的分块斜率。以完整回执 `r`、`h=r["msd_block_review"]` 为例，用 `h.server`、`h.tool`，参数为 `r[h["base_arguments"]] | h["overrides"]`（顶层覆盖，不递归合并，不带旧 resume_state）。这会重读轨迹而不积分；只有一块时无块间区间，多块也不保证独立。若结果含 `msd_comparison.fit_handoff`，可按其中 tool 和 arguments 在 md-analysis 复查 Einstein 单位换算。对照原始 `mean_fit` 指数及其他滞后窗；候选值不代表已进入扩散区。

生产途中也可传 `msd_handoff`。若所有种子进度相同、检查点父链已核验，且每条至少有一个完整块，将 `progress_msd_inputs` 交给 `md_analysis_interface`。下一批用新输入（完成后用 `analysis_inputs`）加上前一次分析返回的 `resume_state`，保持分子选择和分块不变。中途结果只描述已保存的帧，不代表生产完成或扩散系数。

要检查其中一个分子的内部形变，不用再抄录整张键图。沿用新回执的 `analysis_inputs`，保留 `molecule_blocks`、`molecule_blocks_sha256` 和每个种子的 `openmm_binding`，移除 `block_frames`、`msd_block_max_lag_frames`、`msd_comparison`，改为 `detail="alignment"` 并传 `alignment`。例如从 0 起的两个三原子分子，第二个用 `[3,4,5]`；长链可只给同一分子的非共线子集，按全局零基下标，键图仍包含中间原子。模板摘要绑定原 GRO、系综及 TOP 解析出的实际键和约束。换模板、跨分子或缺少副本绑定会报错。质量用于识别模板，拟合仍为原子等权；刚性约束分子的 RMSD 接近零不代表扩散慢。

#### OpenMM 距离伞窗

正交周期盒中的两粒子距离可用 `distance_umbrella` 施加单窗谐势。下例在 2 nm 立方盒中放置两个中性单原子 Ar 分子，质量 39.95 Da，Lennard-Jones 参数 σ = 0.34 nm、ε = 0.99 kJ/mol。零基索引 0 和 1 的 x 分别为 0.1 和 1.7 nm，y、z 均为 0.1 nm。跨边界的初始距离为 0.4 nm。先预览，再在独立空目录执行。每窗按同一参数续算至完成。

```json mcp=md_engine_openmm_run case=distance_umbrella
{
  "coordinate": "pair.gro", "topology": "pair.top", "output_dir": "window-a",
  "seeds": [11], "execute": true, "export_final_frame": true,
  "distance_umbrella": {"distance_pair": [0, 1], "center": 0.40, "k": 100},
  "protocol": {
    "temperature_k": 300, "pressure_bar": 1, "dt_ps": 0.001, "friction_per_ps": 1,
    "cutoff_nm": 0.8, "max_force_kj_mol_nm": 10, "em_iterations": 30,
    "nvt_steps": 4, "npt_steps": 20, "barostat_interval": 10, "platform": "Reference",
    "production_steps": 512, "segment_steps": 256, "output_stride": 2
  }
}
```

偏置从最小化到生产段持续生效。势能为 ½k(r−center)²，r 取两原子的最短映像距离，单位 nm，k 的单位为 kJ mol⁻¹ nm⁻²。实现采用 [OpenMM CustomCompoundBondForce](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomCompoundBondForce.html) 的周期距离项。核对 `umbrella_endpoint` 中的末步距离、偏置能和分子数，温压耦合见 [OpenMM 标准力](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#montecarlobarostat)。原子对须为不同的真实粒子，不能有直接距离约束，中心须小于初始最短边的一半。检查轨迹中实际盒长和距离分布，避免周期映像切换影响目标反应坐标。更改原子对、中心或力常数须另起目录。

同一初始结构、同一套力场和温压协议的多窗可改用下例，避免手工拼接路径、时钟与窗口哈希。种子依次对应递增的约束中心；再加一整组互不重复的种子即重复整个网格（合计不超过 8 个种子）。先改成 `execute=false` 检查预览，确认后执行。此例默认每个种子一次推进一段，第二次用原请求续接。只有全部完成才返回可直接交给 `md_analysis_bias` 的 `analysis_inputs`。默认 `overlap_only=true` 只检查完整生产段的重叠。核对输入来源、平衡期和实际覆盖后再调整 `time_range_ps`、分箱及重叠门槛，设 `overlap_only=false` 求解；多个副本须指定共同的 `reference_bin`。

```json mcp=md_engine_openmm_run case=distance_grid
{
  "coordinate": "pair.gro", "topology": "pair.top", "output_dir": "distance-grid",
  "seeds": [11, 19], "execute": true,
  "distance_umbrella_grid": {
    "distance_pair": [0, 1],
    "edges_nm": [0, 0.30, 0.32, 0.34, 0.36, 0.38, 0.4, 0.42, 0.44, 0.46, 0.48, 0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.62, 0.64, 0.66, 0.68, 0.7, 0.72, 0.74, 0.76, 0.78, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1, 2],
    "windows": [{"center": 0.4, "k": 100}, {"center": 0.42, "k": 100}]
  },
  "protocol": {
    "temperature_k": 300, "pressure_bar": 1, "dt_ps": 0.001, "friction_per_ps": 1,
    "cutoff_nm": 0.8, "max_force_kj_mol_nm": 10, "em_iterations": 30,
    "nvt_steps": 4, "npt_steps": 20, "barostat_interval": 10, "platform": "Reference",
    "production_steps": 4096, "segment_steps": 2048, "output_stride": 8
  }
}
```

多窗示例延长了生产段，每窗保存 512 帧，首末步为 32 和 4120。短程示例即使使用相同的随机种子，也可能在不同平台得到互不重叠的两个窗。按实际轨迹确认连通性；若断开需补窗或重新设计采样，不能靠合并空隙两侧的箱子来证明重叠。

若仅找回已提交记录，原请求保留 `execute=true`，添加 `max_segments=0`，关闭 `export_final_frame`。这与预览不同：仍在原平台建立上下文，核查身份、文件哈希、父检查点和末步，但不创建目录、不补跑缺段、不写派生结构。核对 `verification_only=true`、`execution_performed=false`、`files_written=false` 及各种子完成状态。单窗和无偏生产也支持该方式。

以 `window-b`、种子 19 和中心 0.42 nm 重复上例。将完成的两份 `replicas[].bias_window` 按中心升序放入 `md_analysis_bias.trajectory_windows`，核对各窗的力场、目标温压、拓扑和原子顺序。沿用 `interface_inputs.topology`，传 `distance_pair=[0,1]`、`temperature_k=300`、`cv_unit="nm"`、`time_range_ps=[0.026,0.536]` 和从 0 到 1 nm 间隔 0.02 nm 的 `edges`。先用 `overlap_only=true` 核对连通性。缺少重叠时检查平衡段、补窗或延长采样，再以 `overlap_only=false` 选择 `estimator="wham"` 或 `"mbar"`。

此例检查每窗 256 帧和 `sources[].selected_step_range=[26,536]`，并逐段比对 `segment_sha256`。用 GRO 作分析拓扑时，`topology_sha256` 对应运行的 `coordinate_sha256`，用 PRMTOP 时对应运行的 `topology_sha256`。读入中途文件变化应等写入稳定后重新分析。每窗最多 32 段。分析前选共同的平衡后区间，核对有效样本和分块敏感性。返回的 PMF 未做径向雅可比修正。

在本机 OpenMM 8.6.1 Reference 实测中，分箱宽度从 0.02 降至 0.01 和 0.005 nm 时，邻窗重叠从 7.81% 降至 1.17% 和 0。每窗有效样本估计约 2.8 和 4.5，无法判断 PMF 收敛。用 `min_overlap=0.1` 复核时，首组分箱返回 `weak_neighbor_support`，两种估计器均拒绝计算。这里的 0.1 仅供演示，实际阈值应依据研究目标和采样误差确定。

OpenMM 新版 `bias_window.openmm_source` 将有序轨迹摘要、温度、原子对、约束中心、力常数、随机种子及采样时钟绑定。保留 `step_clock`、`step_interval` 和 `expected_last_step`，避免在选帧边界退回单精度时间。GRO 核对每行前 20 列的残基和原子标识，允许各窗初始坐标不同。AMBER 核对原始 PRMTOP 或 PARM7。已绑定的窗口之间还核对拓扑源文件摘要、截断半径和目标压力。若不符，找回原始拓扑和完整回执，按实际力场和条件分组。旧回执或外部轨迹的 `sources[].openmm_source_checked=false` 需要手工对照条件。即使全部为 true，也须独立核实平衡和副本独立性。

同一组 `trajectory_windows` 中若有 OpenMM 来源绑定，每个窗都需要完整绑定。出现 `OpenMM source required for every window` 时从各自生产回执重新取得 `bias_window`。外部未绑定轨迹单独分析，不要删除已知来源来混合窗口。

旧 OpenMM 轨迹若保留了完整生产目录和检查点，可在隔离副本中用原输入、种子和协议复核。先确认每一段均在、达到原末步且版本相符，再用 `md_engine_openmm_run` 重放，核对 `execution_performed=false`、`new_segments=0`、`checkpoint_chain.status=verified_parents` 和有序 `segment_sha256`。常规重放可能补跑缺段，只核查时设 `max_segments=0` 并关闭末帧导出。缺段时先找回原档，未经执行授权只做预览。路径移回原档时重新核对每段摘要。

**恢复不等于延长。** 核对每颗种子的 `last_step` 与目标 `nvt_steps+npt_steps+production_steps`。若完整且 `new_segments=0`，即使返回 ok 也没有新增采样。`max_segments` 是本次每颗启用种子的预算，不能突破原目标；`production_steps` 属于检查点身份，不能原地改长。若核验仅有连续前缀且父链已验证，确认不是归档遗失、已获执行授权后，沿原输入和输出目录用 `max_segments=1` 补下一段。核对新增段的 `parent_checkpoint_sha256`、保存步和 `checkpoint_chain.barostat`，不能保证逐位延续。同一检查点的分支不是独立重复。做室温配位前仍要用同窗实测温度复核，不将阶段完成当作采样充分。

**已到目标后只加一段。** 用 `md_engine_openmm_run` 原请求的坐标、拓扑、完整协议和单颗种子，先在原目录 `execute=true,max_segments=0` 核实完成及 `verified_parents`。新请求加 `extend_from`，其 `output_dir` 是原目录，`checkpoint_sha256` 取该种子的 `checkpoint_chain.last_checkpoint_sha256`。顶层 `output_dir` 换成证据根下与原目录互不包含、尚不存在的目录。仅支持无偏、无电流记录，省略 `advance_seeds`、导出和 `msd_handoff`。先 `execute=false,max_segments=1` 加载核验父检查点，对照 `extension_parent` 的原末步、首个新保存步和目标步；获准后仅改 `execute=true`，按原 `segment_steps` 增加一段。新目录仅存新增段，保留父档；同参数改 `max_segments=0` 回读两处，不再次积分。用 `replicas[0].interface_inputs` 一次分析整条轨迹，不另拼父段或当成独立重复。将 `thermo_inputs` 原样交给 `md_analysis_energy_table`；`path` 指向新增段目录，`openmm_production.parent_output_dir` 指向原档。旧分支回执缺此交接时用上述只读回收。默认合读一次；只看新段时将 `production_start_ps` 设为 `extension_parent.first_new_step × protocol.dt_ps`，同一绝对起点用于 RDF 的 `discard_ps`，核对时间、步号及逐段 TRR 摘要。

**从已延长的末步再接一段。** 先按上次请求只读核验（含原来的 `extend_from` 和上次新增目录，`execute=true,max_segments=0`）。把回执的 `next_extend_from` 整体作为本次 `extend_from`：原始母目录及其末检查点摘要不变，`history` 按时间列出所有已延长目录及各自末 `checkpoint_sha256`。保持原协议与种子，换独立未用过的顶层 `output_dir`，先 `execute=false,max_segments=1`；确认预览起步和摘要对应上次末态后再按授权执行。总生产段上限 256；单独拿新增目录当原目录不成立，省略历史则从母档另开分支。回读时保留 `thermo_inputs.openmm_production.extension_history` 与母档和末段目录，一条连续轨迹只计一次。只有 TRR 或构型快照仍可分析几何，但不能替代检查点；需找回原种子目录的 equilibrated、各 production 段及匹配 record.json 的 state.chk 等原文件。

**从已延长的末帧准备 GROMACS 新计算。** 单种子 GRO/TOP 延长档先按下文只读重开。核对 `gro_export_pin.step` 确为要导出的末步。明确要写文件时，向 `md_engine_openmm_run` 传回执的 `reopen_inputs`，仅追加 `export_verified_gro` 对象：`pin` 原样复制 `gro_export_pin`，`directory` 指向证据根下已建、与所有来源目录互不包含的独立目录。保持 `execute=true,max_segments=0`，不与只读 `reopen` 或 `export_final_gro` 混用。程序核对完整链、末检查点、TRR 坐标和盒再另写 GRO；不会覆盖同名文件。检查 `export_only=true`、`execution_performed=false` 和 `replicas[0].final_gro.status=verified`。将 `final_gro.structure_inputs` 的 coordinate、topology 分别作为 `md_system_preflight` 的 coordinate_ref、topology_ref，连同 `parameters.openmm_final_gro`、`openmm_check=true` 和计划的 `gromacs_pipeline` 核对。按 TOP 原名与原子次序，不手改水名。GRO 位置单位 nm、半步速度 nm/ps；grompp 成功只表示输入可预处理，不表示跨引擎断点续算、力场等价或已积分。

**换会话重开单种子续段，不手填摘要。** 有完整回执时，把 `thermo_inputs` 直接交给 `md_analysis_energy_table`，从 `replicas[0].selected_segments` 读实际时间窗；需核验检查点则把 `reopen_inputs` 原样交给 `md_engine_openmm_run`（零段预算）。不要把 `next_extend_from` 用作重开请求。

只有末段工作目录时，向 `md_engine_openmm_run` 单独传 `{"reopen":{"output_dir":"末段目录"}}`；此时返回 BLOCK 和未核验的记录步号、目标温度、所需父目录数，不是温度实测。旧档未存父路径，不能从摘要反推位置。补入 `reopen.coordinate`、`reopen.topology` 原文件路径，以及 `reopen.parent_dirs`（原始运行目录在前，随后依次列出各续段目录，不含本次末段）。有旧版 GRO/TOP 完整回执时，按 `thermo_inputs.openmm_production.parent_output_dir` 和 `extension_history[].output_dir` 取这些目录，原 GRO 见 `replicas[0].interface_inputs.topology`，主 TOP 按 `input_identity.topology_sha256` 对照 `topology_sources`。程序按各子记录反向取父摘要，再从原档正向验证。核对回收的 `thermo_inputs` 与旧回执，不匹配时先查来源，不合并数据。仅凭当前目录链的内部一致性不能证明它与已遗失的旧副本完全相同。

若 `md_analysis_energy_table` 返回 `blocked` 和 `md_openmm_extension_*`，先看 `reason` 与 `next_action`。检查两目录是否重叠、是否同一颗种子、父检查点与续段记录是否配套、是否误传原档单独的摘要。保留原始记录，重新只读核验该分支取得整份 `thermo_inputs`；不要盲重试、改哈希或把未核验的片段加入均值。

不同重复组必须使用互不重叠的种子。续算分叉、重新分段或改变输出频率会得到不同文件，仍不能把同一种子的两条轨迹算作独立重复。新版回执若跨组复用 `openmm_source.seed`，可先用 `overlap_only=true` 检查窗口重叠，估计副本误差前须改用独立重跑的完整组。早期回执可能只有来源摘要而没有种子，需按原始 `record.json` 核对。种子不同也不能保证已平衡或样本无相关。

#### 可解析的距离分布对照

沿用上面的两个中性粒子，将 ε 设为 0，立方盒边长改为 4 nm，第二个粒子的 x 改为 3.7 nm，另存为 `ideal.gro` 和 `ideal.top`。先预览。下例运行一窗的首两段，原参数再调用一次完成剩余两段。依次用中心 0.35、0.45、0.55、0.65 nm 和对应目录 `r35`、`r45`、`r55`、`r65`，每窗的三个种子在示例基础上分别加 0、1、2、3。

```json mcp=md_engine_openmm_run case=ideal_distance
{
  "coordinate": "ideal.gro", "topology": "ideal.top", "output_dir": "r35",
  "seeds": [111, 211, 311], "max_segments": 2, "execute": true, "export_final_frame": true,
  "distance_umbrella": {"distance_pair": [0, 1], "center": 0.35, "k": 500},
  "protocol": {
    "temperature_k": 300, "pressure_bar": 1, "dt_ps": 0.004, "friction_per_ps": 6,
    "cutoff_nm": 0.8, "max_force_kj_mol_nm": 1, "em_iterations": 30,
    "nvt_steps": 2500, "npt_steps": 10000, "barostat_interval": 10000, "platform": "Reference",
    "production_steps": 80000, "segment_steps": 20000, "output_stride": 20
  }
}
```

**小规模双窗对照。** 沿用 `ideal.gro` 和 `ideal.top`，初始数密度 2/64 nm⁻³，盒长 4 nm，非键截断 0.8 nm。两中心相隔 0.065 nm，小于 300 K 下单个弹簧的热宽度 √(RT/k) ≈ 0.071 nm。此例刻意减少调压尝试，适合核查分段、权重及单位，不用于验证体积平衡。

```json mcp=md_engine_openmm_run case=ideal_grid
{
  "coordinate": "ideal.gro", "topology": "ideal.top", "output_dir": "ideal-grid",
  "seeds": [111, 112], "execute": true, "max_segments": 1,
  "distance_umbrella_grid": {
    "distance_pair": [0, 1],
    "windows": [{"center": 0.50, "k": 500}, {"center": 0.565, "k": 500}],
    "edges_nm": [0,0.04,0.08,0.12,0.16,0.20,0.24,0.28,0.32,0.36,0.40,0.44,0.48,0.52,0.56,0.60,0.64,0.68,0.72,0.76,0.80,0.84,0.88,0.92,0.96,1,1.04,1.08,1.12,1.16,1.20]
  },
  "protocol": {
    "temperature_k": 300, "pressure_bar": 1, "dt_ps": 0.004, "friction_per_ps": 6,
    "cutoff_nm": 0.8, "max_force_kj_mol_nm": 1, "em_iterations": 30,
    "nvt_steps": 2500, "npt_steps": 10000, "barostat_interval": 10000, "platform": "Reference",
    "production_steps": 32000, "segment_steps": 16000, "output_stride": 16
  }
}
```

首轮每窗各一段。若只获准续算第二窗，保持原 `seeds` 和窗顺序不变，添加 `advance_seeds=[112]`，另一窗只核查、不推进。再改为 `advance_seeds=[111]` 可完成整套网格。该选项要求 `max_segments>0` 且不导出末帧。不要删除未选种子，也不要把已完成窗重新编号。失败时核对每个 `replicas[]` 的 `error`、`verification_only` 和已提交的分段；先找出失败原因。若周期盒收缩到小于两倍截断半径，应复核密度、盒长和压力协议，改变物理输入须新开目录，不靠放宽截断检查续算。

完整回执中的 `analysis_inputs` 原样传给 `md_analysis_bias` 查看重叠，确认平衡与支持后再分别设 `estimator="wham"`、`"mbar"`，`overlap_only=false`、`blocks=2`、`reference_bin=12`。用两个新的 `report.destination` 保存结果。比较 `pmf.csv` 中第 14 箱减第 12 箱，相应解析值为 −RT ln[(0.60³−0.56³)/(0.52³−0.48³)]。另查逐窗时间相关的有效样本和 MBAR 权重 ESS；两个时间块不证明采样收敛。

按种子 111–114、211–214、311–314 组成三套完整网格，依次把 12 份已完成的 `replicas[].bias_window` 原样追加到以下参数的 `trajectory_windows` 数组，再调用。先看重叠，满足算例要求后改为 `overlap_only=false`，增加 `blocks=4`、`reference_bin=25` 和 `replica_pmf_tolerance_kj_mol=0.75`，分别用 WHAM 和 MBAR 求解。

```json mcp=md_analysis_bias case=ideal_distance
{
  "topology": "ideal.gro", "distance_pair": [0, 1], "temperature_k": 300, "cv_unit": "nm",
  "time_range_ps": [50.08, 370], "min_overlap": 0.25, "overlap_only": true,
  "edges": [0,0.02,0.04,0.06,0.08,0.10,0.12,0.14,0.16,0.18,0.20,0.22,0.24,0.26,0.28,0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60,0.62,0.64,0.66,0.68,0.70,0.72,0.74,0.76,0.78,0.80,0.82,0.84,0.86,0.88,0.90,0.92,0.94,0.96,0.98,1]
}
```

新回执带有 `distance_pair`、有序的 `segment_sha256` 和 `step_clock`。分析在截取区间前核对原子对（可反序）、各段内容、首步和逐帧步号与时间。错配时按原输入复用运行目录，恢复缺段或换回匹配的回执，勿删除校验字段来绕过错误。旧回执和外部轨迹可省略这些字段，相应校验无法执行。`sampling_time_basis="validated_step_clock"` 表示按声明的十进制步长和原点将闭区间换算为整数步，在已核验的步号上选帧并计算统计时间。将区间改成 [50.0800001, 369.999999] ps 时应选 [12540, 92480] 共 3998 帧。超出实际时间范围时核对原始段和时间单位。无时钟时沿用 XDR 单精度时间。核对 `selected_step_range=[12520,92500]`、每窗 4000 帧、[距离自相关的有效样本](https://pymbar.readthedocs.io/en/stable/timeseries.html)和分块误差。MBAR 的权重有效样本不包含时间相关修正。

按每窗 `sources[].full_shell_radius_nm` 的最小值限制解析对照的箱上界。该值取所选各帧最短周期平移的一半的最小值，斜晶胞使用 [ASE Minkowski 约化](https://ase-lib.org/ase/geometry.html#ase.geometry.minkowski_reduce)。`frames_outside_full_shell` 统计超出各自球壳范围的帧。仍可使用其最短映像距离，但不能直接套用完整球壳公式。无相互作用粒子的距离分布正比于[球壳体积](https://manual.gromacs.org/current/reference-manual/analysis/radial-distribution-function.html)。箱 [a,b] 的未修正 PMF 为 −RT ln[(b³−a³)/(b−a)] 加常数。将合并 PMF 和解析值分别减去参考箱的值，比较中心 0.35–0.65 nm 的 16 箱。检查副本跨度、前后半段和分箱宽度敏感性。示例阈值只适用于这个小体系的回归对照，压力耦合尝试很少，不能据此判断体积平衡。

本机 OpenMM 8.6.1 Reference 的三套网格中，邻窗直方图重叠为 45.3%–51.3%，各窗有效距离样本约 555–625。上述 16 箱内，WHAM 和 MBAR 相对解析 PMF 的均方根误差都约为 0.11 kJ/mol。将箱宽改成 0.01 nm 并对齐第 50 箱，中心区间内的误差均约为 0.15 kJ/mol。原网格第 32 箱减第 17 箱的解析差为 −3.088 kJ/mol，MBAR 合并估计为 −3.119 kJ/mol。将分析区间分为 [50.08, 210] 和 [210.08, 370] ps 后分别为 −2.815 和 −3.430 kJ/mol。尾部有缺少副本支持和跨度超出容差的箱，全范围的 `consistency.status` 为 `outside_tolerance`。重叠通过和中心区间的误差都不足以证明全程收敛。

延长对照使用独立目录，种子改为 411、511、611，每个相邻窗仍递增 1。设 `production_steps=160000`，首轮 `max_segments=2`、第二轮设 6。分析 [50.08, 690] ps 共 96,000 帧。16 个中心箱的 WHAM 和 MBAR 均方根误差分别为 0.066 和 0.064 kJ/mol，前后半程 MBAR 误差分别为 0.110 和 0.124 kJ/mol。0.02 nm 网格仍有 7 个空箱、6 个箱缺副本支持、4 个箱缺分块支持、7 个箱跨度超差，后几类可重叠。尾部需单独补充采样。

同一组选中坐标和晶胞即使重新分段也会被拒绝，遇到 `reused umbrella trajectory` 应换回独立轨迹。核对 `sources[].statistical_inefficiency` 和 `effective_samples`。以原四窗为基础，在每套网格补中心 0.005、0.01、0.22、0.78、0.90 nm，弹簧常数依次为 1600、330、500、500、650 kJ/mol/nm²。按中心排序用 408–416、508–516、608–616，另用 808–816 独立复核。网格上界扩大至 1.30 nm 以包含全部样本。在 0.02 nm 箱宽下，四套九窗全程 WHAM 在 0–1 nm 满足原跨度容差，前半段的连续区间仅到 0.80 nm。改用 [250.08,690] ps、0.01 nm 箱宽和参考箱 50 后，MBAR 在第 17、48 箱也超差。保留时间及箱宽敏感性，不能据此认定尾部收敛。

对照时固定参考区间。上述四套九窗的 198,000 帧，粗箱参考范围为 0.50–0.52 nm，细箱第 50 箱只到 0.51 nm。保留 0.01 nm 网格，单独去掉 0.51 nm 这条边界，再对齐第 50 箱。原细箱 17 和 48 的 MBAR 副本跨度从 0.772、0.751 变为 0.730、0.593 kJ/mol。结果对参考区间敏感，0–0.01 和 0.96–0.98 nm 仍然超差。合并相邻箱时先加概率质量再按宽度计算密度，不直接平均 PMF。保留所有对照结果，不能事后挑选参考箱宣布收敛。

再用原细箱和原参考箱，分别检查全程的前半段 [50.08,370] ps 和后半段 [370.08,690] ps。每半段每窗 4,000 帧，分为 4 个 80 ps 块。与 [250.08,690] ps 的结果取交集，MBAR、WHAM 在三个时间范围均满足 0.75 kJ/mol 副本跨度且与参考箱连通的范围为 0.50–0.68 nm。此范围仅用于该算例的相对 PMF 对照。同一轨迹的时间切片不能当作独立副本。

按相同参数在新目录用 `max_segments=8` 连续运行全部 12 条轨迹。本机实测每对轨迹的体积在第 112500 步首次出现差异。按第 25 箱对齐后，两组 MBAR 在中心 16 箱的最大差约为 0.0011 kJ/mol，超差箱相同。续算与连续对照共用初始条件，不能作为两个独立副本。

检查尾部覆盖时，保留上述四窗，另以相同续算方案补 0.22 和 0.78 nm 两窗。前者用种子 410、510、610，后者用 415、515、615。每套网格按中心升序重排，箱宽仍为 0.02 nm，上界扩到 1.20 nm 以保留超过 1 nm 的 63 帧。先确认各窗 `full_shell_radius_nm` 足够且邻窗重叠达到 0.25。本机共 144,000 帧，距离低于 0.10 nm 的帧从 0 增至 127。在原 0–1 nm 范围内，第 0 箱仍空，第 1 箱缺副本支持，第 2、3、4、48、49 箱跨度超差。中心 MBAR 均方根误差为 0.075 kJ/mol。补窗改善了两端覆盖，全范围仍未收敛。

#### AMBER 输入

以下 AMBER 示例用 ParmEd 写出的中性两粒子夹具。先预览，换回配对的文件后重试粒子数或周期盒错误。用 `charge_audit` 携带外部参数记录中的原子索引、名称和电荷，逐项比较 OpenMM 解析后的值。核对零基索引以及带符号电荷，纠正后再运行。预览和执行都执行这项检查。执行后将 `interface_inputs.topology` 中的 PRMTOP 与 TRR 一同交给分析。结束测试前用第二次调用续算两个种子。

```json mcp=md_engine_openmm_run case=amber_checkpoint
{
  "coordinate": "fixture.rst7",
  "topology": "fixture.prmtop",
  "output_dir": "amber-output",
  "seeds": [11, 19],
  "export_final_frame": true,
  "execute": true,
  "charge_audit": {
    "source_ref": "constructed-parmed-pair",
    "atoms": [{"index": 0, "name": "AR", "charge_e": 0.25},
              {"index": 1, "name": "AR", "charge_e": -0.25}]
  },
  "protocol": {
    "temperature_k": 300.0,
    "pressure_bar": 1.0,
    "dt_ps": 0.001,
    "friction_per_ps": 1.0,
    "cutoff_nm": 0.5,
    "max_force_kj_mol_nm": 10.0,
    "em_iterations": 30,
    "nvt_steps": 4,
    "npt_steps": 4,
    "barostat_interval": 2,
    "production_steps": 8,
    "segment_steps": 4,
    "output_stride": 2
  }
}
```
- `gromacs_pipeline.resume` 可按字符串种子指定不同恢复阶段，未列种子从头开始。保留各阶段原文件和校验文件。重用已完成阶段会检查通过标记，并从 EDR 重新核对本次指定的平衡条件。OpenMM DCD 用 `native.check_header=true` 复核帧间隔，首步来自声明。用 `expected_last_step` 检查截短。热力学序列 `thermo` 可配对提供 `potential_kj_mol` 和 `potential_limits`，依次为均值下限、上限和半程漂移绝对上限。样本数达标不代表平衡。

**只有上次 GROMACS 目录时先只读核对。** 找原任务回执、提交脚本、各种子的阶段记录和校验清单；恢复原 MDP、输入散列、种子、附加选项和时间轴，缺少未执行阶段参数就向用户索取，不套用示例。结合调度和作业日志确认旧作业已停止，不能凭没有 CPT 或只有 TPR 推定从未启动。无法判定时不要提交。预览不会检查远端文件；脚本运行时才逐项复核。

本地归档用 `md-engine` 的 `md_system_preflight`，只传 `{"parameters":{"gromacs_directory":"/absolute/project/old-run"}}`，换成配置的项目或证据根内的实际目录。适用于本工具生成的分阶段流水线；不执行脚本，不请求调度器，不改原件。读取阶段日志、MDP 与摘要，核对 NPT 交接、生产输入中的 TPR、MDP、NPT GRO、处理后 TOP，以及已有重启和结束记录；大轨迹验摘要需要读全文件。看各 `replicas[].state`，不要将顶层 `observed` 当成功。

- `npt_handoff_only` 只看到 NPT 交接。 `production_inputs_present` 有已准备输入而未观察到启动痕迹，**不是从未启动的证明**。
- `launch_evidence_missing_checkpoint` 有启动记录或疑似产物，但缺可读非空 CPT；`checkpoint_unverified` 缺重启摘要。可能还在运行，不要覆盖或从头启动。
- `production_checkpoint_before_target` 重启文件与摘要一致、日志步数低于目标。先确认作业已停止、检查 CPT 内实际步时和日志原因，再决定段内续算。日志有 `Finished mdrun` 仍可能未到末步。
- `production_complete` 日志末步与时间符合目标，有检查通过记录且核对了轨迹及末帧 GRO 摘要。`expected_last_frame_step` 仅指计划末帧，不是实际读取帧或 CPT 步数。其他状态查 `diagnostic`、阶段日志与缺失原件，不猜测继续方式。

**延长已完成生产，还是恢复中断？** 在上述 `parameters` 中与 `gromacs_directory` 并列给正整数 `extend_production_steps`（追加步数，不是总步数或 ps）。看每个副本的 `extension_plan`：只在完成记录、输入和轨迹回执已核对时给 `schedule_only`。例如生产日志达到 303 步，每 10 步存帧，步长 0.002 ps，末帧计划在 300；追加 6 步不会新增计划帧，追加 7 步才覆盖 310。以日志末步为起点，不从末帧补算；另用轨迹分析核对实测步号、时间和盒。延长段不算独立副本，衔接时同一步同一时刻的重叠记录还需坐标和盒一致才去重，缺帧不插值。

**此入口不执行延长。** `resume=production` 只用于原目标未达、作业已停止的段内恢复，原 TPR 不会自动加长；改 MDP 的 `nsteps` 再恢复与输入回执冲突。按 [GROMACS 续算说明](https://manual.gromacs.org/2025.2/user-guide/managing-simulations.html) 核对原 TPR 和实际解码的 CPT 状态、步时、原模型及外部依赖，在独立目录规划延长；本预览只核文件摘要和日志，不解码二进制状态，不生成启动命令。缺原件先找回核对，不用末帧 GRO 或 MDP 代替检查点。

**从已完成的本地目录读回生产轨迹。** 先核对原计划的种子、`pipeline.interface_inputs` 时钟以及原输入 GRO 摘要与 `replicas[].interface_file_sha256` 是否一致。将该副本的 `interface_inputs` 整体传给 `md_analysis_interface`，保留其中的 `project_root`、相对路径、采样时钟和 `gromacs_binding`，仅另加所需分析参数（选区、弃帧、步幅、分块等）。核对返回的 `gromacs_binding.status` 和实际帧步、时刻。这里只绑定本地归档的坐标与时钟，不证明远端回收、元素质量或采样独立。若只有 `interface_diagnostic`，先恢复原件，例如 EM 输入清单第 4 项对应的起始 GRO 和带种子的 NVT MDP；不以生产末帧 GRO 代替原拓扑，也不因缺少分析输入重跑动力学。

**只有旧目录，能看扩散吗？** 若完成副本提供 `msd_options`，先核对 `groups[].name`（TOP 分子类型）和重复数。将三个对象平铺合并为一次 `md_analysis_interface` 请求：该副本的 `interface_inputs`、`msd_options.sampling`、以及**二选一**的所选组 `com`（按键或约束拼回完整分子后计算质量加权质心）或 `sites[].options`（同一局部位置在各分子的原子，例如指定 O 位点）。位点名不是元素证据。两种曲线不可混成重复样本。选项限小型自包含 GRO 和处理后 TOP（各不超过 64 KiB）；复用 OpenMM 读入顺序、质量和连接，不解码 TPR。缺库、顺序或拓扑不支持时查 `msd_diagnostic`，保留原轨迹入口，不猜质量。

`sampling` 是可替换的看图参数：不额外弃帧、不抽稀，块长取计划帧数的一半向下取整（至少 2、最多 65，且每块不超过 16384 个示踪点），最大滞后为块长减一，不设拟合窗。核对 `msd_sampling` 完整块覆盖时间与未成块尾帧，`block_msd.observable`、`lag_ps` 和 `nonaffine_msd_nm2`。若滞后翻倍时 MSD 近四倍，只支持短时近弹道的观察，不能据此按线性扩散给 D。还需检查周期跳跃、漂移、更长线性区与独立采样；分块不等于独立重复。

若作业恰好停在两段之间，先确认已停止，上一段有 `checks_passed` 和原始 `r{seed}_{stage}.handoff.sha256`，下一段没有任何同名前缀的产物。保留原工作目录、输入与校验文件，换新 `deffnm`，用 `resume="after_em"` 从最小化末帧新建 NVT；`after_nvt` 或 `after_npt` 则用 [grompp -t](https://manual.gromacs.org/2025.2/onlinehelp/gmx-grompp.html) 从前一检查点准备下一阶段，核对步号、时间和耦合设置。不是延续原系综。不同种子可分别指定，例如 `"resume":{"17":"after_em","23":"nvt"}`：后者是 NVT **段内**中断，使用原 TPR 和 CPT 追加。旧任务无交接校验文件时不要补造；已开段仍按原段内方法恢复。

**仅生产段已编译、确认从未启动。** 若核实原作业在生产 `grompp` 成功并写完输入清单后、记录 `production:running` 前停止，且未另行启动生产，用原 `pipeline` 和新 `deffnm`，逐种子明确声明 `resume` 值为 `confirmed_unstarted_production`。脚本复核 NPT 交接、各段输入、原生产 TPR 与 `.sha256`，遇启动记录、已有输出或 `.launch-claim` 不重复启动。仅首次运行原生产 TPR，不重做预平衡、不用 `-cpi`。已有启动痕迹但缺 CPT 时保留现场、核对备份和作业记录，不删除文件绕过检查。

完成后只把生产轨迹交给 `md_analysis_interface`。沿用 `interface_inputs` 的步时钟和拓扑，解析为已核对的本地路径；区分末帧与末步。检查点追加前后的同一份轨迹只计一次，预平衡通过也不代表已有生产样本或达到平衡。

长任务可在 `md_system_preflight` 的 `parameters.gromacs_pipeline` 或 `md_engine_gromacs_run` 的 `pipeline` 设置 `production_max_hours`。此值传入每个种子的生产段 [mdrun -maxh](https://manual.gromacs.org/2022.2/onlinehelp/gmx-mdrun.html)，默认省略。为平衡段、其他副本和检查点写出预留 Slurm 时间。若提前写出检查点，流水线会报告 `INCOMPLETE_STAGE` 和副本退出码 69。核对作业已停止、阶段日志、末步及 CPT、TPR 和原始输出，保留同目录和原 MDP，换用新 `deffnm`，设置 `resume="production"`，按需增加或移除小时上限。核对追加后末步、时间及轨迹连续性。退出码 69 也可能来自时间不符，须先排除此项。

GROMACS 跨阶段使用绝对步号时，设 `require_contiguous_time=true` 并核对 `stage_timing` 的 `init-step`、`tinit` 和 `dt`。全拓扑分析用全体系 XTC 或 TRR。将 `interface_inputs` 的 `step_clock`、`step_interval`、`expected_last_step` 一起传给 `md_analysis_interface`，核对首帧、每帧时间、保存间隔和末帧。完整分析选择能整除保留帧数的块长。密度模式允许不完整的尾块。增长轨迹首段只有一帧时，跨段间隔也参与检查。若确实变频，在核实时间轴后显式给出 `sampling_tick_ps` 和 `max_interval_ps`。

恒定保存间隔的分块 MSD 同时提供 `step_clock` 和 `step_interval` 时，以核验后的 `dt_ps × step_interval × stride` 计算滞后时间。检查 `block_msd.lag_ps` 后选取至少三个滞后点用于方向拟合。若时钟冲突，核对原始步号、积分步长和输出间隔，避免通过扩大拟合区间掩盖缺帧。

未提供积分时钟时，分块 MSD 用已选帧首末时差除以间隔数估计周期。若首个间隔的舍入偏差使在线累积和最终拟合选中的滞后点不同，需核对并提供积分时钟后从原轨迹重读。用 [OpenMM 分段示例](interface-pairs.md#按积分步复核续算) 检查索引帧、拟合滞后和全帧结果。

[GROMACS 2022 手册](https://manual.gromacs.org/2022/user-guide/mdp-options.html#mdp-nstxout)称 TRR 会写末步坐标。[2022.2 的轨迹写出实现](https://github.com/gromacs/gromacs/blob/v2022.2/src/gromacs/mdlib/trajectory_writing.cpp)及实测均按绝对步号取模，最终构型单独保存。下面的算例积分到 303 步，常规轨迹从 200 到 300 步。先核对日志中的实际末步和轨迹步号。只有确认另存了第 303 步的完整坐标时，去掉固定 `step_interval`，保留 `step_clock`，改用 `expected_last_step=303`、`sampling_tick_ps=0.002` 和 `max_interval_ps=0.02`。缺失计划帧时先找回正确源段。

AIMD 分析按实际路径读取带 `@` 的 ExtXYZ 或 XDATCAR，使用内嵌拓扑。若提供 `expected_last_step`，按文件帧数和声明的 `aimd.first_step`、`aimd.step_interval` 核对。顶层 `step_interval` 如有须与内部声明一致。续跑时声明首帧的 `first_time_ps`（默认 0）。AIMD 和原生轨迹按声明的十进制时间网格保留 `discard_ps` 边界帧。分析中源文件变化时，待写入稳定后重读。

项目导出的 ExtXYZ 窗口含 `aimd_step` 和 `aimd_time_fs`。在舍弃平衡段和抽帧前逐帧核对已有标签，`frame_clock_fields` 列明核对项。字段缺失或数值冲突时按报错的零基帧号核对原始轨迹、首步、首帧时间和保存间隔。空列表表示仅有声明网格，不能排除内部漏帧。三斜盒最短映像先用 [ASE Minkowski 约化](https://ase-lib.org/ase/geometry.html#ase.geometry.minkowski_reduce) 处理倾斜基矢，按相邻原始帧累计后再抽样。稀疏输出可能隐藏跨胞运动，见 MD10。

同一示例换用 `paths=["XDATCAR.CN@Au"]` 时检查 `xdatcar_markers`。VASP 5+ 的 `Direct configuration` 编号应连续递增或按声明步距均匀递增，例如 1、2、3、4 或 10、12、14、16。编号可有偏移，须用运行日志与 [NBLOCK](https://vasp.at/wiki/NBLOCK) 等输出设置确定实际积分步和时间。若编号重置、跳号或尾帧截断，先核对原始段。多段重启和其他编号映射用 AIMD 轨迹入口的 `xdatcar_step_scale`、`xdatcar_step_offset` 分段声明。

独立副本合并前核对每个索引。AIMD 对照元素序列，含类型的 LAMMPS dump 按 ID 排序后对照类型序列，同时提供 element 与 type 时须与 `type_symbols` 一致。元素或类型相同的原子仍需另核对具体身份。若副本冲突，先按原始结构重建映射。可设 `isolate_failures=true` 保留与首份可用序列一致的结果，缺失副本时不计算总体均值。

以下周期性 Au、C、N 三原子轨迹含四帧。单步 1 fs，每两步保存一帧。提取索引 2 应对应第 14 步，首末帧相距 0.006 ps。使用 ASE 读取内嵌拓扑时无需 MDTraj。设置 `joint_blocks=true` 且 `stride=1` 可按与浓度剖面相同的分层计数核对每块的原子观测次数。分层包含左边界，最后一层也包含右端点。同一 AIMD 文件兼作拓扑和轨迹时，两个来源字段共用一次内容校验结果。

读取带经典 MD 标签的周期 ExtXYZ 时，工具也逐帧核对 `md_step` 和 `md_time_ps`。文件中的 `seed` 若与这些标签一起出现，应在所有帧一致，且与请求中的种子相同。未传种子时返回文件中的种子。注意 `frame_interval_fs` 仍用 fs，非零首帧时间用 `first_time_ps` 声明。检查匹配只覆盖已保存标签，不能替代原始轨迹与 OpenMM 回执的核验。多个独立运行的末帧不能拼成连续观测。

MLMD 续算不必手工合并文件。核对检查点与上段哈希后，按顺序把 `trajectory_segment_extxyz` 输出的完整轨迹段放入 `paths`，不要混用重标候选帧。每段保留原始 `md_step`、`time_fs`、轨迹、母体和模型标签。工具按整条时间轴逐帧核验后才截取；遇到重步、漏步、时钟重置或换模型，先检查续算链。标签相同不证明检查点连续，`mlmd.checkpoint_chain_verified` 为假。缺标签时不猜测真实时钟。

示例每步 0.25 fs，每 2 步保存一次，即 `frame_interval_fs=0.5`。两段各积分 7 步，首段保存 0、2、4、6，次段从第 8 步开始。保留 0.001 ps 起的 6 帧，分成 3 个块。提取索引 2 是第 8 步，对应次段 `source_frame=0`，全程 `joined_frame=4`。

```json mcp=md_analysis_interface case=mlmd_continuation
{
  "paths": ["segment-0.extxyz", "segment-1.extxyz"],
  "aimd": {"frame_interval_fs": 0.5, "first_step": 0, "step_interval": 2},
  "expected_last_step": 14, "discard_ps": 0.001, "stride": 1,
  "joint_blocks": true, "block_frames": 2,
  "surface": [0], "carbon": [1], "nitrogen": [2],
  "edges_nm": [0, 0.4], "extract": [2, 5]
}
```

```json mcp=md_analysis_interface case=aimd_literal
{
  "paths": ["CN@Au.extxyz"],
  "joint_blocks": true,
  "aimd": {"frame_interval_fs": 2, "first_step": 10, "step_interval": 2},
  "expected_last_step": 16, "discard_ps": 0, "stride": 1, "block_frames": 2,
  "carbon": [1], "nitrogen": [2], "surface": [0], "edges_nm": [0, 0.5],
  "extract": [2]
}
```

用 `md_engine_gromacs_run(operation="collect", execute=true)` 核对实际目录中的常规文件。符号链接按缺失处理。遇到 `gromacs_artifact_manifest_incomplete`，先核对远端路径、读取错误和输出是否截断，再按 `artifact_names` 分组重查。保留已核实的哈希。清单完整后，下载并核对本地副本，再判断轨迹与科学资格。

流水线的 `production_artifacts` 列出每个种子的轨迹、可选偏置和自由能输出、最终 GRO。`resume={"17":"complete"}` 会逐项核对生产结束时的 `r17_production.trajectory.sha256`，回收时也核对本次请求的这些文件。遇到 `PRODUCTION_ARTIFACT_MISMATCH` 或 `gromacs_production_artifact_mismatch`，核对种子、原始目录与末步，从可信备份恢复匹配的清单和文件。旧清单可能没有 GRO，可用 `artifact_names` 单独回收仍能核实的轨迹。不要用当前文件重制清单来证明其历史身份。末步未按轨迹步距写出时，单独核验 GRO 与检查点。

OpenMM 原生生产回执的 `interface_inputs.step_clock.first_step` 是首个应保存的步号，在 `discard_ps` 前核对。从生产起点分析时随同有序 `paths` 和 `openmm_binding` 传给分析入口，首段缺失时按原段清单恢复。若只分析后半程，优先保留完整回执并使用 `discard_ps`。有意截取、改写或重新包装的独立衍生轨迹须另记来源，按实际首步和末步填写时钟，保留原始时间轴，不能沿用原生产回执的绑定。遇到意外不匹配应先恢复正确文件和种子。

GROMACS 恢复时按当前种子和阶段核对输入与检查点清单。遇到 `INPUT_MISMATCH` 或 `RESTART_MISMATCH`，恢复同一副本对应的完整文件。平衡末段还需时间严格递增且观测值有效，退出码 70 时先排查重复拼接、时间回退和单位。分析输出为空或摘要不唯一时不要继续交接，核对分析命令、组选择和源轨迹后重新导出。

平衡复核在 Bash 中直接向 `gmx energy` 输入物理量和结束标记。退出 70 时，`*_INSUFFICIENT_SAMPLES` 表示尾段点数不足，核对实际 EDR 和 `nstenergy`；`*_INVALID_SAMPLES` 提醒检查 XVG 数值和时间严格递增性。两者均不计算尾段均值或漂移，也不能判为失稳。只有点数足且尾段均值或两半均值差超出指定范围时才报 `*_UNSTABLE`；不要拿 gmx energy 的全段统计替代尾段复核。若提取命令失败，先查 EDR 和所选物理量，再用原种子的 `resume` 复核，不重跑已完成的生产段。

以下只演示含水周期盒的连续步号、全体系 TRR 和单个 λ 窗输出；要求 GROMACS 可识别 `Water` 组。示例温压耦合、截断和极短步数不构成生产协议。按力场、盒尺寸和系综重审参数；未定义 A/B 态差异或未采齐窗口时，不能据此报告自由能变化。预检不会执行 grompp 或验证检查点接续。

```json mcp=md_system_preflight case=gromacs_contiguous_trr
{
  "system_asset_ref": "periodic fixture",
  "topology_ref": "input.top",
  "coordinate_ref": "input.gro",
  "force_field_ref": "fixture",
  "backend_profile_ref": "gromacs",
  "box_ref": "periodic fixture",
  "parameters": {
    "gromacs_pipeline": {
      "seeds": [17],
      "require_contiguous_time": true,
      "production_max_hours": 0.5,
      "mdp": {
        "em": "integrator=steep\nnsteps=30\nemtol=100\nrcoulomb=0.8\nrvdw=0.8\nrlist=0.8\ncoulombtype=PME",
        "nvt": "integrator=md\nnsteps=100\ndt=0.002\ntcoupl=v-rescale\ngen-vel=yes\nrcoulomb=0.8\nrvdw=0.8\nrlist=0.8\ncoulombtype=PME\ntc-grps=System\ntau-t=1\nref-t=300",
        "npt": "integrator=md\nnsteps=100\ndt=0.002\ninit-step=100\ntcoupl=v-rescale\npcoupl=C-rescale\ncontinuation=yes\nrcoulomb=0.8\nrvdw=0.8\nrlist=0.8\ncoulombtype=PME\ntc-grps=System\ntau-t=1\nref-t=300\ntau-p=5\nref-p=1\ncompressibility=4.5e-5",
        "production": "integrator=md\nnsteps=103\ndt=0.002\ninit-step=200\ntcoupl=v-rescale\npcoupl=C-rescale\ncontinuation=yes\nnstxout-compressed=10\ncompressed-x-grps=Water\nnstxout=10\nfree-energy=yes\nfep-lambdas=0 0.5 1\ninit-lambda-state=1\ncalc-lambda-neighbors=-1\nnstdhdl=10\nrcoulomb=0.8\nrvdw=0.8\nrlist=0.8\ncoulombtype=PME\ntc-grps=System\ntau-t=1\nref-t=300\ntau-p=5\nref-p=1\ncompressibility=4.5e-5"
      }
    }
  }
}
```
- `md_analysis_interface` 使用 `stride=1` 和 `species` 统计离子或分子。每项给出 name 和 sites，每分子一个位点。水用氧位点和逐一对应的氢对 tips，方向由氧指向最近镜像氢的中点。joint_exposure 表示每层同时出现 C 和 N 的帧比例。用 `layer_rdf_edges_nm` 配合 `layer_geometry=slab` 做边界截断修正，默认 lateral 为面内投影。非均匀轨迹显式声明 `sampling_tick_ps` 与 `max_interval_ps`，按实际可见端点计算，不使用等间隔自相关诊断。
- 超过 1024 帧且无快照时默认省略逐帧大数组。桥接使用 `detail=full`、`response_detail=full`。独立副本读取失败可用 `isolate_failures=true` 保留成功种子的状态。恢复时传回完整 JSON，已关闭分段更换可用 `rebuild_changed=true` 重算对应副本。增长中的文件若前缀变更，先核实来源再弃用该副本旧状态。
- 周期反应坐标声明 `period` 和 `cv_unit`，网格恰好覆盖一周期，核对首末窗重叠。COLVAR 续段放入 `colvar.continuations`，重复区间的时间、CV 和 rbias 必须一致。参考箱差值和最小值归零的 PMF 分别查看。
- `md_engine_plumed_plan` 可渲染距离或扭转角的伞窗和良调谐元动力学输入。使用返回的 `analysis_inputs`，补齐输出文件的实际路径以及公共平衡后时间范围，再调用 `md_analysis_bias`。两轴使用 `protocol.axes`，PLUMED 原子编号从 1 开始转换，距离使用 nm、扭转角使用 rad。良调谐两轴续算时传原 `protocol_sha256`、经确认的完整 `hills_text` 及 `hills_sha256`，并用引擎检查点的 `checkpoint_step`、原偏置的 `bias_start_step`、积分 `dt_ps` 和 `origin_ps`（默认 0）核对末次沉积。仅当 HILLS 的时间、核宽度与偏置因子相符才渲染 `RESTART`。这一步检查文本和调用契约；实际执行前仍须核对原生检查点、HILLS 实际文件及 COLVAR 的追加边界。[PLUMED 2.9 METAD](https://www.plumed.org/doc-v2.9/user-doc/html/_m_e_t_a_d.html)

```json mcp=md_engine_plumed_plan case=two_cv_metadynamics
{
  "protocol": {
    "axes": [
      {"name": "phi", "cv": "torsion", "atoms": [0, 1, 2, 3], "edges": [-3.141592653589793, 0, 3.141592653589793]},
      {"name": "dist", "cv": "distance", "atoms": [0, 4], "edges": [0, 0.5, 1.0]}
    ],
    "temperature_k": 300,
    "print_stride": 10,
    "metadynamics": {"sigma": [0.2, 0.05], "height_kj_mol": 1.2, "pace_steps": 20, "bias_factor": 8, "grid_bins": [32, 24]}
  }
}
```
- `joint_blocks=true` 配合完整分析和 `stride=1` 返回逐副本连续分块。每块含积分步、ps 时间区间、C/N 浓度均值、同帧浓度乘积均值和联合占据帧数，同时提供拓扑及轨迹 SHA-256。下游可由同一块的三个矩计算浓度协方差，独立性仍需结合采样诊断判断。

## Recover trajectories and hand off labels

Discover the full `md_analysis_aimd` schema on `md-analysis`. In `ingest`, give each restart segment its own paths, a consistent mother `trajectory_id`, and its step and time offsets. Use `time_path` for explicit variable-step timing. With `report_stale_segments=true`, `inspect` identifies changed artifacts. To recover an open tail, send the suffix from `start_segment` and use `replace_open_tail_paths=true` when replacement paths are needed. A closed repair segment with `fill_missing_steps=true` requires matching overlap on both sides. On `gap_repair_anchor_missing`, obtain both anchors. Check the discontinuities, pending tail and recovered frames before sampling.

The earlier frame is retained on overlap. A later failed or SCF-limit evaluation cannot be silently dropped behind an earlier unknown SCF status. On `restart_overlap_conflict`, inspect both native evaluations and recover the earlier log before joining. If both logs confirm failure, sampling excludes that step and breaks lag pairs there. If evidence remains unresolved, keep the runs separate. For a legacy join reporting `parser_refresh_from_segment`, replay the sealed suffix with `replace_changed_suffix=true` before using it.

Use `format="qe_pw_output"` for a closed PWscf stdout from a single run within the 16 MiB and 4096-configuration replay limits. Split concatenated restarts. The ASE reader converts Ry and Ry/bohr, and changes the native stress to tensile-positive eV/Å³. The step key is a printed-configuration ordinal mapped by `first_native_step`, `step_interval` and `step_offset`. Supply `timestep_fs` or `time_path` only if you can establish the save grid. Dynamics footer temperature and kinetic energy stay unavailable because their positions in stdout do not identify the matching electronic geometry. For `vc-md`, each evaluated position card needs its own cell. A label requires an aligned explicit-cell `calculation='scf'` input and a converged single-point output. Choose `potential_ev` with fixed occupations or `electronic_free_energy_ev` when stdout reports the smearing contribution. Use a QE-specific energy reference. Without either basis, the printed value remains in `qe_total_energy_ev` for inspection. [Quantum ESPRESSO INPUT_PW](https://www.quantum-espresso.org/Doc/INPUT_PW.html)

Use native PWscf stdout with total energy in Ry, [Cartesian forces in Ry/au](https://github.com/QEF/q-e/blob/develop/PW/src/forces.f90) and the first [stress columns in Ry/bohr³](https://github.com/QEF/q-e/blob/develop/PW/src/stress.f90). If unit validation fails, recover the original stdout before replay so the ASE conversion runs only once.

```json mcp=md_analysis_aimd case=pwscf-replay
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "ingest", "store_path": "qe.db",
    "segments": [{
      "format": "qe_pw_output", "path": "md.pwo", "input_path": "md.pwi",
      "expected_last_step": 1, "timestep_fs": 1, "trajectory_id": "qe-test",
      "method_ref": "qe-pbe", "source_kind": "synthetic"
    }]
  }
}
```

After ingestion run `inspect` on `qe.db`. In `segments.items[i].companions.pwscf.input_metadata.sites`, look up each atom's `atom_types_1based` value in `species_labels_in_type_order` (type 2 means the second label, e.g. Fe2). Each `explicit_cartesian_if_pos` entry gives `atom_1based` and the x/y/z `if_pos` flags: 0 fixes that component, 1 permits motion. These are input constraints, not measured motion.

**固定原子为何还有力？** 对配对输入的 QE `relax`，`md_analysis_aimd` 的 `frame.forces_ev_per_angstrom` 保留 stdout 原始力；固定位置并不要求该处势能梯度为零。看 `qe_relax_force_review` 的全帧原子力模长最大值：`raw_max` 含固定原子，`fully_free_max` 只含三个方向均可动的原子，`projected_max` 还包含部分可动原子的自由分量。后两者无相应原子时为空。按原子分页的投影向量来自输入的笛卡尔 `if_pos`，不是读取 XML；缺显式掩码、原子顺序未核或另有约束时只看原始力。核验优化终止要回到原生终止原因和收敛条件，不能以单帧最大力、SCF 收敛或未评价的试探坐标代替。

Check `pwscf.site_label_check` (`matched` or `incomplete`) separately from `pwscf.force_type_check` (`observed_rows_match_input` or `no_force_table`). Without a paired input both report `no_input`; do not infer labels or constraints from element symbols.

In CP2K segments `input_path` records the literal input's run type, ensemble and explicit timestep. Compare the timestep to the ingest declaration and the run type to available native log or energy evidence. Input files that use preprocessing report unresolved metadata. Supply a resolved input copy for crosschecks. CP2K input metadata alone does not establish convergence or validate same-element atom permutations.

Before recovery, use `inspect_engine_run` to audit a literal CP2K input or explicit-cell QE input. Map declared file references to local copies in `artifacts`. CP2K reports literal basis, potential and `EXT_RESTART` file references. For QE, check the `ATOMIC_SPECIES` filenames and preserve the declared `prefix`, `outdir` and `restart_mode`. The optional native log reads the first and last 256 KiB for the version, available progress markers and terminal text. A terminal marker provides neither an exit code nor a geometry or SCF match. Log pseudopotential filenames and local file digests document separate evidence. Preserve the original pseudopotential source and the execution receipt. [CP2K EXT_RESTART](https://manual.cp2k.org/cp2k-2025_1-branch/CP2K_INPUT/EXT_RESTART.html) · [Quantum ESPRESSO INPUT_PW](https://www.quantum-espresso.org/Doc/INPUT_PW.html)

```json mcp=md_analysis_aimd case=inspect-qe-run
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "inspect_engine_run", "engine": "qe", "input_path": "md.pwi",
    "output_path": "md.pwo", "expected_version": "7.4.1",
    "artifacts": {"O.upf": "pseudos/O.upf", "H.upf": "pseudos/H.upf"}
  }
}
```

只剩 QE 输入和 stdout 时，先查 `log.version`、`log.path` 和 `log.whole_file_sha256`，缺 UPF 仍可查看版本。若另存有同次运行的 `data-file-schema.xml`，在上述请求指定 `qe_xml_path` 和 `log_mode="full"`。只读 `qe_version_review` 区分 stdout 的 PWSCF 头与 XML 的 `general_info/creator`，不把 `xml_format` 当作引擎版本。计算类型、终止时间与已评估能量序列相符才对照两个版本。单源、截断、无法对应或超出核对上限时不判一致；显式冲突请核对原文件。即使版本相符，也不能替代缺失的 `version.log`、`version.err` 或证明原可执行文件身份。

If inspection reports missing copies, reconcile their literal names and add the matching files. On version or output identity conflicts, recover the matching output and rerun inspection. For QE restart preserve the original compatible `.save` contents and check the restart requirements and parallel layout of that QE version. Recover each finished stdout separately and use supported `step_offset` and `time_offset_fs` to join verified trajectory segments. For CP2K recover the matching restart file, position and companion outputs. Ingest the supported formats to check SCF and geometry before selecting frames or binding labels.

For `engine_log_middle_not_inspected`, rerun the same request on stable stdout with `log_mode="full"`. This streams the file and returns `whole_file_sha256` and the scanned byte count. A fatal marker anywhere in the scanned lines blocks inspection even if a termination marker follows it. For repeated headers, split stdout by run before reinspection. For conflicting QE pseudopotential filenames, recover the stdout and artifact copies from the same execution and verify the label list. Incomplete trailing lines contribute to the digest and provide no termination evidence.

For constrained or biased dynamics, `bias_evidence` joins a project-local, SHA-256-pinned CSV to observed AIMD steps and times. Each method uses `step,time_fs,cv` followed by its declared columns. Use comparable, uniform production observations with no gaps or rejected SCF. The optional distance CV crosscheck uses the listed zero-based atom pair and minimum-image geometry. Supply engine version, signed multiplier convention and the metric derivation in the method evidence referenced by `method_ref`.

- Blue Moon uses `lambda,metric_weight,metric_correction`. Provide the positive inverse-square-root metric weight and the already derived additive correction in energy per declared CV unit. The response gives the weighted mean of signed multiplier plus correction at one fixed target and the metric weight ESS. `integrate_blue_moon` verifies each window again and integrates these gradients by trapezoidal quadrature relative to the first target. Keep the CV, Hamiltonian, temperature, constraints and signed convention consistent. Check equilibration, autocorrelation and spacing between targets separately. [Sprik and Ciccotti, 1998](https://doi.org/10.1063/1.477419)
- Umbrella uses `bias`. It checks the declared harmonic bias including periodic CV wrapping when applicable. Collect `wham_window` across windows with matching temperature, CV units, period and Hamiltonian, then call `md_analysis_bias` to check overlap and calculate PMF.
- Well-tempered metadynamics uses `bias,offset_ct`. Supply independently recorded, time-aligned V and c(t). Pass the returned `metadynamics` object to `md_analysis_bias`. Check weight concentration and independent sampling there. [PLUMED REWEIGHT_METAD](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_w_e_i_g_h_t__m_e_t_a_d.html)

For well-tempered trajectories already recording `metad.rbias` with `CALC_RCT`, pass the original COLVAR and its SHA-256 with `colvar`. Name the CV and rbias fields from `#! FIELDS`, declare their units, and supply the first global step, save stride and any physical time offset. AIMD matches each selected row to the trajectory time and SCF status before passing the samples and corrected bias to the PMF tool. Use a single continuous, uniform COLVAR segment per call. For a reset or a partial row, recover the complete segment and verify the new origin and digest. [PLUMED METAD](https://www.plumed.org/doc-v2.10/user-doc/html/_m_e_t_a_d.html)

```json mcp=md_analysis_aimd case=plumed-rbias-evidence
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "bias_evidence", "store_path": "constraint.db",
    "observation_path": "COLVAR",
    "observation_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "colvar": {
      "cv_field": "distance", "rbias_field": "metad.rbias", "time_unit": "ps",
      "first_step": 0, "step_interval": 2, "time_offset_fs": 100
    },
    "options": {
      "cv_unit": "nm", "temperature_k": 300, "energy_unit": "kJ/mol",
      "method_ref": "plumed-wt-distance", "distance_atoms": [0, 1],
      "method": {"kind": "well_tempered_metadynamics", "bias_factor": 8}
    }
  }
}
```

```json mcp=md_analysis_aimd case=blue-moon-evidence
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "bias_evidence", "store_path": "constraint.db",
    "observation_path": "constraint.csv",
    "observation_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "options": {
      "cv_unit": "angstrom", "temperature_k": 300, "energy_unit": "kJ/mol",
      "method_ref": "constraint-gradient-convention", "distance_atoms": [0, 1],
      "method": {"kind": "blue_moon", "target": 1, "target_tolerance": 0.001, "multiplier_to_gradient_sign": -1}
    }
  }
}
```

On a mismatch check the hash, physical time origin, CV and SCF evidence. Correct the source mapping and pin the new evidence before retrying. These checks audit normalized terms. The original constraint or bias artifacts still establish how those terms were produced.

Supply integration windows in increasing target order with distinct observation hashes. Replace the illustrative digests with the SHA-256 of each CSV. Check `relative_free_energy_kj_mol`, `metric_weight_ess` and `evidence_sha256` in each window. The weight ESS measures concentration of the metric weights. The [propagated standard error](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty) combines the two trapezoid weights of each interior gradient before squaring. It assumes independent windows and excludes quadrature bias. If a window lacks block errors, extend that window and reintegrate. Earlier complete prefixes remain usable. Treat errors as provisional when blocks or windows are correlated.

```json mcp=md_analysis_aimd case=blue-moon-integration
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "integrate_blue_moon",
    "windows": [
      {
        "store_path": "constraint-1.db", "observation_path": "constraint-1.csv",
        "observation_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "options": {
          "cv_unit": "angstrom", "temperature_k": 300, "energy_unit": "kJ/mol",
          "method_ref": "constraint-gradient-convention", "distance_atoms": [0, 1],
          "method": {"kind": "blue_moon", "target": 1, "target_tolerance": 0.001, "multiplier_to_gradient_sign": -1}
        }
      },
      {
        "store_path": "constraint-2.db", "observation_path": "constraint-2.csv",
        "observation_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
        "options": {
          "cv_unit": "angstrom", "temperature_k": 300, "energy_unit": "kJ/mol",
          "method_ref": "constraint-gradient-convention", "distance_atoms": [0, 1],
          "method": {"kind": "blue_moon", "target": 2, "target_tolerance": 0.001, "multiplier_to_gradient_sign": -1}
        }
      }
    ]
  }
}
```

For i-PI, `ipi_centroid` merges one native positions XYZ stream per bead in zero-based bead order. Supply the saved step origin, stride, physical time origin and integration timestep. The tool derives time from that declared grid and reports steps missing any or all beads. Use `max_link_distance_angstrom` when links may cross periodic boundaries. Choose a physically justified bound shorter than half the shortest periodic lattice translation. Without a bound, supply positions already unwrapped into a common image. A centroid describes the ring geometry and carries no electronic energy, force or stress label. Coordinate and cell output use Å. Same-element atom permutations are unverified. [i-PI output tags](https://docs.ipi-code.org/output-tags.html)

Set `first_step` and `last_step` to bound the requested centroid window. The reader counts decoded frames per bead and streams complete frames before or after the window without retaining their coordinates. Use the window-local result with its source artifact hashes. Missing bead frames, bad geometry and truncated tails remain explicit. The exported centroid remains a path-integral ring-polymer centroid and is not an individual bead or an independently equilibrated classical structure.

```json mcp=md_analysis_aimd case=ipi-centroid
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "ipi_centroid",
    "bead_paths": ["positions_0.xyz", "positions_1.xyz"],
    "options": {
      "first_saved_step": 1, "first_time_fs": 0, "timestep_fs": 0.5,
      "save_stride": 2, "last_step": 7, "max_link_distance_angstrom": 2
    }
  }
}
```

Compare `frame_count`, `rejected_steps`, `missing_examples` and `truncated_bead_tails` before publishing. Wait for incomplete writes to finish or narrow the window to complete steps. Publish by adding `destination` to the request and setting `execute=true`. Choose a new project-local directory. Read the resulting EXTXYZ together with its manifest, which records the accepted steps and the input hashes.

With `pause_on_companion_conflict=true`, an open segment also stops before duplicate companion steps or conflicting energy, stress, force, atom-order or cell-volume evidence. Check the companion path and native step in `pending_tail`. Correct the uncommitted record before resupplying the segment. The parser starts at the complete-frame watermark when the committed prefixes can be verified. A change without a verifiable prefix replays the affected segment and checks all prior complete frames. A change to already committed evidence requires the corresponding sealed suffix replacement or a separately rebuilt store. Use the same save cadence for CP2K cell and position files. [CP2K 2025.1 CELL](https://manual.cp2k.org/cp2k-2025_1-branch/CP2K_INPUT/MOTION/PRINT/CELL.html)

For a verified append to a sparse indexed velocity stream, `late_velocity_frames_updated` counts retroactive fills at existing steps whose stored physical times and atom order agree. These fills reuse committed position records. A changed time, existing velocity or changed frame ownership requires full verification of the affected segment before replacement.

Use `export_window` to hand a contiguous uniform window to `md_analysis_interface`. The returned `interface_inputs` carries the verified frame interval, step increment and time origin. Pass this grid unchanged. `discard_ps` is an inclusive cutoff in absolute ps: for 10.0–10.7 fs at 0.1 fs intervals, 0.0103 ps retains the five frames starting at 10.3 fs. Supply the downstream atom selections and, if needed, independently mapped charges in the same atom order. The export rejects gaps and nonuniform cadence because the shared AIMD reader reconstructs time from a constant interval. Choose a uniform continuous window or use the native time-aware AIMD analysis for mixed cadence. The manifest pins the source files, native step references and exported EXTXYZ.

For a campaign handoff, copy `input_sha256` to the downstream `md_analysis` description alongside the interface output, unchanged `paths` and `topology`, and the export manifest SHA-256 as `sampling_ref`. For a multi-replica handoff supply the union of the verified exports' path-to-hash maps. `sampling_weighting=uniform_saved_frame_grid` describes the producer window. Kinetics still requires its own marker-to-species mapping, activity assumptions and evidence for independent blocks or replicas.

```json mcp=md_analysis_aimd case=interface-window
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "export_window", "store_path": "native.db", "destination": "interface-window",
    "first_step": 0, "last_step": 7
  }
}
```

VASP `force_path` accepts a step-indexed force XYZ with `i=`, `time=` in fs, ordered elements and explicit `vasp_force_unit`. Any matched XML or OUTCAR force provides a cross-check. Declare the force stream sparse when it is written less often than coordinates. On freshly parsed frames, `force_source` identifies which evidence provided the stored vector. Energy labels still need a verified single point, and `bind` can require the exact role-to-hash map in `expected_artifact_hashes`.

```json mcp=md_analysis_aimd case=indexed-vasp-forces
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "ingest", "store_path": "async-forces.db",
    "segments": [
      {"format": "vasp_xdatcar", "path": "XDATCAR.a", "first_native_step": 0,
       "expected_last_step": 9, "timestep_fs": 1, "trajectory_id": "split-example",
       "velocity_path": "velocity.a.xyz", "velocity_unit": "angstrom/fs", "thermo_path": "OSZICAR.a"},
      {"format": "vasp_xdatcar", "path": "XDATCAR.b", "first_native_step": 0,
       "expected_last_step": 12, "step_offset": 9, "time_offset_fs": 9, "timestep_fs": 1,
       "trajectory_id": "split-example", "velocity_path": "velocity.b.xyz",
       "velocity_unit": "angstrom/fs", "force_path": "force.b.xyz",
       "vasp_force_unit": "eV/angstrom", "thermo_path": "OSZICAR.b",
       "sparse_companions": ["force", "velocity"]}
    ]
  }
}
```

For different output cadences, put only intentionally sparse streams in `sparse_companions`. Their absent rows remain unknown. A truncated mandatory stream pauses an open segment at `complete_frame_watermark`, which records the pending native step and the file to recover. Inspect per-stream parsed and matched counts under the segment's `companions.stream_watermarks`. Repeat the request when the matching file advances, then seal with the expected final step. `source_bytes_hashed` counts artifact bytes hashed for that ingest. The local writer can reuse digests for files with unchanged filesystem fingerprints. Analysis reads still check SHA-256. Seekable inputs resume after verification of the committed byte prefix. A sparse row arriving at or before the committed step triggers a replay to backfill evidence while checking the committed frames.

VASP XML checkpoints follow fully closed top-level calculation elements. CP2K log checkpoints follow the step-keyed MD energy footer. A growing OUTCAR confirms an ionic record when the next ionic iteration begins. The last record can be read when sealing. With `pause_on_companion_conflict=true`, a supplied native log must cover each saved frame. Match the physical time and energy where those fields are available. A log match by itself provides no convergence conclusion. If optional log evidence arrives for committed frames, ingest replays and checks the earlier evidence. The reported byte count includes source and prefix verification, even when only one frame is decoded. A verified prefix digest can be retained when a late companion leaves its boundary unchanged. XML ionic kinetic energy is used where reported and cross-checked against matched OSZICAR kinetic energy. The parser uses the calculation records also consumed by ASE 3.29.0. [VASP XML](https://vasp.at/wiki/Vasprun.xml) · [CP2K MOTION/PRINT](https://manual.cp2k.org/trunk/CP2K_INPUT/MOTION/PRINT.html)

If `inspect` or `ingest` returns `parser_refresh_from_segment`, the cached frames remain available for inspection. Revalidate affected native evidence before DFT labeling. For sealed runs, supply the complete suffix starting at that index with `replace_changed_suffix=true` and each `expected_last_step`. The first replay refreshes legacy parser results even when file digests match. Subsequent identical replays reuse the refreshed segments. For an open segment, finish or reingest it in a new store.

```json mcp=md_analysis_aimd case=xml-log-watermark
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "ingest", "store_path": "xml-tail.db",
    "segments": [{
      "format": "vasprun_xml", "path": "vasprun.xml", "log_path": "OUTCAR",
      "first_native_step": 1, "expected_last_step": 4, "trajectory_id": "xml-example",
      "allow_partial_tail": true, "pause_on_companion_conflict": true
    }]
  }
}
```

```json mcp=md_analysis_aimd case=asynchronous-watermark
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "ingest", "store_path": "async.db",
    "segments": [{
      "format": "cp2k_xyz", "path": "async-pos.xyz",
      "fixed_cell_angstrom": [[8, 0, 0], [0, 8, 0], [0, 0, 8]],
      "pressure_path": "async-pressure.csv", "pressure_kind": "thermodynamic",
      "pressure_unit": "bar", "velocity_path": "async-vel.xyz",
      "velocity_unit": "angstrom/fs", "sparse_companions": ["velocity"],
      "first_native_step": 0, "expected_last_step": 3, "allow_partial_tail": true,
      "pause_on_companion_conflict": true
    }]
  }
}
```

With `pause_on_companion_conflict` on an open segment, a mandatory missing row or timestamp disagreement commits the validated prefix. Use the exact native step and companion path in `complete_frame_watermark` to repair the source. For seekable mandatory streams, correcting only the uncommitted remainder resumes at the verified prefix. Other replacements replay the open segment to compare previously committed evidence. A sealed update still rolls back on a conflict.

CP2K force XYZ, energy and cell tables and VASP force XYZ and OSZICAR can also resume from committed offsets. Keep the native step and time on each companion row. For a CP2K trajectory with asynchronous writes, the following request waits for the matching cell, energy, force, velocity and stress evidence. Repeat it after the producer finishes the pending row. Set `allow_partial_tail=false` once the final step is present in every mandatory stream.

For CP2K `.ener`, keep the native columns in order, with time in fs, kinetic energy in atomic units, temperature in K, potential and conserved energies in atomic units and elapsed time in seconds. An appended header after a restart must preserve these units. Check `error.path` for the affected companion and recover the original table before resuming if a converted column is present.

```json mcp=md_analysis_aimd case=multi-stream-watermark
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "ingest", "store_path": "multi.db",
    "segments": [{
      "format": "cp2k_xyz", "path": "multi-pos.xyz", "force_path": "multi-frc.xyz",
      "cell_path": "multi.cell", "thermo_path": "multi.ener",
      "velocity_path": "multi-vel.xyz", "velocity_unit": "angstrom/ps",
      "stress_path": "multi-stress.csv", "stress_unit": "kbar", "stress_sign": "pressure_positive",
      "first_native_step": 0, "expected_last_step": 3, "allow_partial_tail": true,
      "pause_on_companion_conflict": true, "trajectory_id": "async-example"
    }]
  }
}
```

Use `velocity_path` for either engine when an ordered XYZ series provides the native step via `i=` and the physical time via `time=` in fs. Declare the source velocity units and use aligned positions, species and timestamps from the same run. Here the input is a three-frame CP2K segment with a thermodynamic pressure side table.

```json mcp=md_analysis_aimd case=ingest-velocity
{
  "project_root": "/absolute/project",
  "execute": true,
  "request": {
    "operation": "ingest",
    "store_path": "run.db",
    "segments": [{
      "format": "cp2k_xyz", "path": "run-pos.xyz",
      "velocity_path": "run-vel.xyz", "velocity_unit": "angstrom/ps",
      "pressure_path": "pressure.csv", "pressure_kind": "thermodynamic", "pressure_unit": "bar",
      "fixed_cell_angstrom": [[8, 0, 0], [0, 8, 0], [0, 0, 8]],
      "trajectory_id": "mother-example", "first_native_step": 0, "expected_last_step": 2
    }]
  }
}
```

`frame` reports stress as tensile-positive eV/Å³ in xx, yy, zz, yz, xz, xy order. A matching VASP OUTCAR ionic force block can supply stress, alongside vasprun.xml, CP2K stress or a declared stress CSV. Supply `pressure_path`, `pressure_unit` and `pressure_kind` together for a step-indexed scalar CSV. In GPa, hydrostatic pressure from a stress tensor is minus one third of its trace. A scalar declared as `hydrostatic_stress` is checked against that trace when available. `thermodynamic` pressure may include kinetic or other contributions. Missing tensor evidence leaves stress unavailable, and the presence of pressure samples alone leaves ensemble equilibration unassessed.

With `analyze`, use the equilibrated window and the ensemble actually run. The following example checks an arithmetic pressure mean in a declared NPT window and reports a velocity-derived temperature for three kinetic degrees of freedom.

```json mcp=md_analysis_aimd case=npt-health
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "analyze", "store_path": "run.db",
    "options": {
      "ensemble": "NPT", "first_step": 0, "last_step": 2,
      "dynamics_context": {
        "evidence_ref": "fixture-input-md", "integrator": "velocity Verlet",
        "thermostat": "CSVR", "barostat": "isotropic",
        "constraint_dof_beyond_frozen": 0, "removed_com_dof": 0
      },
      "target_pressure_gpa": 0.1, "pressure_tolerance_gpa": 0.005
    }
  }
}
```

Velocity-derived temperature uses Cartesian lab-frame velocities and the declared DOF. Provide isotope mass overrides and account for constrained atoms and removed center-of-mass motion in the source velocities and DOF. For NVE, select reported kinetic energy or velocities as a consistent basis. For NVT or NPT, set `extended_energy_applicable` only when the reported extended conserved term matches the integrator and coupling terms. Known failed or ambiguous SCF frames break the statistics. Use `scf_policy="converged_only"` when convergence must be documented. Pressure targets require thermodynamic pressure evidence, and density uses total mass over the periodic cell volume. Effective sample size is conditional on the observed uniform cadence and selected window.

Record the actual integrator, thermostat, barostat and input or log reference in `dynamics_context`. It is caller-supplied evidence. When both DOF reductions are given, kinetic DOF equals three times the unfrozen atom count minus the additional constraints and removed COM degrees. The atom velocities must already reflect those removals. Reported thermodynamic means describe the saved frames. Target comparisons require a complete uniform window. Check `energy_basis_counts` before interpreting a drift. When VASP XML electronic free energy without its PSTRESS volume term is joined to OSZICAR-only F, the analysis leaves the mixed mean and drift verdict unresolved. Inspect individual source windows for comparable quantities.

Check `source_calculation_mode_counts` and `drift_applicability`. A window with known non-MD or mixed modes leaves the ensemble verdict unset. A changing cell leaves the fixed-cell NVE energy-drift verdict unset. For coupled or extended dynamics, confirm the actual conserved quantity against the input and engine documentation. [VASP MDALGO](https://vasp.at/wiki/MDALGO)

```json mcp=md_analysis_aimd case=mixed-vasp-energy-health
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "analyze", "store_path": "mixed.db",
    "options": {"ensemble": "NVE", "max_abs_drift_ev_per_atom_ps": 0.01}
  }
}
```

For a geometric surface concentration, specify two periodic `surface_cell_axes`. Each frame divides the selected near-surface count by the area spanned by those lattice vectors in Å². The observable is an areal number density for the declared selections and cutoff. For a slab with two interfaces, explicitly select the side or sides to interpret.

```json mcp=md_analysis_aimd case=interfacial-areal-density
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "analyze", "store_path": "variable.db",
    "options": {
      "ensemble": "NPT", "target_pressure_gpa": 0.1, "pressure_tolerance_gpa": 0.005,
      "observable": "interface_oxygen_per_angstrom2",
      "correlation_lag_edges_fs": [1, 2, 3, 4], "max_correlation_interval_fs": 3,
      "interface": {
        "surface_atoms": [0], "oxygen_atoms": [1], "coordination_cutoff_angstrom": 4.5,
        "surface_cell_axes": [0, 1]
      }
    }
  }
}
```

For irregular saves, inspect `sampling.physical_lag_correlation`. It reports a paired Pearson coefficient against observed time differences in each half-open lag bin. Pairs end at missing observables, rejected SCF frames, source gaps or the declared maximum interval. Each pair gets equal weight, so denser saves can contribute more. A bin with insufficient pairs or constant values has no coefficient. These bins do not imply an effective sample size or a recommended stride.

Use `frozen_atoms` with zero-based indices when computing kinetic energy from the remaining atoms. The supplied DOF must fit the active atoms. Velocity-based NVE drift is fitted within contiguous blocks of the same velocity origin. Enable `pressure_tensor_statistics` for the six compression-positive components of minus the Cauchy stress, in GPa. Compare the observation count and `source_counts` with the analyzed frame count to identify missing tensor evidence and mixed sources.

Use `uncertainty_block_frames` for a conditional standard error and 95% Student t interval for the selected observable. Use a stationary, uniform-cadence production window and compare several block lengths against the estimated correlation time. Each block has the same number of observations. Gaps, missing records and velocity origin changes end the current block. Partial blocks are counted and excluded. Check the number of complete blocks and the returned applicability status before relying on the interval. [Flyvbjerg and Petersen, 1989](https://doi.org/10.1063/1.457480)

With four or more compatible blocks, the uncertainty result also reports the early and late block means and their difference. This comparison describes the requested window. Use it alongside physical equilibration evidence when choosing a production window.

```json mcp=md_analysis_aimd case=pressure-block-uncertainty
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "analyze", "store_path": "pressure-blocks.db",
    "options": {
      "ensemble": "NPT", "observable": "reported_thermodynamic_pressure_gpa",
      "uncertainty_block_frames": 4
    }
  }
}
```

```json mcp=md_analysis_aimd case=nve-pressure-tensor
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "analyze", "store_path": "thermo.db",
    "options": {
      "ensemble": "NVE", "nve_kinetic_source": "velocities", "frozen_atoms": [0],
      "kinetic_degrees_of_freedom": 3, "pressure_tensor_statistics": true,
      "max_abs_drift_ev_per_atom_ps": 0.1
    }
  }
}
```

Use `vibrations` to compare reported and coordinate-derived velocity series in separate calls. A VASP CONTCAR can provide one raw Cartesian snapshot with `velocity_contcar_path`, its native step and segment-local time. Ingest checks cell, positions and atom order. For coordinate differences, declare a physical displacement bound below half the shortest periodic lattice vector. The centered stencil uses actual neighbor times, and `remove_cell_affine` uses fractional differences and the midpoint cell under cell motion. A missing observation, rejected SCF step, unsafe interval or unavailable velocity breaks the series. Compare the reported frame evidence before interpreting derivative amplitudes near Nyquist.

```json mcp=md_analysis_aimd case=vasp-snapshot-velocity
{
  "project_root": "/absolute/project",
  "execute": true,
  "request": {
    "operation": "ingest", "store_path": "vasp-velocity.db",
    "segments": [{
      "format": "vasp_xdatcar", "path": "XDATCAR", "timestep_fs": 1,
      "first_native_step": 0, "expected_last_step": 1,
      "velocity_contcar_path": "CONTCAR",
      "velocity_contcar_native_step": 1, "velocity_contcar_time_fs": 1
    }]
  }
}
```

```json mcp=md_analysis_aimd case=velocity-spectrum
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "vibrations", "store_path": "oscillator.db",
    "options": {
      "velocity_source": "coordinate_difference", "displacement_bound_angstrom": 0.1,
      "sampling_interval_fs": 1, "block_frames": 64, "window": "hann", "sample_limit": 2,
      "grouping": "element", "spectral_block_limit": 1, "spectral_uncertainty": true
    }
  }
}
```

To keep the complete result from one pass, set top-level `execute=true` and add `"destination":"velocity-review"` inside the `vibrations` request. Choose a new project directory. If you previewed first, pass its `evidence_sha256` as `request.expected_evidence_sha256`. No report is written if the evidence changed, no uniform block is complete, or power is zero. A successful call returns `manifest_path` and `manifest_sha256`. Reopen the editable `velocity-power.plot.json` and `vacf.plot.json` or their PNG previews. The response stays paged. The bundle stores all requested frequency bins, groups and lags in `analysis.json`, `velocity-power.csv` and `vacf.csv`; numbered group columns follow `manifest.json`'s zero-based `group_labels` order. The total density and optional conditional SEM are tabulated per THz and per inverse centimetre, using the reciprocal scale factor for density. These are **velocity spectra, not infrared absorption intensities**. Use observed bins only; no unresolved peak or alias correction is inferred.

For a comparison without the trajectories or caches, keep each original `manifest.json` and adjacent `analysis.json`. Set `request.operation="compare_vibrations"`, omit `store_path`, and supply `request.reports` (2–6 entries containing distinct short `label`, `manifest_path` and `manifest_sha256`, up to 64 MiB total analysis JSON). Use a common `request.frequency_edges_thz` such as `[0,20,60,100]`. Each band sums native bin densities times that run's bin width; left endpoints count, only the last right endpoint counts. Each denominator is the original **full sampled power**, not the common band or the visible plot window. Check `normalization_bin_range_thz`, `common_upper_bound_thz` (including Nyquist and any analysis cutoff), `jointly_observed_bands`, and `varying_settings`. An empty band or one exceeding that run's frequency coverage has null fraction. A shared frequency range does not guarantee equal resolution, velocity source, atom selection, weighting or temperature. `kinetic_temperature_k` is null without declared degrees of freedom; it is never a thermostat target. No band SEM is inferred from correlated per-bin errors. For a native-grid overlay and `bands.csv`, also set `request.destination` to a new directory and top-level `execute=true`.

VACF uses rectangular contiguous blocks and normalizes by the zero lag. The spectrum uses the declared taper and a one-sided periodogram, normalized by the discrete integral over THz. Check the number of completed blocks, discarded samples, Nyquist and frequency-bin width. A different observed cadence starts a fresh block and shorter blocks remain unused. Use the velocity preview to inspect irregular time grids, then choose a verified sampling interval or a contiguous window. Declare frozen atoms, isotope masses and kinetic degrees of freedom where applicable. General constraints and center-of-mass removal require the corresponding source coordinates or velocities and a justified DOF. Spectral assignment and convergence require separate evidence.

With `spectral_uncertainty=true` and at least three complete blocks, the total spectrum includes per-bin standard errors. The delta method propagates the covariance between each bin's power and the integrated power used to normalize it. Errors share the frequency page and are conditional on independent, stationary block spectra. Increase the block length and compare estimates before interpreting peak variability.

Group densities sum bin-by-bin to the total spectrum when all group pages are read. Molecule groups partition the active atoms by explicit zero-based membership and sum atomic power within each molecule. For `interface_layer`, exclude the surface indices from active atoms, and provide `interface_surface_atoms` and the nearest-image distance cutoff. An atom that changes membership within a completed spectral block contributes that block to `crossing`. Compare group power fractions and atom-block counts before assigning modes. Group and frequency pages share the global normalization.

Set `analysis_max_frequency_thz` below Nyquist to return only bins up to that frequency. Normalization stays over the full spectrum, and `fraction_of_power_in_frequency_window` reports how much power the window contains. The sampled trajectory alone leaves aliasing unassessed.

```json mcp=md_analysis_aimd case=velocity-frequency-window
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "vibrations", "store_path": "thermo.db", "bin_limit": 8, "group_limit": 1,
    "options": {
      "velocity_source": "reported", "sampling_interval_fs": 1, "block_frames": 32,
      "window": "boxcar", "grouping": "element", "mass_weighted": false,
      "analysis_max_frequency_thz": 100
    }
  }
}
```

This example previews a second batch after binding the first. Replace the project path and both hashes with the verified artifacts returned by the preceding `select` and `bind` calls.

```json mcp=md_analysis_aimd case=feedback
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "select",
    "store_path": "run.db",
    "options": {"minimum_spacing_fs": 1, "per_stratum": 2, "max_frames": 2},
    "feedback": {
      "selection_manifest_path": "selected/manifest.json",
      "selection_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "training_manifest_path": "training/manifest.json",
      "training_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "split": "train"
    }
  }
}
```

Set the physical spacing, frame limit and export byte budget for the intended sampling window. Use `local_environment` and `minimum_environment_distance_angstrom` when novelty relative to accepted labels matters. Feedback excludes accepted and previously proposed steps in the pinned mother trajectory. Use `retry_steps` for unaccepted proposals and check `retry_evidence` for the pinned rejection reason, missing label or unknown prior outcome. Correct the specific label artifact or use the existing split for that mother trajectory before binding again. Review `unavailable_steps` when a requested retry or accepted anchor is missing.

Use caller-supplied `force_disagreement` to rank retry steps by eV/Å scores computed on the same geometry and atom order. Provide the reference and the score definition, for example the maximum atomic force disagreement across an ensemble. Spacing from accepted anchors and the new batch still applies. The ranked score guides sampling and provides no DFT error estimate on its own. [DeePMD-kit model deviation](https://docs.deepmodeling.com/projects/deepmd/en/r2/test/model-deviation.html)

```json mcp=md_analysis_aimd case=feedback-disagreement
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "select", "store_path": "run.db", "destination": "selected-3",
    "options": {"minimum_spacing_fs": 1, "per_stratum": 2, "max_frames": 2},
    "feedback": {
      "selection_manifest_path": "selected-2/manifest.json",
      "selection_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "training_manifest_path": "training-2/manifest.json",
      "training_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "split": "train", "retry_steps": [4],
      "force_disagreement": {
        "source_ref": "ensemble-force-compare-v1",
        "scores": [{"step": 4, "score_ev_per_angstrom": 0.25}]
      }
    }
  }
}
```

Use `pair_event` with two zero-based atom indices, entry and exit distance thresholds, and a time window in fs. Crossings and context stay inside contiguous observed blocks. To reject short excursions, set `persistence_frames` and optionally `persistence_fs`. Check the first threshold crossing, its periodic image and the confirming observation. Use the resulting contact changes as geometric candidates. Electronic bond assignments and kinetic interpretation require separate evidence.

For skew cells, compare `second_atom_image_shift` against the original row lattice vectors. For example, with a = (10, 0, 0) Å and b = (9, 2, 0) Å, a displacement of (3.75, 0, 0) Å has a shorter image (2.75, 2, 0) Å at shift [−1, 1, 0] when both axes are periodic. A 3.5 Å contact threshold includes that image. Review earlier selections from unreduced cells by rerunning selection on the same store. Displacement, finite-difference velocity and i-PI link checks retain the caller's physical bounds and use the reduced basis for image selection.

```json mcp=md_analysis_aimd case=persistent-contact-change
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "select", "store_path": "events.db", "event_page": {"limit": 2},
    "options": {
      "pair_event": {
        "atoms": [0, 1], "enter_angstrom": 0.7, "leave_angstrom": 1.1,
        "persistence_frames": 2, "persistence_fs": 1,
        "before_fs": 2, "after_fs": 1
      }
    }
  }
}
```

```json mcp=md_analysis_aimd case=pair-neighborhood
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "select", "store_path": "interface.db",
    "options": {
      "minimum_spacing_fs": 1, "per_stratum": 5, "max_frames": 5,
      "pair_event": {
        "atoms": [0, 1], "enter_angstrom": 0.5, "leave_angstrom": 1.0,
        "before_fs": 1, "after_fs": 1
      }
    }
  }
}
```

Pin `prior_event_selections` to earlier published selection manifests when another replica or restart window might replay the same source observations. Matching coordinate-artifact hashes, file frame ordinals and event geometry roles identify replay even when the path or global step changed. An excluded event window contributes no background frames. Geometrically similar events in distinct source artifacts remain eligible. Set `stratify_event_phase=true` for separate before, observation and after strata, subject to the joint spacing and frame budget. Establish independence separately before combining replica-level statistics. Use the returned duplicate count and selection omissions to audit the budget.

```json mcp=md_analysis_aimd case=replayed-event-exclusion
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "select", "store_path": "interface-copy.db",
    "options": {
      "minimum_spacing_fs": 1, "per_stratum": 8, "include_event_background": true,
      "stratify_event_phase": true,
      "pair_event": {
        "atoms": [0, 1], "enter_angstrom": 0.5, "leave_angstrom": 1,
        "before_fs": 1, "after_fs": 1
      }
    },
    "prior_event_selections": [{
      "manifest_path": "baseline-events/manifest.json",
      "manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
    }]
  }
}
```

Use `interface_event` to filter coadsorption, a donor–H–acceptor hydrogen bond or persistent proton reassignment. Coadsorption measures both listed adsorbates against the same site. The hydrogen-bond filter uses the donor–acceptor distance and D–H–A angle in one periodic image arrangement. Transfer detection uses the declared interface oxygen and hydrogen sets. Supply a minimum time between events and inspect the before, entry, confirmation and selected source references.

Use `interface_event_witnesses` when a primary event requires earlier confirmations of other kinds. Each witness shares the requested number of primary atoms, lies inside `lookback_fs`, and comes from the same contiguous observation block. The event carries each matched witness and its periodic images. Set `include_event_background=true` to place frames outside confirmed event windows in separate strata and share the same physical spacing and frame budget. The selected strata represent the sampling design. Their counts cannot estimate equilibrium populations. A causal interpretation requires separate evidence.

`dissociation` takes the departing atom followed by its original coordination centers. It requires a prior observation within the entry distance of any nominated center and persistent separation from all centers past the exit distance. Verify the site list and periodic images. An event-derived selection pins the trajectory source manifest that established its context. If that evidence changes, regenerate the selection before binding or feedback.

`multicenter_binding` takes the mobile atom and at least two centers, or explicit donor–site `coordination_pairs` for several donor atoms. It confirms a return within the entry distance of every listed contact after an observation outside the exit threshold of at least one contact. To restrict it to rebinding after full dissociation, supply `dissociation` as an earlier witness. These are geometric criteria. Electronic evidence and connectivity analysis are needed for chemical bond assignments.

Set `frame_page` and explicitly materialize the selection once in the AIMD store. After that, omit `execute` and `cache_selection`. Pass the returned `evidence_sha256` as `expected_evidence_sha256` for any ordinal offset, in any order or from a new MCP connection. Keep the options, seed and feedback manifest pins fixed. A `selection_cache=hit` verifies the sources and expands only the requested geometry page, with `candidate_rows_scanned=0`. Without a retained selection the read computes the same ordinals and reports `uncached`. The four most recently materialized selections are retained, with a 32 MiB payload budget each. To repair damaged selection rows, repeat the affected page with `cache_selection=true` and `execute=true`. A source change or new feedback receipt requires a fresh evidence pin. These pages represent the declared sampling design.

```json mcp=md_analysis_aimd case=representative-frame-page
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "select", "store_path": "long.db",
    "options": {"first_step": 0, "last_step": 9999, "minimum_spacing_fs": 1, "per_stratum": 5},
    "cache_selection": true,
    "frame_page": {"offset": 0, "limit": 2}
  }
}
```

### MLMD contacts to static labels

Use complete, closed `trajectory_segment_extxyz` files from the ML dynamics producer, not its sparse relabel candidates. The reader consumes one frame at a time. Set `step_interval` to the producer's sample stride and `timestep_fs` to the integrator step, not the time between samples. Keep the global step and fs clock. Declare the actual `pbc` flags (default all periodic) and use separate stores for different parents, models or fixed atoms. Inspect `companions.mlmd` for those labels. Matching clocks and tags support observation continuity, not proof of a checkpoint chain. Verify the producer receipts separately. Missing saves break contact events. The synthetic example uses H, Pt, H, O in that order.

```json mcp=md_analysis_aimd case=mlmd-selection-ingest
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "ingest", "store_path": "contact.db",
    "segments": [
      {"format": "mlmd_extxyz", "path": "part-0.extxyz", "trajectory_id": "surface-contact",
       "timestep_fs": 1, "step_interval": 2, "expected_last_step": 6, "source_kind": "synthetic"},
      {"format": "mlmd_extxyz", "path": "part-1.extxyz", "trajectory_id": "surface-contact",
       "timestep_fs": 1, "step_interval": 2, "expected_last_step": 14, "source_kind": "synthetic"}
    ]
  }
}
```

Select the observed approach using the minimum-image Pt–O separation. The thresholds below are for this geometry only. `minimum_spacing_fs` is not an independence certificate. Check the event image, witness step, source frame and time in the manifest. With this format `potential_ev` selects the **predicted** `mlp_energy_ev`; ASE momenta become Å/fs velocities. These frames have unknown SCF status and no DFT forces. They cannot serve as single-point labels.

```json mcp=md_analysis_aimd case=mlmd-contact-vasp
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "select", "store_path": "contact.db", "destination": "contact-static",
    "options": {
      "minimum_spacing_fs": 2, "pair_event": {
        "atoms": [1, 3], "enter_angstrom": 1.99, "leave_angstrom": 2.04,
        "direction": "enter", "before_fs": 0, "after_fs": 0
      },
      "static_geometry_format": "vasp", "vasp_species_order": ["Pt", "O", "H"]
    }
  }
}
```

`vasp_species_order` groups POSCAR sites stably in the declared order; verify the corresponding potential order separately. No POTCAR or executable job is generated. The selection EXTXYZ retains source order. For unchanged POSCAR order, use `static_geometry.source_to_label_atom_index` in `label` and `bind` (here `[2,0,3,1]`). The reverse map `label_to_source_atom_index` (here `[1,3,0,2]`) lists the original atoms in POSCAR order. If a downstream tool reorders sites again, supply the composed mapping. Use a separate single-point store and pin the selected manifest. Only converged, geometry-matched labels are returned with forces in source order.

For static relabelling, `static_geometry_format="vasp"` publishes POSCAR-format geometries with original atom order unless you explicitly request `vasp_species_order`. `"cp2k"` publishes Cartesian XYZ in Å and includes the cell and boundary conditions in the manifest. Use the original geometry and an explicit method for the static calculation. Resolve the functional, basis or pseudopotentials, charge, spin and electronic convergence separately.

Use `"qe"` for a three-axis periodic cell. Each `.qe-cards` artifact contains `CELL_PARAMETERS angstrom` and `ATOMIC_POSITIONS angstrom` in the selected frame's atom order. Insert the cards into an explicit-cell PWscf input with `ibrav=0` and `calculation='scf'`. Set `nat`, `ntyp`, pseudopotentials and the electronic method for the target label. If the workflow distinguishes multiple QE species labels for the same element, restore the verified species labels in their original order. Check the artifact hash and pass the completed input with the closed stdout to ingest before binding forces or stress.

```json mcp=md_analysis_aimd case=qe-static-geometry
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "select", "store_path": "qe.db", "destination": "selected",
    "options": {
      "first_step": 0, "last_step": 0, "minimum_spacing_fs": 1, "converged_only": true,
      "static_geometry_format": "qe"
    }
  }
}
```

```json mcp=md_analysis_aimd case=dissociation-static-geometry
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "select", "store_path": "dissociation.db", "destination": "dissociation-static",
    "options": {
      "minimum_spacing_fs": 1, "max_frames": 2, "include_event_background": true,
      "static_geometry_format": "vasp",
      "interface_event": {
        "kind": "dissociation", "atoms": [0, 1, 2], "enter_angstrom": 0.8,
        "leave_angstrom": 1.4, "persistence_frames": 2, "minimum_event_separation_fs": 3,
        "before_fs": 1, "after_fs": 1
      }
    }
  }
}
```

```json mcp=md_analysis_aimd case=compound-interface-event
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "select", "store_path": "compound.db", "event_page": {"offset": 0, "limit": 1},
    "options": {
      "interface_event": {
        "kind": "hydrogen_bond", "atoms": [0, 1, 2], "enter_angstrom": 2.4, "leave_angstrom": 2.7,
        "minimum_event_separation_fs": 3, "before_fs": 1, "after_fs": 1
      },
      "interface_event_witnesses": {
        "lookback_fs": 4, "minimum_shared_atoms": 2,
        "conditions": [{
          "kind": "coadsorption", "atoms": [3, 0, 2], "enter_angstrom": 2, "leave_angstrom": 2.4,
          "minimum_event_separation_fs": 3, "before_fs": 0, "after_fs": 0
        }]
      }
    }
  }
}
```

Use `displacement` for endpoint motion by element or declared molecule. Specify the largest physically admissible displacement and time interval between saves. Each molecule's first atom defines its identity against the nominated surface. Molecular motion is the mass-weighted sum of unwrapped atom increments. Gaps, rejected SCF frames and intervals without a unique image start a fresh block. Use `frame` on the returned steps to read original geometries. This single-origin, per-block endpoint statistic does not estimate a diffusion coefficient or identify molecular bonds.

```json mcp=md_analysis_aimd case=interfacial-displacement
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "displacement", "store_path": "moving.db",
    "options": {
      "first_step": 0, "last_step": 4,
      "max_displacement_angstrom": 1.5, "max_interval_fs": 1,
      "atoms": [1, 2], "molecules": {"water-fragment": [1, 2]},
      "mass_overrides_amu": {"1": 16, "2": 1},
      "surface_atoms": [0], "surface_cutoff_angstrom": 1.2
    }
  }
}
```

For slabs or wires, declare periodicity by **cell vector** in `segments[].pbc`, e.g. `[true,true,false]` for an open third axis. Only periodic translations contribute to minimum images for pair events, motion, coordinate-derived velocities and bounded bead links. Tilting a nonperiodic vector does not create a new periodic neighbor. Rebuild previous partial-periodicity selection pages before comparing events.

For time-lag MSD, set `msd_lag_edges_fs` and inspect the observed lag and pair count in each half-open bin. The calculation gives equal weight to each eligible saved pair. Dense portions of an irregular trajectory can contribute more pairs. A moving reference defined by `drift_reference_atoms` subtracts their mass-weighted unwrapped translation from each active increment. The affine-corrected option uses fractional increments in the interval's midpoint lattice. Report the reference and affine convention with the result. This convention measures motion relative to the lattice, and diffusion estimates under a fluctuating cell depend on the unwrapping convention. Narrow the step window, maximum lag or atom selection if the history or pair budget is exceeded. [Bullerjahn et al., 2023](https://doi.org/10.1021/acs.jctc.3c00308)

```json mcp=md_analysis_aimd case=variable-cell-lag-msd
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "displacement", "store_path": "variable.db",
    "options": {
      "coordinate_frame": "remove_cell_affine", "max_interval_fs": 3,
      "max_displacement_angstrom": 2, "atoms": [1], "drift_reference_atoms": [0],
      "msd_lag_edges_fs": [1, 2, 3, 4]
    }
  }
}
```

To compare MSD with physical-time correlation, use the same edges for `options.msd_lag_edges_fs` in `displacement` and `options.correlation_lag_edges_fs` in `analyze`. Both use half-open bins and tolerate floating-point roundoff at boundaries and maximum save intervals. Mean lags are measured, not snapped. If the bins are close to the precision of the original timestamps, recover more precise times or use wider bins.

In this synthetic check, two CP2K segments each save steps 0–5 at 0.1 fs, with step offsets 0 and 5 and time offsets 12345 and 12345.5 fs. Their shared frame is equivalent under periodic wrapping. Verify 11 frames and one overlap after ingestion. With a 0.01 Å translation per save, the three bins contain 10, 9 and 8 pairs and give 0.0001, 0.0004 and 0.0009 Å². These pairs share frames; they are not independent samples. For a constant plateau, a lone frame before a gap cannot supply variation to the post-gap lag pairs. A null Pearson coefficient or effective-sample count indicates an unresolved estimate, not independent frames or zero correlation.

```json mcp=md_analysis_aimd case=decimal-restart-lags
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "displacement", "store_path": "restart.db",
    "options": {
      "max_interval_fs": 0.1, "max_displacement_angstrom": 0.05,
      "msd_lag_edges_fs": [0.1, 0.2, 0.3, 0.4]
    }
  }
}
```

**Pass measured lags to a descriptive fit.** In `displacement`, choose one active element and a contiguous range of at least three zero-based bins after inspecting the MSD. `last_bin` is inclusive. With `lag_msd.fit_handoff.status="prepared"`, pass its `arguments` unchanged to `md_analysis_diffusion_from_msd` on `md-analysis`. Supply the required evidence references in controlled mode. Empty selected bins return `empty_bins` without fit inputs; revisit the time window or binning rather than inserting zeros. A fit uses each selected bin once, at its observed mean lag in fs, not the midpoint. `pairs_per_bin` is not an independent sample count.

This uses the total xyz MSD in Å², hence three dimensions even for slabs. Do not use it for in-plane diffusion. Check the reference motion, stationarity, pair support, fit-window sensitivity and finite-size effects separately. The synthetic check uses three mutually perpendicular 0.1 Å steps saved 1 fs apart, with a periodic crossing. Its slope of 0.01 Å²/fs checks unit conversion only; four positions cannot establish diffusion.

```json mcp=md_analysis_aimd case=msd-fit-handoff
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "displacement", "store_path": "orthogonal.db",
    "options": {
      "atoms": [1], "drift_reference_atoms": [0],
      "max_interval_fs": 1, "max_displacement_angstrom": 0.2,
      "msd_lag_edges_fs": [0, 0.5, 1.2, 2.5, 3.6, 5],
      "msd_fit_handoff": {"element": "O", "first_bin": 1, "last_bin": 3}
    }
  }
}
```

```json mcp=md_analysis_aimd case=hydrogen-bond-neighborhood
{
  "project_root": "/absolute/project",
  "execute": true,
  "request": {
    "operation": "select", "store_path": "hbond.db", "destination": "hbond-clips",
    "options": {
      "minimum_spacing_fs": 1, "per_stratum": 5, "max_frames": 5, "event_clip_max_frames": 16,
      "interface_event": {
        "kind": "hydrogen_bond", "atoms": [0, 1, 2],
        "enter_angstrom": 2.31, "leave_angstrom": 2.5,
        "persistence_frames": 2, "minimum_event_separation_fs": 7,
        "before_fs": 2, "after_fs": 1
      }
    }
  }
}
```

An event clip contains complete EXTXYZ frames on both sides of the event, with atom order, cell, PBC and source receipts in the manifest. Clips can cross verified restart boundaries. Their windows stop at gaps and SCF exclusions. Use `converged_only=true` when known SCF convergence is required. Review rejected or overlapping clips in `omitted_event_clips`. Clip files serve geometry review. Bind uses the separately listed representative frames and verified single points.

```json mcp=md_analysis_aimd case=event-window-page
{
  "project_root": "/absolute/project",
  "request": {
    "operation": "select", "store_path": "hbond.db",
    "event_page": {"offset": 0, "limit": 1},
    "options": {
      "interface_event": {
        "kind": "hydrogen_bond", "atoms": [0, 1, 2],
        "enter_angstrom": 2.31, "leave_angstrom": 2.5,
        "persistence_frames": 2, "minimum_event_separation_fs": 7,
        "before_fs": 2, "after_fs": 1
      }
    }
  }
}
```

Use `event_page` to read event and trusted source-window references without sampling or publishing representatives. For velocity previews use `sample_offset` and `sample_limit`. Use `spectral_block_offset` and `spectral_block_limit` for the accepted spectral intervals. Both are independent of frequency and group pages. For displacement use `block_offset` and `block_limit` under options. Pass the returned `evidence_sha256` as `expected_evidence_sha256` when joining pages. If the evidence changed, restart from the first page. Reported and coordinate-derived velocities require separate calls. A change between reported origins cuts the VACF/VDOS blocks. A centered derivative spanning a restart with different adjacent save intervals is omitted.

When rechecking a corrected event, bound `first_step` and `last_step` to its window, retaining the pre-event observations needed to recognize the crossing and the context after it. Clip materialization seeks outwards from the event and stops at the first gap or endpoint. Velocity spectra break at inconsistent cadence. If absolute time is too large to resolve the requested sample interval, recover the segment using time coordinates rebased to a common local origin.

Set `execute=true` and a new project-local destination to publish. Keep the frame digest, cell, atom order, energy convention, force units and stress sign through `label` and `bind`. When extending a training set, pin the previous training manifest in `mlp_backfill` and use the same split for that mother trajectory. Shared coordinate artifact hashes also prevent identical trajectory files from entering different splits under aliases. Use stable mother IDs for separately exported or re-encoded windows. Review rejected single points before using the resulting EXTXYZ and bindings for [MLP feedback](../../chem-ml-real-compute-runbook/SKILL.md).

CP2K 的 XYZ 坐标及同格式的力、速度文件中，帧标题的 `i`、`time`、`E` 各只允许出现一次，大小写视作同一字段。遇到重复字段时，按原始输出核实帧与步号，不能任取最后一个值。早期缓存若返回 `parser_refresh_from_segment`，先核实原始文件与有序分段，再用 `ingest` 加 `replace_changed_suffix=true` 重新解析相应后缀。旧标签重用前须重新核对来源。

VASP 的 `vasprun.xml` 完整文件和增量尾部均须以 `modeling` 为根，不能有 `DOCTYPE`。遇到文档类型错误时回查原始 VASP 文件。只有完整闭合的离子步可供抽帧，电子步达到 `NELM` 不代表 SCF 收敛。旧 XML 缓存也按 `parser_refresh_from_segment` 提示重放。

Both `label` and `bind` require a verified single point for native output. Inspect moving or failed steps with `frame` and rerun the selected geometry as a static calculation. Split concatenated VASP, CP2K and PWscf logs by execution before ingesting each single point in a new store. Match OUTCAR to its XML and recover a complete final TOTEN for the same electronic cycle. For CP2K, recover one complete QS evaluation without a second unfinished SCF. For PWscf, recover the file with its electronic and force records before `JOB DONE.`. Reingest the corrected files and verify the frame before training.

`label` and `bind` each require one observed configuration per label store and a complete zero-based permutation in `source_to_label_atom_index`. For example, two atoms require `[0,1]` or `[1,0]`. Verify element order and the mapped geometry during binding. Compare the original selection time in fs with the mother frame, including after a restart. A mismatch requires selecting again from the correct trajectory. If the parser version is stale, refresh the affected suffix with `replace_changed_suffix` and check the new selection before publishing.

Keep each `mlp_backfill` ExtXYZ file together with its manifest binding. The embedded `aimd_binding_sha256` checks the original training split, trajectory, method and energy reference on import.

With `inspect.check_integrity=true`, a damaged SQLite structure or index returns an explicit failed integrity check. Reingest the verified ordered sources into a new store path and check the new index and source receipts before switching to it. For intentional corrections to readable source files, `replace_changed_suffix` replays from the first changed segment in a complete sealed suffix. Declare the last native step for every replayed segment. The operation retains the verified prefix and returns `recomputed_source_frames`, including overlap frames read from source. An alignment or truncation failure rolls back the replacement. If a changed suffix could undo a historical gap fill, replay from segment zero.

Compare `replayed_segments` and `first_recomputed_segment` to localize sealed updates. A missing or stale label cache is reported against its submitted frame while other label caches can still bind. Feedback pins accepted and retried frame origins in addition to geometry. Shared AIMD task references and coordinate hashes keep their assigned split even under re-encoding or renaming. Handoff pins all artifacts for an accepted DFT task. A corrected batch needs verified new selection or label evidence. Use a distinct task reference for a genuinely new label calculation.

Use `normalized_source_frames_read` to distinguish ingest work from committed frames. On a rejected sealed replay, `ingest_attempt` reports complete frames decoded before the rollback and bytes hashed. The conflicting companion row is identified separately by path and native step.

When one label needs repair in the same selection, submit just that label and list the accepted IDs from the pinned previous bundle in `mlp_backfill.reuse_frame_ids`. The response includes the verified original EXTXYZ paths and bindings under `reused_labels`, while `mlp_bindings` lists the new files. A changed prior artifact or split blocks reuse. Inspect `label_stores_read` to see how many requested label caches were opened.

For subsequent repairs, pin the latest manifest. Its inherited `reused_labels` entries can be carried forward again when their files, frame identity, mother split and training contract still match. Each inherited entry retains the SHA-256 of the manifest that originally accepted the label.

Use `mlp_backfill.retract_frame_ids` to withdraw a known accepted label in the next manifest. Existing source, geometry and split assignments stay reserved. A replacement in the same request needs a distinct verified DFT task, and any rejection of that replacement blocks publication. For a withdrawal without replacement, consume the returned `retracted_frame_ids` when assembling the next training dataset. Prior bundles remain historical artifacts.

```json mcp=md_analysis_aimd case=carry-forward-labels
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "bind", "store_path": "run.db", "destination": "carried-labels",
    "selection_manifest_path": "selected-2/manifest.json",
    "selection_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "method_ref": "vasp-pbe-v1", "energy_kind": "electronic_free_energy_ev", "labels": [],
    "mlp_backfill": {
      "split": "train", "energy_reference": "vasp-electronic-free-energy",
      "require_stress_tensor": true,
      "previous_manifest_path": "single-label-repair/manifest.json",
      "previous_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "reuse_frame_ids": ["0000000000000000000000000000000000000000000000000000000000000000"]
    }
  }
}
```

For a carry-forward operation, replace the previous manifest digest and list the accepted IDs in the pinned selection. An empty `labels` list opens zero DFT caches. Use `require_stress_tensor` when training requires all six stress components. A scalar pressure record leaves tensor stress missing. When independently verified reference stress is available for a new label, supply `expected_stress` in tensile-positive eV/Å³ with the component order and absolute tolerance from the schema. Read the EXTXYZ at each returned path using its binding and verify the file digest before merging the labels into a training set.

```json mcp=md_analysis_aimd case=single-label-repair
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "bind", "store_path": "run.db", "destination": "single-label-repair",
    "selection_manifest_path": "selected-2/manifest.json",
    "selection_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "method_ref": "vasp-pbe-v1", "energy_kind": "electronic_free_energy_ev",
    "labels": [{
      "frame_id": "0000000000000000000000000000000000000000000000000000000000000000",
      "label_store_path": "label.db", "label_step": 1, "source_to_label_atom_index": [0],
      "expected_stress": {
        "tensor_ev_per_angstrom3": [-0.00624, -0.01248, -0.01872, -0.001872, -0.001248, -0.000624],
        "absolute_tolerance_ev_per_angstrom3": 0.00001
      }
    }],
    "mlp_backfill": {
      "split": "train", "energy_reference": "vasp-electronic-free-energy",
      "previous_manifest_path": "training-2/manifest.json",
      "previous_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "reuse_frame_ids": ["0000000000000000000000000000000000000000000000000000000000000000"]
    }
  }
}
```

For a local correction batch, set `retry_only=true` and list the affected prior proposals in `feedback.retry_steps`. Accepted positions still act as temporal and environment anchors. With explicit spacing and without event or interface tracking, the SQLite candidate query seeks only the requested steps. Event and interface filters still read their window to establish the required history. Compare `candidate_rows_scanned` and verify the `retry_evidence`; a changed training receipt starts a new selection.

```json mcp=md_analysis_aimd case=retry-only-selection
{
  "project_root": "/absolute/project", "execute": true,
  "request": {
    "operation": "select", "store_path": "run.db", "cache_selection": true,
    "options": {"minimum_spacing_fs": 1, "max_frames": 1, "retry_only": true},
    "frame_page": {"limit": 1},
    "feedback": {
      "selection_manifest_path": "selected-2/manifest.json",
      "selection_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "training_manifest_path": "withdrawn/manifest.json",
      "training_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "split": "train", "retry_steps": [0]
    }
  }
}
```

```json mcp=md_analysis_aimd case=sealed-suffix-recovery
{
  "project_root": "/absolute/project",
  "execute": true,
  "request": {
    "operation": "ingest", "store_path": "long.db",
    "replace_changed_suffix": true, "start_segment": 2,
    "segments": [{
      "format": "cp2k_xyz", "path": "tail.xyz",
      "first_native_step": 0, "expected_last_step": 3,
      "step_offset": 99999, "time_offset_fs": 99999,
      "fixed_cell_angstrom": [[6, 0, 0], [1.5, 5, 0], [0, 0, 6]],
      "pressure_path": "tail-pressure.csv", "pressure_kind": "thermodynamic",
      "pressure_unit": "bar", "source_kind": "synthetic",
      "task_ref": "aimd-task", "method_ref": "cp2k-pbe-v1"
    }]
  }
}
```

For large growing trajectories use `md_analysis_interface` with `detail="density"` and `growing=true` when applicable. Inspect each replica's `new_frames`. With nonuniform times, use the elapsed-time exposure from the downstream handoff. Shared block endpoints can prevent a valid independent uncertainty estimate. For `md_analysis_bias`, check window overlap, duplicate segments, units and convergence. If WHAM fails, inspect sampling and periodic boundaries before retrying. Do not interpret a partial profile.

### 保存界面层密度、代表帧与条件对照

用 `md_analysis_interface` 的原轨迹参数，加 `project_root`、`execute=true` 和 `profile_report`，将已有分析结果同时保存到项目内新目录。例中三原子依次为表面、C 和 N，八帧的时间网格和步号须由原日志确认。

```json mcp=md_analysis_interface case=profile_report
{
  "project_root": ".", "paths": ["sample.extxyz"], "seed": 11,
  "aimd": {"frame_interval_fs": 2, "first_step": 10, "step_interval": 2},
  "surface": [0], "carbon": [1], "nitrogen": [2], "edges_nm": [-0.8, 0, 0.8],
  "discard_ps": 0, "stride": 1, "block_frames": 2, "extract": [1, 6],
  "execute": true, "profile_report": {"label": "Reference", "destination": "single", "export_snapshots": true}
}
```

核对 `profile_report.conditions[].snapshot_index` 的文件帧序号、原始文件/帧、拼接帧、采样帧、步号、时间 ps 和种子。抽取全原子帧，保留原子序和周期胞，坐标与胞从 nm 转为 Å。这是分析使用的坐标，不是重建的完整分子或断点文件，不含速度、电荷、能量、力标签。已有完整 AIMD/MLMD 结构化回复或原 result，若包含带元素顺序的 `snapshots`（周期 ExtXYZ 或 XDATCAR），可不读轨迹再次导出。精简的 profile-0.json 仅保留统计，不可恢复坐标。

经典轨迹用项目内原始文件重新请求 `extract` 和 `profile_report.export_snapshots=true`。XTC/TRR 可带同一分析的 `resume_state` 只按索引取出所选帧。XTC/TRR 及 DCD 不带完整元素，须在 `profile_report` 里附 `"snapshot_elements":[{"residue_name":"NA","atom_name":"NA","element":"Na"},{"residue_name":"HOH","atom_name":"O","element":"O"}]` 等完整映射。例子仅适用于上文仅存 Na 和水氧的示例，若有氢须分别补全实际标签。以解析后的残基名+原子名为键，每种恰好一次；只在同标签确实同元素时使用，不从力场名猜测。LAMMPS 用已核对的逐帧元素序，若另给映射则须一致。核对 `atom_order_file` 对应的 CSV、`topology_sha256` 及 ExtXYZ 逐原子 `topology_index`（零基）、`lammps_id`（如适用）。显式 `response_detail="compact"` 可只回传抽取数量及报告索引，不重复回传大坐标表。

要把抽取帧接给单点准备，在 `profile_report` 内与 `export_snapshots:true` 一起加 `"static_geometry_format":"vasp","vasp_species_order":["O","Na"]`（按体系实际元素和所需顺序修改）。仅 VASP 要求明确且不重复的完整元素序。每个副本最多 128 个几何文件。读取 `snapshot_index[].static_geometry` 的文件名、胞和运行类型；POSCAR 按给定物种顺序稳定分组，标签顺序的力数组用 `source_to_label_atom_index` 重排回原拓扑序，反向用 `label_to_source_atom_index`（均零基，超过 128 个原子改见 `permutation_file` 指向的同目录 JSON）。`"static_geometry_format":"cp2k"` 为原序 Cartesian XYZ，需另取 `cell_angstrom`；`"qe"` 为原序显式胞和原子位置卡片。这些仅是几何，未带约束、电荷、自旋、基组或赝势；须核对模型与边界条件，再由相应引擎准备输入。稀疏抽帧不构成连续 AIMD，也不能作为已计算标签或 AIMD 存档的绑定凭证。

按实际项目根目录及 SHA-256 替换下例占位值。每个文件最多 32 MiB，1–4 个具名条件；不要同时传轨迹。仅重画或合并已有分箱时，优先取报告的 `profile-N.json` 和对应 SHA-256，避免反复读取完整坐标。需要再导出 AIMD 快照时则用保留抽帧坐标的完整结果；精简档不含坐标。只读时移除 execute 和 profile_report。写出时用未占用目录，检查 manifest.json 中的哈希和 units 对应的 density.csv、C/N PNG、可编辑 plot.json。

```json mcp=md_analysis_interface case=compare_profiles
{
  "project_root": ".",
  "saved_profiles": [
    {"label":"Reference","path":"single/profile-0.json","sha256":"0000000000000000000000000000000000000000000000000000000000000000"},
    {"label":"Second","path":"second.json","sha256":"1111111111111111111111111111111111111111111111111111111111111111"}
  ],
  "execute": true, "profile_report": {"destination":"review"}
}
```

对照前核对表面法向、原子选择、力场和时间窗。浓度为原子 mol/L，乘 0.602214076 得 atoms/nm³；沿法向按实际层宽积分为 atoms/nm²。只在同网格给出相对首条件的逐箱差；同外边界才能比较积分。可显式传共同的 `profile_edges_nm` 合并完整箱，不拆分或插值。默认 `profile_weighting="frame"`，流式统计只计完整块；`elapsed` 须已有左端保持的时间加权结果。跨箱合并先求每个完整块或副本的积分，再估 SEM；无所需联合统计时留空，不将边缘方差相加。

单次运行默认显示分块 SEM。若原分析用 `sampling_diagnostics=true`，可用 `single_run_sem="autocorrelation"` 取原生等间距逐帧网格的时间相关修正 SEM 和有效样本数；常数列、样本不足时留空。多副本始终等权，SEM 来自副本均值间差异，不用帧数或有效样本数冒充独立重复。检查 `shared_geometry` 与原始来源；种子不同、指纹不同或误差较小均不能证明独立、平稳或收敛。

### 比较不同副本的方向性 MSD 与扩散候选值

`md_analysis_interface` 对等间隔 XTC/TRR 使用 `detail="density"`、`msd_block_max_lag_frames` 和 `msd_directional`。下面用两个步距均为 0.25 ps 的短对照展示交接，不把示范窗当成真实体系的扩散区间。

```json mcp=md_analysis_interface case=replica_msd
{
  "project_root": ".", "paths": ["walk-a.trr"], "topology":"top.gro", "seed":11,
  "replicas":[{"seed":19,"paths":["walk-b.trr"]}],
  "surface":[0], "carbon":[1], "nitrogen":[2], "edges_nm":[-0.5,0.5],
  "discard_ps":0, "stride":1, "block_frames":5, "detail":"density",
  "msd_block_max_lag_frames":3,
  "msd_directional":{"drift_atoms":[0],"fit_ps":[0.25,0.75]},
  "msd_comparison":{"basis":"nonaffine","component":"parallel"},
  "execute":true, "profile_report":{"destination":"walk","label":"Walk"}
}
```

查看 `profile_report.conditions[0].msd_comparison`；只读单次分析移除 project_root、execute 及 profile_report，直接查 `msd_comparison`。已有新版方向性分析结果或精简 profile-0.json 时，可改传上节的 saved_profiles 加 msd_comparison，不再读轨迹。旧结果未记录 source_stride 时须重读，避免沿用降采样导致的错误跨胞位移。核对表面、原子组和漂移参考。这里默认是全部选定 C/N 原子的联合 MSD，不按分箱筛选；层内存留条件改用 transport_fit_ps。非均匀采样不可套用等间隔块分析。

若要在同一遍读轨迹时单独测离子，密度标记不动，改用 `msd_directional={"mobile_atoms":[3],"drift_atoms":[0],"fit_ps":[0.25,0.75]}`（假设零基索引 3 是示踪离子，0 为参考）。整个 block_msd 改用此组，不仅是方向分量；顶层曲线未扣漂移，directional 和对照图使用扣漂移值。核对 mobile_atom_indices 与各副本拓扑顺序；统计量为逐原子等权自 MSD，不是分子质心、集体输运或电导率。切换移动组须重新读轨迹，不能从已混合的 MSD 拆分。

`basis` 可取 lab（含仿射运动）或 nonaffine，`component` 为 parallel、normal 或 total，对应 2、1、3 维。仅同滞后网格等权汇总，不按块数或重叠原点数加权。拟合支撑不一致时不给合并斜率，检查原始时钟或提供 step_clock。保留非正斜率，检查 nonpositive_slope_seeds。正的均值斜率可用 fit_handoff.arguments 直接调 md_analysis_diffusion_from_msd，核对实际拟合窗、残差和对数斜率；受控模式另补证据引用。比较图 msd-0.png 和可编辑 msd-0.plot.json 按条件编号，竖线表示共同拟合窗端点；单副本误差棒是块 SEM，多副本仅对均值画副本间 SEM，逐行数值在 msd.csv。副本独立性、扩散区间和有限尺寸影响仍须另验。

**换拟合窗会怎样？** 在 `md_analysis_interface` 的 `msd_comparison` 中随 `basis`、`component` 传 `"fit_windows_ps":[[0.02,0.06],[0.04,0.08]]`（示例滞后而非绝对时刻；也适用 `saved_profiles`）。读取 `window_sensitivity.windows` 中各窗实测支持、带符号斜率、对数指数和描述性候选 D；`change_vs_first_pct` 仅对首窗有正候选、当前窗有正候选且首次出现的不同实测支持给出。相同实测点标记 `same_support_as_index`，超范围不外推。单轨迹仅一完整块时，曲线和窗口表均标记标准误不可用（`unavailable`），不是误差为零。各窗用同一平均曲线，不按窗数计算 SEM，不自动选最佳窗或覆盖原拟合。若随窗明显变化或指数仍接近 2，先检查块长与滞后上限、保存间隔和漂移，再确认是否需要延长平衡后的采样；接近 1 不证明已达到扩散区间。

导出报告时，已得到 `window_sensitivity` 的条件另有 `msd-windows.csv`，按请求顺序列出各窗（从 0 编号）。核对 `measured_lag_ps`、`log_log_exponent` 和不可用原因；图上竖线仍只标原拟合或显式 `fit_ps` 的支持，不表示选定了最佳窗。`msd_sem_kind` 指位移曲线误差。仅在已有副本间斜率 SEM 且实测滞后点完全一致时填 `slope_replica_sem_nm2_ps`，空白不是零。图题 `shared samples` 提示跨条件同源或几何重复，查表中 `shared_source_with` 和 `shared_geometry`；没有提示也不证明独立。若无可比较均值，查 `manifest.json` 中相应条件的 `msd_comparison.status` 与单条曲线。

**先分清参考系。** `block_msd.lab_msd_nm2` 和 `nonaffine_msd_nm2` 未扣除参考组位移。声明 `drift_atoms` 时，只有方向曲线（含 total）和据此生成的 `msd_comparison`、图表与拟合使用相对位移（`atom_relative_msd` 或 `molecular_com_relative_msd`）。图题标出相对参考，CSV 额外给 `drift_reference_count` 及前八个零基索引 `drift_reference_first_indices`；完整组看各副本记录。参考原子自身运动会改变斜率，拿另一颗活动水作参考不能当成消除整体漂移后的绝对自扩散。

**只有图和 msd.csv 时。** 方向 MSD 的原生拟合也会在原窗内导出 `log_log_exponent`；`log_log_point` 标出参与对数拟合的正值点，算不出时查 `log_log_unavailable`。同一曲线各行重复的是同一个指数，不是独立样本。指数近 2 提示弹道运动，即使线性拟合看似良好也不宜报告扩散系数；近 1 仍需核实窗敏感性和采样。旧表没有指数时，按条件、方向和序列分组，优先取 `series=mean`，没有均值则按 seed 分开。将 `fit_point=True` 的 `lag_ps`、`msd_nm2` 按滞后递增交给 `md_analysis_diffusion_from_msd`，声明 ps、nm^2、对应维数和实际首末滞后。不要从 PNG 读数或合并不同曲线。

### 非均匀采样下的层内斜率对照

```json mcp=md_analysis_interface case=signed_transport
{
  "topology":"top.gro", "paths":["trace-0.trr"], "seed":11,
  "replicas":[{"seed":19,"paths":["trace-1.trr"]}],
  "surface":[0], "carbon":[1], "nitrogen":[2], "edges_nm":[0,0.5],
  "discard_ps":0, "stride":1, "block_frames":6, "sampling_tick_ps":0.25,
  "max_interval_ps":0.5, "transport_fit_ps":[0.25,0.75]
}
```

用实测时间端点检查各层 `fit_support`。当一个副本的横向 MSD 随拟合滞后减小，负斜率不是负扩散系数，但不能删去该副本后仅对正值取平均。示例按 `transport.C[0].signed_slope_nm2_ps` 查带符号均值、SEM、负斜率数及实际滞后；`negative_member_slope` 表示不再给出选择性合并的扩散候选或配对差。各副本的 `blocks` 按块而非按独立副本计数。查看 `signed_survivor_minus_cohort_slope_nm2_ps` 时，只有同滞后支撑的层内连续存留和初始队列才配对。先核实离层偏差、漂移、拟合窗和块独立性，再判断是否有扩散区间。

若要对照离层偏差，在全帧分析中按真实层边界选择 `msd_comparison`。下面的非均匀合成例在 1 和 3 ps 没有连续留层的配对，保留缺口，不能把它们填成零或把重返层内当作一直存留。

```json mcp=md_analysis_interface case=regional_msd
{
  "project_root":".", "paths":["sparse.trr"], "topology":"top.gro",
  "surface":[0], "carbon":[1], "nitrogen":[2], "edges_nm":[0,0.5],
  "discard_ps":0, "stride":1, "block_frames":2,
  "sampling_tick_ps":1, "max_interval_ps":3, "transport_fit_ps":[0,4],
  "msd_comparison":{"marker":"C","layer_nm":[0,0.5],"cohort":"survivors"},
  "execute":true, "profile_report":{"label":"Layer","destination":"layer"}
}
```

`cohort="survivors"` 要求每个已观测中间帧都在层内；`initial` 只要求起始在层内。单副本图以虚线给另一队列（已保存时）；竖线和拟合交接仅针对所选队列。查 msd.csv 的 origin_pairs、retained_origin_fraction 和 other_cohort_msd_nm2。profile-0.json 可回传 saved_profiles 切换原生分层、组别和队列，无需重新读轨迹。

同一份区域报告的 `msd-retained`（每次观测均在层内）和 `msd-endpoint`（终点在层内，含曾离开又返回者）分别按条件、副本给出实测滞后散点及 PNG。逐行核对 `msd.csv`：分母 `initially_occupied_origins` 只计起始在层内且确有该滞后终点的原子–时间对。前者分子为 `surviving_origins`，后者加 `reentered_origins`，不按离开次数累加；分母 0 留空。此比例不是首次返回率，重叠起点并非独立样本。旧档无返回数时不给终点曲线。若旧精简结果缺失所需队列，使用原始完整 result 或重读。比较多副本时，任一副本缺观测的滞后均值留空，拟合支撑不一致则不给合并斜率。不将密度用的合并箱当成新的存留区域。连续留层只描述已保存观测，不排除帧间离开，也不校正漂移。

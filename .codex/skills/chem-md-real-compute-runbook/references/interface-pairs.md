# 从分段轨迹选取配对的界面代表帧

本例验证同一时刻的基底、环境和吸附物能否按原子身份重组。参数只为小体系的数值回归设计。三个重原子形成活动三角形，两个双原子组分都含碳，另有一个环境粒子。这里没有真实材料的相互作用模型、吸附自由能或稳定性结论。

## 本机分段运行

在独立证据目录保存下列 `mixture.gro` 和 `mixture.top`。坐标单位为 nm。GRO 保持固定列宽。初始双原子分子各自完整，轨迹中可跨越周期边界。

```gro
test
8
    1MIX     AU    1   0.150   0.100   1.000
    1MIX     AU    2   0.500   0.100   1.000
    1MIX     AU    3   0.150   0.450   1.000
    1MIX      C    4   2.850   0.100   1.300
    1MIX      N    5   2.970   0.100   1.300
    1MIX      C    6   0.180   0.500   1.350
    1MIX      O    7   0.300   0.500   1.350
    1MIX     AR    8   1.600   1.800   2.000
3 3 3
```

```top
[ defaults ]
1 2 yes 0.5 0.5
[ atomtypes ]
AU 79 196.97 0.0 A 0.18 0.01
C 6 12.0 0.0 A 0.18 0.01
N 7 14.0 0.0 A 0.18 0.01
O 8 16.0 0.0 A 0.18 0.01
AR 18 39.95 0.0 A 0.18 0.01
[ moleculetype ]
MIX 1
[ atoms ]
1 AU 1 MIX AU 1 0 196.97
2 AU 1 MIX AU 2 0 196.97
3 AU 1 MIX AU 3 0 196.97
4 C 1 MIX C 4 0 12.0
5 N 1 MIX N 5 0 14.0
6 C 1 MIX C 6 0 12.0
7 O 1 MIX O 7 0 16.0
8 AR 1 MIX AR 8 0 39.95
[ bonds ]
1 2 1 0.35 2000
1 3 1 0.35 2000
2 3 1 0.494974747 2000
4 5 1 0.12 5000
6 7 1 0.12 5000
[ system ]
mixture
[ molecules ]
MIX 1
```

将输入和输出改为本项目的绝对路径。先设 `execute=false` 检查。确认输出目录未占用，再执行下例。每次每个种子推进一段，先核对各自的 `last_step=1150`。原参数续算到 2150 步，检查 `checkpoint_chain` 的父检查点、每段起止步和文件摘要。完整回放应不再推进或覆盖已有数据。续算保留原输入、种子、积分设置和偏置参数。身份冲突时先核对来源，不删除检查点。

```json mcp=md_engine_openmm_run case=interface_restart
{
  "coordinate":"mixture.gro", "topology":"mixture.top", "output_dir":"production",
  "seeds":[11,19], "max_segments":1, "execute":true, "export_final_frame":true,
  "protocol":{
    "temperature_k":300.0,"pressure_bar":1.0,"dt_ps":0.002,"friction_per_ps":1.0,
    "cutoff_nm":0.8,"max_force_kj_mol_nm":10.0,"em_iterations":30,
    "nvt_steps":50,"npt_steps":100,"barostat_interval":100,
    "production_steps":2000,"segment_steps":1000,"output_stride":10,"platform":"Reference"
  }
}
```

## 短程重启对照

在新目录沿用上例两个种子和 Reference 平台，设 `production_steps=210`、`segment_steps=70`，每个种子共 21 帧。比较一次运行三段（`max_segments=3`）与连续三次各运行一段。若保留 100 步调压间隔，后者每次重建上下文会中断调压计数。检查 `checkpoint_chain.barostat`，本例的生产调压计划分别为 2 次和 0 次。即使检查点父子关系完整、步号连续，两组坐标仍可能从第 250 步开始分离。

另在两个新目录将 `npt_steps` 和 `barostat_interval` 都设为 70 步，重复上述比较。本机两种子的两组运行各有 3 次计划调压，逐段 TRR 摘要一致。计划次数不代表接受次数，这个短程对照也不保证长程自适应调压或其他平台的轨迹完全一致。读回时按实际回执更新起止步号，使用 `block_frames=7`、`extract` 取 0 至 20，方向 MSD 只作读回测试。

## 传入本副本的回执

以完成的 `replicas[i].interface_inputs` 作为分析请求主体，再加入下例的选择、分块、分子和位点参数。下例给出相对路径以便查找文件。运行时用回执覆盖同名字段，**保留动态生成的 `openmm_binding`**。其中的摘要绑定种子、拓扑字节、采样时钟、末步和有序 TRR 内容。检查 `openmm_binding.status=verified`，它只表示与回执一致。缺少绑定的外部轨迹不能据此确认副本来源。若需输出 OpenMM 代表帧，生产或原目录回放时启用 `export_final_frame`，使声明的元素序列有明确的原子序数可核对。不能从 GRO 原子名推测元素。

```json mcp=md_analysis_interface case=paired_snapshot
{
  "paths":["production/seed-11/production-000001150/trajectory.trr",
           "production/seed-11/production-000002150/trajectory.trr"],
  "topology":"mixture.gro","seed":11,"step_interval":10,"expected_last_step":2150,
  "step_clock":{"first_step":160,"dt_ps":0.002,"origin_ps":0,"max_step_gap":10},
  "discard_ps":0,"stride":1,"block_frames":20,"detail":"full",
  "surface":[0,1,2],"carbon":[3,5],"nitrogen":[4],"edges_nm":[-1,0,1],
  "extract":[0,10,20,30,40,50,60,70,80,90,99,100,110,120,130,140,150,160,170,180,190,199],
  "molecules":[
    {"bonds":[[3,4]],"masses_da":[12,14]},
    {"bonds":[[5,6]],"masses_da":[12,16]},
    {"atom_index":7,"masses_da":[39.95]}
  ],
  "site_tracking":{
    "binding_index":3,"axis_index":4,"expected_atom_names":["AU","AU","AU","C","N","C","O","AR"],
    "expected_ids":[1,2,3,4,5,6,7,8],
    "sites":[
      {"site_id":"a","binding_indices":[0],"frame_indices":[0,1,2],"outward_hint":[0,0,1]},
      {"site_id":"b","binding_indices":[1]}
    ],
    "representative_pair":{
      "site_id":"a","max_distance_nm":0.6,"substrate_indices":[0,1,2],
      "min_contact_nm":0.08,"duplicate_rmsd_nm":0.000001,
      "adsorbate_molecules":[0,1],"environment_molecules":[2],
      "elements":["Au","Au","Au","C","N","C","O","Ar"]
    }
  }
}
```

分析多个副本时，首个副本保留顶层参数，其他副本在 `replicas` 中分别传自己的 `paths`、`seed`、`expected_last_step` 和 `openmm_binding`。同一组需共享分析拓扑、时钟和系综，不能把不同伞窗当作等价副本。若启用 `isolate_failures`，检查 `failed_replicas`，不从缺副本的结果推断集合平均。

多副本配对一旦使用 OpenMM 回执，每个副本都须携带自己的回执。常规分析保留兼容旧数据的入口，混合输入时 `unverified_openmm_seeds` 列出缺少回执的种子。多副本分析会检查复制改名的轨迹分段，存在完全相同的段时不能当成独立重复。对没有摘要的文件先用长度与首尾数据排除明显差异，再核对候选文件的全部内容。

再检查各副本的 `sampled_geometry_sha256`。在去除续算重叠、裁去 `discard_ps` 之前的数据并应用 `stride` 后，按帧核对所有原子的有序坐标和周期盒。把上例种子 11 的两段 TRR 合为一个文件，改成另一种子作为额外副本，仍会报 `trajectory reused`。仅把采样时刻或种子改名不是新的观测。使用 `isolate_failures=true` 时可保留核验通过的副本，不汇总集合均值和标准误；换回真正独立的生产回执后重试。分箱占比相同并不等于轨迹相同。摘要不同也不能证明独立，例如部分重叠、精度损失、周期重映射或从同一检查点分叉。旧密度状态没有这个摘要时，首次恢复会从原轨迹重读一次（`sampled_geometry_unverified`）。

分段密度读取可使用上述回执的 `paths` 前缀、`detail="density"` 和 `growing=true`，去掉 `expected_last_step`、`molecules`、`site_tracking`、`extract`。保留原始完整 `openmm_binding`。仅接受从第一段起按序提交的完整 TRR 文件。检查 `verified_prefix` 和 `verified_segments`，追加文件后使用上次的 `resume_state`，读完回执内全部段后应返回 `verified`。若生产端又提交了新段，则改用同一种子的新回执并从第一段列出所有路径。状态只核实回执覆盖的部分，仍要回查生产端的 `complete`。

## 按积分步复核续算

把同一副本的完整 `interface_inputs` 合并到下例，使用其中的绝对路径和绑定。先只保留第一个文件、去掉 `expected_last_step`，核对 100 帧。再用两个文件、原末步和上次的 `resume_state` 请求下例。若更换时间原点、积分步长或采样配置，重新读取原轨迹。

```json mcp=md_analysis_interface case=clocked_resume
{
  "paths":["production/seed-11/production-000001150/trajectory.trr",
           "production/seed-11/production-000002150/trajectory.trr"],
  "topology":"mixture.gro","seed":11,"step_interval":10,"expected_last_step":2150,
  "step_clock":{"first_step":160,"dt_ps":0.002,"origin_ps":0,"max_step_gap":10},
  "discard_ps":0,"stride":1,"block_frames":20,"detail":"density","growing":true,
  "surface":[0,1,2],"carbon":[3,5],"nitrogen":[4],"edges_nm":[-1,0,1],
  "msd_block_max_lag_frames":10,
  "msd_directional":{"drift_atoms":[0,1,2],"fit_ps":[0.1,0.2]}
}
```

第二次可加 `extract=[99,100]`。核对 `new_frames=100` 和 `indexed_snapshots`，应为步 1150、1160，时间 2.3、2.32 ps，与同一副本整读的 `snapshots` 一致。将任一时刻原样传给 `discard_ps` 后应保留该帧，注意调整分块长度。方向拟合用 6 个滞后点，检查 `block_msd.directional.fit_lag_ps`。短程斜率只用于核对时间和单位，不能证明达到扩散区间。

用同一副本的新版 `interface_inputs` 接续时，复制更新后的完整 `openmm_binding`，保留原系综及已验证的前缀。不要删除回执后再追加另一副本的段。多副本的 `resume_state` 按种子字符串分开保存。复用时保持 `topology_ref`、`force_field_ref`、`method_profile_ref`、`sampling_ref` 等已提供的标识一致。若误用了回执，恢复对应的原始输入和状态。旧状态无法核对新增声明时从首段重建。刻意编辑过的派生文件可单独分析，按 `rebuild_changed` 规则重新读取变化段，不能沿用原生验证结论。

## 读取和复查

续读时，`recovery.replayed_time_ps` 给出这次实际送入分析的完整原始帧时间范围，包含后续被裁剪或跳采的帧。只补齐一帧时两端相同。若文件只追加了半帧，该范围为空，待尾帧写完再传上次状态续读。原生 OpenMM 绑定要求完整段，半帧恢复只适用于单独分析的增长轨迹。

- `extract` 为平衡段裁剪和采样后的零基帧号，不能重复。下游保留种子、原始路径、原文件帧号、拼接帧号、步号及时间。用唯一最近位点和结合原子距锚点的上限选择合格帧。阈值只约束声明的结合原子，不保证其他组分也在吸附。无匹配帧时返回 `no_matching_frame`，不自动改阈值。
- 在每帧 `site_tracking.pair_screen` 查入选资格及排除原因。位点不符或等距时对照 `nearest_site`、`tied_sites`。可选 `min_contact_nm` 检查每个客体与保留的基底、环境、其他客体及自身周期镜像，排除低于阈值的帧。用原始 `xyz_nm[j] - xyz_nm[i] + periodic_shift @ cell_nm` 复算冲突距离，`i,j` 取 `source_indices`。同一完整分子内部和未导出的原子不参与检查。示例的 0.08 nm 只适用于此回归，实际筛选需按元素、键型和配位取值。
- 可选 `duplicate_rmsd_nm` 在局部坐标下按全部客体的有序原子计算 RMSD，保留最早通过筛选的帧，重复帧以 `duplicate_of` 指向它的 `joined_frame`。只用于挑选几何，未考虑同种原子置换或位点对称性。研究驻留、占比或重复出现的构型时省略该项，保留全部观测。两个筛选项均默认关闭，不改变原始帧或时间序列。
- `substrate_indices` 指原子，另外两组索引指 `molecules` 中的整分子，均从零开始。先按键图重建分子，再整分子移到局部锚点附近。结合分子以结合原子为准，其他分子以最小原子索引为准。把所有客体原子在各帧局部基底下的坐标等权平均，选与平均构型均方距离最小的实际帧，平局取早帧。该选择依赖抽样和位点定义。
- `guest_local_nm` 按 `guest_source_indices` 排列。`local_axes` 的行依次为切向、第二切向和法向。用 `(guest_local_nm @ local_axes + anchor_nm) * 10` 还原客体笛卡尔坐标（Å）。复查 `binding_distance_nm` 及可选的 `axis_cosine`。差异较大的多种构型宜分别选帧，不能从一帧推断位点占比或平衡分布。
- `representative_pair.bare` 包含原始基底和指定环境。`adsorbed` 在相同原子、坐标和晶胞之后追加客体。长度单位为 Å。导出时用 `source_indices` 和 `source_ids` 区分两个碳，核对 `omitted_source_indices`、`binding_output_index`、`molecule_roles` 及 `element_evidence`。只给出了瞬时几何。去除客体后重新检查电荷、约束、碰撞、磁态和参考态。
- 对 LAMMPS，按升序 ID 提供 `expected_ids` 和 `elements`，核对所有段的元素顺序以及 `native.type_symbols`。若所有帧都提供了一致的数值类型，配对结构的 `source_types` 保留各原子的原始类型号，允许多个类型对应同一元素。缺失或部分类型记录时省略该字段，不能反推力场参数。
- 另用 `detail="density"` 和 `msd_directional` 比较去除基底漂移的面内与法向 MSD，不带 `extract`、`molecules` 或 `site_tracking`。检查块长、滞后时间窗和副本差异。短程测试的斜率不能充当收敛的扩散系数。

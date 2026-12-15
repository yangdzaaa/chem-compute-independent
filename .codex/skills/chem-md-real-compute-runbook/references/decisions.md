# 分子动力学的建模、稳定性与物性判断

先明确要交付的是构型、平衡分布、动力学速率还是输运系数。同一段轨迹用于这四类问题时，检验项不同。MD01–MD07 处理模型和积分，MD08–MD10 核对续算与抽样，MD11–MD17 处理具体可观测量。以下“算例”均为教学计算，标有论文或日志编号的数值才来自相应资料。编号中的 @ 后为快照 73 的零起始段号，@meta 指记录元数据。

## MD01 · 文献给了平衡距离，能直接当作 Lennard-Jones 的 σ 吗？

检索词：LJ 零点距离 平衡距离 r_min epsilon sigma mixing LAMMPS pair_style shift tail 截断

对 `lj/cut` 使用的 12–6 势，`U(r)=4ε[(σ/r)^12−(σ/r)^6]`。令 U=0 得有限距离 σ。令 dU/dr=0 得势阱位置 rₘ=2^(1/6)σ，此处 U=−ε。若文献给同种原子对 rₘ=3.82 Å，需填 σ≈3.403 Å。把 3.82 填成 σ 会把势阱推到约 4.288 Å。若给的是单原子的 Rₘᵢₙ/2，先恢复原子对距离，再换算。同一物种对能复现时，还要核实交叉项是否显式给定，混合规则会改变异种分子的接触距离。[LAMMPS 势定义](https://docs.lammps.org/pair_lj.html)见 `manual:M03-0028703c5053c3fa5cce@0`，混合与平移见 `manual:M03-1d8a10ae18176364341a@1`。

**最便宜的定位方法**　在两个固定原子上比较势阱位置、井深和截断前后的能量与径向力。若截断内力一致、每对能量相差常数，先查 `shift`。例如 r_c=2.5σ 时 U(r_c)≈−0.016317ε，移零后每个截断内的原子对多出约 0.016317ε。随构型改变，截断内配对数也会改变，不能给整条轨迹统一加一个常数。能量移零不会使截断处的力连续。

若差异随密度或体积变化，再查是否采用尾项校正。常规尾项假设三维均匀体相液体，界面和真空层会破坏该假设。恒压模拟中压力校正还可影响体积演化。先在相同截断与校正规则下比较，再单独检查加大截断后目标量的变化。见 [pair_modify](https://docs.lammps.org/pair_modify.html) 与 `manual:M03-1d8a10ae18176364341a@2`、`manual:M03-1d8a10ae18176364341a@3`。

## MD02 · 增大盒子、缩小截断，还是加密邻居表更新？

检索词：PBC 最小镜像 cutoff skin neigh_modify neighbor list dangerous builds Verlet buffer missed pairs

先分开三个长度。力截断决定模型，邻居表外壳给两次重建间的运动留余量，盒子决定哪些周期镜像可能参与作用。对正交最小镜像短程模型，最短边 2.2 nm 时要求 r_c < 1.1 nm。若既定力场规定 1.2 nm，应优先增大盒子并保持组成与目标密度。NPT 用实际轨迹的最小盒长检查。三斜盒还要遵守引擎的格矢与搜索限制。该检验没有解决静电长程或溶质与自身镜像的相关性。参见 [GROMACS 周期边界](https://manual.gromacs.org/current/reference-manual/algorithms/periodic-boundary-conditions.html) 与 `manual:gmx_pbc@1`。

若起初正常，升温或压缩后偶发力尖峰，给出同一初态下的两个短程对照。

- 保持物理截断和步长不变，先在 LAMMPS 逐步重建邻居表。常用 `check yes` 仅在 `every` 和 `delay` 允许时检查自上次重建起的移动量。两粒子各靠近半个 skin 就可能耗尽整个外壳。假设 skin=0.30 Å，期间单粒子最大位移已达 0.19 Å，就不再有这一保守保证。加大 skin 或缩短检查间隔后比较同一帧的力，不能凭一条长轨迹坐标分叉判错。见 [neigh_modify](https://docs.lammps.org/neigh_modify.html)、`manual:M03-2dbaeb9db903255991f9@0`、`manual:M03-2dbaeb9db903255991f9@2`。
- GROMACS 的 Verlet 自动缓冲开启时先读生效的 `verlet-buffer-tolerance` 与列表周期，直接改 `rlist` 可能没有改变实际缓冲。逐步重建仍有相同尖峰时，转查原子重叠、步长、跨周期成键和势的适用域。见 `manual:gmx_mdp@4`。

## MD03 · 需要结构、涨落还是动力学，该怎样选系综和耦合参数？

检索词：NVE NVT NPT 弛豫时间 Tdamp Pdamp 温控 压控 Berendsen v-rescale C-rescale Parrinello-Rahman

- 体相目标密度未知且压强有物理定义时，先让体积在目标温压下松弛，再检查分块密度与尺寸。有刚性衬底、膜或真空层时先决定允许变形的方向。膜的面内与法向响应可不同，半各向同性耦合需要两组压强和压缩率。真空厚度不代表可压缩流体的体积。
- 目标是平衡涨落时，温度和压强均值接近目标仍不足。GROMACS 的 Berendsen 压控不产生正确的系综涨落，不能据此用体积方差推压缩率。可评估带随机项的 C-rescale 或在近稳态下评估 Parrinello–Rahman，分别验证体积时间序列和分布。温度侧不要混淆普通缩放与随机 v-rescale。[参数说明](https://manual.gromacs.org/current/user-guide/mdp-options.html)见 `manual:gmx_mdp@9`、`manual:gmx_mdp@10`。
- 动力学问题要量化热浴干预。对已平衡、时间步可靠的体系，可用相同起点对比弱耦合与短 NVE 段的速度相关或扩散斜率。若差异超出抽样波动，报告耦合依赖及物理上需要的环境，避免把隐式溶剂摩擦误删。

[LAMMPS 的 Nose–Hoover 说明](https://docs.lammps.org/fix_nh.html)给出约 100 步与 1000 步的起始经验，输入单位是时间。`units metal` 下 Δt=0.001 ps，对应 Tdamp=0.1 ps、Pdamp=1 ps。若将 Δt 减半以测试积分误差，保持物理耦合时间不变，防止同时改变两个因素。振荡强时检查初始密度、应力和阻尼，松弛过慢时比较不同初态到达相同分布所需时间。见 `manual:M03-05d0270730a6c9941880@2`、`manual:M03-05d0270730a6c9941880@4`、`manual:M03-86c470120cf919ee2673@2`。

## MD04 · 测得温度不对，重抽速度前应核查什么？

检索词：temperature 温度漂移 DOF 约束 自由度 质心 流速 Langevin 重复积分 OpenMM MonteCarloBarostat

从动能反算 `T=2K/(f k_B)`。检查速度与质量单位、统计的原子组、整体平动、独立约束与冻结坐标。三维周期盒中 100 个刚性非线性三原子分子，每个有 3 个独立距离约束，仅再扣一次整体平动，则 f=900−300−3=597。若错误使用 897，同样的动能在正确温度 300 K 时会显示约 200 K。约束重叠时需数独立自由度，已由程序扣除的约束不能再减。流动体系还要分离流速场与热涨落。见 [compute temp](https://docs.lammps.org/compute_temp.html)、`manual:M03-196a7eb6310db8836562@0`。

沿每组原子的时间推进路径检查。LAMMPS 的 `fix langevin` 只改力，还需适配的积分器。`fix nvt` 已经推进位置与速度，给同一组再加 `fix nve` 会重复推进。按组列出积分器、热浴与约束，不把缺少积分器当作需要增大热浴强度。[Langevin 说明](https://docs.lammps.org/fix_langevin.html)见 `manual:M03-631d1fb0067176c490b5@1`、`manual:M03-05d0270730a6c9941880@0`。

OpenMM 的 Monte Carlo 压控用设定温度决定体积试探的接受概率，自身不控温。核对它和积分器或热浴所用的实际温度，尤其是升温分段和续算后。若两者分别为 300 和 350 K，该段不宜用于目标 NPT 的体积涨落估计。[OpenMM 运行指南](https://docs.openmm.org/latest/userguide/application/02_running_sims.html)见 `manual:M05-e5becdf8a27a3ad5a9cd@30`。

## MD05 · AIMD 总能漂移，先改 POTIM 还是 EDIFF？

检索词：AIMD VASP POTIM EDIFF SCF NELM NVE 能量漂移 force spikes 非有限力

先核对输出中的系综、能量定义和步号。固定晶胞、无外功、无热浴的 NVE，可检查与所用电子力一致的势能加离子动能。分清电子展宽对应的自由能面与零展宽外推值。恒温情况下体系与热浴交换能量，不能把裸体系能量的斜率照搬成 NVE 验收结果。VASP 中 POTIM 以 fs 计，NSW 为离子步数，NBLOCK 会影响坐标输出频率。见 `manual:D01@0`、`manual:D01@2`、`manual:D01@4`。

**两因素短程对照**　固定同一初态、速度、赝势、k 网格、晶胞及电子展宽。以重原子体系的教学预算为例，1 fs × 500 与 0.5 fs × 1000 同为 0.5 ps。先只改步长，比较同一时间段的能量范围、斜率和最大力，同时保留电子步记录。再在几个异常帧固定几何，仅加严 SCF，比较力差及未收敛步。若两项都敏感，交叉测试小步长加严 SCF。手册的 `PREC=Accurate`、`EDIFF=1E−6`、`ALGO=Normal` 是候选起点，需再看实际力精度和电子迭代，见 [VASP MD 指南](https://vasp.at/wiki/Molecular-dynamics_calculations)及 `manual:D01@6`。

例如 100 原子的能量拟合斜率为 0.05 eV/ps，折算 0.5 meV/(原子·ps)。若减半步长后斜率降而异常帧的电子力差也很大，仍需独立处理 SCF。交付时列出分段斜率、往返波动与目标物性容许误差。不能把两端点差或一段短轨迹当成热平衡证明。

## MD06 · 出现 LINCS、SETTLE 或 SHAKE 警告，怎样保留可用数据？

检索词：LINCS warning SETTLE SHAKE 约束失败 爆炸 1-4 interaction NaN lincs-order lincs-iter

定位第一条异常及其原子编号、参与约束、前一份可读检查点和最近保存帧的间隔。先隔离首个可疑事件以来的数据。若警告前 2 ps 才有一帧，不能把那一帧当成警告前一个积分步。[GROMACS 故障说明](https://manual.gromacs.org/current/user-guide/run-time-errors.html)指出发散力常先表现为约束失败。`manual:gmx_error@5`

1. 若初始几步就失败，按拓扑恢复完整分子，查最近非键接触、错误单位、异常键长、溶剂与固体重叠及约束目标。先修输入并复核最小化后的大力位置，不能用放宽告警角掩盖输入错误。
2. 若运行一段时间后失败，从事前状态增加输出频率，保留当时的热浴、盒和速度。比较原步长与减半步长各自的首个力峰、局部结构、体积和约束偏差。漂移或体积异常早于约束警告时，先查上游积分和压控。
3. 若几何合理且失配集中在耦合约束，才分别测试 `lincs-order` 与 `lincs-iter`。前者控制矩阵展开，后者修正旋转引起的长度误差。把精度改善与仅减少告警数分开报告。见 `manual:gmx_mdp@12`、`manual:gmx_mdp@13`。

复跑要覆盖故障附近且检查目标量的分布。缺前序状态时只能记录可能原因和补采项。即使故障之前的段落，也要单独检查是否足够长和已平衡。

## MD07 · 界面附近 CO₂ 几乎没有计数，加分子能替代延长模拟吗？

检索词：双电层 EDL 稀少物种 CO2 浓度剖面 Ag 浓度分辨率 KHCO3 吸附 驻留

从目标区间的粒子数而非总步数设计采样。[Ag 电极双电层研究](https://doi.org/10.1021/acs.jpcc.4c03469)的方法段写明 NVT、1 fs 和 10 ns，含 12 个 CO₂。名义步数为 10⁷。作者同时指出约 2.8 Å 的表面峰可分辨，其他区域的时间平均较差。另一个强化效应的试验将分子数从 12 增至 60，文字把时长写为从 5 到 20 ns。这与方法段的 10 ns 口径有差别，需查具体运行身份，不能擅自合成一条时序。见 `paper:PMC11215773@20`、`paper:PMC11215773@34`、`paper:PMC11215773@48`。

对横截面积 A、层宽 Δz 的平面层，在每个已对齐表面的帧求 n/(AΔz)，再按时间平均。算例中 A=25 nm²、Δz=0.1 nm，层内一个分子对应约 0.664 mol/L，因为 1 mol/L≈0.6022 个分子/nm³。均匀 0.034 mol/L 只期望每帧约 0.051 个。界面实际浓度会改变此数。把空层直接认作排斥、把同一个长驻分子连续出现的 1000 帧当作 1000 次独立吸附，都可能误判。

先按独立重复列出每层的非空时间、进入次数、驻留时间和分块均值。需要保持浓度时，可扩横截面并按比例增加粒子、分段延长或增加独立起点。增宽分箱会牺牲空间分辨率，应报告峰位和积分占据的敏感性。提高浓度仅回答新浓度下的问题。

## MD08 · 如何接续轨迹并把一帧坐标准确对回压力？

检索词：MD restart checkpoint OpenMM saveState read_restart absolute step 轨迹合并 时间戳 瞬时压力 时窗均值 热力学日志 硅压缩 Si_mtp

先确认父任务的末步、时间、粒子顺序、盒、速度、约束、积分器状态、随机状态和势版本。OpenMM 的二进制 checkpoint 受硬件和版本限制，恢复状态 XML 后不能假设随机序列延续。LAMMPS 的重启文件没有替用户重建全部 fix 和输出命令，可恢复内部状态的 fix 要核对样式、ID 和恢复日志。若重初始化速度或换势，把子段标为新阶段，重新判断平衡。[OpenMM 续算](https://docs.openmm.org/latest/userguide/application/02_running_sims.html)和 [LAMMPS 续算](https://docs.lammps.org/read_restart.html)见 `manual:M05-e5becdf8a27a3ad5a9cd@34`、`manual:M03-55880107ff5a9b079f1b@2`、`manual:M03-55880107ff5a9b079f1b@4`。

**核对 10,000 原子硅的第 151 帧**　[作者日志](https://github.com/MorrowChem/how-to-validate-potentials/blob/855cea7cafc6e27a0f9858dc39d4abf3d4fec029/structures/log_npt_Si_mtp.dat) 第 43、62、79、368 行给出步长 0.001 ps、`ave/time 100 10 1000`、列顺序和第 150000 步。按 `metal` 单位把瞬时压力 99823.158 bar 除以 10⁴ 得 9.9823158 GPa，同一行的 99641.354 bar 对应十次采样的平均 9.9641354 GPa，二者相差 0.0181804 GPa。第 0 步均值列虽印作 0，实际窗口未满，保留缺失。见 `attachment:si-npt-log@0`、`manual:M03-86c470120cf919ee2673@2`、`manual:M03-1ca102cef2a878d6e136@0`、`case:si-npt-alignment@1`、`case:si-npt-alignment@152`。

从 `dataset:mlip7675642@meta` 的[作者归档](https://doi.org/10.5281/zenodo.7675642)读取 `Si_10katom_simulation.xyz.tar.gz`。第 151 帧立方边长 L=53.4763 Å，`L³/10000≈15.292696 Å³/原子`。日志有 255 条数据，确认第 0、50000、250000 步重复行的各物理列相同后，合并为 252 条。按边长和日志体积的打印精度，可将候选范围设为 `[(L−0.00005)³−0.005, (L+0.00005)³+0.005] Å³`。第 2、5、10、12、21、31 帧各有两个体积候选。以第 10 帧为例，顺序匹配的体积差约 0.465 Å³，另一个候选只差约 0.435 Å³，单选最近值会打乱时间顺序。没有独立帧步号时标记为条件性对齐。后补日志中的模型名也不能证明其权重与另一份轨迹相同。见 `case:si-npt-alignment@0`、`case:gap18-si-trajectory@2`。

## MD09 · 一万帧里有多少独立信息，生产段从哪里截？

检索词：自相关 平衡期 burn-in statistical inefficiency pymbar detect_equilibration effective sample size 分块 误差平台

对等间隔序列 X，均值方差来自所有时刻间的协方差。平稳条件下把相同滞后 k 的项合并，得到 `Var(均值)=σ²g/N`，其中 `g=1+2Σ_{k=1}^{N−1}(1−k/N)ρₖ`，ρ 是归一化自相关。实际估计需截去噪声主导的尾部。可用 [PyMBAR](https://pymbar.readthedocs.io/en/master/timeseries.html) 提议使有效样本数较大的起点，它采用特定的 g 估计与下限。报告目标量、采样间隔、起点与估计方法。见 `manual:pymbar@1`、`manual:pymbar@3`。

例如总共 10,000 帧，舍弃前 2,000 后，若密度 g=20、吸附占据 g=200，则各约有 400 和 40 个独立样本。对后者直接按 8,000 个独立点计算，标准误会小约 √200 倍。若整段都未发生脱附，占据量方差可能为零，无法估计跨态采样是否充分。

将剩余序列切成 m 个等长、尽量独立的块。用 `SE²=Σ(Bᵢ−平均块值)²/[m(m−1)]`，逐步加大块长并同时列出 m。若平台出现时只剩两三块，误差本身很不稳定，优先做独立起点对照。慢模会产生假平台，可用不同初始占据或构象检验。[分块公式](https://manual.gromacs.org/current/onlinehelp/gmx-analyze.html)和[去相关反例](https://doi.org/10.1038/s42004-024-01114-5)见 `manual:gmx_stats@0`、`paper:PMC10850365@41`、`paper:PMC10850365@42`。

## MD10 · 位移突然跨越整个盒子，应该先拼分子还是先求质心？

检索词：NoJump unwrap PBC 分子跨边界 molecular COM image flags MSD average yes 重启拼接

先固定粒子 ID 和每帧的盒。对每个分子先按连接关系恢复当帧完整几何，再求质量加权质心，随后沿时间跟踪相邻质心的实际周期映像。原子自扩散则直接追踪各原子的连续坐标。若已有可靠的映像编号，优先用它复原，并抽查一次跨界。参见 `manual:gmx_msd@0` 与 [MDAnalysis 的连续坐标要求](https://docs.mdanalysis.org/stable/documentation_pages/analysis/msd.html) `manual:mda_msd@0`。

固定 4 nm 正交盒中，等质量二原子 x=3.95 和 0.05 nm。直接平均得 2.00 nm，整分子恢复后应为 4.00 nm 或等价的 0.00 nm。对另一质点从 3.9 到 0.1 nm，连续小位移应为 +0.2 nm，直接做差为 −3.8 nm。若两帧间可能真实移动超过半盒且没有映像记录，最短位移存在歧义。检查更密输出或重取带映像的轨迹。三斜和变胞情形按每帧盒矩阵处理，并明确是否扣除了仿射胞变形。参见 [NoJump 的假设](https://docs.mdanalysis.org/stable/documentation_pages/transformations/nojump.html)。

独立副本分别计算 MSD 后在共同滞后时间上汇总，不能跨文件边界产生一条虚构位移。用 LAMMPS 时记录 `compute msd` 的原点、质心扣除和调用频率。`average yes` 的参考位置随调用更新，适合围绕固定位置的振动，改输出频率可能改变结果，不用于普通液体长程自扩散。见 `manual:mda_msd@1`、[compute msd](https://docs.lammps.org/compute_msd.html) `manual:M03-17a99d281b3f3b30c431@0`。

## MD11 · MSD 看起来很直，如何选拟合窗并区分面内、三维和转动扩散？

检索词：Einstein diffusion MSD gmx msd beginfit endfit lateral rotational diffusion VACF 扩散系数 扩散误差 独立样本 逐块拟合 分块拟合 盒长

先画出或计算各滞后时间 τ 的均方位移 M(τ)、可用时间原点数和局部指数 `d ln M/d ln τ`。剔除短时弹道段和长时少数起点支配的尾段。在正值、近似正常扩散区寻找指数接近 1 且平移拟合窗后斜率稳定的区间。若有明显截距，局部指数仅供筛查，另查 `M=a+bτ` 的残差。默认拟合区间不保证落在扩散区。见 [gmx msd](https://manual.gromacs.org/current/onlinehelp/gmx-msd.html)、`manual:gmx_msd@0`、`manual:mda_msd@1`。

- 三维各向同性时 D=b/6。若斜率为 1.2 Å²/ps，则 D=0.2 Å²/ps=2×10⁻⁹ m²/s。若相同数值来自 x、y 位移平方和，则面内平均 D=b/4=3×10⁻⁹ m²/s。法向受限时报告各分量与平台，避免把法向平台纳入自由三维外推。
- 有同一组粒子、相同参考系和高频速度时，可与速度自相关积分互检。在同一物理窗口和温压条件下报告差值。有限时间下两者可能同时低估长时值，见 [LAMMPS 扩散法](https://docs.lammps.org/Howto_diffusion.html)、`manual:M03-a3a3e615dae920ce5c1f@0`、`paper:PMC11635976@11`。
- 膜内角从 179° 到 −179° 若为连续小转动，应累加 +2° 而非 −358°。先定义有向轴或对称等价角，变为弧度后用角 MSD 拟合 a+2Dᵣτ。[CNT 孔道研究](https://doi.org/10.1021/acs.jpcb.9b01656)采用 3–7 ns 拟合和 60–80 ns 分块，图中盒长校正固定流体动力学半径 0.72 nm。新对象需重查转动对称性、窗口和盒尺寸，不能套用体相平移修正。见 `paper:PMC6750896@28`、`paper:PMC6750896@29`、`paper:PMC6750896@30`、`paper:PMC6750896@39`。

**怎样给扩散系数报误差。** 重叠的时间原点和不同滞后点常共用相同位移，不能把每个滞后点当作独立观测，也不能借用密度的有效样本量。用独立副本或足够长的连续生产块，各自重建位移、计算 MSD，在相同的稳定滞后窗内分别拟合 D。每块须能容纳最长滞后及足够多的起点。增加块长后若块间离散度估计仍不稳，报告对窗口和块长的敏感性，保留采样不足的结论。见 `manual:gmx_stats@0`、`manual:mda_msd@1`。

## MD12 · RDF 的峰很高，能据此说配位数更大吗？

检索词：径向分布函数 RDF coordination number g(r) norm density special_bonds 界面 归一化 第一配位壳

先数邻居再选归一化。对固定体积、均匀三维体系的两组互不重叠粒子 A、B，把壳层 [r₁,r₂) 的平均有向配对数除以 `N_A ρ_B 4π(r₂³−r₁³)/3` 得无量纲 g。若是同组配对，需排除自身并区分有向和无向对。含共价键时核查是否按拓扑排除某些近邻，LAMMPS 的邻居表会受 `special_bonds` 影响。见 [compute rdf](https://docs.lammps.org/compute_rdf.html)、`manual:M03-4249f2736cdb5e14945c@0`、`manual:M03-4249f2736cdb5e14945c@2`。

第一极小值 r* 内的配位数为 `4πρ_B∫₀ʳ* g(r)r²dr`。离散时直接累加各壳层的 `ρ_B g ΔV`。算例中 ρ_B=0.03 Å⁻³，2–3 Å 壳内 g=2，仅这层就贡献约 4.78 个邻居。若返回的是已乘密度的 n(r)，只需累加 `n(r)ΔV`，再乘 ρ_B 会使配位数错误地带上逆体积单位。用每帧直接计数核对积分，并移动 r* 检查壳界的敏感性。[MDAnalysis 定义](https://docs.mdanalysis.org/stable/documentation_pages/analysis/rdf.html)见 `manual:mda_rdf@0`。

NPT 时每帧密度和可用参考粒子数可变，写明是逐帧归一再平均，还是总计数除以总期望。电极附近球壳会切入固体，体相归一不再代表局部富集。可直接报告按距离电极分层的邻居数分布，或明确可达体积后再归一。

## MD13 · Green–Kubo 热导率为什么随体积或采样频率成倍变化？

检索词：Green-Kubo heat flux thermal conductivity κ 体积因子 compute heat/flux stress/atom 相关窗 截断

固定体积、平衡单组分体系中，记 LAMMPS 输出的总热流量为 Q，通量密度 J=Q/V。沿 x 的 Green–Kubo 前因子随输入定义改变。

- 输入 J 时，`κₓₓ=V/(k_B T²) ∫⟨Jₓ(0)Jₓ(t)⟩dt`。
- 输入 Q 时，将 J 代为 Q/V，两次相除后前因子成为 `1/(V k_B T²)`。若已经用三个分量的点积，在各向同性假设下另除以 3。若只用一个分量则不除。

[compute heat/flux](https://docs.lammps.org/compute_heat_flux.html)没有自动乘 1/V。核对前三个总量和后面仅对流项的区别，多体、角、约束体系另查应力定义和支持情况，不能默认 `stress/atom` 的所有贡献正确。见 `manual:M03-1090756f30f5611588cf@0`、`manual:M03-1090756f30f5611588cf@2`。

时间步 1 fs，每 5 步采样、201 个滞后点且含零点，对应最大滞后 1 ps。每 10 步采样、101 个点保持同样的物理窗，比较两者检验时间分辨率。再固定采样间隔改变最大滞后，查运行积分平台、分块差异和长尾噪声。总长除以窗口只是名义块数。[稀氩研究](https://doi.org/10.3390/nano16191241)也观察到窗口过长会放大噪声，不能把其时间尺度直接移到其他介质。见 `paper:PMC13667058@4`、`paper:PMC13667058@17`、`paper:PMC13667058@19`、`paper:PMC13667058@55`。

## MD14 · 受限剪切的黏度与体相不一致，怎样区分滑移、控温和材料效应？

检索词：NEMD viscosity shear rate shear thinning slip 剪切应力 温度剖面 壁面滑移 受限润滑

先在稳态分层计算沿流动方向的平均速度与去流后的温度。通过流体内部速度斜率求实际剪切率，保留壁面速度差除以间距得到的名义值。按动量通量 J 与速度梯度方向约定，`Jₓz=−η∂vₓ/∂z`。若直接用外力表示壁面应力，先统一符号与面积。见 [LAMMPS 黏度方法](https://docs.lammps.org/Howto_viscosity.html)、`manual:M03-20b5abf97fb65a1b7a80@0`。

算例中壁速差 10 m/s、间隔 10 nm，名义剪切率为 10⁹ s⁻¹。若滑移使内部仅有 6×10⁸ s⁻¹，应力幅值 6 MPa，则分别得表观 6 和局部拟合 10 mPa·s。若内部剖面不线性，报告剖面和拟合区域，不强行压成唯一系数。降剪切率检查是否进入牛顿平台，并比较同温、同压、同力场的体相对照。

[赤铁矿夹层润滑剂研究](https://doi.org/10.1039/d3ra06929j)在剪切阶段给上壁内部原子层控温，并且两种力场的计算时长和可比体系不全相同。比较时先取共同厚度与压力，再查温度梯度和收敛时长。不要把热浴对流动自由度的耗散算成流体的黏滞响应。见 `paper:PMC10660148@24`、`paper:PMC10660148@33`、`paper:PMC10660148@34`、`paper:PMC10660148@35`。

## MD15 · 锂离子自扩散更快，为什么迁移数还可能很小甚至为负？

检索词：electrolyte Li+ t+ Nernst-Einstein Onsager 转移数 迁移数 电导率 离子相关 参考系

对等数目、等价态绝对值的简单一价二元盐，在独立离子近似下，每种离子的电导贡献正比于 cᵢzᵢ²Dᵢ，因此 `t₊,NE=D₊/(D₊+D₋)`。若两者为 3 和 1，单位均为 10⁻¹⁰ m²/s，得到 0.75。这是指定近似的基准。换成聚阴离子时先核对计数单位、链电荷和参考系，不能把链上每个带电基团都当成自由运动的单离子。

要检查近似，在同一参考系中看集体电荷位移 `ΣᵢqᵢΔrᵢ` 的平方。展开包含同粒子项与 `2Σᵢ<ⱼ qᵢqⱼ Δrᵢ·Δrⱼ`。正负离子同向成团运动时交叉项可抵消自项。估计各物种的迁移贡献还要保留分物种电流的互相关，并报告溶剂系或其他参考系。只有两条自 MSD 时，停止在独立离子估计。

[聚电解质研究](https://doi.org/10.1039/d3sc01224g)在重复单元数至少为 10、0.5 m Li⁺ 的体系观察到负迁移现象，文中 m 以每千克溶剂的物质的量计。其引用的粗粒化模拟用于分析关联项。不能据此宣称某个新电解液的锂自扩散系数为负。见 `paper:PMC10283486@0`、`paper:PMC10283486@6`、`paper:PMC10283486@25`、`paper:PMC10283486@26`、`paper:PMC10283486@35`。

## MD16 · 叠加 HILLS 后两个谷底稳定了，自由能差就收敛了吗？

检索词：metadynamics PLUMED sum_hills well-tempered negbias stride CV 隐藏慢变量 PMF 盆地自由能

先核实集体变量的定义、周期、单位、温度、偏置类型和各 walker 的时间关系。重启边界处检查 hills 是否重复。用 [sum_hills](https://www.plumed.org/doc-v2.10/user-doc/html/sum_hills.html) 的 `--stride` 以沉积记录数生成阶段快照，再按实际沉积时间换算。良温元动力学下 `--negbias` 输出负偏置，不能在未确认缩放的情况下当作重建自由能。见 `manual:plumed@0`。

比较阶段之间共同覆盖区域内的相对值，先统一零点和网格。若目标是盆地占据比，对自由能已按该坐标测度定义的网格，使用 `Z_A≈Σᵢ∈A exp[−Fᵢ/(RT)]Δsᵢ`，`ΔF_B−A=−RT ln(Z_B/Z_A)`。这里 F 为摩尔自由能。相同深度、均匀网格下，若 B 有 A 两倍的等权格点，300 K 时 B 的盆地自由能约低 1.73 kJ/mol。两个最低点等高仍可能有熵差。改变坐标时需处理相应测度，避免重复加雅可比修正。

另按时间块比较往返次数、已探索区域、不同起点与正交慢变量的条件分布。若从两侧出发始终停在不同溶剂构型，优先改进采样变量。均力误差和已探索体积可同时考察，参见 `paper:PMC11238544@32`、`paper:PMC11238544@54`。没有访问过的盆地应标为未采到。

## MD17 · 炼金自由能窗口如何加密，BAR 和 TI 要保存哪些不同信息？

检索词：alchemical free energy λ lambda BAR TI dhdl soft-core 相空间重叠 coul-lambdas vdw-lambdas GROMACS

先列端点拓扑、净电荷、约束、标准态和所需热力学循环，明确电荷与排斥作用的耦合路径。逐窗口保存实际 λ 向量，检查未单列的分量是否沿用了 `fep-lambdas`。出现或消失的粒子在端点附近可能出现短程奇异性，核对 soft-core 的适用项和端点能量。有关 [GROMACS 2025.0 参数](https://manual.gromacs.org/2025.0/reference-manual/special/free-energy-implementation.html)见 `manual:M01@107`、`manual:M01@108`。

**热力学积分 TI**　在恒温正则系综中由 `F=−k_BT ln Z` 对 λ 求导得到 `∂F/∂λ=⟨∂H/∂λ⟩λ`。多分量路径对平均梯度与路径增量做点积后求和。算例的 λ 为 0、0.5、1，平均导数为 2、4、10 kJ/mol，梯形积分为 5 kJ/mol。若只用两端点得 6 kJ/mol，优先在弯曲较强处加窗。积分网格的偏差和单窗均值的相关误差分别评估。见 `manual:M01@595`。

**Bennett 接受率法 BAR**　核实每对相邻状态的样本是否都有对另一状态的能差，检查 `calc-lambda-neighbors`、`nstdhdl` 和文件实际列。保存导数并不保证保存了相邻态能差。分别读 s_A、s_B 及分块差异，重叠差时插入中间态，重叠尚可但块间漂移时先补单窗采样。`gmx bar` 细表与末尾总表可能分别按 kT 和 kJ/mol 输出，不能直接相加。见 [BAR 输出说明](https://manual.gromacs.org/2025.0/onlinehelp/gmx-bar.html)、`manual:M01@110`、`manual:M01@187`。

## MD18 · LAMMPS 最小化结束，最大原子力为什么还不达标？

检索词：LAMMPS minimize etol ftol min_modify norm two inf max maxeval line search 力范数

先读停止原因，再读力的定义。`method:LAMMPS.minimize@0` 是命令摘要。13Nov2026 版 `manual:M03-8f8472ef509642bc9b06@0`、`manual:M03-8f8472ef509642bc9b06@2` 列出多个可独立触发的停止条件。etol 比较相邻外迭代的相对能变，ftol 有力的量纲。线搜索退回零步、外迭代次数耗尽或力评估数用完，都可能在力达标前停止。一次外迭代内可有多次力评估。若日志显示先耗尽 maxeval，单加 maxiter 不解决限制。

**自算对照。** 固定晶胞、只优化普通原子坐标，两个原子残余力分别为 ±(0.03,0.04,0) eV/Å。按 [min_modify](https://docs.lammps.org/min_modify.html) 和 `manual:M03-1ecf6b55e689f0c2ef0c@0`，`norm inf` 取最大绝对分量 0.04，`norm max` 取最大单原子向量模 0.05，`norm two` 取全部 3N 分量的二范数约 0.07071。若阈值为 0.045，仅第一种通过。相同局部残差复制四份时全局二范数翻倍，最大原子力不变。

若验收约定最大原子力，就从末帧独立重算该量并注明固定原子和受限方向。查清算法是否支持所选 norm。能量先触发而力仍偏大时，检查势截断处的连续性、数值精度和受力异常位置。自旋最小化还要区分力与力矩，不能套用上例。

## MD19 · 把升温拆成十段，怎样避免每一段都重新升温？

检索词：LAMMPS run start stop upto pre no 升温锯齿 续跑 步号 温度斜坡

`method:LAMMPS.run@0` 只说明运行指定步数。[13Nov2026 版示例](https://docs.lammps.org/run.html)在 `manual:M03-3061f533c99c9ede5b67@0` 另区分终止步号与跨段变化区间。原例把 200 到 300 的温控目标拆成十次各 1000 步。只写 `run 1000`，支持这种线性变化的 NVT 控制会在每段都走完 200 到 300。各段统一 `run 1000 start 0 stop 10000`，目标才沿整段变化。

按示例复算，步号 s 的目标为 `200+100s/10000`。第 1000、5000、10000 步分别为 210、250、300。比较边界前后设定目标与实际温度，热浴驰豫和瞬时涨落会造成偏离。若改过步长，即使目标对步号线性，也需按累计物理时间重算升温速率。其他 fix 先查是否支持跨段变化。

当前步已是 10000 时，`run 100000 upto` 仅追加 90000 步。它控制终点，不替代 start/stop。若分段间增删或修改 fix、compute、dump，应重新初始化。`manual:M03-3061f533c99c9ede5b67@1` 和 `manual:M03-3061f533c99c9ede5b67@2` 说明 13Nov2026 起某些此类变动配合 `pre no` 会直接报错。旧版本未报错也不能证明初始化仍有效。

## MD20 · 三斜盒从 dump 读回后密度变小、原子乱跳，该查哪两处？

检索词：LAMMPS dump dump_modify sort id BOX BOUNDS xy xz yz triclinic xs xu 晶胞密度

`method:LAMMPS.dump@0` 和 `method:LAMMPS.dump_modify@0` 说明快照和输出设置。13Nov2026 版的 `manual:M03-2be1480c186981191acf@4`、`manual:M03-fdd12f02cf39a05271fe@16` 提醒，即使单进程，原子空间重排也会改变行序。逐帧按 id 建映射，核对 ID 集合、元素和重复项。可对支持的原子输出使用 `dump_modify … sort id`。没有 ID 且无法证明行序稳定时，仍可算每帧总体分布，但逐原子位移不可靠。

再查 `ITEM: BOX BOUNDS xy xz yz`。这是受限三斜盒的外接正交范围。依 [LAMMPS 几何定义](https://docs.lammps.org/Howto_triclinic.html) 和 `manual:M03-238fbd0dac6fdb0cedba@6`，从 x 外接宽度减去集合 `{0,xy,xz,xy+xz}` 的极差得到 Lx，y 外接宽度减 |yz| 得 Ly，Lz 不变。真实 x 下界为外接下界减该集合最小值。若是一般三斜盒的矢量输出，应直接按其格式读晶格。

**算例。** 外接宽度为 13、9、6 Å，倾斜量依次为 2、−1、1 Å，得到 10、8、6 Å，晶胞体积为 480 Å³。误用外接体积 702 Å³，密度只有正确值的 68.4%。将 `xs,ys,zs` 按晶格矢量和真实原点转回实坐标。`xu,yu,zu` 已是展开坐标，不重复加映像位移。列定义见 `manual:M03-2be1480c186981191acf@0`、`manual:M03-2be1480c186981191acf@6`。

## MD21 · MDTraj 对齐后客体 RMSD 几乎为零，是结构稳定还是把迁移一起拟合掉了？

检索词：MDTraj RMSD RMSF superpose atom_indices ref_atom_indices precentered 刚体移动 空选择

先区分“客体自身变形”与“相对骨架的移动”。自算反例中骨架固定，客体所有原子沿 x 平移 0.20 nm。只对客体做最优刚体拟合，RMSD 可为零。若在骨架上配准并保持该坐标系，客体的 `√[Σ|rᵢ−rᵢ,ref|²/N]` 为 0.20 nm。配准原子应有足够几何约束，单原子不能确定取向。

MDTraj 1.11.2 中，先恢复完整分子和相对镜像，用 `Trajectory.superpose` 在目标与参考之间指定顺序对应的骨架索引，再在客体集合上以 `superpose=False` 计算 RMSD。必要时直接用对齐后的坐标差核对。`method:MDTraj.mdtraj.rmsd@0`、`manual:M08-361e8b1e03bdda4c87dd@0` 和 `manual:M08-a83690a1422c5c0f0818@0` 可查接口。[RMSD 文档](https://mdtraj.readthedocs.io/en/stable/api/generated/mdtraj.rmsd.html)提醒中心化可原地改动坐标，改动后不能沿用旧的 precentered 缓存。对齐集和 RMSF 统计集不同时也要先手动配准，见 `manual:M08-1aedad7e0d3d80f56a33@0`。

[上游测试](https://github.com/mdtraj/mdtraj/blob/432af8f5d89d6cfb4c98226e947f364f7e51ff42/tests/test_rmsd.py#L174-L201)用前十个原子比较未拟合、手动配准后不再拟合、直接 QCP 拟合三条路径，后两者在同一选择下应相符。空选择测试预期抛出 ValueError。具体见 `test:mdtraj-a6af2d41b6e3278143ad-174@meta`、`test:mdtraj-a6af2d41b6e3278143ad-319@meta`，这里只读测试定义，未执行用例。

## MD22 · 同一构型的接触数差很多，是截断距离还是接触定义变了？

检索词：MDTraj compute_contacts compute_distances closest-heavy sidechain-heavy residue_pairs glycine 接触矩阵

先核实索引层级。`method:MDTraj.mdtraj.compute_distances@0` 对应原子对，`method:MDTraj.mdtraj.compute_contacts@0` 对应残基对。MDTraj 1.11.2 的 [compute_contacts](https://mdtraj.readthedocs.io/en/stable/api/generated/mdtraj.compute_contacts.html) 默认 closest-heavy，返回最近非氢原子距离。closest 允许氢，ca 取两个 α 碳。`contacts='all'` 会排除序列相邻和相隔两个序号的配对，默认还会跳过不满足蛋白筛选条件的残基。计算指定非蛋白原子接触时优先给出明确原子对，周期最小镜像还要求有效盒信息。见 `manual:M08-1fe9c503650493c4b6a8@0`、`manual:M08-59cdaee293d37d7c3e2b@0`。

**算例。** 两个残基的 α 碳距离 0.72 nm，最近重原子距离 0.42 nm，含氢最近距离 0.31 nm。阈值取 0.40 nm 时仅 closest 计一次。若目的在于统计残基占据率，同一帧有三对原子满足阈值也只计一次。用返回的 residue_pairs 标识各列，核实遗漏配对。筛掉的列不能当作从未接触的零值。

[上游接触测试](https://github.com/mdtraj/mdtraj/blob/432af8f5d89d6cfb4c98226e947f364f7e51ff42/tests/test_contact.py#L33-L67)对同一输入分别比较多种定义。甘氨酸缺少侧链重原子，sidechain-heavy 的警告在测试中是预期行为，见 `test:mdtraj-4f70c536dd593a3fbaa7-33@meta`、`test:mdtraj-4f70c536dd593a3fbaa7-123@meta`。先检查特殊残基的处理与返回映射，再谈接触数变化。

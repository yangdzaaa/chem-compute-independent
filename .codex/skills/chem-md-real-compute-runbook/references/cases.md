# 快照 73 既有 AI 审阅笔记，待人工确认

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

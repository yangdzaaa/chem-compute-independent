# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R10 · GROMACS 扩散系数拟合

gmx msd 在指定区间对均方位移做线性拟合，横轴为相对于参考位置的滞后时间。所存版本在两个拟合参数均为 −1 时使用 10% 至 90% 的区间。

**适用限制**　默认窗口未必处于线性扩散区。报告拟合起止、维数和单位，比较相邻窗口并检查长滞后时可用的参考时间数。还需明确跟踪原子还是分子质心。

定位 2026-12-13 / R10 · DOI 未登记

文件 `integration/objects/79/79a725325f29840b3a4018377d560a4232da3f18428974c8acf85d67da20a0ac` · 记录指纹 `c6647f501ab4f845e19a8d20c7e1971081472361e79723e3109f8a3e167895f5`

用 `python3 -B search.py --mode lexical --action trace review:R10 --json` 核对绑定来源。

## review:R13 · 从垂直激发到吸收谱

ORCA 示例给出离散垂直跃迁与光谱强度，再用高斯展宽形成连续谱。示例在 2 至 6 eV 间生成 400 个点，展宽参数为 0.5 eV。

**适用限制**　保留原始跃迁、强度定义、展宽约定及横轴单位。该示例的参数不能直接当成实验线宽或其他分子的推荐值。振子强度缺失时应注明未知，轨道能级差不能替代该计算的光学跃迁。

定位 2026-12-13 / R13 · DOI 未登记

文件 `integration/objects/5d/5d7896cd4c44cdfe44d9e7f6e42971f4f26de327c04e1b0717cb6f064f4f4ad0` · 记录指纹 `3b4ee43c6cee182fde2f5305dfbec33646f28f59f9259548e15d21b1ddfe1a5b`

用 `python3 -B search.py --mode lexical --action trace review:R13 --json` 核对绑定来源。

## review:R27 · 轨道投影图的含义

PyProcar 的说明将 PROCAR 解释为 Kohn–Sham 态向原子轨道的投影，按 k 点、能带和原子组织。图中权重取决于所选自旋、原子和轨道。

**适用限制**　报告投影口径和归一化，检查能带索引及参考能级。投影权重本身不能直接用作净电荷转移量。判断氧化态和成键强弱还需要与目标物理量相关的独立依据。

定位 2026-12-13 / R27 · DOI 未登记

文件 `integration/objects/59/5934b30f258084ca7065fea979f84ee5593db6e39e5ddb59b4adf90236fa0375` · 记录指纹 `00c5baf9020ade8667205315feb6d979a5fa15d507ba255970ca29093668b2f8`

用 `python3 -B search.py --mode lexical --action trace review:R27 --json` 核对绑定来源。

## review:R29 · 分块均值与误差

gmx analyze 的 -ee 按块求均值。若有 m 个块且块均值为 Bᵢ，文档给出的均值误差平方为各块均值相对均值的离差平方和除以 m(m−1)，并考察误差随块长的变化。

**适用限制**　需有多个有效块，检查块间相关、生产段长度和误差是否稳定。该误差与原始逐帧观测值的标准差含义不同。若另用文档的双指数相关模型拟合，应检查其适用性。

定位 2026-12-13 / R29 · DOI 未登记

文件 `integration/objects/64/648d35a6110412ddc819624b15d4b911a5ca0233b39b7a366cfe7f086b367b14` · 记录指纹 `525ef2f2ea69992726e9b19173394e016801e386edc616a8879f8f3f48c38a88`

用 `python3 -B search.py --mode lexical --action trace review:R29 --json` 核对绑定来源。

## review:R34 · 由屏蔽常数计算化学位移

ORCA 的丙酸 ¹³C 示例以 TMS 为参照。用无量纲屏蔽常数计算 δ = (σref − σcalc)/(1 − σref)，屏蔽较小时可用差值近似。文档提醒大屏蔽时不能忽略分母。

**适用限制**　确认参考物、核种、溶剂和计算层级。若屏蔽以 ppm 给出，代入精确式前应统一尺度，再把结果换回 ppm。

定位 2026-12-13 / R34 · DOI 未登记

文件 `integration/objects/85/8574732bfbec218ae19c73674982622f628b5218d4e3326bdcbc268ee1b97492` · 记录指纹 `a67a67a62634e1d02fcf4b91cc58eed2c5bc5b77f1b5079c4600781da79872ff`

用 `python3 -B search.py --mode lexical --action trace review:R34 --json` 核对绑定来源。

## review:R78 · 阻抗谱分析中的重复测量、频段截取与参照电极

表 1 按时间列出 12 组条件，每组三次重复，对应 36 份阻抗谱。首尾是不同时间的开路记录。作者按 Kramers–Kronig 一致性筛选分析区间，并使用重复测量估计误差结构，受控电位参照为 Ag|AgCl。

**适用限制**　三次重复不能等同于三种独立材料。开路测量不能直接视为同一设定电位的数据点。未得到逐频复阻抗原始数据，无法独立重做频段检验和模型拟合。

定位 Abstract (part 0) · Experimental · ¶6 (part 6) · Data analysis · ¶10 (part 10) · DOI 10.1088/1741-2552/add090

文件 `integration/objects/64/64b10fd148bd82a9dd37c646388daad427ba5dcc133224b3e6607c3c68c11514` · 记录指纹 `b99dda0f1f4168b70de09842d2710afdd614f863dbc2643593e9c84ec2660f56`

用 `python3 -B search.py --mode lexical --action trace review:R78 --json` 核对绑定来源。

## review:R106 · 微分 Tafel 分析中的导数、平滑与拟合窗口

作者提出用电流对电位的一阶导数辅助选择拟合区间。其数据处理通常先做 20 点二阶 Savitzky–Golay 平滑。该点数取自原文，改变采样间隔会改变实际电位窗口。

**适用限制**　需记录采样步长、软件算法和边界处理，复查背景、欧姆压降、传质与多反应叠加。常数偏置求导后消失，电位依赖的背景仍在。导数稳定区间本身不能证明唯一机理。

定位 Data Treatment and Analysis · ¶13 (part 12) · Exponential Slopes upon Derivation · ¶18 (part 18) · Conclusions · ¶30 (part 30) · DOI 10.1021/acscatal.2c03581

文件 `integration/objects/e7/e7975322cd4e02a4d4c5167806f0aba6ad7233710813ea2f71d075f27d9095c5` · 记录指纹 `f916b08cb78cf605d19f11b2defa82b0ad9e356d94bb6e8edf960521e93d7e43`

用 `python3 -B search.py --mode lexical --action trace review:R106 --json` 核对绑定来源。

## review:R120 · 膜内碳纳米管的转动扩散 · 拟合窗与周期盒尺寸效应

POPC 膜内碳纳米管的面内转角须累计相邻帧的增量。用角均方位移拟合 a + 2Dt，斜率除以 2 得转动扩散系数。文中碳纳米管采用 3 至 7 ns 拟合窗，按 60 至 80 ns 分块估算误差。图 5 固定流体动力学半径 0.72 nm，仅拟合无限盒极限 D₀。

**适用限制**　拟合窗、分块长度与有限尺寸修正依赖具体体系。小盒中镜像距离很短，流体力学以外的作用可能占主导。4 nm 盒的轻微偏低须与均方位移噪声一同评估。不能把转动扩散斜率用于二维平移，也不能据此假定其他盒长无偏。

定位 2026-12-13 / R120 · DOI 10.1021/acs.jpcb.9b01656

文件 `integration/objects/42/42cf64fbc36a0d44f7736a09804b62dcddc8bdd05cb2c26248b96c678429ecc1` · 记录指纹 `675f638593979444a03c6474af1f24cd6e78b84f2edaa09c2d88958578bce37f`

用 `python3 -B search.py --mode lexical --action trace review:R120 --json` 核对绑定来源。

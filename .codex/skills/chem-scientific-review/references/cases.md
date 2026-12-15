# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R49 · 自动化分子工作流的成功率解释

论文比较结构化工具调用与任务分解在给定基准上的完成情况。任务分解会改变模型在这些基准上的表现。

**适用限制**　需区分流程成功、数值一致和科学解释。原文基准上的高分不代表本机新任务或其他工具版本已验证。

定位 Abstract (part 0) · Conclusions · ¶35 (part 36) · DOI 10.1038/s42004-025-01776-9

文件 `integration/objects/98/984dc58e7dcbd56fd800f47659824073b97348a9269f4d9f27dd17a9e8fbdd47` · 记录指纹 `60a45ae4c10afdc770bc2b8b5f9640265950e91fc952784587e8cda71fd6a973`

用 `python3 -B search.py --mode lexical --action trace review:R49 --json` 核对绑定来源。

## review:R71 · MN15 表 11 的名次更正与跨版本核对

原文把 MN15 的平均名次列作 9，最差名次为 29。正式更正同时涉及表 11、第 6.1 节及第 7 节。更正后 28 个类别的 MN15 名次合计 299，平均约 10.68，按表中整数精度记为 11，最差为 35。MN15-L 为 467/28，约 16.68，取整为 17。已逐列核对所列 12 个泛函的整数平均及最低名次。

**适用限制**　分类名次不等于绝对误差，也不能推出任一金属表面上的优劣。两版第 18 行名称由 3dEE8 变为 3dAEE8，不能仅凭行号将两行的测量对象视为同一对象。两表共 336 个分类排名格中按位置有 95 格变化。此复核未从原始能量重新生成 83 个泛函的排名。

定位 Performance for database 2015B · ¶92 (part 90) · Concluding remarks · ¶127 (part 125) · DOI 10.1039/c6sc00705h

文件 `integration/objects/b1/b12567d6e89d0dc6819e1dfcd970293e13413d3b63c132bf86e19c5f279c7274` · 记录指纹 `885ce2a2c1f5e74dc81eed508084de9a80c1142f454b8385d93dce22876abf4e`

用 `python3 -B search.py --mode lexical --action trace review:R71 --json` 核对绑定来源。

## review:R72 · MN15 更正中的名次阈值与适用范围

按更正后表 11 的 28 行计数，名次数字大于 25 的类别数分别为 MN15-L 4 个、M06 9 个、M06-2X 11 个、ωB97X-D 11 个，M06-L 与 τ-HCTHhyb 各 18 个。更正正文使用的阈值和旧正文不同。

**适用限制**　这里统计的是排名数字超过阈值的项数。未用旧表的阈值，也未将排名平均值解释为能量或统计显著性。

定位 PMC6063197 · ¶1 (part 0) · PMC6063197 · ¶2 (part 1) · PMC6063197 · ¶3 (part 2) · DOI 10.1039/c6sc90044e

文件 `integration/objects/82/82ac73686c11f6c047f321d1fbdafdbd1918c193cf3e9087a601cd9883295cf2` · 记录指纹 `ccf689b7f9894e4038bf4d955a137d69a1ab8876800e85238531323d0d1627c8`

用 `python3 -B search.py --mode lexical --action trace review:R72 --json` 核对绑定来源。

## review:R73 · Atomate2 的错误处理、作业记录与更正范围

VASP 章节分别说明输入集、输出解析与任务运行监控。custodian 记录错误处理动作，不能据此推断最终输出已收敛。出版商更正仅把作者名改为 Aakash A. Naik，未在该更正中改写算法说明。

**适用限制**　文献概述不能替代所装版本和具体任务的实际输出。库中 Q-Chem 过渡态优化案例是独立反例，归档中的历史处置没有带来成功终止；该示例不用于评价 VASP 模块成功率。

定位 Atomate2 design philosophy and overview · ¶11 (part 11) · Atomate2 design philosophy and overview · ¶14 (part 14) · VASP · ¶34 (part 34) · DOI 10.1039/d5dd00019j

文件 `integration/objects/e8/e8a5760a4a957c795f918edeb2df9bcb10b977c8c6651e3614eccc9fb31da12e` · 记录指纹 `68f9b18376fa7d9f8f881c1957c70e48ff575ac8e0488d2c357e3795d3062dcd`

用 `python3 -B search.py --mode lexical --action trace review:R73 --json` 核对绑定来源。

## review:R75 · 甲烷密度的 MD 与 MC 比较中有符号百分差和表值方向不一致

表 4 将 1800 个甲烷分子的两种模拟并列。表头 MathML 的分子为 MD 密度减 MC 密度后乘 100，分母为 MC 密度。按打印值复算，截断 11.4 Å 和 12.5 Å 时分别约 −0.02022% 和 −0.03164%，原列为正的 0.021 和 0.032。24 Å 时约 +0.00532%，与表中的 0.0053 一致。

**适用限制**　保留原列和有符号复算量。舍入会影响末位，不能解释前两项符号方向。是否有意按绝对值展示需核对作者约定。u 按文中 95% 置信区间解读，不能直接当成独立标准差使用。24 Å 仅是该研究的长截断参照。

定位 Methane–TraPPE · ¶62 (part 63) · Methane–TraPPE · ¶63 (part 64) · Methane–TraPPE · ¶64 (part 65) · DOI 10.1021/acs.jced.5c00010

文件 `integration/objects/99/995cb447b157e0c4b162d6fca38efa309c6db5dde47201c94b76aeb1186c397a` · 记录指纹 `952fdcdac97a01118ad2ba9e8254a5bd0f773975bdf35cd989a6b70cc4d262ab`

用 `python3 -B search.py --mode lexical --action trace review:R75 --json` 核对绑定来源。

## review:R78 · 阻抗谱分析中的重复测量、频段截取与参照电极

表 1 按时间列出 12 组条件，每组三次重复，对应 36 份阻抗谱。首尾是不同时间的开路记录。作者按 Kramers–Kronig 一致性筛选分析区间，并使用重复测量估计误差结构，受控电位参照为 Ag|AgCl。

**适用限制**　三次重复不能等同于三种独立材料。开路测量不能直接视为同一设定电位的数据点。未得到逐频复阻抗原始数据，无法独立重做频段检验和模型拟合。

定位 Abstract (part 0) · Experimental · ¶6 (part 6) · Data analysis · ¶10 (part 10) · DOI 10.1088/1741-2552/add090

文件 `integration/objects/64/64b10fd148bd82a9dd37c646388daad427ba5dcc133224b3e6607c3c68c11514` · 记录指纹 `b99dda0f1f4168b70de09842d2710afdd614f863dbc2643593e9c84ec2660f56`

用 `python3 -B search.py --mode lexical --action trace review:R78 --json` 核对绑定来源。

## review:R103 · 甲醇氧化中质量活性、比活性与铂表面积的量纲不闭合

表 3 首样品的质量活性为 398.20 mA/mgPt，商业铂黑为 158.12，约为 2.52 倍。印刷的比活性却为 0.847 和 1.410 mA/cm²Pt，大小关系反转。若两项采用同一电流、铂质量及电化学活性面积，则比活性等于质量活性除以 10 倍以 m²/gPt 计的 ECSA。按表中四行算得 0.4210、0.5752、0.3790、0.1491，与所列值均不同。

**适用限制**　此为同一归一化条件下的一致性检验。表格未证明各列使用同一电位和同一组电流。需取得原始伏安数据、铂载量、几何面积与 ECSA 算法后定位原因。保留印刷值，不认定哪一列错误。

定位 Abstract (part 0) · H2 adsorption and desorption · ¶32 (part 33) · Methanol oxidation reaction · ¶36 (part 37) · Methanol oxidation reaction · ¶37 (part 38) · DOI 10.1016/j.jare.2020.06.025

文件 `integration/objects/a1/a1d3640163e581640ed96573259e490c55bf0de4dcb895763947a7b9c2cfd825` · 记录指纹 `ffb37ec8d897f01e2be452ee56f184ff99574d2da37ef03cc80186ef91cf0dd4`

用 `python3 -B search.py --mode lexical --action trace review:R103 --json` 核对绑定来源。

## review:R108 · 镍基金属有机框架的羟基归属和第 36 条引文

原文将约 3400 cm⁻¹ 的宽带与羟基、配位或吸附水联系，合引第 35、36 条。关注声明在第 36 条被引论文的元数据下，后续更正 10.1039/d4ra90078b 已撤销该声明。

**适用限制**　声明的对象为 10.1039/d0ra09970h。核对原谱和其他对照后才能判断具体水环境。更正并不使峰位成为唯一鉴别证据。

定位 Results and Discussion · ¶5 (part 5) · DOI 10.1002/cssc.202502581

文件 `integration/objects/3e/3e7230a5c12ab9f58cf85025d95dbb829ab1a3767565cba1de354d22e1a00100` · 记录指纹 `99cec2b25be6f82b5214620af08e2eb14d3321867a7a04bd24b0e77c4680f895`

用 `python3 -B search.py --mode lexical --action trace review:R108 --json` 核对绑定来源。

## review:R109 · 钴配位解释与第 51 条引文的适用边界

原文结合 Co K 边吸收谱讨论局域配位变化并合引第 51、52 条。关注声明 PMC10633788 关联第 51 条，DOI 为 10.1039/d0ra09298c。原文的 XML 未将此声明列为本文出版事件。

**适用限制**　需另核对吸收边、背景扣除、散射路径、拟合质量和第 52 条证据。不能从一个相关条目的出版状态直接判断原始光谱有效性。

定位 Results and Discussion · ¶12 (part 12) · DOI 10.1002/advs.76610

文件 `integration/objects/36/362102d2b71aa57193f41e588d360a7d93fe3a156738f7c7853b3ca362e0ecdf` · 记录指纹 `51b49d9fee9bc87376d47bdb1efe38da51236a150d55030e4092dff55545d6f4`

用 `python3 -B search.py --mode lexical --action trace review:R109 --json` 核对绑定来源。

## review:R110 · 综述中尿素合成的电催化和光催化章节

第 21 至 44 段属于电催化讨论，含单中心、双中心和异质结构分类。第 45 段起另述光催化。综述适合定位原始研究。

**适用限制**　需要回到各论文核查空白、氮源和碳源对照、产物鉴别、定量基准、电荷和测试时长。不得把光催化产率直接换成电催化法拉第效率。

定位 Electrocatalysts · ¶21 (part 21) · Electrocatalysts with Single Site · ¶23 (part 23) · DOI 10.1002/smsc.202500289

文件 `integration/objects/d7/d76fa39385cc479f241c9677a4c01b7cb46e1efc027348d9351b0195d78c6441` · 记录指纹 `3995a95c2c4349dbc0d26a40b35dabcf5817c7d2d82361565b2e513b3936e86a`

用 `python3 -B search.py --mode lexical --action trace review:R110 --json` 核对绑定来源。

## review:R111 · 复合材料析氧与光降解测试中的动力学推断

原文把光照降解与 1 M KOH 三电极析氧分开。作者针对测得的约 57 mV/dec 至少给出两种可能步骤。不得将光照降解率当作析氧活性。

**适用限制**　回读电极面积、背景与欧姆压降处理、拟合区间、传质和覆盖度。即使测得单一直线斜率，也不足以区分不同微观途径。

定位 Photocatalytic activity of the NH2-MIL-101(Fe)@WS2 heterostructure · ¶21 (part 21) · Electrocatalytic activity of the composite NH2-MIL-101(Fe)@WS2 · ¶33 (part 33) · Electrocatalytic activity of the composite NH2-MIL-101(Fe)@WS2 · ¶38 (part 38) · DOI 10.1039/d6ra09584d

文件 `integration/objects/a0/a0a67b6f436866e813938b762e4f949fbc47563b36582fe2ca3b71b52b69da26` · 记录指纹 `749e675082d41fe7bee6548cfdf595999861981c19e4ad91db165bd2751c56ce`

用 `python3 -B search.py --mode lexical --action trace review:R111 --json` 核对绑定来源。

## review:R115 · NHPI 法拉第效率与 TOF 更正的边界

1 mM NHPI 单独催化 CF₃BnOH 电解时，法拉第效率在原表 4 和正文为 (100 ± 28)%，更正主表印为 (10 ± 28)%，两版补充表 S2 均为 100.02%。更正说明针对周转频率。NHPI 的 TOF 从 0.24 变为 0.12 s⁻¹，Ru₃O 从 0.13 变为 0.06 s⁻¹，联用时保持 3.14 s⁻¹。更正主表与新版 S2 的这些 TOF 一致。

**适用限制**　主表和补充表的行序不同。按催化剂和电位核对，不能按行号对齐。两份 PDF 均核至 S31。缺原始积分电荷、产物标定与重复测量记录。不把 10 或 100 解释为已证实的排字错误，不据此排序选择性，不按点估计反推误差类型。

定位 2026-12-13 / R115 · DOI 10.1021/jacsau.5c00494

文件 `integration/objects/d5/d528ec4dc6ddacf311a618b6234c4bdda0e2f79a4a92a37d56e301db8a209a6f` · 记录指纹 `775a4b713c69dc0d57f48a92c040e5c2778b2d94fbfb1732a9b84c8e6f174bee`

用 `python3 -B search.py --mode lexical --action trace review:R115 --json` 核对绑定来源。

## review:R119 · NHPI 法拉第效率争议 · 从 GC-MS 与两条电解曲线复算

NHPI 单独电解，S4 四次 GC-MS 分析平均 255.575 µg/mL，按 24 mL 得 3.523 × 10⁻⁵ mol。图 S41 的电荷曲线估读约 6.79 C，电流图积分约 6.77 C。用前者复算 FE 约 100%，固定电荷下样本标准差约 28 个百分点，较支持原表 4 的 (100 ± 28)%。更正表 4 印作 (10 ± 28)%，若采用 S4 的产物量则需约 67.98 C。两版 S2 列出的 4.23 × 10⁻⁵ mol 配合同图反而给出约 120%。

**适用限制**　原件按单独 NHPI 的 0.83 V 和 4.91 h 配对。两图来自同一次电解，四次测量是分析重复。S4 的 NHPI 校正比均无法通过简单峰面积相除重现，联用条件下标定图交叉引用亦待核。图像估读、舍入和条件计算不能替代原始电荷或测量不确定度。保留冲突，勿用该效率作定量选择性结论。

定位 2026-12-13 / R119 · DOI 未登记

文件 `integration/objects/e0/e05e9091731bc770b4a86a3fcf98bb924270c471e6add72131200df2272a447f` · 记录指纹 `c293c48ffa5c6170474dfe31ec38cef25371573009163a8a99d49b616a53785c`

用 `python3 -B search.py --mode lexical --action trace review:R119 --json` 核对绑定来源。

## review:R123 · SCF 初猜 · 非单重态分母的几何证据

四组坐标文件按来源有 183、28、32 和 23 份，合计 266。逐项读电荷和多重度。按方法段剔除 2 个带电体系和 Bühl 组中重叠的 5 个中性单重态后，得到 259 个中性体系。31 个二重态加 6 个三重态为 37，另有 222 个单重态。几何清单支持表 1 标题与方法段。

**适用限制**　只按作者明确列出的排除项处理，不按分子式去重。XYZ 的电荷与多重度只说明输入分组。结果段的 39 与复算不符，仍需核对参与结果统计的逐项原始记录。勿据此改写原文或重算平均投影。

定位 2026-12-13 / R123 · DOI 未登记

文件 `integration/objects/d0/d01e963b822dc63e6ce64d539bbb693396d11f16456d350b7900254ba7e77584` · 记录指纹 `9a1414d0f32a2078f287e2f76d719529509a52b0c6bbddba3eef4739625727b1`

用 `python3 -B search.py --mode lexical --action trace review:R123 --json` 核对绑定来源。

## review:R124 · SCF 初猜 · 从逐分子投影核对非单重态的分组及统计差异

16 张逐分子表与 XYZ 按名称和重数配对。8 组各列 222 个中性单重态和 37 个中性非单重态，支持主表标题和方法段。按初猜方法名对齐表 1 与 S5、S6、S13、S14，复算 72 项 HF 投影统计。S6 有 5 项、S14 有 3 项绝对差超过 0.001，均在非单重态列。S6 的 HUCKEL 表 1 最小值 0.868，按补表为 0.901。S14 的 CHA-X 表 1 最小值 0.920，按补表为 0.898。

**适用限制**　结果段仍写 39，未据此修改分母。两种 PDF 解析方式对同一附件交叉核对，不能视为独立实验。两侧显示精度各允许 0.0005 舍入。补表使用同一列名复算，不能据相近数值自行交换标签。请核对未舍入数据和方法列映射。

定位 2026-12-13 / R124 · DOI 未登记

文件 `integration/objects/bc/bcb7396f4c203e2803be455ab6b090d9f9d78eff8fff1511ac6e3154b9c25144` · 记录指纹 `83745f8050ae357b0aa7ab6b4f77e301ccabe85a833211cbf8189b9359c49591`

用 `python3 -B search.py --mode lexical --action trace review:R124 --json` 核对绑定来源。

## review:R125 · 碘酸根还原 · 更正式（3）与（4）的钨氧化态、原子数及电荷守恒

碘酸根还原的式（3）、（4）见作者更正。原文 XML 中三处 W 的上下标缺失，不能仅凭扁平文本区分原子个数与氧化态。更正中每个配合物含 11 个 W，式（3）中每个配合物的 W(V) 从 4 个变为 2 个，式（4）中从 6 个变为 4 个。按各式所列的 3 个配合物计算，W 的形式失电子数为 6，等于一个 IO₃⁻ 转为 I⁻ 的形式得电子数。计入配位水和产物水，两式左右总电荷分别均为 −19，Si、W、Ni、I、O 的核数分别为 3、33、3、1、123，H 在式（3）两侧各 18，在式（4）两侧各 24。

**适用限制**　按更正 XML 的上下标和 W(V)、W(VI)、I(+V)、I(−I) 的形式氧化态核账。两式各消耗一个碘酸根，不能相加后仍按一个碘酸根计量。守恒不能证明反应路径、实测电子转移数、动力学或电极选择性。核查用 formulas 查原文与更正，勿将原文段号或式号误作化学计量系数。

定位 2026-12-13 / R125 · DOI 10.1039/d1ra00845e

文件 `integration/objects/70/7075a97a70ffba5af881f890954f9c5f7d351047b0523f037a61efb536877acf` · 记录指纹 `31f9562fe4cfe93ceffb4cb658bcbf547b92607b50bee497211c98bd5bf2c614`

用 `python3 -B search.py --mode lexical --action trace review:R125 --json` 核对绑定来源。

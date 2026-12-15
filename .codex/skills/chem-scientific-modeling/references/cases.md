# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R02 · 多吸附物表面的总能计数

产物超胞相对 FeNi₁₇H₁₈O₃₆ 多 6 个 O 和 6 个 H。VASP 5.4.4 的 PBE+U 数据按 E(产物) − E(表面) − 6E(H₂O) + 3E(H₂) 复算为 11.68819143 eV，平均每个 OH 为 1.948031905 eV。

**适用限制**　产物总能计一次。除以 6 只给这一覆盖度的平均值，求第六个 OH 的增量还需同口径的五吸附物构型。

定位 2026-12-13 / R02 · DOI 10.1021/acscatal.2c05656

文件 `integration/objects/40/4062bdbe0f1ce644da33e72658261890b2d1a588028977a41813ee183657daf1` · 记录指纹 `8169c0598c40067ba2560d5bd18b0de1a6241a8736c1a84c48d15321dc98130a`

用 `python3 -B search.py --mode lexical --action trace review:R02 --json` 核对绑定来源。

## review:R25 · 吸附结构的真空厚度

ASE 的 Al(111) 示例先加入 H 吸附物，再沿第三晶胞轴居中。该例 vacuum=10.0 表示沿表面法向两侧各留 10 Å，参照包含吸附物的整体构型。

**适用限制**　核对最外层原子至两侧边界的距离，避免将单侧留空误读为总留空。示例尺寸不能代替目标体系的真空收敛测试。

定位 2026-12-13 / R25 · DOI 未登记

文件 `integration/objects/f1/f190ffccdaa8abfd772e1262535b15884206fbfa8baa725caa6f6a369cc301c4` · 记录指纹 `3cefc6fd461569505975e1807cf4b43a8a3f25368d41dd41cc0cc3c1f78c3788`

用 `python3 -B search.py --mode lexical --action trace review:R25 --json` 核对绑定来源。

## review:R31 · 构象嵌入的随机性

RDKit 的 EmbedMolecule 文档把 randomSeed 作为用于重复生成坐标的随机种子。该重载的默认值 −1 表示不指定种子。

**适用限制**　记录输入立体化学、嵌入算法、其他参数和软件版本。重复得到同一组坐标不能证明找到全局最低能构象。

定位 2026-12-13 / R31 · DOI 未登记

文件 `integration/objects/08/08b6d6ba46c6a7c67709f006c64778bfcb3200b6399344b543c01a51900b9a6a` · 记录指纹 `6e3cb92564007d8c192d1231dc9cec538358a2140cb7bedc170bf04a6ecccd3c`

用 `python3 -B search.py --mode lexical --action trace review:R31 --json` 核对绑定来源。

## review:R35 · 恒电势下的力与振动响应

作者在对应电子数和费米能级比较两种系综，一阶坐标导数相同。求振动响应需要进一步求导，不能从力相等推断两种系综的频率一致。

**适用限制**　迁移到其他界面先核对电位定义、覆盖度、溶剂和电解质空腔。Stark 斜率对空腔参数的敏感性需要单独测试。

定位 Abstract (part 0) · Discussion · ¶64 (part 64) · DOI 10.1038/s41524-026-02200-z

文件 `integration/objects/0b/0ba5ace945f85f244783832eb2458fe9d876d77ea023252c97c1ac3190dcab4e` · 记录指纹 `8b78c3ee88e699045165c0d9f0c72697eb32560a7a5c0ef17cc24978cf280327`

用 `python3 -B search.py --mode lexical --action trace review:R35 --json` 核对绑定来源。

## review:R41 · 自洽 Hubbard 参数的结构绑定

作者用基于 AiiDA 的流程将原子结构与位点 U、位点间 V 信息一起保存，并通过 DFPT 计算参数。

**适用限制**　换结构、投影基或近邻定义后要核对 V 配对与自洽条件。禁止只抄录单个 U 值作为通用参数。

定位 Abstract (part 0) · Discussion · ¶37 (part 39) · DOI 10.1038/s41524-025-01685-4

文件 `integration/objects/62/62eee3181daadaa237efeb67c5cba4094a68f0363e47e3edca866b549d56702b` · 记录指纹 `536475e85ecae0a1d6c8de16abde2bf5a7b5322add176ee83856af9c5e67d141`

用 `python3 -B search.py --mode lexical --action trace review:R41 --json` 核对绑定来源。

## review:R46 · Cu(I) 激发态几何的环境效应

论文比较孤立与 QM/MM 模型的几何弛豫及荧光能，讨论环境刚性对几何展平和蓝移的影响。

**适用限制**　同时改变泛函和环境会混合两种效应。应分组固定方法或环境检查，另核对激发态排序。

定位 Abstract (part 0) · Conclusions · ¶42 (part 43) · DOI 10.1021/acs.inorgchem.5c00761

文件 `integration/objects/ec/ec3ff211bb4cf2643030895b9a90a5fcba0f2412918a545e9fa132ed764d45ce` · 记录指纹 `09fd7798804b897d51ac87f711262e7d4a6f3befe9f66048fe50ff2f7b109eb1`

用 `python3 -B search.py --mode lexical --action trace review:R46 --json` 核对绑定来源。

## review:R56 · 开壳层过渡金属的态能与磁性质验证

论文在包含不同氧化态六水合铁配合物的测试集上比较 CC2 与嵌入式 EOM-CCSD 对开壳层体系的表现。

**适用限制**　电子态排序、自旋轨道耦合和磁性质需要分别验证。要核对自旋态、多组态特征及环境划分，不能把其中一种性质的精度泛化。

定位 Abstract (part 0) · Conclusions · ¶36 (part 36) · DOI 10.1039/d4cp01129e

文件 `integration/objects/0b/0b9d1a3cac2b922e4d06a3ac7d32185a2fbdfe53008111b022694e06776276ee` · 记录指纹 `5cb32770761394b6db0a796680edc2701cf444df5e4c6869da1f4057ed517a61`

用 `python3 -B search.py --mode lexical --action trace review:R56 --json` 核对绑定来源。

## review:R57 · 石墨嵌锂的初态与构型采样

作者在不同锂浓度和初始分布下用副本交换分子动力学探索构型，讨论石墨堆叠和层间距与锂聚集的关系。

**适用限制**　副本交换产生的构型分布不能直接给出真实时间的扩散速率。需要核对交换统计、目标温度重采样和不同起点的一致性。

定位 Abstract (part 0) · Conclusions · ¶26 (part 26) · DOI 10.1039/d3sc06107h

文件 `integration/objects/c0/c0b4e4a9c01e294788554249a5490993b72cd6923d778d2007064aed6ba85c66` · 记录指纹 `6e879ce241e57533288335361611f0bdf4ae7fe7ef5f62d7f7e7b7fa4fcdf999`

用 `python3 -B search.py --mode lexical --action trace review:R57 --json` 核对绑定来源。

## review:R60 · 实空间网格引起的平移误差

论文在实空间赝势计算中考察固定结构相对网格平移或转动的误差，并在 PARSEC 中用有限差分插值减小这种波动。

**适用限制**　复现时保持几何及边界不变，分别扫描网格位置与间距。不能把这里的离散化误差直接归为真实吸附位能差。

定位 Abstract (part 0) · Conclusions · ¶60 (part 60) · DOI 10.1021/acs.jctc.3c00217

文件 `integration/objects/e8/e828aa0a0411acd63bf3f7cf48d9b98674ba362395ba1fc89b3cb3b0c413ff9c` · 记录指纹 `d74823419ff60a5c7f07f94db7dcd7c9d1218c5366b63d72b25be47696e6cd6f`

用 `python3 -B search.py --mode lexical --action trace review:R60 --json` 核对绑定来源。

## review:R64 · Ni(111) 上 CO₂ 顶位吸附能的原始定义与模型

接收稿第 15 页表 1 的 this work 列将顶位 CO₂ 吸附能报为 −0.16 eV，表头明确不含零点能。第 4 页计算采用自旋极化 BEEF-vdW、415 eV、7×7×1 网格，3×3 四层 Ni(111) 的底部两层固定。

**适用限制**　该值是论文报告的电子吸附能，不能当作自由能或三份原始总能复算结果。核查出版版本与勘误后再决定是否采用。

定位 p.4 (part 5) · p.15 (part 21) · DOI 10.1021/acscatal.0c01599

文件 `integration/objects/c1/c1849e1d993eee6f386e7a3cdf75931b00f2ca33e94fd04ef51565afddb16a09` · 记录指纹 `0a1b5594f6dfbd18186ca4111909b6d0ff5b32599f812a9d5ff89294337e6e7c`

用 `python3 -B search.py --mode lexical --action trace review:R64 --json` 核对绑定来源。

## review:R68 · Ni₃₆CO₂ 的周期几何、约束与格式复读

用最小镜像计算，两个 C–O 键长约 1.17464 和 1.17456 Å，O–C–O 角约 179.92°。碳与最近 Ni 的横向偏移约 0.0373 Å。ASE 复读 POSCAR 与 extxyz 的 39 个元素、晶胞、周期性和前 18 个固定索引相符。

**适用限制**　结构近线性，坐标无法单独证明稳定性或收敛。extxyz 没有填充能量或力，不得将其当作独立样本。

定位 S12–S13 · R1 · POSCAR (part 0) · DOI 未登记

文件 `integration/objects/f8/f89733df08c8a129d9e9d633dd2325b10622ffe245e47cae95233347f2a81011` · 记录指纹 `293fbb95bfbeff2f0c18336aafca0fab31adaaa79c1383b3b94c637bccf85d8d`

用 `python3 -B search.py --mode lexical --action trace review:R68 --json` 核对绑定来源。

## review:R79 · CO₂ 中的原子电荷受分区、基组与电子结构方法共同影响

原文对比不同电荷分配方法。以 AIM 的 CO₂ 中碳为例，B3LYP/6-311G** 给出 2.13 e，HF/aug-cc-pVQZ 给出 2.73 e，后者减前者为 +0.60 e。

**适用限制**　这对计算同时改变了方法和基组，不能把差异全部归因为单一因素。分区电荷不能直接等同于形式氧化数或实验可观测转移电子数。

定位 1.1 Wavefunction partitioning and orbital based schemes · ¶5 (part 5) · 3.1.2 Wavefunction population analysis · ¶25 (part 25) · 3.1.3 Volume based population analysis · ¶30 (part 30) · DOI 10.3389/fchem.2023.1152500

文件 `integration/objects/e9/e9841fe180fda1e3201e7cd8ab061f8bb2e4059fad7bbeaa67eeccdac65a55bb` · 记录指纹 `73ba789c4c590eb71ae466666ee00205536beb7e13b7741dde7c7b57ade5e7aa`

用 `python3 -B search.py --mode lexical --action trace review:R79 --json` 核对绑定来源。

## review:R82 · InAs(001) 重构中从化学势到压温条件的映射

原文先把零温表面能写为砷化学势的函数，再将气相压力和温度引入化学势，并考虑振动熵、构型熵。不同化学计量的重构不能仅按裸晶胞总能排序。

**适用限制**　依赖气相储库、表面积归一、表面终止和热力学假设。不能把超高真空下的重构图直接用于含电解液与外加电势的界面。

定位 Abstract (part 0) · Introduction · ¶5 (part 5) · Results and Discussions · ¶22 (part 22) · DOI 10.1038/s41598-017-10881-2

文件 `integration/objects/2a/2afc17a5c305afc42b0c23dff06188e868b3f68dfa97d4002bff6db01cc2ffab` · 记录指纹 `87dc42c3bd62a5b219f094b7650924fc0e89dbfbbbe2a3c601f79653ed9ae308`

用 `python3 -B search.py --mode lexical --action trace review:R82 --json` 核对绑定来源。

## review:R83 · 分子模拟轨迹复用需要的元数据与固定拓扑边界

作者把系统、自由度、力场、采样器、软件和边界条件列为解释轨迹的必要上下文。归档时需要保留坐标文件以外的模型、单位和采样信息，并能定位相应输入和软件版本。

**适用限制**　论文的讨论范围以经典固定拓扑为主。反应性模拟另需核验随时间变化的原子身份和拓扑，不能只沿用固定键表。

定位 Abstract (part 0) · Introduction · ¶3 (part 3) · Requirements · ¶7 (part 7) · DOI 10.1021/acs.jcim.4c01301

文件 `integration/objects/0e/0e5b46556f1bf07f55d4eb9d9a2503401272c0d90358cb9adcdf090a7e4e6bf8` · 记录指纹 `4e7232c9df3097de76584e6d6557c0e33b3aecc076a95d4e1fe31e4edc776ac6`

用 `python3 -B search.py --mode lexical --action trace review:R83 --json` 核对绑定来源。

## review:R98 · FeC26N4 (001) 生成 O* 时哪些条件仍未对齐

同一 FeC26N4 (001) 反应式下有 29 条记录，涉及 29 个不同的洁净结构 ID。JungSpin2025 用 VASP-6.3.2、PBE+U+D3+VASPsol，8 条复算范围为 +1.2277 至 +2.7479 eV。JungHybrid2026 用 VASP-6.4.2、PBE+U+VASPsol，21 条复算范围为 +0.5518 至 +3.6663 eV。逐条用原始 extxyz 总能及带符号系数核算，并核对元素守恒。

**适用限制**　同一总组成并未固定洁净表面构型。每个结果均要回查对应的洁净面，不能把能量范围直接当作误差条。 未重跑电子结构计算，结构 ID 数量也不能等同于物理独立构型数。

定位 UmVhY3Rpb246NDczMjQ0 (part 0) · DOI 10.1021/acscatal.5c04591

文件 `integration/objects/9d/9dcbe853fcd56993d6c2a5f60afe2cf94424585738791b8144fc4de81f990340` · 记录指纹 `da6322f65d97a0cf0aa5bcb75f4addc23bc50dc42df1a101839c770508c12940`

用 `python3 -B search.py --mode lexical --action trace review:R98 --json` 核对绑定来源。

## review:R99 · FeC26N4 (001) 生成 OH* 时哪些条件仍未对齐

同一 FeC26N4 (001) 反应式下有 29 条记录，涉及 29 个不同的洁净结构 ID。JungSpin2025 用 VASP-6.3.2、PBE+U+D3+VASPsol，8 条复算范围为 -0.5661 至 +0.9180 eV。JungHybrid2026 用 VASP-6.4.2、PBE+U+VASPsol，21 条复算范围为 -1.1450 至 +0.8593 eV。逐条用原始 extxyz 总能及带符号系数核算，并核对元素守恒。

**适用限制**　两组内部都出现正值和负值。跨论文的泛函标签不能单独解释符号，还要查构型、自旋、U 参数与参照。 未重跑电子结构计算，结构 ID 数量也不能等同于物理独立构型数。

定位 UmVhY3Rpb246NDczMjQ2 (part 0) · DOI 10.1021/acscatal.5c04591

文件 `integration/objects/14/14da70aa65388ba84ac4974ea76c2d3aaf14dd2a89f08afc6d177d96c729f4be` · 记录指纹 `a66a4a3fbd35d927abaeed72d78944a07d0a16cbef8ef676351239a754ee4566`

用 `python3 -B search.py --mode lexical --action trace review:R99 --json` 核对绑定来源。

## review:R100 · FeC26N4 (001) 生成 OH*OH* 时哪些条件仍未对齐

同一 FeC26N4 (001) 反应式下有 23 条记录，涉及 22 个不同的洁净结构 ID。JungSpin2025 用 VASP-6.3.2、PBE+U+D3+VASPsol，2 条复算范围为 +1.1337 至 +1.2455 eV。JungHybrid2026 用 VASP-6.4.2、PBE+U+VASPsol，21 条复算范围为 -0.1158 至 +2.8910 eV。逐条用原始 extxyz 总能及带符号系数核算，并核对元素守恒。

**适用限制**　OH*OH* 是原始数据中同一共吸附态的标记。不能用两份独立 OH* 的总能相加代替，也不应按总记录数计算独立样本量。 未重跑电子结构计算，结构 ID 数量也不能等同于物理独立构型数。

定位 UmVhY3Rpb246NDczMjcx (part 0) · DOI 10.1021/acscatal.5c04591

文件 `integration/objects/ef/ef31989a6f290494076cc03701057115215cc315234f8c7811b43e5cda93f1da` · 记录指纹 `3babdec41984c33989c55a2d243921a46b80574245235b10b37edfefea6c26f6`

用 `python3 -B search.py --mode lexical --action trace review:R100 --json` 核对绑定来源。

## review:R117 · Ni(111) 的 R1 坐标与固定层版本 · 总能缺口

接收稿第 14 页列出的作者仓库有两版压缩包。两份 CONTCAR_CO2 与补充材料 R1 的晶胞、原子次序和坐标相同。2020 年版固定底部 18 个 Ni，与补表一致。2019 年版固定全部 36 个 Ni，第 19 至 36 号原子的选择性动力学标记有差异。旧版唯一检出 TOTEN 的文件为 Ni36OH2，没有碳。

**适用限制**　不能凭文件名推断输出类型，也不能从 CONTCAR 断定实际优化过程或从固定标记反推作业历史。两版均缺少同级别 CO₂ 吸附态、洁净表面与气相 CO₂ 三总能。电子吸附能仍只引用论文。四组 kMC 输入在两版间完全相同，只计一套来源。

定位 2026-12-13 / R117 · DOI 未登记

文件 `integration/objects/56/5676c33fd4f07ca4c9fd4a22c1f3b11b1f154c71d76f4fd0cfe510670662ace0` · 记录指纹 `0c508f835012ee670cbbbf97bfeaf2d51c26dac52f6c22a892651bdfd174753e`

用 `python3 -B search.py --mode lexical --action trace review:R117 --json` 核对绑定来源。

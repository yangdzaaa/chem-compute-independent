# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R07 · VASP 电子自洽停止条件

在所存 VASP 文档中，正值 EDIFF 的单位为 eV。相邻电子步的总自由能变化和能带结构能变化须同时低于它。取 0 时执行 NELM 指定的电子步数。

**适用限制**　复核最后两次迭代和停止原因。仅知道电子步数、离子步停止或总能打印精度，均不足以判定电子自洽。EDIFF 不能替代离子受力判据。

定位 2026-12-13 / R07 · DOI 未登记

文件 `integration/objects/df/df5eb75b8e68141c6de03239393886d3141bc589da74ee03cdfb39e1fb7bf3bb` · 记录指纹 `8b0abb7aeaafb2e9b4fe60e984a6d2a6cac354dd34d6c45e876b85452cde6a30`

用 `python3 -B search.py --mode lexical --action trace review:R07 --json` 核对绑定来源。

## review:R08 · VASP 离子优化中力与能量判据

EDIFFG 为负时，离子弛豫要求各力的模均小于其绝对值。正值对比相邻离子步总能变化，零值表示在 NSW 步后停止。

**适用限制**　文档明确该参数不适用于分子动力学。核查弛豫报告时应区分步数上限、能量停止和力停止，并核实约束及电子步收敛。检查固定原子及实际参与优化的自由度。

定位 2026-12-13 / R08 · DOI 未登记

文件 `integration/objects/67/6720bbd8425776df98f381769c2bd10667ad657255760b64e031366b9a373b12` · 记录指纹 `0a7db49151588c4e4ba194c9dc2e8f73f9789bc98f8cd01e39475210bb03f6c0`

用 `python3 -B search.py --mode lexical --action trace review:R08 --json` 核对绑定来源。

## review:R25 · 吸附结构的真空厚度

ASE 的 Al(111) 示例先加入 H 吸附物，再沿第三晶胞轴居中。该例 vacuum=10.0 表示沿表面法向两侧各留 10 Å，参照包含吸附物的整体构型。

**适用限制**　核对最外层原子至两侧边界的距离，避免将单侧留空误读为总留空。示例尺寸不能代替目标体系的真空收敛测试。

定位 2026-12-13 / R25 · DOI 未登记

文件 `integration/objects/f1/f190ffccdaa8abfd772e1262535b15884206fbfa8baa725caa6f6a369cc301c4` · 记录指纹 `3cefc6fd461569505975e1807cf4b43a8a3f25368d41dd41cc0cc3c1f78c3788`

用 `python3 -B search.py --mode lexical --action trace review:R25 --json` 核对绑定来源。

## review:R26 · 材料数据库的混合泛函修正

所存 Materials Project 说明区分阴离子和 GGA/GGA+U 混合修正，以及包含 r²SCAN 的混合方案。后者只出现在引入 r²SCAN 计算后的版本中，页面标记为 v2022.10.28 之后。

**适用限制**　构建相图前核对数据库版本、条目来源、泛函和已施加的修正，避免把已校正能量再次校正。该页不能单独确定某一条目的实际修正量。原始总能与修正能分栏保存。

定位 2026-12-13 / R26 · DOI 未登记

文件 `integration/objects/e7/e7e9205ea41f47fe9161d8947a4c87e913fe09804e3a9b21809e80f3dfc8b2f4` · 记录指纹 `14ea735b9ac7819d8c4695038ffb30a847e5372356de49cf335e4233c3338664`

用 `python3 -B search.py --mode lexical --action trace review:R26 --json` 核对绑定来源。

## review:R41 · 自洽 Hubbard 参数的结构绑定

作者用基于 AiiDA 的流程将原子结构与位点 U、位点间 V 信息一起保存，并通过 DFPT 计算参数。

**适用限制**　换结构、投影基或近邻定义后要核对 V 配对与自洽条件。禁止只抄录单个 U 值作为通用参数。

定位 Abstract (part 0) · Discussion · ¶37 (part 39) · DOI 10.1038/s41524-025-01685-4

文件 `integration/objects/62/62eee3181daadaa237efeb67c5cba4094a68f0363e47e3edca866b549d56702b` · 记录指纹 `536475e85ecae0a1d6c8de16abde2bf5a7b5322add176ee83856af9c5e67d141`

用 `python3 -B search.py --mode lexical --action trace review:R41 --json` 核对绑定来源。

## review:R54 · NMC811 多指标基准的联合解释

文献汇编比较首圈容量、库仑效率、保持率和倍率性能，并说明各统计指标未必能在同一个样本上同时达到。

**适用限制**　按电压窗口、组成与循环协议分组。不能把多个来源中最佳指标拼成一块电极的实测性能。

定位 Abstract (part 0) · Conclusions · ¶45 (part 45) · DOI 10.1016/j.heliyon.2023.e21881

文件 `integration/objects/b4/b449b903928ae75596b7edcfc125632745fb8055d13f6f29d1a6c0437225515e` · 记录指纹 `55acab4f6598579e15a41afaab99add33d03738c3da5b4aff5b70ef57b03318c`

用 `python3 -B search.py --mode lexical --action trace review:R54 --json` 核对绑定来源。

## review:R64 · Ni(111) 上 CO₂ 顶位吸附能的原始定义与模型

接收稿第 15 页表 1 的 this work 列将顶位 CO₂ 吸附能报为 −0.16 eV，表头明确不含零点能。第 4 页计算采用自旋极化 BEEF-vdW、415 eV、7×7×1 网格，3×3 四层 Ni(111) 的底部两层固定。

**适用限制**　该值是论文报告的电子吸附能，不能当作自由能或三份原始总能复算结果。核查出版版本与勘误后再决定是否采用。

定位 p.4 (part 5) · p.15 (part 21) · DOI 10.1021/acscatal.0c01599

文件 `integration/objects/c1/c1849e1d993eee6f386e7a3cdf75931b00f2ca33e94fd04ef51565afddb16a09` · 记录指纹 `0a1b5594f6dfbd18186ca4111909b6d0ff5b32599f812a9d5ff89294337e6e7c`

用 `python3 -B search.py --mode lexical --action trace review:R64 --json` 核对绑定来源。

## review:R65 · Ni₄/CeO₂ 表 1 的 Ni(111) 引用列与零点能脚注冲突

表 1 的 CO₂ 行把负载模型本工作两处位点 −1.46、−1.51 eV 与参考文献 53 的 Ni(111) 数值 −0.16 eV 并列。脚注 a 声称所有值包含零点能，所引原文表 1 却明确排除零点能。

**适用限制**　条件字段用于指向引用的原始结果。脚注所称纳入零点能仍有争议，不可作为独立计算重复计数，也不得把负载体系数值套用到纯镍。

定位 DFT Calculations · passages 48335 (part 8) · Ni4/CeO2 Interaction · passages 48342 (part 15) · DOI 10.1021/acscatal.3c05336

文件 `integration/objects/68/686464d8513000f6998751f2b71ecf25413efed67dfb906cb7fc7c6906eeccdb` · 记录指纹 `155755a0bb05a073aab97f6ef0f79e17c5f1d641a947b75fa105b05af20413ed`

用 `python3 -B search.py --mode lexical --action trace review:R65 --json` 核对绑定来源。

## review:R66 · 补充材料中 CO₂ 的位点、形成能差与坐标完整性

S8 表 S7 的顶位、fcc 和 hcp 依次为 −0.16、+0.35 和 +0.36 eV，桥位横线不作零。S5 表 S3 给出的含零点能形成能中，吸附态单体项 0.75 与气相 0.90 eV 相减约为 −0.15 eV。S12–S13 的 R1 可还原 36 Ni、1 C 和 2 O。

**适用限制**　表内形成能有舍入且涉及单体项定义，0.01 eV 的表观差别不足以反演精确零点能校正。后续构型省略的位置不能自行补齐。

定位 S5 (part 4) · S8 (part 7) · S12 (part 11) · S13 (part 12) · DOI 10.1021/acscatal.0c01599.s001

文件 `integration/objects/41/41bfe1033d786e207a1e1883f1ecc245b19c0a2fa148618633bfafe4c3fefb04` · 记录指纹 `9ade39313ceff6f466d39ad30a8af666ee916c44aee1019d6e4d75eb4675c7e7`

用 `python3 -B search.py --mode lexical --action trace review:R66 --json` 核对绑定来源。

## review:R67 · Li–CO₂ 电池工作中的 Ni(111) 与 Ni(200) 吸附构型和方法差异

正文将优化后 CO₂ 描述为弯曲构型，Ni(111) 和 Ni(200) 上分别报告 −0.36、−0.54 eV。方法段采用 VASP、PBE、D3 阻尼修正、550 eV 和 11×5×1 网格，固定底部三层。参照是孤立分子和清洁基底。

**适用限制**　不能把弯曲构型和 BEEF-vdW 近线性顶位模型视为同一条件下的重复测量。该段没有提供同一设置下可复算的三份总能。

定位 Body · passages 80272 (part 15) · Experimental Section · passages 80277 (part 20) · DOI 10.1002/advs.201700567

文件 `integration/objects/b7/b793be707b6d9423a4d05944f9f8229841fe27fb35f4710b9cd880d6a5327065` · 记录指纹 `f337071b26f8fd95b787936f9f8dce227e8c2cce70abeaa46d2e3adf15905cdd`

用 `python3 -B search.py --mode lexical --action trace review:R67 --json` 核对绑定来源。

## review:R68 · Ni₃₆CO₂ 的周期几何、约束与格式复读

用最小镜像计算，两个 C–O 键长约 1.17464 和 1.17456 Å，O–C–O 角约 179.92°。碳与最近 Ni 的横向偏移约 0.0373 Å。ASE 复读 POSCAR 与 extxyz 的 39 个元素、晶胞、周期性和前 18 个固定索引相符。

**适用限制**　结构近线性，坐标无法单独证明稳定性或收敛。extxyz 没有填充能量或力，不得将其当作独立样本。

定位 S12–S13 · R1 · POSCAR (part 0) · DOI 未登记

文件 `integration/objects/f8/f89733df08c8a129d9e9d633dd2325b10622ffe245e47cae95233347f2a81011` · 记录指纹 `293fbb95bfbeff2f0c18336aafca0fab31adaaa79c1383b3b94c637bccf85d8d`

用 `python3 -B search.py --mode lexical --action trace review:R68 --json` 核对绑定来源。

## review:R77 · 赝势基准中原子参照与分子能差的误差范围

该基准包含 669 个中性分子。表 3 单独报告六个原子的对称非磁与低能解差值。氧行以全电子列为参照，MPC、ONCV、GBRV 和 SSSP 列减全电子列依次为 +0.24、−2.92、−2.98 和 0.00 kcal/mol，按打印精度计算。

**适用限制**　该表的对象是孤立原子，不能拿这些数值给周期表面的总能做通用修正。同组成能差中可能抵消的原子参照，与原子化能、不同组成体系要分开核查；零差仅限打印精度。

定位 Abstract (part 0) · Molecule set · ¶21 (part 21) · Molecule set · ¶26 (part 26) · DOI 10.1039/d6cp00528d

文件 `integration/objects/1d/1d44a0b2bd74c4c753c999960bd5390f4a4b91c91aa3ae5f706bff658a186d57` · 记录指纹 `324a147657b55ae8bc26ea25967a89cfab8d7430f5c3cb9c81cd2aba49a159fd`

用 `python3 -B search.py --mode lexical --action trace review:R77 --json` 核对绑定来源。

## review:R82 · InAs(001) 重构中从化学势到压温条件的映射

原文先把零温表面能写为砷化学势的函数，再将气相压力和温度引入化学势，并考虑振动熵、构型熵。不同化学计量的重构不能仅按裸晶胞总能排序。

**适用限制**　依赖气相储库、表面积归一、表面终止和热力学假设。不能把超高真空下的重构图直接用于含电解液与外加电势的界面。

定位 Abstract (part 0) · Introduction · ¶5 (part 5) · Results and Discussions · ¶22 (part 22) · DOI 10.1038/s41598-017-10881-2

文件 `integration/objects/2a/2afc17a5c305afc42b0c23dff06188e868b3f68dfa97d4002bff6db01cc2ffab` · 记录指纹 `87dc42c3bd62a5b219f094b7650924fc0e89dbfbbbe2a3c601f79653ed9ae308`

用 `python3 -B search.py --mode lexical --action trace review:R82 --json` 核对绑定来源。

## review:R117 · Ni(111) 的 R1 坐标与固定层版本 · 总能缺口

接收稿第 14 页列出的作者仓库有两版压缩包。两份 CONTCAR_CO2 与补充材料 R1 的晶胞、原子次序和坐标相同。2020 年版固定底部 18 个 Ni，与补表一致。2019 年版固定全部 36 个 Ni，第 19 至 36 号原子的选择性动力学标记有差异。旧版唯一检出 TOTEN 的文件为 Ni36OH2，没有碳。

**适用限制**　不能凭文件名推断输出类型，也不能从 CONTCAR 断定实际优化过程或从固定标记反推作业历史。两版均缺少同级别 CO₂ 吸附态、洁净表面与气相 CO₂ 三总能。电子吸附能仍只引用论文。四组 kMC 输入在两版间完全相同，只计一套来源。

定位 2026-12-13 / R117 · DOI 未登记

文件 `integration/objects/56/5676c33fd4f07ca4c9fd4a22c1f3b11b1f154c71d76f4fd0cfe510670662ace0` · 记录指纹 `0c508f835012ee670cbbbf97bfeaf2d51c26dac52f6c22a892651bdfd174753e`

用 `python3 -B search.py --mode lexical --action trace review:R117 --json` 核对绑定来源。

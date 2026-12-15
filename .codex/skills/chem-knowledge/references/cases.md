# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R01 · Cu(111) 上 NO 吸附能

在 Cu₃₆(111) 上，按 NO(g) + * → NO* 配平，从同组 QE-5.1、BEEF-vdW 结构读出的总能相减得到 −0.9969054181 eV。按两位小数显示为 −1.00 eV。

**适用限制**　三份结构对应同一组参照。数值是该模型的电子反应能，不能直接解释为溶液中给定电位的吸附自由能。该差值也不能直接给出活化能或整条硝酸根还原路线的过电位。

定位 2026-12-13 / R01 · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/bd/bd9a1838c27bd4a7de7f91df2168715f75365060b8b853f980213c54fd1443ec` · 记录指纹 `fd580f25542f6ee6620c4710a10dea70e6f445a76107d0f8c9dbc3bb93893640`

用 `python3 -B search.py --mode lexical --action trace review:R01 --json` 核对绑定来源。

## review:R02 · 多吸附物表面的总能计数

产物超胞相对 FeNi₁₇H₁₈O₃₆ 多 6 个 O 和 6 个 H。VASP 5.4.4 的 PBE+U 数据按 E(产物) − E(表面) − 6E(H₂O) + 3E(H₂) 复算为 11.68819143 eV，平均每个 OH 为 1.948031905 eV。

**适用限制**　产物总能计一次。除以 6 只给这一覆盖度的平均值，求第六个 OH 的增量还需同口径的五吸附物构型。

定位 2026-12-13 / R02 · DOI 10.1021/acscatal.2c05656

文件 `integration/objects/40/4062bdbe0f1ce644da33e72658261890b2d1a588028977a41813ee183657daf1` · 记录指纹 `8169c0598c40067ba2560d5bd18b0de1a6241a8736c1a84c48d15321dc98130a`

用 `python3 -B search.py --mode lexical --action trace review:R02 --json` 核对绑定来源。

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

## review:R68 · Ni₃₆CO₂ 的周期几何、约束与格式复读

用最小镜像计算，两个 C–O 键长约 1.17464 和 1.17456 Å，O–C–O 角约 179.92°。碳与最近 Ni 的横向偏移约 0.0373 Å。ASE 复读 POSCAR 与 extxyz 的 39 个元素、晶胞、周期性和前 18 个固定索引相符。

**适用限制**　结构近线性，坐标无法单独证明稳定性或收敛。extxyz 没有填充能量或力，不得将其当作独立样本。

定位 S12–S13 · R1 · POSCAR (part 0) · DOI 未登记

文件 `integration/objects/f8/f89733df08c8a129d9e9d633dd2325b10622ffe245e47cae95233347f2a81011` · 记录指纹 `293fbb95bfbeff2f0c18336aafca0fab31adaaa79c1383b3b94c637bccf85d8d`

用 `python3 -B search.py --mode lexical --action trace review:R68 --json` 核对绑定来源。

## review:R86 · Cu36(111) 上 NO2* 解离的路径和独立结构参照

路径末帧减首帧为 +0.34611 eV。独立结构按带符号计量求和为 +0.02543 eV。初态与独立 NO₂ 吸附结构使用同一 ID。终态的 NO 与 O 同处路径晶胞。另一式按 NO* 与 O* 两份独立结构和洁净面计量。在末帧取距 N 最远的 O，沿同一原子序号回查，最小镜像距离从 1.301 Å 变到 3.088 Å。离散最高帧相对首帧为 0.64402 eV。

**适用限制**　两条记录都给正值，不能因此把两种终态视为等价。引用时给出各自结构 ID。 仅核对源数据中的总能与几何，不作实验速率或独立过渡态验证。

定位 UmVhY3Rpb246NDU2NjUx (part 0) · DOI 10.1021/acscatal.4c06394

文件 `integration/objects/9f/9f86771be1f57b9cd3718001912d6598118ac77de6c2a741dabf3dc8afafa290` · 记录指纹 `8fad0fac6af7f23ad8455a9d7ba290e5a3947fdd6f8302c18282ee1b9e971942`

用 `python3 -B search.py --mode lexical --action trace review:R86 --json` 核对绑定来源。

## review:R117 · Ni(111) 的 R1 坐标与固定层版本 · 总能缺口

接收稿第 14 页列出的作者仓库有两版压缩包。两份 CONTCAR_CO2 与补充材料 R1 的晶胞、原子次序和坐标相同。2020 年版固定底部 18 个 Ni，与补表一致。2019 年版固定全部 36 个 Ni，第 19 至 36 号原子的选择性动力学标记有差异。旧版唯一检出 TOTEN 的文件为 Ni36OH2，没有碳。

**适用限制**　不能凭文件名推断输出类型，也不能从 CONTCAR 断定实际优化过程或从固定标记反推作业历史。两版均缺少同级别 CO₂ 吸附态、洁净表面与气相 CO₂ 三总能。电子吸附能仍只引用论文。四组 kMC 输入在两版间完全相同，只计一套来源。

定位 2026-12-13 / R117 · DOI 未登记

文件 `integration/objects/56/5676c33fd4f07ca4c9fd4a22c1f3b11b1f154c71d76f4fd0cfe510670662ace0` · 记录指纹 `0c508f835012ee670cbbbf97bfeaf2d51c26dac52f6c22a892651bdfd174753e`

用 `python3 -B search.py --mode lexical --action trace review:R117 --json` 核对绑定来源。

## review:R125 · 碘酸根还原 · 更正式（3）与（4）的钨氧化态、原子数及电荷守恒

碘酸根还原的式（3）、（4）见作者更正。原文 XML 中三处 W 的上下标缺失，不能仅凭扁平文本区分原子个数与氧化态。更正中每个配合物含 11 个 W，式（3）中每个配合物的 W(V) 从 4 个变为 2 个，式（4）中从 6 个变为 4 个。按各式所列的 3 个配合物计算，W 的形式失电子数为 6，等于一个 IO₃⁻ 转为 I⁻ 的形式得电子数。计入配位水和产物水，两式左右总电荷分别均为 −19，Si、W、Ni、I、O 的核数分别为 3、33、3、1、123，H 在式（3）两侧各 18，在式（4）两侧各 24。

**适用限制**　按更正 XML 的上下标和 W(V)、W(VI)、I(+V)、I(−I) 的形式氧化态核账。两式各消耗一个碘酸根，不能相加后仍按一个碘酸根计量。守恒不能证明反应路径、实测电子转移数、动力学或电极选择性。核查用 formulas 查原文与更正，勿将原文段号或式号误作化学计量系数。

定位 2026-12-13 / R125 · DOI 10.1039/d1ra00845e

文件 `integration/objects/70/7075a97a70ffba5af881f890954f9c5f7d351047b0523f037a61efb536877acf` · 记录指纹 `31f9562fe4cfe93ceffb4cb658bcbf547b92607b50bee497211c98bd5bf2c614`

用 `python3 -B search.py --mode lexical --action trace review:R125 --json` 核对绑定来源。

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

## review:R03 · 法拉第效率的电荷收支

法拉第效率合计偏低时，原文列出逸散、跨膜或对电极消耗及均相反应。偏高时还要查采样体积高估、富集和自发产物。碱性流动体系中 CO₂ 溶解可使出口流量低于按入口估计的数值。

**适用限制**　先核对产物流量和积分电荷的时间范围、出口采样位置与相别。总和偏离 100% 只能提出排查方向，不能据此指定单一原因或强行归一。

定位 2026-12-13 / R03 · DOI 10.1038/s41467-023-36880-8

文件 `integration/objects/a1/a1becb436ac0420fbcaf981a397f0d57aa907a9ced11196ee0bdbeaf4c346b44` · 记录指纹 `75c4e1c90ee250cbd79038c0b9077776db7284820fff4f991aa5ef5ed6d366fe`

用 `python3 -B search.py --mode lexical --action trace review:R03 --json` 核对绑定来源。

## review:R04 · CO₂ 还原中如何解释 Tafel 斜率

作者用贝叶斯拟合分析 CO₂ 还原文献，发现部分 Tafel 斜率被倾向性归到少数惯用值。参数的不确定度影响机理判断。

**适用限制**　比较机理时保留拟合区间、不确定度和原数据。更换窗口检查敏感性属于复核建议。单个接近惯用值的斜率不能唯一决定基元步骤。讨论速控步骤须同时核实假设，不能把本研究的统计观察外推到任意电极。

定位 2026-12-13 / R04 · DOI 10.1038/s41467-021-20924-y

文件 `integration/objects/aa/aa1496307e926a3dc7aca30a65998223963543bdf3c6a115636227c92e67d555` · 记录指纹 `8c8b45c0aa6fde64ee906bdb9d9c26d55ae0c3622ec48abc642bc72987d937e8`

用 `python3 -B search.py --mode lexical --action trace review:R04 --json` 核对绑定来源。

## review:R05 · 覆盖度对表观动力学的影响

表面中间体的形成与消耗共同决定覆盖度。取覆盖度接近 0 或 1 的常数极限会简化 Tafel 推导，适用性取决于电位范围。作者更正补充了以 1 M 为标准浓度的约定。

**适用限制**　先核对覆盖度随电位的变化、活度无量纲化和速率常数单位。作者说明更正未改变论文结论，不能据此认定某一极限对其他体系成立。不同覆盖度窗口不一定能沿用同一极限斜率。

定位 2026-12-13 / R05 · DOI 10.1038/srep13801

文件 `integration/objects/4f/4ffbcc069f98b47abc547f7266f203f871b855c9b459c33178a9abd8181de6cd` · 记录指纹 `62e26a7f37e88723e8f214be4535bbc757a4285bdbba970316f57e77c232f57d`

用 `python3 -B search.py --mode lexical --action trace review:R05 --json` 核对绑定来源。

## review:R06 · 活性位点与 TOF 分母

并非负载催化剂的所有位点都暴露于电解液。用双电层电容估计真实面积时，需用相应比电容作分母，面积与参与反应的位点数仍是不同的量。

**适用限制**　给出 TOF 时写清分子用何种产物速率、分母如何计位点，以及比电容的材料和条件依据。缺少活性位点证据时保留估算假设。几何面积与电化学面积应分开列出。

定位 2026-12-13 / R06 · DOI 10.1002/anie.202110352

文件 `integration/objects/a4/a4ea6c42b765694068dd6eb94382a2bf519b5643f4f792cf0fa17596b5482836` · 记录指纹 `3b661c9ec54e556665734de20996aa4ebdaa9ce294da5b670d37c1f992f235bc`

用 `python3 -B search.py --mode lexical --action trace review:R06 --json` 核对绑定来源。

## review:R19 · 计算氢电极的平衡参照

在文中的标准氢电极平衡参照下，298 K、pH 0、氢气 1 bar、U = 0 V 对 SHE 时，一对质子和电子的化学势之和对应半个 H₂ 分子的自由能。

**适用限制**　区分平衡参照与独立的界面计算。使用其他电位或 pH 时先声明电势标尺和反应方向，避免折算到 RHE 后又重复引入 pH 项。

定位 2026-12-13 / R19 · DOI 10.1021/jp047349j

文件 `integration/objects/f4/f4adddada0e0d93407fb767493fdaeb3f690bf98668212b70d0372f71cd5ac29` · 记录指纹 `2898107457468d68eae1d097e3d6b5796dcce0bf110b92dcf926f29fd400a8e4`

用 `python3 -B search.py --mode lexical --action trace review:R19 --json` 核对绑定来源。

## review:R20 · 电位修正与显式电子响应

文中讨论的热力学近似对电子转移项作电位修正，可复用一次电子结构结果。文中另述以固定化学势、改变电子数处理界面的方法。

**适用限制**　若关注电位诱发的表面重构等响应，只平移自由能项不足以证明界面电子态和几何已经随电位调整。应明确模型中哪些自由度实际重新求解。

定位 2026-12-13 / R20 · DOI 10.3762/bjnano.5.79

文件 `integration/objects/0e/0ea214ce3e5bef0ea98f4f93d9c2cf190f84116cf04ea024372d039c3537956c` · 记录指纹 `59dcea75eb8edaa7d9cb4d37784ac105e106e598babff27af28a9742112f3694`

用 `python3 -B search.py --mode lexical --action trace review:R20 --json` 核对绑定来源。

## review:R21 · 电催化速率常数的比较条件

这篇综述将电极电位、溶剂、电解质与 pH 作为共同影响电催化速率常数的环境变量，并讨论理论模型和电子结构模拟的联系。

**适用限制**　跨文献比较需记录电势参照、速率定义、温度、单位与界面条件。综述列举影响因素，未提供对任意反应都适用的统一修正量。定量比较回到原始研究的速率式和数据。

定位 2026-12-13 / R21 · DOI 10.1016/j.coelec.2022.101110

文件 `integration/objects/da/dae4c488b8e612c32c9060f201c409af34f44ee3199320a2b2f67447341b757e` · 记录指纹 `f939ee70e232e0e4a8c14d03865b9bf60a65e8eab718a534e51604146f3f921a`

用 `python3 -B search.py --mode lexical --action trace review:R21 --json` 核对绑定来源。

## review:R24 · 铜电极上的对电极污染

作者在 Cu(100)、−1.0 V 对 RHE、0.1 M KHCO₃ 下比较 Pt 和玻碳阳极。XPS 未见明显污染，而使用 Pt 阳极时 LEIS 在铜表面检出 Pt。

**适用限制**　报告对电极材料、测试时长和表面检测方法。XPS 未检出不等于没有表面污染，图 5 的对照不能证明所有电解体系都有同等污染。对照结果受检测灵敏度及装置影响。

定位 2026-12-13 / R24 · DOI 10.1021/acscatal.8b01340

文件 `integration/objects/36/361ea8e6d9b91e610cc0225530a925f6f72b90681302ba32d9959167ef0b88ac` · 记录指纹 `9052ee82daba0dd610041eb54d91e551b44678140fec78ab817108a2889b3e0d`

用 `python3 -B search.py --mode lexical --action trace review:R24 --json` 核对绑定来源。

## review:R35 · 恒电势下的力与振动响应

作者在对应电子数和费米能级比较两种系综，一阶坐标导数相同。求振动响应需要进一步求导，不能从力相等推断两种系综的频率一致。

**适用限制**　迁移到其他界面先核对电位定义、覆盖度、溶剂和电解质空腔。Stark 斜率对空腔参数的敏感性需要单独测试。

定位 Abstract (part 0) · Discussion · ¶64 (part 64) · DOI 10.1038/s41524-026-02200-z

文件 `integration/objects/0b/0ba5ace945f85f244783832eb2458fe9d876d77ea023252c97c1ac3190dcab4e` · 记录指纹 `8b78c3ee88e699045165c0d9f0c72697eb32560a7a5c0ef17cc24978cf280327`

用 `python3 -B search.py --mode lexical --action trace review:R35 --json` 核对绑定来源。

## review:R61 · 含氮气体参考能的系统误差

作者针对 13 种含 N、H、O 的气相化合物检查 PBE 形成自由能误差，并讨论按骨架和键型分解误差的方法。

**适用限制**　硝酸盐还原建模需先区分气体、液相和吸附态的参考。换成其他泛函或已校正数据时要重新验证，避免重复校正。

定位 Abstract (part 0) · Conclusions · ¶39 (part 39) · DOI 10.1021/acs.iecr.2c02111

文件 `integration/objects/f0/f0bfeced4772e52aa43fb9d26464d6b631a1cc91ba9b045a6d28409931648ac2` · 记录指纹 `146967822efc143c99878f557e82cc461607e353ce7e8be89afd626d44cf7051`

用 `python3 -B search.py --mode lexical --action trace review:R61 --json` 核对绑定来源。

## review:R81 · Janus 双原子催化剂的恒电位计算改变限制电位与对应步骤

正文先给出 J-FeCo 生成甲醇及 J-CoNi 生成甲烷的限制电位 −0.33 和 −0.38 V。纳入电极电位与隐式溶剂后，分别报告 −0.38 和 −0.45 V 相对 RHE。文中给两者指认的限制步骤也随之改变。

**适用限制**　两组计算条件不同，并且两种催化剂对应的目标产物不同。热力学限制电位不能直接当作实测起始电位、法拉第效率或动力学速率控制度。差别不能仅归因于单独的溶剂项。

定位 Abstract (part 0) · Catalytic Activity and Product Distribution of CO2R · ¶11 (part 12) · Catalytic Activity and Product Distribution of CO2R · ¶14 (part 15) · DOI 10.1002/advs.202507849

文件 `integration/objects/c0/c0a8c7c45fa70d84c5ce1f35c1fe6b8ef62d02457bbd2a74062007ff3e2b4740` · 记录指纹 `49b25dec5ed570f3a37d5dc963eca78dd8ce1f48b1390efb327abd38bb1c9c76`

用 `python3 -B search.py --mode lexical --action trace review:R81 --json` 核对绑定来源。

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

## review:R102 · NiSn 尿素氧化的阶梯电位稳定性证据

图 12 的计时电流在 12 °C 测量，0.3 至 1.0 V 相对 Ag/AgCl，每 500 s 升高 0.1 V。包含两个端点时共八档。正文关于稳定的描述限于低于 0.8 V 的区间。

**适用限制**　阶梯程序中电位和经过时间一起改变。不同电位的电流差不能直接用作同一过电位下的衰减率。需要等电位的长时间复测、参比条件与电极状态记录。

定位 Catalyst stability · ¶40 (part 41) · Conclusions · ¶44 (part 45) · DOI 10.1016/j.jare.2018.12.003

文件 `integration/objects/cf/cf631ddbbf452f14d94da6f1e428b1b787fdaa75fc427221433c5528c7d663d1` · 记录指纹 `d48a6cd0efb32396431bfe1382cfb573484ce5ae17d31e126b3a4939428f219d`

用 `python3 -B search.py --mode lexical --action trace review:R102 --json` 核对绑定来源。

## review:R103 · 甲醇氧化中质量活性、比活性与铂表面积的量纲不闭合

表 3 首样品的质量活性为 398.20 mA/mgPt，商业铂黑为 158.12，约为 2.52 倍。印刷的比活性却为 0.847 和 1.410 mA/cm²Pt，大小关系反转。若两项采用同一电流、铂质量及电化学活性面积，则比活性等于质量活性除以 10 倍以 m²/gPt 计的 ECSA。按表中四行算得 0.4210、0.5752、0.3790、0.1491，与所列值均不同。

**适用限制**　此为同一归一化条件下的一致性检验。表格未证明各列使用同一电位和同一组电流。需取得原始伏安数据、铂载量、几何面积与 ECSA 算法后定位原因。保留印刷值，不认定哪一列错误。

定位 Abstract (part 0) · H2 adsorption and desorption · ¶32 (part 33) · Methanol oxidation reaction · ¶36 (part 37) · Methanol oxidation reaction · ¶37 (part 38) · DOI 10.1016/j.jare.2020.06.025

文件 `integration/objects/a1/a1d3640163e581640ed96573259e490c55bf0de4dcb895763947a7b9c2cfd825` · 记录指纹 `ffb37ec8d897f01e2be452ee56f184ff99574d2da37ef03cc80186ef91cf0dd4`

用 `python3 -B search.py --mode lexical --action trace review:R103 --json` 核对绑定来源。

## review:R104 · 气体扩散电极测量的欧姆压降和背压

这篇观点文章以三室电池与扩散层上的催化层为例，讨论高电流下的欧姆压降和气液界面稳定性。在线色谱进样产生的背压变化可能干扰界面。

**适用限制**　先核对电池结构、压差、进样时序及电位补偿。不能把信号变化全部解释成催化剂失活，也不能直接把三室电池经验套到膜电极。

定位 Body · ¶2 (part 1) · Body · ¶12 (part 11) · Body · ¶13 (part 12) · DOI 10.1021/acsenergylett.9b00137

文件 `integration/objects/76/7684e0e1a59f7c0824b00570db6c60774f4fdc731eadb8992a176024136c57a3` · 记录指纹 `deb17a92a279a5b5240f4f2baa8640a40142d967b58c9c36c74ec1923e86501f`

用 `python3 -B search.py --mode lexical --action trace review:R104 --json` 核对绑定来源。

## review:R105 · 气相参照误差如何影响含氮体系的标度关系

文中按含氮物种分组修正生成焓，报告所考察 GGA 和 meta-GGA 的平均绝对误差从 1.23 降至 0.04 eV。气相参照会影响标度关系、火山图和排序，偏移方向还与斜率有关。

**适用限制**　该数字针对文中数据与误差定义。不是吸附能的通用误差条，不能把 1.19 eV 当统一修正。需另查表面与吸附态误差、拟合及外部验证。

定位 Concluding Remarks · ¶43 (part 42) · Concluding Remarks · ¶44 (part 43) · Concluding Remarks · ¶45 (part 44) · DOI 10.1021/acscatal.1c05333

文件 `integration/objects/6d/6da6a17e55a20a45b252b84217b334cb190b9fda531659b41f60b8ce06b10669` · 记录指纹 `434675827db177c608e9dc389584c1896d1cb10414e09b281ed21f21cf2287e1`

用 `python3 -B search.py --mode lexical --action trace review:R105 --json` 核对绑定来源。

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

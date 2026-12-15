# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R03 · 法拉第效率的电荷收支

法拉第效率合计偏低时，原文列出逸散、跨膜或对电极消耗及均相反应。偏高时还要查采样体积高估、富集和自发产物。碱性流动体系中 CO₂ 溶解可使出口流量低于按入口估计的数值。

**适用限制**　先核对产物流量和积分电荷的时间范围、出口采样位置与相别。总和偏离 100% 只能提出排查方向，不能据此指定单一原因或强行归一。

定位 2026-12-13 / R03 · DOI 10.1038/s41467-023-36880-8

文件 `integration/objects/a1/a1becb436ac0420fbcaf981a397f0d57aa907a9ced11196ee0bdbeaf4c346b44` · 记录指纹 `75c4e1c90ee250cbd79038c0b9077776db7284820fff4f991aa5ef5ed6d366fe`

用 `python3 -B search.py --mode lexical --action trace review:R03 --json` 核对绑定来源。

## review:R06 · 活性位点与 TOF 分母

并非负载催化剂的所有位点都暴露于电解液。用双电层电容估计真实面积时，需用相应比电容作分母，面积与参与反应的位点数仍是不同的量。

**适用限制**　给出 TOF 时写清分子用何种产物速率、分母如何计位点，以及比电容的材料和条件依据。缺少活性位点证据时保留估算假设。几何面积与电化学面积应分开列出。

定位 2026-12-13 / R06 · DOI 10.1002/anie.202110352

文件 `integration/objects/a4/a4ea6c42b765694068dd6eb94382a2bf519b5643f4f792cf0fa17596b5482836` · 记录指纹 `3b661c9ec54e556665734de20996aa4ebdaa9ce294da5b670d37c1f992f235bc`

用 `python3 -B search.py --mode lexical --action trace review:R06 --json` 核对绑定来源。

## review:R28 · cclib 解析能量的单位

cclib 属性表将 scfenergies 定义为 SCF 后的分子电子能，单位 eV，形状为一维数组。它与名称相近的扫描能量、激发能等属性分列。

**适用限制**　读取时记录数组索引、结构步和解析版本，检查计算是否完成。不要把此字段直接当成 Hartree 数值、含热修正自由能或势垒。核对原始日志的单位，解析后避免重复换算。

定位 2026-12-13 / R28 · DOI 未登记

文件 `integration/objects/12/1260d0a07a19196ccaf1716689eca2b8a00e9f486dbd03270192108c976dd620` · 记录指纹 `a4261f0c6842eb5f3c7d43d044e177e64c7ffc3aaa0f7d48d06a0421e4751831`

用 `python3 -B search.py --mode lexical --action trace review:R28 --json` 核对绑定来源。

## review:R29 · 分块均值与误差

gmx analyze 的 -ee 按块求均值。若有 m 个块且块均值为 Bᵢ，文档给出的均值误差平方为各块均值相对均值的离差平方和除以 m(m−1)，并考察误差随块长的变化。

**适用限制**　需有多个有效块，检查块间相关、生产段长度和误差是否稳定。该误差与原始逐帧观测值的标准差含义不同。若另用文档的双指数相关模型拟合，应检查其适用性。

定位 2026-12-13 / R29 · DOI 未登记

文件 `integration/objects/64/648d35a6110412ddc819624b15d4b911a5ca0233b39b7a366cfe7f086b367b14` · 记录指纹 `525ef2f2ea69992726e9b19173394e016801e386edc616a8879f8f3f48c38a88`

用 `python3 -B search.py --mode lexical --action trace review:R29 --json` 核对绑定来源。

## review:R40 · 扩散估算方法的同条件比较

论文在给定密度和温度下将超额熵标度与 Einstein–Helfand 和 Green–Kubo 估计随时间的变化进行对比。

**适用限制**　样本方差较小并不保证新体系无偏。需要留出独立状态点，比较长时参考值与不同初态的方差。

定位 Abstract (part 0) · Results and Discussion · ¶11 (part 11) · DOI 10.1021/acs.jctc.4c00760

文件 `integration/objects/98/98002e06a1ae354be35308d6e05adad6d1acffde1c071702a23f4f97bd85ecee` · 记录指纹 `2eeec6e83f6cb843b2fb8f38aeff8d27d4af17b07c37cc0b4583d8ec6fc967e5`

用 `python3 -B search.py --mode lexical --action trace review:R40 --json` 核对绑定来源。

## review:R53 · 相互作用能的基准与子集

文中 MP2/CBS 与 CCSD(T)/CBS 之间的差异依赖复合物作用类型。局域近似与参考值的比较只覆盖子集。

**适用限制**　弱相互作用需要同时报告绝对误差和相对误差。先核对几何、基组外推和子集构成，再讨论方法迁移。

定位 Abstract (part 0) · Discussion and Conclusions · ¶57 (part 57) · DOI 10.1021/acs.jpcb.4c08356

文件 `integration/objects/2b/2b432b9f7024ce9b98f7c45db6a703ee56f7c50d9026882704dc17c02cbb415a` · 记录指纹 `00d81c290c59987350f46995ba0af759bc19af7be897388918d290579461cb75`

用 `python3 -B search.py --mode lexical --action trace review:R53 --json` 核对绑定来源。

## review:R74 · 轨道优化基准中收敛率和平均迭代数的选择偏差

按表 1 最后括号的失败数跨八组求和，HF 的 GDIIS 与 r-GDIIS 各为 164、2，B3LYP 各为 59、7。HF 过渡金属三重态中，前者失败 102 次，后者 2 次；收敛子集上的平均步数却从 34.0 增至 47.8。两项指标必须并列。

**适用限制**　均值剔除了未收敛案例。括号中的失败统计包含启动阶段并按总步数 400 判断，与收敛案例中超过 120 步的计数不同。这里未重跑基准，不能以该表断言任一实际体系都适合重置策略。

定位 Performance Assessment of the r-GDIIS Approach · ¶35 (part 35) · Performance Assessment of the r-GDIIS Approach · ¶36 (part 36) · Performance Assessment of the r-GDIIS Approach · ¶37 (part 37) · DOI 10.1021/acs.jpca.3c07647

文件 `integration/objects/33/33f25b64441137fb98e83a3e4f85aeaaf44a1e55af03f04ec808bf2d271ed9ea` · 记录指纹 `a3ecfaefaec293731d08fb850b81fb7eef67e6563b94dc9fce25f8b93390f79e`

用 `python3 -B search.py --mode lexical --action trace review:R74 --json` 核对绑定来源。

## review:R75 · 甲烷密度的 MD 与 MC 比较中有符号百分差和表值方向不一致

表 4 将 1800 个甲烷分子的两种模拟并列。表头 MathML 的分子为 MD 密度减 MC 密度后乘 100，分母为 MC 密度。按打印值复算，截断 11.4 Å 和 12.5 Å 时分别约 −0.02022% 和 −0.03164%，原列为正的 0.021 和 0.032。24 Å 时约 +0.00532%，与表中的 0.0053 一致。

**适用限制**　保留原列和有符号复算量。舍入会影响末位，不能解释前两项符号方向。是否有意按绝对值展示需核对作者约定。u 按文中 95% 置信区间解读，不能直接当成独立标准差使用。24 Å 仅是该研究的长截断参照。

定位 Methane–TraPPE · ¶62 (part 63) · Methane–TraPPE · ¶63 (part 64) · Methane–TraPPE · ¶64 (part 65) · DOI 10.1021/acs.jced.5c00010

文件 `integration/objects/99/995cb447b157e0c4b162d6fca38efa309c6db5dde47201c94b76aeb1186c397a` · 记录指纹 `952fdcdac97a01118ad2ba9e8254a5bd0f773975bdf35cd989a6b70cc4d262ab`

用 `python3 -B search.py --mode lexical --action trace review:R75 --json` 核对绑定来源。

## review:R103 · 甲醇氧化中质量活性、比活性与铂表面积的量纲不闭合

表 3 首样品的质量活性为 398.20 mA/mgPt，商业铂黑为 158.12，约为 2.52 倍。印刷的比活性却为 0.847 和 1.410 mA/cm²Pt，大小关系反转。若两项采用同一电流、铂质量及电化学活性面积，则比活性等于质量活性除以 10 倍以 m²/gPt 计的 ECSA。按表中四行算得 0.4210、0.5752、0.3790、0.1491，与所列值均不同。

**适用限制**　此为同一归一化条件下的一致性检验。表格未证明各列使用同一电位和同一组电流。需取得原始伏安数据、铂载量、几何面积与 ECSA 算法后定位原因。保留印刷值，不认定哪一列错误。

定位 Abstract (part 0) · H2 adsorption and desorption · ¶32 (part 33) · Methanol oxidation reaction · ¶36 (part 37) · Methanol oxidation reaction · ¶37 (part 38) · DOI 10.1016/j.jare.2020.06.025

文件 `integration/objects/a1/a1d3640163e581640ed96573259e490c55bf0de4dcb895763947a7b9c2cfd825` · 记录指纹 `ffb37ec8d897f01e2be452ee56f184ff99574d2da37ef03cc80186ef91cf0dd4`

用 `python3 -B search.py --mode lexical --action trace review:R103 --json` 核对绑定来源。

## review:R107 · 分布外分子属性预测的三次运行及不确定度

XML 原分类是 case-report。方法段描述三个随机种子的独立训练，每次以验证集选模型，再用测试集计算 ROC-AUC，报告均值和标准差。表 4 三列中 CSRL 均值分别为 75.58、71.32 和 69.39，最大与最小相差 6.19 个表内分值单位。

**适用限制**　三次训练的标准差不是测试样本置信区间。跨划分结果不能等同于配对独立重复，不能仅凭均值差宣称显著或推广到其他体系。仅核查评价协议与表内算术，未重训模型。

定位 Experimental setup · ¶76 (part 76) · Performance comparison · ¶81 (part 81) · DOI 10.1093/bib/bbaf147

文件 `integration/objects/46/46bc2bdba6ca9be215a990569da8c1a54b3d564bc7c08bf52f51e3eb7fa1ec1c` · 记录指纹 `1005e8e1706071f7bb5aab07ca659aac174006e37361d8134c92e29e22407131`

用 `python3 -B search.py --mode lexical --action trace review:R107 --json` 核对绑定来源。

## review:R114 · 硅压缩轨迹的体积、瞬时温压与采样窗口

252 帧各含 10000 个硅原子，首末帧分别约 20.60366 和 11.98151 Å³/原子。后续发布的 LAMMPS 日志采用 metal 单位制，压力量纲是 bar。255 行中三对交界步重复，合并后按顺序逐帧核对晶胞体积。第 150000 步瞬时压力 9.9823158 GPa，窗口平均 9.9641354 GPa。末步瞬时为 19.848996 GPa，窗口平均 19.980312 GPa。首步平均栏未形成有效窗口。

**适用限制**　轨迹无独立步号，6 帧单按体积有多个候选。保留对齐依据与歧义。日志用 MLIP，文件名指向 MTP，具体权重未核实。GAP-18 用于参考晶体优化，随机结构集合另计。未重跑动力学或复算 SOAP，不能从体积独自判别相变。

定位 2026-12-13 / R114 · DOI 未登记

文件 `integration/objects/d2/d2f0b373eeb5807e28faddd53900037f9ccb023ee8806469b4311fe4f225acaa` · 记录指纹 `abd269b113cf19185f677c843a21c73193a3a849fbd403b14cb35be9f7d30095`

用 `python3 -B search.py --mode lexical --action trace review:R114 --json` 核对绑定来源。

## review:R119 · NHPI 法拉第效率争议 · 从 GC-MS 与两条电解曲线复算

NHPI 单独电解，S4 四次 GC-MS 分析平均 255.575 µg/mL，按 24 mL 得 3.523 × 10⁻⁵ mol。图 S41 的电荷曲线估读约 6.79 C，电流图积分约 6.77 C。用前者复算 FE 约 100%，固定电荷下样本标准差约 28 个百分点，较支持原表 4 的 (100 ± 28)%。更正表 4 印作 (10 ± 28)%，若采用 S4 的产物量则需约 67.98 C。两版 S2 列出的 4.23 × 10⁻⁵ mol 配合同图反而给出约 120%。

**适用限制**　原件按单独 NHPI 的 0.83 V 和 4.91 h 配对。两图来自同一次电解，四次测量是分析重复。S4 的 NHPI 校正比均无法通过简单峰面积相除重现，联用条件下标定图交叉引用亦待核。图像估读、舍入和条件计算不能替代原始电荷或测量不确定度。保留冲突，勿用该效率作定量选择性结论。

定位 2026-12-13 / R119 · DOI 未登记

文件 `integration/objects/e0/e05e9091731bc770b4a86a3fcf98bb924270c471e6add72131200df2272a447f` · 记录指纹 `c293c48ffa5c6170474dfe31ec38cef25371573009163a8a99d49b616a53785c`

用 `python3 -B search.py --mode lexical --action trace review:R119 --json` 核对绑定来源。

## review:R124 · SCF 初猜 · 从逐分子投影核对非单重态的分组及统计差异

16 张逐分子表与 XYZ 按名称和重数配对。8 组各列 222 个中性单重态和 37 个中性非单重态，支持主表标题和方法段。按初猜方法名对齐表 1 与 S5、S6、S13、S14，复算 72 项 HF 投影统计。S6 有 5 项、S14 有 3 项绝对差超过 0.001，均在非单重态列。S6 的 HUCKEL 表 1 最小值 0.868，按补表为 0.901。S14 的 CHA-X 表 1 最小值 0.920，按补表为 0.898。

**适用限制**　结果段仍写 39，未据此修改分母。两种 PDF 解析方式对同一附件交叉核对，不能视为独立实验。两侧显示精度各允许 0.0005 舍入。补表使用同一列名复算，不能据相近数值自行交换标签。请核对未舍入数据和方法列映射。

定位 2026-12-13 / R124 · DOI 未登记

文件 `integration/objects/bc/bcb7396f4c203e2803be455ab6b090d9f9d78eff8fff1511ac6e3154b9c25144` · 记录指纹 `83745f8050ae357b0aa7ab6b4f77e301ccabe85a833211cbf8189b9359c49591`

用 `python3 -B search.py --mode lexical --action trace review:R124 --json` 核对绑定来源。

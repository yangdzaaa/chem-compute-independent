# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R12 · ORCA 频率与驻点分类

ORCA 频率手册将显著负频率作为几何未落在能量极小点的迹象。数值频率还受 SCF 收敛、几何优化精度和差分步长影响。

**适用限制**　检查相应振动方向并复查很小的负频率。即使只见一个显著虚频，也须另验它是否连接目标反应物和产物。仅有 Hessian 文件不能证明优化成功。

定位 2026-12-13 / R12 · DOI 未登记

文件 `integration/objects/77/77d95340ef071e350e0f0ce5f55770ed9d46d00c18cea73da2446dc6590ac62d` · 记录指纹 `bc5a4696c803c88ff21bc7f9975021f91feec021c4de3f0d43a218e48c914576`

用 `python3 -B search.py --mode lexical --action trace review:R12 --json` 核对绑定来源。

## review:R13 · 从垂直激发到吸收谱

ORCA 示例给出离散垂直跃迁与光谱强度，再用高斯展宽形成连续谱。示例在 2 至 6 eV 间生成 400 个点，展宽参数为 0.5 eV。

**适用限制**　保留原始跃迁、强度定义、展宽约定及横轴单位。该示例的参数不能直接当成实验线宽或其他分子的推荐值。振子强度缺失时应注明未知，轨道能级差不能替代该计算的光学跃迁。

定位 2026-12-13 / R13 · DOI 未登记

文件 `integration/objects/5d/5d7896cd4c44cdfe44d9e7f6e42971f4f26de327c04e1b0717cb6f064f4f4ad0` · 记录指纹 `3b4ee43c6cee182fde2f5305dfbec33646f28f59f9259548e15d21b1ddfe1a5b`

用 `python3 -B search.py --mode lexical --action trace review:R13 --json` 核对绑定来源。

## review:R34 · 由屏蔽常数计算化学位移

ORCA 的丙酸 ¹³C 示例以 TMS 为参照。用无量纲屏蔽常数计算 δ = (σref − σcalc)/(1 − σref)，屏蔽较小时可用差值近似。文档提醒大屏蔽时不能忽略分母。

**适用限制**　确认参考物、核种、溶剂和计算层级。若屏蔽以 ppm 给出，代入精确式前应统一尺度，再把结果换回 ppm。

定位 2026-12-13 / R34 · DOI 未登记

文件 `integration/objects/85/8574732bfbec218ae19c73674982622f628b5218d4e3326bdcbc268ee1b97492` · 记录指纹 `a67a67a62634e1d02fcf4b91cc58eed2c5bc5b77f1b5079c4600781da79872ff`

用 `python3 -B search.py --mode lexical --action trace review:R34 --json` 核对绑定来源。

## review:R42 · 局域耦合簇分层近似的异常值

文章用 BH9 的闭壳层反应检查按轨道对筛选的多层 DLPNO 近似。作者回看异常个例后指出原先方法也会出现类似问题。

**适用限制**　检查轨道对分类、三重激发处理和异常反应子集。平均误差不足以判断开壳层或金属界面的可靠性。

定位 Conclusion · ¶51 (part 52) · Conclusion · ¶52 (part 53) · DOI 10.1002/cphc.202500246

文件 `integration/objects/03/034286ecac9138c9d54b2d9aec1269d86baea0d1bc8cc21b37d05aa2ef4bd77b` · 记录指纹 `07b3548d0efa05750e97c23cbb9f49362999d52e919c3415bcda11a3713cd9e2`

用 `python3 -B search.py --mode lexical --action trace review:R42 --json` 核对绑定来源。

## review:R43 · 高阶关联能修正的收敛比较

作者在 W4-17 和子集上比较 CCSD(T) 以上的修正，发现 Λ 形式随替换阶数提高表现出更平滑的收敛。

**适用限制**　这是指定热化学基准下的方法比较。更换参考波函数或显著多参考体系时需另做检验。

定位 Abstract (part 0) · Conclusions · ¶79 (part 79) · DOI 10.1021/acs.jpca.3c08158

文件 `integration/objects/fb/fbebfd7bed74b4149b6ffd1749b37d52fc5030a6d30753ba9a2639b2f3efd334` · 记录指纹 `3fe3b250843a3bfe44c17d60d605027db57c2c69156e54779730a99a2132c636`

用 `python3 -B search.py --mode lexical --action trace review:R43 --json` 核对绑定来源。

## review:R44 · LiRb 多电子态势能曲线的复现条件

工作计算 LiRb 的 22 个电子态，在 Fock 空间多参考框架中采用全电子关联处理，并使用含自建模块的软件版本。

**适用限制**　只给出软件包名字无法复现。还需模型空间、态追踪、基组、相对论处理和自建模块信息。

定位 Abstract (part 0) · 2. Results and Discussion · ¶12 (part 12) · DOI 10.3390/molecules28227645

文件 `integration/objects/fd/fd7267716e7cfab79a853b75815391f260306664db4c4b98c4b5015e213d3635` · 记录指纹 `104c9e63238a0f06dfe624842a0a3bff1420132b071a113f52df4398b3553827`

用 `python3 -B search.py --mode lexical --action trace review:R44 --json` 核对绑定来源。

## review:R45 · NEO-DFT 的参数结论适用范围

作者以 72 个有机小分子的质子亲和能考察 NEO-DFT，比较不同泛函与基组选择的影响。

**适用限制**　这一排序限于对应性质和基准集合。质子转移势垒、溶液酸度和电化学界面还需要相应的验证集。

定位 Abstract (part 0) · Conclusion · ¶34 (part 34) · DOI 10.1002/jcc.70082

文件 `integration/objects/d3/d37f9e384c0cf9cda085049badee2cea30a2384ed9812d10924af6159acc068a` · 记录指纹 `ef232ead3c50e3dbff98a10a6878f1ab95e0600cf39f77926022a596e6f708e8`

用 `python3 -B search.py --mode lexical --action trace review:R45 --json` 核对绑定来源。

## review:R46 · Cu(I) 激发态几何的环境效应

论文比较孤立与 QM/MM 模型的几何弛豫及荧光能，讨论环境刚性对几何展平和蓝移的影响。

**适用限制**　同时改变泛函和环境会混合两种效应。应分组固定方法或环境检查，另核对激发态排序。

定位 Abstract (part 0) · Conclusions · ¶42 (part 43) · DOI 10.1021/acs.inorgchem.5c00761

文件 `integration/objects/ec/ec3ff211bb4cf2643030895b9a90a5fcba0f2412918a545e9fa132ed764d45ce` · 记录指纹 `09fd7798804b897d51ac87f711262e7d4a6f3befe9f66048fe50ff2f7b109eb1`

用 `python3 -B search.py --mode lexical --action trace review:R46 --json` 核对绑定来源。

## review:R47 · 核磁屏蔽张量的评价指标

论文分开比较各向同性与各向异性误差、张量方向及形状。方向再现较好不能直接推出形状也准确。

**适用限制**　按原子类型、分子与性质拆分误差。用于化学位移前需单独校准参照。

定位 Concluding Remarks · ¶50 (part 50) · Concluding Remarks · ¶51 (part 51) · DOI 10.1021/acs.jctc.4c01407

文件 `integration/objects/1d/1d52910dbd5db40490b966d46002daae753f9d243009d0a8ba588281ba388dad` · 记录指纹 `c91265fe361777b33fd6c50d4753a51eeb58f2c2bcff20d1e1427c6668247e36`

用 `python3 -B search.py --mode lexical --action trace review:R47 --json` 核对绑定来源。

## review:R48 · 芯层激发的双杂化方法比较

文章在芯价分离近似下推导 CIS(D) 相关处理，并在芯层激发任务比较不同近似的误差。

**适用限制**　核查激发边、参考方法、基组和能量校准。不能直接迁移为价层激发的泛函推荐。

定位 Abstract (part 0) · Conclusions · ¶64 (part 64) · DOI 10.1021/acs.jctc.2c01222

文件 `integration/objects/99/99c13f624ed83ab5f9c1125e1c89f589959b173db23eaee2e30297bae220c215` · 记录指纹 `fa64c609df95e57a1f17a7163baf355fe89fb4b55b315fcf78e035c2c8ee7657`

用 `python3 -B search.py --mode lexical --action trace review:R48 --json` 核对绑定来源。

## review:R56 · 开壳层过渡金属的态能与磁性质验证

论文在包含不同氧化态六水合铁配合物的测试集上比较 CC2 与嵌入式 EOM-CCSD 对开壳层体系的表现。

**适用限制**　电子态排序、自旋轨道耦合和磁性质需要分别验证。要核对自旋态、多组态特征及环境划分，不能把其中一种性质的精度泛化。

定位 Abstract (part 0) · Conclusions · ¶36 (part 36) · DOI 10.1039/d4cp01129e

文件 `integration/objects/0b/0b9d1a3cac2b922e4d06a3ac7d32185a2fbdfe53008111b022694e06776276ee` · 记录指纹 `5cb32770761394b6db0a796680edc2701cf444df5e4c6869da1f4057ed517a61`

用 `python3 -B search.py --mode lexical --action trace review:R56 --json` 核对绑定来源。

## review:R62 · 硫族键模型的泛函基准范围

作者以含硫或硒及卤素的模型复合物为对象，构建分层波函数参照，报告不同泛函在该组相互作用能上的误差。

**适用限制**　需保留基组、相对论处理、模型组成和误差单位。该集合的泛函排名不能直接作为表面吸附精度的排序。

定位 Abstract (part 0) · CONCLUSIONS · ¶36 (part 36) · DOI 10.1002/jcc.26489

文件 `integration/objects/66/6670289ca46af46ef4565332eebc2ec7159da85899a5386171e98b5341151400` · 记录指纹 `4f91c3daa14a6d09af815761fc4b2ec928ada41143494ec8929b1851f30c09fe`

用 `python3 -B search.py --mode lexical --action trace review:R62 --json` 核对绑定来源。

## review:R63 · 镍钯模型催化剂的键活化基准

工作对四类模型催化剂的代表性键活化反应评测了 23 个泛函和波函数方法，并讨论双杂化中的交换与微扰相关贡献。

**适用限制**　应将反应能和势垒、金属种类和配位环境拆开比较。孤立模型的误差不能直接用于金属晶面和恒电势条件。

定位 Abstract (part 0) · Conclusions · ¶59 (part 59) · DOI 10.1002/open.201300012

文件 `integration/objects/00/0014102a6ea14c1b79d9ca4415e66e3ca25acd2eb9c05e8fe8784af8ee61c228` · 记录指纹 `76295dd3fac9b2dc66a9f635420092ea7720e2c3f704760465dda9a7af075584`

用 `python3 -B search.py --mode lexical --action trace review:R63 --json` 核对绑定来源。

## review:R74 · 轨道优化基准中收敛率和平均迭代数的选择偏差

按表 1 最后括号的失败数跨八组求和，HF 的 GDIIS 与 r-GDIIS 各为 164、2，B3LYP 各为 59、7。HF 过渡金属三重态中，前者失败 102 次，后者 2 次；收敛子集上的平均步数却从 34.0 增至 47.8。两项指标必须并列。

**适用限制**　均值剔除了未收敛案例。括号中的失败统计包含启动阶段并按总步数 400 判断，与收敛案例中超过 120 步的计数不同。这里未重跑基准，不能以该表断言任一实际体系都适合重置策略。

定位 Performance Assessment of the r-GDIIS Approach · ¶35 (part 35) · Performance Assessment of the r-GDIIS Approach · ¶36 (part 36) · Performance Assessment of the r-GDIIS Approach · ¶37 (part 37) · DOI 10.1021/acs.jpca.3c07647

文件 `integration/objects/33/33f25b64441137fb98e83a3e4f85aeaaf44a1e55af03f04ec808bf2d271ed9ea` · 记录指纹 `a3ecfaefaec293731d08fb850b81fb7eef67e6563b94dc9fce25f8b93390f79e`

用 `python3 -B search.py --mode lexical --action trace review:R74 --json` 核对绑定来源。

## review:R121 · SCF 初猜 · 区分占据空间投影、最差表现与收敛速度

表 1 的 HF/aug-pcseg-2 中性单重态列按投影覆盖率 f 比较。SAP 的 CHA-X 均值 0.976，比扩展 Hückel 的 0.970 高 0.006，最小值 0.892 却低于 0.910。均值优势不能保证每个体系都占优。f 衡量与已收敛解的投影关系，未直接统计收敛步数。

**适用限制**　方法段给 259 个中性分子，222 个单重态与 37 个非单重态相加吻合。表题也写 37，结果段写 39。保留分母冲突，在核对逐分子清单前不汇总非单重态统计。对带电体系和具体程序的运行时间需要另行验证。

定位 2026-12-13 / R121 · DOI 10.1021/acs.jctc.8b01089

文件 `integration/objects/41/41460970c718552db7b0981a06a525a94774cfcbe565e27155b9cb6ff9b3c427` · 记录指纹 `1abb67d4614b7a34e566ca304301007a27d7e05b05c37dfa6cd66ce2f433d04d`

用 `python3 -B search.py --mode lexical --action trace review:R121 --json` 核对绑定来源。

## review:R122 · 电荷转移垂直激发能 · 相对 CCSDT 的误差和参照切换

冻结芯电子、cc-pVDZ 基组。表 5 有 CCSDT 参照的 7 个电荷转移态，CC3 减 CCSDT 的 7 个带符号差值均为负，按表中精度复算均值 −0.107 eV，样本标准差约 0.06 eV。去掉 CT5 的 −0.21 eV 后均值约 −0.09 eV，与脚注相符。

**适用限制**　全套含 41 个局域态和 14 个电荷转移态。后者只有 7 个具备 CCSDT 值，扩展比较使用 CCSDT-3。不能将两类参照混合统计或把均值当绝对误差。这里只核对同基组的方法差异，不能直接充当实验偏差或基组极限。

定位 2026-12-13 / R122 · DOI 10.1021/acs.jctc.0c00154

文件 `integration/objects/7f/7fc7ff540cdab8e5148cdcc50388d0762e7beaac3e50f5c2c84c6111d132713f` · 记录指纹 `92e8d04523affea2b78a0338496a6458bd76894922f926236ffbbece83ff76ef`

用 `python3 -B search.py --mode lexical --action trace review:R122 --json` 核对绑定来源。

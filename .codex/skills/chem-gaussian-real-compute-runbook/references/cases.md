# 快照 73 既有 AI 审阅笔记，待人工确认

## review:R12 · ORCA 频率与驻点分类

ORCA 频率手册将显著负频率作为几何未落在能量极小点的迹象。数值频率还受 SCF 收敛、几何优化精度和差分步长影响。

**适用限制**　检查相应振动方向并复查很小的负频率。即使只见一个显著虚频，也须另验它是否连接目标反应物和产物。仅有 Hessian 文件不能证明优化成功。

定位 2026-12-13 / R12 · DOI 未登记

文件 `integration/objects/77/77d95340ef071e350e0f0ce5f55770ed9d46d00c18cea73da2446dc6590ac62d` · 记录指纹 `bc5a4696c803c88ff21bc7f9975021f91feec021c4de3f0d43a218e48c914576`

用 `python3 -B search.py --mode lexical --action trace review:R12 --json` 核对绑定来源。

## review:R14 · 分子热化学的标准态

GoodVibes 示例在 298 K 将气相 1 atm 标准态换为溶液 1 mol/L 标准态，每个物种的 Gibbs 能增加约 1.89 kcal/mol。文档还另举了改变温度和浓度的例子。

**适用限制**　反应校正需按计量数及各物种的实际标准态合并。检查溶剂化和后处理步骤是否已经换算，避免重复加入或把 298 K 的值照搬到其他温度。

定位 2026-12-13 / R14 · DOI 未登记

文件 `integration/objects/67/676f43a57503c770e3227d6fd6c99e5b2cf7b23ca936d3433d2a71eccd2838e4` · 记录指纹 `7b9929892c7154d2ebc1de27c7a1f540676eed3dfc196f0b3462cb904a382d2a`

用 `python3 -B search.py --mode lexical --action trace review:R14 --json` 核对绑定来源。

## review:R28 · cclib 解析能量的单位

cclib 属性表将 scfenergies 定义为 SCF 后的分子电子能，单位 eV，形状为一维数组。它与名称相近的扫描能量、激发能等属性分列。

**适用限制**　读取时记录数组索引、结构步和解析版本，检查计算是否完成。不要把此字段直接当成 Hartree 数值、含热修正自由能或势垒。核对原始日志的单位，解析后避免重复换算。

定位 2026-12-13 / R28 · DOI 未登记

文件 `integration/objects/12/1260d0a07a19196ccaf1716689eca2b8a00e9f486dbd03270192108c976dd620` · 记录指纹 `a4261f0c6842eb5f3c7d43d044e177e64c7ffc3aaa0f7d48d06a0421e4751831`

用 `python3 -B search.py --mode lexical --action trace review:R28 --json` 核对绑定来源。

## review:R31 · 构象嵌入的随机性

RDKit 的 EmbedMolecule 文档把 randomSeed 作为用于重复生成坐标的随机种子。该重载的默认值 −1 表示不指定种子。

**适用限制**　记录输入立体化学、嵌入算法、其他参数和软件版本。重复得到同一组坐标不能证明找到全局最低能构象。

定位 2026-12-13 / R31 · DOI 未登记

文件 `integration/objects/08/08b6d6ba46c6a7c67709f006c64778bfcb3200b6399344b543c01a51900b9a6a` · 记录指纹 `6e3cb92564007d8c192d1231dc9cec538358a2140cb7bedc170bf04a6ecccd3c`

用 `python3 -B search.py --mode lexical --action trace review:R31 --json` 核对绑定来源。

## review:R49 · 自动化分子工作流的成功率解释

论文比较结构化工具调用与任务分解在给定基准上的完成情况。任务分解会改变模型在这些基准上的表现。

**适用限制**　需区分流程成功、数值一致和科学解释。原文基准上的高分不代表本机新任务或其他工具版本已验证。

定位 Abstract (part 0) · Conclusions · ¶35 (part 36) · DOI 10.1038/s42004-025-01776-9

文件 `integration/objects/98/984dc58e7dcbd56fd800f47659824073b97348a9269f4d9f27dd17a9e8fbdd47` · 记录指纹 `60a45ae4c10afdc770bc2b8b5f9640265950e91fc952784587e8cda71fd6a973`

用 `python3 -B search.py --mode lexical --action trace review:R49 --json` 核对绑定来源。

## review:R52 · 分子簇结合自由能的误差拆分

作者比较谐振与准谐热校正，并在 11 个氢键体系中同时考虑缩放、多构象熵和单点修正后得到其报告的误差。

**适用限制**　复核需逐项移除修正、保持参照态一致，确认构象简并度。联合修正误差不能归于任一单项。

定位 Abstract (part 0) · Conclusions · ¶67 (part 67) · DOI 10.1021/acsomega.6c00573

文件 `integration/objects/08/08796b4e50875c13a3e13437afb033d0e6ae4e1b8d1820c53a4cf64b2e1f0095` · 记录指纹 `f4821a5f31af63882cf6e15e453a437f1a8488cc0786682836036d356b558217`

用 `python3 -B search.py --mode lexical --action trace review:R52 --json` 核对绑定来源。

## review:R69 · Q-Chem 过渡态优化处置后仍达到几何循环上限

同目录的原始和改写输入显示 SCF 算法从 diis 改为 diis_gdm，几何循环上限仍为 200。custodian 两次记录 out_of_opt_cycles，第二次未给动作。输出在第 200 个几何循环后出现致命错误。测试定义预期该任务失败。

**适用限制**　同一归档没有独立成功复跑。电子算法变化不能证明几何优化成功，不能据此认定过渡态。只核查了测试定义，没有执行第三方测试。

定位 tests/test_data/qchem/failed_qchem_task_dir/outputs/mol.qout.gz @ 6049013 (part 0) · DOI 未登记

文件 `integration/objects/cb/cb7de3ccfb388e56f0b081453593c5cd7f63a8b9a7ae2344f5cca7f025837474` · 记录指纹 `c3b2323a20f35f749c59cbac44ef5b7061f7713c006835a5bfbc0730bd9dbd97`

用 `python3 -B search.py --mode lexical --action trace review:R69 --json` 核对绑定来源。

## review:R121 · SCF 初猜 · 区分占据空间投影、最差表现与收敛速度

表 1 的 HF/aug-pcseg-2 中性单重态列按投影覆盖率 f 比较。SAP 的 CHA-X 均值 0.976，比扩展 Hückel 的 0.970 高 0.006，最小值 0.892 却低于 0.910。均值优势不能保证每个体系都占优。f 衡量与已收敛解的投影关系，未直接统计收敛步数。

**适用限制**　方法段给 259 个中性分子，222 个单重态与 37 个非单重态相加吻合。表题也写 37，结果段写 39。保留分母冲突，在核对逐分子清单前不汇总非单重态统计。对带电体系和具体程序的运行时间需要另行验证。

定位 2026-12-13 / R121 · DOI 10.1021/acs.jctc.8b01089

文件 `integration/objects/41/41460970c718552db7b0981a06a525a94774cfcbe565e27155b9cb6ff9b3c427` · 记录指纹 `1abb67d4614b7a34e566ca304301007a27d7e05b05c37dfa6cd66ce2f433d04d`

用 `python3 -B search.py --mode lexical --action trace review:R121 --json` 核对绑定来源。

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

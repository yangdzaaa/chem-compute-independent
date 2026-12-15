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

## review:R27 · 轨道投影图的含义

PyProcar 的说明将 PROCAR 解释为 Kohn–Sham 态向原子轨道的投影，按 k 点、能带和原子组织。图中权重取决于所选自旋、原子和轨道。

**适用限制**　报告投影口径和归一化，检查能带索引及参考能级。投影权重本身不能直接用作净电荷转移量。判断氧化态和成键强弱还需要与目标物理量相关的独立依据。

定位 2026-12-13 / R27 · DOI 未登记

文件 `integration/objects/59/5934b30f258084ca7065fea979f84ee5593db6e39e5ddb59b4adf90236fa0375` · 记录指纹 `00c5baf9020ade8667205315feb6d979a5fa15d507ba255970ca29093668b2f8`

用 `python3 -B search.py --mode lexical --action trace review:R27 --json` 核对绑定来源。

## review:R70 · Si HSE 静态与两条能带路径均不足以证明弛豫

三个作业共用逐字节一致的 POSCAR。静态、均匀路径和线性路径的 NSW 依次为 1、0、0。三个输出各有一次电子停止标记，无离子收敛标记。线性路径两个原子共六个力分量为 NaN，其余作业打印为零。

**适用限制**　该测试从给定结构建立能带流程，未提供独立的弛豫轨迹。非有限数及打印零均不得用作结构收敛证据。

定位 tests/test_data/vasp/Si_hse_band_structure/hse_band_structure_line/outputs/OUTCAR.gz (part 0) · DOI 未登记

文件 `integration/objects/b8/b83f5578527756f056082447750875bb17fbb37b8b5125ba5acec356a9ae30d6` · 记录指纹 `c63d192c9bfb40a93b6dfd57503fa577ceef6b75372d3f62511b7d2fbf383a79`

用 `python3 -B search.py --mode lexical --action trace review:R70 --json` 核对绑定来源。

## review:R73 · Atomate2 的错误处理、作业记录与更正范围

VASP 章节分别说明输入集、输出解析与任务运行监控。custodian 记录错误处理动作，不能据此推断最终输出已收敛。出版商更正仅把作者名改为 Aakash A. Naik，未在该更正中改写算法说明。

**适用限制**　文献概述不能替代所装版本和具体任务的实际输出。库中 Q-Chem 过渡态优化案例是独立反例，归档中的历史处置没有带来成功终止；该示例不用于评价 VASP 模块成功率。

定位 Atomate2 design philosophy and overview · ¶11 (part 11) · Atomate2 design philosophy and overview · ¶14 (part 14) · VASP · ¶34 (part 34) · DOI 10.1039/d5dd00019j

文件 `integration/objects/e8/e8a5760a4a957c795f918edeb2df9bcb10b977c8c6651e3614eccc9fb31da12e` · 记录指纹 `68f9b18376fa7d9f8f881c1957c70e48ff575ac8e0488d2c357e3795d3062dcd`

用 `python3 -B search.py --mode lexical --action trace review:R73 --json` 核对绑定来源。

## review:R117 · Ni(111) 的 R1 坐标与固定层版本 · 总能缺口

接收稿第 14 页列出的作者仓库有两版压缩包。两份 CONTCAR_CO2 与补充材料 R1 的晶胞、原子次序和坐标相同。2020 年版固定底部 18 个 Ni，与补表一致。2019 年版固定全部 36 个 Ni，第 19 至 36 号原子的选择性动力学标记有差异。旧版唯一检出 TOTEN 的文件为 Ni36OH2，没有碳。

**适用限制**　不能凭文件名推断输出类型，也不能从 CONTCAR 断定实际优化过程或从固定标记反推作业历史。两版均缺少同级别 CO₂ 吸附态、洁净表面与气相 CO₂ 三总能。电子吸附能仍只引用论文。四组 kMC 输入在两版间完全相同，只计一套来源。

定位 2026-12-13 / R117 · DOI 未登记

文件 `integration/objects/56/5676c33fd4f07ca4c9fd4a22c1f3b11b1f154c71d76f4fd0cfe510670662ace0` · 记录指纹 `0c508f835012ee670cbbbf97bfeaf2d51c26dac52f6c22a892651bdfd174753e`

用 `python3 -B search.py --mode lexical --action trace review:R117 --json` 核对绑定来源。

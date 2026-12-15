# 公式复算与带隙、溶解度实例

先冻结原训练请求、单位、特征顺序和报告 SHA-256。用 `ml_formula_predict` 读回报告，输入新表的 SHA-256。样本 ID 必须唯一，原来用结构生成的列仍需提供原始 SMILES 或化学式。不要手填同名描述符。缺少特征时先核查输入映射，库版本改变时先恢复原版本或单独评估迁移差异。预测表保留每条记录超出训练范围的列名。所有输入均落在各自范围内，也可能组成训练中从未出现过的联合状态。

在项目的 [Matbench 实验带隙](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json) 划分中，按元素组合分组。SISSO 使用 12 个组成描述符生成 90 个一次和二次候选，每次筛选 6 列，五折选中两项。近似式为 E_g / eV = −0.527195 + 0.0445599 n ΔI + 0.00621461 G²。n 为元素种数，ΔI 为各元素第一电离能极差的 eV 数值，G 为原子分数加权族号。留出的 740 个元素组合共 921 个样本，MAE 为 0.90460 eV。此式没有带隙非负约束。遇到负值要报告原预测并核对适用域。

[ESOL 水溶解度](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv) 按 Murcko 骨架分组。317 条留出记录共用一个空骨架组。三项公式的 MAE 为 0.75502 log10(mol/L)，涉及 MolLogP、MolLogP 与 TPSA 乘积和 Bertz 复杂度。即使这 317 条都能重放，也只能确认数值一致，无法估计跨多个新骨架的误差分布。

完整特征顺序、公式设置与对照见 `repo:docs/grouped-regression.md`。这两次使用既有数据划分。确认科学适用性还需未参与研究设计的新来源，并检查物理条件和实验单位。

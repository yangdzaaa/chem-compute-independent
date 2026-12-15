# ESOL 与实验带隙的搜索预算对照

两组数据沿用项目已有划分，留出 GroupKFold(5) 的第一折，在其余来源组内再做五折。固定原始输入、描述符顺序、算法和评价指标。先冻结按有限次搜索选出的结果，再独立遍历整个候选集，只比较训练部分的折平均 MAE，不替换已选模型。

[ESOL](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv) 按 Murcko 骨架分组，无环分子归为同一组。811 行训练、268 个来源组，每折从 12 个 RDKit 特征中筛选 8 个。梯度提升树深度 3、最小叶样本数 3、种子 981。树数从 16 到 128 每次增加 16，学习率取 0.03、0.06、0.1、0.2。按桌面默认列序评估 8/32 组，选择 112 棵和 0.1，验证 MAE 为 0.673531。遍历最低值为 0.672287，差约 0.001244 log10(mol/L)。全部 317 行留出样本均来自唯一的无环组，不能用来代表对多种新骨架的泛化。

[Matbench expt_gap](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json) 按化学体系分组，3683 行训练、2965 个来源组。用 12 项组成描述符和 Ridge。在 13 个 α 中评估 7 个，选择 0.001，验证 MAE 为 0.929027 eV，与遍历最低值在数值精度内相同。选中候选位于下界，无法说明其他范围也没有更好参数。

两组实测说明应同时报告实际评估数、候选数和搜索产生的误差差距。折得分按等权汇总，同一来源组内的多个样本并不相互独立。短预算下可能错过更好组合。完整列序与重放口径参见 `repo:docs/grouped-regression.md`。

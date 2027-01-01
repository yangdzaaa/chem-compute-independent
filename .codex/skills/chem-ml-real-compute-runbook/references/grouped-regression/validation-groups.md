# 来源组隔离与模型选择

先定义部署问题。预测新批次、新骨架、新元素组合和预测同一条轨迹的下一帧需要不同划分。把同一母体的重复测量、同轨迹的相关帧或来自相同批次的衍生记录放在同组。多个关系同时存在时，用这些关系的连通分量构组。时间外推还需按时间保留未来批次，普通 GroupKFold 不保证先后顺序。

固定外部 test 组，再在 train 内运行 GroupKFold。每个训练折单独估计绝对 Pearson 相关、筛选列并标准化。对候选参数计算各折 MAE 的算术均值，以最小均值选择，用整个 train 重拟合。对照为训练标签中位数。MAE = Σ|ŷ−y|/n，RMSE = √[Σ(ŷ−y)²/n]，与标签同单位。折大小不等时，各折 MAE 的均值与逐样本汇总的 MAE 可能不同。

遇到训练组不足，先核对来源是否被误合并，再减少折数或补充独立来源。禁止把大组拆分后散到多个折来改善指标。检查样本数和组数。留出组很少时，逐样本误差不能证明跨组稳定性。若根据测试误差、置换重要性或解释选择了新参数，需要重新设计独立的最终留出集。

对固定测试集，先看 `test_neighbor_review` 的最近训练/测试样本对，回查原始结构和母体。逐条距离见 `calibration.tests`（若校准组不足则为 `test_predictions`）的 `nearest_train_distance`：仅按最终训练集入选列及训练极差缩放，常量列分母取 1；`nearest_train_similarity` 为 1/(1+距离)，同距时 `nearest_train_sample_id` 给一个代表。它与按训练标准差缩放的 1NN 基线 `nearest_sample_id` 不一定相同。描述符相近不能证明结构相同，远也不能证明独立。若核实同源，请恢复共享母体或旋转组并重新划分；不按距离自动删样或改写组别。用 `compare_baselines=true` 查 `test_group_validation` 的组等权误差和中位数、Ridge、1NN 对照。

方法依据见 [scikit-learn GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)。适用于 Chem Compute 分组回归 v1。

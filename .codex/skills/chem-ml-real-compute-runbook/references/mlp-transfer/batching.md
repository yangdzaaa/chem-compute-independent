# 周期图的三体索引与批量预测核对

在两体图中，边连接中心原子 i 和邻居 j。角度描述符还要知道共用同一中心的两条边 ij 和 ik。把第 b 个晶胞并入批次时，它的原子编号要加上前面各图的原子总数，边对编号则要加上前面各图的边总数。两种偏移量通常不同。

MatterSim 1.2.5 的 M3GNetData 为 three_body_indices 提供边数偏移。Chem Compute 在调用模型前，逐对核对两条边的来源是否都等于目标图。若图之间发生串扰，损失仍可能有限甚至下降。尤其要检查批内第二个及以后的构型，以及原子数、键数不同的混合批次。

微调完成后以选中权重对验证集做批量和单构型两次预测。v1 要求最大每原子能量差不超过 2×10⁻⁵ eV，最大力分量差不超过 10⁻⁴ eV/Å。它们是实现一致性阈值。超出时检查图拼接、模型状态、精度、单位和原子次序。检查通过也不能据此判断相对 DFT 的误差是否可接受。用未标注结构另起预测任务可继续核对权重和能量偏移的跨进程复用。

参考 [MatterSim 图转换实现](https://github.com/microsoft/mattersim/blob/main/src/mattersim/datasets/utils/converter.py)和 [PyG 的自定义批处理说明](https://pytorch-geometric.readthedocs.io/en/latest/advanced/batching.html)。

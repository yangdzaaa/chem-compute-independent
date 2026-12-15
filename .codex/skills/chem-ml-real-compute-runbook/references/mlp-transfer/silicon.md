# 硅空位对照与分组策略

用 [mlearn 的 Si 原始训练文件](https://github.com/materialyzeai/mlearn/blob/10c427a5480c6281c15c64efaf869b03be04818f/data/Si/training.json)复查能量和力。源数据的训练文件和测试文件中存在同一模拟的不同快照。这里仅重新划分训练文件，保留上游测试文件原样。按 group 把 90 帧 AIMD-NVT 和 55 帧 Elastic 用于训练，57 帧 Vacancy 用于验证，12 帧 Surface 留出。能量使用 outputs.energy，受力使用 outputs.forces。每帧的标识包含源文件行序号，组名保留实际类别。

在一张 RTX 5060 上采用 float32、种子 61221、Adam 学习率 10⁻⁵、批大小 4、两项权重均为 1。训练 3 轮，共 111 次更新，每轮用完整验证集评分。每轮最后一批只有一个构型，仍参加训练。SevenNet-0 2024-07 与 MatterSim 1M 均选择第 3 轮。相对已校正零点的基础预测，SevenNet 验证力分量 RMSE 由 0.18573 降至 0.16224 eV/Å，MatterSim 由 0.11557 降至 0.10930 eV/Å。MatterSim 的能量 RMSE 同时由 5.17 增至 10.28 meV/原子，需按研究目的评估这一变化。

这项对照只检查本项目实现和指定分组下的微调表现。没有独立核实基础模型预训练数据与此数据集的重叠。上游数据未在本项目中重建完整的 DFT 输入身份。不可将验证结果视为独立预测精度、论文基准复现或表面可靠性证据。原始研究见 [Zuo 等，J. Phys. Chem. A 2020](https://doi.org/10.1021/acs.jpca.9b08723)。

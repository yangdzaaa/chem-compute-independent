# 能量残差校正与微调目标

不同的参考方法和赝势可能给总能量引入常量差。对固定组成的周期构型，先用基础模型得到总能量 E₀。设训练组有 M 帧，第 i 帧含 Nᵢ 个原子。选择 training_mean_per_atom 时按帧等权计算 δ = Σᵢ[(Eᵢ − E₀ᵢ)/Nᵢ]/M。随后预测总能量为 Eθ + Nδ。δ 不依赖位置，力仍为 −∂Eθ/∂r。选择 none 时 δ 固定为零。

单个 δ 不能消除随元素组成变化的零点差，不能修正不同自旋态、泛函或电荷的物理差异。组成变化时先按方法和能量参考核对可比性，分层检查残差与组成的相关性。切勿将验证或测试构型加入 δ 的估计。模型迁移后保留同一 δ，避免再次平移。

本项目 v1 在每个小批中计算每帧每原子能量的均方误差与全部力分量的均方误差，分别乘以 wE 与 wF 再相加。输入能量用 eV，力用 eV/Å。验证时按整个验证集计算同一指标，不对各批 RMSE 求均值。两个权重同时规定误差尺度，比较实验应固定单位与权重。微调前的对照也包含同一 δ。只在训练后的轮次中选最小验证损失，保留基础对照以判断是否值得使用。

参考 [SevenNet 训练设置](https://github.com/MDIL-SNU/SevenNet/blob/main/example_inputs/training/input_full.yaml)和 [MatterSim 微调说明](https://github.com/microsoft/mattersim/blob/main/docs/user_guide/finetune.rst)。上述 δ、加权目标和选模规则属于 Chem Compute 的显式方案。

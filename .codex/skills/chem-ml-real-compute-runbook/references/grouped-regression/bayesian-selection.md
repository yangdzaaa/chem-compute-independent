# 用期望改进选择下一组回归参数

当候选组合多且一次分组交叉验证耗时较长时，可预先指定有限候选和评估次数。误差函数 f(x) 是参数 x 在训练组上交叉验证得到的各折 MAE 的等权平均。固定所有折和随机种子，每折重新拟合筛选与标准化，避免搜索利用验证折的统计量。测试组只在完成选模后使用。

本项目 v1 对正则强度、C、γ 和学习率取自然对数，对树数和 L1 比例保留线性坐标，各轴按候选范围缩放到 [0,1]。先取最接近中心的候选，再两次选择离已评估集合最近距离最大的点。此后使用 scikit-learn 高斯过程，Matérn 核 ν=2.5，长度尺度 0.25，单位幅度，固定核参数，对角项 10⁻⁸。已知损失减均值再除以总体标准差，分母最小为 10⁻¹² × max(1, |均值|)。

设当前最小已观测损失为 b，高斯过程给出的潜在损失均值为 μ，标准差为 σ。最小化问题的改进量为 max(0, b − f)。令 z = (b − μ)/σ，则 EI = (b − μ) Φ(z) + σ φ(z)，其中 Φ、φ 是标准正态分布的累积分布函数和密度。σ 为零时取 max(0, b − μ)。从未计算过的组合中选 EI 最大者，并在真实训练折上求值。每次更新只使用已经观测到的结果，最终取实测折平均 MAE 最小的一组。提议分数相同取参数升序第一组，实测损失相同取先评估的一组。

代理模型的 σ 描述搜索空间上的模型不确定性，不能解释成折间标准差、预测区间或实验误差。候选少时直接遍历。检查目标量单位、组间分布、边界最优和训练折差异，不能用反复查看的测试指标来调整搜索范围。

方法来源为 [Brochu 等的贝叶斯优化教程](https://arxiv.org/abs/1012.2599)、[高斯过程接口](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html)、[Matérn 核](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html)及[高斯改进准则](https://scikit-optimize.readthedocs.io/en/latest/modules/generated/skopt.acquisition.gaussian_ei.html)。项目自定的候选范围与初始化见 `repo:docs/grouped-regression.md`。

# 模型重放与异常诊断

复核顺序从输入 CSV 的 SHA-256、单位、来源组、留出样本 ID 和库版本开始。固定描述符及数值列的有序列表、折数、超参数候选及种子，沿用重拟合时保存的选列和缩放。默认桌面勾选顺序由列表位置决定。树模型即使种子固定，在列顺序改变时也可能对等价分裂作出不同选择。若需复现，请使用原始请求参数和同一列顺序。

线性模型在标准化尺度 z 上有 f(z)=截距+Σβⱼzⱼ。独立背景下 φⱼ = βⱼ(zⱼ−mean[B] zⱼ)。逐列核对正负、数值和预测和式。树模型先核对初值加学习率乘所有树输出之和，再对小特征集独立枚举子集核验贡献。预测一致但贡献不同时，先检查背景 ID 和依赖假设。

算例按固定 CSV 和桌面列序重算。ESOL 梯度提升树对 317 个无环分子预测，首个解释样本枚举 8 个特征的 256 种子集，相对 TreeExplainer 的最大绝对差为 5.68×10⁻⁹ log10(mol/L)。Matbench 实验带隙 Ridge 的 921 个留出样本按解析公式核对，最大绝对差为 3.56×10⁻¹⁵ eV 以下。这些差值只检查数值一致性。越出训练范围的行须单独检查，所有单列均在范围内也不能保证联合分布一致。

复现参数见 Chem Compute 的 docs/grouped-regression.md。方法见 [LinearExplainer](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html) 和 [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)。

# SHAP 背景与贡献重构

chem.compute.shap.v1 解释已拟合模型的原始预测。只在训练集重拟合后从训练行无放回抽取背景 B，独立抽取待解释的测试行。背景行数上限 1–256，解释行数上限 1–2048。保留随机种子、实际 ID、训练尺度、选入列的顺序和目标单位。

对输入 x、特征集合 F 和子集 S，定义 v(S) = mean[b∈B] f(x_S, b_{F−S})。将特征 j 加入各子集带来的增量 v(S∪{j})−v(S)，按 |S|! (|F|−|S|−1)! / |F|! 加权求和，得到 φⱼ。基线 v(∅) 为背景预测均值。以 v(∅)+Σφⱼ 核对 f(x)，同时核对基线，绝对容差 10⁻⁶、相对容差 10⁻⁵。若不符，核对列序、选列、缩放、输出单位和包版本，拒绝发布失配解释。

Ridge 和 Elastic Net 用 LinearExplainer，梯度提升树用 interventional TreeExplainer。RBF SVR 用 ExactExplainer，最多 10 个入选特征，预算 B 行数 × 解释行数 × 训练行数 × 2^特征数 ≤ 10⁸。超过预算先减少解释行数，保留可复核的背景。

局部正负表示沿目标量纲相对基线的增减。全局 mean_abs_shap 只汇总实际解释的样本。独立替换会产生不常见的相关特征组合，例如分子量与重原子数失配。解释不代表因果效应，也不能用于测试集调参。

来源见 [Lundberg 与 Lee，2017](https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)、[线性模型](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)、[树模型](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) 和 [精确枚举](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html)。

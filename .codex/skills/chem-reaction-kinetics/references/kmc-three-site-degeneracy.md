---
title: 三位点反应的角色简并与局部更新
source_id: chem-kmc-three-site-degeneracy
source_type: method_paper_plus_inferred
status: conditional
workflow: lattice_kmc
versions: chem.compute.lattice-kmc-input.v1
applicability: zh-CN, finite lattice CTMC with induced three-site motifs and local barriers
tags: zh-CN 三位点 角色简并 速率树 三角形 开链 主方程 motif propensity
url: https://doi.org/10.3389/fchem.2019.00202
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# 三位点反应与局部速率

## 每个速率对应几个事件

先查明文献速率按单个方向、单个反应构型还是整个晶面归一。对每种允许的角色排布赋予速率 k 时，若有 g 种等价速率的可行排布，总离开速率贡献为 gk。若输入已经对这些方向求和，再给每个方向赋同一总速率会放大周转频率。涉及储库或能量修正时还须按物理方向核对逆事件及详细平衡。

一个仅有三条边的三角形，三个相同空位同时转变成三个同种占据只有一种排布。如果产物为 A、A、B，就有三种位置供 B 选择。若三个角色都不同，共有六种排布。开链中心与两端的连通不同，只有两个端点允许互换。三格点不一定共线，图中的开链仅要求端点不互连。要研究键角或手性选择性，还需区分相应的构型和速率。

## 何时必须重新计算

[表面 kMC 方法综述](https://doi.org/10.3389/fchem.2019.00202)讨论了由基元过程构建随机轨迹以及局部环境对势垒的影响。对本项目按外部邻居数修正势垒的模型，先求参与位点的相邻位点并集，再排除参与者。只改变旁观位点的占据也可能改变速率。若忽略这条依赖，某些反应的等待时间和方向概率会失真。不可将该局部更新规则直接用于长程场或随全局覆盖度变化的速率。

## 独立复算

考虑 ABC 三角形和一条 CD 边，初始全空。只允许完整三角形和两个开链 ACD、BCD 在全空和全占据之间切换，正逆速率分别取每个三角形 2 s⁻¹、每条链 1 s⁻¹。四个可达状态为全空、ABC、ACD、BCD。全空离开速率为 4 s⁻¹，后三态只能返回全空。按此顺序构造生成矩阵 Q，每行和为零。初态概率行向量 p₀ 乘 exp(Qt) 得到时刻 t 的分布。

对 0 到 50 s 的分布积分并除以 50 s，后三态的概率之和乘 3/4 得到平均覆盖度 0.56015625。全空时间比例乘以每种正向过程的合计速率，再除以四个位点，三角形和开链均为 0.12656250 site⁻¹ s⁻¹。这个有限时间对照能同时检查重复计数和初始瞬态。它只对给定的几何图和假设速率成立。

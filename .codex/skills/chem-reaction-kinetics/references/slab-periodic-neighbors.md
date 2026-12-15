---
title: 从 slab 到空间 kMC 的周期镜像与配位检查
source_id: chem-slab-periodic-neighbors
source_type: official_manual_plus_inferred
status: conditional
workflow: lattice_kmc
versions: chem.compute.slab-lattice.v1
applicability: zh-CN, single face of a slab periodic along two cell vectors, geometric adsorption-site candidates
tags: zh-CN 表层深度 周期镜像 吸附位点 表面扩散 slab bridge hollow winding neighbor
url: https://docs.ase-lib.org/ase/neighborlist.html
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# 表面晶格的几何证据

## 哪一层是表面

先声明基底元素和表面方向。法向取 a 与 b 的叉积并单位化，原子高度为位置对法向的投影。对三维周期的 slab，用包括吸附物在内的全部原子寻找法向上最大的连续空隙，在空隙内切开周期。需要核对这里确为真空区，层间空隙很大的多孔结构可能不满足假设。只在基底原子中，选出距离指定侧最外层高度不超过给定深度的原子。若吸附物含同种元素，该筛法不能区分来源，需先构造有原子映射的基底或提供显式图。

实际 Cu₁₂–CO 末态中，四个最上层 Cu 的高度跨度约 0.58 Å。取深度 0.70 Å 可保留四个原子。改变深度前检查下一层的投影。该例的选择不能直接用于其他表面。

## 两种周期镜像

[ASE 邻接表的平移约定](https://docs.ase-lib.org/ase/neighborlist.html)给出行向量晶胞 H 下的位移 D = rⱼ − rᵢ + S H。这里有两套 H。复核位点时，用母结构原胞平移每个来源原子，求直角坐标平均值。复核邻接边时，对第二个位点应用扩大后晶胞的平移，再计算距离。把两种平移混用会改变跨界键长。

桥位由成对近邻的中点给出。三重空位取三个非共线、两两相邻且沿环的平移和为零的原子的几何中心。只在周期图上寻找三角形会把绕过整个晶胞的闭合路径也计入。[ASE 表面构造手册](https://docs.ase-lib.org/ase/build/surface.html)列出不同晶面的对称位点。几何中心不能单独判断下层堆垛、吸附高度或稳定性，尤其不能据此合并 fcc 和 hcp 的势垒。

## 配位与动力学

在规则三角晶格上只连第一近邻时，顶位配位数为 6。若得到 4 或 5，检查是否遗漏周期边、表面原子是否漏选，以及截断是否落在弛豫后的第一邻壳内。简单图需要足够大的面内超胞，以免多个镜像共享同一边。报告配位数分布和两个独立面内方向的贯通性，并用更大尺寸复算。

单一示踪粒子在每个位点有 z 条可达边且每条跳跃速率都是 k 时，离开速率为 zk，时长 t 内跳跃次数的期望为 zkt。该对照仅用于检查时钟和事件枚举。实际吸附物的占据、势垒和动力学规律要另行验证。

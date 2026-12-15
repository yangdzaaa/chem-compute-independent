---
title: 空间 kMC 的物理时间与独立重复
source_id: chem-kmc-observation-and-replicas
source_type: method_paper_plus_inferred
status: conditional
workflow: lattice_kmc
versions: chem.compute.lattice-kmc-input.v1
applicability: zh-CN, continuous-time lattice event simulation with independent trajectories
tags: zh-CN 独立重复 停留时间 有限尺寸 residence time replicas rare events
url: https://doi.org/10.1021/j100540a008
license: LicenseRef-Chem-Compute-Source-Available-1.0
---

# 空间 kMC 的物理时间与独立重复

## 观测与归一化

连续时间直接法从总事件速率得到指数等待时间。对观测窗口内每段占据状态按实际停留时长加权，再除以窗口时长和格点总数获得覆盖度。对净产物流量，累加观测窗口内事件的有符号产物计量，再除以同一时长和归一化格点数。若窗口跨过吸收时刻，之后的占据状态持续到终点。[Gillespie 直接法](https://doi.org/10.1021/j100540a008)

## 独立重复与区间

- 在相同初态和条件下使用独立随机流。把每次重复的窗口覆盖度和通量作为统计单位。逐事件或逐时点采样具有相关性。时间曲线的逐点区间对应当时的均值。
- 优先查看各重复的事件计数、零事件比例、吸收状态和窗口分段通量。若短窗口中各重复均观测到零事件，扩大观测窗口前保留区间缺失状态与已消耗的总观测时间。
- 比较不同初态、预平衡时长、观测窗口及晶格尺寸。对稳态产率的判断同时需要时段稳定性、有限尺寸检查和速率模型证据。可用 `lattice_kmc_export` 的 `replicas` 表复算每种状态及产物的均值和标准误。

当唯一事件始终可用且发生率保持恒定时，观测窗口的事件计数服从 Poisson 分布，均值和方差均为事件速率乘以窗口时长。两状态可逆扩散的平衡占据可由正逆速率比直接计算。可用这两种模型分别检查物理时钟和停留时间统计。

# 固定晶胞 NVE、NVT 与恒温器耦合

本适配器运行周期 XYZ、固定晶胞、GPW、显式 PBE 或 BLYP。先固定电子方法、晶胞、受力精度与体系自由度。对离子动能 K = Σ mᵢ|vᵢ|²/2，瞬时温度为 2K/(f kB)，f 应根据约束和移除的整体运动确定。小体系的瞬时温度可以明显偏离目标值，电子自洽阈值与离子温度是不同的量。

NVE 仅在初始时按温度和随机种子给定速度，不引入恒温器。记录 E = K + U，比较漂移和波动时保持初态与电子方法一致，再分别减小步长、收紧 SCF、提高基组与网格精度。短时间端点差不能代替长时间漂移估计。

NVT 用全局 CSVR。初温也是目标温度。TIMECON 以 fs 表示，是调节强弱的时间尺度。较小的数值使耦合更强，也可能影响动力学相关函数。需按体系最短相关振动周期和目标观测量选步长、耦合时间与平衡段。保留实际温度分布、动能和 CP2K 的扩展守恒量。热浴交换能量，所以不能套用 NVE 的 K + U 判据。此版本不支持分区恒温、变胞或压力控制。

依据 [CP2K 8.2 MD](https://manual.cp2k.org/cp2k-8_2-branch/CP2K_INPUT/MOTION/MD.html)、[CSVR](https://manual.cp2k.org/cp2k-8_2-branch/CP2K_INPUT/MOTION/MD/THERMOSTAT/CSVR.html) 与 [Bussi、Donadio 和 Parrinello，JCP 126, 014101 (2007)](https://pubmed.ncbi.nlm.nih.gov/17212484/)。

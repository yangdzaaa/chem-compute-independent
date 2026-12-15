# 选择轨迹窗口并定位约束失败

先还原跨周期连续轨迹，说明取分子质心还是原子。正常扩散区的 MSD 斜率除以 2d，d 取实际方向数。移动窗口复拟合并增大分块长度，若斜率漂移或误差无平台，报告窗口范围与采样不足。〔R09、R10、R11、R29〕

膜内转角先累积相邻帧增量，面内角 MSD 斜率除以 2。原例 3–7 ns 是拟合窗，60–80 ns 是误差分块尺度。出现 LINCS 警告时回查前几帧的接触、能量突变和时间步，保留故障帧再做短程对照。〔R120、R32〕

编号对应知识库快照 73 的 AI 审阅笔记，待人工核实。下列编号可在资料库按 ID 回查，示例参数仅限所述条件。

`review:R09` `review:R10` `review:R11` `review:R29` `review:R30` `review:R32` `review:R37` `review:R38` `review:R39` `review:R40` `review:R57` `review:R58` `review:R59` `review:R75` `review:R83` `review:R114` `review:R120`

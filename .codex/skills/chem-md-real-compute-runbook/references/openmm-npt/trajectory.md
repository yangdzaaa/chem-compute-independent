# 变胞轨迹、末段和续算核对

DCD 按段内固定间隔写出，能量表记录绝对步数和时间。将段起步 s、步长 Δt、间隔 k 与帧序 i（从 1 开始）对应起来，步号为 s + ik，时间为段起时间加 ikΔt。不要按文件名或不同段的相对帧号直接合并。

例如由第 160 步续跑 163 步，每 5 步记录一次。32 个等间隔帧依次对应 165 至 320 步。第 323 步的报告和最终 State 仍保留，用于核对末态和余步，不能把它拼入等间隔误差估计。程序逐块读取 DCD，检查坐标、帧数、周期体积，在整间隔结束时比对最终坐标。未安装读库时应检查 reader_unavailable。

在体积尝试边界保存下一段所用检查点。续段不重新生成速度或最小化。先核对绝对时间、步数、平台配置、控制参数和上一段的末态体积。若续段在兼容平台上也出现数值差异，应区分随机采样、浮点误差和物理设置变化。不要用坐标连续或平均温度接近目标推断平衡。先排除过渡段，检查慢变量的有效样本和独立重复。

参考 [OpenMM 检查点](https://docs.openmm.org/latest/api-python/generated/openmm.app.simulation.Simulation.html) 与 [MDTraj 轨迹读取](https://mdtraj.org/1.9.4/api/generated/mdtraj.iterload.html)。适用于 openmm-results.v3。

# H₂ 从静止开始的 NVE 步长对照与共同时刻

先核实已收敛 QE 单点的 UPF、元素顺序、质量、电子占据、截断能和原始输入输出。动力学关闭对称性。QE 7.0 从静止开始用 ion_temperature='not_controlled' 并省略 tempw，显式写 tempw=0 会触发范围错误。正初温用 'initial' 和正的 tempw，由程序初始化速度，不持续控温。独立热启动的实际初速可能不同，不能直接将轨迹差异归因于步长。

实算用边长 7 Å 立方周期胞、初始键长 0.78 Å、PBE、H.pbe-kjpaw_psl.1.0.0.UPF、50/240 Ry、无偏移 1×1×1 网格、非磁性固定占据和 10⁻⁹ Ry 自洽阈值。这些值仅为短程开发对照。静止初态下分别执行 4×0.2 fs 和 8×0.1 fs。取两次都有能量的 0、0.2、0.4、0.6 fs，统计 max(E) − min(E)，得到 1.4422×10⁻⁵ eV 和 3.1293×10⁻⁶ eV。0.8 fs 仅有坐标。

两组守恒能极差的差别提示应进一步做步长敏感性检查。另行改变 SCF 阈值、截断能、k 网格和晶胞，按所需物理时间延长采样，分析漂移随时间的斜率。短轨迹无法给出平衡、扩散或参数收敛结论。若 pw.x 在自洽前退出，先读 Slurm 退出码和标准错误，区分依赖库缺失与输入范围错误。

来源为 [QE 7.0 初速度设置](https://github.com/QEF/q-e/blob/qe-7.0/PW/src/input.f90#L1092-L1107)、[氢赝势目录](https://pseudopotentials.quantum-espresso.org/legacy_tables/ps-library/h) 和 Chem Compute 实测 45945、45947、45948、45949、45951，参见 `repo:docs/qe-aimd.md`。

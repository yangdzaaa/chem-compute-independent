# pw.x 定胞 NVE 的时间轴和中心差分速度

适用于本项目核验过的 Quantum ESPRESSO 7.0、固定晶胞、无约束、每步打印力的 Verlet 轨迹。输入 dt 采用 Rydberg 原子时间单位。1 单位等于 2 个 Hartree 原子时间单位，约为 0.04838 fs。项目接口接收 fs，按 ASE CODATA-2006 常数换算，不能把 fs 数值直接填进 dt。

第 i 次构型求解在 tᵢ = i Δt，i 从 0 起算。pw.x 先给出该构型的自洽能量 Uᵢ 与力，再打印第 i+1 步的时间和坐标。紧随新坐标的温度和动能属于第 i 步。可用内点 vᵢ = (rᵢ₊₁ − rᵢ₋₁)/(2 Δt) 检查 Kᵢ = Σ mⱼ |vᵢⱼ|² / 2，跨周期边界时先展开坐标。扣除质心平移后，检查 Kᵢ = (3N − 3) kB Tᵢ / 2 和 Eᵢ = Kᵢ + Uᵢ，并考虑原文打印精度。约束、变胞或不同的速度算法需要另算自由度和时间关联。

nstep 次推进生成 nstep 组受力数据和额外一组末尾坐标。逐次核对 SCF、单位、原子顺序、迭代号、输出行号和结束标记。遇到缺步、重复或能量不闭合时，回查原始 pw.out 和输入。保留末尾坐标供几何检查，禁止平移能量、补零或复制上一步的力作训练标签。

来源为 [pw.x 输入手册](https://www.quantum-espresso.org/Doc/INPUT_PW.html) 的 dt、nstep、iprint 和 [QE 7.0 Verlet 实现](https://github.com/QEF/q-e/blob/qe-7.0/PW/src/dynamics_module.f90#L256-L422)，可对照第 351–355 行速度和第 407–422 行打印顺序。

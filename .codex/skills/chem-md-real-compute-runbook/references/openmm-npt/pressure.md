# 各向同性恒压模拟与密度换算

三维周期体系的 NPT 计算使用 LangevinMiddle 控温和 MonteCarloBarostat 调节体积。两者目标温度须一致。压力以 bar 输入，体积尝试间隔以积分步数输入。间隔为 25、步长为 1 fs 时，每 25 fs 尝试一次。一次尝试可能被拒绝，不能把每次记录的体积差异当作接受率。间隔也不是压力弛豫时间。目标压力不代表瞬时压力。

对晶胞矩阵 H，以 V = det(H) 得体积。若每个粒子的质量以 Da 给出，V 以 nm³ 给出，密度 ρ = Σmᵢ × 10²¹ / (N_A V)，单位 g/mL，其中 N_A 为阿伏伽德罗常数的数值。逐帧求密度后再做时间平均，通常不同于用平均体积换算密度。检查同一帧的 ρV 是否恒定。体积波动下还应核对周期盒写入和末态晶胞。

实际试算中 258 个 TIP3P 水分子的总质量约 4647.954 Da。第 160 步的体积为 7.915447 nm³，估算密度约 0.975 g/mL。短轨迹未说明平衡态密度，更不能据此判断模型优劣。

方法出处见 [OpenMM MonteCarloBarostat](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.MonteCarloBarostat.html)。数值来自 Chem Compute 的本机短程试算。

# LJ 势能平移与截断半径

单组分 Lennard-Jones 12–6 势为 U(r) = 4ε[(σ/r)¹² − (σ/r)⁶]。σ 是原势过零的距离，势阱最低点在 2^(1/6)σ。Chem Compute 的 LAMMPS v1 使用 metal 单位，以 eV 表示势阱深度，以 Å 表示距离。若原始参数给出 ε/kB（K），乘以玻尔兹曼常数的 eV/K 数值后再输入。避免把 K、kcal/mol 或约化时间直接代入。

在 r < r_c 时计算 U(r) − U(r_c)，其余为零。固定截断下这项平移不改变区间内的力。截断处势能连续，力仍可能跳变。当前关闭长程尾修正。对照其他引擎时须统一截断、平移、尾修正、周期边界、单位和每原子或全体系口径。用未平移势复算，总偏移会随截断内的原子对数而变。

每条晶胞边须大于 2r_c。初始最小周期距离低于 0.8σ 会触发本项目的重叠检查。继续检查结构与积分步长，勿通过减小 σ 来掩盖结构错误。该检查不能保证数值稳定性。单元素模型忽略电荷、键、多体作用与环境依赖，不能直接用于需要这些物理项的体系。

参考 LAMMPS 的 [lj/cut](https://docs.lammps.org/pair_lj.html)、[shift 和 tail](https://docs.lammps.org/pair_modify.html) 及 [metal 单位](https://docs.lammps.org/units.html)。参数选择和生成方式见 `repo:docs/lammps-dynamics.md`。
